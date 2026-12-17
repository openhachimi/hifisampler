"""Bit-exact Melos DSP feature extraction, mechanical baseline operators,
and differentiable frozen PC-NSF-HiFiGAN perceptual waveform loss.

Matches `rust/crates/hifi_dsp/src/{mel.rs, pitch.rs, phrase.rs}` and
`rust/crates/hifi_server/src/pipeline.rs` (`peak >= 0.5 -> scale = 0.5 / peak`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Tuple

import numpy as np
import scipy.fft
import scipy.signal.windows
import torch
import torch.nn as nn
import torch.nn.functional as F

MELOS_SR = 44100
MELOS_N_FFT = 2048
MELOS_WIN_SIZE = 2048
MELOS_HOP_SIZE = 512
MELOS_N_MELS = 128
MELOS_FMIN = 40.0
MELOS_FMAX = 16000.0
MELOS_DRC_CLIP = 1e-9
MELOS_LOG_FLOOR = float(np.log(1e-5))  # matches phrase.rs LOG_SILENCE_FLOOR = -11.512925

# Global normalization constants mapping log-Mel [-12.0, 0.0] <-> [-1.0, 1.0]
MEL_NORM_MEAN = -6.0
MEL_NORM_STD = 6.0


def normalize_mel(log_mel: torch.Tensor) -> torch.Tensor:
    clamped = torch.clamp(log_mel, min=MELOS_LOG_FLOOR, max=2.5)
    return (clamped - MEL_NORM_MEAN) / MEL_NORM_STD


def denormalize_mel(norm_mel: torch.Tensor) -> torch.Tensor:
    return norm_mel * MEL_NORM_STD + MEL_NORM_MEAN


def slaney_mel_filterbank_np(
    sr: float = MELOS_SR,
    n_fft: int = MELOS_N_FFT,
    n_mels: int = MELOS_N_MELS,
    fmin: float = MELOS_FMIN,
    fmax: float = MELOS_FMAX,
) -> np.ndarray:
    """Exact port of `hifi_dsp::mel::slaney_mel_filterbank` -> `[128, 1025]` float32."""
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    def hz_to_mel(f: float) -> float:
        return min_log_mel + math.log(f / min_log_hz) / logstep if f >= min_log_hz else f / f_sp

    def mel_to_hz(m: float) -> float:
        return min_log_hz * math.exp(logstep * (m - min_log_mel)) if m >= min_log_mel else f_sp * m

    min_mel = hz_to_mel(fmin)
    max_mel = hz_to_mel(fmax)
    n_points = n_mels + 2
    step = (max_mel - min_mel) / float(n_points - 1)
    mel_f = np.array(
        [mel_to_hz(max_mel if i == n_points - 1 else min_mel + i * step) for i in range(n_points)],
        dtype=np.float64,
    )

    n_freqs = n_fft // 2 + 1
    df = 1.0 / (float(n_fft) * (1.0 / float(sr)))
    fftfreqs = np.arange(n_freqs, dtype=np.float64) * df

    weights = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(n_mels):
        f_lo, f_mid, f_hi = mel_f[m], mel_f[m + 1], mel_f[m + 2]
        d_lo = f_mid - f_lo
        d_hi = f_hi - f_mid
        enorm = 2.0 / (f_hi - f_lo)
        lower = -(f_lo - fftfreqs) / d_lo
        upper = (f_hi - fftfreqs) / d_hi
        tri = np.maximum(0.0, np.minimum(lower, upper)).astype(np.float32)
        weights[m, :] = (tri.astype(np.float64) * enorm).astype(np.float32)
    return weights


_MEL_BASIS_NP = slaney_mel_filterbank_np()
_HANN_2048_NP = scipy.signal.windows.hann(MELOS_WIN_SIZE, sym=False).astype(np.float32)


def apply_melos_pre_scale_np(audio: np.ndarray) -> Tuple[np.ndarray, float]:
    """Exact port of `pipeline.rs:456-466`: clamp pre-Mel waveform peak to <= 0.5."""
    y = np.asarray(audio, dtype=np.float32)
    if y.size == 0:
        return y, 1.0
    peak = float(np.max(np.abs(y)))
    if peak >= 0.5:
        scale = 0.5 / peak
        return (y * np.float32(scale)).astype(np.float32, copy=False), scale
    return y, 1.0


def _reflect_pad_1d_np(y: np.ndarray, pad_left: int, pad_right: int) -> np.ndarray:
    """Exact 1D reflect pad matching `hifi_dsp::hnsep_stft::reflect_pad_1d`."""
    if y.size == 0:
        return np.zeros(max(0, pad_left + pad_right), dtype=np.float32)
    max_pad = max(pad_left, pad_right)
    if y.shape[-1] <= max_pad:
        y = np.pad(y, (0, max_pad - y.shape[-1] + 1), mode="constant", constant_values=0.0)
    return np.pad(y, (pad_left, pad_right), mode="reflect")


def extract_melos_log_mel_np(audio_44k: np.ndarray, apply_pre_scale: bool = True) -> Tuple[np.ndarray, float]:
    """Compute `[128, T]` float32 log-Mel matching `MelSpectrogram::compute_compressed` at hop=512.

    Frame `t` is centered at sample `(t + 0.5) * 512`, matching `mel_render` in `pitch.rs` & `phrase.rs`.
    """
    y = np.asarray(audio_44k, dtype=np.float32)
    scale = 1.0
    if apply_pre_scale:
        y, scale = apply_melos_pre_scale_np(y)

    pad_left = (MELOS_WIN_SIZE - MELOS_HOP_SIZE) // 2   # 768
    pad_right = (MELOS_WIN_SIZE - MELOS_HOP_SIZE + 1) // 2  # 768
    y_pad = _reflect_pad_1d_np(y, pad_left, pad_right)
    if y_pad.shape[0] < MELOS_N_FFT:
        y_pad = np.pad(y_pad, (0, MELOS_N_FFT - y_pad.shape[0]), mode="constant")

    frames = np.lib.stride_tricks.sliding_window_view(y_pad, MELOS_N_FFT)[::MELOS_HOP_SIZE, :]
    spec = scipy.fft.rfft(frames * _HANN_2048_NP, n=MELOS_N_FFT, axis=-1)
    mag = np.abs(spec).T.astype(np.float32, copy=False)  # [1025, T]
    mel = np.matmul(_MEL_BASIS_NP, mag)
    log_mel = np.log(np.maximum(mel, np.float32(MELOS_DRC_CLIP))).astype(np.float32, copy=False)
    return log_mel, scale


def extract_f0_parselmouth_np(
    audio_44k: np.ndarray,
    n_frames: int,
    f0_min: float = 60.0,
    f0_max: float = 1100.0,
) -> np.ndarray:
    """Extract frame-aligned F0 `[n_frames]` (Hz, 0.0 for unvoiced) at `(t + 0.5) * 512 / 44100`."""
    import parselmouth

    if n_frames <= 0 or audio_44k.size < MELOS_HOP_SIZE:
        return np.zeros(max(0, n_frames), dtype=np.float32)

    thop = MELOS_HOP_SIZE / float(MELOS_SR)
    snd = parselmouth.Sound(np.asarray(audio_44k, dtype=np.float64), sampling_frequency=float(MELOS_SR))
    pitch = snd.to_pitch_ac(
        time_step=thop,
        pitch_floor=f0_min,
        max_number_of_candidates=15,
        very_accurate=False,
        silence_threshold=0.03,
        voicing_threshold=0.42,
        octave_cost=0.01,
        octave_jump_cost=0.35,
        voiced_unvoiced_cost=0.14,
        pitch_ceiling=f0_max,
    )
    f0 = np.zeros(n_frames, dtype=np.float32)
    for t in range(n_frames):
        ts = (t + 0.5) * thop
        val = pitch.get_value_at_time(ts)
        if val is not None and math.isfinite(val) and val >= f0_min:
            f0[t] = float(val)
    return f0


def reflect_index_rust(idx: int, length: int) -> int:
    """Exact port of `hifi_dsp::hnsep_stft::reflect_index` (`pitch.rs:309`)."""
    if length <= 1:
        return 0
    period = 2 * (length - 1)
    r = idx % period
    return period - r if r >= length else r


def mechanical_sustain_mel_np(
    mel: np.ndarray,
    sustain_start: int,
    anchor_len: int,
    sustain_end: int,
    mode: str = "pingpong",
) -> np.ndarray:
    """Simulate exact Melos/UTAU mechanical sustain degradation on `mel[:, sustain_start:sustain_end]`.

    - `pingpong`: `reflect_index` mirror loop of `mel[:, sustain_start : sustain_start + anchor_len]`
    - `stretch`: 1D linear time-stretching of `mel[:, sustain_start : sustain_start + anchor_len]`
    """
    out = mel.copy()
    anchor_end = min(mel.shape[1], sustain_start + max(2, anchor_len))
    src = mel[:, sustain_start:anchor_end]
    loop_len = src.shape[1]
    target_len = sustain_end - sustain_start
    if loop_len < 2 or target_len <= loop_len:
        return out

    if mode == "pingpong":
        idxs = [reflect_index_rust(j, loop_len) for j in range(target_len)]
        out[:, sustain_start:sustain_end] = src[:, idxs]
    else:
        pos = np.linspace(0.0, float(loop_len - 1), target_len, dtype=np.float64)
        i0 = np.floor(pos).astype(np.int64)
        i1 = np.minimum(i0 + 1, loop_len - 1)
        frac = (pos - i0).astype(np.float32)[np.newaxis, :]
        out[:, sustain_start:sustain_end] = src[:, i0] * (1.0 - frac) + src[:, i1] * frac
    return out


def mechanical_power_crossfade_mel_np(
    mel_left_steady: np.ndarray,
    mel_right_steady: np.ndarray,
) -> np.ndarray:
    """Exact port of `phrase.rs:504-545` linear-power crossfade producing double-formant overlap."""
    assert mel_left_steady.shape == mel_right_steady.shape
    w_len = mel_left_steady.shape[1]
    if w_len == 0:
        return mel_left_steady.copy()
    w_right = np.linspace(0.0, 1.0, w_len + 2, dtype=np.float32)[1:-1][np.newaxis, :]
    w_left = 1.0 - w_right
    lin_l = np.exp(np.clip(mel_left_steady, -14.0, 4.0))
    lin_r = np.exp(np.clip(mel_right_steady, -14.0, 4.0))
    amp = np.sqrt(np.maximum(w_left * (lin_l ** 2) + w_right * (lin_r ** 2), 1e-10))
    return np.log(np.maximum(amp, 1e-5)).astype(np.float32)


class TorchMelosMel(nn.Module):
    """Differentiable GPU implementation of `extract_melos_log_mel_np` for vocoder cycle loss."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mel_basis", torch.from_numpy(_MEL_BASIS_NP), persistent=False)
        self.register_buffer("window", torch.from_numpy(_HANN_2048_NP), persistent=False)
        self.pad_left = (MELOS_WIN_SIZE - MELOS_HOP_SIZE) // 2
        self.pad_right = (MELOS_WIN_SIZE - MELOS_HOP_SIZE + 1) // 2

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """`wav`: `[B, L]` float32 -> `[B, 128, T]` float32 log-Mel (forced FP32 outside AMP)."""
        with torch.amp.autocast("cuda", enabled=False):
            wav32 = wav.float()
            y_pad = F.pad(wav32.unsqueeze(1), (self.pad_left, self.pad_right), mode="reflect").squeeze(1)
            spec = torch.stft(
                y_pad,
                n_fft=MELOS_N_FFT,
                hop_length=MELOS_HOP_SIZE,
                win_length=MELOS_WIN_SIZE,
                window=self.window.float(),
                center=False,
                return_complex=True,
            )
            mag = torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-12)
            mel = torch.matmul(self.mel_basis.float(), mag)
            return torch.log(torch.clamp(mel, min=MELOS_DRC_CLIP))


def _load_frozen_pc_nsf_generator(vocoder_dir: Path) -> nn.Module:
    """Load and freeze PC-NSF-HiFiGAN PyTorch generator (`mini_nsf=true`) without external repo deps."""
    from torch.nn.utils.parametrizations import weight_norm
    from torch.nn.utils.parametrize import remove_parametrizations

    with open(vocoder_dir / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    def get_pad(k: int, d: int = 1) -> int:
        return (k * d - d) // 2

    class _ResBlock1(nn.Module):
        def __init__(self, ch: int, k: int, dil: Tuple[int, int, int]) -> None:
            super().__init__()
            self.convs1 = nn.ModuleList(
                [weight_norm(nn.Conv1d(ch, ch, k, 1, dilation=d, padding=get_pad(k, d))) for d in dil]
            )
            self.convs2 = nn.ModuleList(
                [weight_norm(nn.Conv1d(ch, ch, k, 1, dilation=1, padding=get_pad(k, 1))) for _ in dil]
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for c1, c2 in zip(self.convs1, self.convs2):
                xt = F.leaky_relu(x, 0.1)
                xt = c1(xt)
                xt = F.leaky_relu(xt, 0.1)
                xt = c2(xt)
                x = xt + x
            return x

        def remove_wn(self) -> None:
            for l in self.convs1:
                remove_parametrizations(l, "weight")
            for l in self.convs2:
                remove_parametrizations(l, "weight")

    class _MiniNsfGen(nn.Module):
        def __init__(self, h: dict) -> None:
            super().__init__()
            self.num_kernels = len(h["resblock_kernel_sizes"])
            self.num_upsamples = len(h["upsample_rates"])
            self.source_sr = float(h["sampling_rate"]) / float(np.prod(h["upsample_rates"][2:]))
            self.upp = int(np.prod(h["upsample_rates"][:2]))
            ch = int(h["upsample_initial_channel"])
            self.conv_pre = weight_norm(nn.Conv1d(int(h["num_mels"]), ch, 7, 1, padding=3))
            self.ups = nn.ModuleList()
            self.resblocks = nn.ModuleList()
            for i, (u, ku) in enumerate(zip(h["upsample_rates"], h["upsample_kernel_sizes"])):
                ch //= 2
                self.ups.append(weight_norm(nn.ConvTranspose1d(2 * ch, ch, ku, u, padding=(ku - u) // 2)))
                for kr, dr in zip(h["resblock_kernel_sizes"], h["resblock_dilation_sizes"]):
                    self.resblocks.append(_ResBlock1(ch, kr, tuple(dr)))
                if i == 1:
                    self.source_conv = nn.Conv1d(1, ch, 1)
            self.conv_post = weight_norm(nn.Conv1d(ch, 1, 7, 1, padding=3))

        def fastsinegen(self, f0: torch.Tensor) -> torch.Tensor:
            f0 = f0.float()
            n = torch.arange(1, self.upp + 1, device=f0.device, dtype=torch.float32)
            s0 = f0.unsqueeze(-1) / self.source_sr
            ds0 = F.pad(s0[:, 1:, :] - s0[:, :-1, :], (0, 0, 0, 1))
            rad = s0 * n + 0.5 * ds0 * n * (n - 1) / self.upp
            rad2 = torch.fmod(rad[..., -1:] + 0.5, 1.0) - 0.5
            rad_acc = rad2.cumsum(dim=1).fmod(1.0)
            rad = rad + F.pad(rad_acc[:, :-1, :], (0, 0, 1, 0))
            rad = rad.reshape(f0.shape[0], 1, -1)
            return torch.sin(2.0 * math.pi * rad)

        def forward(self, x: torch.Tensor, f0: torch.Tensor) -> torch.Tensor:
            dt = self.conv_pre.weight.dtype
            har = self.fastsinegen(f0).to(dtype=dt)
            x = self.conv_pre(x.to(dtype=dt))
            for i in range(self.num_upsamples):
                x = F.leaky_relu(x, 0.1)
                x = self.ups[i](x)
                if i == 1:
                    x = x + self.source_conv(har)
                xs = self.resblocks[i * self.num_kernels](x)
                for j in range(1, self.num_kernels):
                    xs = xs + self.resblocks[i * self.num_kernels + j](x)
                x = xs / float(self.num_kernels)
            x = torch.tanh(self.conv_post(F.leaky_relu(x)))
            return x.squeeze(1).float()

        def remove_wn(self) -> None:
            for l in self.ups:
                remove_parametrizations(l, "weight")
            for b in self.resblocks:
                b.remove_wn()
            remove_parametrizations(self.conv_pre, "weight")
            remove_parametrizations(self.conv_post, "weight")

    gen = _MiniNsfGen(cfg)
    ckpt = torch.load(vocoder_dir / "model.ckpt", map_location="cpu", weights_only=False)
    gen.load_state_dict(ckpt["generator"])
    gen.eval()
    gen.remove_wn()
    for p in gen.parameters():
        p.requires_grad_(False)
    return gen


class FrozenVocoderPerceptualLoss(nn.Module):
    """Passes predicted & target `(mel, f0)` through the real frozen PC-NSF-HiFiGAN vocoder
    and computes Multi-Resolution Waveform STFT Loss + Mel Re-Analysis Cycle Consistency Loss.

    Eliminates Mel-manifold mismatch so predicted Mels always synthesize crisp, artifact-free audio.
    """

    def __init__(self, vocoder_dir: str | Path) -> None:
        super().__init__()
        self.vocoder = _load_frozen_pc_nsf_generator(Path(vocoder_dir))
        self.mel_reanalyzer = TorchMelosMel()
        self.fft_configs = [(512, 128, 512), (1024, 256, 1024), (2048, 512, 2048)]
        for n_fft, _, win in self.fft_configs:
            self.register_buffer(
                f"win_{n_fft}",
                torch.hann_window(win, periodic=True, dtype=torch.float32),
                persistent=False,
            )

    @torch.no_grad()
    def synthesize(self, log_mel: torch.Tensor, f0_hz: torch.Tensor) -> torch.Tensor:
        self.vocoder.eval()
        return self.vocoder(log_mel, f0_hz)

    def forward(
        self,
        pred_log_mel: torch.Tensor,
        target_log_mel: torch.Tensor,
        f0_hz: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute `(mr_stft_loss, mel_cycle_loss)` in pure FP32 outside AMP autocast."""
        with torch.amp.autocast("cuda", enabled=False):
            p_mel32 = pred_log_mel.float()
            t_mel32 = target_log_mel.float()
            f0_32 = f0_hz.float()

            self.vocoder.eval()
            wav_pred = self.vocoder(p_mel32, f0_32)
            with torch.no_grad():
                wav_tgt = self.vocoder(t_mel32, f0_32)

            stft_loss = torch.zeros((), device=p_mel32.device, dtype=torch.float32)
            for n_fft, hop, win in self.fft_configs:
                w = getattr(self, f"win_{n_fft}").float()
                sp_p = torch.stft(wav_pred, n_fft, hop, win, w, center=True, return_complex=True)
                sp_t = torch.stft(wav_tgt, n_fft, hop, win, w, center=True, return_complex=True)
                mag_p = torch.sqrt(sp_p.real.pow(2) + sp_p.imag.pow(2) + 1e-9)
                mag_t = torch.sqrt(sp_t.real.pow(2) + sp_t.imag.pow(2) + 1e-9)
                sc = torch.linalg.vector_norm(mag_t - mag_p) / (torch.linalg.vector_norm(mag_t) + 1e-7)
                log_l1 = F.l1_loss(torch.log(mag_p + 1e-5), torch.log(mag_t + 1e-5))
                stft_loss = stft_loss + (sc + log_l1) / float(len(self.fft_configs))

            mel_re_pred = self.mel_reanalyzer(wav_pred)
            with torch.no_grad():
                mel_re_tgt = self.mel_reanalyzer(wav_tgt)
            cycle_loss = F.l1_loss(mel_re_pred, mel_re_tgt)
            return stft_loss, cycle_loss
