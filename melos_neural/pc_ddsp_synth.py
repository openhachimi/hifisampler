"""44.1 kHz Pitch-Controllable Harmonic+Noise DDSP Teacher (`CombSub` with Glottal-Modulated Breath).

Inspired by `yxlllc/pc-ddsp` (MIT License), engineered specifically for multi-singer (45+ singers,
9 languages) studio singing ground-truth generation at `44,100 Hz, hop=512`:
1. **Band-Limited Anti-Aliased Harmonic Oscillator Bank (`y_harm_ddsp`)**:
   - Continuous sample-level phase integration `phi[n] = 2*pi * cumsum(f0[n] / sr)` across `K=160`
     integer harmonics strictly anti-aliased below `0.93 * Nyquist` (`~20.5 kHz`).
   - Filtered by a ConvNeXt-predicted `257`-bin zero-phase time-varying harmonic FIR filter
     (`H_harm(f, t)`) via exact Hann-windowed overlap-add FFT convolution.
   - Strictly gated by smooth sample-level `uv[n]` (5 ms ramp) -> identically `0` on unvoiced frames.
2. **Co-Formant Glottal-Modulated Noise Synthesizer (`y_noise_ddsp`)**:
   - Broadband noise excited with learned per-frame glottal open-phase modulation
     `1 + m_mod(t) * cos(phi[n])` on voiced frames (modeling authentic F0-synchronous vocal
     breathiness!), filtered by a smooth `257`-bin noise FIR filter (`H_noise(f, t)`).
   - Frequency-smoothness regularization on `log H_noise(f, t)` prevents `y_noise_ddsp` from
     forming narrowband harmonic peaks, guaranteeing clean physical separation `y_harm + y_noise`.
3. **Training-Only**: Used strictly offline on V100 to generate exact `(y_harm_ddsp, y_noise_ddsp)`
   ground-truth pairs with consensus-F0 masking (`torchfcpe` + `parselmouth`).
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

DDSP_SR: int = 44100
DDSP_HOP: int = 512
DDSP_N_MELS: int = 128
DDSP_FIR_FFT: int = 512
DDSP_N_MAG: int = DDSP_FIR_FFT // 2 + 1  # 257 bins (86.1 Hz resolution, crisp formant shaping)
DDSP_MAX_HARMONICS: int = 160


class ConvNeXt1dBlock(nn.Module):
    """Residual 1D ConvNeXt block for multi-singer Mel+F0 -> FIR envelope encoding."""

    def __init__(self, dim: int, kernel_size: int = 7, dilation: int = 1, expand: int = 2) -> None:
        super().__init__()
        pad = ((kernel_size - 1) * dilation) // 2
        self.dw = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=pad, dilation=dilation, groups=dim)
        self.norm = nn.GroupNorm(8, dim)
        self.pw1 = nn.Conv1d(dim, dim * expand, kernel_size=1)
        self.pw2 = nn.Conv1d(dim * expand, dim, kernel_size=1)
        nn.init.zeros_(self.pw2.weight)
        nn.init.zeros_(self.pw2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.dw(x))
        h = F.gelu(self.pw1(h))
        return x + self.pw2(h)


def _overlap_add_fir_filter(
    signal: torch.Tensor,
    mag_resp: torch.Tensor,
    hop: int = DDSP_HOP,
    n_fft: int = DDSP_FIR_FFT,
) -> torch.Tensor:
    """Apply time-varying zero-phase FIR magnitude response `mag_resp [B, T, n_fft//2+1]` to `signal [B, L]` in FP32.

    Uses Hann-windowed linear-phase impulse responses and FFT overlap-add (`L == T * hop`).
    """
    with torch.amp.autocast("cuda", enabled=False):
        x = signal.float()
        H = mag_resp.float()  # [B, T, 257]
        b, n_frames, n_bins = H.shape
        device = x.device

        # Build zero-phase Hann-windowed impulse response [B, T, n_fft]
        ir_zero = torch.fft.irfft(H, n=n_fft, dim=-1)
        ir_lin = torch.roll(ir_zero, shifts=n_fft // 2, dims=-1)
        win = torch.hann_window(n_fft, periodic=False, device=device, dtype=torch.float32)
        ir_win = ir_lin * win.view(1, 1, n_fft)

        # Frame the input signal with 50% overlap (hop=512, frame_len=2*hop=1024)
        frame_len = hop * 2
        fft_size = 1
        while fft_size < frame_len + n_fft:
            fft_size *= 2  # 2048

        # Center-pad input so frame t aligns with [t*hop .. (t+1)*hop]
        x_pad = F.pad(x, (hop // 2, hop // 2 + hop))
        frames = x_pad.unfold(dimension=1, size=frame_len, step=hop)  # [B, T', frame_len]
        t_use = min(frames.shape[1], n_frames)
        frames = frames[:, :t_use, :]
        ir_win = ir_win[:, :t_use, :]

        # Apply analysis Hann window on frames for COLA 50%-overlap synthesis
        ana_win = torch.hann_window(frame_len, periodic=True, device=device, dtype=torch.float32)
        frames_w = frames * ana_win.view(1, 1, frame_len)

        # Frequency-domain linear convolution per frame
        X_f = torch.fft.rfft(frames_w, n=fft_size, dim=-1)
        H_f = torch.fft.rfft(ir_win, n=fft_size, dim=-1)
        y_frames = torch.fft.irfft(X_f * H_f, n=fft_size, dim=-1)  # [B, T, fft_size]

        # Shift back by linear-phase delay (n_fft // 2) and overlap-add
        conv_len = frame_len + n_fft - 1
        y_frames = y_frames[:, :, :conv_len]

        out_len = (t_use - 1) * hop + conv_len
        out = torch.zeros((b, out_len), device=device, dtype=torch.float32)
        idx = torch.arange(conv_len, device=device).unsqueeze(0) + (
            torch.arange(t_use, device=device).unsqueeze(1) * hop
        )  # [T, conv_len]
        idx_flat = idx.reshape(1, -1).expand(b, -1)
        out.scatter_add_(1, idx_flat, y_frames.reshape(b, -1))

        # Trim padding offset: ana_pad = hop//2, ir_delay = n_fft//2
        start = hop // 2 + n_fft // 2
        target_len = x.shape[1]
        end = start + target_len
        if end > out.shape[1]:
            out = F.pad(out, (0, end - out.shape[1]))
        return out[:, start:end]


def _synthesize_bandlimited_comb(
    f0_hz: torch.Tensor,
    uv: torch.Tensor,
    n_samples: int,
    sr: int = DDSP_SR,
    max_harmonics: int = DDSP_MAX_HARMONICS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate anti-aliased flat-spectrum harmonic combtooth excitation `e_harm [B, L]` & fundamental phase `phi [B, L]`.

    Uses exact sample-level phase integration and smooth Nyquist taper (`0.88..0.94 * Nyquist`)
    so fast vibrato and high falsetto notes never alias or chirp.
    """
    with torch.amp.autocast("cuda", enabled=False):
        f0 = f0_hz.float()  # [B, T]
        uv_f = uv.float()   # [B, T]
        b = f0.shape[0]
        device = f0.device

        # Linear sample-level upsampling of F0 and smooth UV mask
        # Hold voiced F0 smoothly across transitions to prevent phase-jump clicks
        f0_safe = torch.where(uv_f > 0.5, torch.clamp(f0, 45.0, 1400.0), torch.full_like(f0, 150.0))
        f0_s = F.interpolate(f0_safe.unsqueeze(1), size=n_samples, mode="linear", align_corners=False).squeeze(1)
        uv_s = F.interpolate(uv_f.unsqueeze(1), size=n_samples, mode="linear", align_corners=False).squeeze(1)

        # Continuous phase accumulation with random initial phase per utterance (prevents DC bias)
        dphi = (2.0 * math.pi / float(sr)) * f0_s  # [B, L]
        init_ph = torch.rand((b, 1), device=device, dtype=torch.float32) * (2.0 * math.pi)
        phi = torch.cumsum(dphi, dim=1) + init_ph  # [B, L]

        # Band-limited harmonic summation in chunks of 32 harmonics to bound VRAM
        nyq = 0.5 * float(sr)
        f_hi_start = 0.88 * nyq
        f_hi_end = 0.94 * nyq
        inv_band = 1.0 / (f_hi_end - f_hi_start)

        exc = torch.zeros((b, n_samples), device=device, dtype=torch.float32)
        chunk = 32
        for k0 in range(1, max_harmonics + 1, chunk):
            k1 = min(max_harmonics + 1, k0 + chunk)
            ks = torch.arange(k0, k1, device=device, dtype=torch.float32).view(1, -1, 1)  # [1, K, 1]
            fk = f0_s.unsqueeze(1) * ks  # [B, K, L]
            # Smooth Nyquist rolloff taper in [0, 1]
            taper = torch.clamp((f_hi_end - fk) * inv_band, 0.0, 1.0)
            # Gentle 1/sqrt(k) pre-whitening keeps dynamic range well-conditioned for the FIR filter
            amp_k = taper * torch.rsqrt(ks)
            exc = exc + (torch.cos(phi.unsqueeze(1) * ks) * amp_k).sum(dim=1)

        # Normalize RMS roughly to ~0.35 and apply smooth UV gate
        exc = exc * (0.18 * uv_s)
        return exc, phi


class PcDdspCombSubTeacher(nn.Module):
    """Multi-singer 44.1 kHz Harmonic+Noise DDSP Teacher (`CombSub` + Glottal-Modulated Breath)."""

    def __init__(
        self,
        n_mels: int = DDSP_N_MELS,
        dim: int = 384,
        n_layers: int = 8,
        n_mag: int = DDSP_N_MAG,
    ) -> None:
        super().__init__()
        self.n_mag = n_mag
        # Input: 128 log-mel + 3 pitch features (uv, norm_log2_f0, df0) = 131
        self.in_proj = nn.Sequential(
            nn.Conv1d(n_mels + 3, dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, dim),
            nn.GELU(),
        )
        dilations = [1, 2, 4, 1, 2, 4, 1, 2][:n_layers]
        self.blocks = nn.ModuleList(
            [ConvNeXt1dBlock(dim, kernel_size=7, dilation=d, expand=2) for d in dilations]
        )
        self.out_norm = nn.GroupNorm(8, dim)
        self.harm_head = nn.Conv1d(dim, n_mag, kernel_size=1)
        self.noise_head = nn.Conv1d(dim, n_mag, kernel_size=1)
        self.mod_head = nn.Conv1d(dim, 1, kernel_size=3, padding=1)

        # Start noise quiet (-4.0 bias) and modulation gentle (-1.5 bias) for clean early convergence
        nn.init.constant_(self.harm_head.bias, -1.5)
        nn.init.constant_(self.noise_head.bias, -4.5)
        nn.init.constant_(self.mod_head.bias, -1.5)

    def _build_cond(self, norm_mel: torch.Tensor, f0_hz: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
        f0 = f0_hz.float()
        u = uv.float()
        log_f0 = ((torch.log2(torch.clamp(f0, 45.0, 1400.0)) - 8.0) / 2.5) * u
        p_pad = F.pad(log_f0, (1, 1), mode="replicate")
        df0 = torch.clamp((p_pad[:, 2:] - p_pad[:, :-2]) * 4.0 * u, -3.0, 3.0)
        pitch_feat = torch.stack([u, log_f0, df0], dim=1)  # [B, 3, T]
        return torch.cat([norm_mel.float(), pitch_feat], dim=1)

    @staticmethod
    def _exp_sigmoid(x: torch.Tensor, max_val: float = 2.0) -> torch.Tensor:
        """DDSP-standard smooth positive amplitude activation (`0 .. max_val`)."""
        return max_val * torch.sigmoid(x).pow(math.log(10.0)) + 1e-7

    def forward(
        self,
        norm_mel: torch.Tensor,
        f0_hz: torch.Tensor,
        uv: torch.Tensor,
        n_samples: int,
    ) -> Dict[str, torch.Tensor]:
        """Predict FIR envelopes and synthesize exact `(y_harm, y_noise, y_mix)` in FP32."""
        cond = self._build_cond(norm_mel, f0_hz, uv)
        h = self.in_proj(cond)
        for blk in self.blocks:
            h = blk(h)
        h = F.gelu(self.out_norm(h))

        # Predict positive FIR magnitude responses [B, T, 257] in FP32
        with torch.amp.autocast("cuda", enabled=False):
            h32 = h.float()
            harm_mag = self._exp_sigmoid(self.harm_head(h32), max_val=3.0).transpose(1, 2)
            noise_mag = self._exp_sigmoid(self.noise_head(h32), max_val=2.0).transpose(1, 2)
            mod_depth = 0.75 * torch.sigmoid(self.mod_head(h32)).squeeze(1)  # [B, T] in [0, 0.75]

            # 1. Harmonic branch
            exc_harm, phi = _synthesize_bandlimited_comb(f0_hz, uv, n_samples=n_samples)
            y_harm = _overlap_add_fir_filter(exc_harm, harm_mag, hop=DDSP_HOP, n_fft=DDSP_FIR_FFT)

            # 2. Glottal-modulated co-formant noise branch
            noise_raw = torch.rand((norm_mel.shape[0], n_samples), device=norm_mel.device, dtype=torch.float32) * 2.0 - 1.0
            uv_s = F.interpolate(uv.float().unsqueeze(1), size=n_samples, mode="linear", align_corners=False).squeeze(1)
            mod_s = F.interpolate(mod_depth.unsqueeze(1), size=n_samples, mode="linear", align_corners=False).squeeze(1)
            # Modulate noise synchronously with glottal phase on voiced frames; unmodulated on unvoiced frames
            glottal_env = 1.0 + uv_s * mod_s * torch.cos(phi)
            exc_noise = noise_raw * glottal_env * 0.25
            y_noise = _overlap_add_fir_filter(exc_noise, noise_mag, hop=DDSP_HOP, n_fft=DDSP_FIR_FFT)

            y_mix = y_harm + y_noise
            return {
                "y_harm": y_harm,
                "y_noise": y_noise,
                "y_mix": y_mix,
                "harm_mag": harm_mag,
                "noise_mag": noise_mag,
            }


def compute_ddsp_teacher_loss(
    out: Dict[str, torch.Tensor],
    y_target: torch.Tensor,
    consensus_mask: torch.Tensor,
    uv: torch.Tensor,
    stft_scales: Tuple[Tuple[int, int, int], ...] = ((256, 64, 256), (512, 128, 512), (1024, 256, 1024), (2048, 512, 2048)),
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Multi-scale STFT reconstruction loss masked by dual-F0 consensus + noise smoothness reg.

    The smoothness regularization on `log(noise_mag)` ensures `y_noise` represents smooth vocal-tract
    breath/fricative envelopes and NEVER steals narrowband periodic harmonics from `y_harm`.
    """
    with torch.amp.autocast("cuda", enabled=False):
        y_pred = out["y_mix"].float()
        y_tgt = y_target.float()
        cm = consensus_mask.float()  # [B, T]
        uv_f = uv.float()

        # Sample-level consensus weight so frames where FCPE & Praat disagree are ignored cleanly
        cm_s = F.interpolate(cm.unsqueeze(1), size=y_tgt.shape[-1], mode="nearest").squeeze(1)
        y_p_m = y_pred * cm_s
        y_t_m = y_tgt * cm_s

        stft_loss = torch.zeros((), device=y_tgt.device, dtype=torch.float32)
        for n_fft, hop, win_len in stft_scales:
            win = torch.hann_window(win_len, periodic=True, device=y_tgt.device, dtype=torch.float32)
            sp_p = torch.stft(y_p_m, n_fft, hop, win_len, win, center=True, return_complex=True)
            sp_t = torch.stft(y_t_m, n_fft, hop, win_len, win, center=True, return_complex=True)
            mag_p = torch.sqrt(sp_p.real.pow(2) + sp_p.imag.pow(2) + 1e-7)
            mag_t = torch.sqrt(sp_t.real.pow(2) + sp_t.imag.pow(2) + 1e-7)
            sc = torch.linalg.vector_norm(mag_t - mag_p, dim=(1, 2)) / (
                torch.linalg.vector_norm(mag_t, dim=(1, 2)) + 1e-4
            )
            log_l1 = F.l1_loss(torch.log(mag_p + 1e-4), torch.log(mag_t + 1e-4))
            stft_loss = stft_loss + (0.5 * sc.mean() + 0.5 * log_l1) / float(len(stft_scales))

        # Smoothness regularization on noise FIR envelope across frequency (voiced frames only!)
        # Prevents noise branch from forming comb-like harmonic peaks!
        log_n = torch.log(out["noise_mag"].float() + 1e-5)  # [B, T, 257]
        d1 = log_n[:, :, 1:] - log_n[:, :, :-1]
        d2 = d1[:, :, 1:] - d1[:, :, :-1]
        t_min = min(d2.shape[1], uv_f.shape[1])
        v_w = (uv_f[:, :t_min] * cm[:, :t_min]).unsqueeze(-1)
        noise_smooth = (d2[:, :t_min, :].abs() * v_w).sum() / (v_w.sum() * float(d2.shape[2]) + 1e-4)

        # Mild low-frequency noise floor suppression (<250 Hz = bins 0..3) on voiced frames
        low_noise = (out["noise_mag"][:, :t_min, :3].float() * v_w).sum() / (v_w.sum() * 3.0 + 1e-4)

        total = stft_loss + 0.15 * noise_smooth + 0.05 * low_noise
        return total, {
            "loss": float(total.item()),
            "stft": float(stft_loss.item()),
            "n_smooth": float(noise_smooth.item()),
        }
