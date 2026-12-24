"""Stage 1 V100 Trainer for Route A: `MelosHnsepTransientNet` (`neural/melos-hnsep.onnx`).

100% Apache-2.0 clean supervision (ZERO `hnsep_240512` loading or distillation):
- **75% Combinatorial Dynamic Remix + UTAU Wild Voicebank Degradation Augmentation**:
  - Combines clean SMS harmonic stems (+ 15% on-the-fly analytical Fant-LF glottal pulses),
    real studio `<AP>`/`Breathy_Group`/fricative stems, and 1.45 ms HPSS plosive bursts with
    exact sample-level waveform ground truth `y_mix = y_harm + y_breath + y_trans`.
  - Covers full 3-way mix (`HNR in [-6, +32] dB`), pure vowel (`y_trans = 0`), unvoiced
    consonant (`y_harm = 0`), and clean harmonic (`y_breath = 0`) regimes, plus UTAU
    degradations (`-30..0 dBFS` scaling, `50/60 Hz` hum, `11/16 kHz` low-pass, 12/16-bit
    quantization noise, soft clipping, gentle coherent spectral tilt).
- **25% Untouched Real Studio Recording Consistency + Frozen `PC-NSF-HiFiGAN` `Hb`-Sweep**:
  - Enforces inter-harmonic valley nulling on `S_harm` and harmonic peak rejection on `S_breath`
    on untouched real human singing, phoneme-anchored `trans_gate` vowel/plosive consistency,
    and frozen `PC-NSF-HiFiGAN` `Hb=0.30 / Hb=1.60` perceptual stability.
- **Volta V100 (SM70) FP16 + GradScaler Discipline**:
  - All STFT/ISTFT, complex magnitudes, `log(clamp(..., 1e-9))`, 4-scale STFT losses,
    valley losses, and frozen `PC-NSF-HiFiGAN` run strictly inside `autocast(enabled=False)` FP32.
  - EMA (0.999), cosine LR schedule with warmup, resume-safe atomic `.tmp -> os.replace` saves.
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.signal
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from melos_neural.dsp_compat import (
    MELOS_HOP_SIZE,
    MELOS_SR,
    TorchMelosMel,
    _load_frozen_pc_nsf_generator,
)
from melos_neural.hnsep_transient_model import (
    HNSEP_HOP_SIZE,
    HNSEP_N_FFT,
    HNSEP_N_FREQ,
    MelosHnsepTransientNet,
    complex_mask_mul,
    count_parameters,
    hnsep_masks_to_waveforms,
    waveform_to_hnsep_stft,
)
from melos_neural.preprocess_hnsep import (
    synthesize_fant_lf_harmonic_np,
    unpack_wav_int16,
)


def _atomic_torch_save(obj: object, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp.{os.getpid()}")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, target_path)


def _load_sharded_list(folder: Path) -> List[dict]:
    items: List[dict] = []
    for p in sorted(glob.glob(str(folder / "*.pt"))):
        chunk = torch.load(p, map_location="cpu", weights_only=False)
        if isinstance(chunk, list):
            items.extend(chunk)
    return items


def _crop_or_tile_1d(wav: np.ndarray, target_len: int, rng: np.random.Generator, tile: bool = False) -> np.ndarray:
    n = wav.shape[0]
    if n == 0:
        return np.zeros(target_len, dtype=np.float32)
    if n >= target_len:
        st = int(rng.integers(0, n - target_len + 1))
        return wav[st : st + target_len].astype(np.float32, copy=True)
    if not tile:
        out = np.zeros(target_len, dtype=np.float32)
        st = int(rng.integers(0, max(1, target_len - n + 1)))
        out[st : st + n] = wav
        return out
    # Crossfaded tiling for short breath/fricative clips
    fade = min(256, n // 4)
    out = np.zeros(target_len, dtype=np.float32)
    pos = 0
    while pos < target_len:
        seg = wav if (rng.random() < 0.7) else wav[::-1].copy()
        rem = target_len - pos
        take = min(n, rem)
        if pos > 0 and fade > 4 and take > fade:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            out[pos : pos + fade] = out[pos : pos + fade] * (1.0 - ramp) + seg[:fade] * ramp
            out[pos + fade : pos + take] = seg[fade:take]
        else:
            out[pos : pos + take] = seg[:take]
        step = max(1, n - fade)
        pos += step
    return out


def _apply_coherent_tilt_np(
    stems: List[np.ndarray],
    rng: np.random.Generator,
) -> List[np.ndarray]:
    """Apply identical gentle 1st-order pre/de-emphasis tilt across all stems to preserve exact sum."""
    alpha = float(rng.uniform(-0.35, 0.35))
    b = np.array([1.0, -alpha], dtype=np.float32)
    return [scipy.signal.lfilter(b, [1.0], s).astype(np.float32) for s in stems]


def _apply_coherent_lowpass_np(
    stems: List[np.ndarray],
    cutoff_hz: float,
    sr: int = MELOS_SR,
) -> List[np.ndarray]:
    """Simulate 11/16 kHz bandwidth-limited UTAU voicebank coherently across all stems."""
    wn = min(0.95, max(0.15, cutoff_hz / (0.5 * float(sr))))
    sos = scipy.signal.butter(4, wn, btype="low", output="sos")
    return [scipy.signal.sosfilt(sos, s).astype(np.float32) for s in stems]


class RouteAHnsepDataset(Dataset):
    """75% combinatorial Apache-2.0 dynamic remix + 25% untouched real studio recordings."""

    def __init__(
        self,
        data_dir: str | Path,
        crop_samples: int = 88064,
        is_val: bool = False,
        real_ratio: float = 0.25,
        epoch_size: int = 24000,
    ) -> None:
        super().__init__()
        self.data_dir = Path(data_dir)
        self.crop_samples = crop_samples
        self.n_frames = crop_samples // HNSEP_HOP_SIZE + 1
        self.is_val = is_val
        self.real_ratio = real_ratio

        sfx = "val" if is_val else "train"
        self.harm_bank = _load_sharded_list(self.data_dir / f"harm_{sfx}")
        self.breath_bank = _load_sharded_list(self.data_dir / f"breath_{sfx}")
        self.trans_bank = _load_sharded_list(self.data_dir / f"trans_{sfx}")
        self.real_bank = _load_sharded_list(self.data_dir / f"real_{sfx}")

        if not self.harm_bank or not self.breath_bank:
            raise RuntimeError(
                f"Incomplete Route A Stage 0 banks in {self.data_dir}: "
                f"harm={len(self.harm_bank)}, breath={len(self.breath_bank)}, "
                f"trans={len(self.trans_bank)}, real={len(self.real_bank)}"
            )
        self.epoch_size = min(len(self.real_bank) * 2, 512) if is_val else epoch_size
        print(
            f"[RouteA-Data] {'Val' if is_val else 'Train'}: "
            f"harm={len(self.harm_bank)} breath={len(self.breath_bank)} "
            f"trans={len(self.trans_bank)} real={len(self.real_bank)} (len={self.epoch_size})",
            flush=True,
        )

    def __len__(self) -> int:
        return self.epoch_size

    def _build_remix(self, rng: np.random.Generator) -> Tuple[np.ndarray, ...]:
        L = self.crop_samples
        T = self.n_frames

        # Choose regime: 55% full 3-way, 20% pure vowel+breath, 15% unvoiced/breath+plosive, 10% clean harmonic
        roll = float(rng.random())
        if roll < 0.55:
            regime = "full"
        elif roll < 0.75:
            regime = "no_trans"
        elif roll < 0.90:
            regime = "unvoiced"
        else:
            regime = "clean_harm"

        # 1. Harmonic stem (85% SMS bank, 15% analytical Fant-LF pulse train)
        if regime == "unvoiced":
            y_h = np.zeros(L, dtype=np.float32)
            f0 = np.zeros(T, dtype=np.float32)
        elif rng.random() < 0.15:
            y_h, f0 = synthesize_fant_lf_harmonic_np(L, rng, sr=MELOS_SR)
        else:
            rec_h = self.harm_bank[int(rng.integers(0, len(self.harm_bank)))]
            raw_h = unpack_wav_int16(rec_h["wav_i16"], float(rec_h["scale"]))
            f0_full = rec_h["f0"].astype(np.float32)
            if raw_h.shape[0] >= L:
                st_s = int(rng.integers(0, raw_h.shape[0] - L + 1))
                y_h = raw_h[st_s : st_s + L].copy()
                f0_st = st_s // HNSEP_HOP_SIZE
                f0 = np.zeros(T, dtype=np.float32)
                avail_f = min(T, max(0, f0_full.shape[0] - f0_st))
                if avail_f > 0:
                    f0[:avail_f] = f0_full[f0_st : f0_st + avail_f]
            else:
                y_h = np.zeros(L, dtype=np.float32)
                y_h[: raw_h.shape[0]] = raw_h
                f0 = np.zeros(T, dtype=np.float32)
                avail_f = min(T, f0_full.shape[0])
                f0[:avail_f] = f0_full[:avail_f]

        # 2. Breath / fricative stem
        if regime == "clean_harm":
            y_b = np.zeros(L, dtype=np.float32)
        else:
            rec_b = self.breath_bank[int(rng.integers(0, len(self.breath_bank)))]
            raw_b = unpack_wav_int16(rec_b["wav_i16"], float(rec_b["scale"]))
            y_b = _crop_or_tile_1d(raw_b, L, rng, tile=True)
            # Target realistic HNR in [-6, +32] dB relative to harmonic RMS
            h_rms = float(np.sqrt(np.mean(y_h * y_h) + 1e-10))
            b_rms = float(np.sqrt(np.mean(y_b * y_b) + 1e-10))
            if regime == "unvoiced":
                target_b_rms = float(rng.uniform(0.02, 0.14))
            else:
                hnr_db = float(rng.uniform(-6.0, 32.0))
                target_b_rms = max(h_rms, 0.03) * (10.0 ** (-hnr_db / 20.0))
            y_b = y_b * np.float32(target_b_rms / max(b_rms, 1e-6))

        # 3. Plosive / affricate bursts (0..4 clips placed at exact sample offsets)
        y_t = np.zeros(L, dtype=np.float32)
        t_gate = np.zeros(T, dtype=np.float32)
        if regime in ("full", "unvoiced") and self.trans_bank:
            n_bursts = int(rng.integers(1, 5))
            ref_amp = max(float(np.max(np.abs(y_h))), float(np.max(np.abs(y_b))), 0.08)
            for _ in range(n_bursts):
                rec_t = self.trans_bank[int(rng.integers(0, len(self.trans_bank)))]
                clip_t = unpack_wav_int16(rec_t["wav_i16"], float(rec_t["scale"]))
                clen = clip_t.shape[0]
                if clen < 64 or clen >= L:
                    continue
                pk = float(np.max(np.abs(clip_t)))
                if pk < 1e-6:
                    continue
                target_pk = ref_amp * float(rng.uniform(0.25, 1.35))
                clip_t = clip_t * np.float32(target_pk / pk)
                pos = int(rng.integers(256, L - clen - 256))
                y_t[pos : pos + clen] += clip_t
                # Mark active burst frames around peak energy of the clip
                abs_c = np.abs(clip_t)
                active_idx = np.where(abs_c >= 0.12 * float(np.max(abs_c)))[0]
                if active_idx.size > 0:
                    s_lo = pos + int(active_idx[0])
                    s_hi = pos + int(active_idx[-1])
                    f_lo = max(0, (s_lo - 256) // HNSEP_HOP_SIZE)
                    f_hi = min(T, (s_hi + 512) // HNSEP_HOP_SIZE + 1)
                    t_gate[f_lo:f_hi] = 1.0

        # 4. UTAU wild voicebank degradation augmentations (train only)
        if not self.is_val:
            if rng.random() < 0.25:
                # 50/60 Hz mains hum + low room rumble -> belongs to breath/noise residual
                hum_f = 50.0 if rng.random() < 0.5 else 60.0
                t_arr = np.arange(L, dtype=np.float32) / float(MELOS_SR)
                ph = float(rng.uniform(0.0, 2.0 * math.pi))
                hum_amp = float(rng.uniform(0.0005, 0.006))
                y_b = y_b + (
                    hum_amp * np.sin(2.0 * math.pi * hum_f * t_arr + ph)
                    + 0.35 * hum_amp * np.sin(4.0 * math.pi * hum_f * t_arr + 2.0 * ph)
                ).astype(np.float32)
            if rng.random() < 0.15:
                # Light quantization / mic self-noise floor -> breath residual
                q_std = float(10.0 ** rng.uniform(-4.5, -3.0))
                y_b = y_b + rng.standard_normal(L).astype(np.float32) * np.float32(q_std)
            if rng.random() < 0.20:
                # Bandwidth-limited 11/16 kHz old UTAU bank (applied coherently so sum stays exact!)
                cutoff = float(rng.uniform(5500.0, 11000.0))
                y_h, y_b, y_t = _apply_coherent_lowpass_np([y_h, y_b, y_t], cutoff)
            if rng.random() < 0.20:
                y_h, y_b, y_t = _apply_coherent_tilt_np([y_h, y_b, y_t], rng)

        # Global loudness scaling (-30 .. 0 dBFS) preserving exact linear conservation
        y_mix = y_h + y_b + y_t
        peak = float(np.max(np.abs(y_mix)))
        if peak > 1e-6:
            target_db = float(rng.uniform(-28.0, -1.0)) if not self.is_val else -6.0
            gain = float(10.0 ** (target_db / 20.0)) / peak
            y_h = (y_h * gain).astype(np.float32)
            y_b = (y_b * gain).astype(np.float32)
            y_t = (y_t * gain).astype(np.float32)
            y_mix = (y_h + y_b + y_t).astype(np.float32)

        # Optional mild hot-mic soft clipping on mix (update y_b by tiny clipping residual so conservation holds)
        if not self.is_val and rng.random() < 0.12 and peak > 1e-4:
            drive = float(rng.uniform(1.1, 2.2))
            y_clip = (np.tanh(y_mix * drive) / drive).astype(np.float32)
            y_b = (y_b + (y_clip - y_mix)).astype(np.float32)
            y_mix = y_clip

        plosive_mask = t_gate.copy()
        vowel_mask = ((f0 >= 60.0).astype(np.float32) * (1.0 - plosive_mask)).astype(np.float32)
        return y_mix, y_h, y_b, y_t, t_gate, f0, np.float32(0.0), plosive_mask, vowel_mask

    def _build_real(self, idx: int, rng: np.random.Generator) -> Tuple[np.ndarray, ...]:
        L = self.crop_samples
        T = self.n_frames
        rec = self.real_bank[idx % len(self.real_bank)]
        raw = unpack_wav_int16(rec["wav_i16"], float(rec["scale"]))
        f0_full = rec["f0"].astype(np.float32)
        pm_full = rec["plosive_mask"].astype(np.float32)
        vm_full = rec["vowel_mask"].astype(np.float32)

        if raw.shape[0] >= L:
            st = int(rng.integers(0, raw.shape[0] - L + 1)) if not self.is_val else 0
            y_mix = raw[st : st + L].copy()
            f_st = st // HNSEP_HOP_SIZE
        else:
            y_mix = np.zeros(L, dtype=np.float32)
            y_mix[: raw.shape[0]] = raw
            f_st = 0

        f0 = np.zeros(T, dtype=np.float32)
        pm = np.zeros(T, dtype=np.float32)
        vm = np.zeros(T, dtype=np.float32)
        avail = min(T, max(0, f0_full.shape[0] - f_st))
        if avail > 0:
            f0[:avail] = f0_full[f_st : f_st + avail]
            pm[:avail] = pm_full[f_st : f_st + avail]
            vm[:avail] = vm_full[f_st : f_st + avail]

        if not self.is_val:
            gain = float(10.0 ** (rng.uniform(-18.0, 0.0) / 20.0))
            peak = float(np.max(np.abs(y_mix)))
            if peak > 1e-6:
                y_mix = (y_mix * min(gain / peak, 2.0)).astype(np.float32)

        zeros_w = np.zeros(L, dtype=np.float32)
        zeros_t = np.zeros(T, dtype=np.float32)
        return y_mix, zeros_w, zeros_w, zeros_w, zeros_t, f0, np.float32(1.0), pm, vm

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        seed = (idx + 90001) if self.is_val else None
        rng = np.random.default_rng(seed)
        use_real = bool(self.real_bank) and (
            (idx % 4 == 3) if self.is_val else (float(rng.random()) < self.real_ratio)
        )
        tup = self._build_real(idx, rng) if use_real else self._build_remix(rng)
        return tuple(torch.as_tensor(x, dtype=torch.float32) for x in tup)


class MultiResComplexStftLoss(nn.Module):
    """4-scale Mixture-Normalized Complex + Log-Magnitude + Spectral Convergence STFT loss in FP32.

    Normalizes both `pred` and `target` by `ref_wav` (the mixture) RMS before STFT so losses stay
    strictly loudness-invariant across `-30..0 dBFS` AND bounded `O(1)` even when a target stem is
    identically zero (e.g. `unvoiced` with `y_harm_gt == 0` or `clean_harm` with `y_breath_gt == 0`).
    """

    def __init__(self, scales: Tuple[Tuple[int, int, int], ...] = ((256, 64, 256), (512, 128, 512), (1024, 256, 1024), (2048, 512, 2048))) -> None:
        super().__init__()
        self.scales = scales
        for n_fft, _, win in scales:
            self.register_buffer(
                f"win_{n_fft}",
                torch.hann_window(win, periodic=True, dtype=torch.float32),
                persistent=False,
            )

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        ref_wav: Optional[torch.Tensor] = None,
        scale_weights: Optional[Tuple[float, ...]] = None,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            p32 = pred.float()
            t32 = target.float()
            ref = ref_wav.float() if ref_wav is not None else t32
            # Per-utterance RMS normalization anchored to mixture (never divides by 0 on silent stems!)
            rms = torch.sqrt(ref.pow(2).mean(dim=-1, keepdim=True) + 1e-8)
            p_n = p32 / rms
            t_n = t32 / rms
            r_n = ref / rms

            weights = scale_weights or tuple(1.0 / len(self.scales) for _ in self.scales)
            total = torch.zeros((), device=p32.device, dtype=torch.float32)
            for (n_fft, hop, win), w_s in zip(self.scales, weights):
                if w_s <= 0.0:
                    continue
                window = getattr(self, f"win_{n_fft}").float()
                sp_p = torch.stft(p_n, n_fft, hop, win, window, center=True, return_complex=True)
                sp_t = torch.stft(t_n, n_fft, hop, win, window, center=True, return_complex=True)
                with torch.no_grad():
                    sp_r = torch.stft(r_n, n_fft, hop, win, window, center=True, return_complex=True)
                    mag_r = torch.sqrt(sp_r.real.pow(2) + sp_r.imag.pow(2) + 1e-10)
                    r_mean = mag_r.mean(dim=(1, 2), keepdim=True) + 1e-3
                    r_frob = torch.linalg.vector_norm(mag_r, dim=(1, 2)) + 1e-3

                mag_p = torch.sqrt(sp_p.real.pow(2) + sp_p.imag.pow(2) + 1e-10)
                mag_t = torch.sqrt(sp_t.real.pow(2) + sp_t.imag.pow(2) + 1e-10)

                # Mixture-normalized complex L1 preserves exact linear phase slope without 0-target explosion
                ri_l1 = (torch.abs(sp_p.real - sp_t.real) + torch.abs(sp_p.imag - sp_t.imag)) / r_mean
                log_l1 = torch.abs(torch.log(mag_p + 1e-3) - torch.log(mag_t + 1e-3))
                sc = torch.linalg.vector_norm(mag_t - mag_p, dim=(1, 2)) / r_frob
                total = total + float(w_s) * (0.45 * ri_l1.mean() + 0.35 * log_l1.mean() + 0.20 * sc.mean())
            return total


class InterHarmonicValleyLoss(nn.Module):
    """Vectorized FP32 harmonic comb purity loss:
    - Penalizes residual noise at inter-harmonic valleys `(k + 0.5) * f0` inside `S_harm`;
    - Penalizes leaked harmonic peaks `k * f0` inside `S_breath`.
    """

    def __init__(self, sr: int = MELOS_SR, n_fft: int = HNSEP_N_FFT) -> None:
        super().__init__()
        freqs = torch.arange(HNSEP_N_FREQ, dtype=torch.float32) * (float(sr) / float(n_fft))
        # Harmonic vocal evaluation band: bins 4..320 (~86 Hz .. 6.9 kHz)
        self.b_lo = 4
        self.b_hi = 320
        self.register_buffer("band_freqs", freqs[self.b_lo : self.b_hi].view(1, -1, 1), persistent=False)

    def forward(
        self,
        spec_mix_ri: torch.Tensor,
        mask_harm: torch.Tensor,
        mask_trans: torch.Tensor,
        f0_hz: torch.Tensor,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            s_mix = torch.complex(spec_mix_ri[:, 0].float(), spec_mix_ri[:, 1].float())
            s_harm = complex_mask_mul(spec_mix_ri, mask_harm)
            s_trans = complex_mask_mul(spec_mix_ri, mask_trans)
            s_breath = s_mix - s_harm - s_trans

            ph = (s_harm.real.pow(2) + s_harm.imag.pow(2))[:, self.b_lo : self.b_hi, :]
            pb = (s_breath.real.pow(2) + s_breath.imag.pow(2))[:, self.b_lo : self.b_hi, :]
            ptot = ph + pb + 1e-8

            f0 = f0_hz.float().unsqueeze(1)  # [B, 1, T]
            voiced = (f0 >= 60.0).float()
            if float(voiced.sum().item()) < 1.0:
                return torch.zeros((), device=spec_mix_ri.device, dtype=torch.float32)

            h_idx = self.band_freqs.float() / torch.clamp(f0, min=55.0)
            in_range = (h_idx >= 0.75).float() * (h_idx <= 28.0).float() * voiced
            d_harm = torch.abs(h_idx - torch.round(h_idx))  # [0, 0.5]

            w_peak = torch.exp(-((d_harm / 0.14) ** 2)) * in_range
            w_valley = torch.exp(-(((0.5 - d_harm) / 0.14) ** 2)) * in_range

            # Normalize by local total power so loss is loudness-invariant
            valley_leak = (w_valley * (ph / ptot)).sum() / (w_valley.sum() + 1e-4)
            peak_leak = (w_peak * (pb / ptot)).sum() / (w_peak.sum() + 1e-4)
            return valley_leak + peak_leak


class FrozenVocoderHbConsistency(nn.Module):
    """Frozen `PC-NSF-HiFiGAN` `Hb`-sweep consistency on untouched real human singing.

    Verifies that modulating `Hb` (`0.30` / `1.60`) on `y_breath` while keeping `y_harm` and
    `y_trans` intact preserves voiced harmonic formants AND plosive onset sharpness after vocoding.
    """

    def __init__(self, vocoder_dir: str | Path) -> None:
        super().__init__()
        self.vocoder = _load_frozen_pc_nsf_generator(Path(vocoder_dir))
        self.mel_fn = TorchMelosMel()

    def forward(
        self,
        y_real: torch.Tensor,
        y_harm: torch.Tensor,
        y_breath: torch.Tensor,
        y_trans: torch.Tensor,
        f0_hz: torch.Tensor,
        plosive_mask: torch.Tensor,
    ) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            self.vocoder.eval()
            yr = y_real.float()
            yh = y_harm.float()
            yb = y_breath.float()
            yt = y_trans.float()

            y_hb_lo = yh + 0.30 * yb + yt
            y_hb_hi = yh + 1.60 * yb + yt

            mel_r = self.mel_fn(yr)
            mel_lo = self.mel_fn(y_hb_lo)
            mel_hi = self.mel_fn(y_hb_hi)

            t_min = min(mel_r.shape[-1], f0_hz.shape[-1], plosive_mask.shape[-1])
            f0_t = f0_hz[:, :t_min].float()
            pm_t = plosive_mask[:, :t_min].float().unsqueeze(1)
            mel_r = mel_r[:, :, :t_min]
            mel_lo = mel_lo[:, :, :t_min]
            mel_hi = mel_hi[:, :, :t_min]

            # Pass through real frozen PC-NSF-HiFiGAN and re-analyze Mel to eliminate vocoder artifact mismatch
            wav_lo = self.vocoder(mel_lo, f0_t)
            with torch.no_grad():
                wav_ref = self.vocoder(mel_r, f0_t)
                mel_voc_ref = self.mel_fn(wav_ref)[:, :, :t_min]
            mel_voc_lo = self.mel_fn(wav_lo)[:, :, :t_min]

            # 1. Voiced low-mid band (bins 0..64, ~40-2800 Hz): suppressing breath must NOT hollow out voiced tone
            uv = (f0_t >= 60.0).float().unsqueeze(1)
            voiced_low_loss = (
                torch.abs(mel_voc_lo[:, :64, :] - mel_voc_ref[:, :64, :]) * uv
            ).sum() / (uv.sum() * 64.0 + 1e-4)

            # 2. Plosive onset frames: Hb=0.30 and Hb=1.60 must preserve burst energy (y_trans protected!)
            if float(pm_t.sum().item()) >= 1.0:
                plos_loss = (
                    (torch.abs(mel_lo - mel_r) + torch.abs(mel_hi - mel_r)) * pm_t
                ).sum() / (pm_t.sum() * 128.0 + 1e-4)
            else:
                plos_loss = torch.zeros((), device=yr.device, dtype=torch.float32)

            return voiced_low_loss + 0.5 * plos_loss


def compute_routea_step_losses(
    model: MelosHnsepTransientNet,
    batch: Tuple[torch.Tensor, ...],
    window: torch.Tensor,
    stft_loss_fn: MultiResComplexStftLoss,
    valley_loss_fn: InterHarmonicValleyLoss,
    vocoder_hb_fn: Optional[FrozenVocoderHbConsistency],
    use_amp: bool,
    run_vocoder_hb: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute combined 75%-remix + 25%-real training loss with strict FP32 loss accumulation."""
    wav_mix, y_h_gt, y_b_gt, y_t_gt, t_gate_gt, f0_hz, is_real, plosive_mask, vowel_mask = batch
    spec_ri = waveform_to_hnsep_stft(wav_mix, window)

    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        mask_harm, mask_trans, trans_gate = model(spec_ri)

    # All ISTFT & loss calculations strictly in FP32 outside AMP
    with torch.amp.autocast("cuda", enabled=False):
        y_h, y_b, y_t = hnsep_masks_to_waveforms(wav_mix, spec_ri, mask_harm, mask_trans, window)
        gate_1d = trans_gate.squeeze(1).float()  # [B, T]
        t_min = min(gate_1d.shape[-1], t_gate_gt.shape[-1], f0_hz.shape[-1])
        gate_1d = gate_1d[:, :t_min]
        t_gate_gt = t_gate_gt[:, :t_min].float()
        f0_t = f0_hz[:, :t_min].float()
        pm_t = plosive_mask[:, :t_min].float()
        vm_t = vowel_mask[:, :t_min].float()

        remix_idx = (is_real < 0.5).nonzero(as_tuple=False).squeeze(-1)
        real_idx = (is_real >= 0.5).nonzero(as_tuple=False).squeeze(-1)

        total_loss = torch.zeros((), device=wav_mix.device, dtype=torch.float32)
        stats: Dict[str, float] = {}

        if remix_idx.numel() > 0:
            mix_r = wav_mix[remix_idx].float()
            mix_rms = torch.sqrt(mix_r.pow(2).mean(dim=-1, keepdim=True) + 1e-8)

            loss_h = stft_loss_fn(y_h[remix_idx], y_h_gt[remix_idx], ref_wav=mix_r)
            loss_b = stft_loss_fn(y_b[remix_idx], y_b_gt[remix_idx], ref_wav=mix_r)
            # Emphasize fine 1.45 ms (256/64) and 2.9 ms (512/128) STFT scales + RMS-normalized time L1 on transient
            loss_t_stft = stft_loss_fn(
                y_t[remix_idx],
                y_t_gt[remix_idx],
                ref_wav=mix_r,
                scale_weights=(0.45, 0.35, 0.12, 0.08),
            )
            loss_t_wav = F.l1_loss(y_t[remix_idx] / mix_rms, y_t_gt[remix_idx] / mix_rms) * 2.0
            loss_t = loss_t_stft + loss_t_wav

            # Frame-level transient gate BCE + strict non-burst L1 sparsity
            g_pred = torch.clamp(gate_1d[remix_idx], 1e-5, 1.0 - 1e-5)
            g_tgt = t_gate_gt[remix_idx]
            pos_w = torch.where(g_tgt > 0.5, torch.full_like(g_tgt, 3.0), torch.ones_like(g_tgt))
            loss_gate = (F.binary_cross_entropy(g_pred, g_tgt, reduction="none") * pos_w).mean()
            loss_sparse = (g_pred * (1.0 - g_tgt)).mean()

            loss_val_remix = valley_loss_fn(
                spec_ri[remix_idx], mask_harm[remix_idx], mask_trans[remix_idx], f0_t[remix_idx]
            )

            remix_total = (
                1.0 * loss_h
                + 0.9 * loss_b
                + 1.15 * loss_t
                + 0.35 * loss_gate
                + 0.15 * loss_sparse
                + 0.45 * loss_val_remix
            )
            total_loss = total_loss + remix_total
            stats["l_harm"] = float(loss_h.item())
            stats["l_breath"] = float(loss_b.item())
            stats["l_trans"] = float(loss_t.item())
            stats["l_gate"] = float(loss_gate.item())
            stats["l_valley"] = float(loss_val_remix.item())

        if real_idx.numel() > 0:
            loss_val_real = valley_loss_fn(
                spec_ri[real_idx], mask_harm[real_idx], mask_trans[real_idx], f0_t[real_idx]
            )
            # Suppress transient leakage on clean vowel-core frames (`vm == 1, pm == 0`)
            g_real = gate_1d[real_idx]
            vm_r = vm_t[real_idx]
            pm_r = pm_t[real_idx]
            vowel_only = vm_r * (1.0 - pm_r)
            loss_real_vowel_gate = (g_real * vowel_only).sum() / (vowel_only.sum() + 1e-4)

            mt_mag = torch.sqrt(
                mask_trans[real_idx, 0].float().pow(2) + mask_trans[real_idx, 1].float().pow(2) + 1e-8
            )[:, :, :t_min]
            loss_real_vowel_mt = (mt_mag * vowel_only.unsqueeze(1)).sum() / (
                vowel_only.sum() * HNSEP_N_FREQ + 1e-4
            )

            real_total = 0.55 * loss_val_real + 0.25 * loss_real_vowel_gate + 0.25 * loss_real_vowel_mt
            stats["l_real_val"] = float(loss_val_real.item())

            if run_vocoder_hb and vocoder_hb_fn is not None:
                sub = real_idx[:4]
                loss_hb = vocoder_hb_fn(
                    wav_mix[sub], y_h[sub], y_b[sub], y_t[sub], f0_t[sub], pm_t[sub]
                )
                real_total = real_total + 0.20 * loss_hb
                stats["l_voc_hb"] = float(loss_hb.item())

            total_loss = total_loss + real_total

        stats["loss"] = float(total_loss.item())
        return total_loss, stats


def _si_sdr_np(est: np.ndarray, ref: np.ndarray) -> float:
    ref_pow = float(np.sum(ref * ref))
    if ref_pow < 1e-8:
        return 0.0
    proj = (float(np.sum(est * ref)) / (ref_pow + 1e-12)) * ref
    noise = est - proj
    return 10.0 * math.log10((float(np.sum(proj * proj)) + 1e-10) / (float(np.sum(noise * noise)) + 1e-10))


@torch.no_grad()
def evaluate_validation(
    ema_model: MelosHnsepTransientNet,
    val_loader: DataLoader,
    window: torch.Tensor,
    stft_loss_fn: MultiResComplexStftLoss,
    valley_loss_fn: InterHarmonicValleyLoss,
    device: torch.device,
) -> Dict[str, float]:
    ema_model.eval()
    losses = []
    sdr_h, sdr_b, sdr_t = [], [], []
    tp = fp = fn = 0.0

    for batch in val_loader:
        batch = tuple(x.to(device, non_blocking=True) for x in batch)
        loss, _ = compute_routea_step_losses(
            ema_model, batch, window, stft_loss_fn, valley_loss_fn, None, use_amp=False, run_vocoder_hb=False
        )
        losses.append(float(loss.item()))

        wav_mix, y_h_gt, y_b_gt, y_t_gt, t_gate_gt, _, is_real, _, _ = batch
        spec_ri = waveform_to_hnsep_stft(wav_mix, window)
        mh, mt, tg = ema_model(spec_ri)
        yh, yb, yt = hnsep_masks_to_waveforms(wav_mix, spec_ri, mh, mt, window)

        for i in range(wav_mix.shape[0]):
            if float(is_real[i].item()) >= 0.5:
                continue
            yh_np, yh_ref = yh[i].cpu().numpy(), y_h_gt[i].cpu().numpy()
            yb_np, yb_ref = yb[i].cpu().numpy(), y_b_gt[i].cpu().numpy()
            yt_np, yt_ref = yt[i].cpu().numpy(), y_t_gt[i].cpu().numpy()
            if float(np.sum(yh_ref ** 2)) > 1e-5:
                sdr_h.append(_si_sdr_np(yh_np, yh_ref))
            if float(np.sum(yb_ref ** 2)) > 1e-5:
                sdr_b.append(_si_sdr_np(yb_np, yb_ref))
            if float(np.sum(yt_ref ** 2)) > 1e-5:
                sdr_t.append(_si_sdr_np(yt_np, yt_ref))

            t_m = min(tg.shape[-1], t_gate_gt.shape[-1])
            gp = (tg[i, 0, :t_m] >= 0.35).cpu().numpy()
            gt = (t_gate_gt[i, :t_m] >= 0.5).cpu().numpy()
            tp += float(np.sum(gp & gt))
            fp += float(np.sum(gp & (~gt)))
            fn += float(np.sum((~gp) & gt))

    f1 = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
    return {
        "val_loss": float(np.mean(losses)) if losses else 999.0,
        "val_sdr_harm": float(np.mean(sdr_h)) if sdr_h else 0.0,
        "val_sdr_breath": float(np.mean(sdr_b)) if sdr_b else 0.0,
        "val_sdr_trans": float(np.mean(sdr_t)) if sdr_t else 0.0,
        "val_gate_f1": float(f1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1 V100 Trainer for MelosHnsepTransientNet")
    ap.add_argument("--data-dir", default="/home/lance/Project/melos-neural/data/hnsep_routea")
    ap.add_argument("--vocoder-dir", default="/home/lance/Project/melos-neural/pretrained_vocoder")
    ap.add_argument("--ckpt-dir", default="/home/lance/Project/melos-neural/checkpoints_routea/hnsep_transient")
    ap.add_argument("--crop-samples", type=int, default=88064)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--total-steps", type=int, default=40000)
    ap.add_argument("--warmup-steps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=3.0e-4)
    ap.add_argument("--min-lr", type=float, default=1.5e-5)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--vocoder-start-step", type=int, default=4000)
    ap.add_argument("--vocoder-every", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--dropout", type=float, default=0.04)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_ds = RouteAHnsepDataset(args.data_dir, crop_samples=args.crop_samples, is_val=False, real_ratio=0.25)
    val_ds = RouteAHnsepDataset(args.data_dir, crop_samples=args.crop_samples, is_val=True, real_ratio=0.25)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=use_amp,
        drop_last=True,
        persistent_workers=(args.workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(args.batch_size, 16),
        shuffle=False,
        num_workers=min(args.workers, 2),
        pin_memory=use_amp,
    )

    model_cfg = {"c1": 32, "c2": 64, "c3": 96, "bot_dim": 192}
    model = MelosHnsepTransientNet(**model_cfg, dropout=args.dropout).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    print(
        f"[RouteA-Train] MelosHnsepTransientNet params={count_parameters(model)/1e6:.2f}M | "
        f"device={device} | amp_fp16={use_amp} | batch={args.batch_size} | steps={args.total_steps}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    window = torch.hann_window(HNSEP_N_FFT, periodic=True, dtype=torch.float32, device=device)
    stft_loss_fn = MultiResComplexStftLoss().to(device)
    valley_loss_fn = InterHarmonicValleyLoss().to(device)

    vocoder_hb_fn: Optional[FrozenVocoderHbConsistency] = None
    voc_dir = Path(args.vocoder_dir)
    if (voc_dir / "model.ckpt").is_file() and (voc_dir / "config.json").is_file():
        vocoder_hb_fn = FrozenVocoderHbConsistency(voc_dir).to(device)
        print(f"[RouteA-Train] Loaded frozen PC-NSF-HiFiGAN from {voc_dir} for real-audio Hb sweep.", flush=True)
    else:
        print(f"[RouteA-Train] Vocoder not found at {voc_dir}; skipping Hb sweep perceptual term.", flush=True)

    step = 0
    best_val = float("inf")
    latest_path = ckpt_dir / "latest.pt"
    if latest_path.is_file():
        ck = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema_model.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        if "scaler" in ck and use_amp:
            scaler.load_state_dict(ck["scaler"])
        step = int(ck.get("step", 0))
        best_val = float(ck.get("best_val", float("inf")))
        print(f"[RouteA-Train] Resumed from {latest_path} at step={step}, best_val={best_val:.4f}", flush=True)

    def set_lr(cur_step: int) -> float:
        if cur_step < args.warmup_steps:
            lr_now = args.lr * float(cur_step + 1) / float(max(1, args.warmup_steps))
        else:
            prog = float(cur_step - args.warmup_steps) / float(max(1, args.total_steps - args.warmup_steps))
            prog = min(1.0, max(0.0, prog))
            lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        return lr_now

    t_start = time.time()
    running: Dict[str, List[float]] = {}
    data_iter = iter(train_loader)

    while step < args.total_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        batch = tuple(x.to(device, non_blocking=True) for x in batch)
        lr_now = set_lr(step)
        model.train()
        opt.zero_grad(set_to_none=True)

        run_voc = (
            vocoder_hb_fn is not None
            and step >= args.vocoder_start_step
            and (step % max(1, args.vocoder_every) == 0)
        )
        loss, stats = compute_routea_step_losses(
            model,
            batch,
            window,
            stft_loss_fn,
            valley_loss_fn,
            vocoder_hb_fn,
            use_amp=use_amp,
            run_vocoder_hb=run_voc,
        )

        if not torch.isfinite(loss):
            print(f"[RouteA-Train] WARNING: non-finite loss at step {step}; skipping optimizer step.", flush=True)
            step += 1
            continue

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        step += 1
        # Update EMA with early ramp
        decay = min(args.ema_decay, float(1 + step) / float(10 + step))
        with torch.no_grad():
            for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                p_ema.mul_(decay).add_(p.data, alpha=1.0 - decay)

        for k, v in stats.items():
            running.setdefault(k, []).append(v)

        if step % args.log_every == 0 or step == 1:
            elapsed = time.time() - t_start
            ms_per_step = (elapsed / max(1, step)) * 1000.0
            summary = " | ".join(f"{k}={float(np.mean(vs)):.4f}" for k, vs in sorted(running.items()))
            print(
                f"[Step {step:5d}/{args.total_steps}] lr={lr_now:.2e} | {summary} | {ms_per_step:.1f}ms/step",
                flush=True,
            )
            running.clear()

        if step % args.eval_every == 0 or step == args.total_steps:
            val_metrics = evaluate_validation(
                ema_model, val_loader, window, stft_loss_fn, valley_loss_fn, device
            )
            print(f"[Val @ step {step}] {json.dumps(val_metrics)}", flush=True)
            state_obj = {
                "step": step,
                "best_val": min(best_val, val_metrics["val_loss"]),
                "model_cfg": model_cfg,
                "model": model.state_dict(),
                "ema": ema_model.state_dict(),
                "opt": opt.state_dict(),
                "scaler": scaler.state_dict(),
                "val_metrics": val_metrics,
            }
            _atomic_torch_save(state_obj, latest_path)
            if val_metrics["val_loss"] < best_val:
                best_val = val_metrics["val_loss"]
                _atomic_torch_save(state_obj, ckpt_dir / "best.pt")
                print(f"[RouteA-Train] New best checkpoint saved (val_loss={best_val:.4f})", flush=True)

    print(f"[RouteA-Train] COMPLETED {step}/{args.total_steps} steps (best_val={best_val:.4f})", flush=True)


if __name__ == "__main__":
    main()
