"""V100 Trainer for Scheme 3 v2: `MelosStyleAdapterNet` (Harmonic-Crisp 5D Style & Growl Adapter).

Key v0.3.1 Acoustic Upgrades:
1. Physical Tilt & Loudness Verification on Real GTSinger Human Pairs:
   - Aligns fundamental/low-mid vocal loudness (`140-1400 Hz`) before pairing;
   - Filters out inverted GTSinger `Mixed_Voice_Group` dark takes; retains verified
     `Falsetto <-> Chest/Modal` (`Ht`), `Modal <-> Pharyngeal` (`Hr`, capped to musical non-clipping
     range), and `Modal <-> Breathy` (`Hb`) human singing pairs!
2. Harmonic-Comb-Selective Fant-LF & Envelope-Only `Ho` Formant Migration:
   - Separates `formant_env` from `harm_detail` so `Ht > 0` sharpens harmonic ridges (punchy bright
     chest/belt tension without lifting inter-harmonic noise valleys) and `Ho` shifts F1/F2 vowel
     formants without detuning the harmonic comb of `f0_hz`!
   - Calibrates `HG` spectral bite to `+3.5 dB` (eliminating `+12 dB` vocoder hiss) paired with
     vowel/pitch-adaptive `growl_sub_ctrl [3, T]` for hybrid supraglottic FM + subharmonic growl.
3. Extended 55,000-Step (`batch_size=20` -> 1.1M paired examples) Anti-Overfitting Schedule with
   `Dropout2d(0.04)`, 2D Spectral PatchGAN, Cycle Consistency, and Frozen `PC-NSF-HiFiGAN`
   Waveform STFT & Mel-Cycle Perceptual Loss every 2 steps.
"""

from __future__ import annotations

import argparse
import copy
import glob
import math
import random
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
from torch.utils.data import DataLoader, Dataset

from melos_neural.dsp_compat import (
    MELOS_FMAX,
    MELOS_FMIN,
    MELOS_LOG_FLOOR,
    MELOS_N_MELS,
    MELOS_SR,
    FrozenVocoderPerceptualLoss,
    normalize_mel,
)
from melos_neural.models import MelosStyleAdapterNet


def _mel_bin_center_freqs_np() -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    def hz_to_mel(f: float) -> float:
        return min_log_mel + math.log(f / min_log_hz) / logstep if f >= min_log_hz else f / f_sp

    def mel_to_hz(m: float) -> float:
        return min_log_hz * math.exp(logstep * (m - min_log_mel)) if m >= min_log_mel else f_sp * m

    lo, hi = hz_to_mel(MELOS_FMIN), hz_to_mel(MELOS_FMAX)
    pts = np.linspace(lo, hi, MELOS_N_MELS + 2)
    return np.array([mel_to_hz(float(m)) for m in pts[1:-1]], dtype=np.float32)


_MEL_FREQS_HZ = _mel_bin_center_freqs_np()


def _decompose_formant_and_harmonics_np(mel: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Decompose `[128, T]` log-Mel into 9-bin smooth vocal-tract `formant_env` + fine `harm_detail`."""
    n_mels = mel.shape[0]
    pad_f = np.pad(mel, ((4, 4), (0, 0)), mode="edge")
    env = sum(pad_f[k : k + n_mels, :] for k in range(9)) * (1.0 / 9.0)
    detail = mel - env
    return env.astype(np.float32), detail.astype(np.float32)


def synthesize_biophysical_compositional_pair(
    mel_base: np.ndarray,
    f0_hz: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate harmonic-crisp `(mel_src, mel_tgt, f0, style_ctrl [5, T], growl_target [3, T])`."""
    n_mels, t_len = mel_base.shape
    mel_src = np.nan_to_num(
        mel_base.astype(np.float32, copy=True),
        nan=MELOS_LOG_FLOOR,
        posinf=2.4,
        neginf=MELOS_LOG_FLOOR,
    )
    f0 = np.nan_to_num(f0_hz.astype(np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)
    uv = (f0 >= 45.0).astype(np.float32)

    ht = float(rng.uniform(-1.0, 1.0)) if rng.random() < 0.72 else 0.0
    ho = float(rng.uniform(-1.0, 1.0)) if rng.random() < 0.78 else 0.0
    hr = float(rng.uniform(-1.0, 1.0)) if rng.random() < 0.68 else 0.0
    hb = float(rng.uniform(-0.85, 0.95)) if rng.random() < 0.55 else 0.0
    hg = float(rng.uniform(0.15, 1.0)) if rng.random() < 0.65 else 0.0
    if abs(ht) + abs(ho) + abs(hr) + abs(hb) + hg < 0.08:
        ht = float(rng.choice([-0.80, 0.80]))

    if rng.random() < 0.45:
        t_grid = np.linspace(0.0, 1.0, t_len, dtype=np.float32)
        env_kind = int(rng.integers(0, 3))
        if env_kind == 0:
            env = 0.5 - 0.5 * np.cos(math.pi * t_grid)
        elif env_kind == 1:
            env = np.maximum(np.sin(math.pi * t_grid), 0.0) ** 1.2
        else:
            env = 0.5 + 0.5 * np.cos(math.pi * t_grid)
    else:
        env = np.ones(t_len, dtype=np.float32)

    ctrl = np.zeros((5, t_len), dtype=np.float32)
    ctrl[0] = ht * env
    ctrl[1] = ho * env
    ctrl[2] = hr * env
    ctrl[3] = hb * env
    ctrl[4] = hg * env

    formant_env, harm_detail = _decompose_formant_and_harmonics_np(mel_src)
    freqs = _MEL_FREQS_HZ[:, np.newaxis]  # [128, 1]

    # 1. Envelope-Only Nonlinear Articulatory Mouth-Opening Warp `Ho`:
    # Shifts F1 (280-950 Hz) & F2 (950-2300 Hz) on `formant_env` while keeping `harm_detail`
    # locked to the exact harmonic comb of `f0_hz` (zero pitch detuning or harmonic blur!).
    if abs(ho) > 1e-3:
        w_f1 = np.exp(-0.5 * ((np.log2(np.maximum(freqs, 50.0) / 580.0)) / 0.82) ** 2)
        w_f2 = 0.42 * np.exp(-0.5 * ((np.log2(np.maximum(freqs, 50.0) / 1500.0)) / 0.65) ** 2)
        shift_bins = -(w_f1 + w_f2) * (5.6 * ctrl[1:2, :]) * uv[np.newaxis, :]
        base_bins = np.arange(n_mels, dtype=np.float32)[:, np.newaxis]
        query_bins = np.clip(
            np.nan_to_num(base_bins + shift_bins, nan=0.0, posinf=float(n_mels - 1), neginf=0.0),
            0.0,
            float(n_mels - 1),
        )
        b0 = np.floor(query_bins).astype(np.int64)
        b1 = np.minimum(b0 + 1, n_mels - 1)
        frac = query_bins - b0
        t_idx = np.arange(t_len, dtype=np.int64)[np.newaxis, :]
        warped_env = formant_env[b0, t_idx] * (1.0 - frac) + formant_env[b1, t_idx] * frac
        e_before = np.sum(np.exp(np.clip(formant_env[4:84], -13.0, 3.0)), axis=0, keepdims=True) + 1e-7
        e_after = np.sum(np.exp(np.clip(warped_env[4:84], -13.0, 3.0)), axis=0, keepdims=True) + 1e-7
        corr = np.log(e_before / e_after) * uv[np.newaxis, :]
        formant_env = warped_env + corr * ((freqs < 3200.0).astype(np.float32))

    # Positive harmonic-peak mask (`> 0` on harmonic ridges, `0` in inter-harmonic valleys)
    peak_mask = np.clip(harm_detail / 0.45 + 0.5, 0.25, 1.35)

    # 2. Fant-LF Glottal Tension `Ht`:
    # Ht > 0: brightens 800-5200 Hz harmonics (+6.8 dB), tightens <260 Hz fundamental (-1.6 dB),
    #         AND sharpens `harm_detail` contrast (+24%) for crisp, pressed chest/belt closure!
    # Ht < 0: warms fundamental (+2.0 dB), rolls off >900 Hz upper harmonics (-6.8 dB), softens contrast!
    if abs(ht) > 1e-3:
        tilt_curve = np.tanh((np.log2(np.maximum(freqs, 90.0) / 520.0)) * 0.95)
        presence = np.exp(-0.5 * ((np.log2(np.maximum(freqs, 80.0) / 2100.0)) / 1.05) ** 2)
        ht_t = ctrl[0:1, :] * uv[np.newaxis, :]
        formant_env = formant_env + (0.62 * tilt_curve + 0.42 * presence) * ht_t * peak_mask
        harm_detail = harm_detail * (1.0 + 0.24 * ht_t * ((freqs < 6000.0).astype(np.float32)))

    # 3. Pharyngeal Constriction / Singer's Formant Cluster `Hr` (2.5 - 3.7 kHz crisp ring, ~+6.8 dB max):
    if abs(hr) > 1e-3:
        ring = np.exp(-0.5 * ((np.log2(np.maximum(freqs, 100.0) / 2950.0)) / 0.40) ** 2)
        anti_mud = -0.22 * np.exp(-0.5 * ((np.log2(np.maximum(freqs, 100.0) / 450.0)) / 0.52) ** 2)
        hr_t = ctrl[2:3, :] * uv[np.newaxis, :]
        formant_env = formant_env + (0.88 * ring * peak_mask + anti_mud) * hr_t

    # 4. Voiced Glottal Breathiness `Hb` (3.8 - 14 kHz aspiration lift + soft valley fill):
    if abs(hb) > 1e-3:
        asp_band = 1.0 / (1.0 + np.exp(-(freqs - 3800.0) / 850.0))
        hb_t = ctrl[3:4, :] * uv[np.newaxis, :]
        formant_env = formant_env + (0.95 * asp_band) * hb_t
        harm_detail = harm_detail * (1.0 - 0.28 * np.maximum(hb_t, 0.0) * asp_band)

    mel_work = formant_env + harm_detail

    # 5. Supraglottic Growl `HG` (Balanced +3.2 dB pharyngeal bite + subharmonic envelope, zero +12 dB hiss!):
    growl_target = np.zeros((3, t_len), dtype=np.float32)
    if hg > 1e-3:
        lin_e = np.sum(np.exp(np.clip(mel_src[6:72], -13.0, 3.0)), axis=0)
        p75 = float(np.percentile(lin_e[uv > 0.5], 75)) + 1e-5 if np.any(uv > 0.5) else 1.0
        e_norm = np.clip(lin_e / p75, 0.0, 1.2)
        e_gate = np.clip((e_norm - 0.14) / 0.50, 0.0, 1.0) * uv

        f0_safe = np.maximum(f0, 60.0)
        w_div2 = np.exp(-0.5 * ((np.log2((f0_safe * 0.5) / 118.0)) / 0.78) ** 2)
        w_div3 = np.exp(-0.5 * ((np.log2((f0_safe / 3.0) / 128.0)) / 0.72) ** 2)

        hg_t = ctrl[4] * e_gate
        growl_target[0] = np.clip(hg_t * (0.40 + 0.60 * w_div2), 0.0, 1.0)  # f0/2 subharmonic pulse gain
        growl_target[1] = np.clip(hg_t * (0.22 + 0.78 * w_div3), 0.0, 1.0)  # f0/3 subharmonic pulse gain
        growl_target[2] = np.clip(hg_t * 0.92, 0.0, 1.0)                     # supraglottic 72Hz FM roar depth

        bite = np.exp(-0.5 * ((np.log2(np.maximum(freqs, 80.0) / 2250.0)) / 0.68) ** 2)
        sub_fill = np.exp(-0.5 * ((np.log2(np.maximum(freqs, 50.0) / np.maximum(f0_safe[np.newaxis, :] * 0.5, 55.0))) / 0.42) ** 2)
        mel_work = mel_work + (0.38 * bite + 0.34 * sub_fill) * hg_t[np.newaxis, :]

    mel_tgt = np.clip(mel_work, MELOS_LOG_FLOOR, 2.4).astype(np.float32)
    return mel_src, mel_tgt, f0, ctrl, growl_target


def _calibrate_and_verify_real_gtsinger_pair(rec: dict) -> dict | None:
    """Loudness-align & physically audit a GTSinger pair so inverted `Mixed_Voice` takes never corrupt `Ht`!"""
    ms = rec["mel_src"].astype(np.float32)
    mt = rec["mel_tgt"].astype(np.float32)
    f0 = rec["f0_tgt"].astype(np.float32)
    c = rec["ctrl"].astype(np.float32).copy()

    voiced = f0 >= 55.0
    if int(np.sum(voiced)) < 24:
        return None

    # 1. Align fundamental + low-formant vocal loudness (bins 8..48 ~ 140..1300 Hz) so peak-norm artifacts vanish!
    off = float(np.median(mt[8:48, voiced] - ms[8:48, voiced]))
    mt_aligned = np.clip(mt - off, MELOS_LOG_FLOOR, 2.4)
    diff_v = mt_aligned[:, voiced] - ms[:, voiced]

    d_low = float(np.mean(diff_v[5:20]))      # 100 - 520 Hz
    d_midhi = float(np.mean(diff_v[30:74]))   # 900 - 4100 Hz
    d_ring = float(np.mean(diff_v[52:74]))    # 2100 - 4100 Hz
    d_air = float(np.mean(diff_v[80:114]))    # 4800 - 12000 Hz

    # Case A: Mixed_Voice <-> Control (`abs(c[0]) > 0.7` and `abs(c[3]) < 0.20`)
    # Keep ONLY if upper-harmonic tilt actually matches the sign of `Ht` (`c[0]`)!
    if abs(c[0]) > 0.70 and abs(c[3]) < 0.20:
        if c[0] > 0 and (d_midhi - d_low) < 0.10:
            return None
        if c[0] < 0 and (d_midhi - d_low) > -0.10:
            return None

    # Case B: Falsetto <-> Control (`abs(c[0]) > 0.7` and `abs(c[3]) >= 0.20`)
    elif abs(c[0]) > 0.70 and abs(c[3]) >= 0.20:
        if c[0] > 0 and d_midhi < 0.08:
            return None
        if c[0] < 0 and d_midhi > -0.08:
            return None

    # Case C: Pharyngeal (`abs(c[2]) > 0.7`): verify ring direction & soft-cap extreme >9 dB outliers
    elif abs(c[2]) > 0.70:
        if c[2] > 0 and d_ring < 0.12:
            return None
        if c[2] < 0 and d_ring > -0.12:
            return None
        # Soft-compress extreme pharyngeal differences so vocoder never clips into static hiss
        raw_d = mt_aligned - ms
        mt_aligned = np.clip(ms + 1.15 * np.tanh(raw_d / 1.15), MELOS_LOG_FLOOR, 2.4)

    # Case D: Breathy (`abs(c[3]) > 0.7`): verify high-band aspiration relative to mid harmonics
    elif abs(c[3]) > 0.70:
        if c[3] > 0 and (d_air - d_midhi) < 0.04:
            return None
        if c[3] < 0 and (d_air - d_midhi) > -0.04:
            return None

    return {
        "mel_src": ms.astype(np.float16),
        "mel_tgt": mt_aligned.astype(np.float16),
        "f0_tgt": f0,
        "ctrl": c,
    }


class HybridStyleAdapterDataset(Dataset):
    """45% Physically-Verified Real Human GTSinger Pairs + Real Subharmonics, 55% Harmonic-Crisp 5D Biophysical Pairs."""

    def __init__(self, data_dir: str | Path, crop_frames: int = 256, is_val: bool = False) -> None:
        super().__init__()
        self.crop_frames = crop_frames
        self.is_val = is_val
        data_dir = Path(data_dir)

        if is_val:
            pair_files = sorted(glob.glob(str(data_dir / "val_style_pairs" / "*.pt")))
            seg_files = sorted(glob.glob(str(data_dir / "val_segments" / "*.pt")))
        else:
            pair_files = sorted(glob.glob(str(data_dir / "style_pairs" / "*.pt")))
            seg_files = sorted(glob.glob(str(data_dir / "segments" / "*.pt")))

        raw_pairs = 0
        self.pairs: List[dict] = []
        for p in pair_files:
            for r in torch.load(p, map_location="cpu", weights_only=False):
                raw_pairs += 1
                cal = _calibrate_and_verify_real_gtsinger_pair(r)
                if cal is not None:
                    self.pairs.append(cal)

        self.segments: List[dict] = []
        self.subharmonic_segs: List[dict] = []
        for p in seg_files:
            loaded = torch.load(p, map_location="cpu", weights_only=False)
            for r in loaded:
                if r.get("group") in ("Subharmonic_Growl", "Vocal_Fry"):
                    self.subharmonic_segs.append(r)
                elif len(self.segments) < 8000:
                    self.segments.append(r)

        print(
            f"[S3-Data] {'Val' if is_val else 'Train'} kept {len(self.pairs)}/{raw_pairs} tilt-verified human GTSinger pairs "
            f"+ {len(self.segments)} clean base segments + {len(self.subharmonic_segs)} real subharmonic clips",
            flush=True,
        )

    def __len__(self) -> int:
        return max(len(self.pairs) * 2, 1024 if not self.is_val else 256)

    def _crop_or_pad_pair(
        self,
        mel_s: np.ndarray,
        mel_t: np.ndarray,
        f0_t: np.ndarray,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        cf_len = self.crop_frames
        tot = mel_t.shape[1]
        if tot >= cf_len:
            st = int(rng.integers(0, tot - cf_len + 1))
            return (
                mel_s[:, st : st + cf_len].astype(np.float32, copy=True),
                mel_t[:, st : st + cf_len].astype(np.float32, copy=True),
                f0_t[st : st + cf_len].astype(np.float32, copy=True),
            )
        ms = np.full((MELOS_N_MELS, cf_len), MELOS_LOG_FLOOR, dtype=np.float32)
        mt = np.full((MELOS_N_MELS, cf_len), MELOS_LOG_FLOOR, dtype=np.float32)
        f0 = np.zeros(cf_len, dtype=np.float32)
        ms[:, :tot] = mel_s.astype(np.float32)
        mt[:, :tot] = mel_t.astype(np.float32)
        f0[:tot] = f0_t.astype(np.float32)
        return ms, mt, f0

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        seed = (idx + 50021) if self.is_val else None
        rng = np.random.default_rng(seed)

        # In validation too: 50% verified human GTSinger pairs + 50% 5D biophysical pairs so ALL 5 axes are validated!
        roll = ((idx % 10) / 10.0) if self.is_val else float(rng.random())
        use_real_pair = bool(self.pairs) and (roll < (0.50 if self.is_val else 0.44))

        if use_real_pair:
            rec = self.pairs[idx % len(self.pairs)]
            mel_s, mel_t, f0 = self._crop_or_pad_pair(rec["mel_src"], rec["mel_tgt"], rec["f0_tgt"], rng)
            c_vec = rec["ctrl"].astype(np.float32)

            gain = float(rng.uniform(-0.9, 0.20))
            mel_s = np.clip(mel_s + gain, MELOS_LOG_FLOOR, 2.4)
            mel_t = np.clip(mel_t + gain, MELOS_LOG_FLOOR, 2.4)

            if not self.is_val and float(rng.random()) < 0.35:
                alpha = 0.5 - 0.5 * np.cos(math.pi * np.linspace(0.0, 1.0, self.crop_frames, dtype=np.float32))
                if float(rng.random()) < 0.5:
                    alpha = alpha[::-1].copy()
                ctrl = c_vec[:, np.newaxis] * alpha[np.newaxis, :]
                lin_s = np.exp(np.clip(mel_s, -13.0, 3.0))
                lin_t = np.exp(np.clip(mel_t, -13.0, 3.0))
                mel_t = np.log(
                    np.maximum(np.sqrt((1.0 - alpha) * (lin_s ** 2) + alpha * (lin_t ** 2)), 1e-5)
                ).astype(np.float32)
            else:
                ctrl = np.repeat(c_vec[:, np.newaxis], self.crop_frames, axis=1)

            growl_gt = np.zeros((3, self.crop_frames), dtype=np.float32)
            has_growl_gt = np.float32(0.0)
        elif (not self.is_val) and self.subharmonic_segs and roll < 0.52:
            seg = self.subharmonic_segs[int(rng.integers(0, len(self.subharmonic_segs)))]
            mel_t_raw, _, f0 = self._crop_or_pad_pair(seg["mel"], seg["mel"], seg["f0"], rng)
            gain = float(rng.uniform(-0.7, 0.15))
            mel_t = np.clip(mel_t_raw + gain, MELOS_LOG_FLOOR, 2.4)
            k_sm = np.hanning(9).astype(np.float32)
            k_sm /= float(np.sum(k_sm))
            mel_pad = np.pad(mel_t, ((0, 0), (4, 4)), mode="edge")
            mel_s = sum(k_sm[j] * mel_pad[:, j : j + self.crop_frames] for j in range(9)).astype(np.float32)
            uv = (f0 >= 45.0).astype(np.float32)
            ctrl = np.zeros((5, self.crop_frames), dtype=np.float32)
            ctrl[4] = 0.85 * uv
            growl_gt = np.stack([0.75 * uv, 0.45 * uv, 0.88 * uv], axis=0).astype(np.float32)
            has_growl_gt = np.float32(1.0)
        else:
            seg = self.segments[idx % len(self.segments) if self.is_val else int(rng.integers(0, len(self.segments)))]
            mel_raw, _, f0_raw = self._crop_or_pad_pair(seg["mel"], seg["mel"], seg["f0"], rng)
            gain = float(rng.uniform(-0.9, 0.20))
            mel_raw = np.clip(mel_raw + gain, MELOS_LOG_FLOOR, 2.4)
            mel_s, mel_t, f0, ctrl, growl_gt = synthesize_biophysical_compositional_pair(mel_raw, f0_raw, rng)
            has_growl_gt = np.float32(1.0)

        return (
            torch.from_numpy(mel_s),
            torch.from_numpy(mel_t),
            torch.from_numpy(f0),
            torch.from_numpy(ctrl),
            torch.from_numpy(growl_gt),
            torch.tensor(has_growl_gt, dtype=torch.float32),
        )


class StyleSpectralPatchDiscriminator(nn.Module):
    """2D Multi-Layer Spectral PatchGAN Discriminator conditioned on `(mel_src, style_ctrl)`."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    spectral_norm(nn.Conv2d(7, 48, kernel_size=(5, 5), stride=(2, 2), padding=(2, 2))),
                    nn.LeakyReLU(0.2, inplace=False),
                ),
                nn.Sequential(
                    spectral_norm(nn.Conv2d(48, 96, kernel_size=(5, 5), stride=(2, 2), padding=(2, 2))),
                    nn.LeakyReLU(0.2, inplace=False),
                ),
                nn.Sequential(
                    spectral_norm(nn.Conv2d(96, 192, kernel_size=(5, 3), stride=(2, 2), padding=(2, 1))),
                    nn.LeakyReLU(0.2, inplace=False),
                ),
                nn.Sequential(
                    spectral_norm(nn.Conv2d(192, 256, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1))),
                    nn.LeakyReLU(0.2, inplace=False),
                ),
            ]
        )
        self.out_conv = spectral_norm(nn.Conv2d(256, 1, kernel_size=(3, 3), padding=(1, 1)))

    def forward(
        self,
        mel_cand: torch.Tensor,
        mel_src: torch.Tensor,
        style_ctrl: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        b, n_mels, t = mel_cand.shape
        c_map = style_ctrl.unsqueeze(2).expand(b, 5, n_mels, t)
        x = torch.cat([normalize_mel(mel_cand).unsqueeze(1), normalize_mel(mel_src).unsqueeze(1), c_map], dim=1)
        feats: List[torch.Tensor] = []
        for layer in self.layers:
            x = layer(x)
            feats.append(x)
        logits = self.out_conv(x)
        return logits, feats


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.999) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.copy_(b)


@torch.no_grad()
def evaluate_style_adapter(
    ema_model: MelosStyleAdapterNet,
    val_loader: DataLoader,
    vocoder_loss: FrozenVocoderPerceptualLoss | None,
    device: torch.device,
    out_audio_dir: Path,
    step: int,
) -> Tuple[float, float, float]:
    ema_model.eval()
    tot_l1 = 0.0
    base_l1 = 0.0
    voc_acc = 0.0
    voc_nb = 0
    n_b = 0
    saved = False

    for mel_s, mel_t, f0, ctrl, _, _ in val_loader:
        mel_s = mel_s.to(device)
        mel_t = mel_t.to(device)
        f0 = f0.to(device)
        ctrl = ctrl.to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            mel_p, _ = ema_model(mel_s, f0, ctrl)
        tot_l1 += float(F.l1_loss(mel_p.float(), mel_t.float()).item())
        base_l1 += float(F.l1_loss(mel_s.float(), mel_t.float()).item())
        n_b += 1

        if vocoder_loss is not None and voc_nb < 6:
            stft_v, cyc_v = vocoder_loss(mel_p[:4, :, :88].float(), mel_t[:4, :, :88].float(), f0[:4, :88])
            voc_acc += float((stft_v + cyc_v).item())
            voc_nb += 1

        if not saved and vocoder_loss is not None:
            out_audio_dir.mkdir(parents=True, exist_ok=True)
            for k in range(min(3, mel_s.shape[0])):
                w_src = vocoder_loss.synthesize(mel_s[k : k + 1], f0[k : k + 1])[0].cpu().numpy()
                w_sty = vocoder_loss.synthesize(mel_p.float()[k : k + 1], f0[k : k + 1])[0].cpu().numpy()
                w_tgt = vocoder_loss.synthesize(mel_t[k : k + 1], f0[k : k + 1])[0].cpu().numpy()
                sf.write(out_audio_dir / f"step{step:06d}_p{k}_0_source.wav", w_src, MELOS_SR)
                sf.write(out_audio_dir / f"step{step:06d}_p{k}_1_styled.wav", w_sty, MELOS_SR)
                sf.write(out_audio_dir / f"step{step:06d}_p{k}_2_target.wav", w_tgt, MELOS_SR)
            saved = True

        if n_b >= 25:
            break

    return tot_l1 / max(1, n_b), base_l1 / max(1, n_b), voc_acc / max(1, voc_nb)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/home/lance/Project/melos-neural/data/processed")
    ap.add_argument("--vocoder-dir", default="/home/lance/Project/melos-neural/pretrained_vocoder")
    ap.add_argument("--ckpt-dir", default="/home/lance/Project/melos-neural/checkpoints_v031/style_adapter")
    ap.add_argument("--crop-frames", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--total-steps", type=int, default=55000)
    ap.add_argument("--gan-start-step", type=int, default=3500)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_ds = HybridStyleAdapterDataset(args.data_dir, args.crop_frames, is_val=False)
    val_ds = HybridStyleAdapterDataset(args.data_dir, args.crop_frames, is_val=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=True)

    gen = MelosStyleAdapterNet(dropout=0.04).to(device)
    ema_gen = copy.deepcopy(gen).to(device)
    ema_gen.eval()
    disc = StyleSpectralPatchDiscriminator().to(device)

    print(
        f"[S3-Train] MelosStyleAdapterNet v2: {sum(p.numel() for p in gen.parameters()) / 1e6:.2f}M params | Disc: {sum(p.numel() for p in disc.parameters()) / 1e6:.2f}M",
        flush=True,
    )

    vocoder_loss: FrozenVocoderPerceptualLoss | None = None
    if Path(args.vocoder_dir, "model.ckpt").is_file():
        vocoder_loss = FrozenVocoderPerceptualLoss(args.vocoder_dir).to(device)
        print("[S3-Train] Loaded frozen PC-NSF-HiFiGAN perceptual waveform loss!", flush=True)

    opt_g = torch.optim.AdamW(gen.parameters(), lr=args.lr, betas=(0.85, 0.98), weight_decay=1.5e-2)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr * 0.8, betas=(0.85, 0.98), weight_decay=1.5e-2)
    scaler_g = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    scaler_d = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    start_step = 0
    best_score = float("inf")
    no_improve_evals = 0
    latest_path = ckpt_dir / "latest.pt"
    if latest_path.is_file():
        ck = torch.load(latest_path, map_location=device, weights_only=False)
        gen.load_state_dict(ck["gen"])
        ema_gen.load_state_dict(ck["ema"])
        disc.load_state_dict(ck["disc"])
        opt_g.load_state_dict(ck["opt_g"])
        opt_d.load_state_dict(ck["opt_d"])
        scaler_g.load_state_dict(ck["scaler_g"])
        scaler_d.load_state_dict(ck["scaler_d"])
        start_step = int(ck["step"])
        best_score = float(ck.get("best_score", best_score))
        print(f"[S3-Train] Resumed from step {start_step}", flush=True)

    train_iter = iter(train_loader)
    t_log = time.time()
    run_g = 0.0
    run_d = 0.0

    for step in range(start_step + 1, args.total_steps + 1):
        try:
            mel_s, mel_t, f0, ctrl, growl_gt, has_growl = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            mel_s, mel_t, f0, ctrl, growl_gt, has_growl = next(train_iter)

        mel_s = mel_s.to(device, non_blocking=True)
        mel_t = mel_t.to(device, non_blocking=True)
        f0 = f0.to(device, non_blocking=True)
        ctrl = ctrl.to(device, non_blocking=True)
        growl_gt = growl_gt.to(device, non_blocking=True)
        has_growl = has_growl.to(device, non_blocking=True).view(-1, 1, 1)

        if step <= 1200:
            lr_cur = args.lr * (step / 1200.0)
        else:
            prog = (step - 1200) / float(max(1, args.total_steps - 1200))
            lr_cur = args.lr * (0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt_g.param_groups:
            pg["lr"] = lr_cur
        for pg in opt_d.param_groups:
            pg["lr"] = lr_cur * 0.8

        use_gan = step >= args.gan_start_step
        gen.train()

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            mel_pred, growl_pred = gen(mel_s, f0, ctrl)

        if use_gan:
            disc.train()
            for p in disc.parameters():
                p.requires_grad_(True)
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                logits_real, _ = disc(mel_t, mel_s, ctrl)
                logits_fake, _ = disc(mel_pred.detach(), mel_s, ctrl)
                loss_d = F.relu(1.0 - logits_real).mean() + F.relu(1.0 + logits_fake).mean()
            scaler_d.scale(loss_d).backward()
            scaler_d.unscale_(opt_d)
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
            scaler_d.step(opt_d)
            scaler_d.update()
            run_d += float(loss_d.item())

        if use_gan:
            disc.eval()
            for p in disc.parameters():
                p.requires_grad_(False)
        opt_g.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            l1_mel = F.l1_loss(mel_pred, mel_t)
            # Frequency-axis harmonic ridge sharpness loss (crucial for crisp Ht/Ho/Hr without inter-harmonic fuzz!)
            df_p = mel_pred[:, 1:, :] - mel_pred[:, :-1, :]
            df_t = mel_t[:, 1:, :] - mel_t[:, :-1, :]
            l1_freq = F.l1_loss(df_p, df_t)
            # Second frequency derivative preserves harmonic peak curvature!
            d2f_p = df_p[:, 1:, :] - df_p[:, :-1, :]
            d2f_t = df_t[:, 1:, :] - df_t[:, :-1, :]
            l1_curv = F.l1_loss(d2f_p, d2f_t)

            growl_denom = torch.clamp(has_growl.sum() * 3.0 * mel_s.shape[2], min=1.0)
            loss_growl = (torch.abs(growl_pred - growl_gt) * has_growl).sum() / growl_denom

            cb = min(8, mel_s.shape[0])
            rev_ctrl = -ctrl[:cb].clone()
            rev_ctrl[:, 4, :] = 0.0
            non_hg_mask = (ctrl[:cb, 4:5, :] < 1e-3).float()
            mel_cyc, _ = gen(mel_pred[:cb], f0[:cb], rev_ctrl)
            loss_cycle = (torch.abs(mel_cyc - mel_s[:cb]) * non_hg_mask).mean()

            loss_g = l1_mel + 0.85 * l1_freq + 0.40 * l1_curv + 0.85 * loss_growl + 0.30 * loss_cycle

            if use_gan:
                logits_g, feats_fake = disc(mel_pred, mel_s, ctrl)
                with torch.no_grad():
                    _, feats_real = disc(mel_t, mel_s, ctrl)
                adv_l = -logits_g.mean()
                fm_l = sum(F.l1_loss(ff, fr.detach()) for ff, fr in zip(feats_fake, feats_real)) / float(len(feats_real))
                loss_g = loss_g + 0.07 * adv_l + 0.25 * fm_l

            # Supervise through frozen PC-NSF-HiFiGAN waveform STFT every 2 steps!
            if vocoder_loss is not None and (step % 2 == 0):
                sb = min(5, mel_s.shape[0])
                win = min(88, mel_s.shape[2])
                st = random.randint(0, max(0, mel_s.shape[2] - win))
                stft_l, cyc_v = vocoder_loss(
                    mel_pred[:sb, :, st : st + win].float(),
                    mel_t[:sb, :, st : st + win].float(),
                    f0[:sb, st : st + win],
                )
                loss_g = loss_g + 0.26 * stft_l + 0.28 * cyc_v

        scaler_g.scale(loss_g).backward()
        scaler_g.unscale_(opt_g)
        gn = torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.5)
        scaler_g.step(opt_g)
        scaler_g.update()

        if torch.isfinite(gn):
            update_ema(ema_gen, gen, decay=0.9992 if step > 1500 else 0.992)

        run_g += float(loss_g.item())

        if step % 100 == 0:
            dt = time.time() - t_log
            print(
                f"[S3-StyleGAN] step={step}/{args.total_steps} | loss_g={run_g / 100.0:.4f} | loss_d={run_d / 100.0:.4f} | lr={lr_cur:.2e} | {100.0 / max(1e-3, dt):.1f} it/s",
                flush=True,
            )
            run_g = 0.0
            run_d = 0.0
            t_log = time.time()

        if step % args.eval_every == 0 or step == args.total_steps:
            val_l1, base_l1, val_vstft = evaluate_style_adapter(
                ema_gen, val_loader, vocoder_loss, device, ckpt_dir / "val_wavs", step
            )
            val_score = val_l1 + 0.12 * val_vstft
            print(
                f"[S3-Eval] step={step} | val_mel_L1={val_l1:.4f} (unadapted={base_l1:.4f}, gain={base_l1 - val_l1:+.4f}) | voc_stft={val_vstft:.4f} | score={val_score:.4f}",
                flush=True,
            )
            torch.save(
                {
                    "step": step,
                    "gen": gen.state_dict(),
                    "ema": ema_gen.state_dict(),
                    "disc": disc.state_dict(),
                    "opt_g": opt_g.state_dict(),
                    "opt_d": opt_d.state_dict(),
                    "scaler_g": scaler_g.state_dict(),
                    "scaler_d": scaler_d.state_dict(),
                    "best_score": min(best_score, val_score),
                },
                latest_path,
            )
            if val_score < best_score:
                best_score = val_score
                no_improve_evals = 0
                torch.save(
                    {"step": step, "ema": ema_gen.state_dict(), "val_l1": val_l1, "val_voc_stft": val_vstft, "val_score": val_score},
                    ckpt_dir / "best.pt",
                )
                print(f"[S3-Eval] *** New best EMA StyleAdapter saved (score={val_score:.4f}) ***", flush=True)
            else:
                no_improve_evals += 1
                print(f"[S3-Eval] Anti-overfit watch: no_improve_evals={no_improve_evals}/8 (best={best_score:.4f})", flush=True)
                if step > 25000 and no_improve_evals >= 8:
                    print("[S3-Eval] Early stopping triggered to prevent overfitting; best.pt retained!", flush=True)
                    break


if __name__ == "__main__":
    main()
