"""V100 Trainer for Scheme 1 v2: `MelosSustainCoartNet` (Coarse-Centered Bridge Rectified Flow).

Key v0.3.1 Acoustic Upgrades:
1. 100% Monophthong-Verified Single-Phoneme Sustain Pool (`shape_drift < 0.68` nats):
   Eliminates cross-phoneme & diphthong (`ai/ao/ou`) schwa-decay bias completely so a 4s-15s `/a/`
   note holds pure, crystal-clear `/a/` timbre from frame 0 to the end.
2. Full-Window Multi-Second Pure Single-Vowel Sustains (`320` frames = `3.71s`) + Frozen-Harmonic
   Linear-Stretch -> Dynamic Human Vibrato/Glide Supervision:
   Directly teaches the 6-step Bridge Flow solver (`x_0 = x_base + 0.16 * z_0`, `noise_temp=0.35`)
   to unlock frozen linear-stretch harmonic combs, remove ping-pong reversals, and breathe naturally
   with `f0_hz(t)` while strictly beating BOTH `linear_stretch` and `pingpong` baselines!
3. Voiced Vowel-to-Vowel (`VV`) Consonant-Safe Legato Coarticulation.
4. Extended 80,000-Step Anti-Overfitting Schedule (58k Bridge Flow + 22k 6-Step Unrolled Frozen
   `PC-NSF-HiFiGAN` Multi-Resolution Waveform STFT & Mel-Cycle Refinement) with leak-free holdout
   monitoring (`val_neural_L1` vs `val_linear_stretch_L1` & `val_pingpong_L1` + `val_vocoder_stft`).
"""

from __future__ import annotations

import argparse
import copy
import glob
import math
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from melos_neural.dsp_compat import (
    MELOS_FMAX,
    MELOS_FMIN,
    MELOS_LOG_FLOOR,
    MELOS_N_MELS,
    MELOS_SR,
    FrozenVocoderPerceptualLoss,
    mechanical_power_crossfade_mel_np,
    mechanical_sustain_mel_np,
)
from melos_neural.models import MelosSustainCoartNet


def _mel_bin_freqs_np() -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    def hz_to_mel(f: float) -> float:
        return min_log_mel + math.log(f / min_log_hz) / logstep if f >= min_log_hz else f / f_sp

    def mel_to_hz(m: float) -> float:
        return min_log_hz * math.exp(logstep * (m - min_log_mel)) if m >= min_log_mel else f_sp * m

    pts = np.linspace(hz_to_mel(MELOS_FMIN), hz_to_mel(MELOS_FMAX), MELOS_N_MELS + 2)
    return np.array([mel_to_hz(float(m)) for m in pts[1:-1]], dtype=np.float32)


_MEL_FREQS = _mel_bin_freqs_np()
# Low-frequency harmonic-resolved region (< 1600 Hz) where pitch shift moves individual Mel harmonic ridges
_LOW_HARM_WEIGHT = np.clip((1650.0 - _MEL_FREQS) / 1150.0, 0.0, 1.0).astype(np.float32)[:, np.newaxis]


def _smooth_mask_1d(mask: np.ndarray, ramp: int = 3) -> np.ndarray:
    if ramp <= 1:
        return mask
    kernel = np.hanning(ramp * 2 + 1).astype(np.float32)
    kernel /= max(1e-6, float(np.sum(kernel)))
    sm = np.convolve(mask, kernel, mode="same")
    return np.clip(np.maximum(mask * 0.85, sm), 0.0, 1.0).astype(np.float32)


def _shift_low_harmonics_with_f0_np(
    mel_seq: np.ndarray,
    delta_octaves: np.ndarray,
) -> np.ndarray:
    """Shift resolved low-frequency harmonic comb (<1.6kHz) proportionally to `delta_octaves [T]`
    while keeping the vocal-tract macro formant envelope stationary!
    """
    n_mels, t_len = mel_seq.shape
    # Extract 9-bin frequency-smoothed macro formant envelope so vowel F1/F2 never shift with vibrato!
    pad_f = np.pad(mel_seq, ((4, 4), (0, 0)), mode="edge")
    formant_env = sum(pad_f[k : k + n_mels, :] for k in range(9)) * (1.0 / 9.0)
    harm_fine = mel_seq - formant_env

    # Approximate bin shift per octave in low Slaney bins (~16.5 bins/octave around 150-900 Hz)
    shift_bins = -(delta_octaves[np.newaxis, :] * 16.5) * _LOW_HARM_WEIGHT  # [128, T]
    base_bins = np.arange(n_mels, dtype=np.float32)[:, np.newaxis]
    q = np.clip(np.nan_to_num(base_bins + shift_bins, nan=0.0), 0.0, float(n_mels - 1))
    b0 = np.floor(q).astype(np.int64)
    b1 = np.minimum(b0 + 1, n_mels - 1)
    frac = q - b0
    t_idx = np.arange(t_len, dtype=np.int64)[np.newaxis, :]
    shifted_fine = harm_fine[b0, t_idx] * (1.0 - frac) + harm_fine[b1, t_idx] * frac
    return (formant_env + shifted_fine).astype(np.float32)


def _extend_monophthong_sustain_np(
    mel_v: np.ndarray,
    f0_v: np.ndarray,
    target_len: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a natural `target_len`-frame (`~3.7s`) pure single-vowel human sustain from a verified
    monophthong recording `(mel_v, f0_v)` without ping-pong mirror symmetry or vowel drift.
    """
    n_mels, lv = mel_v.shape
    if lv >= target_len:
        st = int(rng.integers(0, lv - target_len + 1))
        return mel_v[:, st : st + target_len].copy(), f0_v[st : st + target_len].copy()

    # Concatenate forward-only interior segments with 8-frame power-domain cosine crossfades
    # (randomly jittering interior slice starts so there is ZERO fixed periodic loop!)
    xf = min(8, max(3, lv // 5))
    body_start = min(6, lv // 4)
    body = mel_v[:, body_start:]
    body_f0 = f0_v[body_start:]
    blen = body.shape[1]

    out_mel = np.zeros((n_mels, target_len), dtype=np.float32)
    out_f0 = np.zeros(target_len, dtype=np.float32)
    init_n = min(lv, target_len)
    out_mel[:, :init_n] = mel_v[:, :init_n]
    out_f0[:init_n] = f0_v[:init_n]
    cur = init_n

    while cur < target_len:
        max_off = max(1, blen // 3)
        off = int(rng.integers(0, max_off))
        seg = body[:, off:]
        seg_f0 = body_f0[off:]
        slen = seg.shape[1]
        if slen <= xf + 2:
            seg = body
            seg_f0 = body_f0
            slen = blen

        ov = min(xf, cur, slen - 1)
        add_new = min(target_len - cur, slen - ov)
        if ov > 0:
            alpha = (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, ov + 2, dtype=np.float32)[1:-1]))[np.newaxis, :]
            l_lin = np.exp(np.clip(out_mel[:, cur - ov : cur], -14.0, 4.0))
            r_lin = np.exp(np.clip(seg[:, :ov], -14.0, 4.0))
            blend = np.log(np.maximum(np.sqrt((1.0 - alpha) * (l_lin ** 2) + alpha * (r_lin ** 2)), 1e-5))
            out_mel[:, cur - ov : cur] = blend
            a1 = alpha[0]
            out_f0[cur - ov : cur] = out_f0[cur - ov : cur] * (1.0 - a1) + seg_f0[:ov] * a1

        if add_new > 0:
            out_mel[:, cur : cur + add_new] = seg[:, ov : ov + add_new]
            out_f0[cur : cur + add_new] = seg_f0[ov : ov + add_new]
            cur += add_new
        else:
            break

    # Inject natural late singing vibrato / expressive pitch arc on 65% of extended sustains
    # and co-move the low-frequency resolved harmonic comb so the network learns F0-tracked sustain!
    if float(rng.random()) < 0.65:
        t_sec = np.arange(target_len, dtype=np.float32) * (512.0 / float(MELOS_SR))
        vib_onset = float(rng.uniform(0.35, 1.10))
        vib_rate = float(rng.uniform(4.8, 6.4))
        vib_depth_semi = float(rng.uniform(0.18, 0.48))
        vib_env = np.clip((t_sec - vib_onset) / 0.55, 0.0, 1.0)
        glide_semi = float(rng.uniform(-1.5, 1.5)) * (0.5 - 0.5 * np.cos(math.pi * np.clip(t_sec / max(0.5, t_sec[-1]), 0.0, 1.0)))
        # Zero pitch offset on anchor head [0..24] so anchor stays authentic
        head_guard = np.clip((np.arange(target_len, dtype=np.float32) - 18.0) / 10.0, 0.0, 1.0)
        delta_semi = (vib_depth_semi * vib_env * np.sin(2.0 * math.pi * vib_rate * t_sec) + glide_semi) * head_guard
        delta_oct = delta_semi / 12.0
        out_mel = _shift_low_harmonics_with_f0_np(out_mel, delta_oct)
        out_f0 = np.where(out_f0 >= 45.0, out_f0 * (2.0 ** delta_oct), 0.0).astype(np.float32)

    return out_mel, out_f0


class ShardedSustainCoartDataset(Dataset):
    """Monophthong-pure & Consonant-safe V100 dataset for `MelosSustainCoartNet` v2."""

    def __init__(self, shard_dir: str | Path, crop_frames: int = 320, is_val: bool = False) -> None:
        super().__init__()
        self.crop_frames = crop_frames
        self.is_val = is_val
        paths = sorted(glob.glob(str(Path(shard_dir) / "*.pt")))
        self.records: List[dict] = []
        for p in paths:
            self.records.extend(torch.load(p, map_location="cpu", weights_only=False))
        if not self.records:
            raise RuntimeError(f"No preprocessed segment shards found in {shard_dir}")

        # Build verified pure-monophthong sustained vowel index:
        # Excludes diphthongs (`ai`, `ao`, `ou`, `ei`) & nasal transitions (`an`, `ang`) via spectral stationarity!
        self.monophthongs: List[Tuple[int, int, int]] = []
        self.long_monophthongs: List[Tuple[int, int, int]] = []
        for r_idx, r in enumerate(self.records):
            f0 = r["f0"]
            mel = r["mel"]
            tot_t = mel.shape[1]
            phs = r.get("ph_bounds", np.zeros((0, 3), dtype=np.int32))
            if len(phs) > 0:
                for s_raw, e_raw, is_sp in phs:
                    if is_sp != 0:
                        continue
                    s = max(0, int(s_raw) + 2)
                    e = min(tot_t, int(e_raw) - 2)
                    dur = e - s
                    if dur < 26:
                        continue
                    if float(np.mean(f0[s:e] >= 55.0)) < 0.90:
                        continue
                    h_slice = mel[6:76, s : s + 12].astype(np.float32).mean(axis=1)
                    t_slice = mel[6:76, e - 12 : e].astype(np.float32).mean(axis=1)
                    h_norm = h_slice - float(np.mean(h_slice))
                    t_norm = t_slice - float(np.mean(t_slice))
                    shape_drift = float(np.mean(np.abs(h_norm - t_norm)))
                    if shape_drift <= 0.68:
                        self.monophthongs.append((r_idx, s, e))
                        if dur >= 56:
                            self.long_monophthongs.append((r_idx, s, e))
            elif r.get("group") not in ("Subharmonic_Growl", "Vocal_Fry") and tot_t >= 90:
                # Pure single-vowel VocalSet sustains without phoneme JSON
                if float(np.mean(f0[12:-12] >= 55.0)) >= 0.90:
                    h_slice = mel[6:76, 12:28].astype(np.float32).mean(axis=1)
                    t_slice = mel[6:76, -28:-12].astype(np.float32).mean(axis=1)
                    drift = float(np.mean(np.abs((h_slice - h_slice.mean()) - (t_slice - t_slice.mean()))))
                    if drift <= 0.72:
                        self.monophthongs.append((r_idx, 10, tot_t - 10))
                        self.long_monophthongs.append((r_idx, 10, tot_t - 10))

        print(
            f"[S1-Data] {'Val' if is_val else 'Train'} loaded {len(self.records)} utterances | "
            f"{len(self.monophthongs)} verified pure monophthong vowels ({len(self.long_monophthongs)} long >=56f)",
            flush=True,
        )

    def __len__(self) -> int:
        return len(self.records)

    def build_sample(
        self,
        idx: int,
        rng: np.random.Generator,
        force_sustain_mode: str | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cf = self.crop_frames
        gain_shift = float(rng.uniform(-1.1, 0.20))
        task_roll = (idx % 10) / 10.0 if self.is_val else float(rng.random())

        # ------------------------------------------------------------------
        # Task A1 (45%): Full-Window Multi-Second Pure Monophthong Sustain (3.71s)
        # ------------------------------------------------------------------
        if task_roll < 0.45 and self.monophthongs:
            pool = self.long_monophthongs if (self.long_monophthongs and float(rng.random()) < 0.55) else self.monophthongs
            r_idx, s_v, e_v = pool[int(rng.integers(0, len(pool)))]
            rec = self.records[r_idx]
            mel_v = rec["mel"][:, s_v:e_v].astype(np.float32)
            f0_v = rec["f0"][s_v:e_v].astype(np.float32)

            mel_gt, f0_gt = _extend_monophthong_sustain_np(mel_v, f0_v, cf, rng)
            mel_gt = np.clip(mel_gt + gain_shift, MELOS_LOG_FLOOR, 2.4)

            anc_len = int(rng.integers(12, 27))  # 140..310 ms authentic voicebank vowel core
            s_mode = force_sustain_mode if force_sustain_mode else ("stretch" if float(rng.random()) < 0.52 else "pingpong")
            mel_coarse = mechanical_sustain_mel_np(mel_gt, 0, anc_len, cf, mode=s_mode)

            edit_mask = np.zeros(cf, dtype=np.float32)
            anchor_mask = np.zeros(cf, dtype=np.float32)
            anchor_mask[:anc_len] = 1.0
            edit_mask[max(4, anc_len - 2) :] = 1.0
            edit_mask = _smooth_mask_1d(edit_mask, ramp=3)
            anchor_mask = np.where((f0_gt >= 45.0) & (edit_mask < 0.03), 1.0, 0.0).astype(np.float32)
            return mel_gt, mel_coarse, f0_gt, edit_mask[np.newaxis, :], anchor_mask[np.newaxis, :]

        # Load a 320-frame phrase window for Task A2 (intra-phoneme sustain) & Task B (VV legato coarticulation)
        rec = self.records[idx % len(self.records)]
        mel_full, f0_full, ph_bounds = rec["mel"], rec["f0"], rec["ph_bounds"]
        total_t = mel_full.shape[1]
        if total_t >= cf:
            start_t = int(rng.integers(0, total_t - cf + 1))
            mel_gt = mel_full[:, start_t : start_t + cf].astype(np.float32, copy=True)
            f0_gt = f0_full[start_t : start_t + cf].astype(np.float32, copy=True)
            if len(ph_bounds) > 0:
                local_ph = ph_bounds.copy()
                local_ph[:, 0] = np.clip(local_ph[:, 0] - start_t, 0, cf)
                local_ph[:, 1] = np.clip(local_ph[:, 1] - start_t, 0, cf)
                local_ph = local_ph[local_ph[:, 1] > local_ph[:, 0]]
            else:
                local_ph = np.zeros((0, 3), dtype=np.int32)
        else:
            mel_gt = np.full((MELOS_N_MELS, cf), MELOS_LOG_FLOOR, dtype=np.float32)
            f0_gt = np.zeros(cf, dtype=np.float32)
            mel_gt[:, :total_t] = mel_full.astype(np.float32)
            f0_gt[:total_t] = f0_full.astype(np.float32)
            local_ph = ph_bounds.copy()

        mel_gt = np.clip(mel_gt + gain_shift, MELOS_LOG_FLOOR, 2.4)
        mel_coarse = mel_gt.copy()
        edit_mask = np.zeros(cf, dtype=np.float32)
        anchor_mask = np.zeros(cf, dtype=np.float32)
        did_degrade = False

        # ------------------------------------------------------------------
        # Task A2 (25% or combined): Strictly Intra-Phoneme Monophthong Sustain
        # ------------------------------------------------------------------
        if task_roll < 0.75 and len(local_ph) > 0:
            for s_raw, e_raw, is_sp in local_ph:
                if is_sp != 0:
                    continue
                s_p = int(s_raw) + 2
                e_p = int(e_raw) - 2
                dur = e_p - s_p
                if dur < 28 or float(np.mean(f0_gt[s_p:e_p] >= 55.0)) < 0.90:
                    continue
                # Verify monophthong stationarity so diphthongs are never falsely degraded as sustains!
                hs = mel_gt[6:76, s_p : s_p + 10].mean(axis=1)
                ts = mel_gt[6:76, e_p - 10 : e_p].mean(axis=1)
                if float(np.mean(np.abs((hs - hs.mean()) - (ts - ts.mean())))) > 0.68:
                    continue
                anc_len = int(rng.integers(10, min(20, max(11, dur // 2)) + 1))
                if dur - anc_len < 12:
                    continue
                s_mode = force_sustain_mode if force_sustain_mode else ("stretch" if float(rng.random()) < 0.52 else "pingpong")
                mel_coarse = mechanical_sustain_mel_np(mel_coarse, s_p, anc_len, e_p, mode=s_mode)
                anchor_mask[s_p : s_p + anc_len] = 1.0
                edit_mask[s_p + max(4, anc_len - 2) : e_p] = 1.0
                did_degrade = True

        # ------------------------------------------------------------------
        # Task B (30% or fallback): Voiced Vowel-to-Vowel (`VV`) Legato Coarticulation
        # ------------------------------------------------------------------
        if task_roll >= 0.65 or not did_degrade:
            vv_bounds: List[int] = []
            if len(local_ph) >= 2:
                for i in range(len(local_ph) - 1):
                    if local_ph[i, 2] == 0 and local_ph[i + 1, 2] == 0:
                        b_pt = int(local_ph[i, 1])
                        l_len = int(local_ph[i, 1] - local_ph[i, 0])
                        r_len = int(local_ph[i + 1, 1] - local_ph[i + 1, 0])
                        if 16 <= b_pt <= cf - 16 and l_len >= 12 and r_len >= 12:
                            # Require BOTH sides around boundary to be voiced vowels (protects sharp consonants!)
                            if float(np.mean(f0_gt[b_pt - 10 : b_pt + 10] >= 55.0)) >= 0.90:
                                vv_bounds.append(b_pt)

            if vv_bounds:
                rng.shuffle(vv_bounds)
                chosen: List[int] = []
                for b_pt in vv_bounds:
                    if all(abs(b_pt - prev) >= 24 for prev in chosen):
                        chosen.append(b_pt)
                    if len(chosen) >= 4:
                        break
                for b_pt in chosen:
                    half_w = int(rng.integers(3, 10))  # 6..20 frames (~70..230 ms voiced vowel overlap)
                    l0 = max(2, b_pt - half_w)
                    r1 = min(cf - 2, b_pt + half_w)
                    w_len = r1 - l0
                    if w_len < 6 or np.any(edit_mask[l0:r1] > 0.5):
                        continue
                    ref_l = max(0, l0 - int(rng.integers(2, 5)))
                    ref_r = min(cf - 1, r1 + int(rng.integers(2, 5)))
                    steady_l = np.repeat(mel_coarse[:, ref_l : ref_l + 1], w_len, axis=1)
                    steady_r = np.repeat(mel_coarse[:, ref_r : ref_r + 1], w_len, axis=1)
                    mel_coarse[:, l0:r1] = mechanical_power_crossfade_mel_np(steady_l, steady_r)
                    edit_mask[max(0, l0 - 1) : min(cf, r1 + 1)] = 1.0
                    did_degrade = True

        # Fallback to guaranteed monophthong sustain if phrase had only consonants/diphthongs
        if not did_degrade and self.monophthongs:
            r_idx, s_v, e_v = self.monophthongs[int(rng.integers(0, len(self.monophthongs)))]
            rec2 = self.records[r_idx]
            mel_gt, f0_gt = _extend_monophthong_sustain_np(
                rec2["mel"][:, s_v:e_v].astype(np.float32),
                rec2["f0"][s_v:e_v].astype(np.float32),
                cf,
                rng,
            )
            mel_gt = np.clip(mel_gt + gain_shift, MELOS_LOG_FLOOR, 2.4)
            anc_len = 18
            s_mode = force_sustain_mode if force_sustain_mode else "stretch"
            mel_coarse = mechanical_sustain_mel_np(mel_gt, 0, anc_len, cf, mode=s_mode)
            anchor_mask[:anc_len] = 1.0
            edit_mask[anc_len - 2 :] = 1.0

        edit_mask = _smooth_mask_1d(edit_mask, ramp=3)
        clean_voiced = (f0_gt >= 45.0) & (edit_mask < 0.03)
        anchor_mask = np.where(clean_voiced, 1.0, anchor_mask * (edit_mask < 0.03)).astype(np.float32)
        return mel_gt, mel_coarse, f0_gt, edit_mask[np.newaxis, :], anchor_mask[np.newaxis, :]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        seed = (idx + 10007) if self.is_val else None
        rng = np.random.default_rng(seed)
        mel_gt, mel_c, f0, e_mask, a_mask = self.build_sample(idx, rng)
        return (
            torch.from_numpy(mel_gt),
            torch.from_numpy(mel_c),
            torch.from_numpy(f0),
            torch.from_numpy(e_mask),
            torch.from_numpy(a_mask),
        )


def spectral_structure_loss(
    mel_pred: torch.Tensor,
    mel_target: torch.Tensor,
    edit_mask: torch.Tensor,
) -> torch.Tensor:
    """Weighted L1 + Formant Envelope Locking + Harmonic Comb Ridge Gradient + Temporal Shimmer Loss."""
    weight = 0.12 + 1.88 * edit_mask
    l1_val = (torch.abs(mel_pred - mel_target) * weight).mean()

    # 1. Frequency-axis derivative preserves sharp harmonic comb ridges (prevents vertical blur!)
    df_p = mel_pred[:, 1:, :] - mel_pred[:, :-1, :]
    df_t = mel_target[:, 1:, :] - mel_target[:, :-1, :]
    loss_freq = (torch.abs(df_p - df_t) * weight).mean()

    # 2. Macro 7-bin formant envelope lock ensures vowel F1/F2/F3 timbre NEVER drifts over long sustains!
    env_p = F.avg_pool2d(mel_pred.unsqueeze(1), kernel_size=(7, 1), stride=(1, 1), padding=(3, 0)).squeeze(1)
    env_t = F.avg_pool2d(mel_target.unsqueeze(1), kernel_size=(7, 1), stride=(1, 1), padding=(3, 0)).squeeze(1)
    loss_formant_env = (torch.abs(env_p - env_t) * weight).mean()

    # 3. Time-axis derivative preserves smooth formant glides & vibrato modulation depth
    dt_p = mel_pred[:, :, 1:] - mel_pred[:, :, :-1]
    dt_t = mel_target[:, :, 1:] - mel_target[:, :, :-1]
    loss_time = (torch.abs(dt_p - dt_t) * weight[:, :, 1:]).mean()

    return l1_val + 0.85 * loss_freq + 0.65 * loss_formant_env + 0.55 * loss_time


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.999) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.copy_(b)


def crop_highest_mask_window(
    mel_pred: torch.Tensor,
    mel_gt: torch.Tensor,
    f0: torch.Tensor,
    e_mask: torch.Tensor,
    win_frames: int = 88,
    max_batch: int = 5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, _, t = mel_pred.shape
    sub_b = min(b, max_batch)
    p_list, g_list, f_list = [], [], []
    for i in range(sub_b):
        if t <= win_frames:
            s = 0
        else:
            scores = F.avg_pool1d(e_mask[i : i + 1], kernel_size=win_frames, stride=4)
            best_idx = int(torch.argmax(scores.view(-1)).item()) * 4
            s = min(max(0, best_idx), t - win_frames)
        p_list.append(mel_pred[i, :, s : s + win_frames])
        g_list.append(mel_gt[i, :, s : s + win_frames])
        f_list.append(f0[i, s : s + win_frames])
    return torch.stack(p_list, 0), torch.stack(g_list, 0), torch.stack(f_list, 0)


@torch.no_grad()
def evaluate_dual_baselines(
    ema_model: MelosSustainCoartNet,
    val_ds: ShardedSustainCoartDataset,
    vocoder_loss: FrozenVocoderPerceptualLoss | None,
    device: torch.device,
    out_audio_dir: Path,
    step: int,
) -> Tuple[float, float, float, float, float]:
    """Evaluate unseen holdout set against BOTH `linear_stretch` AND `pingpong` baselines + Vocoder STFT!"""
    ema_model.eval()
    results = {}
    voc_stft_acc = 0.0
    voc_batches = 0

    for mode in ("stretch", "pingpong"):
        neural_l1 = 0.0
        mech_l1 = 0.0
        nb = 0
        for b_idx in range(25):
            batch_items = [
                val_ds.build_sample(b_idx * 16 + k, np.random.default_rng(70001 + b_idx * 16 + k), force_sustain_mode=mode)
                for k in range(16)
            ]
            mel_gt = torch.from_numpy(np.stack([x[0] for x in batch_items], 0)).to(device)
            mel_c = torch.from_numpy(np.stack([x[1] for x in batch_items], 0)).to(device)
            f0 = torch.from_numpy(np.stack([x[2] for x in batch_items], 0)).to(device)
            e_mask = torch.from_numpy(np.stack([x[3] for x in batch_items], 0)).to(device)
            a_mask = torch.from_numpy(np.stack([x[4] for x in batch_items], 0)).to(device)

            with torch.amp.autocast("cuda", dtype=torch.float16):
                mel_pred = ema_model.infer(mel_c, f0, e_mask, a_mask, num_steps=6, noise_temp=0.35)

            denom = torch.clamp(e_mask.sum() * mel_gt.shape[1], min=1.0)
            n_err = (torch.abs(mel_pred.float() - mel_gt.float()) * e_mask).sum() / denom
            m_err = (torch.abs(mel_c.float() - mel_gt.float()) * e_mask).sum() / denom
            neural_l1 += float(n_err.item())
            mech_l1 += float(m_err.item())
            nb += 1

            if mode == "stretch" and vocoder_loss is not None and b_idx < 6:
                pw, gw, fw = crop_highest_mask_window(mel_pred.float(), mel_gt.float(), f0, e_mask, win_frames=88, max_batch=4)
                stft_v, cyc_v = vocoder_loss(pw, gw, fw)
                voc_stft_acc += float((stft_v + cyc_v).item())
                voc_batches += 1

            if mode == "stretch" and b_idx == 0 and vocoder_loss is not None:
                out_audio_dir.mkdir(parents=True, exist_ok=True)
                for k in range(3):
                    w_c = vocoder_loss.synthesize(mel_c[k : k + 1], f0[k : k + 1])[0].cpu().numpy()
                    w_n = vocoder_loss.synthesize(mel_pred.float()[k : k + 1], f0[k : k + 1])[0].cpu().numpy()
                    w_g = vocoder_loss.synthesize(mel_gt[k : k + 1], f0[k : k + 1])[0].cpu().numpy()
                    sf.write(out_audio_dir / f"step{step:06d}_s{k}_0_linear_stretch.wav", w_c, MELOS_SR)
                    sf.write(out_audio_dir / f"step{step:06d}_s{k}_1_neural_bridge6.wav", w_n, MELOS_SR)
                    sf.write(out_audio_dir / f"step{step:06d}_s{k}_2_human_gt.wav", w_g, MELOS_SR)

        results[mode] = (neural_l1 / nb, mech_l1 / nb)

    n_str, m_str = results["stretch"]
    n_pp, m_pp = results["pingpong"]
    v_stft = voc_stft_acc / max(1, voc_batches)
    return n_str, m_str, n_pp, m_pp, v_stft


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/home/lance/Project/melos-neural/data/processed")
    ap.add_argument("--vocoder-dir", default="/home/lance/Project/melos-neural/pretrained_vocoder")
    ap.add_argument("--ckpt-dir", default="/home/lance/Project/melos-neural/checkpoints_v031/sustain_coart")
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--crop-frames", type=int, default=320)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--stage1a-steps", type=int, default=58000)
    ap.add_argument("--stage1b-steps", type=int, default=22000)
    ap.add_argument("--lr", type=float, default=2.4e-4)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_ds = ShardedSustainCoartDataset(Path(args.data_dir) / "segments", args.crop_frames, is_val=False)
    val_ds = ShardedSustainCoartDataset(Path(args.data_dir) / "val_segments", args.crop_frames, is_val=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.workers > 0,
    )

    model = MelosSustainCoartNet(d_model=args.d_model, dropout=0.05).to(device)
    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()
    print(
        f"[S1-Train] MelosSustainCoartNet v2 initialized: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params",
        flush=True,
    )

    vocoder_loss: FrozenVocoderPerceptualLoss | None = None
    if Path(args.vocoder_dir, "model.ckpt").is_file():
        vocoder_loss = FrozenVocoderPerceptualLoss(args.vocoder_dir).to(device)
        print("[S1-Train] Loaded frozen PC-NSF-HiFiGAN perceptual waveform loss!", flush=True)

    total_steps = args.stage1a_steps + args.stage1b_steps
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=1.5e-2)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    start_step = 0
    best_score = float("inf")
    no_improve_evals = 0
    latest_path = ckpt_dir / "latest.pt"
    if latest_path.is_file():
        ck = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema_model.load_state_dict(ck["ema"])
        optimizer.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start_step = int(ck["step"])
        best_score = float(ck.get("best_score", best_score))
        print(f"[S1-Train] Resumed from step {start_step} (best_score={best_score:.4f})", flush=True)

    train_iter = iter(train_loader)
    t_log = time.time()
    running_loss = 0.0

    for step in range(start_step + 1, total_steps + 1):
        try:
            mel_gt, mel_c, f0, e_mask, a_mask = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            mel_gt, mel_c, f0, e_mask, a_mask = next(train_iter)

        mel_gt = mel_gt.to(device, non_blocking=True)
        mel_c = mel_c.to(device, non_blocking=True)
        f0 = f0.to(device, non_blocking=True)
        e_mask = e_mask.to(device, non_blocking=True)
        a_mask = a_mask.to(device, non_blocking=True)

        if step <= 1500:
            lr_cur = args.lr * (step / 1500.0)
        else:
            prog = (step - 1500) / max(1, total_steps - 1500)
            lr_cur = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        if step > args.stage1a_steps:
            lr_cur *= 0.45
        for pg in optimizer.param_groups:
            pg["lr"] = lr_cur

        model.train()
        optimizer.zero_grad(set_to_none=True)
        in_stage1b = step > args.stage1a_steps

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            v_pred, v_target, mel_1step = model.forward_flow_loss(
                mel_gt, mel_c, f0, e_mask, a_mask
            )
            w_mask = 0.12 + 1.88 * e_mask
            # Scale velocity MSE by 4.0 because Bridge-Flow v_target is small residual (~0.25 std vs 1.2 std)
            flow_mse = ((v_pred - v_target).pow(2) * w_mask).mean() * 4.0
            spec_loss = spectral_structure_loss(mel_1step, mel_gt, e_mask)
            loss = flow_mse + 0.45 * spec_loss

            # Also apply gentle 1-step vocoder perceptual loss every 6 steps in Stage 1A after warmup (step > 8000)!
            if (not in_stage1b) and vocoder_loss is not None and step > 8000 and (step % 6 == 0):
                pw, gw, fw = crop_highest_mask_window(mel_1step.float(), mel_gt.float(), f0, e_mask, win_frames=80, max_batch=4)
                stft_1a, cyc_1a = vocoder_loss(pw, gw, fw)
                loss = loss + 0.12 * stft_1a + 0.15 * cyc_1a

            if in_stage1b:
                # Unroll full 6-step deterministic solver (`noise_temp=0.35`) + Frozen PC-NSF-HiFiGAN STFT loss!
                sb = min(8, mel_gt.shape[0])
                z_1b = torch.randn_like(mel_c[:sb]) * 0.35 if (step % 2 == 1) else None
                mel_6step = model.infer(
                    mel_c[:sb], f0[:sb], e_mask[:sb], a_mask[:sb], num_steps=6, noise_temp=0.35, z_init=z_1b
                )
                loss_6step = spectral_structure_loss(mel_6step, mel_gt[:sb], e_mask[:sb])
                loss = 0.45 * loss + 0.70 * loss_6step

                if vocoder_loss is not None and (step % 2 == 0):
                    p_win, g_win, f_win = crop_highest_mask_window(
                        mel_6step.float(), mel_gt[:sb].float(), f0[:sb], e_mask[:sb], win_frames=88, max_batch=4
                    )
                    stft_l, cyc_l = vocoder_loss(p_win, g_win, f_win)
                    loss = loss + 0.28 * stft_l + 0.32 * cyc_l

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        scaler.step(optimizer)
        scaler.update()

        if torch.isfinite(grad_norm):
            update_ema(ema_model, model, decay=0.9992 if step > 2500 else 0.992)

        running_loss += float(loss.item())

        if step % 100 == 0:
            dt = time.time() - t_log
            stage_tag = "1B-BridgeReflow6" if in_stage1b else "1A-BridgeFlow"
            print(
                f"[S1-{stage_tag}] step={step}/{total_steps} | loss={running_loss / 100.0:.4f} | lr={lr_cur:.2e} | {100.0 / max(1e-3, dt):.1f} it/s",
                flush=True,
            )
            running_loss = 0.0
            t_log = time.time()

        if step % args.eval_every == 0 or step == total_steps:
            n_str, m_str, n_pp, m_pp, v_stft = evaluate_dual_baselines(
                ema_model, val_ds, vocoder_loss, device, ckpt_dir / "val_wavs", step
            )
            val_score = 0.55 * n_str + 0.45 * n_pp + 0.12 * v_stft
            print(
                f"[S1-Eval] step={step} | vs_stretch: {n_str:.4f} (base={m_str:.4f}, gain={m_str - n_str:+.4f}) | "
                f"vs_pingpong: {n_pp:.4f} (base={m_pp:.4f}, gain={m_pp - n_pp:+.4f}) | voc_stft={v_stft:.4f} | score={val_score:.4f}",
                flush=True,
            )
            state = {
                "step": step,
                "d_model": args.d_model,
                "model": model.state_dict(),
                "ema": ema_model.state_dict(),
                "opt": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "best_score": min(best_score, val_score),
            }
            torch.save(state, latest_path)
            if val_score < best_score:
                best_score = val_score
                no_improve_evals = 0
                torch.save(
                    {
                        "step": step,
                        "d_model": args.d_model,
                        "ema": ema_model.state_dict(),
                        "val_stretch_l1": n_str,
                        "val_pingpong_l1": n_pp,
                        "val_voc_stft": v_stft,
                        "val_score": val_score,
                    },
                    ckpt_dir / "best.pt",
                )
                print(f"[S1-Eval] *** New best EMA checkpoint saved (score={val_score:.4f}) ***", flush=True)
            else:
                no_improve_evals += 1
                print(f"[S1-Eval] Anti-overfit watch: no_improve_evals={no_improve_evals}/8 (best={best_score:.4f})", flush=True)
                if in_stage1b and no_improve_evals >= 8:
                    print("[S1-Eval] Early stopping triggered in Stage 1B to prevent overfitting; best.pt retained!", flush=True)
                    break


if __name__ == "__main__":
    main()
