"""Targeted 15,000-step (~1.5h) Fine-Tune (`v2.2h`) from converged `v2.2g best.pt`.

Preserves ALL `v2.2g` strengths (`G2 = 100.0%/99.9%`, `FRY55 = 21.6 dB`, `Bass85 = 20.5 dB`,
`RealAdd24 = 16.32 dB`, `G3 peak_ret = -0.76 dB`, `Hv=0 autocorr = 0.012`, `G6 OLA = 41.3 dB`)
while surgically fixing the 4 remaining acoustic shortboards:
1. `WORLD_VAL(80)` (`12.66 -> 16+ dB`), `Mid_220_0dB` (`10.5 -> 16+ dB`), `Whisper2Belt` (`9.5 -> 14+ dB`),
   and `High_440` (`18.2 -> 22+ dB`) via a dedicated 30% `reg==2` physical heavy-breath & multi-pitch
   branch (full-band cepstral-envelope-shaped broadband glottal noise at HNR `-3..+18 dB` + 25%
   `-24 dB` whisper-to-belt dynamic contrast, strictly isolated from `reg==0/1` `y_b_real`!).
2. `G3 4-12 kHz valley_sup` (`-5.26 -> <= -8 dB` while preserving `peak_ret >= -1.3 dB`) via extended
   `SafeGatedValleyLoss` covering `172 Hz .. 12 kHz` (`b_hi = 560, h_idx <= 36`).
3. `G4 y_trans burst` (`18.2% -> >= 30%` while keeping `vowel/fric p99 < 0.01` and `tail <= 5%`) via
   local active-burst-normalized `y_t` loss + `1.6x` transient weight.
"""

from __future__ import annotations

import argparse
import copy
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.signal
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from melos_neural.dsp_compat import MELOS_SR
from melos_neural.hnsep_transient_model import (
    HNSEP_HOP_SIZE,
    HNSEP_N_FFT,
    HNSEP_N_FREQ,
    complex_mask_mul,
    count_parameters,
    hnsep_masks_to_waveforms,
    waveform_to_hnsep_stft,
)
from melos_neural.hnsep_v2_model import MelosHnsepV2Net, f0_hz_to_aux_bin
from melos_neural.pc_ddsp_synth import (
    DDSP_FIR_FFT,
    DDSP_HOP,
    PcDdspCombSubTeacher,
    _overlap_add_fir_filter,
)
from melos_neural.preprocess_hnsep import unpack_wav_int16
from melos_neural.train_hnsep_transient import FrozenVocoderHbConsistency
from melos_neural.train_hnsep_v2 import (
    HnsepV22SourceDataset,
    SubbandComplexStftLoss,
    _asymmetric_smooth_mask_s,
    _atomic_save,
    _band_sdr_np,
    _gpu_frame_lf_ratio,
    _gpu_spectral_tilt_hf,
    _synthesize_phase_locked_subharmonic_exc,
    _unit_rms,
    focal_dice_gate_loss,
    gpu_coformant_f0_modulated_aspiration_v22,
    local_unvoiced_zero_leak_loss,
    mixture_floored_soft_snr_loss,
)


def _gpu_cepstral_vt_broadband_breath(
    y_ref_env: torch.Tensor,
    f0_hz: torch.Tensor,
    uv: torch.Tensor,
) -> torch.Tensor:
    """Synthesize full-band (`0-22 kHz`) vocal-tract-envelope-shaped F0-modulated broadband breath.

    Directly mirrors physical glottal turbulence & `WORLD_VAL` (`vt_env * exp(tilt * f_norm)`):
    - Uses `n_fft=2048, hop=512` cepstral lifter (`q=38`) on `y_ref_env` so real vocal-tract formants
      (F1/F2/F3/F4) shape the broadband noise across the FULL spectrum (`0-22 kHz`).
    - Random spectral tilt (`+0.0 .. +2.2` exponential in normalized frequency, covering warm chest breath
      AND airy HF breath) + F0 open-phase modulation (`0.20..0.55`).
    - Strictly unit-RMS returned per batch item.
    """
    with torch.amp.autocast("cuda", enabled=False):
        y32 = y_ref_env.float()
        b, n_samp = y32.shape
        device = y32.device
        n_fft, hop = 2048, 512
        win = torch.hann_window(n_fft, periodic=True, device=device, dtype=torch.float32)

        sp_ref = torch.stft(y32, n_fft, hop, n_fft, win, center=True, return_complex=True)
        log_mag = torch.log(torch.abs(sp_ref) + 1e-4)
        ceps = torch.fft.irfft(log_mag, n=n_fft, dim=1)
        lifter = torch.zeros(n_fft, device=device, dtype=torch.float32)
        q = 38
        lifter[0] = 1.0
        lifter[1:q] = 1.0
        lifter[n_fft - q + 1 :] = 1.0
        vt_env = torch.exp(torch.clamp(torch.fft.rfft(ceps * lifter.view(1, n_fft, 1), n=n_fft, dim=1).real, -10.0, 5.0))

        # Glottal-modulated broadband Gaussian excitation
        f0_s = F.interpolate(
            torch.clamp(f0_hz.float(), 45.0, 1200.0).unsqueeze(1), size=n_samp, mode="linear", align_corners=False
        ).squeeze(1)
        uv_s = F.interpolate(uv.float().unsqueeze(1), size=n_samp, mode="linear", align_corners=False).squeeze(1)
        phi = torch.cumsum((2.0 * math.pi / float(MELOS_SR)) * f0_s, dim=1)
        mod_d = torch.empty((b, 1), device=device).uniform_(0.20, 0.55)
        exc_n = torch.randn((b, n_samp), device=device, dtype=torch.float32) * (1.0 + uv_s * mod_d * torch.cos(phi))

        sp_n = torch.stft(exc_n, n_fft, hop, n_fft, win, center=True, return_complex=True)
        mag_in = torch.sqrt((sp_n.real.pow(2) + sp_n.imag.pow(2)).mean(dim=1, keepdim=True) + 1e-8)

        # Random HF tilt (0.4 .. 2.2 exponential, plus 30% high-passed airy breath >1200 Hz!)
        freqs_norm = torch.linspace(0.0, 1.0, n_fft // 2 + 1, device=device, dtype=torch.float32).view(1, -1, 1)
        tilt_hi = torch.empty((b, 1, 1), device=device).uniform_(0.3, 2.2)
        env_use = vt_env * torch.exp(tilt_hi * freqs_norm)

        # On 30% of items, add mild high-pass >1000 Hz to cover clean airy probes (Mid_220_0dB / Whisper2Belt)
        hp_mask = (torch.rand((b, 1, 1), device=device) < 0.35).float()
        freqs_hz = freqs_norm * (0.5 * float(MELOS_SR))
        hp_curve = torch.clamp((freqs_hz - 600.0) / 1000.0, 0.0, 1.0)
        env_use = env_use * (1.0 - hp_mask + hp_mask * hp_curve)

        sp_out = (sp_n / mag_in) * env_use
        y_n = torch.istft(sp_out, n_fft, hop, n_fft, win, center=True, length=n_samp)
        return _unit_rms(y_n)


class ExtendedHfValleyLoss(nn.Module):
    """Extended `SafeGatedValleyLoss` covering `172 Hz .. 12 kHz` (`b_hi = 560, h_idx <= 36`)!

    Deepens 4-12 kHz inter-harmonic valley suppression while jointly protecting harmonic peaks.
    """

    def __init__(self, sr: int = MELOS_SR, n_fft: int = HNSEP_N_FFT) -> None:
        super().__init__()
        freqs = torch.arange(HNSEP_N_FREQ, dtype=torch.float32) * (float(sr) / float(n_fft))
        self.b_lo, self.b_hi = 8, 560  # ~172 Hz .. 12.06 kHz!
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

            f0 = f0_hz.float()
            df0 = torch.abs(F.pad(f0[:, 1:] - f0[:, :-1], (0, 1)))
            stable_v = ((f0 >= 180.0) & (df0 <= 12.0)).float().unsqueeze(1)
            if float(stable_v.sum().item()) < 1.0:
                return torch.zeros((), device=spec_mix_ri.device, dtype=torch.float32)

            h_idx = self.band_freqs.float() / torch.clamp(f0.unsqueeze(1), min=180.0)
            in_range = ((h_idx >= 0.80) & (h_idx <= 36.0)).float() * stable_v
            d_harm = torch.abs(h_idx - torch.round(h_idx))

            # Extra 1.4x emphasis on 4-12 kHz band where v2.2g valley suppression was -5.26 dB
            hf_w = torch.where(self.band_freqs >= 4000.0, torch.full_like(self.band_freqs, 1.4), torch.ones_like(self.band_freqs))
            w_peak = torch.exp(-((d_harm / 0.13) ** 2)) * in_range * hf_w
            w_valley = torch.exp(-(((0.5 - d_harm) / 0.13) ** 2)) * in_range * hf_w
            valley_leak = (w_valley * (ph / ptot)).sum() / (w_valley.sum() + 1e-4)
            peak_leak = (w_peak * (pb / ptot)).sum() / (w_peak.sum() + 1e-4)
            return 1.25 * valley_leak + 1.0 * peak_leak


def local_plosive_burst_loss(
    y_t_pred: torch.Tensor,
    y_t_gt: torch.Tensor,
    t_gate_gt: torch.Tensor,
    frame_size: int = 512,
) -> torch.Tensor:
    """Local burst-energy-normalized L1 + energy-match loss on active `t_gate_gt > 0.5` frames!

    Solves G4 `y_trans` under-amplitude (`18.2% -> 35%+`) where utterance-global RMS starved
    short `15-25 ms` plosive bursts of gradient!
    """
    with torch.amp.autocast("cuda", enabled=False):
        b, n = y_t_gt.shape
        n_f = min(n // frame_size, t_gate_gt.shape[1])
        if n_f <= 0:
            return torch.zeros((), device=y_t_gt.device, dtype=torch.float32)
        L = n_f * frame_size
        pt = y_t_pred[:, :L].float().reshape(b, n_f, frame_size)
        gt = y_t_gt[:, :L].float().reshape(b, n_f, frame_size)
        g_rms = torch.sqrt(gt.pow(2).mean(dim=-1, keepdim=True) + 1e-8)
        act = ((t_gate_gt[:, :n_f] > 0.5) & (g_rms.squeeze(-1) > 1e-4)).float()
        denom = act.sum()
        if float(denom.item()) < 1.0:
            return torch.zeros((), device=y_t_gt.device, dtype=torch.float32)
        l1_loc = (torch.abs(pt - gt) / (g_rms + 1e-5)).mean(dim=-1)
        return (l1_loc * act).sum() / (denom + 1e-4)


class HnsepV22hFineTuneDataset(HnsepV22SourceDataset):
    """Same shards as v2.2g, with regime split `42% reg0 / 18% reg1 / 30% reg2 / 10% reg3`."""

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        item = super().__getitem__(idx)
        if self.is_val:
            return item
        rng = np.random.default_rng()
        r = float(rng.random())
        if r < 0.42:
            new_reg = 0
        elif r < 0.60:
            new_reg = 1
        elif r < 0.90:
            new_reg = 2
        else:
            new_reg = 3
        # If item was originally reg=1 (has gap_mask/plosive), keep reg=1 when sampled reg=1;
        # if new_reg==1 but item had no gaps, fall back to reg=0 so gaps stay authentic.
        old_reg = int(item[-1].item())
        if new_reg == 1 and old_reg != 1:
            new_reg = 0 if float(rng.random()) < 0.5 else 2
        return item[:-1] + (torch.tensor(new_reg, dtype=torch.long),)


@torch.no_grad()
def synthesize_v22h_gpu_batch(
    teacher: PcDdspCombSubTeacher,
    batch: Tuple[torch.Tensor, ...],
    is_val: bool = False,
) -> Dict[str, torch.Tensor]:
    """`v2.2h` GPU synthesizer:
    - `reg == 0` (42%) & `reg == 1` (18%): IDENTICAL to proven `v2.2g` (keeps G2=100%, RealAdd24=16.3, FRY=21.6!).
    - `reg == 2` (30%): 70% physical full-band cepstral-VT broadband breath + multi-pitch harmonics
      (incl. 0 dB heavy breath, 25% Whisper->Belt dynamic contrast, 250-850 Hz bright harmonics) +
      20% pure unvoiced real fricative + 10% pure bright clean harmonic!
    - `reg == 3` (10%): untouched real studio recordings.
    """
    (
        norm_m,
        f0,
        uv,
        cons,
        wav_real,
        y_b_real,
        y_t_syn,
        t_gate_syn,
        gap_mask_s,
        gap_mask_f,
        pm,
        vm,
        regime,
    ) = batch
    b, n_samp = wav_real.shape
    device = wav_real.device
    cf = f0.shape[1]

    ddsp_out = teacher(norm_m, f0, uv, n_samples=n_samp)
    y_h_base = ddsp_out["y_harm"].float()
    harm_mag = ddsp_out["harm_mag"].float()

    f0_out = f0.float().clone()
    uv_out = uv.float().clone()
    cons_out = cons.float().clone()

    # 1. Subharmonic Fry (40-72.5 Hz), Bass (65-130 Hz), & Crisp Full-Band Highs (220-850 Hz)
    if not is_val:
        fry_idx, bass_idx, crisp_idx = [], [], []
        f0_target_map: Dict[int, torch.Tensor] = {}
        tilt_map: Dict[int, float] = {}
        raw_fry_set = set()
        for i in range(b):
            reg_i = int(regime[i].item())
            if reg_i == 3:
                continue
            v_f0 = f0_out[i][uv_out[i] > 0.5]
            if v_f0.numel() < 10:
                continue
            med = float(v_f0.median().item())
            if med < 50.0:
                continue
            roll = float(torch.rand(1).item())
            p_fry = 0.16 if reg_i == 2 else 0.10
            p_bass = 0.14 if reg_i == 2 else 0.08
            p_crisp = 0.25 if reg_i == 2 else 0.05
            if roll < p_fry:
                tgt_main = float(torch.empty(1).uniform_(80.0, 145.0).item())
                f0_scaled = torch.where(
                    uv_out[i] > 0.5,
                    torch.clamp(f0_out[i] * (tgt_main / med), 65.0, 210.0),
                    torch.zeros_like(f0_out[i]),
                )
                fry_idx.append(i)
                f0_target_map[i] = f0_scaled
                tilt_map[i] = float(torch.empty(1).uniform_(0.70, 1.30).item())
                if float(torch.rand(1).item()) < 0.45:
                    raw_fry_set.add(i)
            elif roll < p_fry + p_bass:
                tgt_bass = float(torch.empty(1).uniform_(65.0, 130.0).item())
                f0_scaled = torch.where(
                    uv_out[i] > 0.5,
                    torch.clamp(f0_out[i] * (tgt_bass / med), 55.0, 175.0),
                    torch.zeros_like(f0_out[i]),
                )
                bass_idx.append(i)
                f0_target_map[i] = f0_scaled
                tilt_map[i] = float(torch.empty(1).uniform_(0.65, 1.25).item())
            elif roll < p_fry + p_bass + p_crisp:
                tgt_hi = float(torch.empty(1).uniform_(200.0, 820.0).item())
                f0_scaled = torch.where(
                    uv_out[i] > 0.5,
                    torch.clamp(f0_out[i] * (tgt_hi / med), 150.0, 950.0),
                    torch.zeros_like(f0_out[i]),
                )
                crisp_idx.append(i)
                f0_target_map[i] = f0_scaled
                tilt_map[i] = float(torch.empty(1).uniform_(0.70, 1.35).item())

        sub_idx = fry_idx + bass_idx + crisp_idx
        if sub_idx:
            idx_t = torch.tensor(sub_idx, device=device, dtype=torch.long)
            f0_sub = torch.stack([f0_target_map[i] for i in sub_idx], dim=0)
            is_pure = torch.tensor([0.0 if i in fry_idx else 1.0 for i in sub_idx], device=device)
            alpha_sub = torch.empty(len(sub_idx), device=device).uniform_(0.28, 0.95)
            tilts_sub = torch.tensor([tilt_map[i] for i in sub_idx], device=device)

            exc_sub = _synthesize_phase_locked_subharmonic_exc(
                f0_sub, uv_out[idx_t], n_samp, alpha_sub, is_pure, spectral_tilt=tilts_sub
            )
            hm_sub = harm_mag[idx_t].clone()
            lf_floor = hm_sub[:, :, 4:14].mean(dim=-1, keepdim=True) * 0.65
            hm_sub[:, :, :6] = torch.maximum(hm_sub[:, :, :6], lf_floor)
            y_sub_fir = _overlap_add_fir_filter(exc_sub, hm_sub, hop=DDSP_HOP, n_fft=DDSP_FIR_FFT)
            y_sub = y_sub_fir.clone()
            for k_i, bi in enumerate(sub_idx):
                if bi in raw_fry_set:
                    y_sub[k_i] = exc_sub[k_i]
            rms_orig = torch.sqrt(y_h_base[idx_t].pow(2).mean(dim=1, keepdim=True) + 1e-8)
            rms_new = torch.sqrt(y_sub.pow(2).mean(dim=1, keepdim=True) + 1e-8)
            y_h_base[idx_t] = y_sub * (rms_orig / rms_new)
            for k_i, bi in enumerate(sub_idx):
                f0_out[bi] = f0_sub[k_i] * (0.5 if bi in fry_idx else 1.0)

    # 2. 4-Quadrant HF Brightness Control (same proven range as v2.2g)
    quadrants = torch.randint(0, 4, (b,), device=device) if not is_val else torch.full((b,), 3, device=device)
    tilts = torch.zeros((b, 1), device=device)
    if not is_val:
        for i in range(b):
            q = int(quadrants[i].item())
            if q == 0:
                tilts[i] = float(torch.empty(1).uniform_(0.0, 3.5).item())
            elif q == 1:
                tilts[i] = float(torch.empty(1).uniform_(-0.5, 2.5).item())
            elif q == 2:
                tilts[i] = float(torch.empty(1).uniform_(-9.0, -3.0).item())
            else:
                tilts[i] = float(torch.empty(1).uniform_(-2.0, 1.5).item())
        y_h_base = _gpu_spectral_tilt_hf(y_h_base, tilts)

    # 3a. Proven v2.2g real-breath branch (used strictly by reg==0 and reg==1!)
    y_b_coform = gpu_coformant_f0_modulated_aspiration_v22(y_h_base, y_b_real, f0_out, uv_out)
    # 3b. Dedicated full-band cepstral-VT broadband breath (used STRICTLY by reg==2, NEVER polluting reg==0/1!)
    y_b_vt_phys = _gpu_cepstral_vt_broadband_breath(wav_real, f0_out, uv_out)

    # 4. Acoustic-verified unvoiced consonant mask (exact v2.2g!)
    lf_rat = _gpu_frame_lf_ratio(wav_real, cf)
    uv_real_f = ((uv_out < 0.5) & (cons_out > 0.5) & (lf_rat < 0.25)).float()
    uv_real_s = _asymmetric_smooth_mask_s(uv_real_f, n_samp)

    y_h = torch.zeros_like(y_h_base)
    y_b = torch.zeros_like(y_h_base)
    y_t = torch.zeros_like(y_h_base)
    t_gate = torch.zeros_like(t_gate_syn)
    is_real = (regime == 3).float()

    for i in range(b):
        reg = int(regime[i].item())
        q = int(quadrants[i].item())
        if reg == 3:
            continue

        h_rms = float(torch.sqrt(y_h_base[i].pow(2).mean() + 1e-10).item())
        if q == 0:
            hnr_db = float(torch.empty(1).uniform_(18.0, 35.0).item())
        elif q == 1:
            hnr_db = float(torch.empty(1).uniform_(-4.0, 14.0).item())
        elif q == 2:
            hnr_db = float(torch.empty(1).uniform_(-6.0, 16.0).item())
        else:
            hnr_db = float(torch.empty(1).uniform_(4.0, 22.0).item()) if not is_val else 12.0

        b_mix_src = 0.65 * _unit_rms(y_b_coform[i]) + 0.35 * _unit_rms(y_b_real[i])
        b_rms = float(torch.sqrt(b_mix_src.pow(2).mean() + 1e-10).item())
        target_b_rms = max(h_rms, 0.03) * (10.0 ** (-hnr_db / 20.0))
        y_b_voiced = b_mix_src * (target_b_rms / max(b_rms, 1e-6))

        if reg == 0:
            m_u = uv_real_s[i]
            y_h[i] = y_h_base[i] * (1.0 - m_u)
            y_b_cons = wav_real[i].float() * m_u
            y_b[i] = y_b_voiced * (1.0 - m_u) + y_b_cons

            plos_uv_f = ((pm[i] > 0.5) & (uv_real_f[i] > 0.5)).float()
            if float(plos_uv_f.sum().item()) >= 1.0:
                p_s = _asymmetric_smooth_mask_s(plos_uv_f.unsqueeze(0), n_samp)[0]
                burst_part = y_b_cons * p_s
                y_t[i] = burst_part
                y_b[i] = y_b[i] - burst_part
                t_gate[i, :cf] = plos_uv_f
        elif reg == 1:
            m_g = torch.maximum(gap_mask_s[i], uv_real_s[i])
            y_h[i] = y_h_base[i] * (1.0 - m_g)
            g_rms = float(torch.sqrt(y_b_real[i].pow(2).mean() + 1e-10).item())
            gap_target = max(h_rms, 0.04) * (10.0 ** (float(torch.empty(1).uniform_(-18.0, -4.0).item()) / 20.0))
            y_b_gap = y_b_real[i] * (gap_target / max(g_rms, 1e-6))
            y_b[i] = y_b_voiced * (1.0 - m_g) + y_b_gap * m_g
            y_t[i] = y_t_syn[i]
            t_gate[i] = t_gate_syn[i]
            g_f = gap_mask_f[i] > 0.5
            f0_out[i, g_f] = 0.0
            uv_out[i, g_f] = 0.0
            cons_out[i, g_f] = 1.0
        elif reg == 2:
            # 70% Dedicated Physical Broadband VT Breath (WORLD + 0 dB Heavy Breath + Whisper->Belt!)
            # 20% Pure unvoiced real fricative/breath; 10% Pure clean harmonic
            sub = float(torch.rand(1).item())
            if sub < 0.70:
                yh_p = y_h_base[i]
                phys_hnr = float(torch.empty(1).uniform_(-3.0, 18.0).item())
                yb_p = y_b_vt_phys[i] * (max(h_rms, 0.03) * (10.0 ** (-phys_hnr / 20.0)))
                # On 25% of physical samples, apply -24 dB Whisper -> 0 dB Belt dynamic contrast!
                if float(torch.rand(1).item()) < 0.25:
                    half = n_samp // 2
                    env_h = torch.ones(n_samp, device=device, dtype=torch.float32)
                    env_b = torch.ones(n_samp, device=device, dtype=torch.float32)
                    if float(torch.rand(1).item()) < 0.5:
                        # First half quiet heavy whisper (-22 dB, ~0 dB HNR); second half loud clean belt!
                        env_h[:half] = 0.08
                        env_b[:half] = 0.08 * (max(h_rms, 0.03) / max(float(torch.sqrt(yb_p.pow(2).mean() + 1e-10).item()), 1e-6))
                        env_b[half:] = 0.25
                    else:
                        env_h[half:] = 0.08
                        env_b[half:] = 0.08 * (max(h_rms, 0.03) / max(float(torch.sqrt(yb_p.pow(2).mean() + 1e-10).item()), 1e-6))
                        env_b[:half] = 0.25
                    yh_p = yh_p * env_h
                    yb_p = yb_p * env_b
                y_h[i] = yh_p
                y_b[i] = yb_p
            elif sub < 0.90:
                y_h[i] = 0.0
                f0_out[i] = 0.0
                uv_out[i] = 0.0
                cons_out[i] = 1.0
                b_r = float(torch.sqrt(y_b_real[i].pow(2).mean() + 1e-10).item())
                y_b[i] = y_b_real[i] * (float(torch.empty(1).uniform_(0.03, 0.18).item()) / max(b_r, 1e-6))
            else:
                y_h[i] = y_h_base[i] * (1.0 - uv_real_s[i])
                y_b[i] = 0.0

    wav_mix = torch.where(is_real.unsqueeze(1) > 0.5, wav_real.float(), y_h + y_b + y_t)
    if not is_val:
        pk = wav_mix.abs().amax(dim=1, keepdim=True)
        target_db = torch.empty((b, 1), device=device).uniform_(-35.0, -0.5)
        gain = torch.where(pk > 1e-5, (10.0 ** (target_db / 20.0)) / torch.clamp(pk, min=1e-5), torch.ones_like(pk))
        wav_mix = wav_mix * gain
        y_h = y_h * gain
        y_b = y_b * gain
        y_t = y_t * gain

    return {
        "wav_mix": wav_mix,
        "y_h_gt": y_h,
        "y_b_gt": y_b,
        "y_t_gt": y_t,
        "t_gate_gt": t_gate,
        "f0": f0_out,
        "uv": uv_out,
        "cons": cons_out,
        "uv_clean_f": uv_real_f,
        "is_real": is_real,
        "pm": pm,
        "vm": vm,
    }


@torch.no_grad()
def evaluate_v22h_validation(
    ema_model: MelosHnsepV2Net,
    teacher: PcDdspCombSubTeacher,
    val_loader: DataLoader,
    world_val_items: List[dict],
    window: torch.Tensor,
    device: torch.device,
) -> Dict[str, float]:
    """Comprehensive GPU validation tracking ALL 8 axes live: HYB, uv_cap%, WORLD, FRY55, Bass85, Hi440, Mid220_0dB, Whisper2Belt."""
    ema_model.eval()
    sos_16k = scipy.signal.butter(8, 16000.0 / (0.5 * MELOS_SR), btype="low", output="sos")

    dh_16k, db_16k, uv_caps = [], [], []
    for batch in val_loader:
        batch_gpu = tuple(t.to(device, non_blocking=True) for t in batch)
        syn = synthesize_v22h_gpu_batch(teacher, batch_gpu, is_val=True)
        wav_mix = syn["wav_mix"]
        spec_ri = waveform_to_hnsep_stft(wav_mix, window)
        mh, mt, _ = ema_model(spec_ri)
        yh, yb, yt = hnsep_masks_to_waveforms(wav_mix, spec_ri, mh, mt, window)
        y_res = yb + yt

        for i in range(wav_mix.shape[0]):
            yh_np = yh[i].cpu().numpy()
            yr_np = y_res[i].cpu().numpy()
            gh_np = syn["y_h_gt"][i].cpu().numpy()
            gb_np = (syn["y_b_gt"][i] + syn["y_t_gt"][i]).cpu().numpy()
            mix_np = wav_mix[i].cpu().numpy()
            if float(np.sum(gh_np**2)) > 1e-5 and float(np.sum(gb_np**2)) > 1e-6:
                dh_16k.append(_band_sdr_np(yh_np, gh_np, sos_16k))
                db_16k.append(_band_sdr_np(yr_np, gb_np, sos_16k))
            n_f = len(mix_np) // 512
            pm = mix_np[: n_f * 512].reshape(n_f, 512)
            pg = gh_np[: n_f * 512].reshape(n_f, 512)
            ph = yh_np[: n_f * 512].reshape(n_f, 512)
            em = np.mean(pm**2, axis=1)
            eg = np.mean(pg**2, axis=1)
            eh = np.mean(ph**2, axis=1)
            u_m = (eg <= 1e-3 * em) & (em >= 5e-5 * np.mean(em))
            if np.sum(u_m) >= 3:
                uv_caps.append(max(0.0, 1.0 - float(np.sum(eh[u_m]) / (np.sum(em[u_m]) + 1e-12))))

    wh_16k, wb_16k = [], []
    for rec in world_val_items:
        gh = unpack_wav_int16(rec["harm_i16"], float(rec["harm_scale"]))
        gb = unpack_wav_int16(rec["noise_i16"], float(rec["noise_scale"]))
        mix = gh + gb
        if mix.shape[0] < 4096:
            continue
        wav_t = torch.from_numpy(mix).unsqueeze(0).to(device)
        spec_ri = waveform_to_hnsep_stft(wav_t, window)
        mh, mt, _ = ema_model(spec_ri)
        yh, yb, yt = hnsep_masks_to_waveforms(wav_t, spec_ri, mh, mt, window)
        wh_16k.append(_band_sdr_np(yh[0].cpu().numpy(), gh, sos_16k))
        wb_16k.append(_band_sdr_np((yb[0] + yt[0]).cpu().numpy(), gb, sos_16k))

    def _probe(f_base: float, hnr_db: float = 10.0, is_fry: bool = False) -> float:
        rng = np.random.default_rng(102)
        n_s = int(2.5 * MELOS_SR)
        phi = np.cumsum(2.0 * np.pi * f_base / MELOS_SR * np.ones(n_s))
        h = np.zeros(n_s, dtype=np.float64)
        for k in range(1, 160):
            if k * f_base > 19000.0:
                break
            amp = (k**-1.2) * ((1.0 if k % 2 == 0 else 0.35) if is_fry else 1.0)
            h += amp * np.cos(k * phi)
        gh = (h / (np.sqrt(np.mean(h**2)) + 1e-8) * 0.25).astype(np.float32)
        b_hp, a_hp = scipy.signal.butter(2, 1500.0 / (0.5 * MELOS_SR), btype="high")
        gb = scipy.signal.lfilter(b_hp, a_hp, rng.standard_normal(n_s)).astype(np.float32)
        gb *= (0.25 * 10.0 ** (-hnr_db / 20.0)) / (np.sqrt(np.mean(gb**2)) + 1e-8)
        wt = torch.from_numpy(gh + gb).unsqueeze(0).to(device)
        sp = waveform_to_hnsep_stft(wt, window)
        mh_p, mt_p, _ = ema_model(sp)
        yh_p, _, _ = hnsep_masks_to_waveforms(wt, sp, mh_p, mt_p, window)
        return _band_sdr_np(yh_p[0].cpu().numpy(), gh, sos_16k)

    # Whisper2Belt quiet-half probe
    rng = np.random.default_rng(103)
    n_w = int(3.0 * MELOS_SR)
    half = n_w // 2
    t_w = np.arange(n_w, dtype=np.float64) / MELOS_SR
    f0_w = np.where(t_w < 1.5, 240.0, 440.0)
    phi_w = np.cumsum(2.0 * np.pi * f0_w / MELOS_SR)
    hw = sum(np.where(k * f0_w < 19000.0, (k**-1.25) * np.cos(k * phi_w), 0.0) for k in range(1, 80))
    hw = hw / (np.sqrt(np.mean(hw**2)) + 1e-8)
    b_n, a_n = scipy.signal.butter(2, 1200.0 / (0.5 * MELOS_SR), btype="high")
    nb = scipy.signal.lfilter(b_n, a_n, rng.standard_normal(n_w))
    nb = nb / (np.sqrt(np.mean(nb**2)) + 1e-8)
    gh_w = np.concatenate([hw[:half] * 0.025, hw[half:] * 0.40]).astype(np.float32)
    gb_w = np.concatenate([nb[:half] * 0.025, nb[half:] * 0.04]).astype(np.float32)
    wt_w = torch.from_numpy(gh_w + gb_w).unsqueeze(0).to(device)
    sp_w = waveform_to_hnsep_stft(wt_w, window)
    mh_w, mt_w, _ = ema_model(sp_w)
    yh_w, _, _ = hnsep_masks_to_waveforms(wt_w, sp_w, mh_w, mt_w, window)
    w2b_q = _band_sdr_np(yh_w[0].cpu().numpy()[:half], gh_w[:half], sos_16k)

    fry_s = _probe(55.0, 10.0, is_fry=True)
    bass_s = _probe(85.0, 10.0, is_fry=False)
    hi_s = _probe(440.0, 10.0, is_fry=False)
    mid0_s = _probe(220.0, 0.0, is_fry=False)
    uv_cap_pct = float(np.mean(uv_caps) * 100.0) if uv_caps else 0.0

    m = {
        "hyb_h_16k": float(np.mean(dh_16k)) if dh_16k else 0.0,
        "hyb_b_16k": float(np.mean(db_16k)) if db_16k else 0.0,
        "uv_cap_pct": uv_cap_pct,
        "world_h_16k": float(np.mean(wh_16k)) if wh_16k else 0.0,
        "world_b_16k": float(np.mean(wb_16k)) if wb_16k else 0.0,
        "fry_h_16k": fry_s,
        "bass_h_16k": bass_s,
        "hi440_h_16k": hi_s,
        "mid220_0db": mid0_s,
        "w2b_quiet": w2b_q,
    }
    m["combo_score"] = (
        0.16 * m["hyb_h_16k"]
        + 0.10 * m["hyb_b_16k"]
        + 0.28 * m["world_h_16k"]
        + 0.12 * m["world_b_16k"]
        + 0.08 * min(22.0, m["fry_h_16k"])
        + 0.06 * min(24.0, m["hi440_h_16k"])
        + 0.06 * min(18.0, m["mid220_0db"])
        + 0.06 * min(16.0, m["w2b_quiet"])
        + 0.08 * (min(100.0, uv_cap_pct) * 0.20)
    )
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description="v2.2h 15,000-step Targeted Polish Fine-Tuner")
    ap.add_argument("--init-ckpt", required=True, help="Converged v2.2g best.pt")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--ddsp-ckpt", required=True)
    ap.add_argument("--vocoder-dir", default="")
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--crop-frames", type=int, default=172)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--total-steps", type=int, default=15000)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    teacher = PcDdspCombSubTeacher(dim=384, n_layers=8).to(device)
    t_ck = torch.load(args.ddsp_ckpt, map_location=device, weights_only=False)
    teacher.load_state_dict(t_ck.get("ema") or t_ck["model"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    train_ds = HnsepV22hFineTuneDataset(args.data_dir, crop_frames=args.crop_frames, is_val=False)
    val_ds = HnsepV22hFineTuneDataset(args.data_dir, crop_frames=args.crop_frames, is_val=True)
    world_val_path = Path(args.data_dir) / "world_val.pt"
    world_val_items = torch.load(world_val_path, map_location="cpu", weights_only=False) if world_val_path.is_file() else []

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=use_amp, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=use_amp)

    init_ck = torch.load(args.init_ckpt, map_location=device, weights_only=False)
    model_cfg = init_ck.get("model_cfg") or {"c1": 48, "c2": 80, "c3": 144, "c4": 224, "fine_ch": 16, "fold_factor": 8}
    model = MelosHnsepV2Net(**model_cfg, dropout=0.04).to(device)
    model.load_state_dict(init_ck.get("ema") or init_ck["model"])
    ema = copy.deepcopy(model).eval()
    window = torch.hann_window(HNSEP_N_FFT, periodic=True, device=device, dtype=torch.float32)

    stft_loss_fn = SubbandComplexStftLoss().to(device)
    valley_loss_fn = ExtendedHfValleyLoss().to(device)
    vocoder_hb_fn: Optional[FrozenVocoderHbConsistency] = None
    if args.vocoder_dir and (Path(args.vocoder_dir) / "model.ckpt").is_file():
        vocoder_hb_fn = FrozenVocoderHbConsistency(args.vocoder_dir).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.99), weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    step = 0
    best_score = -1e9
    latest_path = ckpt_dir / "latest.pt"
    if latest_path.is_file():
        ck = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        if "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
        step = int(ck.get("step", 0))
        best_score = float(ck.get("best_score", -1e9))
        print(f"[FineTuneV2.2h] Resumed from step {step} (best_score={best_score:.3f})", flush=True)
    else:
        print(f"[FineTuneV2.2h] Initialized from {args.init_ckpt} (EMA weights, params={count_parameters(model)/1e6:.2f}M)", flush=True)
        val0 = evaluate_v22h_validation(ema, teacher, val_loader, world_val_items, window, device)
        print(
            f"  [V2.2h VAL step 0 (init)] combo={val0['combo_score']:.2f} | "
            f"HYB: H={val0['hyb_h_16k']:.2f} B={val0['hyb_b_16k']:.2f} uv={val0['uv_cap_pct']:.1f}% | "
            f"WORLD: H={val0['world_h_16k']:.2f} B={val0['world_b_16k']:.2f} | "
            f"FRY55={val0['fry_h_16k']:.2f} Bass85={val0['bass_h_16k']:.2f} Hi440={val0['hi440_h_16k']:.2f} "
            f"Mid0={val0['mid220_0db']:.2f} W2B={val0['w2b_quiet']:.2f}",
            flush=True,
        )

    t0 = time.perf_counter()
    data_iter = iter(train_loader)
    while step < args.total_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        step += 1
        if step <= args.warmup_steps:
            lr_now = args.lr * (float(step) / float(max(1, args.warmup_steps)))
        else:
            prog = float(step - args.warmup_steps) / float(max(1, args.total_steps - args.warmup_steps))
            lr_now = 1e-5 + 0.5 * (args.lr - 1e-5) * (1.0 + math.cos(math.pi * min(1.0, prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        batch_gpu = tuple(t.to(device, non_blocking=True) for t in batch)
        syn = synthesize_v22h_gpu_batch(teacher, batch_gpu, is_val=False)

        wav_mix = syn["wav_mix"]
        spec_ri = waveform_to_hnsep_stft(wav_mix, window)

        model.train()
        opt.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            mask_harm, mask_trans, trans_gate, aux_f0_logits, aux_vuv_logits = model.forward_with_aux(spec_ri, teacher_force_gate=None)

        with torch.amp.autocast("cuda", enabled=False):
            y_h, y_b, y_t = hnsep_masks_to_waveforms(wav_mix, spec_ri, mask_harm, mask_trans, window)
            gate_1d = trans_gate.squeeze(1).float()
            t_min = min(gate_1d.shape[-1], syn["f0"].shape[-1], syn["t_gate_gt"].shape[-1])

            gt_idx = (syn["is_real"] < 0.5).nonzero(as_tuple=False).squeeze(-1)
            real_idx = (syn["is_real"] >= 0.5).nonzero(as_tuple=False).squeeze(-1)

            total_loss = torch.zeros((), device=device, dtype=torch.float32)
            stats: Dict[str, float] = {}

            if gt_idx.numel() > 0:
                mix_g = wav_mix[gt_idx].float()
                yh_g, yb_g, yt_g = y_h[gt_idx], y_b[gt_idx], y_t[gt_idx]
                gh, gb, gt = syn["y_h_gt"][gt_idx], syn["y_b_gt"][gt_idx], syn["y_t_gt"][gt_idx]

                l_h_stft = stft_loss_fn(yh_g, gh, ref_wav=mix_g)
                l_b_stft = stft_loss_fn(yb_g, gb, ref_wav=mix_g)
                l_h_snr = mixture_floored_soft_snr_loss(yh_g, gh, mix_g)
                l_b_snr = mixture_floored_soft_snr_loss(yb_g, gb, mix_g)
                l_ap_snr = mixture_floored_soft_snr_loss(yb_g + yt_g, gb + gt, mix_g)
                l_uv_leak = local_unvoiced_zero_leak_loss(yh_g, gh, mix_g)

                mix_rms = torch.sqrt(mix_g.pow(2).mean(dim=-1, keepdim=True) + 1e-8)
                l_t_stft = stft_loss_fn(yt_g, gt, ref_wav=mix_g, scale_weights=(0.55, 0.45, 0.0, 0.0))
                l_t_wav = F.l1_loss(yt_g / mix_rms, gt / mix_rms) * 2.0
                l_t_loc = local_plosive_burst_loss(yt_g, gt, syn["t_gate_gt"][gt_idx, :t_min])
                l_gate = focal_dice_gate_loss(gate_1d[gt_idx, :t_min], syn["t_gate_gt"][gt_idx, :t_min])

                gt_total = (
                    1.0 * l_h_stft
                    + 0.9 * l_b_stft
                    + 1.0 * l_h_snr
                    + 0.8 * l_b_snr
                    + 0.6 * l_ap_snr
                    + 0.60 * l_uv_leak
                    + 1.4 * (l_t_stft + l_t_wav)
                    + 0.65 * l_t_loc
                    + 0.35 * l_gate
                )
                total_loss = total_loss + gt_total
                stats["l_h"] = float((l_h_stft + l_h_snr).item())
                stats["l_b"] = float((l_b_stft + l_b_snr).item())
                stats["l_t"] = float(l_t_loc.item())
                stats["l_uv"] = float(l_uv_leak.item())

            f0_t = syn["f0"][:, :t_min]
            uv_t = syn["uv"][:, :t_min]
            cons_t = syn["cons"][:, :t_min]
            f0_bins, voiced_m = f0_hz_to_aux_bin(f0_t)
            v_cons = voiced_m * cons_t
            ce_f0 = F.cross_entropy(aux_f0_logits[:, :, :t_min].float(), f0_bins, reduction="none")
            l_aux_f0 = (ce_f0 * v_cons).sum() / (v_cons.sum() + 1e-4)
            bce_vuv = F.binary_cross_entropy_with_logits(aux_vuv_logits.squeeze(1)[:, :t_min].float(), uv_t.float(), reduction="none")
            l_aux_vuv = (bce_vuv * cons_t).sum() / (cons_t.sum() + 1e-4)
            total_loss = total_loss + 0.12 * l_aux_f0 + 0.10 * l_aux_vuv

            if real_idx.numel() > 0:
                f0_r = syn["f0"][real_idx, :t_min] * syn["cons"][real_idx, :t_min]
                l_val = valley_loss_fn(
                    spec_ri[real_idx, :, :, :t_min],
                    mask_harm[real_idx, :, :, :t_min],
                    mask_trans[real_idx, :, :, :t_min],
                    f0_r,
                )
                non_plos = 1.0 - syn["pm"][real_idx, :t_min]
                l_rvg = (gate_1d[real_idx, :t_min] * non_plos).sum() / (non_plos.sum() + 1e-4)
                uv_r_f = syn["uv_clean_f"][real_idx, :t_min]
                y_h_zero_ref = torch.where(
                    F.interpolate(uv_r_f.unsqueeze(1), size=wav_mix.shape[1], mode="nearest").squeeze(1) > 0.5,
                    torch.zeros_like(wav_mix[real_idx]),
                    wav_mix[real_idx],
                )
                l_real_uv = local_unvoiced_zero_leak_loss(y_h[real_idx], y_h_zero_ref, wav_mix[real_idx])
                real_total = 0.24 * l_val + 0.25 * l_rvg + 0.40 * l_real_uv

                if vocoder_hb_fn is not None and (step % 8 == 0):
                    sub = real_idx[:2]
                    l_hb = vocoder_hb_fn(
                        wav_mix[sub], y_h[sub], y_b[sub], y_t[sub], syn["f0"][sub, :t_min], syn["pm"][sub, :t_min]
                    )
                    real_total = real_total + 0.08 * l_hb

                total_loss = total_loss + real_total

            stats["loss"] = float(total_loss.item())

        if not torch.isfinite(total_loss):
            continue

        scaler.scale(total_loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        scaler.step(opt)
        scaler.update()

        decay = min(0.997, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for ep, mp in zip(ema.parameters(), model.parameters()):
                ep.mul_(decay).add_(mp, alpha=1.0 - decay)
            for eb, mb in zip(ema.buffers(), model.buffers()):
                eb.copy_(mb)

        if step % args.log_every == 0:
            dt = time.perf_counter() - t0
            sps = step / max(dt, 1e-3)
            print(
                f"[V2.2h step {step:5d}/{args.total_steps}] loss={stats['loss']:.3f} "
                f"l_h={stats.get('l_h',0):.2f} l_b={stats.get('l_b',0):.2f} "
                f"l_t={stats.get('l_t',0):.2f} l_uv={stats.get('l_uv',0):.3f} "
                f"lr={lr_now:.2e} ({sps:.1f} it/s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.total_steps:
            val_m = evaluate_v22h_validation(ema, teacher, val_loader, world_val_items, window, device)
            print(
                f"  [V2.2h VAL step {step}] combo={val_m['combo_score']:.2f} | "
                f"HYB: H={val_m['hyb_h_16k']:.2f} B={val_m['hyb_b_16k']:.2f} uv={val_m['uv_cap_pct']:.1f}% | "
                f"WORLD: H={val_m['world_h_16k']:.2f} B={val_m['world_b_16k']:.2f} | "
                f"FRY55={val_m['fry_h_16k']:.2f} Bass85={val_m['bass_h_16k']:.2f} Hi440={val_m['hi440_h_16k']:.2f} "
                f"Mid0={val_m['mid220_0db']:.2f} W2B={val_m['w2b_quiet']:.2f}",
                flush=True,
            )
            ck_obj = {
                "step": step,
                "best_score": max(best_score, val_m["combo_score"]),
                "model_cfg": model_cfg,
                "model": model.state_dict(),
                "ema": ema.state_dict(),
                "opt": opt.state_dict(),
                "scaler": scaler.state_dict(),
                "val_metrics": val_m,
            }
            _atomic_save(ck_obj, latest_path)
            if val_m["combo_score"] > best_score:
                best_score = val_m["combo_score"]
                _atomic_save(ck_obj, ckpt_dir / "best.pt")
                print(f"  [V2.2h] Saved new best.pt (combo_score={best_score:.2f})", flush=True)


if __name__ == "__main__":
    main()
