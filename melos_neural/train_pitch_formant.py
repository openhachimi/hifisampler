"""V100 Self-Supervised Trainer for Scheme 2: `MelosPitchFormantNet` (`melos-pitch-formant.onnx`).

Zero-Shot Pitch-Comb Re-Aligner & Sibilant-Safe Nonlinear Vocal-Tract (`g`) Disentangler:
1. **Authentic Wide Pitch-Shift Harmonic Comb Removal (`±2..15` semitones)**:
   - On-the-fly GPU synthesis via frozen `PC-NSF-HiFiGAN` (`wav_src = vocoder(mel_gt, f0_src)` ->
     `mel_src = TorchMelosMel(wav_src)`) creates 100% genuine `44.1 kHz` singing Mels carrying
     source pitch comb striations at `f0_src` while keeping the exact same singer, vowel formants,
     and consonants, supervised against untouched real human `mel_gt` at `f0_gt`!
2. **Nonlinear Fant/Hillenbrand Vocal-Tract Gender Shift (`g in [-85, +85]`) + 100% Sibilant Protection**:
   - Inversely warps ONLY voiced vowel formants (`F1..F4`) along the physiological vocal-tract
     scaling profile (peaking around `F2`, tapering cleanly to `1.0` above `5.5 kHz`) and strictly
     masks out unvoiced consonants & high-band fricatives/sibilants (`s/sh/ch/f/t/k`), training
     `MelosPitchFormantNet` to shift voiced formants nonlinearly while leaving sibilants crisp & pinned!
3. **Joint Pitch + Gender + Exact Zero-Point Identity + Perceptual Vocoder & 2D Spectral PatchGAN**:
   - Supervised with voiced L1 + frequency-derivative comb crispness + macro formant envelope +
     `3.0x` sibilant/unvoiced identity lock + frozen `PC-NSF-HiFiGAN` STFT/Mel-cycle loss +
     Spectral-Normalized 2D PatchGAN Hinge & Feature Matching loss.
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
from typing import List, Tuple

import numpy as np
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
    FrozenVocoderPerceptualLoss,
    normalize_mel,
)
from melos_neural.models import MelosPitchFormantNet


def _atomic_torch_save(obj: object, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp.{os.getpid()}")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, target_path)


def _slaney_mel_freqs_np() -> np.ndarray:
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


def _build_nonlinear_tract_profile_np(freqs: np.ndarray) -> np.ndarray:
    """Physiological Fant (1975) / Hillenbrand (1995) vocal-tract gender scaling profile `w(f) in [0, 1.08]`.

    Peaks across F1..F3 vowel cavity resonances (`300 Hz .. 3.8 kHz`) and tapers smoothly to `0.0`
    above `5.5 kHz` so sibilants (`s/sh/t/f`) & high-band air NEVER shift or smear with `g`!
    """
    low_ramp = 0.25 + 0.65 * (1.0 / (1.0 + np.exp(-(freqs - 210.0) / 55.0)))
    f2_boost = 0.20 * np.exp(-0.5 * ((np.log2(np.maximum(freqs, 60.0) / 1550.0)) / 0.72) ** 2)
    hi_taper = 1.0 / (1.0 + np.exp((freqs - 4550.0) / 420.0))
    return ((low_ramp + f2_boost) * hi_taper).astype(np.float32)


_MEL_FREQS_NP = _slaney_mel_freqs_np()
_TRACT_PROFILE_NP = _build_nonlinear_tract_profile_np(_MEL_FREQS_NP)
_GAUSS_17_NP = np.exp(-0.5 * (np.arange(-8, 9, dtype=np.float32) / 3.4) ** 2)
_GAUSS_17_NP /= float(np.sum(_GAUSS_17_NP))


def _apply_inverse_nonlinear_gender_warp_np(
    mel_gt: np.ndarray,
    f0_gt: np.ndarray,
    g_ctrl: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Create `mel_warped_inv` whose voiced formants are shifted by `-g_ctrl` so that applying `+g_ctrl`
    recovers the authentic human `mel_gt`! Returns `(mel_inv, sibilant_mask [T])`.
    """
    n_mels, t_len = mel_gt.shape
    uv = (f0_gt >= 45.0).astype(np.float32)

    # Detect unvoiced consonants & high-band sibilants/fricatives (`s/sh/ch/z/f`)
    low_e = np.mean(mel_gt[4:48, :], axis=0)
    hi_e = np.mean(mel_gt[82:120, :], axis=0)
    hf_dom = np.clip((hi_e - low_e + 1.8) / 2.2, 0.0, 1.0)
    voiced_vowel_gate = (uv * (1.0 - 0.90 * hf_dom)).astype(np.float32)
    sibilant_mask = (1.0 - voiced_vowel_gate).astype(np.float32)

    if abs(g_ctrl) < 1e-4:
        return mel_gt.copy(), sibilant_mask

    # Separate 17-bin broad vocal-tract formant envelope from narrow harmonic comb fine structure
    pad_f = np.pad(mel_gt, ((8, 8), (0, 0)), mode="edge")
    env = np.zeros_like(mel_gt, dtype=np.float32)
    for k, w in enumerate(_GAUSS_17_NP):
        env += float(w) * pad_f[k : k + n_mels, :]
    fine = mel_gt - env

    # Inverse warp: for `g_ctrl > 0` (masculine/lower target), alpha > 1 shifts `mel_in` formants UP
    # so the network learns `g_ctrl > 0 -> shift formants DOWN` back to real human `mel_gt`!
    alpha = np.power(2.0, 0.42 * float(g_ctrl) * _TRACT_PROFILE_NP).astype(np.float32)  # [128]
    src_hz = np.clip(_MEL_FREQS_NP / np.maximum(alpha, 0.45), float(_MEL_FREQS_NP[0]), float(_MEL_FREQS_NP[-1]))
    q_bins = np.interp(src_hz, _MEL_FREQS_NP, np.arange(n_mels, dtype=np.float32)).astype(np.float32)

    b0 = np.clip(np.floor(q_bins).astype(np.int64), 0, n_mels - 1)
    b1 = np.minimum(b0 + 1, n_mels - 1)
    frac = (q_bins - b0)[:, np.newaxis]
    warped_env = env[b0, :] * (1.0 - frac) + env[b1, :] * frac

    # Equal-loudness conservation on vocal band (bins 4..88)
    e_before = np.sum(np.exp(np.clip(env[4:88, :] * 2.0, -28.0, 6.0)), axis=0, keepdims=True) + 1e-10
    e_after = np.sum(np.exp(np.clip(warped_env[4:88, :] * 2.0, -28.0, 6.0)), axis=0, keepdims=True) + 1e-10
    l_corr = 0.5 * np.log(e_before / e_after)
    warped_env = warped_env + l_corr * (_TRACT_PROFILE_NP[:, np.newaxis] > 0.05)

    # Blend ONLY on voiced vowel frames; sibilants & unvoiced consonants stay 100% pinned!
    vg = voiced_vowel_gate[np.newaxis, :]
    mel_inv = mel_gt + vg * ((warped_env + fine) - mel_gt)
    return np.clip(mel_inv, MELOS_LOG_FLOOR, 2.55).astype(np.float32), sibilant_mask


class ShardedPitchFormantDataset(Dataset):
    """Self-supervised multi-lingual dataset generating `(mel_gt, mel_inv_pre_voc, f0_src, f0_tgt, g_ctrl, sib_mask, do_voc)`."""

    def __init__(self, shard_dir: str | Path, crop_frames: int = 192, is_val: bool = False) -> None:
        super().__init__()
        self.crop_frames = crop_frames
        self.is_val = is_val
        paths = sorted(glob.glob(str(Path(shard_dir) / "*.pt")))
        self.records: List[dict] = []
        for p in paths:
            for r in torch.load(p, map_location="cpu", weights_only=False):
                if r["mel"].shape[1] >= 64 and float(np.mean(r["f0"] >= 55.0)) >= 0.25:
                    self.records.append(r)
        if not self.records:
            raise RuntimeError(f"No valid utterances found in {shard_dir}")
        print(f"[S2-Data] {'Val' if is_val else 'Train'} loaded {len(self.records)} utterances", flush=True)

    def __len__(self) -> int:
        return len(self.records)

    def build_sample(
        self,
        idx: int,
        rng: np.random.Generator,
        force_task: str | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.float32]:
        cf = self.crop_frames
        rec = self.records[idx % len(self.records)]
        mel_full = rec["mel"]
        f0_full = rec["f0"]
        total_t = mel_full.shape[1]

        if total_t >= cf:
            st = int(rng.integers(0, total_t - cf + 1))
            mel_gt = mel_full[:, st : st + cf].astype(np.float32, copy=True)
            f0_gt = f0_full[st : st + cf].astype(np.float32, copy=True)
        else:
            mel_gt = np.full((MELOS_N_MELS, cf), MELOS_LOG_FLOOR, dtype=np.float32)
            f0_gt = np.zeros(cf, dtype=np.float32)
            mel_gt[:, :total_t] = mel_full.astype(np.float32)
            f0_gt[:total_t] = f0_full.astype(np.float32)

        gain_shift = float(rng.uniform(-0.85, 0.45)) if not self.is_val else 0.0
        mel_gt = np.clip(mel_gt + gain_shift, MELOS_LOG_FLOOR, 2.55)

        if force_task is not None:
            task = force_task
        else:
            roll = float(rng.random())
            if roll < 0.42:
                task = "pitch"
            elif roll < 0.76:
                task = "gender"
            elif roll < 0.94:
                task = "joint"
            else:
                task = "identity"

        voiced = f0_gt >= 45.0
        med_f0 = float(np.median(f0_gt[voiced])) if np.any(voiced) else 261.63

        delta_semi = 0.0
        g_val = 0.0
        do_voc = 0.0

        if task in ("pitch", "joint"):
            # Sample realistic wide transposition while keeping f0_src inside human vocal range [75..880 Hz]
            lo_semi = max(-15.0, 12.0 * math.log2(med_f0 / 880.0))
            hi_semi = min(15.0, 12.0 * math.log2(med_f0 / 75.0))
            if hi_semi - lo_semi > 3.0:
                for _ in range(8):
                    cand = float(rng.uniform(lo_semi, hi_semi))
                    if abs(cand) >= 2.0 or float(rng.random()) < 0.15:
                        delta_semi = cand
                        break
            else:
                delta_semi = float(rng.uniform(-6.0, 6.0))
            do_voc = 1.0

        if task in ("gender", "joint"):
            g_mag = float(rng.uniform(0.15, 0.85))
            g_val = g_mag if (float(rng.random()) < 0.5) else -g_mag
            # Mix 55% vocoder-roundtrip & 45% direct Mel so network works cleanly on real voicebank STFT Mels!
            if task == "gender":
                do_voc = 1.0 if (float(rng.random()) < 0.55) else 0.0

        # Compute source pitch f0_src = f0_gt * 2^(-delta_semi / 12)
        if abs(delta_semi) > 1e-4:
            f0_src = np.where(voiced, np.clip(f0_gt * (2.0 ** (-delta_semi / 12.0)), 55.0, 1050.0), 0.0).astype(np.float32)
        else:
            f0_src = f0_gt.copy()

        mel_inv, sib_mask = _apply_inverse_nonlinear_gender_warp_np(mel_gt, f0_gt, g_val)
        g_ctrl = np.full((1, cf), g_val, dtype=np.float32)
        return mel_gt, mel_inv, f0_src, f0_gt, g_ctrl, sib_mask[np.newaxis, :], np.float32(do_voc)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        seed = (idx + 30013) if self.is_val else None
        rng = np.random.default_rng(seed)
        mel_gt, mel_inv, f0_s, f0_t, g_c, sib_m, do_v = self.build_sample(idx, rng)
        return (
            torch.from_numpy(mel_gt),
            torch.from_numpy(mel_inv),
            torch.from_numpy(f0_s),
            torch.from_numpy(f0_t),
            torch.from_numpy(g_c),
            torch.from_numpy(sib_m),
            torch.tensor(do_v, dtype=torch.float32),
        )


class PitchFormantPatchDiscriminator(nn.Module):
    """Spectral-Normalized 2D Mel PatchGAN conditioned on `(f0_tgt, gender_ctrl)`."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    spectral_norm(nn.Conv2d(4, 48, kernel_size=(5, 5), stride=(2, 2), padding=(2, 2))),
                    nn.LeakyReLU(0.2, inplace=False),
                ),
                nn.Sequential(
                    spectral_norm(nn.Conv2d(48, 96, kernel_size=(5, 5), stride=(2, 2), padding=(2, 2))),
                    nn.LeakyReLU(0.2, inplace=False),
                ),
                nn.Sequential(
                    spectral_norm(nn.Conv2d(96, 160, kernel_size=(5, 3), stride=(2, 2), padding=(2, 1))),
                    nn.LeakyReLU(0.2, inplace=False),
                ),
                nn.Sequential(
                    spectral_norm(nn.Conv2d(160, 224, kernel_size=(3, 3), stride=(2, 1), padding=(1, 1))),
                    nn.LeakyReLU(0.2, inplace=False),
                ),
            ]
        )
        self.out_conv = spectral_norm(nn.Conv2d(224, 1, kernel_size=(3, 3), padding=(1, 1)))

    def forward(
        self,
        mel_cand: torch.Tensor,
        f0_tgt: torch.Tensor,
        g_ctrl: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        b, n_mels, t = mel_cand.shape
        uv = (f0_tgt.float() >= 45.0).float()
        log_f0 = ((torch.log2(torch.clamp(f0_tgt.float(), min=45.0)) - 8.0) / 2.0) * uv
        f0_map = log_f0.unsqueeze(1).unsqueeze(2).expand(b, 1, n_mels, t)
        uv_map = uv.unsqueeze(1).unsqueeze(2).expand(b, 1, n_mels, t)
        g_map = g_ctrl.float().unsqueeze(2).expand(b, 1, n_mels, t)
        x = torch.cat(
            [
                normalize_mel(mel_cand).unsqueeze(1),
                f0_map.to(dtype=mel_cand.dtype),
                uv_map.to(dtype=mel_cand.dtype),
                g_map.to(dtype=mel_cand.dtype),
            ],
            dim=1,
        )
        feats: List[torch.Tensor] = []
        for layer in self.layers:
            x = layer(x)
            feats.append(x)
        return self.out_conv(x), feats


@torch.no_grad()
def synthesize_acoustic_input_batch(
    vocoder_loss: FrozenVocoderPerceptualLoss,
    mel_inv: torch.Tensor,
    f0_src: torch.Tensor,
    f0_tgt: torch.Tensor,
    do_voc: torch.Tensor,
) -> torch.Tensor:
    """Pass `do_voc > 0.5` items through frozen `PC-NSF-HiFiGAN` at `f0_src` and re-extract exact
    Melos 128-bin Mel so the input carries 100% genuine acoustic `f0_src` harmonic comb striations!
    """
    mel_in = mel_inv.clone()
    voc_idx = torch.nonzero(do_voc > 0.5, as_tuple=False).view(-1)
    if voc_idx.numel() == 0:
        return mel_in

    with torch.amp.autocast("cuda", enabled=False):
        m_sub = mel_inv[voc_idx].float()
        f_sub = f0_src[voc_idx].float()
        wav_src = vocoder_loss.synthesize(m_sub, f_sub)
        m_re = vocoder_loss.mel_reanalyzer(wav_src).clamp(MELOS_LOG_FLOOR, 2.55)
        # Keep unvoiced consonant frames clean from mel_inv; inject authentic harmonic comb on voiced frames
        uv_sub = (f0_tgt[voc_idx].float() >= 45.0).float().unsqueeze(1)
        uv_sm = F.avg_pool1d(F.pad(uv_sub, (1, 1), mode="replicate"), kernel_size=3, stride=1)
        m_blend = m_sub + uv_sm * (m_re - m_sub)
        mel_in[voc_idx] = m_blend.to(dtype=mel_inv.dtype)
    return mel_in


def pitch_formant_recon_loss(
    mel_pred: torch.Tensor,
    mel_gt: torch.Tensor,
    mel_in: torch.Tensor,
    f0_tgt: torch.Tensor,
    sib_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Voiced L1 + Comb Frequency-Derivative + Macro Formant Envelope + Sibilant Pinning Loss."""
    with torch.amp.autocast("cuda", enabled=False):
        p = mel_pred.float()
        g = mel_gt.float()
        mi = mel_in.float()
        uv = (f0_tgt.float() >= 45.0).float().unsqueeze(1)  # [B, 1, T]
        w_v = 0.20 + 1.80 * uv

        l1 = (torch.abs(p - g) * w_v).mean()

        df_p = p[:, 1:, :] - p[:, :-1, :]
        df_g = g[:, 1:, :] - g[:, :-1, :]
        l_freq = (torch.abs(df_p - df_g) * w_v).mean()

        env_p = F.avg_pool2d(p.unsqueeze(1), (7, 1), 1, (3, 0), count_include_pad=False).squeeze(1)
        env_g = F.avg_pool2d(g.unsqueeze(1), (7, 1), 1, (3, 0), count_include_pad=False).squeeze(1)
        l_env = (torch.abs(env_p - env_g) * w_v).mean()

        # Explicit sibilant & unvoiced consonant preservation (`>4.8 kHz` bins 80..128 + `sib_mask`)
        sib_w = sib_mask.float()
        denom_sib = torch.clamp(sib_w.sum() * 128.0, min=1.0)
        l_sib_all = (torch.abs(p - mi) * sib_w).sum() / denom_sib
        l_sib_hf = torch.abs(p[:, 86:, :] - mi[:, 86:, :]).mean()
        l_sib = l_sib_all + 0.55 * l_sib_hf

        return l1 + 0.85 * l_freq + 0.70 * l_env + 2.20 * l_sib, l_sib_all


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.999) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.copy_(b)


@torch.no_grad()
def evaluate_pitch_formant(
    ema_model: MelosPitchFormantNet,
    val_ds: ShardedPitchFormantDataset,
    vocoder_loss: FrozenVocoderPerceptualLoss,
    device: torch.device,
) -> dict:
    ema_model.eval()
    stats = {}
    for task_name in ("pitch", "gender", "joint"):
        pred_l1, base_l1, sib_err, nb = 0.0, 0.0, 0.0, 0
        for b_idx in range(12):
            items = [
                val_ds.build_sample(
                    b_idx * 12 + k,
                    np.random.default_rng(82001 + b_idx * 12 + k),
                    force_task=task_name,
                )
                for k in range(12)
            ]
            mel_gt = torch.from_numpy(np.stack([x[0] for x in items], 0)).to(device)
            mel_inv = torch.from_numpy(np.stack([x[1] for x in items], 0)).to(device)
            f0_s = torch.from_numpy(np.stack([x[2] for x in items], 0)).to(device)
            f0_t = torch.from_numpy(np.stack([x[3] for x in items], 0)).to(device)
            g_c = torch.from_numpy(np.stack([x[4] for x in items], 0)).to(device)
            sib_m = torch.from_numpy(np.stack([x[5] for x in items], 0)).to(device)
            do_v = torch.tensor([float(x[6]) for x in items], device=device)

            mel_in = synthesize_acoustic_input_batch(vocoder_loss, mel_inv, f0_s, f0_t, do_v)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                mel_p = ema_model(mel_in, f0_s, f0_t, g_c)

            uv = (f0_t.float() >= 45.0).float().unsqueeze(1)
            denom = torch.clamp(uv.sum() * 128.0, min=1.0)
            pred_l1 += float(((torch.abs(mel_p.float() - mel_gt.float()) * uv).sum() / denom).item())
            base_l1 += float(((torch.abs(mel_in.float() - mel_gt.float()) * uv).sum() / denom).item())
            s_denom = torch.clamp(sib_m.sum() * 128.0, min=1.0)
            sib_err += float(((torch.abs(mel_p.float() - mel_in.float()) * sib_m).sum() / s_denom).item())
            nb += 1
        stats[task_name] = {
            "pred_l1": pred_l1 / nb,
            "base_l1": base_l1 / nb,
            "sib_err": sib_err / nb,
        }

    score = 0.45 * stats["pitch"]["pred_l1"] + 0.35 * stats["gender"]["pred_l1"] + 0.20 * stats["joint"]["pred_l1"]
    stats["val_score"] = score
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/home/lance/Project/melos-neural/data/processed")
    ap.add_argument("--vocoder-dir", default="/home/lance/Project/melos-neural/pretrained_vocoder")
    ap.add_argument("--ckpt-dir", default="/home/lance/Project/melos-neural/checkpoints_v040/pitch_formant")
    ap.add_argument("--crop-frames", type=int, default=192)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--total-steps", type=int, default=18000)
    ap.add_argument("--gan-start-step", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=2.2e-4)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_ds = ShardedPitchFormantDataset(Path(args.data_dir) / "segments", args.crop_frames, is_val=False)
    val_ds = ShardedPitchFormantDataset(Path(args.data_dir) / "val_segments", args.crop_frames, is_val=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.workers > 0,
    )

    gen = MelosPitchFormantNet(dropout=0.04).to(device)
    ema_gen = copy.deepcopy(gen).to(device)
    ema_gen.eval()
    disc = PitchFormantPatchDiscriminator().to(device)
    vocoder_loss = FrozenVocoderPerceptualLoss(args.vocoder_dir).to(device)

    print(
        f"[S2-Train] MelosPitchFormantNet: {sum(p.numel() for p in gen.parameters()) / 1e6:.2f}M params | "
        f"Disc: {sum(p.numel() for p in disc.parameters()) / 1e6:.2f}M | Frozen PC-NSF-HiFiGAN ready",
        flush=True,
    )

    decay_p, nodecay_p = [], []
    for n, p in gen.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in n:
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    opt_g = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 1.2e-2}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.85, 0.98),
    )
    opt_d = torch.optim.AdamW(disc.parameters(), lr=args.lr * 0.8, betas=(0.85, 0.98), weight_decay=1.2e-2)
    scaler_g = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    scaler_d = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    start_step = 0
    best_score = float("inf")
    history = []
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
        print(f"[S2-Train] Resumed from step {start_step} (best_score={best_score:.4f})", flush=True)

    train_iter = iter(train_loader)
    t_log = time.time()
    acc_g, acc_d, acc_sib = 0.0, 0.0, 0.0

    for step in range(start_step + 1, args.total_steps + 1):
        try:
            mel_gt, mel_inv, f0_s, f0_t, g_c, sib_m, do_v = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            mel_gt, mel_inv, f0_s, f0_t, g_c, sib_m, do_v = next(train_iter)

        mel_gt = mel_gt.to(device, non_blocking=True)
        mel_inv = mel_inv.to(device, non_blocking=True)
        f0_s = f0_s.to(device, non_blocking=True)
        f0_t = f0_t.to(device, non_blocking=True)
        g_c = g_c.to(device, non_blocking=True)
        sib_m = sib_m.to(device, non_blocking=True)
        do_v = do_v.to(device, non_blocking=True)

        if step <= 800:
            lr_cur = args.lr * (step / 800.0)
        else:
            prog = (step - 800) / float(max(1, args.total_steps - 800))
            lr_cur = args.lr * (0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt_g.param_groups:
            pg["lr"] = lr_cur
        for pg in opt_d.param_groups:
            pg["lr"] = lr_cur * 0.8

        mel_in = synthesize_acoustic_input_batch(vocoder_loss, mel_inv, f0_s, f0_t, do_v)

        use_gan = step >= args.gan_start_step
        gen.train()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            mel_pred = gen(mel_in, f0_s, f0_t, g_c)

        if use_gan:
            disc.train()
            for p in disc.parameters():
                p.requires_grad_(True)
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                lr_real, _ = disc(mel_gt, f0_t, g_c)
                lr_fake, _ = disc(mel_pred.detach(), f0_t, g_c)
                loss_d = F.relu(1.0 - lr_real.float()).mean() + F.relu(1.0 + lr_fake.float()).mean()
            scaler_d.scale(loss_d).backward()
            scaler_d.unscale_(opt_d)
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
            scaler_d.step(opt_d)
            scaler_d.update()
            acc_d += float(loss_d.item())

        if use_gan:
            for p in disc.parameters():
                p.requires_grad_(False)
        opt_g.zero_grad(set_to_none=True)

        loss_rec, l_sib = pitch_formant_recon_loss(mel_pred, mel_gt, mel_in, f0_t, sib_m)
        loss_g = loss_rec

        if use_gan:
            gan_w = min(1.0, (step - args.gan_start_step) / 1000.0)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                _, feats_real = disc(mel_gt, f0_t, g_c)
                logits_g, feats_fake = disc(mel_pred, f0_t, g_c)
                l_adv = -logits_g.float().mean()
                l_fm = sum(
                    F.l1_loss(ff.float(), fr.detach().float()) for ff, fr in zip(feats_fake, feats_real)
                ) / float(len(feats_real))
            loss_g = loss_g + gan_w * (0.22 * l_adv + 0.85 * l_fm)

        # Differentiable frozen PC-NSF-HiFiGAN perceptual waveform STFT + Mel-cycle loss every 4 steps
        if step >= 1500 and (step % 4 == 0):
            sb = min(4, mel_pred.shape[0])
            st_l, cyc_l = vocoder_loss(mel_pred[:sb, :, :88].float(), mel_gt[:sb, :, :88].float(), f0_t[:sb, :88])
            loss_g = loss_g + 0.16 * st_l + 0.20 * cyc_l

        scaler_g.scale(loss_g).backward()
        scaler_g.unscale_(opt_g)
        gn = torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.5)
        scaler_g.step(opt_g)
        scaler_g.update()

        if torch.isfinite(gn):
            update_ema(ema_gen, gen, decay=0.999 if step > 1500 else 0.992)

        acc_g += float(loss_g.item())
        acc_sib += float(l_sib.item())

        if step % 100 == 0:
            dt = time.time() - t_log
            print(
                f"[S2-PitchFormant] step={step}/{args.total_steps} | g={acc_g / 100:.4f} d={acc_d / 100:.4f} | "
                f"sib={acc_sib / 100:.4f} | lr={lr_cur:.2e} | {100.0 / max(1e-3, dt):.1f} it/s",
                flush=True,
            )
            acc_g, acc_d, acc_sib = 0.0, 0.0, 0.0
            t_log = time.time()

        if step % args.eval_every == 0 or step == args.total_steps:
            ev = evaluate_pitch_formant(ema_gen, val_ds, vocoder_loss, device)
            history.append({"step": step, **ev})
            (ckpt_dir / "eval_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            p_m = ev["pitch"]
            g_m = ev["gender"]
            j_m = ev["joint"]
            print(
                f"[S2-Eval] step={step} | score={ev['val_score']:.4f} | "
                f"pitch: {p_m['pred_l1']:.4f} (base={p_m['base_l1']:.4f}) | "
                f"gender: {g_m['pred_l1']:.4f} (base={g_m['base_l1']:.4f}, sib={g_m['sib_err']:.4f}) | "
                f"joint: {j_m['pred_l1']:.4f} (base={j_m['base_l1']:.4f})",
                flush=True,
            )

            _atomic_torch_save(
                {
                    "step": step,
                    "gen": gen.state_dict(),
                    "ema": ema_gen.state_dict(),
                    "disc": disc.state_dict(),
                    "opt_g": opt_g.state_dict(),
                    "opt_d": opt_d.state_dict(),
                    "scaler_g": scaler_g.state_dict(),
                    "scaler_d": scaler_d.state_dict(),
                    "best_score": min(best_score, ev["val_score"]),
                },
                latest_path,
            )
            if ev["val_score"] < best_score:
                best_score = float(ev["val_score"])
                _atomic_torch_save(
                    {"step": step, "ema": ema_gen.state_dict(), "metrics": ev},
                    ckpt_dir / "best.pt",
                )
                print(f"[S2-Eval] *** New best PitchFormant EMA checkpoint saved (score={best_score:.4f}) ***", flush=True)


if __name__ == "__main__":
    main()
