"""Stage 0B Trainer: 44.1 kHz Multi-Singer `PcDdspCombSubTeacher` on V100 (FP16 Encoder + FP32 Synth).

Trains `PcDdspCombSubTeacher` (~5.1M params) on consensus-F0 gated studio vocals (`data/hnsep_v2/ddsp_train`)
so it can synthesize exact, phase-coherent `(y_harm_ddsp, y_noise_ddsp)` ground-truth pairs on the fly
on GPU during Stage 1 (`train_hnsep_v2.py`) with ZERO extra disk footprint!
"""

from __future__ import annotations

import argparse
import copy
import glob
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from melos_neural.dsp_compat import MELOS_HOP_SIZE, TorchMelosMel, normalize_mel
from melos_neural.pc_ddsp_synth import (
    DDSP_HOP,
    PcDdspCombSubTeacher,
    compute_ddsp_teacher_loss,
)
from melos_neural.preprocess_hnsep import unpack_wav_int16


def _atomic_save(obj: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _load_shards(folder: Path) -> List[dict]:
    items: List[dict] = []
    for p in sorted(glob.glob(str(folder / "*.pt"))):
        chunk = torch.load(p, map_location="cpu", weights_only=False)
        if isinstance(chunk, list):
            items.extend(chunk)
    return items


class DdspCorpusDataset(Dataset):
    """Loads `(norm_mel, f0, uv, consensus_mask, wav)` crops (`crop_frames * 512` samples)."""

    def __init__(
        self,
        data_dir: str | Path,
        crop_frames: int = 172,
        is_val: bool = False,
    ) -> None:
        super().__init__()
        self.crop_frames = crop_frames
        self.crop_samples = crop_frames * DDSP_HOP
        self.is_val = is_val
        sfx = "val" if is_val else "train"
        self.items = _load_shards(Path(data_dir) / f"ddsp_{sfx}")
        if not self.items:
            raise RuntimeError(f"No ddsp_{sfx} shards found in {data_dir}")
        print(f"[DdspData] {'Val' if is_val else 'Train'}: {len(self.items)} utterances", flush=True)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, ...]:
        rec = self.items[idx]
        wav = unpack_wav_int16(rec["wav_i16"], float(rec["scale"]))
        mel = rec["log_mel_f16"].astype(np.float32)  # [128, T]
        f0 = rec["f0"].astype(np.float32)            # [T]
        uv = rec["uv"].astype(np.float32)            # [T]
        cons = rec["consensus"].astype(np.float32)   # [T]

        t_tot = min(mel.shape[1], f0.shape[0], wav.shape[0] // DDSP_HOP)
        cf = self.crop_frames
        cl = self.crop_samples

        if t_tot >= cf:
            st_f = 0 if self.is_val else int(np.random.randint(0, t_tot - cf + 1))
            mel_c = mel[:, st_f : st_f + cf].copy()
            f0_c = f0[st_f : st_f + cf].copy()
            uv_c = uv[st_f : st_f + cf].copy()
            cons_c = cons[st_f : st_f + cf].copy()
            wav_c = wav[st_f * DDSP_HOP : st_f * DDSP_HOP + cl].copy()
        else:
            mel_c = np.full((128, cf), -11.512925, dtype=np.float32)
            mel_c[:, :t_tot] = mel[:, :t_tot]
            f0_c = np.zeros(cf, dtype=np.float32)
            f0_c[:t_tot] = f0[:t_tot]
            uv_c = np.zeros(cf, dtype=np.float32)
            uv_c[:t_tot] = uv[:t_tot]
            cons_c = np.zeros(cf, dtype=np.float32)
            cons_c[:t_tot] = cons[:t_tot]
            wav_c = np.zeros(cl, dtype=np.float32)
            n_s = min(cl, t_tot * DDSP_HOP)
            wav_c[:n_s] = wav[:n_s]

        # Normalize peak to ~0.5 so DDSP FIR amplitudes stay well-conditioned across all singers
        pk = float(np.max(np.abs(wav_c)))
        if pk > 1e-4:
            g = 0.5 / pk
            wav_c = (wav_c * g).astype(np.float32)
            # Log-Mel shifts exactly by +ln(g) when waveform is scaled by g!
            mel_c = (mel_c + math.log(g)).astype(np.float32)

        norm_m = normalize_mel(torch.from_numpy(mel_c))
        return (
            norm_m,
            torch.from_numpy(f0_c),
            torch.from_numpy(uv_c),
            torch.from_numpy(cons_c),
            torch.from_numpy(wav_c),
        )


@torch.no_grad()
def evaluate_ddsp(
    ema_model: PcDdspCombSubTeacher,
    val_loader: DataLoader,
    mel_fn: TorchMelosMel,
    device: torch.device,
) -> Dict[str, float]:
    ema_model.eval()
    losses = []
    mel_lsds = []
    harm_ratios = []
    for norm_m, f0, uv, cons, wav in val_loader:
        norm_m = norm_m.to(device, non_blocking=True)
        f0 = f0.to(device, non_blocking=True)
        uv = uv.to(device, non_blocking=True)
        cons = cons.to(device, non_blocking=True)
        wav = wav.to(device, non_blocking=True)

        out = ema_model(norm_m, f0, uv, n_samples=wav.shape[-1])
        loss, _ = compute_ddsp_teacher_loss(out, wav, cons, uv)
        losses.append(float(loss.item()))

        m_pred = mel_fn(out["y_mix"])
        m_tgt = mel_fn(wav)
        t_m = min(m_pred.shape[-1], m_tgt.shape[-1], cons.shape[-1])
        cm = cons[:, :t_m].unsqueeze(1)
        lsd = ((m_pred[:, :, :t_m] - m_tgt[:, :, :t_m]).abs() * cm).sum() / (cm.sum() * 128.0 + 1e-4)
        mel_lsds.append(float(lsd.item()))

        eh = float(out["y_harm"].pow(2).sum().item())
        en = float(out["y_noise"].pow(2).sum().item())
        harm_ratios.append(eh / (eh + en + 1e-12))

    return {
        "val_loss": float(np.mean(losses)),
        "val_mel_l1": float(np.mean(mel_lsds)),
        "harm_frac": float(np.mean(harm_ratios)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train 44.1 kHz PcDdspCombSubTeacher on V100")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--crop-frames", type=int, default=172)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--total-steps", type=int, default=80000)
    ap.add_argument("--warmup-steps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=4.0e-4)
    ap.add_argument("--eval-every", type=int, default=5000)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_ds = DdspCorpusDataset(args.data_dir, crop_frames=args.crop_frames, is_val=False)
    val_ds = DdspCorpusDataset(args.data_dir, crop_frames=args.crop_frames, is_val=True)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=use_amp,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=use_amp,
    )

    model = PcDdspCombSubTeacher(dim=384, n_layers=8).to(device)
    ema = copy.deepcopy(model).eval()
    mel_fn = TorchMelosMel().to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    step = 0
    best_val = float("inf")
    latest_path = ckpt_dir / "latest.pt"
    if latest_path.is_file():
        ck = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        if "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
        step = int(ck.get("step", 0))
        best_val = float(ck.get("best_val", float("inf")))
        print(f"[TrainDDSP] Resumed from step {step} (best_val={best_val:.4f})", flush=True)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[TrainDDSP] PcDdspCombSubTeacher params={n_params:.2f}M | device={device} | steps={step}->{args.total_steps}", flush=True)

    t0 = time.perf_counter()
    data_iter = iter(train_loader)
    while step < args.total_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        step += 1
        # Cosine LR with warmup
        if step <= args.warmup_steps:
            lr_now = args.lr * (float(step) / float(max(1, args.warmup_steps)))
        else:
            prog = float(step - args.warmup_steps) / float(max(1, args.total_steps - args.warmup_steps))
            lr_now = 1e-5 + 0.5 * (args.lr - 1e-5) * (1.0 + math.cos(math.pi * min(1.0, prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        norm_m, f0, uv, cons, wav = [t.to(device, non_blocking=True) for t in batch]
        model.train()
        opt.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model(norm_m, f0, uv, n_samples=wav.shape[-1])
        loss, st = compute_ddsp_teacher_loss(out, wav, cons, uv)

        if not torch.isfinite(loss):
            print(f"[TrainDDSP] WARNING: non-finite loss at step {step}; skipping", flush=True)
            continue

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        scaler.step(opt)
        scaler.update()

        # EMA update (0.999)
        decay = min(0.999, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for ep, mp in zip(ema.parameters(), model.parameters()):
                ep.mul_(decay).add_(mp, alpha=1.0 - decay)

        if step % args.log_every == 0:
            dt = time.perf_counter() - t0
            sps = step / max(dt, 1e-3)
            print(
                f"[DDSP step {step:6d}/{args.total_steps}] loss={st['loss']:.4f} stft={st['stft']:.4f} "
                f"n_sm={st['n_smooth']:.4f} lr={lr_now:.2e} ({sps:.1f} it/s)",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.total_steps:
            val_m = evaluate_ddsp(ema, val_loader, mel_fn, device)
            print(
                f"  [DDSP VAL step {step}] val_loss={val_m['val_loss']:.4f} "
                f"val_mel_l1={val_m['val_mel_l1']:.4f} harm_frac={val_m['harm_frac']*100:.1f}%",
                flush=True,
            )
            ck_obj = {
                "step": step,
                "best_val": min(best_val, val_m["val_loss"]),
                "model": model.state_dict(),
                "ema": ema.state_dict(),
                "opt": opt.state_dict(),
                "scaler": scaler.state_dict(),
                "val_metrics": val_m,
            }
            _atomic_save(ck_obj, latest_path)
            if val_m["val_loss"] < best_val:
                best_val = val_m["val_loss"]
                _atomic_save(ck_obj, ckpt_dir / "best.pt")
                print(f"  [DDSP] Saved new best.pt (val_loss={best_val:.4f})", flush=True)


if __name__ == "__main__":
    main()
