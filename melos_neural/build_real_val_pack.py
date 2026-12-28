"""Build a compact, zero-leakage Held-Out Real-Stem Evaluation Pack (`real_val_pack.pt`)
from Stage 0A validation shards (`ddsp_val`, `breath_val`, `trans_val`).

Produces:
1. `additive_gt_24`: 24 real-stem additive GT mixtures (`8` clean held-out studio vocals
   across pitch bands x `3` real held-out studio breath SNRs `-3 / +6 / +15 dB`).
2. `real_unvoiced_clips`: ~16 held-out multi-style/multi-language studio clips with
   FCPE+Praat dual-F0 consensus (`f0`, `uv`, `consensus`, `plosive_mask`) for G2 & G3.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path
from typing import List

import numpy as np
import torch

from melos_neural.preprocess_hnsep import pack_wav_int16, unpack_wav_int16

SR = 44100


def _load_shards(folder: Path) -> List[dict]:
    items: List[dict] = []
    for p in sorted(glob.glob(str(folder / "*.pt"))):
        d = torch.load(p, map_location="cpu", weights_only=False)
        if isinstance(d, list):
            items.extend(d)
    return items


def _median_f0(rec: dict) -> float:
    f0 = rec["f0"].astype(np.float32)
    uv = rec["uv"].astype(np.float32)
    cons = rec["consensus"].astype(np.float32)
    v = f0[(uv > 0.5) & (cons > 0.5) & (f0 >= 50.0)]
    return float(np.median(v)) if v.size >= 5 else 0.0


def _voiced_frac(rec: dict) -> float:
    uv = rec["uv"].astype(np.float32)
    cons = rec["consensus"].astype(np.float32)
    m = cons > 0.5
    return float(np.mean(uv[m] > 0.5)) if np.any(m) else 0.0


def _uv_cons_frames(rec: dict) -> int:
    uv = rec["uv"].astype(np.float32)
    cons = rec["consensus"].astype(np.float32)
    return int(np.sum((uv < 0.5) & (cons > 0.5)))


def _crop_center(w: np.ndarray, target_len: int) -> np.ndarray:
    if len(w) == target_len:
        return w.copy()
    if len(w) > target_len:
        st = (len(w) - target_len) // 2
        return w[st : st + target_len].copy()
    out = np.zeros(target_len, dtype=np.float32)
    out[: len(w)] = w
    return out


def _tile_to(w: np.ndarray, target_len: int, rng: np.random.Generator) -> np.ndarray:
    if len(w) >= target_len:
        st = int(rng.integers(0, len(w) - target_len + 1))
        return w[st : st + target_len].copy()
    reps = int(np.ceil(target_len / max(1, len(w)))) + 1
    tiled = np.tile(w, reps)
    return tiled[:target_len].copy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out-pt", type=Path, required=True)
    args = ap.parse_args()

    ddsp_val = _load_shards(args.data_dir / "ddsp_val")
    breath_val = _load_shards(args.data_dir / "breath_val")
    print(f"[RealValPack] Loaded ddsp_val={len(ddsp_val)}, breath_val={len(breath_val)}")

    scored = []
    for i, rec in enumerate(ddsp_val):
        mf0 = _median_f0(rec)
        vf = _voiced_frac(rec)
        uv_n = _uv_cons_frames(rec)
        wav = unpack_wav_int16(rec["wav_i16"], float(rec["scale"]))
        dur = len(wav) / float(SR)
        if dur < 1.8 or mf0 < 55.0:
            continue
        # High-frequency ratio heuristic to prefer cleaner stems for additive GT
        sp = np.abs(np.fft.rfft(wav[: min(len(wav), SR * 4)])) ** 2
        freqs = np.fft.rfftfreq(min(len(wav), SR * 4), 1.0 / SR)
        hf_ratio = float(np.sum(sp[freqs > 6000.0]) / (np.sum(sp) + 1e-12))
        scored.append((i, mf0, vf, uv_n, dur, hf_ratio, str(rec.get("id", f"val_{i}"))))

    # 1. Pick 8 cleanest voiced stems stratified across pitch bands:
    #    2 lowest-F0 (male/low), 3 mid (160-340 Hz), 3 high (>340 Hz)
    clean_pool = [x for x in scored if x[2] >= 0.72 and x[5] < 0.08]
    if len(clean_pool) < 12:
        clean_pool = [x for x in scored if x[2] >= 0.60]

    low_stems = sorted(clean_pool, key=lambda x: x[1])[:2]
    used_ids = {x[0] for x in low_stems}
    mid_cands = [x for x in clean_pool if x[0] not in used_ids and 160.0 <= x[1] <= 340.0]
    mid_stems = sorted(mid_cands, key=lambda x: x[5])[:3]
    used_ids.update(x[0] for x in mid_stems)
    hi_cands = [x for x in clean_pool if x[0] not in used_ids and x[1] > 340.0]
    hi_stems = sorted(hi_cands, key=lambda x: x[5])[:3]
    selected_clean = low_stems + mid_stems + hi_stems
    print("[RealValPack] Selected 8 clean stems (idx, f0, vf, hf_ratio):")
    for x in selected_clean:
        print(f"   idx={x[0]:3d} f0={x[1]:5.1f}Hz vf={x[2]:.2f} hf={x[5]:.4f} id={x[6]}")

    rng = np.random.default_rng(20261227)
    target_len = int(3.0 * SR)
    additive_gt_24 = []
    for k_idx, (idx, mf0, vf, _, _, _, rid) in enumerate(selected_clean):
        rec = ddsp_val[idx]
        w_clean = _crop_center(unpack_wav_int16(rec["wav_i16"], float(rec["scale"])), target_len)
        rms_c = float(np.sqrt(np.mean(w_clean ** 2) + 1e-12))
        w_clean = (w_clean * (0.20 / rms_c)).astype(np.float32)

        band = "low" if mf0 < 175.0 else ("high" if mf0 > 340.0 else "mid")
        for s_idx, snr_db in enumerate((-3.0, 6.0, 15.0)):
            b_rec = breath_val[(k_idx * 17 + s_idx * 5) % len(breath_val)]
            b_raw = unpack_wav_int16(b_rec["wav_i16"], float(b_rec["scale"]))
            b_seg = _tile_to(b_raw, target_len, rng)
            rms_b = float(np.sqrt(np.mean(b_seg ** 2) + 1e-12))
            b_scaled = (b_seg * ((0.20 * (10.0 ** (-snr_db / 20.0))) / rms_b)).astype(np.float32)
            h_i16, h_sc = pack_wav_int16(w_clean)
            b_i16, b_sc = pack_wav_int16(b_scaled)
            additive_gt_24.append(
                {
                    "name": f"real_stem_{k_idx:02d}_{band}_{int(mf0)}Hz_snr{snr_db:+.0f}dB",
                    "band": band,
                    "median_f0": float(mf0),
                    "snr_db": float(snr_db),
                    "harm_i16": h_i16,
                    "harm_scale": float(h_sc),
                    "breath_i16": b_i16,
                    "breath_scale": float(b_sc),
                }
            )

    # 2. Pick 16 diverse held-out real studio recordings rich in unvoiced consonants + varied F0/breathiness
    #    Exclude the 8 clean stems above when possible; stratify by low/mid/high F0 and high uv_cons_frames
    real_pool = [x for x in scored if x[3] >= 12]
    real_pool.sort(key=lambda x: (-x[3], x[1]))
    picks = []
    # 4 lowest-F0 rich clips, 6 mid-F0 rich clips, 6 high-F0 rich clips (also prioritize breathy/high hf_ratio)
    for pred, cnt in [
        (lambda x: x[1] < 200.0, 4),
        (lambda x: 200.0 <= x[1] <= 340.0, 6),
        (lambda x: x[1] > 340.0, 6),
    ]:
        sub = [x for x in real_pool if pred(x) and x[0] not in {p[0] for p in picks}]
        # Alternate between most unvoiced-rich and most breathy (highest hf_ratio)
        sub_uv = sorted(sub, key=lambda x: -x[3])[: cnt // 2]
        sub_br = [x for x in sorted(sub, key=lambda x: -x[5]) if x[0] not in {y[0] for y in sub_uv}][: cnt - len(sub_uv)]
        picks.extend(sub_uv + sub_br)

    real_unvoiced_clips = []
    max_len = int(5.0 * SR)
    for idx, mf0, vf, uv_n, dur, hf_r, rid in picks[:16]:
        rec = ddsp_val[idx]
        wav = unpack_wav_int16(rec["wav_i16"], float(rec["scale"]))[:max_len]
        max_f = wav.shape[0] // 512 + 1
        w_i16, w_sc = pack_wav_int16(wav)
        real_unvoiced_clips.append(
            {
                "id": rid,
                "median_f0": float(mf0),
                "hf_ratio": float(hf_r),
                "wav_i16": w_i16,
                "scale": float(w_sc),
                "f0": rec["f0"][:max_f].astype(np.float32),
                "uv": rec["uv"][:max_f].astype(np.float32),
                "consensus": rec["consensus"][:max_f].astype(np.float32),
                "plosive_mask": rec["plosive_mask"][:max_f].astype(np.float32),
            }
        )

    out_obj = {
        "version": "real_val_pack_v22",
        "additive_gt_24": additive_gt_24,
        "real_unvoiced_clips": real_unvoiced_clips,
    }
    args.out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_obj, args.out_pt)
    print(
        f"[RealValPack] Saved {args.out_pt} ({args.out_pt.stat().st_size/1e6:.2f} MB) | "
        f"additive_gt={len(additive_gt_24)}, real_clips={len(real_unvoiced_clips)}"
    )


if __name__ == "__main__":
    main()
