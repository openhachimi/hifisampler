"""Multi-core 36-CPU Offline Feature & Phoneme-Aligned Pair Preprocessor.

Extracts bit-exact Melos `44.1 kHz / hop 512 / 128-bin Slaney log-Mel` + Praat `F0` +
exact phoneme boundaries across:
1. GTSinger (all 9 languages, ~28,237 studio WAVs + per-phoneme `.json`)
2. OpenCPOP (3,856 studio 44.1kHz WAVs + `transcriptions.txt`)
3. Harmonic-Frontier-Audio / VocalSet supplementary subharmonic & extended technique WAVs

Also builds exact **Phoneme-Anchored Piecewise-Warped Style Pairs** for Scheme 3:
`Control_Group/{id}.wav` <-> `{Mixed_Voice, Falsetto, Breathy, Pharyngeal}_Group/{id}.wav`
by aligning matching phoneme intervals `[ph_start, ph_end]` and refining sub-phoneme timing.

Zero GPU VRAM usage during preprocessing; stores compact FP16 Mel shards (~8-11 GB total).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import soxr

from melos_neural.dsp_compat import (
    MELOS_HOP_SIZE,
    MELOS_SR,
    extract_f0_parselmouth_np,
    extract_melos_log_mel_np,
)


def load_mono_44k(wav_path: str) -> Optional[np.ndarray]:
    """Load WAV as float32 mono and resample to 44,100 Hz with `soxr` VHQ if needed."""
    try:
        audio, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    except Exception:
        return None
    if audio.shape[0] < MELOS_SR // 4:
        return None
    mono = audio.mean(axis=1) if audio.shape[1] > 1 else audio[:, 0]
    if not np.all(np.isfinite(mono)):
        mono = np.nan_to_num(mono, nan=0.0, posinf=0.0, neginf=0.0)
    if float(np.max(np.abs(mono))) < 1e-4:
        return None
    if sr != MELOS_SR:
        mono = soxr.resample(mono, sr, MELOS_SR, quality="VHQ").astype(np.float32, copy=False)
    return mono


def parse_gtsinger_phonemes(json_path: str, n_frames: int) -> Tuple[np.ndarray, Dict[str, float]]:
    """Parse GTSinger sibling `.json` into:
    - `ph_bounds`: `int32 [N_ph, 3]` -> `(start_frame, end_frame, is_rest_or_sp)`
    - `tech_ratios`: fraction of voiced frames tagged `{mix, falsetto, breathy, pharyngeal, vibrato, glissando}`
    """
    thop = MELOS_HOP_SIZE / float(MELOS_SR)
    bounds: List[Tuple[int, int, int]] = []
    counts = {k: 0.0 for k in ("mix", "falsetto", "breathy", "pharyngeal", "vibrato", "glissando")}
    voiced_dur = 0.0

    if not os.path.isfile(json_path):
        return np.zeros((0, 3), dtype=np.int32), counts

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            words = json.load(f)
    except Exception:
        return np.zeros((0, 3), dtype=np.int32), counts

    for w in words:
        phs = w.get("ph", [])
        starts = w.get("ph_start", [])
        ends = w.get("ph_end", [])
        n_p = min(len(phs), len(starts), len(ends))
        for i in range(n_p):
            p_name = str(phs[i])
            t0, t1 = float(starts[i]), float(ends[i])
            f0_idx = max(0, min(n_frames, int(round(t0 / thop))))
            f1_idx = max(f0_idx, min(n_frames, int(round(t1 / thop))))
            is_sp = 1 if p_name in ("<SP>", "<AP>", "SP", "AP", "sil", "pau") else 0
            if f1_idx > f0_idx:
                bounds.append((f0_idx, f1_idx, is_sp))
            if not is_sp and t1 > t0:
                dur = t1 - t0
                voiced_dur += dur
                for k in counts:
                    arr = w.get(k, [])
                    if i < len(arr) and str(arr[i]) != "0":
                        counts[k] += dur

    if voiced_dur > 1e-4:
        for k in counts:
            counts[k] = float(min(1.0, counts[k] / voiced_dur))

    return np.asarray(bounds, dtype=np.int32) if bounds else np.zeros((0, 3), dtype=np.int32), counts


def parse_opencpop_transcriptions(trans_path: str) -> Dict[str, np.ndarray]:
    """Parse OpenCPOP `transcriptions.txt` (`utt_id|text|ph_seq|...|ph_dur|...`) into frame boundaries."""
    thop = MELOS_HOP_SIZE / float(MELOS_SR)
    out: Dict[str, np.ndarray] = {}
    if not os.path.isfile(trans_path):
        return out
    with open(trans_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("|")
            if len(parts) < 6:
                continue
            utt_id = parts[0].strip()
            phs = parts[2].strip().split()
            durs_str = parts[5].strip().split()
            if len(phs) != len(durs_str) or not phs:
                continue
            try:
                durs = [float(x) for x in durs_str]
            except ValueError:
                continue
            t_cur = 0.0
            bounds = []
            for p_name, d in zip(phs, durs):
                f0_i = max(0, int(round(t_cur / thop)))
                t_cur += max(0.0, d)
                f1_i = max(f0_i, int(round(t_cur / thop)))
                is_sp = 1 if p_name in ("SP", "AP", "<SP>", "<AP>", "sil") else 0
                if f1_i > f0_i:
                    bounds.append((f0_i, f1_i, is_sp))
            if bounds:
                out[utt_id] = np.asarray(bounds, dtype=np.int32)
    return out


def _process_single_utterance(task: Tuple[str, str, Optional[str], Optional[np.ndarray], str]) -> Optional[dict]:
    """Worker: extract `(mel_fp16, f0_fp32, ph_bounds, group_tag)` for one WAV."""
    utt_key, wav_path, json_path, pre_bounds, group_tag = task
    mono = load_mono_44k(wav_path)
    if mono is None:
        return None
    log_mel, _ = extract_melos_log_mel_np(mono, apply_pre_scale=True)
    n_frames = log_mel.shape[1]
    if n_frames < 64:  # skip clips < 0.74s
        return None
    f0 = extract_f0_parselmouth_np(mono, n_frames)
    if float(np.mean(f0 > 0)) < 0.12:  # skip mostly silent clips
        return None

    if json_path is not None:
        ph_bounds, tech_ratios = parse_gtsinger_phonemes(json_path, n_frames)
    elif pre_bounds is not None:
        ph_bounds = pre_bounds.copy()
        ph_bounds[:, 0] = np.clip(ph_bounds[:, 0], 0, n_frames)
        ph_bounds[:, 1] = np.clip(ph_bounds[:, 1], 0, n_frames)
        tech_ratios = {}
    else:
        ph_bounds = np.zeros((0, 3), dtype=np.int32)
        tech_ratios = {}

    return {
        "key": utt_key,
        "mel": log_mel.astype(np.float16),
        "f0": f0.astype(np.float32),
        "ph_bounds": ph_bounds,
        "group": group_tag,
        "tech": tech_ratios,
    }


def is_val_slot(slot_key: str) -> bool:
    """Deterministic cross-platform MD5 song-slot holdout (~3.1%) preventing any sibling/inverse leakage."""
    return hashlib.md5(slot_key.encode("utf-8")).digest()[0] < 8


def utterance_song_slot(utt_key: str) -> str:
    """Group all technique takes of the same song phrase into a single leak-free split slot."""
    if utt_key.startswith("gt::"):
        parts = utt_key[4:].replace("\\", "/").split("/")
        if len(parts) >= 3:
            return "gt::" + "/".join(parts[:-2]) + "::" + parts[-1]
    return utt_key.replace("\\", "/")


def piecewise_phoneme_warp_mel(
    mel_src: np.ndarray,
    f0_src: np.ndarray,
    bounds_src: np.ndarray,
    bounds_tgt: np.ndarray,
    target_frames: int,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Warp `mel_src [128, Ts]` & `f0_src [Ts]` onto target phoneme timeline `[128, Tt]`."""
    ts = mel_src.shape[1]
    if (
        ts < 2
        or target_frames < 2
        or len(bounds_src) == 0
        or len(bounds_src) != len(bounds_tgt)
        or int(np.sum(bounds_src[:, 2] == bounds_tgt[:, 2])) != len(bounds_src)
    ):
        return np.zeros((mel_src.shape[0], target_frames), dtype=np.float32), np.zeros(target_frames, dtype=np.float32), 0.0

    map_pos = np.zeros(target_frames, dtype=np.float64)
    first_t0 = max(0, min(target_frames, int(bounds_tgt[0, 0])))
    first_s0 = float(max(0, min(ts - 1, int(bounds_src[0, 0]))))
    if first_t0 > 0:
        map_pos[:first_t0] = np.linspace(0.0, first_s0, first_t0, endpoint=False, dtype=np.float64)

    for (s0, s1, _), (t0, t1, _) in zip(bounds_src, bounds_tgt):
        t0_c = max(0, min(target_frames, int(t0)))
        t1_c = max(t0_c, min(target_frames, int(t1)))
        s0_c = float(max(0, min(ts - 1, int(s0))))
        s1_c = float(max(s0_c, min(ts - 1, int(s1))))
        if t1_c > t0_c:
            map_pos[t0_c:t1_c] = np.linspace(s0_c, s1_c, t1_c - t0_c, endpoint=False, dtype=np.float64)

    last_t1 = max(0, min(target_frames, int(bounds_tgt[-1, 1])))
    last_s1 = float(max(0, min(ts - 1, int(bounds_src[-1, 1]))))
    if last_t1 < target_frames:
        map_pos[last_t1:] = np.linspace(last_s1, float(ts - 1), target_frames - last_t1, dtype=np.float64)

    map_pos = np.clip(np.maximum.accumulate(map_pos), 0.0, float(ts - 1))
    i0 = np.floor(map_pos).astype(np.int64)
    i1 = np.minimum(i0 + 1, ts - 1)
    frac = (map_pos - i0).astype(np.float32)
    mel_f32 = mel_src.astype(np.float32)
    mel_warped = mel_f32[:, i0] * (1.0 - frac[np.newaxis, :]) + mel_f32[:, i1] * frac[np.newaxis, :]

    # Voicing-safe F0 interpolation: never linearly blend 0 Hz with voiced F0!
    f0_0, f0_1 = f0_src[i0], f0_src[i1]
    both_voiced = (f0_0 >= 45.0) & (f0_1 >= 45.0)
    nearest_f0 = np.where(frac < 0.5, f0_0, f0_1)
    f0_warped = np.where(both_voiced, f0_0 * (1.0 - frac) + f0_1 * frac, nearest_f0).astype(np.float32)
    return mel_warped, f0_warped, 1.0


def style_vector_for_pair(src_group: str, tgt_group: str) -> Optional[np.ndarray]:
    """Map `(src_group -> tgt_group)` to 5D control `[ht, ho, hr, hb, hg]`."""
    # Canonical coordinates of GTSinger vocal groups in [ht, ho, hr, hb, hg] space:
    coords = {
        "Control_Group": np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "Mixed_Voice_Group": np.array([0.80, 0.15, 0.15, -0.15, 0.0], dtype=np.float32),
        "Falsetto_Group": np.array([-0.80, -0.10, -0.15, 0.25, 0.0], dtype=np.float32),
        "Breathy_Group": np.array([-0.30, 0.0, -0.10, 0.85, 0.0], dtype=np.float32),
        "Pharyngeal_Group": np.array([0.30, -0.10, 0.88, -0.15, 0.0], dtype=np.float32),
    }
    if src_group not in coords or tgt_group not in coords or src_group == tgt_group:
        return None
    delta = np.clip(coords[tgt_group] - coords[src_group], -1.0, 1.0)
    delta[4] = max(0.0, delta[4])
    return delta


def collect_all_tasks(
    gtsinger_root: str,
    opencpop_root: str,
    extra_roots: List[str],
) -> List[Tuple[str, str, Optional[str], Optional[np.ndarray], str]]:
    tasks: List[Tuple[str, str, Optional[str], Optional[np.ndarray], str]] = []

    # 1. GTSinger (9 languages)
    if os.path.isdir(gtsinger_root):
        for root, _, files in os.walk(gtsinger_root):
            wavs = sorted(fn for fn in files if fn.endswith(".wav"))
            if not wavs:
                continue
            group_tag = os.path.basename(root)
            rel_dir = os.path.relpath(root, gtsinger_root).replace("\\", "/")
            for fn in wavs:
                w_path = os.path.join(root, fn)
                j_path = os.path.join(root, fn[:-4] + ".json")
                utt_key = f"gt::{rel_dir}/{fn[:-4]}"
                tasks.append((utt_key, w_path, j_path if os.path.isfile(j_path) else None, None, group_tag))

    # 2. OpenCPOP
    oc_seg = os.path.join(opencpop_root, "Opencpop", "segments")
    if os.path.isdir(oc_seg):
        oc_bounds = parse_opencpop_transcriptions(os.path.join(oc_seg, "transcriptions.txt"))
        wav_dir = os.path.join(oc_seg, "wavs")
        if os.path.isdir(wav_dir):
            for fn in sorted(os.listdir(wav_dir)):
                if not fn.endswith(".wav"):
                    continue
                uid = fn[:-4]
                tasks.append(
                    (f"oc::{uid}", os.path.join(wav_dir, fn), None, oc_bounds.get(uid), "OpenCPOP")
                )

    # 3. Supplementary subharmonic / vocalset folders
    for ex in extra_roots:
        if not os.path.isdir(ex):
            continue
        base_name = os.path.basename(ex.rstrip("/\\"))
        for w_path in sorted(glob.glob(os.path.join(ex, "**", "*.wav"), recursive=True)):
            rel = os.path.relpath(w_path, ex).replace("\\", "/")[:-4]
            low = rel.lower()
            if "subharmonic" in low or "growl" in low or "alternatingfry" in low:
                g_tag = "Subharmonic_Growl"
            elif "fry" in low:
                g_tag = "Vocal_Fry"
            elif "belt" in low:
                g_tag = "Mixed_Voice_Group"
            elif "breathy" in low:
                g_tag = "Breathy_Group"
            else:
                g_tag = f"Extra::{base_name}"
            tasks.append((f"ex::{base_name}/{rel}", w_path, None, None, g_tag))

    return tasks


def build_gtsinger_style_pairs(records_by_key: Dict[str, dict], out_pairs_dir: Path, out_val_pairs_dir: Path) -> Tuple[int, int]:
    """Match `gt::<Lang>/<Singer>/<Tech>/<Song>/<Group>/<ID>` against sibling `Control_Group/<ID>`,
    splitting train vs val strictly by `is_val_slot(gt::<song_prefix>::<utt_id>)` (zero twin leakage!).
    """
    import torch

    out_pairs_dir.mkdir(parents=True, exist_ok=True)
    out_val_pairs_dir.mkdir(parents=True, exist_ok=True)
    song_slots: Dict[str, Dict[str, dict]] = {}
    for key, rec in records_by_key.items():
        if not key.startswith("gt::"):
            continue
        rel = key[4:].replace("\\", "/")
        parts = rel.split("/")
        if len(parts) < 3:
            continue
        utt_id = parts[-1]
        group_name = parts[-2]
        song_prefix = "/".join(parts[:-2])
        slot_id = f"gt::{song_prefix}::{utt_id}"
        song_slots.setdefault(slot_id, {})[group_name] = rec

    train_items: List[dict] = []
    val_items: List[dict] = []
    shard_idx = 0
    n_train = 0
    n_val = 0

    for slot_id, grp_map in sorted(song_slots.items()):
        if "Control_Group" not in grp_map:
            continue
        slot_is_val = is_val_slot(slot_id)
        ctrl = grp_map["Control_Group"]
        for other_grp, other in grp_map.items():
            if other_grp == "Control_Group":
                continue
            for src_rec, tgt_rec, s_grp, t_grp in (
                (ctrl, other, "Control_Group", other_grp),
                (other, ctrl, other_grp, "Control_Group"),
            ):
                c_vec = style_vector_for_pair(s_grp, t_grp)
                if c_vec is None:
                    continue
                t_len = tgt_rec["mel"].shape[1]
                mel_w, f0_w, qual = piecewise_phoneme_warp_mel(
                    src_rec["mel"],
                    src_rec["f0"],
                    src_rec["ph_bounds"],
                    tgt_rec["ph_bounds"],
                    t_len,
                )
                if qual <= 0.5:
                    continue
                both_v = (f0_w >= 55.0) & (tgt_rec["f0"] >= 55.0)
                if int(np.sum(both_v)) < 32:
                    continue
                semi_diff = np.abs(12.0 * np.log2(f0_w[both_v] / tgt_rec["f0"][both_v]))
                if float(np.median(semi_diff)) > 2.5:
                    continue

                item = {
                    "id": f"{slot_id}::{s_grp}->{t_grp}",
                    "mel_src": mel_w.astype(np.float16),
                    "mel_tgt": tgt_rec["mel"],
                    "f0_src": f0_w.astype(np.float32),
                    "f0_tgt": tgt_rec["f0"],
                    "ctrl": c_vec,
                }
                if slot_is_val:
                    val_items.append(item)
                    n_val += 1
                else:
                    train_items.append(item)
                    n_train += 1
                    if len(train_items) >= 256:
                        torch.save(train_items, out_pairs_dir / f"pairs_{shard_idx:04d}.pt")
                        train_items.clear()
                        shard_idx += 1

    if train_items:
        torch.save(train_items, out_pairs_dir / f"pairs_{shard_idx:04d}.pt")
    if val_items:
        torch.save(val_items, out_val_pairs_dir / "val_pairs.pt")

    return n_train, n_val


def main() -> None:
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--gtsinger-root", default="/home/lance/ust-pitch-train/data/gtsinger_corpus")
    ap.add_argument("--opencpop-root", default="/home/lance/ust-pitch-train/data/opencpop_corpus")
    ap.add_argument(
        "--extra-roots",
        nargs="*",
        default=[
            "/home/lance/Project/melos-neural/data/hfa_subharmonic_1",
            "/home/lance/Project/melos-neural/data/hfa_subharmonic_2",
            "/home/lance/Project/melos-neural/data/VocalSet11",
        ],
    )
    ap.add_argument("--out-dir", default="/home/lance/Project/melos-neural/data/processed")
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--shard-size", type=int, default=384)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    seg_dir = out_dir / "segments"
    val_dir = out_dir / "val_segments"
    pairs_dir = out_dir / "style_pairs"
    val_pairs_dir = out_dir / "val_style_pairs"
    seg_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(20261210)
    tasks = collect_all_tasks(args.gtsinger_root, args.opencpop_root, args.extra_roots)
    rng.shuffle(tasks)  # Uniformly mix GTSinger 9-lang, OpenCPOP, VocalSet, and HFA Subharmonic across ALL shards!
    print(f"[Preprocess] Collected & shuffled {len(tasks)} candidate singing WAVs. Extracting on {args.workers} workers...", flush=True)

    gt_pair_candidates: Dict[str, dict] = {}
    train_buf: List[dict] = []
    val_buf: List[dict] = []
    shard_id = 0
    done = 0
    kept = 0

    with cf.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for rec in pool.map(_process_single_utterance, tasks, chunksize=24):
            done += 1
            if rec is not None:
                kept += 1
                if rec["key"].startswith("gt::") and rec["group"] in (
                    "Control_Group",
                    "Mixed_Voice_Group",
                    "Falsetto_Group",
                    "Breathy_Group",
                    "Pharyngeal_Group",
                ):
                    gt_pair_candidates[rec["key"]] = rec

                slot_key = utterance_song_slot(rec["key"])
                if is_val_slot(slot_key):
                    val_buf.append(rec)
                else:
                    train_buf.append(rec)
                    if len(train_buf) >= args.shard_size:
                        rng.shuffle(train_buf)
                        torch.save(train_buf, seg_dir / f"seg_{shard_id:04d}.pt")
                        train_buf.clear()
                        shard_id += 1

            if done % 1500 == 0 or done == len(tasks):
                print(
                    f"[Preprocess] Progress {done}/{len(tasks)} ({100.0 * done / max(1, len(tasks)):.1f}%) | kept={kept} | shards={shard_id}",
                    flush=True,
                )

    if train_buf:
        rng.shuffle(train_buf)
        torch.save(train_buf, seg_dir / f"seg_{shard_id:04d}.pt")
        shard_id += 1
    if val_buf:
        torch.save(val_buf, val_dir / "val_segments.pt")

    print(f"[Preprocess] Saved {shard_id} train shards + {len(val_buf)} val segments. Building GTSinger phoneme-aligned style pairs...", flush=True)
    n_train_pairs, n_val_pairs = build_gtsinger_style_pairs(gt_pair_candidates, pairs_dir, val_pairs_dir)
    summary = {
        "total_candidates": len(tasks),
        "kept_utterances": kept,
        "train_shards": shard_id,
        "val_utterances": len(val_buf),
        "aligned_train_style_pairs": n_train_pairs,
        "aligned_val_style_pairs": n_val_pairs,
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[Preprocess] COMPLETE: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
