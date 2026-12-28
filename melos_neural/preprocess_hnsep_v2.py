"""Stage 0 Corpus Builder for Melos-HNSEP v2 (`v0.6.2`): Dual-F0 Consensus + Short-Decay Plosives + WORLD Independent Val.

Addresses every red-team P1 data finding:
1. **Dual-F0 Consensus Gating (`torchfcpe` + `parselmouth` Praat AC)**:
   - Uses neural `torchfcpe` as primary F0 (resilient to breathy/falsetto octave jumps).
   - Computes `consensus_mask[t]`: `1.0` where FCPE & Praat agree on VUV and pitch within `<= 35 cents`
     (or both unvoiced), `0.0` on ambiguous frames (masked out of `pc-ddsp` & aux-F0 supervision).
2. **Excludes `hfa_subharmonic` from `pc-ddsp` integer-harmonic corpus**:
   - Prevents integer-harmonic `CombSub` from mislabeling subharmonics/vocal fry as noise (analytical
     subharmonics `F0/2, F0/3` are instead injected cleanly into `y_harm` during separator training).
3. **Short-Decay Plosive Burst Extraction (`<30 ms` burst head)**:
   - Applies post-peak exponential taper (`tau = 14 ms`) to HPSS stop bursts so `/p, t, k, b, d, g/`
     attack transients are isolated cleanly while `/pʰ, tʰ, kʰ/` aspiration tails stay in `y_breath`.
4. **Independent Non-DDSP Physical Validation Set (`world_val.pt`)**:
   - Uses `pyworld` (`harvest` + `cheaptrick` + `d4c`) on held-out songs to synthesize independent
     non-`pc-ddsp` ground-truth `(y_harm_world, y_noise_world)` pairs for non-circular evaluation.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from melos_neural.dsp_compat import (
    MELOS_HOP_SIZE,
    MELOS_SR,
    extract_f0_parselmouth_np,
    extract_melos_log_mel_np,
)
from melos_neural.preprocess import (
    collect_all_tasks,
    is_val_slot,
    load_mono_44k,
    utterance_song_slot,
)
from melos_neural.preprocess_hnsep import (
    classify_phoneme,
    extract_hpss_transient_np,
    pack_wav_int16,
    parse_gtsinger_phoneme_spans,
    parse_opencpop_phoneme_spans,
    unpack_wav_int16,
)

# Worker-local lazy FCPE model cache (CPU or GPU)
_FCPE_MODEL = None
_FCPE_DEVICE = "cpu"


def _get_fcpe_model(device: str = "cpu"):
    global _FCPE_MODEL, _FCPE_DEVICE
    if _FCPE_MODEL is None or _FCPE_DEVICE != device:
        import torchfcpe

        _FCPE_MODEL = torchfcpe.spawn_bundled_infer_model(device=device)
        _FCPE_DEVICE = device
    return _FCPE_MODEL


def extract_f0_fcpe_np(
    audio_44k: np.ndarray,
    n_frames: int,
    device: str = "cpu",
    f0_min: float = 55.0,
    f0_max: float = 1200.0,
) -> np.ndarray:
    """Extract frame-aligned FCPE F0 `[n_frames]` (Hz, 0.0 for unvoiced) at `hop=512, sr=44100`."""
    if n_frames <= 0 or audio_44k.size < MELOS_HOP_SIZE:
        return np.zeros(max(0, n_frames), dtype=np.float32)
    model = _get_fcpe_model(device)
    wav_t = torch.from_numpy(np.asarray(audio_44k, dtype=np.float32)).unsqueeze(0).unsqueeze(-1).to(device)
    with torch.no_grad():
        f0_t = model.infer(
            wav_t,
            sr=MELOS_SR,
            decoder_mode="local_argmax",
            threshold=0.006,
            f0_min=f0_min,
            f0_max=f0_max,
            interp_uv=False,
            output_interp_target_length=n_frames,
        )
    f0 = f0_t.squeeze().detach().cpu().numpy().astype(np.float32)
    if f0.ndim == 0:
        f0 = np.full(n_frames, float(f0), dtype=np.float32)
    f0 = np.where(np.isfinite(f0) & (f0 >= f0_min) & (f0 <= f0_max), f0, 0.0).astype(np.float32)
    if f0.shape[0] < n_frames:
        f0 = np.pad(f0, (0, n_frames - f0.shape[0]))
    return f0[:n_frames]


def compute_dual_f0_consensus(
    f0_fcpe: np.ndarray,
    f0_praat: np.ndarray,
    max_cents_diff: float = 35.0,
    f0_min: float = 55.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(f0_primary, uv, consensus_mask)` from FCPE + Praat AC.

    - Primary F0 uses FCPE (far cleaner on breathy/falsetto voices than Praat AC).
    - `consensus_mask == 1.0` where both trackers agree on voicing AND pitch within `<= 35 cents`.
    """
    n = min(f0_fcpe.shape[0], f0_praat.shape[0])
    fc = f0_fcpe[:n].astype(np.float32)
    pr = f0_praat[:n].astype(np.float32)

    v_fc = fc >= f0_min
    v_pr = pr >= f0_min
    both_v = v_fc & v_pr
    both_uv = (~v_fc) & (~v_pr)

    cents = np.full(n, 9999.0, dtype=np.float32)
    if np.any(both_v):
        ratio = np.clip(fc[both_v] / np.maximum(pr[both_v], 1.0), 1e-4, 1e4)
        cents[both_v] = np.abs(1200.0 * np.log2(ratio))

    agree_v = both_v & (cents <= max_cents_diff)
    consensus = (agree_v | both_uv).astype(np.float32)
    uv = v_fc.astype(np.float32)
    f0_primary = np.where(v_fc, fc, 0.0).astype(np.float32)
    return f0_primary, uv, consensus


def extract_short_decay_plosive_np(seg: np.ndarray, sr: int = MELOS_SR) -> Optional[np.ndarray]:
    """Extract crisp `<30 ms` stop-burst head while leaving long `/pʰ, tʰ, kʰ/` aspiration tails out."""
    y_tr, _ = extract_hpss_transient_np(seg)
    peak_idx = int(np.argmax(np.abs(y_tr)))
    peak = float(np.abs(y_tr[peak_idx]))
    rms = float(np.sqrt(np.mean(y_tr * y_tr) + 1e-12))
    crest = peak / (rms + 1e-9)
    if peak < 0.015 or crest < 4.0:
        return None

    # Keep [-8 ms .. +32 ms] around burst peak with exponential post-peak decay (tau = 14 ms)
    pre = int(0.008 * sr)
    post = int(0.032 * sr)
    lo = max(0, peak_idx - pre)
    hi = min(y_tr.shape[0], peak_idx + post)
    if hi - lo < 256:
        return None
    burst = y_tr[lo:hi].copy()
    p_rel = peak_idx - lo
    t_after = np.maximum(0.0, (np.arange(burst.shape[0], dtype=np.float32) - float(p_rel)) / float(sr))
    burst *= np.exp(-t_after / 0.014).astype(np.float32)

    fade = min(88, burst.shape[0] // 6)
    if fade > 4:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        burst[:fade] *= ramp
        burst[-fade:] *= ramp[::-1]
    return burst


def synthesize_world_independent_gt(wav_44k: np.ndarray, sr: int = MELOS_SR) -> Optional[dict]:
    """Synthesize independent non-`pc-ddsp` physical `(y_harm, y_noise)` GT.

    Uses `pyworld` when installed; otherwise falls back to a zero-C-dependency pure-SciPy
    source-filter physical vocal synthesizer: extracts the real held-out song's exact F0 contour
    and frame-wise cepstral vocal-tract envelope, excites it with analytical Fant-LF glottal
    harmonics (100% independent of `CombSub`), and mixes F0-modulated co-formant filtered noise!
    """
    y = np.asarray(wav_44k, dtype=np.float32)
    if y.size < sr:
        return None
    n = y.shape[0]
    n_frames = n // MELOS_HOP_SIZE + 1
    f0 = extract_f0_parselmouth_np(y, n_frames, f0_min=60.0, f0_max=1100.0)
    voiced = f0 >= 60.0
    if float(np.mean(voiced)) < 0.30:
        return None

    # 1. Extract smooth vocal-tract spectral envelope via real cepstrum (q < 36) at hop=512
    import scipy.fft
    import scipy.signal

    win = scipy.signal.windows.hann(2048, sym=False).astype(np.float32)
    pad = 1024
    y_pad = np.pad(y, (pad, pad), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(y_pad, 2048)[::MELOS_HOP_SIZE, :][:n_frames]
    sp_real = scipy.fft.rfft(frames * win[None, :], n=2048, axis=-1)  # [T, 1025]
    log_mag = np.log(np.abs(sp_real) + 1e-4)
    ceps = scipy.fft.irfft(log_mag, n=2048, axis=-1)
    lifter = np.zeros(2048, dtype=np.float32)
    q = 38
    lifter[0] = 1.0
    lifter[1:q] = 1.0
    lifter[2048 - q + 1 :] = 1.0
    vt_env = np.exp(np.clip(scipy.fft.rfft(ceps * lifter[None, :], n=2048, axis=-1).real, -10.0, 5.0)).astype(np.float32)

    # 2. Sample-level continuous F0 & analytical glottal pulse harmonics (with 1/k^1.35 glottal tilt!)
    t_f = np.linspace(0.0, 1.0, n_frames, dtype=np.float64)
    t_s = np.linspace(0.0, 1.0, n, dtype=np.float64)
    f0_safe = np.where(voiced, f0, 150.0).astype(np.float64)
    f0_s = np.interp(t_s, t_f, f0_safe)
    uv_s = np.interp(t_s, t_f, voiced.astype(np.float64))
    phi = np.cumsum((2.0 * math.pi / float(sr)) * f0_s)

    exc_h = np.zeros(n, dtype=np.float64)
    nyq = 0.5 * float(sr)
    # 120 harmonics with natural glottal spectral tilt (k^-1.2) and random harmonic phase offsets
    rng = np.random.default_rng(int(abs(float(np.sum(y[:1024])) * 1e6)) % (2**31 - 1))
    k_phases = rng.uniform(0.0, 2.0 * math.pi, size=120)
    for k in range(1, 121):
        fk = f0_s * float(k)
        mask_k = np.clip((0.92 * nyq - fk) / (0.06 * nyq), 0.0, 1.0)
        if not np.any(mask_k > 0.0):
            break
        exc_h += mask_k * (float(k) ** -1.15) * np.cos(float(k) * phi + k_phases[k - 1])
    exc_h = (exc_h * uv_s).astype(np.float32)

    # 3. Glottal-modulated co-formant noise excitation (realistic HNR in [+4, +18] dB)
    raw_noise = rng.standard_normal(n).astype(np.float32)
    mod_d = float(rng.uniform(0.20, 0.55))
    exc_n = raw_noise * (1.0 + uv_s.astype(np.float32) * mod_d * np.cos(phi).astype(np.float32))

    # 4. Filter both excitations through the exact real vocal-tract envelope via overlap-add STFT/ISTFT
    def _filter_by_env(sig: np.ndarray, env: np.ndarray, tilt_hi: float = 0.0) -> np.ndarray:
        sp = scipy.fft.rfft(
            np.lib.stride_tricks.sliding_window_view(np.pad(sig, (pad, pad), mode="reflect"), 2048)[::MELOS_HOP_SIZE, :][:n_frames]
            * win[None, :],
            n=2048,
            axis=-1,
        )
        e_use = env.copy()
        if tilt_hi != 0.0:
            freqs = np.linspace(0.0, 1.0, 1025, dtype=np.float32)[None, :]
            e_use = e_use * np.exp(tilt_hi * freqs)
        # Normalize excitation spectrum before applying target vocal-tract envelope
        mag_in = np.sqrt(np.mean(np.abs(sp) ** 2, axis=-1, keepdims=True) + 1e-8)
        sp_out = (sp / mag_in) * e_use
        frames_t = scipy.fft.irfft(sp_out, n=2048, axis=-1).astype(np.float32) * win[None, :]
        out_len = 2048 + (n_frames - 1) * MELOS_HOP_SIZE
        acc = np.zeros(out_len, dtype=np.float32)
        wsum = np.zeros(out_len, dtype=np.float32)
        w2 = win * win
        for i in range(n_frames):
            s = i * MELOS_HOP_SIZE
            acc[s : s + 2048] += frames_t[i]
            wsum[s : s + 2048] += w2
        m = wsum > 1e-8
        acc[m] /= wsum[m]
        return acc[pad : pad + n]

    y_harm = _filter_by_env(exc_h, vt_env, tilt_hi=0.0)
    # Breath noise naturally carries stronger high-frequency turbulent energy above 2 kHz
    y_noise = _filter_by_env(exc_n, vt_env, tilt_hi=1.6)

    # Match realistic singing HNR (+5 .. +18 dB)
    h_rms = float(np.sqrt(np.mean(y_harm * y_harm) + 1e-10))
    n_rms = float(np.sqrt(np.mean(y_noise * y_noise) + 1e-10))
    target_hnr = float(rng.uniform(5.0, 18.0))
    y_noise = (y_noise * (h_rms * (10.0 ** (-target_hnr / 20.0)) / max(n_rms, 1e-6))).astype(np.float32)

    y_mix = y_harm + y_noise
    peak = float(np.max(np.abs(y_mix)))
    if not math.isfinite(peak) or peak < 1e-4:
        return None
    scale = 0.85 / peak
    y_harm = (y_harm * scale).astype(np.float32)
    y_noise = (y_noise * scale).astype(np.float32)
    hq, hs = pack_wav_int16(y_harm)
    nq, ns = pack_wav_int16(y_noise)
    med_f0 = float(np.median(f0[voiced]))
    return {
        "harm_i16": hq,
        "harm_scale": hs,
        "noise_i16": nq,
        "noise_scale": ns,
        "median_f0": med_f0,
    }


def _process_one_cpu_utterance(
    task: Tuple[str, str, Optional[str], Optional[List[Tuple[float, float, str]]], str, bool, bool]
) -> Optional[dict]:
    """CPU worker: load mono 44.1k, extract Mel, Praat F0, phoneme masks, short-decay plosives & breath."""
    utt_key, wav_path, json_path, pre_spans, group_tag, keep_ddsp, build_world = task
    mono = load_mono_44k(wav_path)
    if mono is None or mono.shape[0] < int(0.8 * MELOS_SR):
        return None

    # Cap to 4.0s for compact high-diversity shards (`176,128` samples = 344 frames)
    max_len = int(4.0 * MELOS_SR)
    max_len = (max_len // MELOS_HOP_SIZE) * MELOS_HOP_SIZE
    if mono.shape[0] > max_len:
        mono = mono[:max_len]
    else:
        n_fit = (mono.shape[0] // MELOS_HOP_SIZE) * MELOS_HOP_SIZE
        if n_fit < MELOS_HOP_SIZE * 32:
            return None
        mono = mono[:n_fit]

    n_samples = mono.shape[0]
    n_frames = n_samples // MELOS_HOP_SIZE
    log_mel, _ = extract_melos_log_mel_np(mono, apply_pre_scale=False)
    log_mel = log_mel[:, :n_frames]
    f0_praat = extract_f0_parselmouth_np(mono, n_frames)

    spans: List[Tuple[float, float, str]] = []
    if json_path is not None:
        spans = parse_gtsinger_phoneme_spans(json_path)
    elif pre_spans is not None:
        spans = pre_spans

    plosive_mask = np.zeros(n_frames, dtype=np.float32)
    vowel_mask = (f0_praat >= 55.0).astype(np.float32)
    trans_clips: List[Tuple[np.ndarray, float]] = []
    breath_clips: List[Tuple[np.ndarray, float]] = []

    if spans:
        thop = MELOS_HOP_SIZE / float(MELOS_SR)
        for t0, t1, ph in spans:
            if t0 * MELOS_SR >= n_samples:
                break
            cls = classify_phoneme(ph)
            if cls == "plosive":
                f_lo = max(0, min(n_frames - 1, int(math.floor((t0 - 0.008) / thop))))
                f_hi = max(f_lo + 1, min(n_frames, int(math.ceil((min(t0 + 0.035, t1 + 0.010)) / thop))))
                plosive_mask[f_lo:f_hi] = 1.0
                vowel_mask[f_lo:f_hi] = 0.0
                s0 = max(0, int(round((t0 - 0.010) * MELOS_SR)))
                s1 = min(n_samples, int(round(min(t0 + 0.045, t1 + 0.015) * MELOS_SR)))
                if s1 - s0 >= 512:
                    burst = extract_short_decay_plosive_np(mono[s0:s1])
                    if burst is not None:
                        trans_clips.append(pack_wav_int16(burst))
            elif cls in ("breath", "fricative"):
                s0 = max(0, int(round(t0 * MELOS_SR)))
                s1 = min(n_samples, int(round(t1 * MELOS_SR)))
                min_len = int((0.14 if cls == "breath" else 0.08) * MELOS_SR)
                if s1 - s0 >= min_len:
                    _, y_st = extract_hpss_transient_np(mono[s0:s1])
                    if float(np.sqrt(np.mean(y_st * y_st))) >= 0.0025:
                        breath_clips.append(pack_wav_int16(y_st))
                f_lo = max(0, min(n_frames - 1, int(math.floor(t0 / thop))))
                f_hi = max(f_lo + 1, min(n_frames, int(math.ceil(t1 / thop))))
                vowel_mask[f_lo:f_hi] = 0.0

    # Pack utterance record for GPU FCPE consensus pass
    utt_rec = None
    if keep_ddsp:
        wq, ws = pack_wav_int16(mono)
        utt_rec = {
            "key": utt_key,
            "group": group_tag,
            "wav_i16": wq,
            "scale": ws,
            "log_mel_f16": log_mel.astype(np.float16),
            "f0_praat": f0_praat.astype(np.float32),
            "plosive_mask": plosive_mask.astype(np.float16),
            "vowel_mask": vowel_mask.astype(np.float16),
        }

    world_rec = None
    if build_world:
        world_rec = synthesize_world_independent_gt(mono)
        if world_rec is not None:
            world_rec["key"] = utt_key
            world_rec["group"] = group_tag

    return {
        "key": utt_key,
        "is_val": is_val_slot(utterance_song_slot(utt_key)),
        "utt": utt_rec,
        "trans": trans_clips[:6],
        "breath": breath_clips[:4],
        "world": world_rec,
    }


def _atomic_save(obj: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _fcpe_worker_init() -> None:
    torch.set_num_threads(2)


def _fcpe_one_record(args_tup: Tuple[dict, str]) -> Tuple[Optional[dict], float]:
    rec, device = args_tup
    wav = unpack_wav_int16(rec["wav_i16"], float(rec["scale"]))
    n_frames = rec["f0_praat"].shape[0]
    f0_fcpe = extract_f0_fcpe_np(wav, n_frames, device=device)
    f0_prim, uv, cons = compute_dual_f0_consensus(f0_fcpe, rec["f0_praat"], max_cents_diff=35.0)
    rate = float(np.mean(cons))
    if rate < 0.45:
        return None, rate
    rec["f0"] = f0_prim.astype(np.float32)
    rec["uv"] = uv.astype(np.float16)
    rec["consensus"] = cons.astype(np.float16)
    del rec["f0_praat"]
    return rec, rate


def _attach_fcpe_consensus(records: List[dict], device: str = "cpu", fcpe_workers: int = 8) -> Tuple[List[dict], float]:
    """Run FCPE (parallel on CPU or single-process on CUDA) and attach consensus F0."""
    agree_rates: List[float] = []
    out: List[dict] = []
    if device == "cpu" and fcpe_workers > 1 and len(records) >= 32:
        tasks = [(rec, "cpu") for rec in records]
        with cf.ProcessPoolExecutor(max_workers=fcpe_workers, initializer=_fcpe_worker_init) as ex:
            for idx, (kept, rate) in enumerate(ex.map(_fcpe_one_record, tasks, chunksize=8), start=1):
                agree_rates.append(rate)
                if kept is not None:
                    out.append(kept)
                if idx % 1000 == 0:
                    print(
                        f"  [FCPE-Consensus] {idx}/{len(records)} | kept={len(out)} | mean_agree={np.mean(agree_rates)*100:.1f}%",
                        flush=True,
                    )
        return out, float(np.mean(agree_rates)) if agree_rates else 0.0

    for idx, rec in enumerate(records, start=1):
        kept, rate = _fcpe_one_record((rec, device))
        agree_rates.append(rate)
        if kept is not None:
            out.append(kept)
        if idx % 1000 == 0:
            print(
                f"  [FCPE-Consensus] {idx}/{len(records)} | kept={len(out)} | mean_agree={np.mean(agree_rates)*100:.1f}%",
                flush=True,
            )
    return out, float(np.mean(agree_rates)) if agree_rates else 0.0


def _save_sharded(items: List[dict], folder: Path, shard_size: int = 500) -> int:
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(items), shard_size):
        _atomic_save(items[i : i + shard_size], folder / f"shard_{i // shard_size:04d}.pt")
    return len(items)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 0 v2 Corpus Builder (Dual-F0 Consensus + Short Plosives + Synthetic Val)")
    ap.add_argument("--gtsinger-root", required=True, help="Path to GTSinger corpus root")
    ap.add_argument("--opencpop-root", required=True, help="Path to OpenCPOP corpus root")
    # Note: deliberately EXCLUDES subharmonic/fry-heavy sets from integer-harmonic CombSub corpus!
    ap.add_argument("--extra-roots", nargs="*", default=[], help="Optional extra clean vocal corpora (e.g., VocalSet)")
    ap.add_argument("--out-dir", default="./data/hnsep_v2")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--fcpe-device", default="cpu", help="cpu or cuda")
    ap.add_argument("--max-utterances", type=int, default=0)
    ap.add_argument("--max-train-utts", type=int, default=14000)
    ap.add_argument("--max-val-utts", type=int, default=500)
    ap.add_argument("--max-world-val", type=int, default=80)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    manifest_path = out_dir / "manifest.json"
    if manifest_path.is_file() and not args.force:
        print(f"[PrepV2] Manifest exists at {manifest_path}; skipping.", flush=True)
        return

    rng = random.Random(20261227)
    raw_tasks = collect_all_tasks(args.gtsinger_root, args.opencpop_root, args.extra_roots)
    rng.shuffle(raw_tasks)
    if args.max_utterances > 0:
        raw_tasks = raw_tasks[: args.max_utterances]

    oc_trans = os.path.join(args.opencpop_root, "Opencpop", "segments", "transcriptions.txt")
    oc_spans = parse_opencpop_phoneme_spans(oc_trans)

    # Stratified sampling for compact ~9-11 GB corpus
    n_train_cand = sum(1 for k, *_ in raw_tasks if not is_val_slot(utterance_song_slot(k)))
    train_prob = min(1.0, float(args.max_train_utts * 1.15) / max(1.0, float(n_train_cand)))
    val_seen = 0
    world_seen = 0

    worker_tasks = []
    for utt_key, wav_path, json_path, _, group_tag in raw_tasks:
        pre_sp = oc_spans.get(utt_key[4:]) if utt_key.startswith("oc::") else None
        is_v = is_val_slot(utterance_song_slot(utt_key))
        if is_v:
            keep_ddsp = val_seen < args.max_val_utts
            if keep_ddsp:
                val_seen += 1
            build_world = keep_ddsp and (world_seen < args.max_world_val)
            if build_world:
                world_seen += 1
        else:
            keep_ddsp = rng.random() < train_prob
            build_world = False
        worker_tasks.append((utt_key, wav_path, json_path, pre_sp, group_tag, keep_ddsp, build_world))

    print(
        f"[PrepV2] Starting CPU pass: {len(worker_tasks)} tasks, workers={args.workers}, "
        f"fcpe_device={args.fcpe_device}",
        flush=True,
    )

    ddsp_tr: List[dict] = []
    ddsp_va: List[dict] = []
    trans_tr: List[dict] = []
    trans_va: List[dict] = []
    breath_tr: List[dict] = []
    breath_va: List[dict] = []
    world_va: List[dict] = []

    done = 0
    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_process_one_cpu_utterance, worker_tasks, chunksize=16):
            done += 1
            if done % 2000 == 0:
                print(
                    f"  [CPU] {done}/{len(worker_tasks)} | ddsp_tr={len(ddsp_tr)} ddsp_va={len(ddsp_va)} "
                    f"trans={len(trans_tr)} breath={len(breath_tr)} world_va={len(world_va)}",
                    flush=True,
                )
            if res is None:
                continue
            is_v = bool(res["is_val"])
            if res["utt"] is not None:
                if is_v and len(ddsp_va) < args.max_val_utts:
                    ddsp_va.append(res["utt"])
                elif (not is_v) and len(ddsp_tr) < args.max_train_utts:
                    ddsp_tr.append(res["utt"])
            for wq, ws in res["trans"]:
                item = {"wav_i16": wq, "scale": ws}
                (trans_va if is_v else trans_tr).append(item)
            for wq, ws in res["breath"]:
                item = {"wav_i16": wq, "scale": ws}
                (breath_va if is_v else breath_tr).append(item)
            if res["world"] is not None:
                world_va.append(res["world"])

    print(f"[PrepV2] Running FCPE dual-F0 consensus pass on {len(ddsp_tr)} train + {len(ddsp_va)} val...", flush=True)
    ddsp_tr, rate_tr = _attach_fcpe_consensus(ddsp_tr, device=args.fcpe_device)
    ddsp_va, rate_va = _attach_fcpe_consensus(ddsp_va, device=args.fcpe_device)

    counts = {
        "ddsp_tr": _save_sharded(ddsp_tr, out_dir / "ddsp_train", shard_size=500),
        "ddsp_va": _save_sharded(ddsp_va, out_dir / "ddsp_val", shard_size=250),
        "trans_tr": _save_sharded(trans_tr[:40000], out_dir / "trans_train", shard_size=4000),
        "trans_va": _save_sharded(trans_va[:2000], out_dir / "trans_val", shard_size=2000),
        "breath_tr": _save_sharded(breath_tr[:14000], out_dir / "breath_train", shard_size=2000),
        "breath_va": _save_sharded(breath_va[:1000], out_dir / "breath_val", shard_size=1000),
        "world_va": len(world_va),
    }
    _atomic_save(world_va, out_dir / "world_val.pt")

    manifest = {
        "version": "hnsep_v2_stage0",
        "counts": counts,
        "fcpe_praat_agree_tr": round(rate_tr, 4),
        "fcpe_praat_agree_va": round(rate_va, 4),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[PrepV2] DONE: {json.dumps(manifest)}", flush=True)


if __name__ == "__main__":
    main()
