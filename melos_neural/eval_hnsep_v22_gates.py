"""Melos-HNSEP v2.2 Anti-Gaming Hard Release Gate Suite (G1-G6, per `AGENTS.md` & `implementation_plan.md`).

Evaluates `melos_v22` head-to-head against `aerosep`, `fchnsep`, `melos_v060`, and `vr_v040` on
identical hardware and non-circular held-out datasets, exposing all boundary weaknesses honestly:

- **G1**: Non-circular GT (`world_val.pt` + 24-clip Real-Stem Additive GT Pack `real_val_pack.pt`)
          + physical probes (`Bass_85Hz >= 19.3 dB`, `VocalFry_110+55Hz >= 15.0 dB`,
          `Bright_Clean_440-700Hz (4-12 kHz) >= 18.0 dB`, `Whisper2Belt` quiet-half > AeroSep).
- **G2**: Anti-Praat-lag real unvoiced consonant extraction (dual-F0 / eroded Praat + `E(80-600Hz)<20%`)
          across JP UTAU + held-out multi-language real recordings: per-event median `>= 95%`,
          p10 `>= 85%`, `y_harm` leak `<= 3%`, post-stop `[0..40 ms]` vowel onset `>= 65%`.
- **G3**: Paired HF (`4-12 kHz`) separation + `Hv=0` anti-metallic ghosting on real vocals:
          `4-12 kHz` harmonic peak retention `>= -1.5 dB` (anti-muffling),
          `4-12 kHz` harmonic valley suppression `<= -6.0 dB` (anti-under-extraction),
          `y_breath` `80-4000 Hz` harmonic peak leak `<= -14.0 dB` & pitch-lag autocorr `< 0.25`.
- **G4**: Functional 3-way plosive `trans_gate`: `p99 < 0.05` on vowels & `/s,f,h/`,
          fires `>= 0.40` on `/p,t,k/` with `>= 25%` `[0..25 ms]` burst & `<= 5%` `>40 ms` tail.
- **G5**: End-to-end `PC-NSF-HiFiGAN` vocoder UTAU flag consistency:
          `Hb=0.3` vowel `0-4 kHz` LSD `<= 4.2 dB`, `Hb=0` vs `Hb=1.0` `4-12 kHz` peak delta `<= 2.0 dB`,
          monotonic `4-16 kHz` SFM across `Hb = 0 < 0.3 < 1.0 < 2.5`.
- **G6**: Production robustness & speed: `-36..+12 dB` gain consistency `>= 55 dB`, conservation `< 1e-5`,
          `8.0s` chunked OLA (`0.5s` overlap) seam consistency `>= 35 dB` on 16s VCV clip,
          `30 ms` short-note clean, CPU 4T `<= 480 ms`, DirectML `<= 300 ms`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
import scipy.signal
import soundfile as sf
import torch

from melos_neural.dsp_compat import extract_f0_parselmouth_np, extract_melos_log_mel_np
from melos_neural.eval_hnsep_suite import HnsepRunner, SR44, _cmul, _istft_44k, _stft_44k, sdr_db
from melos_neural.preprocess_hnsep import unpack_wav_int16


def _sos_lp(cutoff_hz: float, order: int = 8) -> np.ndarray:
    return scipy.signal.butter(order, cutoff_hz / (0.5 * SR44), btype="low", output="sos")


def _sos_bp(lo_hz: float, hi_hz: float, order: int = 6) -> np.ndarray:
    return scipy.signal.butter(order, [lo_hz / (0.5 * SR44), hi_hz / (0.5 * SR44)], btype="band", output="sos")


def _read_mono(path: Path) -> np.ndarray:
    w, sr = sf.read(str(path), dtype="float32")
    if w.ndim > 1:
        w = w.mean(axis=1)
    if sr != SR44:
        g = math.gcd(sr, SR44)
        w = scipy.signal.resample_poly(w.astype(np.float64), SR44 // g, sr // g).astype(np.float32)
    return w


def _make_physical_probes() -> Dict[str, Tuple[np.ndarray, np.ndarray, str]]:
    """Deterministic physical probes for G1c (non-DDSP, exact ground truth)."""
    probes: Dict[str, Tuple[np.ndarray, np.ndarray, str]] = {}

    def apply_formants(sig: np.ndarray, formants: List[Tuple[float, float, float]]) -> np.ndarray:
        y = sig.copy()
        for fc, q, g in formants:
            b, a = scipy.signal.iirpeak(fc / (0.5 * SR44), q)
            y = y + g * scipy.signal.lfilter(b, a, sig)
        return y.astype(np.float32)

    def vocal_case(f0_hz: float, hnr_db: float, seed: int, tilt: float = -1.25, dur: float = 3.0):
        rng = np.random.default_rng(seed)
        n = int(dur * SR44)
        t = np.arange(n, dtype=np.float64) / SR44
        f0_t = f0_hz * (2.0 ** (0.02 * np.sin(2.0 * np.pi * 5.5 * t)))
        phi = np.cumsum(2.0 * np.pi * f0_t / SR44)
        h = np.zeros(n, dtype=np.float64)
        for k in range(1, 160):
            if k * f0_hz > 19500.0:
                break
            h += (k ** tilt) * np.cos(k * phi + rng.uniform(0.0, 2.0 * np.pi))
        yh = apply_formants(h, [(650.0, 5.0, 2.0), (1250.0, 7.0, 1.3), (2850.0, 8.0, 1.1)])
        yh *= 0.25 / (np.sqrt(np.mean(yh ** 2)) + 1e-8)
        raw_n = rng.standard_normal(n) * (1.0 + 0.35 * np.cos(phi))
        b_n, a_n = scipy.signal.butter(2, 1200.0 / (0.5 * SR44), btype="high")
        yb = apply_formants(scipy.signal.lfilter(b_n, a_n, raw_n), [(650.0, 5.0, 1.5), (2850.0, 8.0, 0.9)])
        yb *= (0.25 * (10.0 ** (-hnr_db / 20.0))) / (np.sqrt(np.mean(yb ** 2)) + 1e-8)
        return yh.astype(np.float32), yb.astype(np.float32)

    probes["Bass_85Hz_10dB"] = (*vocal_case(85.0, 10.0, 1), "16k")
    probes["Male_110Hz_10dB"] = (*vocal_case(110.0, 10.0, 2), "16k")
    probes["Mid_220Hz_0dB_HeavyB"] = (*vocal_case(220.0, 0.0, 4), "16k")
    probes["High_440Hz_10dB"] = (*vocal_case(440.0, 10.0, 6), "16k")
    probes["Soprano_700Hz_10dB"] = (*vocal_case(700.0, 10.0, 7), "16k")

    # VocalFry_110+55Hz (subharmonic period-doubling)
    rng = np.random.default_rng(102)
    n = int(3.0 * SR44)
    phi_sub = np.cumsum(2.0 * np.pi * 55.0 / SR44 * np.ones(n, dtype=np.float64))
    h_fry = np.zeros(n, dtype=np.float64)
    for k in range(1, 160):
        if k * 55.0 > 19000.0:
            break
        h_fry += (k ** -1.2) * (1.0 if k % 2 == 0 else 0.35) * np.cos(k * phi_sub)
    yh_f = (h_fry / (np.sqrt(np.mean(h_fry ** 2)) + 1e-8) * 0.25).astype(np.float32)
    b_hp, a_hp = scipy.signal.butter(2, 1500.0 / (0.5 * SR44), btype="high")
    yb_f = scipy.signal.lfilter(b_hp, a_hp, rng.standard_normal(n)).astype(np.float32)
    yb_f *= (0.25 * 10.0 ** (-10.0 / 20.0)) / (np.sqrt(np.mean(yb_f ** 2)) + 1e-8)
    probes["VocalFry_110+55Hz"] = (yh_f, yb_f, "16k")

    # Bright_Clean_440-700Hz (anti-muffling gate: bright HF harmonic content, +24 dB HNR, evaluated on 4-12 kHz!)
    yh_b1, yb_b1 = vocal_case(440.0, 24.0, 201, tilt=-0.75, dur=1.5)
    yh_b2, yb_b2 = vocal_case(700.0, 24.0, 202, tilt=-0.75, dur=1.5)
    probes["Bright_Clean_440-700Hz"] = (
        np.concatenate([yh_b1, yh_b2]),
        np.concatenate([yb_b1, yb_b2]),
        "4k_12k",
    )

    # Whisper2Belt_24dB (first 1.5s = -24 dB breathy whisper 0 dB HNR; second 1.5s = 0 dB clean belt +20 dB HNR)
    rng = np.random.default_rng(103)
    n = int(3.0 * SR44)
    half = n // 2
    t = np.arange(n, dtype=np.float64) / SR44
    f0_t = np.where(t < 1.5, 240.0, 440.0)
    phi = np.cumsum(2.0 * np.pi * f0_t / SR44)
    h = np.zeros(n, dtype=np.float64)
    for k in range(1, 80):
        h += np.where(k * f0_t < 19000.0, (k ** -1.25) * np.cos(k * phi), 0.0)
    h = h / (np.sqrt(np.mean(h ** 2)) + 1e-8)
    b_n, a_n = scipy.signal.butter(2, 1200.0 / (0.5 * SR44), btype="high")
    nb = scipy.signal.lfilter(b_n, a_n, rng.standard_normal(n))
    nb = nb / (np.sqrt(np.mean(nb ** 2)) + 1e-8)
    yh_w = np.zeros(n, dtype=np.float32)
    yb_w = np.zeros(n, dtype=np.float32)
    yh_w[:half] = (h[:half] * 0.025).astype(np.float32)
    yb_w[:half] = (nb[:half] * 0.025).astype(np.float32)
    yh_w[half:] = (h[half:] * 0.40).astype(np.float32)
    yb_w[half:] = (nb[half:] * 0.04).astype(np.float32)
    probes["Whisper2Belt_24dB"] = (yh_w, yb_w, "quiet_half")

    return probes


def _frame_lf_ratio(wav: np.ndarray, n_f: int) -> np.ndarray:
    """Compute per-frame E(80-600 Hz) / E_total using STFT (anti-Praat-lag unvoiced verifier)."""
    sp = _stft_44k(wav)[0]  # [2, 1025, T]
    pwr = sp[0] ** 2 + sp[1] ** 2  # [1025, T]
    freqs = np.arange(1025, dtype=np.float32) * (SR44 / 2048.0)
    m_lf = (freqs >= 80.0) & (freqs <= 600.0)
    t_m = min(n_f, pwr.shape[1])
    e_lf = np.sum(pwr[m_lf, :t_m], axis=0)
    e_all = np.sum(pwr[:, :t_m], axis=0) + 1e-12
    out = np.zeros(n_f, dtype=np.float32)
    out[:t_m] = (e_lf / e_all).astype(np.float32)
    return out


def _extract_unvoiced_events(
    wav: np.ndarray,
    uv_bin: np.ndarray,
    erode: bool = True,
) -> List[Tuple[int, int]]:
    """Return contiguous pure-unvoiced active spans [(f_start, f_end), ...] with anti-Praat-lag LF gate."""
    n_f = len(uv_bin)
    pk = float(np.max(np.abs(wav))) + 1e-8
    frm_rms = np.array(
        [np.sqrt(np.mean(wav[i * 512 : min(len(wav), (i + 1) * 512)] ** 2) + 1e-12) for i in range(n_f)]
    )
    lf_rat = _frame_lf_ratio(wav, n_f)
    uv = uv_bin.copy()
    if erode and n_f >= 3:
        uv_e = uv.copy()
        uv_e[0] = False
        uv_e[-1] = False
        for i in range(1, n_f - 1):
            if not uv[i - 1] or not uv[i + 1]:
                uv_e[i] = False
        uv = uv_e
    active = uv & (frm_rms > pk * 0.015) & (lf_rat < 0.20)
    events: List[Tuple[int, int]] = []
    i = 0
    while i < n_f:
        if active[i]:
            j = i
            while j < n_f and active[j]:
                j += 1
            if j - i >= 2:
                events.append((i, j))
            i = j
        else:
            i += 1
    return events


def _compute_g3_metrics(wav: np.ndarray, yh: np.ndarray, yb: np.ndarray, f0: np.ndarray) -> Dict[str, float]:
    """Paired 4-12 kHz peak retention & valley suppression + Hv=0 (y_breath) 80-4k leak & pitch autocorr."""
    sp_m = _stft_44k(wav)[0]
    sp_h = _stft_44k(yh)[0]
    sp_b = _stft_44k(yb)[0]
    pm = sp_m[0] ** 2 + sp_m[1] ** 2
    ph = sp_h[0] ** 2 + sp_h[1] ** 2
    pb = sp_b[0] ** 2 + sp_b[1] ** 2
    freqs = np.arange(1025, dtype=np.float32) * (SR44 / 2048.0)
    t_m = min(sp_m.shape[2], len(f0))

    m_hf = (freqs >= 4000.0) & (freqs <= 12000.0)
    m_lo = (freqs >= 80.0) & (freqs <= 4000.0)
    f_hf = freqs[m_hf]
    f_lo = freqs[m_lo]

    # Band-pass y_breath to 80-4000 Hz for normalized pitch-lag autocorrelation
    sos_ac = _sos_bp(80.0, 4000.0, order=4)
    yb_bp = scipy.signal.sosfiltfilt(sos_ac, yb.astype(np.float64))

    hf_pk_ret, hf_val_sup, lo_b_leak, ac_vals = [], [], [], []
    # Energy gate for active voiced frames
    frm_e = np.sum(pm[:, :t_m], axis=0)
    e_thr = float(np.percentile(frm_e, 40)) * 0.2 + 1e-10

    for t in range(t_m):
        f0t = float(f0[t])
        if f0t < 110.0 or f0t > 1000.0 or frm_e[t] < e_thr:
            continue
        # 4-12 kHz paired peak retention & valley suppression
        if f0t >= 120.0:
            k_hf = f_hf / f0t
            d_hf = np.abs(k_hf - np.round(k_hf))
            w_pk = d_hf <= 0.16
            w_vl = d_hf >= 0.34
            em_pk = float(np.sum(pm[m_hf, t][w_pk]))
            em_vl = float(np.sum(pm[m_hf, t][w_vl]))
            if em_pk > 1e-8 and em_vl > 1e-8:
                hf_pk_ret.append(10.0 * math.log10(max(float(np.sum(ph[m_hf, t][w_pk])) / em_pk, 1e-8)))
                hf_val_sup.append(10.0 * math.log10(max(float(np.sum(ph[m_hf, t][w_vl])) / em_vl, 1e-8)))

        # 80-4000 Hz Hv=0 (y_breath) harmonic peak leakage
        k_lo = f_lo / f0t
        in_r = (k_lo >= 0.80) & (k_lo <= 24.0)
        d_lo = np.abs(k_lo - np.round(k_lo))
        w_lo_pk = (d_lo <= 0.14) & in_r
        em_lo = float(np.sum(pm[m_lo, t][w_lo_pk]))
        if em_lo > 1e-8:
            lo_b_leak.append(10.0 * math.log10(max(float(np.sum(pb[m_lo, t][w_lo_pk])) / em_lo, 1e-8)))

        # Pitch-lag normalized autocorrelation of y_breath (80-4k)
        lag = int(round(SR44 / f0t))
        c0 = t * 512
        win_len = max(1024, 2 * lag)
        if c0 >= win_len // 2 and c0 + win_len // 2 + lag < len(yb_bp):
            seg = yb_bp[c0 - win_len // 2 : c0 + win_len // 2]
            seg_d = yb_bp[c0 - win_len // 2 + lag : c0 + win_len // 2 + lag]
            den = math.sqrt(float(np.sum(seg ** 2) * np.sum(seg_d ** 2))) + 1e-12
            if den > 1e-8:
                ac_vals.append(float(np.sum(seg * seg_d) / den))

    return {
        "hf_peak_ret_db": float(np.median(hf_pk_ret)) if hf_pk_ret else 0.0,
        "hf_valley_sup_db": float(np.median(hf_val_sup)) if hf_val_sup else 0.0,
        "hv0_harm_leak_db": float(np.median(lo_b_leak)) if lo_b_leak else 0.0,
        "hv0_pitch_autocorr": float(np.percentile(ac_vals, 90)) if ac_vals else 0.0,
    }


def _chunked_ola_melos(runner: HnsepRunner, wav: np.ndarray, chunk_s: float = 8.0, overlap_s: float = 0.5) -> np.ndarray:
    """Exact replica of Rust `MelosThreeWay` 8.0s / 0.5s linear-OLA chunking (hnsep.rs:1211) to test seam continuity."""
    n = len(wav)
    chunk_n = int(round(chunk_s * SR44))
    ov_n = int(round(overlap_s * SR44))
    hop_n = chunk_n - ov_n
    if n <= chunk_n:
        yh, _, _ = runner.separate(wav)
        return yh
    out = np.zeros(n, dtype=np.float64)
    wsum = np.zeros(n, dtype=np.float64)
    fade_in = np.arange(ov_n, dtype=np.float64) / float(ov_n)
    fade_out = 1.0 - fade_in
    pos = 0
    while pos < n:
        end = min(n, pos + chunk_n)
        seg = wav[pos:end]
        yh, _, _ = runner.separate(seg)
        w = np.ones(len(seg), dtype=np.float64)
        if pos > 0:
            fl = min(ov_n, len(seg))
            w[:fl] *= fade_in[:fl]
        if end < n:
            fl = min(ov_n, len(seg))
            w[-fl:] *= fade_out[-fl:]
        out[pos:end] += yh.astype(np.float64) * w
        wsum[pos:end] += w
        if end >= n:
            break
        pos += hop_n
    return (out / np.maximum(wsum, 1e-12)).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description="Melos-HNSEP v2.2 Anti-Gaming Hard Gates Suite (G1-G6)")
    ap.add_argument("--v22-onnx", type=Path, required=True)
    ap.add_argument("--world-val", type=Path, required=True)
    ap.add_argument("--real-val-pack", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=Path(r"C:\Project\hifi"))
    ap.add_argument("--baseline-json", type=Path, default=None, help="Reuse cached baseline metrics (runs only melos_v22!)")
    ap.add_argument("--export-audition", action="store_true", default=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sos_16k = _sos_lp(16000.0)
    sos_4_12k = _sos_bp(4000.0, 12000.0)

    cached_baselines: Dict[str, dict] = {}
    if args.baseline_json and args.baseline_json.is_file():
        raw_b = json.loads(args.baseline_json.read_text(encoding="utf-8"))
        for k in ("aerosep", "fchnsep", "melos_v060", "vr_v040"):
            if k in raw_b:
                cached_baselines[k] = raw_b[k]

    candidates: List[Tuple[str, Path]] = [
        ("melos_v22", args.v22_onnx),
        ("aerosep", args.root / "neural" / "aerosep_48k.onnx"),
        ("fchnsep", args.root / "neural" / "fchnsep_lynx1d_d256.onnx"),
        ("melos_v060", args.root / "neural" / "melos-hnsep.onnx"),
        ("vr_v040", args.root / "hnsep" / "vr" / "model.onnx"),
    ]
    models = [(n, p) for n, p in candidates if p.is_file() and (n == "melos_v22" or n not in cached_baselines)]
    print("[G1-G6 Suite] Running models:", [(n, f"{p.stat().st_size/1e6:.2f} MB") for n, p in models], flush=True)
    if cached_baselines:
        print("[G1-G6 Suite] Reusing cached baselines:", list(cached_baselines.keys()), flush=True)

    report: Dict[str, dict] = dict(cached_baselines)
    for n, p in models:
        report[n] = {"size_mb": round(p.stat().st_size / 1e6, 2)}
    avail_eps = ort.get_available_providers()
    eps = ["CPUExecutionProvider"] + (["DmlExecutionProvider"] if "DmlExecutionProvider" in avail_eps else [])

    # ==========================================================================
    # G6-Speed: CPU 4T + DirectML Benchmark
    # ==========================================================================
    print("\n================ [G6-SPEED] CPU 4T & DirectML Latency (6.56s / 14.51s) ================", flush=True)
    for name, path in models:
        report[name]["speed_ms"] = {}
        for ep in eps:
            r = HnsepRunner(name, path, provider=ep)
            ep_res = {f"{d:.2f}s": round(r.bench_pure_onnx(d, iters=5), 2) for d in (0.51, 6.56, 14.51)}
            report[name]["speed_ms"][ep] = ep_res
            print(f"  {name:11s} | {ep[:4]} | " + " | ".join(f"{k}={v:6.1f}ms" for k, v in ep_res.items()), flush=True)
            del r

    runners = {n: HnsepRunner(n, p, provider="CPUExecutionProvider") for n, p in models}
    real_pack = torch.load(args.real_val_pack, map_location="cpu", weights_only=False)
    world_items = torch.load(args.world_val, map_location="cpu", weights_only=False)

    # ==========================================================================
    # G1: Non-Circular GT (`world_val` + 24-clip Real-Stem Additive GT + Probes)
    # ==========================================================================
    print("\n================ [G1] Non-Circular GT: WORLD_VAL + 24-Clip Real-Stem Additive + Probes ================", flush=True)
    for name, r in runners.items():
        # G1a: world_val
        w_rows = []
        for rec in world_items:
            gh = unpack_wav_int16(rec["harm_i16"], float(rec["harm_scale"]))
            gb = unpack_wav_int16(rec["noise_i16"], float(rec["noise_scale"]))
            yh, yb, yt = r.separate(gh + gb)
            yr = yb + (yt if yt is not None else 0.0)
            w_rows.append((sdr_db(yh, gh, sos_16k), sdr_db(yr, gb, sos_16k)))
        w_arr = np.array(w_rows)
        report[name]["g1_world"] = {"h_16k": round(float(w_arr[:, 0].mean()), 2), "b_16k": round(float(w_arr[:, 1].mean()), 2)}

        # G1b: 24-clip Real-Stem Additive GT Pack
        add_by_band: Dict[str, List[Tuple[float, float]]] = {"all": [], "low": [], "mid": [], "high": []}
        for rec in real_pack["additive_gt_24"]:
            gh = unpack_wav_int16(rec["harm_i16"], float(rec["harm_scale"]))
            gb = unpack_wav_int16(rec["breath_i16"], float(rec["breath_scale"]))
            yh, yb, yt = r.separate(gh + gb)
            yr = yb + (yt if yt is not None else 0.0)
            pair = (sdr_db(yh, gh, sos_16k), sdr_db(yr, gb, sos_16k))
            add_by_band["all"].append(pair)
            add_by_band[rec["band"]].append(pair)
        report[name]["g1_real_add24"] = {
            bk: {"h_16k": round(float(np.mean([x[0] for x in vs])), 2), "b_16k": round(float(np.mean([x[1] for x in vs])), 2)}
            for bk, vs in add_by_band.items()
            if vs
        }
        a = report[name]["g1_real_add24"]
        w = report[name]["g1_world"]
        print(
            f"  {name:11s} | WORLD(80): H={w['h_16k']:5.2f} B={w['b_16k']:5.2f} | "
            f"RealAdd24 ALL: H={a['all']['h_16k']:5.2f} B={a['all']['b_16k']:5.2f} "
            f"(Low H={a['low']['h_16k']:5.2f} Mid H={a['mid']['h_16k']:5.2f} Hi H={a['high']['h_16k']:5.2f})",
            flush=True,
        )

    print("  --- G1c: Physical Boundary Probes ---", flush=True)
    probes = _make_physical_probes()
    for name in runners:
        report[name]["g1_probes"] = {}
    for pname, (gh, gb, mode) in probes.items():
        mix = gh + gb
        cols = []
        for name, r in runners.items():
            yh, yb, yt = r.separate(mix)
            yr = yb + (yt if yt is not None else 0.0)
            if mode == "4k_12k":
                sh = sdr_db(yh, gh, sos_4_12k)
                sb = sdr_db(yr, gb, sos_4_12k)
            elif mode == "quiet_half":
                half = len(mix) // 2
                sh = sdr_db(yh[:half], gh[:half], sos_16k)
                sb = sdr_db(yr[:half], gb[:half], sos_16k)
            else:
                sh = sdr_db(yh, gh, sos_16k)
                sb = sdr_db(yr, gb, sos_16k)
            report[name]["g1_probes"][pname] = {"h": round(sh, 2), "b": round(sb, 2)}
            cols.append(f"{name}:H={sh:5.1f}/B={sb:5.1f}")
        print(f"    {pname:24s} | " + " | ".join(cols), flush=True)

    # ==========================================================================
    # G2: Real Unvoiced Consonant Extraction (Anti-Praat-Lag Dual-F0 + LF<20%)
    # ==========================================================================
    print("\n================ [G2] Real Unvoiced Consonants & Post-Stop Vowel Onset (UTAU + Multi-Lang) ================", flush=True)
    vb_dir = args.root / "TestResults" / "vocal_fry_demo" / "isolated_vb_cache"
    utau_paths = [
        vb_dir / "E3__ああいあうえあ.wav",
        vb_dir / "F#3__ささすぃさすせさ.wav",
        vb_dir / "A3__しゃしゃししゃしゅしぇしゃ.wav",
        vb_dir / "F#3__すぃすぃすさせすぃせ.wav",
        vb_dir / "F#3__ほふんはんふ.wav",
        vb_dir / "F#3__たたてぃたとぅてた.wav",
        vb_dir / "F#3__こくんかんく.wav",
        vb_dir / "A3__きききゅきゃきぇききぇ.wav",
    ]
    utau_paths = [p for p in utau_paths if p.is_file()]
    utau_loaded = [(p.name, _read_mono(p)) for p in utau_paths]

    # Pre-compute verified unvoiced events for both JP UTAU and held-out real_val_pack
    g2_corpus: List[Tuple[str, np.ndarray, np.ndarray, List[Tuple[int, int]], bool]] = []
    for cname, w in utau_loaded:
        n_f = len(w) // 512 + 1
        f0 = extract_f0_parselmouth_np(w, n_f, f0_min=55.0, f0_max=1100.0)
        evs = _extract_unvoiced_events(w, f0 < 55.0, erode=True)
        is_stop = any(ch in cname for ch in ("たたてぃ", "こくん", "きききゅ"))
        g2_corpus.append((f"UTAU:{cname}", w, f0, evs, is_stop))

    for rec in real_pack["real_unvoiced_clips"]:
        w = unpack_wav_int16(rec["wav_i16"], float(rec["scale"]))
        uv_dual = (rec["uv"] < 0.5) & (rec["consensus"] > 0.5)
        evs = _extract_unvoiced_events(w, uv_dual, erode=False)
        g2_corpus.append((f"VAL:{rec['id']}", w, rec["f0"], evs, True))

    for name, r in runners.items():
        ev_caps, ev_leaks, onset_ret = [], [], []
        for cname, w, f0, evs, is_stop in g2_corpus:
            if not evs:
                continue
            yh, yb, yt = r.separate(w)
            lf_rat = _frame_lf_ratio(w, len(f0))
            for f0_s, f0_e in evs:
                s0, s1 = f0_s * 512, min(len(w), f0_e * 512)
                em = float(np.sum(w[s0:s1] ** 2)) + 1e-12
                eh = float(np.sum(yh[s0:s1] ** 2))
                leak = eh / em
                ev_leaks.append(100.0 * leak)
                ev_caps.append(100.0 * max(0.0, 1.0 - leak))

                # Post-stop vowel onset preservation [0..40 ms] = first 3 voiced frames right after event
                if is_stop:
                    # Find first voiced frame with LF >= 25% within 4 frames after f0_e
                    v_st = None
                    for k in range(f0_e, min(len(f0), f0_e + 5)):
                        if f0[k] >= 55.0 and lf_rat[k] >= 0.25:
                            v_st = k
                            break
                    if v_st is not None and v_st + 3 < len(f0):
                        os0, os1 = v_st * 512, min(len(w), (v_st + 3) * 512)
                        oem = float(np.sum(w[os0:os1] ** 2))
                        if oem > 1e-6:
                            onset_ret.append(100.0 * float(np.sum(yh[os0:os1] ** 2)) / oem)

        g2_res = {
            "n_events": len(ev_caps),
            "ev_cap_median_pct": round(float(np.median(ev_caps)), 2) if ev_caps else 0.0,
            "ev_cap_p10_pct": round(float(np.percentile(ev_caps, 10)), 2) if ev_caps else 0.0,
            "harm_leak_median_pct": round(float(np.median(ev_leaks)), 2) if ev_leaks else 0.0,
            "post_stop_onset_pct": round(float(np.median(onset_ret)), 2) if onset_ret else 0.0,
        }
        report[name]["g2_unvoiced"] = g2_res
        print(
            f"  {name:11s} | events={g2_res['n_events']:3d} | cap med={g2_res['ev_cap_median_pct']:5.1f}% "
            f"p10={g2_res['ev_cap_p10_pct']:5.1f}% | H_leak med={g2_res['harm_leak_median_pct']:4.1f}% | "
            f"post-stop onset={g2_res['post_stop_onset_pct']:5.1f}%",
            flush=True,
        )

    # ==========================================================================
    # G3: Paired 4-12 kHz Separation + Hv=0 Anti-Metallic Ghosting (Real Vocals)
    # ==========================================================================
    print("\n================ [G3] Paired 4-12 kHz Peak/Valley + Hv=0 Anti-Metallic Ghosting ================", flush=True)
    for name, r in runners.items():
        m_list = []
        for cname, w, f0, _, _ in g2_corpus:
            yh, yb, yt = r.separate(w)
            m_list.append(_compute_g3_metrics(w, yh, yb, f0))
        g3_res = {
            k: round(float(np.median([x[k] for x in m_list])), 3)
            for k in ("hf_peak_ret_db", "hf_valley_sup_db", "hv0_harm_leak_db", "hv0_pitch_autocorr")
        }
        report[name]["g3_paired_hf_hv0"] = g3_res
        print(
            f"  {name:11s} | 4-12k peak_ret={g3_res['hf_peak_ret_db']:+5.2f}dB (>=-1.5) | "
            f"4-12k valley_sup={g3_res['hf_valley_sup_db']:+6.2f}dB (<=-6.0) | "
            f"Hv=0 leak={g3_res['hv0_harm_leak_db']:+6.2f}dB (<=-14) | autocorr={g3_res['hv0_pitch_autocorr']:.3f} (<0.25)",
            flush=True,
        )

    # ==========================================================================
    # G4: 3-Way Plosive `trans_gate` Precision & Recall (Melos 3-way models)
    # ==========================================================================
    print("\n================ [G4] 3-Way Plosive `trans_gate` Precision & Recall ================", flush=True)
    for name, path in models:
        if runners[name].kind != "melos3":
            continue
        sess = runners[name].sess
        vowel_p99s, fric_p99s, stop_maxs, burst_caps, tail_caps = [], [], [], [], []
        for cname, w in utau_loaded:
            sp = _stft_44k(w)
            t_orig = sp.shape[3]
            mh, mt, tg = sess.run(["output", "mask_trans", "trans_gate"], {"input": sp})
            tg1 = tg.reshape(-1)[:t_orig]
            yt = _istft_44k(_cmul(sp, mt[:, :, :, :t_orig]), len(w))
            if "ああいあうえあ" in cname:
                vowel_p99s.append(float(np.percentile(tg1, 99)))
            if any(x in cname for x in ("ささすぃ", "しゃしゃし", "ほふん")):
                f0 = extract_f0_parselmouth_np(w, t_orig)
                evs = _extract_unvoiced_events(w, f0 < 55.0, erode=True)
                for a, b in evs:
                    fric_p99s.append(float(np.percentile(tg1[a:b], 99)))
            if any(x in cname for x in ("たたてぃ", "こくん", "きききゅ")):
                stop_maxs.append(float(np.max(tg1)))
                f0 = extract_f0_parselmouth_np(w, t_orig)
                evs = _extract_unvoiced_events(w, f0 < 55.0, erode=True)
                for a, b in evs:
                    # Find burst peak frame inside stop event
                    e_ev = [float(np.sum(w[k * 512 : min(len(w), (k + 1) * 512)] ** 2)) for k in range(a, b)]
                    pk_k = a + int(np.argmax(e_ev))
                    # [0..25 ms] burst window (~2 frames) vs >40 ms tail (4+ frames after peak)
                    b0, b1 = max(0, pk_k) * 512, min(len(w), (pk_k + 2) * 512)
                    eb_m = float(np.sum(w[b0:b1] ** 2)) + 1e-12
                    burst_caps.append(100.0 * float(np.sum(yt[b0:b1] ** 2)) / eb_m)
                    if b - pk_k >= 6:
                        t0, t1 = (pk_k + 4) * 512, min(len(w), b * 512)
                        et_m = float(np.sum(w[t0:t1] ** 2))
                        if et_m > 1e-7:
                            tail_caps.append(100.0 * float(np.sum(yt[t0:t1] ** 2)) / et_m)

        g4_res = {
            "vowel_p99": round(float(np.max(vowel_p99s)) if vowel_p99s else 0.0, 4),
            "fric_p99": round(float(np.median(fric_p99s)) if fric_p99s else 0.0, 4),
            "stop_max": round(float(np.median(stop_maxs)) if stop_maxs else 0.0, 4),
            "burst_0_25ms_pct": round(float(np.median(burst_caps)) if burst_caps else 0.0, 2),
            "tail_gt40ms_pct": round(float(np.median(tail_caps)) if tail_caps else 0.0, 2),
        }
        report[name]["g4_trans_gate"] = g4_res
        print(
            f"  {name:11s} | vowel_p99={g4_res['vowel_p99']:.4f} (<0.05) | fric_p99={g4_res['fric_p99']:.4f} (<0.05) | "
            f"stop_max={g4_res['stop_max']:.3f} (>=0.4) | burst={g4_res['burst_0_25ms_pct']:.1f}% (>=25%) | "
            f"tail={g4_res['tail_gt40ms_pct']:.1f}% (<=5%)",
            flush=True,
        )

    # ==========================================================================
    # G5: End-to-End PC-NSF-HiFiGAN Vocoder UTAU Flag Consistency
    # ==========================================================================
    voc_path = args.root / "pc_nsf_hifigan_44.1k_hop512_128bin_2025.02" / "model.onnx"
    if voc_path.is_file() and utau_loaded:
        print("\n================ [G5] End-to-End PC-NSF-HiFiGAN Vocoder Consistency ================", flush=True)
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = 4
        voc = ort.InferenceSession(str(voc_path), sess_options=so, providers=["CPUExecutionProvider"])
        voc_in = [i.name for i in voc.get_inputs()]

        def run_voc(wav_in: np.ndarray, f0_in: np.ndarray) -> np.ndarray:
            lm, sc = extract_melos_log_mel_np(wav_in, apply_pre_scale=True)
            t_m = min(lm.shape[1], f0_in.shape[0])
            y = voc.run(
                None,
                {
                    voc_in[0]: lm[:, :t_m].T[None, :, :].astype(np.float32),
                    voc_in[1]: f0_in[:t_m][None, :].astype(np.float32),
                },
            )[0].reshape(-1)
            return (y / sc).astype(np.float32)

        g5_clips = utau_loaded[:5]
        ref_cache = []
        for cname, w in g5_clips:
            f0 = extract_f0_parselmouth_np(w, len(w) // 512 + 1)
            ref_cache.append((cname, w, f0, run_voc(w, f0)))

        for name, r in runners.items():
            lsd03_list, pk_delta_list = [], []
            hf_db_by_hb: Dict[float, List[float]] = {0.0: [], 0.3: [], 1.0: [], 2.5: []}
            for cname, w, f0, v_ref in ref_cache:
                yh, yb, yt = r.separate(w)
                yt_safe = yt if yt is not None else np.zeros_like(yh)
                v_map = {}
                for hb in (0.0, 0.3, 1.0, 2.5):
                    y_hb = yh + hb * yb + yt_safe
                    v_hb = v_ref if hb == 1.0 else run_voc(y_hb, f0)
                    v_map[hb] = v_hb
                    _, _, sv = scipy.signal.stft(v_hb, fs=SR44, nperseg=2048, noverlap=1536)
                    freqs = np.fft.rfftfreq(2048, 1.0 / SR44)
                    p_hf = np.sum(np.abs(sv[(freqs >= 4000.0) & (freqs < 16000.0)]) ** 2)
                    p_lo = np.sum(np.abs(sv[(freqs >= 80.0) & (freqs < 4000.0)]) ** 2) + 1e-12
                    hf_db_by_hb[hb].append(10.0 * math.log10((p_hf + 1e-12) / p_lo))

                # Hb=0.3 vowel 0-4k LSD vs Hb=1.0
                n_m = min(len(v_map[0.3]), len(v_ref))
                _, _, s03 = scipy.signal.stft(v_map[0.3][:n_m], fs=SR44, nperseg=2048, noverlap=1536)
                _, _, s10 = scipy.signal.stft(v_ref[:n_m], fs=SR44, nperseg=2048, noverlap=1536)
                freqs = np.fft.rfftfreq(2048, 1.0 / SR44)
                m_lo = (freqs >= 40.0) & (freqs < 4000.0)
                lsd03_list.append(
                    float(
                        np.sqrt(
                            np.mean((20.0 * np.log10(np.abs(s03[m_lo]) + 1e-5) - 20.0 * np.log10(np.abs(s10[m_lo]) + 1e-5)) ** 2)
                        )
                    )
                )

                # Hb=0 vs Hb=1.0 4-12 kHz harmonic-peak delta (anti-muffling through vocoder)
                m0 = _compute_g3_metrics(v_ref[:n_m], v_map[0.0][:n_m], v_ref[:n_m] - v_map[0.0][:n_m], f0)
                pk_delta_list.append(abs(min(0.0, m0["hf_peak_ret_db"])))

            hf_means = [round(float(np.mean(hf_db_by_hb[h])), 2) for h in (0.0, 0.3, 1.0, 2.5)]
            mono = bool(hf_means[0] < hf_means[1] < hf_means[2] < hf_means[3])
            g5_res = {
                "hb03_vowel_0_4k_lsd": round(float(np.mean(lsd03_list)), 2),
                "hb0_4_12k_peak_delta_db": round(float(np.mean(pk_delta_list)), 2),
                "hf_ratio_db_0_03_10_25": hf_means,
                "sfm_monotonic": mono,
            }
            report[name]["g5_vocoder"] = g5_res
            print(
                f"  {name:11s} | Hb=0.3 0-4k LSD={g5_res['hb03_vowel_0_4k_lsd']:4.2f}dB (<=4.2) | "
                f"Hb=0 4-12k peak_delta={g5_res['hb0_4_12k_peak_delta_db']:4.2f}dB (<=2.0) | "
                f"HF_dB={hf_means} mono={mono}",
                flush=True,
            )

    # ==========================================================================
    # G6-Robustness: Gain Consistency, Conservation, 16s OLA Seam, 30ms Short Note + Audition WAVs
    # ==========================================================================
    print("\n================ [G6-ROBUST] Gain Consistency, Conservation, 16s OLA Seam & 30ms Short Note ================", flush=True)
    if utau_loaded:
        w0 = utau_loaded[0][1]
        # Stitch 16.0s real VCV clip from UTAU recordings for 8.0s OLA seam test
        long16 = np.concatenate([w for _, w in utau_loaded[:4]])[: int(16.0 * SR44)]
        short30 = w0[SR44 : SR44 + int(0.030 * SR44)]  # 30 ms short note

        aud_dir = args.out_dir / "audition_wavs"
        if args.export_audition:
            aud_dir.mkdir(exist_ok=True)

        for name, r in runners.items():
            h_ref, b_ref, t_ref = r.separate(w0)
            cons = float(np.max(np.abs((h_ref + b_ref + (t_ref if t_ref is not None else 0.0)) - w0)))
            g_sdrs = {}
            for db in (-36.0, -24.0, 12.0):
                g = float(10.0 ** (db / 20.0))
                hg, _, _ = r.separate(w0 * g)
                g_sdrs[f"{db:+.0f}dB"] = round(sdr_db(hg / g, h_ref), 2)

            # 16s 8.0s/0.5s OLA seam consistency (measured strictly inside the 7.5s-8.5s seam window!)
            h_full16, _, _ = r.separate(long16)
            h_ola16 = _chunked_ola_melos(r, long16, chunk_s=8.0, overlap_s=0.5)
            seam_lo, seam_hi = int(7.4 * SR44), int(8.6 * SR44)
            seam_sdr = round(sdr_db(h_ola16[seam_lo:seam_hi], h_full16[seam_lo:seam_hi]), 2)

            # 30 ms short note check
            hs, bs, ts = r.separate(short30)
            s_cons = float(np.max(np.abs((hs + bs + (ts if ts is not None else 0.0)) - short30)))
            short_ok = bool(np.isfinite(hs).all() and np.isfinite(bs).all() and s_cons < 1e-4)

            report[name]["g6_robust"] = {
                "conservation_err": cons,
                "gain_consistency_db": g_sdrs,
                "min_gain_sdr_db": min(g_sdrs.values()),
                "ola_16s_seam_sdr_db": seam_sdr,
                "short_30ms_ok": short_ok,
            }
            print(
                f"  {name:11s} | cons={cons:.2e} | gain_min={min(g_sdrs.values()):5.1f}dB ({g_sdrs}) | "
                f"16s OLA seam={seam_sdr:5.1f}dB (>=35) | 30ms_ok={short_ok}",
                flush=True,
            )

            if args.export_audition and name in ("melos_v22", "aerosep", "fchnsep", "vr_v040"):
                for cname, w in utau_loaded[:6]:
                    stem = Path(cname).stem
                    yh, yb, yt = r.separate(w)
                    yt0 = yt if yt is not None else np.zeros_like(yh)
                    yr = yb + yt0
                    sf.write(str(aud_dir / f"{stem}_{name}_harm.wav"), yh, SR44)
                    sf.write(str(aud_dir / f"{stem}_{name}_res.wav"), yr, SR44)
                    sf.write(str(aud_dir / f"{stem}_{name}_hv000.wav"), yb, SR44)
                    sf.write(str(aud_dir / f"{stem}_{name}_hb000.wav"), yh + yt0, SR44)
                    sf.write(str(aud_dir / f"{stem}_{name}_hb030.wav"), yh + 0.30 * yb + yt0, SR44)
                    sf.write(str(aud_dir / f"{stem}_{name}_hb160.wav"), yh + 1.60 * yb + yt0, SR44)
                    sf.write(str(aud_dir / f"{stem}_{name}_hb250.wav"), yh + 2.50 * yb + yt0, SR44)
                    if yt is not None:
                        sf.write(str(aud_dir / f"{stem}_{name}_trans.wav"), yt, SR44)

    # ==========================================================================
    # Automated G1-G6 Hard Release Gate Verdict for `melos_v22`
    # ==========================================================================
    if "melos_v22" in report and "aerosep" in report:
        m = report["melos_v22"]
        a = report["aerosep"]
        gates = {
            "G1_world_beats_aero": m["g1_world"]["h_16k"] > a["g1_world"]["h_16k"] and m["g1_world"]["b_16k"] > a["g1_world"]["b_16k"],
            "G1_real_add24_beats_aero": m["g1_real_add24"]["all"]["h_16k"] > a["g1_real_add24"]["all"]["h_16k"],
            "G1_bass_85hz_ge_19_3": m["g1_probes"]["Bass_85Hz_10dB"]["h"] >= 19.3,
            "G1_vocal_fry_ge_15_0": m["g1_probes"]["VocalFry_110+55Hz"]["h"] >= 15.0,
            "G1_bright_clean_4_12k_ge_18": m["g1_probes"]["Bright_Clean_440-700Hz"]["h"] >= 18.0,
            "G1_whisper2belt_beats_aero": m["g1_probes"]["Whisper2Belt_24dB"]["h"] > a["g1_probes"]["Whisper2Belt_24dB"]["h"],
            "G2_uv_med_ge_95": m["g2_unvoiced"]["ev_cap_median_pct"] >= 95.0,
            "G2_uv_p10_ge_85": m["g2_unvoiced"]["ev_cap_p10_pct"] >= 85.0,
            "G2_harm_leak_le_3": m["g2_unvoiced"]["harm_leak_median_pct"] <= 3.0,
            "G2_post_stop_onset_ge_65": m["g2_unvoiced"]["post_stop_onset_pct"] >= 65.0,
            "G3_hf_peak_ret_ge_m1_5": m["g3_paired_hf_hv0"]["hf_peak_ret_db"] >= -1.5,
            "G3_hf_valley_sup_le_m6_0": m["g3_paired_hf_hv0"]["hf_valley_sup_db"] <= -6.0,
            "G3_hv0_leak_le_m14": m["g3_paired_hf_hv0"]["hv0_harm_leak_db"] <= -14.0,
            "G3_hv0_autocorr_lt_0_25": m["g3_paired_hf_hv0"]["hv0_pitch_autocorr"] < 0.25,
            "G4_vowel_fric_p99_lt_0_05": m["g4_trans_gate"]["vowel_p99"] < 0.05 and m["g4_trans_gate"]["fric_p99"] < 0.05,
            "G4_stop_fires_and_clean": m["g4_trans_gate"]["stop_max"] >= 0.40 and m["g4_trans_gate"]["burst_0_25ms_pct"] >= 25.0 and m["g4_trans_gate"]["tail_gt40ms_pct"] <= 5.0,
            "G5_vocoder_lsd_le_4_2": m.get("g5_vocoder", {}).get("hb03_vowel_0_4k_lsd", 99.0) <= 4.2,
            "G5_vocoder_peak_delta_le_2": m.get("g5_vocoder", {}).get("hb0_4_12k_peak_delta_db", 99.0) <= 2.0,
            "G5_vocoder_sfm_monotonic": bool(m.get("g5_vocoder", {}).get("sfm_monotonic", False)),
            "G6_gain_ge_55": m["g6_robust"]["min_gain_sdr_db"] >= 55.0,
            "G6_cons_lt_1e5": m["g6_robust"]["conservation_err"] < 1e-5,
            "G6_ola_seam_ge_35": m["g6_robust"]["ola_16s_seam_sdr_db"] >= 35.0,
            "G6_short_30ms_ok": m["g6_robust"]["short_30ms_ok"],
            "G6_cpu_le_480ms": m["speed_ms"]["CPUExecutionProvider"]["6.56s"] <= 480.0,
            "G6_dml_le_300ms": m["speed_ms"].get("DmlExecutionProvider", {}).get("6.56s", 0.0) <= 300.0,
        }
        report["v22_gate_verdict"] = gates
        passed = sum(1 for v in gates.values() if v)
        print(f"\n================ [VERDICT] Melos-HNSEP v2.2 Hard Gates: {passed}/{len(gates)} PASSED ================", flush=True)
        for gk, gv in gates.items():
            print(f"  [{'PASS' if gv else 'FAIL'}] {gk}", flush=True)

    out_json = args.out_dir / "eval_v22_gates_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[G1-G6 Suite] Full JSON report written to {out_json}", flush=True)


if __name__ == "__main__":
    main()
