"""Stage 0: 100% Apache-2.0 Physics-Based Corpus Builder for Route A (`MelosHnsepTransientNet`).

ZERO loading, calling, or distillation from unlicensed `hnsep_240512` weights.
Builds four leak-free (MD5 song-slot split) training/validation banks directly from raw
studio singing WAVs (`GTSinger` 9 languages + `OpenCPOP` + `VocalSet11` + `hfa_subharmonic`):

1. Harmonic Bank (`B_H`, `harm_*.pt`):
   - Pitch-synchronous Weighted Sinusoidal Modeling Synthesis (SMS, hop=256 / 5.8ms,
     Blackman 1024-sample COLA window) with inter-harmonic valley Wiener gating so
     harmonic stems carry <-60 dB inter-harmonic noise floor.
   - Paired with analytical Fant-LF physiological glottal pulse synthesis (`synthesize_fant_lf_harmonic_np`)
     for infinite pitch/formant diversity during Stage 1 training.

2. Breath & Sustained Fricative Bank (`B_B`, `breath_*.pt`):
   - Authentic `<AP>`/`AP` studio breath intakes across GTSinger & OpenCPOP;
   - `Breathy_Group` voiced SMS residuals (`y - y_harm_sms`) and sustained fricatives
     (`/h, f, s, sh, x, ʃ, ɕ, .../`), despiked via 1.45 ms HPSS steady mask so impulsive
     lip-smacks/stops do not leak into breath targets.

3. Crisp Plosive / Affricate Transient Bank (`B_T`, `trans_*.pt`):
   - Phoneme-anchored stop-burst windows (`-12 ms .. +48 ms` around 9-language Pinyin /
     ARPAbet / IPA plosives & affricates) isolated via short-window (`n_fft=256, hop=64`,
     `1.45 ms`) Fitzgerald 2D Harmonic-Percussive Separation (HPSS) with crest-factor gating.

4. Untouched Real Recording Bank (`B_real`, `real_train_*.pt` & `real_val.pt`):
   - Full untouched studio singing clips (`<= 4.0 s`) with Praat F0 `[T]` and phoneme-derived
     `plosive_mask [T]` / `vowel_mask [T]` for Stage 1 real-domain physical consistency and
     frozen `PC-NSF-HiFiGAN` `Hb`-sweep supervision.

Runs 100% on CPU (0 GPU VRAM; does NOT require pausing `strata.service`), storing compact
int16-scaled `.pt` shards (~6-8 GB total, well inside `/home`'s free disk budget).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import json
import math
import os
import random
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.fft
import scipy.ndimage
import scipy.signal
import scipy.signal.windows

from melos_neural.dsp_compat import MELOS_HOP_SIZE, MELOS_SR, extract_f0_parselmouth_np
from melos_neural.preprocess import (
    collect_all_tasks,
    is_val_slot,
    load_mono_44k,
    utterance_song_slot,
)

# 9-language Pinyin / ARPAbet / IPA phoneme taxonomy (verified against GTSinger + OpenCPOP)
_PLOSIVE_AFFRICATE_BASE = frozenset(
    {
        # Pinyin & OpenCPOP initials
        "b", "p", "d", "t", "g", "k", "j", "q", "z", "c", "zh", "ch",
        # English ARPAbet (uppercased)
        "P", "B", "T", "D", "K", "G", "CH", "JH",
        # IPA stops & affricates (FR/DE/IT/JA/KO/RU/ES)
        "ɡ", "ɟ", "ɢ", "ʔ", "ts", "dz", "tʃ", "dʒ", "tɕ", "dʑ", "tʂ", "dʐ", "pf", "bv", "kx",
    }
)

_FRICATIVE_BASE = frozenset(
    {
        # Pinyin
        "f", "h", "x", "s", "sh",
        # English ARPAbet
        "F", "V", "TH", "DH", "S", "Z", "SH", "ZH", "HH",
        # IPA fricatives
        "v", "ɦ", "ʃ", "ʒ", "ɕ", "ʑ", "ç", "χ", "ʁ", "θ", "ð", "ɸ", "β", "ʐ", "ʂ",
    }
)

_BREATH_TAGS = frozenset({"<AP>", "AP", "ap", "<ap>"})
_SILENCE_TAGS = frozenset({"<SP>", "SP", "sp", "<sp>", "sil", "pau", "SIL", "PAU"})

_IPA_DIACRITICS = frozenset("ː̪ʰʲ͈̚ʼ̟̠̝̞̤̰̩̯ʷˠˤ͜͡'")

# SMS & HPSS DSP constants
SMS_HOP = 256
SMS_WIN = 1024
_SMS_BLACKMAN = scipy.signal.windows.blackman(SMS_WIN, sym=False).astype(np.float32)
_SMS_BLACKMAN_SQ = (_SMS_BLACKMAN * _SMS_BLACKMAN).astype(np.float32)
_SMS_OFFSETS = (np.arange(SMS_WIN, dtype=np.float32) - (SMS_WIN * 0.5))

HPSS_N_FFT = 256
HPSS_HOP = 64
_HPSS_HANN = scipy.signal.windows.hann(HPSS_N_FFT, sym=False).astype(np.float32)
_HPSS_FREQS = np.fft.rfftfreq(HPSS_N_FFT, d=1.0 / float(MELOS_SR)).astype(np.float32)
_HPSS_HP_WEIGHT = (1.0 / (1.0 + np.exp(-(_HPSS_FREQS - 160.0) / 35.0))).astype(np.float32)[:, np.newaxis]


def normalize_phoneme_symbol(ph: str) -> str:
    """Strip IPA length/aspiration/dental diacritics and ARPAbet stress digits."""
    s = ph.strip()
    if s in _BREATH_TAGS or s in _SILENCE_TAGS:
        return s
    # Remove combining Unicode marks (Mn) and explicit IPA modifier letters
    s = unicodedata.normalize("NFD", s)
    chars = []
    for ch in s:
        if unicodedata.category(ch) == "Mn":
            continue
        if ch in _IPA_DIACRITICS:
            continue
        if ch.isdigit():
            continue
        chars.append(ch)
    return "".join(chars)


def classify_phoneme(ph: str) -> str:
    """Classify a phoneme token into `breath`, `silence`, `plosive`, `fricative`, or `voiced`."""
    raw = ph.strip()
    if raw in _BREATH_TAGS:
        return "breath"
    if raw in _SILENCE_TAGS or not raw:
        return "silence"
    norm = normalize_phoneme_symbol(raw)
    if norm in _PLOSIVE_AFFRICATE_BASE or norm.lower() in _PLOSIVE_AFFRICATE_BASE:
        return "plosive"
    if norm in _FRICATIVE_BASE or norm.lower() in _FRICATIVE_BASE:
        return "fricative"
    # Multi-character affricate prefixes (e.g., "tʃ", "tɕ", "ts", "pf")
    for pref in ("tʃ", "dʒ", "tɕ", "dʑ", "ts", "dz", "pf", "ch", "zh"):
        if norm.lower().startswith(pref):
            return "plosive"
    return "voiced"


def pack_wav_int16(wav: np.ndarray) -> Tuple[np.ndarray, float]:
    """Pack float32 waveform into peak-normalized int16 + float32 scale (96 dB range, 2x compact)."""
    y = np.asarray(wav, dtype=np.float32)
    peak = float(np.max(np.abs(y))) if y.size > 0 else 0.0
    if peak < 1e-8:
        return np.zeros(y.shape, dtype=np.int16), 0.0
    q = np.clip(np.round((y / peak) * 32767.0), -32767, 32767).astype(np.int16)
    return q, peak


def unpack_wav_int16(q: np.ndarray, scale: float) -> np.ndarray:
    """Unpack int16 + peak scale back to float32 waveform."""
    if scale <= 0.0 or q.size == 0:
        return np.zeros(q.shape, dtype=np.float32)
    return (q.astype(np.float32) * (float(scale) / 32767.0)).astype(np.float32, copy=False)


def extract_hpss_transient_np(
    wav: np.ndarray,
    kernel_t: int = 17,
    kernel_f: int = 17,
    power: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """1.45 ms (`n_fft=256, hop=64`) Fitzgerald 2D HPSS splitting broadband percussive bursts from steady audio.

    Returns `(y_trans, y_steady)` with exact conservation `y_trans + y_steady == wav`.
    """
    y = np.asarray(wav, dtype=np.float32)
    orig_len = y.shape[0]
    if orig_len < HPSS_N_FFT:
        return np.zeros_like(y), y.copy()

    pad_c = HPSS_N_FFT // 2
    y_pad = np.pad(y, (pad_c, pad_c), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(y_pad, HPSS_N_FFT)[::HPSS_HOP, :]
    spec = scipy.fft.rfft(frames * _HPSS_HANN, n=HPSS_N_FFT, axis=-1).T  # [129, T]
    mag = np.abs(spec).astype(np.float32)

    kt = min(kernel_t, mag.shape[1] if mag.shape[1] % 2 == 1 else max(1, mag.shape[1] - 1))
    kf = min(kernel_f, mag.shape[0] if mag.shape[0] % 2 == 1 else max(1, mag.shape[0] - 1))
    mag_steady = scipy.ndimage.median_filter(mag, size=(1, max(3, kt)), mode="nearest")
    mag_perc = scipy.ndimage.median_filter(mag, size=(max(3, kf), 1), mode="nearest")

    p_pow = np.power(mag_perc, power)
    s_pow = np.power(mag_steady, power)
    w_trans = (p_pow / (p_pow + s_pow + 1e-12)) * _HPSS_HP_WEIGHT
    spec_trans = spec * w_trans

    # Overlap-add ISTFT
    n_frames = spec_trans.shape[1]
    out_len = (n_frames - 1) * HPSS_HOP + HPSS_N_FFT
    out = np.zeros(out_len, dtype=np.float32)
    win_sum = np.zeros(out_len, dtype=np.float32)
    win_sq = _HPSS_HANN * _HPSS_HANN
    time_frames = scipy.fft.irfft(spec_trans.T, n=HPSS_N_FFT, axis=-1).astype(np.float32)
    for t in range(n_frames):
        st = t * HPSS_HOP
        out[st : st + HPSS_N_FFT] += time_frames[t] * _HPSS_HANN
        win_sum[st : st + HPSS_N_FFT] += win_sq

    y_trans_full = out / np.maximum(win_sum, 1e-11)
    y_trans = y_trans_full[pad_c : pad_c + orig_len].astype(np.float32, copy=False)
    if y_trans.shape[0] < orig_len:
        y_trans = np.pad(y_trans, (0, orig_len - y_trans.shape[0]))
    y_steady = (y - y_trans).astype(np.float32, copy=False)
    return y_trans, y_steady


def extract_sms_harmonic_np(
    wav: np.ndarray,
    f0_512: np.ndarray,
    sr: int = MELOS_SR,
    max_harm_hz: float = 15500.0,
    max_harmonics: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pitch-synchronous Weighted Sinusoidal Modeling Synthesis (SMS) with valley Wiener gating.

    Projects each voiced 1024-sample Blackman frame onto exact harmonics `k * f0` AND inter-harmonic
    valleys `(k + 0.5) * f0`, gating high harmonics whose SNR over adjacent valleys is low so
    `y_harm` stays strictly free of breath noise while `y_res = wav - y_harm` retains all genuine air.
    """
    y = np.asarray(wav, dtype=np.float32)
    orig_len = y.shape[0]
    if orig_len < SMS_WIN or f0_512.size == 0:
        return np.zeros_like(y), y.copy()

    pad_c = SMS_WIN // 2
    y_pad = np.pad(y, (pad_c, pad_c), mode="reflect")
    n_sms_frames = (y_pad.shape[0] - SMS_WIN) // SMS_HOP + 1
    out_len = (n_sms_frames - 1) * SMS_HOP + SMS_WIN
    out = np.zeros(out_len, dtype=np.float32)
    win_sum = np.zeros(out_len, dtype=np.float32)

    # Map hop=256 centers to hop=512 Praat F0 timeline (voicing-safe nearest/linear)
    n_f0 = f0_512.shape[0]
    w_sum_norm = 2.0 / float(np.sum(_SMS_BLACKMAN))
    two_pi_over_sr = float(2.0 * math.pi / float(sr))

    for t in range(n_sms_frames):
        st = t * SMS_HOP
        win_sum[st : st + SMS_WIN] += _SMS_BLACKMAN_SQ

        center_sample = float(st)  # because y_pad is shifted by +pad_c = SMS_WIN/2
        f0_pos = center_sample / float(MELOS_HOP_SIZE) - 0.5
        i0 = max(0, min(n_f0 - 1, int(math.floor(f0_pos))))
        i1 = max(0, min(n_f0 - 1, i0 + 1))
        frac = max(0.0, min(1.0, f0_pos - i0))
        v0, v1 = float(f0_512[i0]), float(f0_512[i1])
        if v0 >= 60.0 and v1 >= 60.0:
            f0_t = v0 * (1.0 - frac) + v1 * frac
        elif frac < 0.5 and v0 >= 60.0:
            f0_t = v0
        elif frac >= 0.5 and v1 >= 60.0:
            f0_t = v1
        else:
            continue

        n_k = min(max_harmonics, int(max_harm_hz / f0_t))
        if n_k < 1:
            continue

        frame = y_pad[st : st + SMS_WIN]
        w_frame = frame * _SMS_BLACKMAN

        # Vectorized harmonic & inter-harmonic valley basis: [SMS_WIN, n_k]
        base_phase = (two_pi_over_sr * f0_t) * _SMS_OFFSETS  # [SMS_WIN]
        k_vec = np.arange(1, n_k + 1, dtype=np.float32)
        ph_h = base_phase[:, np.newaxis] * k_vec[np.newaxis, :]
        ph_v = base_phase[:, np.newaxis] * (k_vec[np.newaxis, :] + 0.5)

        cos_h = np.cos(ph_h)
        sin_h = np.sin(ph_h)
        re_h = (w_frame @ cos_h) * w_sum_norm
        im_h = -(w_frame @ sin_h) * w_sum_norm

        re_v = (w_frame @ np.cos(ph_v)) * w_sum_norm
        im_v = -(w_frame @ np.sin(ph_v)) * w_sum_norm

        pow_h = re_h * re_h + im_h * im_h
        pow_v = re_v * re_v + im_v * im_v
        # Average neighboring valleys (k-0.5, k+0.5) for robust noise floor estimate
        valley_floor = pow_v.copy()
        if n_k > 1:
            valley_floor[1:] = 0.5 * (pow_v[:-1] + pow_v[1:])
        snr = pow_h / (valley_floor + 1e-11)

        # Preserve low fundamental/formant harmonics cleanly; strictly gate noisy upper partials
        thresh = np.where(k_vec <= 4.0, 0.75, 1.85).astype(np.float32)
        wiener = np.clip(1.0 - thresh / (snr + 1e-8), 0.0, 1.0)
        # Smooth high-frequency rolloff above 12 kHz where sinusoidal coherence drops
        harm_hz = k_vec * f0_t
        hf_roll = (1.0 / (1.0 + np.exp((harm_hz - 12500.0) / 900.0))).astype(np.float32)
        gain = wiener * hf_roll

        re_g = re_h * gain
        im_g = im_h * gain
        y_h_frame = (cos_h @ re_g) - (sin_h @ im_g)
        out[st : st + SMS_WIN] += y_h_frame * _SMS_BLACKMAN

    y_harm_full = out / np.maximum(win_sum, 1e-11)
    y_harm = y_harm_full[pad_c : pad_c + orig_len].astype(np.float32, copy=False)
    if y_harm.shape[0] < orig_len:
        y_harm = np.pad(y_harm, (0, orig_len - y_harm.shape[0]))
    y_res = (y - y_harm).astype(np.float32, copy=False)
    return y_harm, y_res


def synthesize_fant_lf_harmonic_np(
    n_samples: int,
    rng: np.random.Generator,
    sr: int = MELOS_SR,
) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesize a mathematically zero-noise Fant-LF-inspired glottal harmonic vocal waveform + F0.

    Produces rich, realistic singing harmonic series (`1..K` partials with vibrato, pitch slide,
    spectral tilt, and 4 physiological vocal-tract formant resonators) with `-inf dB` noise floor.
    """
    n_frames = n_samples // MELOS_HOP_SIZE + 1
    t_sec = np.arange(n_samples, dtype=np.float64) / float(sr)

    # Random vocal range (bass ~95 Hz to soprano ~720 Hz) + natural slide & vibrato
    base_f0 = float(np.exp(rng.uniform(math.log(95.0), math.log(680.0))))
    slide_semi = float(rng.uniform(-4.0, 4.0))
    vib_rate = float(rng.uniform(4.5, 6.8))
    vib_depth = float(rng.uniform(0.0, 0.45)) if rng.random() < 0.7 else 0.0
    vib_phase = float(rng.uniform(0.0, 2.0 * math.pi))

    norm_t = t_sec / max(t_sec[-1], 1e-6)
    semi_curve = slide_semi * (0.5 - 0.5 * np.cos(math.pi * norm_t)) + vib_depth * np.sin(
        2.0 * math.pi * vib_rate * t_sec + vib_phase
    )
    f0_inst = np.clip(base_f0 * np.power(2.0, semi_curve / 12.0), 65.0, 1050.0)
    inst_phase = 2.0 * math.pi * np.cumsum(f0_inst) / float(sr)

    # Fant-LF-like open-quotient spectral rolloff (p_tilt in [1.1, 2.3])
    tilt = float(rng.uniform(1.15, 2.25))
    oq_mod = float(rng.uniform(0.35, 0.75))
    max_k = min(56, int(13000.0 / float(np.max(f0_inst))))
    y = np.zeros(n_samples, dtype=np.float64)
    for k in range(1, max(2, max_k + 1)):
        # Spectral envelope with open-quotient notch modulation + random minimum-like phase
        amp = (1.0 / (k ** tilt)) * (0.75 + 0.25 * math.cos(math.pi * k * oq_mod))
        ph0 = float(rng.uniform(-0.6, 0.6))
        y += amp * np.sin(k * inst_phase + ph0)

    # Pass through 3-4 vocal-tract formant resonators (F1..F4)
    formants = [
        (float(rng.uniform(280.0, 880.0)), float(rng.uniform(55.0, 120.0)), float(rng.uniform(1.5, 3.0))),
        (float(rng.uniform(850.0, 2450.0)), float(rng.uniform(80.0, 180.0)), float(rng.uniform(1.2, 2.5))),
        (float(rng.uniform(2200.0, 3500.0)), float(rng.uniform(110.0, 260.0)), float(rng.uniform(0.7, 1.8))),
        (float(rng.uniform(3300.0, 4600.0)), float(rng.uniform(160.0, 340.0)), float(rng.uniform(0.4, 1.2))),
    ]
    y_tract = np.zeros_like(y)
    for fc, bw, g in formants:
        r = math.exp(-math.pi * bw / float(sr))
        a = np.array([1.0, -2.0 * r * math.cos(2.0 * math.pi * fc / float(sr)), r * r], dtype=np.float64)
        b = np.array([1.0 - r, 0.0, -(1.0 - r)], dtype=np.float64)
        y_tract += g * scipy.signal.lfilter(b, a, y)

    # Smooth amplitude contour & normalize
    env = np.sin(math.pi * np.clip(norm_t * 1.1 - 0.05, 0.0, 1.0)) ** 0.35
    y_out = (y_tract * env).astype(np.float32)
    peak = float(np.max(np.abs(y_out)))
    if peak > 1e-6:
        y_out = y_out * (float(rng.uniform(0.18, 0.65)) / peak)

    # Sample F0 at hop=512 centers
    frame_centers = np.clip((np.arange(n_frames) * MELOS_HOP_SIZE), 0, n_samples - 1)
    f0_frames = f0_inst[frame_centers].astype(np.float32)
    return y_out, f0_frames


def parse_gtsinger_phoneme_spans(json_path: str) -> List[Tuple[float, float, str]]:
    """Parse GTSinger sibling `.json` into `(t_start_sec, t_end_sec, ph_name)` spans."""
    if not os.path.isfile(json_path):
        return []
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            words = json.load(f)
    except Exception:
        return []
    spans: List[Tuple[float, float, str]] = []
    for w in words:
        phs = w.get("ph", [])
        starts = w.get("ph_start", [])
        ends = w.get("ph_end", [])
        for p, s, e in zip(phs, starts, ends):
            t0, t1 = float(s), float(e)
            if t1 > t0:
                spans.append((t0, t1, str(p)))
    return spans


def parse_opencpop_phoneme_spans(trans_path: str) -> Dict[str, List[Tuple[float, float, str]]]:
    """Parse OpenCPOP `transcriptions.txt` into `utt_id -> [(t_start, t_end, ph_name)]`."""
    out: Dict[str, List[Tuple[float, float, str]]] = {}
    if not os.path.isfile(trans_path):
        return out
    with open(trans_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("|")
            if len(parts) < 6:
                continue
            uid = parts[0].strip()
            phs = parts[2].strip().split()
            durs_s = parts[5].strip().split()
            if len(phs) != len(durs_s) or not phs:
                continue
            try:
                durs = [float(x) for x in durs_s]
            except ValueError:
                continue
            spans: List[Tuple[float, float, str]] = []
            t_cur = 0.0
            for p, d in zip(phs, durs):
                d_c = max(0.0, d)
                if d_c > 0.0:
                    spans.append((t_cur, t_cur + d_c, p))
                t_cur += d_c
            if spans:
                out[uid] = spans
    return out


def _process_one_routea_utterance(
    task: Tuple[str, str, Optional[str], Optional[List[Tuple[float, float, str]]], str, bool, bool]
) -> Optional[dict]:
    """CPU worker extracting pure harmonic, breath/fricative, 1.45ms plosive burst, and real records."""
    utt_key, wav_path, json_path, pre_spans, group_tag, keep_harm, keep_real = task
    mono = load_mono_44k(wav_path)
    if mono is None:
        return None
    n_samples = mono.shape[0]
    if n_samples < MELOS_SR // 2:
        return None

    # Cap per-utterance work to 6.5s max to keep CPU preprocessing fast and bounded
    if n_samples > int(6.5 * MELOS_SR):
        mono = mono[: int(6.5 * MELOS_SR)]
        n_samples = mono.shape[0]

    n_frames = n_samples // MELOS_HOP_SIZE + 1
    f0 = extract_f0_parselmouth_np(mono, n_frames)
    voiced_ratio = float(np.mean(f0 >= 60.0))

    spans: List[Tuple[float, float, str]] = []
    if json_path is not None:
        spans = parse_gtsinger_phoneme_spans(json_path)
    elif pre_spans is not None:
        spans = pre_spans

    # Build frame-level plosive & vowel masks for real-audio self-supervision
    plosive_mask = np.zeros(n_frames, dtype=np.float32)
    vowel_mask = (f0 >= 60.0).astype(np.float32)
    breath_clips: List[Tuple[np.ndarray, float]] = []
    trans_clips: List[Tuple[np.ndarray, float]] = []

    if spans:
        thop = MELOS_HOP_SIZE / float(MELOS_SR)
        for t0, t1, ph in spans:
            if t0 * MELOS_SR >= n_samples:
                break
            cls = classify_phoneme(ph)
            if cls == "plosive":
                f_lo = max(0, min(n_frames - 1, int(math.floor((t0 - 0.010) / thop))))
                f_hi = max(f_lo + 1, min(n_frames, int(math.ceil((min(t0 + 0.055, t1 + 0.015)) / thop))))
                plosive_mask[f_lo:f_hi] = 1.0
                vowel_mask[f_lo:f_hi] = 0.0

                # Extract 1.45 ms HPSS plosive burst around onset [-12ms .. +48ms]
                s0 = max(0, int(round((t0 - 0.012) * MELOS_SR)))
                s1 = min(n_samples, int(round(min(t0 + 0.048, t1 + 0.018) * MELOS_SR)))
                if s1 - s0 >= 512:
                    seg = mono[s0:s1]
                    y_tr, _ = extract_hpss_transient_np(seg)
                    peak = float(np.max(np.abs(y_tr)))
                    rms = float(np.sqrt(np.mean(y_tr * y_tr) + 1e-12))
                    crest = peak / (rms + 1e-9)
                    if peak >= 0.012 and crest >= 3.8:
                        # Fade edges (3 ms) to avoid splicing clicks
                        fade = min(132, y_tr.shape[0] // 6)
                        if fade > 4:
                            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                            y_tr = y_tr.copy()
                            y_tr[:fade] *= ramp
                            y_tr[-fade:] *= ramp[::-1]
                        trans_clips.append(pack_wav_int16(y_tr))

            elif cls == "breath":
                s0 = max(0, int(round(t0 * MELOS_SR)))
                s1 = min(n_samples, int(round(t1 * MELOS_SR)))
                if s1 - s0 >= int(0.14 * MELOS_SR):
                    seg = mono[s0:s1]
                    _, y_st = extract_hpss_transient_np(seg)
                    if float(np.sqrt(np.mean(y_st * y_st))) >= 0.002:
                        breath_clips.append(pack_wav_int16(y_st))
                f_lo = max(0, min(n_frames - 1, int(math.floor(t0 / thop))))
                f_hi = max(f_lo + 1, min(n_frames, int(math.ceil(t1 / thop))))
                vowel_mask[f_lo:f_hi] = 0.0

            elif cls == "fricative":
                s0 = max(0, int(round(t0 * MELOS_SR)))
                s1 = min(n_samples, int(round(t1 * MELOS_SR)))
                if s1 - s0 >= int(0.08 * MELOS_SR):
                    seg = mono[s0:s1]
                    _, y_st = extract_hpss_transient_np(seg)
                    if float(np.sqrt(np.mean(y_st * y_st))) >= 0.003:
                        breath_clips.append(pack_wav_int16(y_st))
                f_lo = max(0, min(n_frames - 1, int(math.floor(t0 / thop))))
                f_hi = max(f_lo + 1, min(n_frames, int(math.ceil(t1 / thop))))
                vowel_mask[f_lo:f_hi] = 0.0

    # SMS harmonic modeling & breath residual extraction (for voiced singing clips)
    harm_entry: Optional[dict] = None
    if voiced_ratio >= 0.25 and (keep_harm or group_tag == "Breathy_Group"):
        # Crop to <= 3.5s clean active window
        max_h_len = int(3.5 * MELOS_SR)
        seg_y = mono[:max_h_len]
        seg_f0 = f0[: (seg_y.shape[0] // MELOS_HOP_SIZE + 1)]
        y_harm, y_res = extract_sms_harmonic_np(seg_y, seg_f0)
        h_rms = float(np.sqrt(np.mean(y_harm * y_harm) + 1e-12))
        if keep_harm and h_rms >= 0.008:
            hq, hs = pack_wav_int16(y_harm)
            harm_entry = {"key": utt_key, "wav_i16": hq, "scale": hs, "f0": seg_f0.astype(np.float32)}

        # Collect genuine vocal breath residuals from Breathy_Group & Falsetto_Group
        if group_tag in ("Breathy_Group", "Falsetto_Group") and len(breath_clips) < 2:
            _, y_res_steady = extract_hpss_transient_np(y_res)
            if float(np.sqrt(np.mean(y_res_steady * y_res_steady))) >= 0.004:
                breath_clips.append(pack_wav_int16(y_res_steady[: int(2.5 * MELOS_SR)]))

    real_entry: Optional[dict] = None
    if keep_real and voiced_ratio >= 0.15:
        max_r_len = int(4.0 * MELOS_SR)
        r_wav = mono[:max_r_len]
        r_frames = r_wav.shape[0] // MELOS_HOP_SIZE + 1
        rq, rs = pack_wav_int16(r_wav)
        real_entry = {
            "key": utt_key,
            "group": group_tag,
            "wav_i16": rq,
            "scale": rs,
            "f0": f0[:r_frames].astype(np.float32),
            "plosive_mask": plosive_mask[:r_frames].astype(np.float16),
            "vowel_mask": vowel_mask[:r_frames].astype(np.float16),
        }

    return {
        "key": utt_key,
        "is_val": is_val_slot(utterance_song_slot(utt_key)),
        "harm": harm_entry,
        "breath": breath_clips[:4],
        "trans": trans_clips[:8],
        "real": real_entry,
    }


def _atomic_save(obj: object, path: Path) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 0 Apache-2.0 CPU Corpus Builder for Route A HN-SEP")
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
    ap.add_argument("--out-dir", default="/home/lance/Project/melos-neural/data/hnsep_routea")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--max-utterances", type=int, default=0, help="Optional cap for smoke testing (0 = all)")
    ap.add_argument("--max-harm", type=int, default=12000)
    ap.add_argument("--max-breath", type=int, default=12000)
    ap.add_argument("--max-trans", type=int, default=50000)
    ap.add_argument("--max-real-train", type=int, default=10000)
    ap.add_argument("--max-real-val", type=int, default=500)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    manifest_path = out_dir / "manifest.json"
    if manifest_path.is_file() and not args.force:
        print(f"[RouteA-Prep] Existing manifest found at {manifest_path}; skipping (use --force to rebuild).", flush=True)
        return

    rng = random.Random(20261224)
    raw_tasks = collect_all_tasks(args.gtsinger_root, args.opencpop_root, args.extra_roots)
    rng.shuffle(raw_tasks)
    if args.max_utterances > 0:
        raw_tasks = raw_tasks[: args.max_utterances]

    # Parse OpenCPOP phoneme spans once
    oc_trans = os.path.join(args.opencpop_root, "Opencpop", "segments", "transcriptions.txt")
    oc_spans = parse_opencpop_phoneme_spans(oc_trans)

    # Decide stratified selection flags up-front to bound disk footprint (~6-8 GB)
    n_total = len(raw_tasks)
    harm_prob = min(1.0, float(args.max_harm * 1.25) / max(1.0, float(n_total)))
    real_prob = min(1.0, float((args.max_real_train + args.max_real_val) * 1.25) / max(1.0, float(n_total)))

    worker_tasks = []
    for utt_key, wav_path, json_path, _, group_tag in raw_tasks:
        pre_sp = oc_spans.get(utt_key[4:]) if utt_key.startswith("oc::") else None
        is_v = is_val_slot(utterance_song_slot(utt_key))
        keep_h = True if is_v else (rng.random() < harm_prob)
        keep_r = True if is_v else (rng.random() < real_prob)
        worker_tasks.append((utt_key, wav_path, json_path, pre_sp, group_tag, keep_h, keep_r))

    print(
        f"[RouteA-Prep] Scanning {len(worker_tasks)} studio singing WAVs on {args.workers} CPU workers "
        f"(100% Apache-2.0 DSP physics, 0 GPU VRAM)...",
        flush=True,
    )

    dirs = {
        "harm_tr": out_dir / "harm_train",
        "harm_va": out_dir / "harm_val",
        "breath_tr": out_dir / "breath_train",
        "breath_va": out_dir / "breath_val",
        "trans_tr": out_dir / "trans_train",
        "trans_va": out_dir / "trans_val",
        "real_tr": out_dir / "real_train",
        "real_va": out_dir / "real_val",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    bufs: Dict[str, list] = {k: [] for k in dirs}
    shard_ids: Dict[str, int] = {k: 0 for k in dirs}
    counts: Dict[str, int] = {k: 0 for k in dirs}
    shard_limits = {
        "harm_tr": 256,
        "breath_tr": 512,
        "trans_tr": 2048,
        "real_tr": 256,
    }

    def flush(name: str) -> None:
        if not bufs[name]:
            return
        idx = shard_ids[name]
        _atomic_save(bufs[name], dirs[name] / f"{name}_{idx:04d}.pt")
        bufs[name].clear()
        shard_ids[name] += 1

    done = 0
    with cf.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(_process_one_routea_utterance, worker_tasks, chunksize=16):
            done += 1
            if res is not None:
                is_v = bool(res["is_val"])
                sfx = "va" if is_v else "tr"

                if res["harm"] is not None:
                    cap = 600 if is_v else args.max_harm
                    if counts[f"harm_{sfx}"] < cap:
                        bufs[f"harm_{sfx}"].append(res["harm"])
                        counts[f"harm_{sfx}"] += 1
                        if not is_v and len(bufs["harm_tr"]) >= shard_limits["harm_tr"]:
                            flush("harm_tr")

                for b_i16, b_sc in res["breath"]:
                    cap = 600 if is_v else args.max_breath
                    if counts[f"breath_{sfx}"] < cap:
                        bufs[f"breath_{sfx}"].append({"wav_i16": b_i16, "scale": b_sc})
                        counts[f"breath_{sfx}"] += 1
                        if not is_v and len(bufs["breath_tr"]) >= shard_limits["breath_tr"]:
                            flush("breath_tr")

                for t_i16, t_sc in res["trans"]:
                    cap = 2000 if is_v else args.max_trans
                    if counts[f"trans_{sfx}"] < cap:
                        bufs[f"trans_{sfx}"].append({"wav_i16": t_i16, "scale": t_sc})
                        counts[f"trans_{sfx}"] += 1
                        if not is_v and len(bufs["trans_tr"]) >= shard_limits["trans_tr"]:
                            flush("trans_tr")

                if res["real"] is not None:
                    cap = args.max_real_val if is_v else args.max_real_train
                    if counts[f"real_{sfx}"] < cap:
                        bufs[f"real_{sfx}"].append(res["real"])
                        counts[f"real_{sfx}"] += 1
                        if not is_v and len(bufs["real_tr"]) >= shard_limits["real_tr"]:
                            flush("real_tr")

            if done % 1500 == 0 or done == len(worker_tasks):
                print(
                    f"[RouteA-Prep] {done}/{len(worker_tasks)} ({100.0*done/max(1,len(worker_tasks)):.1f}%) | "
                    f"harm={counts['harm_tr']}/{counts['harm_va']} | "
                    f"breath={counts['breath_tr']}/{counts['breath_va']} | "
                    f"trans={counts['trans_tr']}/{counts['trans_va']} | "
                    f"real={counts['real_tr']}/{counts['real_va']}",
                    flush=True,
                )

    for k in list(dirs.keys()):
        flush(k)

    manifest = {
        "license_clean": "Apache-2.0 (100% DSP physics SMS + Fant-LF + 1.45ms HPSS; zero hnsep_240512 distillation)",
        "sr": MELOS_SR,
        "n_fft": 2048,
        "hop_size": MELOS_HOP_SIZE,
        "scanned_utterances": len(worker_tasks),
        "counts": counts,
        "shards": shard_ids,
    }
    tmp_m = manifest_path.with_name(f".manifest.json.tmp.{os.getpid()}")
    with open(tmp_m, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    os.replace(tmp_m, manifest_path)
    print(f"[RouteA-Prep] COMPLETE: {json.dumps(manifest)}", flush=True)


if __name__ == "__main__":
    main()
