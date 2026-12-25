//! ONNX Runtime sessions and acoustic post-processors for Melos v0.4.0 neural Mel synthesis:
//! - [`PitchFormantSession`] (`melos-pitch-formant.onnx`): Zero-shot pitch-comb re-aligner &
//!   F0-locked, sibilant-safe nonlinear Fant/Hillenbrand vocal-tract `g` formant adapter.
//! - [`SustainCoartSession`] (`melos-sustain-coart.onnx`): 6-step Coarse-Centered Bridge Rectified Flow
//!   with native source-comb `F0_origin` pitch alignment, cross-chunk global anchor prefix splicing
//!   (`>2048` frames), and **note-local static Anchor-Prototype** timbre stabilization (preserving
//!   bounded neural breathing dynamics without locking back to 40x-stretched `mel_coarse(t)` decay).
//! - [`StyleAdapterSession`] (`melos-style-adapter.onnx`): Zero-point-exact 5D vocal style &
//!   supraglottic subharmonic growl adapter (`Ht, Ho, Hr, Hb, HG`) with source-comb F0 alignment
//!   and middle-ear L2 equal-loudness invariance.
//! - [`apply_physiological_sustain_vitality`]: Deterministic, strictly zero-mean (`<1e-6 cents` drift)
//!   `0.75-4.2 Hz` `1/f` physiological vocal-fold micro-wander & coupled glottal/breath micro-shimmer
//!   breaking `PC-NSF-HiFiGAN`'s rigid sine-oscillator phase lock on 8-15s straight-tone sustains.

use std::borrow::Cow;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use ndarray::{s, Array2, ArrayView2};

use crate::device::{DevicePreference, ExecutionProvider, SessionConfig};
use crate::error::OnnxError;
use crate::runtime::OrtRuntime;
use crate::session::OrtSession;

/// Default relative discovery paths for `melos-sustain-coart.onnx`.
pub const DEFAULT_SUSTAIN_COART_ONNX_PATHS: &[&str] = &[
    "neural/melos-sustain-coart.onnx",
    "melos-sustain-coart.onnx",
];

/// Default relative discovery paths for `melos-style-adapter.onnx`.
pub const DEFAULT_STYLE_ADAPTER_ONNX_PATHS: &[&str] = &[
    "neural/melos-style-adapter.onnx",
    "melos-style-adapter.onnx",
];

/// Default relative discovery paths for `melos-pitch-formant.onnx`.
pub const DEFAULT_PITCH_FORMANT_ONNX_PATHS: &[&str] = &[
    "neural/melos-pitch-formant.onnx",
    "melos-pitch-formant.onnx",
];

const NEURAL_CHUNK_THRESHOLD_FRAMES: usize = 2048;
const NEURAL_CHUNK_STEP_FRAMES: usize = 1664;
const NEURAL_CHUNK_OVERLAP_FRAMES: usize = 48;
/// Exceeds the `+-130`-frame (`1.51s`) dilated ConvNeXt receptive field so prepended anchor-prefix
/// splices at `win_start` never enter the convolutional receptive field of `core_start..write_end`.
const NEURAL_CHUNK_CONTEXT_FRAMES: usize = 144;
const MAX_CHUNK_ANCHOR_PREFIX: usize = 20;
const MAX_NEURAL_FRAMES: usize = 160_000;
const MIN_NEURAL_WINDOW_FRAMES: usize = 8;

fn pad_edge_2d_to_min_frames(arr: ArrayView2<'_, f32>, min_frames: usize) -> Array2<f32> {
    let (rows, frames) = arr.dim();
    let target = frames.max(min_frames);
    let mut out = Array2::<f32>::zeros((rows, target));
    if frames == 0 {
        return out;
    }
    out.slice_mut(s![.., ..frames]).assign(&arr);
    let last_col = arr.column(frames - 1);
    for t in frames..target {
        out.column_mut(t).assign(&last_col);
    }
    out
}

fn pad_edge_slice_to_min_frames(vals: &[f32], min_frames: usize) -> Vec<f32> {
    let target = vals.len().max(min_frames);
    let mut out = Vec::with_capacity(target);
    out.extend_from_slice(vals);
    if let Some(&last) = vals.last() {
        out.resize(target, last);
    } else {
        out.resize(target, 0.0);
    }
    out
}
const MEL_FLOOR_LN: f32 = -20.723_267;

fn contiguous_f32_slice<'a>(arr: ArrayView2<'a, f32>) -> Cow<'a, [f32]> {
    if let Some(s) = arr.to_slice() {
        Cow::Borrowed(s)
    } else {
        Cow::Owned(arr.iter().copied().collect())
    }
}

#[inline]
fn middle_ear_mel_weight(m: usize) -> f32 {
    if m < 14 {
        0.75
    } else if m < 48 {
        1.00
    } else if m < 80 {
        1.35
    } else {
        0.85
    }
}

#[derive(Clone)]
struct CombTap {
    bin_lo: usize,
    frac: f32,
    weight: f32,
}

struct CombPitchTable {
    cands_hz: Vec<f32>,
    taps: Vec<Vec<CombTap>>,
}

fn slaney_mel_center_freqs_128() -> [f32; 128] {
    let f_sp = 200.0_f64 / 3.0;
    let min_log_hz = 1000.0_f64;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4_f64.ln() / 27.0;
    let hz_to_mel = |f: f64| -> f64 {
        if f >= min_log_hz {
            min_log_mel + (f / min_log_hz).ln() / logstep
        } else {
            f / f_sp
        }
    };
    let mel_to_hz = |m: f64| -> f64 {
        if m >= min_log_mel {
            min_log_hz * (logstep * (m - min_log_mel)).exp()
        } else {
            f_sp * m
        }
    };
    let min_mel = hz_to_mel(40.0);
    let max_mel = hz_to_mel(16000.0);
    let step = (max_mel - min_mel) / 129.0;
    let mut out = [0.0_f32; 128];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = mel_to_hz(min_mel + ((i + 1) as f64) * step) as f32;
    }
    out
}

fn global_comb_table() -> &'static CombPitchTable {
    static TABLE: OnceLock<CombPitchTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mel_freqs = slaney_mel_center_freqs_128();
        let n_cands = 208usize;
        let f_min = 75.0_f64;
        let f_max = 880.0_f64;
        let mut cands_hz = Vec::with_capacity(n_cands);
        let mut taps = Vec::with_capacity(n_cands);

        for ci in 0..n_cands {
            let frac_c = (ci as f64) / ((n_cands - 1) as f64);
            let cand = (f_min * (f_max / f_min).powf(frac_c)) as f32;
            cands_hz.push(cand);

            let mut c_taps = Vec::with_capacity(8);
            for &(mult, sign) in &[
                (1.0_f32, 1.0_f32),
                (2.0, 1.0),
                (3.0, 1.0),
                (4.0, 1.0),
                (0.5, -0.85),
                (1.5, -0.85),
                (2.5, -0.85),
                (3.5, -0.85),
            ] {
                let fh = cand * mult;
                if !(55.0..2600.0).contains(&fh) {
                    continue;
                }
                let idx = mel_freqs.partition_point(|&f| f < fh).clamp(1, 127);
                let f0 = mel_freqs[idx - 1];
                let f1 = mel_freqs[idx];
                let frac = ((fh - f0) / (f1 - f0).max(1e-3)).clamp(0.0, 1.0);
                let weight = sign / mult.max(1.0).powf(0.35);
                c_taps.push(CombTap {
                    bin_lo: idx - 1,
                    frac,
                    weight,
                });
            }
            taps.push(c_taps);
        }
        CombPitchTable { cands_hz, taps }
    })
}

fn smooth_1d_hanning_voiced(vals: &[f32], voiced: &[bool], radius: usize) -> Vec<f32> {
    let n = vals.len();
    if n == 0 || radius == 0 {
        return vals.to_vec();
    }
    let k_len = 2 * radius + 1;
    let mut weights = vec![0.0_f32; k_len];
    for (i, w) in weights.iter_mut().enumerate() {
        let phase = std::f32::consts::PI * ((i + 1) as f32) / ((k_len + 1) as f32);
        *w = phase.sin().powi(2);
    }
    let mut out = vals.to_vec();
    for t in 0..n {
        if !voiced[t] {
            continue;
        }
        let mut acc = 0.0_f32;
        let mut w_sum = 0.0_f32;
        for (ki, &wk) in weights.iter().enumerate() {
            let idx = t as isize + ki as isize - radius as isize;
            if idx >= 0 && (idx as usize) < n && voiced[idx as usize] {
                acc += wk * vals[idx as usize];
                w_sum += wk;
            }
        }
        if w_sum > 1e-6 {
            out[t] = acc / w_sum;
        }
    }
    out
}

/// Estimates the pitch-consistent conditioning `F0` contour matching `mel`'s recorded harmonic comb
/// (`F0_origin`) modulated by `f0_target`'s vibrato band, holding the last confident `F0_origin`
/// on low-prominence tail frames so long sustains never drift back into two-pitch beating hum.
fn estimate_mel_comb_f0_contour_inner(
    mel: ArrayView2<'_, f32>,
    f0_target: &[f32],
    couple_target_vibrato: bool,
) -> Vec<f32> {
    let (n_mels, frames) = mel.dim();
    if frames == 0 || n_mels != 128 || f0_target.len() != frames {
        return f0_target.to_vec();
    }

    const MAX_COMB_BIN: usize = 68;
    let mut voiced = vec![false; frames];
    for t in 0..frames {
        if f0_target[t] >= 45.0 {
            let mut e_low = 0.0_f32;
            for m in 3..48 {
                e_low += (2.0 * mel[[m, t]].clamp(-16.0, 3.0)).exp();
            }
            voiced[t] = 0.5 * (e_low + 1e-13).ln() > -10.8;
        }
    }
    if !voiced.iter().any(|&v| v) {
        return f0_target.to_vec();
    }

    let mut detail = Array2::<f32>::zeros((MAX_COMB_BIN, frames));
    for t in 0..frames {
        if !voiced[t] {
            continue;
        }
        for m in 0..MAX_COMB_BIN {
            let mut sum = 0.0_f32;
            for k in -6_isize..=6 {
                let idx = (m as isize + k).clamp(0, 127) as usize;
                sum += mel[[idx, t]].clamp(-16.0, 3.0);
            }
            detail[[m, t]] = mel[[m, t]].clamp(-16.0, 3.0) - sum * (1.0 / 13.0);
        }
    }

    let mut detail_sm = Array2::<f32>::zeros((MAX_COMB_BIN, frames));
    for t in 0..frames {
        if !voiced[t] {
            continue;
        }
        let mut cnt = 0.0_f32;
        for dt in -4_isize..=4 {
            let idx = t as isize + dt;
            if idx >= 0 && (idx as usize) < frames && voiced[idx as usize] {
                for m in 0..MAX_COMB_BIN {
                    detail_sm[[m, t]] += detail[[m, idx as usize]];
                }
                cnt += 1.0;
            }
        }
        if cnt > 0.0 {
            let inv = 1.0 / cnt;
            for m in 0..MAX_COMB_BIN {
                detail_sm[[m, t]] *= inv;
            }
        }
    }

    let table = global_comb_table();
    let mut raw_log2_src = vec![0.0_f32; frames];
    let mut raw_scores = vec![0.0_f32; frames];
    let mut max_phrase_score = 0.0_f32;

    for t in 0..frames {
        if !voiced[t] {
            continue;
        }
        let tgt_log2 = f0_target[t].max(45.0).log2();
        let mut best_score = f32::NEG_INFINITY;
        let mut best_hz = f0_target[t];
        for (ci, c_taps) in table.taps.iter().enumerate() {
            let mut s = 0.0_f32;
            for tap in c_taps {
                if tap.bin_lo + 1 < MAX_COMB_BIN {
                    let v0 = detail_sm[[tap.bin_lo, t]];
                    let v1 = detail_sm[[tap.bin_lo + 1, t]];
                    s += tap.weight * (v0 + (v1 - v0) * tap.frac);
                }
            }
            // Gentle octave disambiguation prior so bright high voicebanks don't sub-octave mislock
            let oct_dist = (table.cands_hz[ci].log2() - tgt_log2).abs().min(2.5);
            let adj_s = s - 0.08 * oct_dist;
            if adj_s > best_score {
                best_score = adj_s;
                best_hz = table.cands_hz[ci];
            }
        }
        raw_log2_src[t] = best_hz.max(45.0).log2();
        raw_scores[t] = best_score;
        if best_score > max_phrase_score {
            max_phrase_score = best_score;
        }
    }

    // Synthetic flat unit-test tensors have ~0 comb prominence -> pass f0_target cleanly
    if max_phrase_score < 0.18 {
        return f0_target.to_vec();
    }

    // Hold last confident log2_src across low-prominence frames instead of drifting back to f0_target!
    let mut held_log2 = raw_log2_src.clone();
    let mut last_conf: Option<f32> = None;
    for t in 0..frames {
        if !voiced[t] {
            last_conf = None;
            continue;
        }
        if raw_scores[t] >= 0.25 {
            last_conf = Some(raw_log2_src[t]);
        } else if let Some(prev) = last_conf {
            held_log2[t] = prev;
        }
    }
    // Backward fill leading low-prominence frames in each voiced island
    last_conf = None;
    for t in (0..frames).rev() {
        if !voiced[t] {
            last_conf = None;
            continue;
        }
        if raw_scores[t] >= 0.25 {
            last_conf = Some(held_log2[t]);
        } else if let Some(next_c) = last_conf {
            held_log2[t] = next_c;
        }
    }

    // Median-3 despeckle + 9-frame Hanning smooth
    let mut med_log2 = held_log2.clone();
    for t in 1..frames.saturating_sub(1) {
        if voiced[t - 1] && voiced[t] && voiced[t + 1] {
            let mut tri = [held_log2[t - 1], held_log2[t], held_log2[t + 1]];
            tri.sort_by(|a, b| a.total_cmp(b));
            med_log2[t] = tri[1];
        }
    }
    let log2_src_sm = smooth_1d_hanning_voiced(&med_log2, &voiced, 8);

    if !couple_target_vibrato {
        let mut f0_raw = vec![0.0_f32; frames];
        for t in 0..frames {
            f0_raw[t] = if voiced[t] {
                log2_src_sm[t].exp2().clamp(45.0, 1100.0)
            } else {
                0.0
            };
        }
        return f0_raw;
    }

    // Extract vibrato-band pitch modulation while gating out melodic note-jump steps!
    let log2_tgt: Vec<f32> = f0_target.iter().map(|&f| f.max(45.0).log2()).collect();
    let log2_fast = smooth_1d_hanning_voiced(&log2_tgt, &voiced, 2);
    let log2_slow = smooth_1d_hanning_voiced(&log2_tgt, &voiced, 16);

    let mut step_guard = vec![1.0_f32; frames];
    for t in 1..frames {
        if (log2_tgt[t] - log2_tgt[t - 1]).abs() > 0.055 {
            let lo = t.saturating_sub(10);
            let hi = (t + 10).min(frames - 1);
            for slot in &mut step_guard[lo..=hi] {
                *slot = 0.0;
            }
        }
    }
    let step_guard_sm = smooth_1d_hanning_voiced(&step_guard, &voiced, 4);

    let mut f0_cond = vec![0.0_f32; frames];
    for t in 0..frames {
        if !voiced[t] {
            f0_cond[t] = f0_target[t];
            continue;
        }
        let vib_oct = ((log2_fast[t] - log2_slow[t]) * step_guard_sm[t]).clamp(-0.10, 0.10);
        f0_cond[t] = (log2_src_sm[t] + vib_oct).exp2().clamp(45.0, 1100.0);
    }
    f0_cond
}

fn estimate_mel_comb_f0_contour(mel: ArrayView2<'_, f32>, f0_target: &[f32]) -> Vec<f32> {
    estimate_mel_comb_f0_contour_inner(mel, f0_target, true)
}

fn estimate_mel_comb_f0_raw(mel: ArrayView2<'_, f32>, f0_target: &[f32]) -> Vec<f32> {
    estimate_mel_comb_f0_contour_inner(mel, f0_target, false)
}

/// Stabilizes sustained vowel voicebank timbre & cross-note coarticulation loudness by anchoring
/// each sustained run to its **note-local static Anchor Prototype** (`anchor_mask > 0.5`) rather
/// than time-varying `mel_coarse(t)`, preserving bounded neural macro breathing (`±1.8 dB`),
/// resolved-harmonic crispness (`<3.4 kHz`), and bit-exactness on `edit_mask == 0` frames.
fn stabilize_sustain_and_coart_envelope(
    mel_coarse: ArrayView2<'_, f32>,
    mel_refined: &mut Array2<f32>,
    f0_target: &[f32],
    edit_mask: &[f32],
    anchor_mask: &[f32],
) {
    let (n_mels, frames) = mel_refined.dim();
    if frames == 0 || n_mels < 32 {
        return;
    }

    let voiced: Vec<bool> = (0..frames)
        .map(|t| f0_target[t] >= 45.0 && mel_coarse[[16, t]] > -18.5)
        .collect();

    // 1. Light 3-tap temporal de-flutter on edited residual (suppresses >20 Hz Nyquist frame ripple)
    if frames >= 3 {
        let mut resid = Array2::<f32>::zeros((n_mels, frames));
        for t in 0..frames {
            for m in 0..n_mels {
                resid[[m, t]] = mel_refined[[m, t]] - mel_coarse[[m, t]];
            }
        }
        for t in 0..frames {
            let em = edit_mask[t].clamp(0.0, 1.0);
            if em <= 1e-6 || !voiced[t] {
                continue;
            }
            let t_prev = t.saturating_sub(1);
            let t_next = (t + 1).min(frames - 1);
            for m in 0..n_mels {
                let r_clean =
                    0.20 * resid[[m, t_prev]] + 0.60 * resid[[m, t]] + 0.20 * resid[[m, t_next]];
                mel_refined[[m, t]] = (mel_coarse[[m, t]] + r_clean).clamp(MEL_FLOOR_LN, 2.6);
            }
        }
    }

    // 2. Identify sustained vowel runs (contiguous active edit runs > 20 frames) with symmetric ramp-in/out
    let mut sustain_runs: Vec<(usize, usize)> = Vec::new();
    let mut sustain_weight = vec![0.0_f32; frames];
    let mut t0 = 0usize;
    while t0 < frames {
        if edit_mask[t0] > 0.12 && voiced[t0] {
            let mut t1 = t0 + 1;
            while t1 < frames && edit_mask[t1] > 0.12 && voiced[t1] {
                t1 += 1;
            }
            let run_len = t1 - t0;
            if run_len > 20 {
                sustain_runs.push((t0, t1));
                for (offset, sw) in sustain_weight[t0..t1].iter_mut().enumerate() {
                    let ramp_in = ((offset + 1) as f32 / 10.0).min(1.0);
                    let ramp_out = ((run_len - offset) as f32 / 10.0).min(1.0);
                    *sw = edit_mask[t0 + offset].clamp(0.0, 1.0) * ramp_in.min(ramp_out);
                }
            }
            t0 = t1;
        } else {
            t0 += 1;
        }
    }

    let m_lo = 4usize;
    let m_hi = 96usize.min(n_mels);
    let compute_frame_loudness = |arr: ArrayView2<'_, f32>, t: usize| -> f32 {
        let mut s = 1e-12_f32;
        for m in m_lo..m_hi {
            s += middle_ear_mel_weight(m) * (2.0 * arr[[m, t]].clamp(-15.0, 3.5)).exp();
        }
        0.5 * s.ln()
    };

    // 3. Anchor-Prototype referenced formant/crest stabilization on sustained runs
    if !sustain_runs.is_empty() {
        const MACRO_TIME_RAD: isize = 28;
        let mut freq_c = Array2::<f32>::zeros((n_mels, frames));
        let mut freq_r = Array2::<f32>::zeros((n_mels, frames));

        for t in 0..frames {
            if !voiced[t] {
                continue;
            }
            for m in 0..n_mels {
                let f_rad: isize = if m < 24 {
                    12
                } else if m < 32 {
                    12 - ((m - 24) * 6 / 8) as isize
                } else {
                    6
                };
                let mut acc_c = 0.0_f32;
                let mut acc_r = 0.0_f32;
                let mut w_tot = 0.0_f32;
                let k_lo = (m as isize - f_rad).max(0) as usize;
                let k_hi = (m as isize + f_rad).min(n_mels as isize - 1) as usize;
                for k in k_lo..=k_hi {
                    let dist = (k as isize - m as isize).unsigned_abs() as f32;
                    let wf = (f_rad as f32 + 1.0 - dist) / (f_rad as f32 + 1.0);
                    acc_c += wf * (2.0 * mel_coarse[[k, t]].clamp(-15.5, 3.0)).exp();
                    acc_r += wf * (2.0 * mel_refined[[k, t]].clamp(-15.5, 3.0)).exp();
                    w_tot += wf;
                }
                if w_tot > 0.0 {
                    freq_c[[m, t]] = acc_c / w_tot;
                    freq_r[[m, t]] = acc_r / w_tot;
                }
            }
        }

        let k_len = (2 * MACRO_TIME_RAD + 1) as usize;
        let mut time_weights = vec![0.0_f32; k_len];
        for (i, tw) in time_weights.iter_mut().enumerate() {
            let phase = std::f32::consts::PI * (i as f32 + 1.0) / ((k_len + 1) as f32);
            *tw = phase.sin().powi(2);
        }

        // Vibrato-band pitch shimmer (gated away from pitch steps!)
        let log2_tgt: Vec<f32> = f0_target.iter().map(|&f| f.max(45.0).log2()).collect();
        let log2_fast = smooth_1d_hanning_voiced(&log2_tgt, &voiced, 2);
        let log2_slow = smooth_1d_hanning_voiced(&log2_tgt, &voiced, 16);
        let vib_tilt_m: Vec<f32> = (0..n_mels)
            .map(|m| (-0.5 * ((m as f32 - 58.0) / 20.0).powi(2)).exp())
            .collect();

        for &(r_start, r_end) in &sustain_runs {
            // Locate this note's preceding clean vowel-core anchor frames (stopping at any unvoiced gap)
            let mut anc_frames: Vec<usize> = Vec::new();
            let search_lo = r_start.saturating_sub(56);
            for a in (search_lo..r_start).rev() {
                if !voiced[a] {
                    if !anc_frames.is_empty() {
                        break;
                    }
                    continue;
                }
                if anchor_mask[a] > 0.5 {
                    anc_frames.push(a);
                    if anc_frames.len() >= 20 {
                        break;
                    }
                }
            }

            let has_local_anchor = anc_frames.len() >= 3;
            let mut anchor_env = vec![0.0_f32; n_mels];
            let mut anchor_var_c = 0.0_f32;
            if has_local_anchor {
                let inv_a = 1.0 / (anc_frames.len() as f32);
                for m in 0..n_mels {
                    let mut p_acc = 0.0_f32;
                    for &a in &anc_frames {
                        p_acc += freq_c[[m, a]];
                    }
                    anchor_env[m] = 0.5 * (p_acc * inv_a + 1e-13).ln();
                }
                let c_hi = 70usize.min(n_mels);
                let mut v_acc = 0.0_f32;
                let mut v_cnt = 0.0_f32;
                for &a in &anc_frames {
                    for m in 22..c_hi {
                        let dc = (mel_coarse[[m, a]] - anchor_env[m]).clamp(-4.0, 4.0);
                        v_acc += dc * dc;
                        v_cnt += 1.0;
                    }
                }
                if v_cnt > 0.0 {
                    anchor_var_c = v_acc / v_cnt;
                }
            }

            let mut env_c_col = vec![0.0_f32; n_mels];
            let mut env_r_col = vec![0.0_f32; n_mels];
            for t in r_start..r_end {
                let sw = sustain_weight[t];
                if sw <= 1e-6 || !voiced[t] {
                    continue;
                }
                let mut valid_env = true;
                for m in 0..n_mels {
                    let mut tc = 0.0_f32;
                    let mut tr = 0.0_f32;
                    let mut tw_sum = 0.0_f32;
                    for (ki, &wt) in time_weights.iter().enumerate() {
                        let idx = t as isize + ki as isize - MACRO_TIME_RAD;
                        if idx >= r_start as isize && (idx as usize) < r_end && voiced[idx as usize]
                        {
                            tc += wt * freq_c[[m, idx as usize]];
                            tr += wt * freq_r[[m, idx as usize]];
                            tw_sum += wt;
                        }
                    }
                    if tw_sum <= 1e-6 {
                        valid_env = false;
                        break;
                    }
                    env_c_col[m] = 0.5 * (tc / tw_sum + 1e-13).ln();
                    env_r_col[m] = 0.5 * (tr / tw_sum + 1e-13).ln();
                }
                if !valid_env {
                    continue;
                }

                let ref_env: &[f32] = if has_local_anchor {
                    &anchor_env
                } else {
                    &env_c_col
                };

                // Symmetric crest calibration ONLY on resolved harmonics (< 3.2 kHz, bins 22..70)
                let c_hi = 70usize.min(n_mels);
                let mut var_r = 0.0_f32;
                let mut var_c_fallback = 0.0_f32;
                let mut cnt = 0.0_f32;
                for m in 22..c_hi {
                    let dr = (mel_refined[[m, t]] - env_r_col[m]).clamp(-4.0, 4.0);
                    var_r += dr * dr;
                    if !has_local_anchor {
                        let dc = (mel_coarse[[m, t]] - env_c_col[m]).clamp(-4.0, 4.0);
                        var_c_fallback += dc * dc;
                    }
                    cnt += 1.0;
                }
                let ref_var = if has_local_anchor {
                    anchor_var_c
                } else if cnt > 0.0 {
                    var_c_fallback / cnt
                } else {
                    0.0
                };
                let crest_ratio = if cnt > 0.0 {
                    ((ref_var + 0.04) / ((var_r / cnt) + 0.04))
                        .sqrt()
                        .clamp(0.90, 1.24)
                } else {
                    1.0
                };

                let is_step = t > 0 && (log2_tgt[t] - log2_tgt[t - 1]).abs() > 0.055;
                let vib_oct = if is_step {
                    0.0
                } else {
                    (log2_fast[t] - log2_slow[t]).clamp(-0.09, 0.09)
                };

                for m in 0..n_mels {
                    let v = mel_refined[[m, t]];
                    if v > -19.8 {
                        // Resolved-harmonic band weight (ramps 18..26, 1.0 on 26..66, fades out 66..76)
                        let band_w = if m < 18 {
                            0.0
                        } else if m < 26 {
                            (m - 18) as f32 / 8.0
                        } else if m <= 66 {
                            1.0
                        } else if m < 76 {
                            (76 - m) as f32 / 10.0
                        } else {
                            0.0
                        };
                        let crest_scale = 1.0 + band_w * (crest_ratio - 1.0);
                        let detail_r = (v - env_r_col[m]).clamp(-4.5, 4.5);

                        // Allow bounded neural macro breathing (+/- 0.21 nat ~ +/- 1.8 dB) around static Anchor Prototype!
                        let neural_breath_dev =
                            0.72 * (env_r_col[m] - ref_env[m]).clamp(-0.21, 0.21);
                        let vib_shimmer = (2.4 * vib_oct) * vib_tilt_m[m];
                        let target_sustain =
                            (ref_env[m] + neural_breath_dev + crest_scale * detail_r + vib_shimmer)
                                .clamp(MEL_FLOOR_LN, 2.6);
                        let mut adjusted = v + sw * (target_sustain - v);

                        // Anchor-referenced soft air-floor guard (>7.5 kHz, m >= 96)
                        if m >= 96 {
                            let air_blend = ((m - 96) as f32 / 20.0).clamp(0.0, 1.0) * sw;
                            let ceiling = ref_env[m].max(mel_coarse[[m, t]]) + 0.24;
                            if adjusted > ceiling {
                                let damped = ceiling + 0.35 * (adjusted - ceiling);
                                adjusted += air_blend * (damped - adjusted);
                            }
                        }
                        mel_refined[[m, t]] = adjusted.clamp(MEL_FLOOR_LN, 2.6);
                    }
                }
            }
        }
    }

    // 4. Perceptual L2 loudness conservation (decoupled from spectral tilt / breathiness evolution):
    //    - Preserves 100% of relative harmonic-to-breath spectral tilt ("lung air" evolution) and
    //      5-6 Hz vibrato micro-shimmer, while locking >0.2s broadband volume within +/- 0.15 dB
    //      of the note's static Anchor Loudness so sustain volume never swells or wobbles!
    let mut ref_loud = vec![0.0_f32; frames];
    for (t, slot) in ref_loud.iter_mut().enumerate() {
        if voiced[t] {
            *slot = compute_frame_loudness(mel_coarse, t);
        }
    }
    for &(r_start, r_end) in &sustain_runs {
        let search_lo = r_start.saturating_sub(56);
        let mut anc_sum = 0.0_f32;
        let mut anc_cnt = 0.0_f32;
        for a in (search_lo..r_start).rev() {
            if !voiced[a] {
                if anc_cnt > 0.0 {
                    break;
                }
                continue;
            }
            if anchor_mask[a] > 0.5 {
                anc_sum += ref_loud[a];
                anc_cnt += 1.0;
                if anc_cnt >= 20.0 {
                    break;
                }
            }
        }
        if anc_cnt >= 3.0 {
            let anc_l = anc_sum / anc_cnt;
            for slot in &mut ref_loud[r_start..r_end] {
                *slot = anc_l;
            }
        }
    }

    let mut raw_delta_short = vec![0.0_f32; frames];
    let mut raw_delta_sus = vec![0.0_f32; frames];
    for t in 0..frames {
        if !voiced[t] {
            continue;
        }
        let ec = ref_loud[t];
        let er = compute_frame_loudness(mel_refined.view(), t);
        if ec > -11.5 {
            let diff = (ec - er).clamp(-3.2, 3.2);
            raw_delta_short[t] = diff;
            // Tight +/- 0.018 nat (+/- 0.15 dB) micro-deadband: eliminates 1-2 dB broadband volume
            // swells while keeping relative spectral tilt & breathiness evolution 100% intact
            let deadband = 0.018_f32;
            raw_delta_sus[t] = if diff > deadband {
                diff - deadband
            } else if diff < -deadband {
                diff + deadband
            } else {
                0.0
            };
        }
    }

    let delta_short = smooth_1d_hanning_voiced(&raw_delta_short, &voiced, 5);
    let delta_macro = smooth_1d_hanning_voiced(&raw_delta_sus, &voiced, 9);

    for t in 0..frames {
        let em = edit_mask[t].clamp(0.0, 1.0);
        if em <= 1e-6 {
            // Guaranteed bit-exact pass-through on unedited anchor & consonant frames!
            for m in 0..n_mels {
                mel_refined[[m, t]] = mel_coarse[[m, t]];
            }
            continue;
        }
        if !voiced[t] {
            continue;
        }
        let sw = sustain_weight[t].clamp(0.0, 1.0);
        let gain = em * ((1.0 - sw) * delta_short[t] + sw * delta_macro[t]);
        if gain.abs() <= 1e-6 {
            continue;
        }
        for m in 0..n_mels {
            let v = mel_refined[[m, t]];
            if v > -19.5 {
                mel_refined[[m, t]] = (v + gain).clamp(MEL_FLOOR_LN, 2.6);
            }
        }
    }
}

#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn splitmix64_gaussian(state: &mut u64) -> f32 {
    let u1 = ((splitmix64_next(state) >> 11) as f64 / ((1u64 << 53) as f64)).clamp(1e-12, 1.0);
    let u2 = (splitmix64_next(state) >> 11) as f64 / ((1u64 << 53) as f64);
    ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
}

/// Generates a deterministic, zero-phase band-limited (`~0.75-4.2 Hz` at 86.13 fps) `1/f`
/// physiological vocal modulation curve normalized to unit RMS.
fn generate_bandlimited_pink_curve(len: usize, seed: u64) -> Vec<f32> {
    if len == 0 {
        return Vec::new();
    }
    let mut st = seed ^ 0xD1B5_4A32_D192_ED03;
    let pad = 48usize;
    let tot = len + 2 * pad;

    // Paul Kellet 3-pole 1/f pink filter on deterministic Gaussian white stream
    let mut b0 = 0.0_f32;
    let mut b1 = 0.0_f32;
    let mut b2 = 0.0_f32;
    let mut raw = Vec::with_capacity(tot);
    for _ in 0..tot {
        let w = splitmix64_gaussian(&mut st);
        b0 = 0.99765 * b0 + w * 0.0990460;
        b1 = 0.96300 * b1 + w * 0.2965164;
        b2 = 0.57000 * b2 + w * 1.0526913;
        raw.push(b0 + b1 + b2 + w * 0.1848);
    }

    // Zero-phase bandpass ~0.75-4.2 Hz: difference of 9-frame (~4.5 Hz) and 57-frame (~0.72 Hz) Hanning smoothers
    let all_v = vec![true; tot];
    let lp_fast = smooth_1d_hanning_voiced(&raw, &all_v, 4);
    let lp_fast2 = smooth_1d_hanning_voiced(&lp_fast, &all_v, 4);
    let lp_slow = smooth_1d_hanning_voiced(&lp_fast2, &all_v, 28);

    let mut band: Vec<f32> = (pad..pad + len).map(|i| lp_fast2[i] - lp_slow[i]).collect();
    let mean: f32 = band.iter().sum::<f32>() / (len as f32);
    let mut sq = 0.0_f32;
    for v in &mut band {
        *v -= mean;
        sq += (*v) * (*v);
    }
    let rms = (sq / (len as f32)).sqrt().max(1e-6);
    for v in &mut band {
        *v = (*v / rms).clamp(-1.95, 1.95);
    }
    band
}

/// Injects deterministic, strictly zero-mean (`< 1e-6 cents` average pitch shift) human physiological
/// `1/f` vocal-fold micro-wander (`~4.4 cents` RMS in `0.75-4.2 Hz`) and coupled glottal `Rd` /
/// breath-airflow spectral micro-shimmer onto sustained notes right before `PC-NSF-HiFiGAN`.
///
/// Breaks `PC-NSF-HiFiGAN`'s rigid deterministic sine-oscillator phase lock on 8-15s straight notes
/// while automatically attenuating when user `.ust` vibrato (`>18 cents`) is already active and
/// leaving unedited (`edit_mask == 0`) attack/consonant frames 100% untouched.
pub fn apply_physiological_sustain_vitality(
    mel: &mut Array2<f32>,
    f0_hz: &mut [f32],
    edit_mask: &[f32],
) {
    let (n_mels, frames) = mel.dim();
    if frames < 36 || n_mels < 96 || f0_hz.len() != frames || edit_mask.len() != frames {
        return;
    }

    let voiced: Vec<bool> = (0..frames)
        .map(|t| f0_hz[t] >= 45.0 && mel[[16, t]] > -18.5)
        .collect();
    let log2_f0: Vec<f32> = f0_hz.iter().map(|&f| f.max(45.0).log2()).collect();
    let log2_macro = smooth_1d_hanning_voiced(&log2_f0, &voiced, 16);

    // Precompute spectral shaping profiles:
    // - `presence_w`: glottal Rd harmonic presence (1.2-5.0 kHz, bins 44..86) coupled with pitch micro-crests
    // - `breath_w`: fine aspiration / air turbulence (2.8-12.5 kHz, bins 66..118)
    // - `warmth_w`: subtle F1/F2 vocal-tract micro-resonance (450-1400 Hz, bins 24..52)
    let presence_w: Vec<f32> = (0..n_mels)
        .map(|m| (-0.5 * ((m as f32 - 64.0) / 16.0).powi(2)).exp())
        .collect();
    let breath_w: Vec<f32> = (0..n_mels)
        .map(|m| (-0.5 * ((m as f32 - 92.0) / 18.0).powi(2)).exp())
        .collect();
    let warmth_w: Vec<f32> = (0..n_mels)
        .map(|m| (-0.5 * ((m as f32 - 36.0) / 11.0).powi(2)).exp())
        .collect();

    let mut t0 = 0usize;
    while t0 < frames {
        if edit_mask[t0] > 0.15 && voiced[t0] {
            let mut t1 = t0 + 1;
            while t1 < frames && edit_mask[t1] > 0.15 && voiced[t1] {
                t1 += 1;
            }
            let run_len = t1 - t0;
            if run_len >= 32 {
                // Deterministic content-derived seed (100% reproducible across re-renders)
                let mid_t = t0 + run_len / 2;
                let seed = ((run_len as u64) << 32)
                    ^ (f0_hz[mid_t].to_bits() as u64)
                    ^ ((mel[[32, mid_t]].to_bits() as u64) << 13);

                let c_pitch = generate_bandlimited_pink_curve(run_len, seed);
                let c_breath =
                    generate_bandlimited_pink_curve(run_len, seed ^ 0x517C_C1B7_2722_0A95);
                let c_warmth =
                    generate_bandlimited_pink_curve(run_len, seed ^ 0x9E37_79B9_7F4A_7C15);

                let mut gate = vec![0.0_f32; run_len];
                for (i, g) in gate.iter_mut().enumerate() {
                    let t = t0 + i;
                    // Smooth 18-frame (~210 ms) raised-cosine fade-in & 14-frame (~160 ms) fade-out
                    let r_in = if i < 18 {
                        0.5 - 0.5 * (std::f32::consts::PI * ((i + 1) as f32) / 19.0).cos()
                    } else {
                        1.0
                    };
                    let rem = run_len - 1 - i;
                    let r_out = if rem < 14 {
                        0.5 - 0.5 * (std::f32::consts::PI * ((rem + 1) as f32) / 15.0).cos()
                    } else {
                        1.0
                    };
                    // Measure existing local .ust vibrato RMS in cents over +/- 16 frames
                    let w_lo = t.saturating_sub(16);
                    let w_hi = (t + 16).min(frames - 1);
                    let mut vib_sq = 0.0_f32;
                    let mut vib_n = 0.0_f32;
                    let mut has_jump = false;
                    for k in w_lo..=w_hi {
                        if k > 0 && (log2_f0[k] - log2_f0[k - 1]).abs() > 0.035 {
                            has_jump = true;
                        }
                        let dev_cents = (log2_f0[k] - log2_macro[k]) * 1200.0;
                        vib_sq += dev_cents * dev_cents;
                        vib_n += 1.0;
                    }
                    let vib_rms_cents = if vib_n > 0.0 {
                        (vib_sq / vib_n).sqrt()
                    } else {
                        0.0
                    };
                    let straight_factor = if has_jump {
                        0.0
                    } else {
                        1.0 / (1.0 + (vib_rms_cents / 18.0).powi(2))
                    };
                    *g = edit_mask[t].clamp(0.0, 1.0) * r_in * r_out * straight_factor;
                }

                // Enforce exact weighted zero-mean in cents (`|sum(d_i)| < 1e-6 cents`)
                let g_sum: f32 = gate.iter().sum();
                if g_sum > 2.0 {
                    let weighted_mean: f32 = c_pitch
                        .iter()
                        .zip(gate.iter())
                        .map(|(&x, &g)| x * g)
                        .sum::<f32>()
                        / g_sum;

                    const TARGET_DRIFT_RMS_CENTS: f32 = 4.4;
                    for i in 0..run_len {
                        let t = t0 + i;
                        let g = gate[i];
                        if g <= 1e-5 {
                            continue;
                        }
                        let zero_mean_unit = c_pitch[i] - weighted_mean;
                        let d_cents = g * TARGET_DRIFT_RMS_CENTS * zero_mean_unit;
                        f0_hz[t] = (f0_hz[t] * (d_cents / 1200.0).exp2()).clamp(45.0, 1400.0);

                        // Coupled physiological spectral micro-shimmer (strictly L2-loudness-neutral:
                        // positive high-band breath trades off low-band power at constant total loudness!)
                        let m_lo_l2 = 4usize;
                        let m_hi_l2 = 96usize.min(n_mels);
                        let mut p_before = 1e-12_f32;
                        for m in m_lo_l2..m_hi_l2 {
                            p_before += middle_ear_mel_weight(m)
                                * (2.0 * mel[[m, t]].clamp(-15.0, 3.5)).exp();
                        }
                        let em = edit_mask[t].clamp(0.0, 1.0) * (0.35 + 0.65 * g);
                        let mod_pres = 0.044 * zero_mean_unit;
                        let mod_air = 0.048 * c_breath[i];
                        let mod_warm = 0.032 * c_warmth[i];
                        for m in 16..n_mels {
                            let v = mel[[m, t]];
                            if v > -19.2 {
                                let delta = em
                                    * (mod_pres * presence_w[m]
                                        + mod_air * breath_w[m]
                                        + mod_warm * warmth_w[m]);
                                mel[[m, t]] = (v + delta).clamp(MEL_FLOOR_LN, 2.6);
                            }
                        }
                        if p_before > 1e-10 {
                            let mut p_after = 1e-12_f32;
                            for m in m_lo_l2..m_hi_l2 {
                                p_after += middle_ear_mel_weight(m)
                                    * (2.0 * mel[[m, t]].clamp(-15.0, 3.5)).exp();
                            }
                            let comp = (0.5 * (p_before / p_after).ln()).clamp(-0.25, 0.25);
                            if comp.abs() > 1e-6 {
                                for m in 0..n_mels {
                                    let v = mel[[m, t]];
                                    if v > -19.5 {
                                        mel[[m, t]] = (v + comp).clamp(MEL_FLOOR_LN, 2.6);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            t0 = t1;
        } else {
            t0 += 1;
        }
    }
}

/// Applies smooth middle-ear L2 equal-loudness compensation to `StyleAdapterSession` output
/// so `Ht+` (bright chest belt) and `Ht-` (soft airy falsetto) transform glottal/formant timbre
/// without `+8 dB` clipping jumps or `-6 dB` volume dropouts, while preserving exact zero-point identity.
fn apply_style_equal_loudness(
    mel_in: ArrayView2<'_, f32>,
    mel_styled: &mut Array2<f32>,
    f0_hz: &[f32],
    style_ctrl: ArrayView2<'_, f32>,
) {
    let (n_mels, frames) = mel_styled.dim();
    if frames == 0 || n_mels < 32 {
        return;
    }
    let m_lo = 4usize;
    let m_hi = 96usize.min(n_mels);

    let mut raw_comp = vec![0.0_f32; frames];
    let mut ctrl_gate = vec![0.0_f32; frames];
    for t in 0..frames {
        let ht = style_ctrl[[0, t]];
        let tilt_activity = ht.abs()
            + style_ctrl[[1, t]].abs()
            + style_ctrl[[2, t]].abs()
            + style_ctrl[[4, t]].abs();
        ctrl_gate[t] = (tilt_activity / 0.20).clamp(0.0, 1.0);
        if f0_hz[t] < 45.0 || ctrl_gate[t] <= 1e-6 {
            continue;
        }
        let mut p_in = 1e-12_f32;
        let mut p_out = 1e-12_f32;
        for m in m_lo..m_hi {
            let w = middle_ear_mel_weight(m);
            p_in += w * (2.0 * mel_in[[m, t]].clamp(-15.0, 3.5)).exp();
            p_out += w * (2.0 * mel_styled[[m, t]].clamp(-15.0, 3.5)).exp();
        }
        let e_in = 0.5 * p_in.ln();
        let e_out = 0.5 * p_out.ln();
        if e_in > -11.5 {
            let target_offset = 0.085 * ht.clamp(-1.0, 1.0);
            raw_comp[t] = (e_in + target_offset - e_out).clamp(-1.45, 1.25);
        }
    }

    const WEIGHTS_11: [f32; 11] = [
        0.00955, 0.03661, 0.07937, 0.12900, 0.16842, 0.15410, 0.16842, 0.12900, 0.07937, 0.03661,
        0.00955,
    ];
    for t in 0..frames {
        let gate = ctrl_gate[t];
        if gate <= 1e-6 {
            continue;
        }
        let mut acc = 0.0_f32;
        let mut w_sum = 0.0_f32;
        for (k, &wk) in WEIGHTS_11.iter().enumerate() {
            let idx = (t as isize + k as isize - 5).clamp(0, (frames - 1) as isize) as usize;
            if f0_hz[idx] >= 45.0 {
                acc += wk * raw_comp[idx];
                w_sum += wk;
            }
        }
        if w_sum <= 1e-6 {
            continue;
        }
        let gain = gate * (acc / w_sum);
        if gain.abs() <= 1e-6 {
            continue;
        }
        for m in 0..n_mels {
            let v = mel_styled[[m, t]];
            if v > -19.8 {
                mel_styled[[m, t]] = (v + gain).clamp(MEL_FLOOR_LN, 2.6);
            }
        }
    }
}

/// ONNX Runtime inference session for `melos-sustain-coart.onnx` (`~11.2M` 6-step Bridge Flow).
pub struct SustainCoartSession {
    inner: OrtSession,
    n_mels: usize,
}

impl SustainCoartSession {
    pub fn load(path: impl AsRef<Path>, device: DevicePreference) -> Result<Self, OnnxError> {
        Self::load_with_config(path, &SessionConfig::with_device(device))
    }

    pub fn load_with_config(
        path: impl AsRef<Path>,
        config: &SessionConfig,
    ) -> Result<Self, OnnxError> {
        let inner = OrtSession::from_file(path, config)?;
        Self::from_session(inner)
    }

    pub fn load_with_runtime(
        runtime: Arc<OrtRuntime>,
        path: impl AsRef<Path>,
        config: &SessionConfig,
    ) -> Result<Self, OnnxError> {
        let inner = OrtSession::from_file_with_runtime(runtime, path, config)?;
        Self::from_session(inner)
    }

    fn from_session(inner: OrtSession) -> Result<Self, OnnxError> {
        let inputs = inner.inputs();
        if inputs.len() < 4 {
            return Err(OnnxError::InvalidModel {
                path: inner.model_path().to_path_buf(),
                message: format!(
                    "melos-sustain-coart.onnx expects 4 inputs (mel_coarse, f0_hz, edit_mask, anchor_mask), got {}",
                    inputs.len()
                ),
            });
        }
        let n_mels = inputs[0]
            .dims
            .get(1)
            .copied()
            .filter(|&d| d > 0)
            .unwrap_or(128) as usize;
        Ok(Self { inner, n_mels })
    }

    fn run_window(
        &self,
        mel_coarse: ArrayView2<'_, f32>,
        f0_cond: &[f32],
        edit_mask: &[f32],
        anchor_mask: &[f32],
    ) -> Result<Array2<f32>, OnnxError> {
        let (rows, frames) = mel_coarse.dim();
        if rows != self.n_mels {
            return Err(OnnxError::ShapeMismatch {
                expected: format!("[{}, T]", self.n_mels),
                actual: format!("[{rows}, {frames}]"),
            });
        }
        if f0_cond.len() != frames || edit_mask.len() != frames || anchor_mask.len() != frames {
            return Err(OnnxError::ShapeMismatch {
                expected: format!("f0/masks length == {frames}"),
                actual: format!(
                    "f0={}, edit={}, anchor={}",
                    f0_cond.len(),
                    edit_mask.len(),
                    anchor_mask.len()
                ),
            });
        }
        if !edit_mask.iter().any(|&m| m > 1e-4) {
            return Ok(mel_coarse.to_owned());
        }

        let padded = frames < MIN_NEURAL_WINDOW_FRAMES;
        let run_frames = frames.max(MIN_NEURAL_WINDOW_FRAMES);
        let mel_pad;
        let f0_pad;
        let edit_pad;
        let anc_pad;
        let (mel_view, f0_sl, edit_sl, anc_sl) = if padded {
            mel_pad = pad_edge_2d_to_min_frames(mel_coarse, run_frames);
            f0_pad = pad_edge_slice_to_min_frames(f0_cond, run_frames);
            edit_pad = pad_edge_slice_to_min_frames(edit_mask, run_frames);
            anc_pad = pad_edge_slice_to_min_frames(anchor_mask, run_frames);
            (
                mel_pad.view(),
                f0_pad.as_slice(),
                edit_pad.as_slice(),
                anc_pad.as_slice(),
            )
        } else {
            (mel_coarse, f0_cond, edit_mask, anchor_mask)
        };

        let mel_flat = contiguous_f32_slice(mel_view);
        let t_i64 = run_frames as i64;
        let m_i64 = self.n_mels as i64;
        let mel_shape = [1_i64, m_i64, t_i64];
        let f0_shape = [1_i64, t_i64];
        let mask_shape = [1_i64, 1_i64, t_i64];

        let mut outputs = self.inner.run_f32(
            &[
                ("mel_coarse", &mel_shape, &mel_flat),
                ("f0_hz", &f0_shape, f0_sl),
                ("edit_mask", &mask_shape, edit_sl),
                ("anchor_mask", &mask_shape, anc_sl),
            ],
            &["mel_refined"],
        )?;
        let (_, data) = outputs.pop().ok_or_else(|| OnnxError::InvalidInput {
            message: "melos-sustain-coart returned no output tensor".into(),
        })?;
        // Finite/NaN exit guard: never allow non-finite values to poison downstream smoothing or vocoder
        if !data.iter().all(|v| v.is_finite()) {
            log::warn!(
                "melos-sustain-coart returned non-finite output on {frames}-frame window; falling back to mel_coarse"
            );
            return Ok(mel_coarse.to_owned());
        }
        let full = Array2::from_shape_vec((self.n_mels, run_frames), data).map_err(|e| {
            OnnxError::ShapeMismatch {
                expected: format!("[{}, {run_frames}]", self.n_mels),
                actual: e.to_string(),
            }
        })?;
        Ok(if padded {
            full.slice(s![.., ..frames]).to_owned()
        } else {
            full
        })
    }

    /// Refine sustained tails and cross-note overlaps on `[128, T]` log-Mel.
    /// Automatically preserves global note-local anchor frames across `>2048`-frame chunks (`23.8s+`).
    pub fn refine(
        &self,
        mel_coarse: ArrayView2<'_, f32>,
        f0_hz: &[f32],
        edit_mask: &[f32],
        anchor_mask: &[f32],
    ) -> Result<Array2<f32>, OnnxError> {
        let (rows, frames) = mel_coarse.dim();
        if rows != self.n_mels {
            return Err(OnnxError::ShapeMismatch {
                expected: format!("[{}, T]", self.n_mels),
                actual: format!("[{rows}, {frames}]"),
            });
        }
        if f0_hz.len() != frames || edit_mask.len() != frames || anchor_mask.len() != frames {
            return Err(OnnxError::ShapeMismatch {
                expected: format!("f0/masks length == {frames}"),
                actual: format!(
                    "f0={}, edit={}, anchor={}",
                    f0_hz.len(),
                    edit_mask.len(),
                    anchor_mask.len()
                ),
            });
        }
        if frames == 0 {
            return Ok(mel_coarse.to_owned());
        }
        if frames > MAX_NEURAL_FRAMES {
            return Err(OnnxError::InvalidInput {
                message: format!("neural frame count {frames} exceeds limit {MAX_NEURAL_FRAMES}"),
            });
        }
        if !edit_mask.iter().any(|&m| m > 1e-4) {
            return Ok(mel_coarse.to_owned());
        }

        let f0_cond = estimate_mel_comb_f0_contour(mel_coarse, f0_hz);

        if frames <= NEURAL_CHUNK_THRESHOLD_FRAMES {
            let mut out = self.run_window(mel_coarse, &f0_cond, edit_mask, anchor_mask)?;
            stabilize_sustain_and_coart_envelope(
                mel_coarse,
                &mut out,
                f0_hz,
                edit_mask,
                anchor_mask,
            );
            return Ok(out);
        }

        let mut out = mel_coarse.to_owned();
        let mut core_start = 0usize;
        while core_start < frames {
            let core_end = (core_start + NEURAL_CHUNK_STEP_FRAMES).min(frames);
            let win_start = core_start.saturating_sub(NEURAL_CHUNK_CONTEXT_FRAMES);
            let win_end =
                (core_end + NEURAL_CHUNK_CONTEXT_FRAMES + NEURAL_CHUNK_OVERLAP_FRAMES).min(frames);
            let win_len = win_end - win_start;

            // Cross-chunk anchor preservation: if this chunk lacks >= 6 active anchor frames,
            // prepend up to 16 nearest preceding note-local anchor frames (`anchor=1, edit=0`)
            // so 12s-30s sustained notes never lose their true vowel anchor in later chunks!
            let local_anc_count = anchor_mask[win_start..win_end]
                .iter()
                .filter(|&&a| a > 0.5)
                .count();
            let mut prefix_indices: Vec<usize> = Vec::new();
            if local_anc_count < 6 && win_start > 0 {
                // Only back-search into the SAME continuous voiced island (never cross a rest or
                // unvoiced consonant boundary into an earlier note!).
                let mut crossed_voiced = f0_hz[win_start] >= 45.0;
                for a in (0..win_start).rev() {
                    if f0_hz[a] < 45.0 {
                        if crossed_voiced || !prefix_indices.is_empty() {
                            break;
                        }
                        continue;
                    }
                    crossed_voiced = true;
                    if anchor_mask[a] > 0.5 {
                        prefix_indices.push(a);
                        if prefix_indices.len() >= MAX_CHUNK_ANCHOR_PREFIX {
                            break;
                        }
                    }
                }
                prefix_indices.reverse();
            }

            let win_mel = if prefix_indices.is_empty() {
                self.run_window(
                    mel_coarse.slice(s![.., win_start..win_end]),
                    &f0_cond[win_start..win_end],
                    &edit_mask[win_start..win_end],
                    &anchor_mask[win_start..win_end],
                )?
            } else {
                let p_len = prefix_indices.len();
                let ext_len = p_len + win_len;
                let mut ext_mel = Array2::<f32>::zeros((self.n_mels, ext_len));
                let mut ext_f0 = Vec::with_capacity(ext_len);
                let mut ext_edit = Vec::with_capacity(ext_len);
                let mut ext_anc = Vec::with_capacity(ext_len);
                for (pi, &src_idx) in prefix_indices.iter().enumerate() {
                    ext_mel.column_mut(pi).assign(&mel_coarse.column(src_idx));
                    ext_f0.push(f0_cond[src_idx]);
                    ext_edit.push(0.0);
                    ext_anc.push(1.0);
                }
                ext_mel
                    .slice_mut(s![.., p_len..])
                    .assign(&mel_coarse.slice(s![.., win_start..win_end]));
                ext_f0.extend_from_slice(&f0_cond[win_start..win_end]);
                ext_edit.extend_from_slice(&edit_mask[win_start..win_end]);
                ext_anc.extend_from_slice(&anchor_mask[win_start..win_end]);

                let ext_out = self.run_window(ext_mel.view(), &ext_f0, &ext_edit, &ext_anc)?;
                ext_out.slice(s![.., p_len..]).to_owned()
            };

            let write_end = (core_end + NEURAL_CHUNK_OVERLAP_FRAMES).min(frames);
            for t in core_start..write_end {
                let local_t = t - win_start;
                let w_new = if core_start > 0 && t < core_start + NEURAL_CHUNK_OVERLAP_FRAMES {
                    let frac =
                        (t - core_start + 1) as f32 / (NEURAL_CHUNK_OVERLAP_FRAMES as f32 + 1.0);
                    0.5 - 0.5 * (std::f32::consts::PI * frac).cos()
                } else {
                    1.0
                };
                for m in 0..self.n_mels {
                    out[[m, t]] = out[[m, t]] * (1.0 - w_new) + win_mel[[m, local_t]] * w_new;
                }
            }
            if core_end >= frames {
                break;
            }
            core_start = core_end;
        }
        stabilize_sustain_and_coart_envelope(mel_coarse, &mut out, f0_hz, edit_mask, anchor_mask);
        Ok(out)
    }

    pub fn warmup(&self) -> Result<(), OnnxError> {
        let dummy_mel = Array2::<f32>::from_elem((self.n_mels, 32), -6.0);
        let dummy_f0 = vec![261.63_f32; 32];
        let mut dummy_edit = vec![0.0_f32; 32];
        dummy_edit[16..].fill(1.0);
        let dummy_anchor = vec![1.0_f32; 32];
        let _ = self.run_window(dummy_mel.view(), &dummy_f0, &dummy_edit, &dummy_anchor)?;
        Ok(())
    }

    pub fn execution_provider(&self) -> &ExecutionProvider {
        self.inner.execution_provider()
    }

    pub fn is_gpu_ep(&self) -> bool {
        self.inner.is_gpu_ep()
    }

    pub fn fallback_reason(&self) -> Option<&str> {
        self.inner.fallback_reason()
    }

    pub fn model_path(&self) -> &Path {
        self.inner.model_path()
    }
}

/// Output of [`StyleAdapterSession::adapt`]: styled `[128, T]` log-Mel and `[3, T]` subharmonic growl curves.
#[derive(Debug, Clone)]
pub struct StyleAdapterOutput {
    pub mel_styled: Array2<f32>,
    /// `[3, T]` in `[0.0, 1.0]`: row 0 = `f0/2` gain, row 1 = `f0/3` gain, row 2 = supraglottic AM depth.
    pub growl_sub_ctrl: Array2<f32>,
}

/// ONNX Runtime inference session for `melos-style-adapter.onnx` (`~6.4M` 2D FiLM U-Net).
pub struct StyleAdapterSession {
    inner: OrtSession,
    n_mels: usize,
}

impl StyleAdapterSession {
    pub fn load(path: impl AsRef<Path>, device: DevicePreference) -> Result<Self, OnnxError> {
        Self::load_with_config(path, &SessionConfig::with_device(device))
    }

    pub fn load_with_config(
        path: impl AsRef<Path>,
        config: &SessionConfig,
    ) -> Result<Self, OnnxError> {
        let inner = OrtSession::from_file(path, config)?;
        Self::from_session(inner)
    }

    pub fn load_with_runtime(
        runtime: Arc<OrtRuntime>,
        path: impl AsRef<Path>,
        config: &SessionConfig,
    ) -> Result<Self, OnnxError> {
        let inner = OrtSession::from_file_with_runtime(runtime, path, config)?;
        Self::from_session(inner)
    }

    fn from_session(inner: OrtSession) -> Result<Self, OnnxError> {
        let inputs = inner.inputs();
        if inputs.len() < 3 {
            return Err(OnnxError::InvalidModel {
                path: inner.model_path().to_path_buf(),
                message: format!(
                    "melos-style-adapter.onnx expects 3 inputs (mel_in, f0_hz, style_ctrl), got {}",
                    inputs.len()
                ),
            });
        }
        let n_mels = inputs[0]
            .dims
            .get(1)
            .copied()
            .filter(|&d| d > 0)
            .unwrap_or(128) as usize;
        Ok(Self { inner, n_mels })
    }

    fn run_window(
        &self,
        mel_in: ArrayView2<'_, f32>,
        f0_cond: &[f32],
        style_ctrl: ArrayView2<'_, f32>,
    ) -> Result<(Array2<f32>, Array2<f32>), OnnxError> {
        let (_, frames) = mel_in.dim();
        if !style_ctrl.iter().any(|&v| v.abs() > 1e-4) {
            return Ok((mel_in.to_owned(), Array2::<f32>::zeros((3, frames))));
        }

        let padded = frames < MIN_NEURAL_WINDOW_FRAMES;
        let run_frames = frames.max(MIN_NEURAL_WINDOW_FRAMES);
        let mel_pad;
        let f0_pad;
        let ctrl_pad;
        let (mel_view, f0_sl, ctrl_view) = if padded {
            mel_pad = pad_edge_2d_to_min_frames(mel_in, run_frames);
            f0_pad = pad_edge_slice_to_min_frames(f0_cond, run_frames);
            ctrl_pad = pad_edge_2d_to_min_frames(style_ctrl, run_frames);
            (mel_pad.view(), f0_pad.as_slice(), ctrl_pad.view())
        } else {
            (mel_in, f0_cond, style_ctrl)
        };

        let mel_flat = contiguous_f32_slice(mel_view);
        let ctrl_flat = contiguous_f32_slice(ctrl_view);
        let t_i64 = run_frames as i64;
        let mel_shape = [1_i64, self.n_mels as i64, t_i64];
        let f0_shape = [1_i64, t_i64];
        let ctrl_shape = [1_i64, 5_i64, t_i64];

        let outputs = self.inner.run_f32(
            &[
                ("mel_in", &mel_shape, &mel_flat),
                ("f0_hz", &f0_shape, f0_sl),
                ("style_ctrl", &ctrl_shape, &ctrl_flat),
            ],
            &["mel_styled", "growl_sub_ctrl"],
        )?;
        if outputs.len() < 2 {
            return Err(OnnxError::InvalidInput {
                message: "melos-style-adapter returned fewer than 2 outputs".into(),
            });
        }
        let mut it = outputs.into_iter();
        let (_, mel_data) = it.next().unwrap();
        let (_, growl_data) = it.next().unwrap();

        if !mel_data.iter().all(|v| v.is_finite()) || !growl_data.iter().all(|v| v.is_finite()) {
            log::warn!(
                "melos-style-adapter returned non-finite output on {frames}-frame window; falling back to mel_in"
            );
            return Ok((mel_in.to_owned(), Array2::<f32>::zeros((3, frames))));
        }

        let mel_styled =
            Array2::from_shape_vec((self.n_mels, run_frames), mel_data).map_err(|e| {
                OnnxError::ShapeMismatch {
                    expected: format!("[{}, {run_frames}]", self.n_mels),
                    actual: e.to_string(),
                }
            })?;
        let growl_sub = Array2::from_shape_vec((3, run_frames), growl_data).map_err(|e| {
            OnnxError::ShapeMismatch {
                expected: format!("[3, {run_frames}]"),
                actual: e.to_string(),
            }
        })?;
        if padded {
            Ok((
                mel_styled.slice(s![.., ..frames]).to_owned(),
                growl_sub.slice(s![.., ..frames]).to_owned(),
            ))
        } else {
            Ok((mel_styled, growl_sub))
        }
    }

    /// Adapt `[128, T]` log-Mel with `[5, T]` normalized controls `[ht, ho, hr, hb, hg]`.
    /// Automatically chunks `>2048`-frame (`>23.8s`) phrases with cosine overlap-crossfade.
    pub fn adapt(
        &self,
        mel_in: ArrayView2<'_, f32>,
        f0_hz: &[f32],
        style_ctrl: ArrayView2<'_, f32>,
    ) -> Result<StyleAdapterOutput, OnnxError> {
        let (rows, frames) = mel_in.dim();
        if rows != self.n_mels {
            return Err(OnnxError::ShapeMismatch {
                expected: format!("[{}, T]", self.n_mels),
                actual: format!("[{rows}, {frames}]"),
            });
        }
        if style_ctrl.dim() != (5, frames) || f0_hz.len() != frames {
            return Err(OnnxError::ShapeMismatch {
                expected: format!("f0=[{frames}], style_ctrl=[5, {frames}]"),
                actual: format!("f0=[{}], style_ctrl={:?}", f0_hz.len(), style_ctrl.dim()),
            });
        }
        if frames == 0 || !style_ctrl.iter().any(|&v| v.abs() > 1e-4) {
            return Ok(StyleAdapterOutput {
                mel_styled: mel_in.to_owned(),
                growl_sub_ctrl: Array2::<f32>::zeros((3, frames)),
            });
        }
        if frames > MAX_NEURAL_FRAMES {
            return Err(OnnxError::InvalidInput {
                message: format!("neural frame count {frames} exceeds limit {MAX_NEURAL_FRAMES}"),
            });
        }

        let f0_cond = estimate_mel_comb_f0_contour(mel_in, f0_hz);
        let (mut mel_styled, mut growl_sub_ctrl) = if frames <= NEURAL_CHUNK_THRESHOLD_FRAMES {
            self.run_window(mel_in, &f0_cond, style_ctrl)?
        } else {
            let mut out_mel = mel_in.to_owned();
            let mut out_gr = Array2::<f32>::zeros((3, frames));
            let mut core_start = 0usize;
            while core_start < frames {
                let core_end = (core_start + NEURAL_CHUNK_STEP_FRAMES).min(frames);
                let win_start = core_start.saturating_sub(NEURAL_CHUNK_CONTEXT_FRAMES);
                let win_end =
                    (core_end + NEURAL_CHUNK_CONTEXT_FRAMES + NEURAL_CHUNK_OVERLAP_FRAMES)
                        .min(frames);
                let (w_mel, w_gr) = self.run_window(
                    mel_in.slice(s![.., win_start..win_end]),
                    &f0_cond[win_start..win_end],
                    style_ctrl.slice(s![.., win_start..win_end]),
                )?;
                let write_end = (core_end + NEURAL_CHUNK_OVERLAP_FRAMES).min(frames);
                for t in core_start..write_end {
                    let local_t = t - win_start;
                    let w_new = if core_start > 0 && t < core_start + NEURAL_CHUNK_OVERLAP_FRAMES {
                        let frac = (t - core_start + 1) as f32
                            / (NEURAL_CHUNK_OVERLAP_FRAMES as f32 + 1.0);
                        0.5 - 0.5 * (std::f32::consts::PI * frac).cos()
                    } else {
                        1.0
                    };
                    for m in 0..self.n_mels {
                        out_mel[[m, t]] =
                            out_mel[[m, t]] * (1.0 - w_new) + w_mel[[m, local_t]] * w_new;
                    }
                    for g in 0..3 {
                        out_gr[[g, t]] =
                            out_gr[[g, t]] * (1.0 - w_new) + w_gr[[g, local_t]] * w_new;
                    }
                }
                if core_end >= frames {
                    break;
                }
                core_start = core_end;
            }
            (out_mel, out_gr)
        };

        apply_style_equal_loudness(mel_in, &mut mel_styled, f0_hz, style_ctrl);
        for t in 0..frames {
            let sub_tot = growl_sub_ctrl[[0, t]] + growl_sub_ctrl[[1, t]];
            if sub_tot > 1e-4 && f0_hz[t] >= 45.0 {
                let high_reg = 1.0 / (1.0 + (-(f0_hz[t] - 300.0) / 55.0).exp());
                let w2 = 0.76 * (1.0 - 0.55 * high_reg);
                let w3 = 0.16 + 0.58 * high_reg;
                let w_sum = (w2 + w3).max(1e-5);
                growl_sub_ctrl[[0, t]] = (sub_tot * (w2 / w_sum)).clamp(0.0, 1.0);
                growl_sub_ctrl[[1, t]] = (sub_tot * (w3 / w_sum)).clamp(0.0, 1.0);
            }
        }

        Ok(StyleAdapterOutput {
            mel_styled,
            growl_sub_ctrl,
        })
    }

    pub fn warmup(&self) -> Result<(), OnnxError> {
        let dummy_mel = Array2::<f32>::from_elem((self.n_mels, 32), -6.0);
        let dummy_f0 = vec![261.63_f32; 32];
        let mut dummy_ctrl = Array2::<f32>::zeros((5, 32));
        dummy_ctrl.row_mut(0).fill(0.5);
        let _ = self.adapt(dummy_mel.view(), &dummy_f0, dummy_ctrl.view())?;
        Ok(())
    }

    pub fn execution_provider(&self) -> &ExecutionProvider {
        self.inner.execution_provider()
    }

    pub fn is_gpu_ep(&self) -> bool {
        self.inner.is_gpu_ep()
    }

    pub fn fallback_reason(&self) -> Option<&str> {
        self.inner.fallback_reason()
    }

    pub fn model_path(&self) -> &Path {
        self.inner.model_path()
    }
}

struct PitchFormantTables {
    freqs_hz: [f32; 128],
    df_hz: [f32; 128],
    tract_base: [f32; 128],
}

fn pitch_formant_tables() -> &'static PitchFormantTables {
    static TABLES: OnceLock<PitchFormantTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let f_sp = 200.0_f64 / 3.0;
        let min_log_hz = 1000.0_f64;
        let min_log_mel = min_log_hz / f_sp;
        let logstep = 6.4_f64.ln() / 27.0;
        let hz_to_mel = |f: f64| -> f64 {
            if f >= min_log_hz {
                min_log_mel + (f / min_log_hz).ln() / logstep
            } else {
                f / f_sp
            }
        };
        let mel_to_hz = |m: f64| -> f64 {
            if m >= min_log_mel {
                min_log_hz * (logstep * (m - min_log_mel)).exp()
            } else {
                f_sp * m
            }
        };
        let m_lo = hz_to_mel(40.0);
        let m_hi = hz_to_mel(16000.0);
        let mut freqs_hz = [0.0_f32; 128];
        let mut df_hz = [0.0_f32; 128];
        let mut tract_base = [0.0_f32; 128];
        for i in 0..128 {
            let frac = (i + 1) as f64 / 129.0;
            let f = mel_to_hz(m_lo + (m_hi - m_lo) * frac) as f32;
            freqs_hz[i] = f;
            // Fant (1975) / Hillenbrand (1995) nonlinear tract scaling:
            // strongest across F1..F3 (with F2 pharynx/mouth peak around 1.55 kHz),
            // tapering to <0.04 above 5.5 kHz so sibilants (s/sh/ch/t/f) stay crisp & pinned.
            let f2_boost = 0.14 * (-0.5 * (((f.max(60.0) / 1550.0).log2()) / 0.72).powi(2)).exp();
            let hi_taper = 1.0 / (1.0 + ((f - 4400.0) / 350.0).exp());
            tract_base[i] = (1.0 + f2_boost) * hi_taper;
        }
        for i in 0..128 {
            df_hz[i] = if i == 0 {
                (freqs_hz[1] - freqs_hz[0]).max(1.0)
            } else if i == 127 {
                (freqs_hz[127] - freqs_hz[126]).max(1.0)
            } else {
                (0.5 * (freqs_hz[i + 1] - freqs_hz[i - 1])).max(1.0)
            };
        }
        PitchFormantTables {
            freqs_hz,
            df_hz,
            tract_base,
        }
    })
}

/// Applies F0-locked, sibilant-safe nonlinear Fant/Hillenbrand vocal-tract formant warping in Mel
/// domain (`gender_ctrl` in `[-1, 1]`, matching UTAU `g / 100.0`):
/// - Separates the broad vocal-tract formant envelope (`col_env`) from the `k * F0` harmonic comb
///   fine structure (`col_fine = col_orig - col_env`) across **all 128 Mel bins** using an
///   F0-adaptive Gaussian smoother (`sigma(m, F0) = clamp(0.58 * F0 / df(m), 2.2, 4.2)` bins).
/// - Warps **only** `col_env` with bounded Catmull-Rom cubic interpolation (`col_out = col_orig +
///   vg * (warped_env - col_env)`), keeping harmonic peaks locked to `k * f0_target` across
///   `1.0–4.5 kHz` (`F2..F4`) so `PC-NSF-HiFiGAN` never suffers harmonic-comb mismatch hoarseness
///   on high-register vocals (`F0 = 350–800 Hz`).
/// - Above `5.2 kHz` and on unvoiced/high-band fricative frames (`s/sh/ch/z/f/t`), preserves exact
///   sibilant crispness with zero lisping or hiss amplification.
fn apply_nonlinear_sibilant_safe_formant_warp(
    mel: &mut Array2<f32>,
    f0_tgt: &[f32],
    f0_src: &[f32],
    gender_ctrl: &[f32],
) {
    let (n_mels, frames) = mel.dim();
    if frames == 0 || n_mels != 128 || !gender_ctrl.iter().any(|&g| g.abs() > 1e-4) {
        return;
    }
    let tables = pitch_formant_tables();
    let freqs = &tables.freqs_hz;
    let df_hz = &tables.df_hz;
    let tract_base = &tables.tract_base;

    // 1. Compute voiced vowel gate (suppresses warping on unvoiced consonants & voiced fricatives)
    let mut raw_gate = vec![0.0_f32; frames];
    let mut voiced = vec![false; frames];
    for t in 0..frames {
        if f0_tgt[t] < 45.0 || gender_ctrl[t].abs() <= 1e-4 {
            continue;
        }
        voiced[t] = true;
        let mut low_sum = 0.0_f32;
        for m in 4..48 {
            low_sum += mel[[m, t]];
        }
        let mut hi_sum = 0.0_f32;
        for m in 84..120 {
            hi_sum += mel[[m, t]];
        }
        let low_e = low_sum / 44.0;
        let hi_e = hi_sum / 36.0;
        let hf_dom = ((hi_e - low_e + 1.5) / 2.2).clamp(0.0, 1.0);
        raw_gate[t] = 1.0 - 0.90 * hf_dom;
    }

    let mut vowel_gate = vec![0.0_f32; frames];
    for t in 0..frames {
        if !voiced[t] {
            continue;
        }
        let mut acc = 0.50 * raw_gate[t];
        let mut wsum = 0.50_f32;
        if t > 0 && voiced[t - 1] {
            acc += 0.25 * raw_gate[t - 1];
            wsum += 0.25;
        }
        if t + 1 < frames && voiced[t + 1] {
            acc += 0.25 * raw_gate[t + 1];
            wsum += 0.25;
        }
        vowel_gate[t] = (acc / wsum).clamp(0.0, 1.0);
    }

    // 2. Per-frame source-filter F0-locked nonlinear Catmull-Rom formant-envelope warp
    let mut col_orig = [0.0_f32; 128];
    let mut col_env = [0.0_f32; 128];
    let mut col_out = [0.0_f32; 128];
    const ENV_RADIUS: isize = 8;

    for t in 0..frames {
        let vg = vowel_gate[t];
        if vg <= 1e-4 {
            continue;
        }
        let g_t = gender_ctrl[t].clamp(-1.0, 1.0);
        let f0_t = f0_tgt[t].clamp(45.0, 1200.0);
        let f0_comb = f0_t.max(f0_src[t].clamp(0.0, 1200.0));
        let f0_slope = (0.25 * f0_t).max(35.0);

        for m in 0..128 {
            col_orig[m] = mel[[m, t]];
        }

        // Extract broad vocal-tract formant envelope across ALL 128 bins using an F0-adaptive
        // Gaussian whose width tracks local harmonic spacing `F0 / df(m)`. This removes narrow
        // `k * F0` harmonic ripples from `col_env` so warping `col_env` shifts formants (F1..F4)
        // cleanly while leaving the harmonic comb (`col_orig - col_env`) 100% locked to `f0_t`.
        for m in 0..128 {
            if col_orig[m] <= -19.8 {
                col_env[m] = col_orig[m];
                continue;
            }
            let sigma = (0.58 * f0_comb / df_hz[m]).clamp(2.2, 4.2);
            let inv_2s2 = 0.5 / (sigma * sigma);
            let mut sum = 0.0_f32;
            let mut wsum = 0.0_f32;
            for d in -ENV_RADIUS..=ENV_RADIUS {
                let idx = (m as isize + d).clamp(0, 127) as usize;
                let v = col_orig[idx];
                if v <= -19.8 {
                    continue;
                }
                let w = (-((d * d) as f32) * inv_2s2).exp();
                sum += w * v;
                wsum += w;
            }
            col_env[m] = if wsum > 1e-6 { sum / wsum } else { col_orig[m] };
        }

        for m in 0..128 {
            if col_orig[m] <= -19.8 {
                col_out[m] = col_orig[m];
                continue;
            }
            let f_m = freqs[m];
            let f0_guard = 0.20 + 0.80 / (1.0 + (-((f_m - 1.25 * f0_t) / f0_slope)).exp());
            let w_m = f0_guard * tract_base[m];
            // Combined with `melos-pitch-formant.onnx`'s neural residual, `0.48 * g_t` matches
            // UTAU's `-g * 0.06` formant shift across F1..F3 while keeping harmonics & sibilants pinned!
            let scale_m = 2.0_f32.powf(0.48 * g_t * w_m);
            let src_hz = (f_m * scale_m).clamp(freqs[0], freqs[127]);

            let q = match freqs.binary_search_by(|v| v.total_cmp(&src_hz)) {
                Ok(idx) => idx as f32,
                Err(0) => 0.0,
                Err(idx) if idx >= 128 => 127.0,
                Err(idx) => {
                    let f0 = freqs[idx - 1];
                    let f1 = freqs[idx];
                    (idx - 1) as f32 + ((src_hz - f0) / (f1 - f0).max(1e-6)).clamp(0.0, 1.0)
                }
            };

            let i1 = (q.floor() as usize).min(127);
            let frac = q - i1 as f32;
            let i0 = i1.saturating_sub(1);
            let i2 = (i1 + 1).min(127);
            let i3 = (i1 + 2).min(127);
            let (p0, p1, p2, p3) = (col_env[i0], col_env[i1], col_env[i2], col_env[i3]);
            let t2 = frac * frac;
            let t3 = t2 * frac;
            let cubic = 0.5
                * ((2.0 * p1)
                    + (-p0 + p2) * frac
                    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                    + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
            let warped_env = cubic.clamp(p1.min(p2) - 0.15, p1.max(p2) + 0.15);
            // Pure smooth vocal-tract transfer delta: preserves 100% of `col_orig - col_env` comb!
            let delta_env = warped_env - col_env[m];
            col_out[m] = (col_orig[m] + vg * delta_env).clamp(MEL_FLOOR_LN, 2.6);
        }

        for m in 0..128 {
            mel[[m, t]] = col_out[m];
        }
    }
}

/// Applies smooth middle-ear L2 equal-loudness conservation to `PitchFormantSession` output so
/// nonlinear `g` formant shifts and `±12`-semitone pitch-comb realignments never jump loudness.
fn apply_pitch_formant_equal_loudness(
    mel_in: ArrayView2<'_, f32>,
    mel_out: &mut Array2<f32>,
    f0_tgt: &[f32],
    gender_ctrl: &[f32],
    f0_src: &[f32],
) {
    let (n_mels, frames) = mel_out.dim();
    if frames == 0 || n_mels < 32 {
        return;
    }
    let m_lo = 4usize;
    let m_hi = 96usize.min(n_mels);
    let mut raw_comp = vec![0.0_f32; frames];
    let mut active = vec![false; frames];

    for t in 0..frames {
        if f0_tgt[t] < 45.0 {
            for m in 0..n_mels {
                mel_out[[m, t]] = mel_in[[m, t]];
            }
            continue;
        }
        let pitch_act = if f0_src[t] >= 45.0 {
            (12.0 * (f0_tgt[t] / f0_src[t]).log2()).abs() >= 0.5
        } else {
            false
        };
        if gender_ctrl[t].abs() <= 1e-4 && !pitch_act {
            continue;
        }
        active[t] = true;
        let mut p_in = 1e-12_f32;
        let mut p_out = 1e-12_f32;
        for m in m_lo..m_hi {
            let w = middle_ear_mel_weight(m);
            p_in += w * (2.0 * mel_in[[m, t]].clamp(-15.0, 3.5)).exp();
            p_out += w * (2.0 * mel_out[[m, t]].clamp(-15.0, 3.5)).exp();
        }
        let e_in = 0.5 * p_in.ln();
        let e_out = 0.5 * p_out.ln();
        if e_in > -11.5 {
            raw_comp[t] = (e_in - e_out).clamp(-1.25, 1.25);
        }
    }

    let comp_sm = smooth_1d_hanning_voiced(&raw_comp, &active, 5);
    let freqs_opt = (n_mels == 128).then(|| &pitch_formant_tables().freqs_hz);
    for t in 0..frames {
        if !active[t] || comp_sm[t].abs() <= 1e-6 {
            continue;
        }
        let gain = comp_sm[t];
        for m in 0..n_mels {
            let v = mel_out[[m, t]];
            if v > -19.8 {
                let band_w = if let Some(freqs) = freqs_opt {
                    1.0 / (1.0 + ((freqs[m] - 4800.0) / 450.0).exp())
                } else {
                    1.0
                };
                mel_out[[m, t]] = (v + gain * band_w).clamp(MEL_FLOOR_LN, 2.6);
            }
        }
    }
}

/// ONNX Runtime inference session for `melos-pitch-formant.onnx` (Scheme 2: Zero-Shot Pitch-Comb
/// Re-Aligner & Sibilant-Safe Nonlinear Vocal-Tract `g` Disentangler).
pub struct PitchFormantSession {
    inner: OrtSession,
    n_mels: usize,
}

impl PitchFormantSession {
    pub fn load(path: impl AsRef<Path>, device: DevicePreference) -> Result<Self, OnnxError> {
        Self::load_with_config(path, &SessionConfig::with_device(device))
    }

    pub fn load_with_config(
        path: impl AsRef<Path>,
        config: &SessionConfig,
    ) -> Result<Self, OnnxError> {
        let inner = OrtSession::from_file(path, config)?;
        Self::from_session(inner)
    }

    pub fn load_with_runtime(
        runtime: Arc<OrtRuntime>,
        path: impl AsRef<Path>,
        config: &SessionConfig,
    ) -> Result<Self, OnnxError> {
        let inner = OrtSession::from_file_with_runtime(runtime, path, config)?;
        Self::from_session(inner)
    }

    fn from_session(inner: OrtSession) -> Result<Self, OnnxError> {
        let inputs = inner.inputs();
        if inputs.len() < 4 {
            return Err(OnnxError::InvalidModel {
                path: inner.model_path().to_path_buf(),
                message: format!(
                    "melos-pitch-formant.onnx expects 4 inputs (mel_in, f0_src, f0_tgt, gender_ctrl), got {}",
                    inputs.len()
                ),
            });
        }
        let n_mels = inputs[0]
            .dims
            .get(1)
            .copied()
            .filter(|&d| d > 0)
            .unwrap_or(128) as usize;
        Ok(Self { inner, n_mels })
    }

    fn run_window(
        &self,
        mel_in: ArrayView2<'_, f32>,
        f0_src: &[f32],
        f0_tgt: &[f32],
        gender_ctrl: &[f32],
    ) -> Result<Array2<f32>, OnnxError> {
        let (_, frames) = mel_in.dim();
        let padded = frames < MIN_NEURAL_WINDOW_FRAMES;
        let run_frames = frames.max(MIN_NEURAL_WINDOW_FRAMES);
        let mel_pad;
        let f0s_pad;
        let f0t_pad;
        let g_pad;
        let (mel_view, f0s_sl, f0t_sl, g_sl) = if padded {
            mel_pad = pad_edge_2d_to_min_frames(mel_in, run_frames);
            f0s_pad = pad_edge_slice_to_min_frames(f0_src, run_frames);
            f0t_pad = pad_edge_slice_to_min_frames(f0_tgt, run_frames);
            g_pad = pad_edge_slice_to_min_frames(gender_ctrl, run_frames);
            (
                mel_pad.view(),
                f0s_pad.as_slice(),
                f0t_pad.as_slice(),
                g_pad.as_slice(),
            )
        } else {
            (mel_in, f0_src, f0_tgt, gender_ctrl)
        };

        let mel_flat = contiguous_f32_slice(mel_view);
        let t_i64 = run_frames as i64;
        let mel_shape = [1_i64, self.n_mels as i64, t_i64];
        let f0_shape = [1_i64, t_i64];
        let g_shape = [1_i64, 1_i64, t_i64];

        let mut outputs = self.inner.run_f32(
            &[
                ("mel_in", &mel_shape, &mel_flat),
                ("f0_src", &f0_shape, f0s_sl),
                ("f0_tgt", &f0_shape, f0t_sl),
                ("gender_ctrl", &g_shape, g_sl),
            ],
            &["mel_out"],
        )?;
        let (_, mel_data) = outputs.pop().ok_or_else(|| OnnxError::InvalidInput {
            message: "melos-pitch-formant returned no output tensor".into(),
        })?;
        if !mel_data.iter().all(|v| v.is_finite()) {
            log::warn!(
                "melos-pitch-formant returned non-finite output on {frames}-frame window; falling back to mel_in"
            );
            return Ok(mel_in.to_owned());
        }
        let full = Array2::from_shape_vec((self.n_mels, run_frames), mel_data).map_err(|e| {
            OnnxError::ShapeMismatch {
                expected: format!("[{}, {run_frames}]", self.n_mels),
                actual: e.to_string(),
            }
        })?;
        Ok(if padded {
            full.slice(s![.., ..frames]).to_owned()
        } else {
            full
        })
    }

    /// Re-align harmonic comb from source `F0_origin` onto `f0_target` and apply sibilant-safe
    /// nonlinear vocal-tract formant scaling (`gender_ctrl` in `[-1, 1]`).
    /// Short-circuits in `0 ms` when `|g| == 0` and pitch shift is `< 1.5` semitones.
    pub fn transform(
        &self,
        mel_in: ArrayView2<'_, f32>,
        f0_target: &[f32],
        gender_ctrl: &[f32],
    ) -> Result<Array2<f32>, OnnxError> {
        let (rows, frames) = mel_in.dim();
        if rows != self.n_mels {
            return Err(OnnxError::ShapeMismatch {
                expected: format!("[{}, T]", self.n_mels),
                actual: format!("[{rows}, {frames}]"),
            });
        }
        if f0_target.len() != frames || gender_ctrl.len() != frames {
            return Err(OnnxError::ShapeMismatch {
                expected: format!("f0/gender_ctrl length == {frames}"),
                actual: format!("f0={}, gender_ctrl={}", f0_target.len(), gender_ctrl.len()),
            });
        }
        if frames == 0 || !f0_target.iter().any(|&f| f >= 45.0) {
            return Ok(mel_in.to_owned());
        }
        if frames > MAX_NEURAL_FRAMES {
            return Err(OnnxError::InvalidInput {
                message: format!("neural frame count {frames} exceeds limit {MAX_NEURAL_FRAMES}"),
            });
        }

        let f0_src = estimate_mel_comb_f0_raw(mel_in, f0_target);
        let any_gender = gender_ctrl.iter().any(|&g| g.abs() > 1e-4);
        let any_wide_pitch = (0..frames).any(|t| {
            f0_target[t] >= 45.0
                && f0_src[t] >= 45.0
                && (12.0 * (f0_target[t] / f0_src[t]).log2()).abs() >= 1.5
        });
        if !any_gender && !any_wide_pitch {
            return Ok(mel_in.to_owned());
        }

        let mut mel_out = if frames <= NEURAL_CHUNK_THRESHOLD_FRAMES {
            self.run_window(mel_in, &f0_src, f0_target, gender_ctrl)?
        } else {
            let mut out = mel_in.to_owned();
            let mut core_start = 0usize;
            while core_start < frames {
                let core_end = (core_start + NEURAL_CHUNK_STEP_FRAMES).min(frames);
                let win_start = core_start.saturating_sub(NEURAL_CHUNK_CONTEXT_FRAMES);
                let win_end =
                    (core_end + NEURAL_CHUNK_CONTEXT_FRAMES + NEURAL_CHUNK_OVERLAP_FRAMES)
                        .min(frames);
                let w_mel = self.run_window(
                    mel_in.slice(s![.., win_start..win_end]),
                    &f0_src[win_start..win_end],
                    &f0_target[win_start..win_end],
                    &gender_ctrl[win_start..win_end],
                )?;
                let write_end = (core_end + NEURAL_CHUNK_OVERLAP_FRAMES).min(frames);
                for t in core_start..write_end {
                    let local_t = t - win_start;
                    let w_new = if core_start > 0 && t < core_start + NEURAL_CHUNK_OVERLAP_FRAMES {
                        let frac = (t - core_start + 1) as f32
                            / (NEURAL_CHUNK_OVERLAP_FRAMES as f32 + 1.0);
                        0.5 - 0.5 * (std::f32::consts::PI * frac).cos()
                    } else {
                        1.0
                    };
                    for m in 0..self.n_mels {
                        out[[m, t]] = out[[m, t]] * (1.0 - w_new) + w_mel[[m, local_t]] * w_new;
                    }
                }
                if core_end >= frames {
                    break;
                }
                core_start = core_end;
            }
            out
        };

        apply_nonlinear_sibilant_safe_formant_warp(&mut mel_out, f0_target, &f0_src, gender_ctrl);
        apply_pitch_formant_equal_loudness(mel_in, &mut mel_out, f0_target, gender_ctrl, &f0_src);
        Ok(mel_out)
    }

    pub fn warmup(&self) -> Result<(), OnnxError> {
        let dummy_mel = Array2::<f32>::from_elem((self.n_mels, 32), -6.0);
        let dummy_f0 = vec![261.63_f32; 32];
        let dummy_g = vec![0.35_f32; 32];
        let _ = self.transform(dummy_mel.view(), &dummy_f0, &dummy_g)?;
        Ok(())
    }

    pub fn execution_provider(&self) -> &ExecutionProvider {
        self.inner.execution_provider()
    }

    pub fn is_gpu_ep(&self) -> bool {
        self.inner.is_gpu_ep()
    }

    pub fn fallback_reason(&self) -> Option<&str> {
        self.inner.fallback_reason()
    }

    pub fn model_path(&self) -> &Path {
        self.inner.model_path()
    }
}

#[cfg(test)]
mod pitch_formant_warp_tests {
    use super::*;

    #[test]
    fn high_f0_formant_warp_preserves_harmonic_comb_alignment() {
        let tables = pitch_formant_tables();
        let f0 = 550.0_f32;
        let frames = 16;
        let mut mel = Array2::<f32>::from_elem((128, frames), -9.0);
        // Build a synthetic soprano vocal frame: broad F1/F2 formants + sharp k*F0 harmonic comb
        // across 1.0–4.5 kHz (where old raw-Mel warping caused hoarse comb-valley mismatch).
        for (m, &f) in tables.freqs_hz.iter().enumerate() {
            let f1 = 4.5 * (-0.5 * ((m as f32 - 18.0) / 3.8).powi(2)).exp();
            let f2 = 4.2 * (-0.5 * ((m as f32 - 48.0) / 4.8).powi(2)).exp();
            let sib = 1.5 * (-0.5 * ((m as f32 - 108.0) / 4.0).powi(2)).exp();
            let nearest_k = (f / f0).round().max(1.0);
            let comb = 2.0 * (-0.5 * ((f - nearest_k * f0) / (0.14 * f0)).powi(2)).exp();
            mel.row_mut(m).fill(-9.0 + f1 + f2 + sib + comb);
        }

        let mut warped = mel.clone();
        let f0_vec = vec![f0; frames];
        let g_neg = vec![-0.35_f32; frames];
        apply_nonlinear_sibilant_safe_formant_warp(&mut warped, &f0_vec, &f0_vec, &g_neg);

        // 1. Harmonic comb peaks at 3*F0 (1650 Hz) and 4*F0 (2200 Hz) must stay pinned at their exact
        //    harmonic bins rather than shifting sideways into inter-harmonic valleys!
        for k in [3_usize, 4, 5] {
            let target_hz = (k as f32) * f0;
            let m_peak = (0..128)
                .min_by(|&a, &b| {
                    (tables.freqs_hz[a] - target_hz)
                        .abs()
                        .total_cmp(&(tables.freqs_hz[b] - target_hz).abs())
                })
                .unwrap();
            let local_max = (m_peak.saturating_sub(2)..=(m_peak + 2).min(127))
                .max_by(|&a, &b| warped[[a, 8]].total_cmp(&warped[[b, 8]]))
                .unwrap();
            assert!(
                local_max.abs_diff(m_peak) <= 1,
                "Harmonic k={k} ({target_hz} Hz, bin {m_peak}) drifted to bin {local_max} under g=-35"
            );
        }

        // 2. High-band sibilant (>5.5 kHz, bin 108) must remain tightly protected (<0.05 ln-Mel drift)
        let sib_diff = (warped[[108, 8]] - mel[[108, 8]]).abs();
        assert!(
            sib_diff < 0.05,
            "Sibilant bin 108 drifted by {sib_diff:.4} under g=-35"
        );
    }
}
