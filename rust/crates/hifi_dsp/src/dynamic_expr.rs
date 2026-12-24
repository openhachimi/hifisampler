//! Frame-rate dynamic expression coupling (`Hd`) and monotonic cubic Hermite (Fritsch-Carlson
//! PCHIP) expression trajectory coalescing across same-source and voiced legato slurs.
//!
//! # Guarantees
//! - **Zero-Point Exactness (`Hd == 0`)**: When `Hd == 0` (and no multi-note slur carries stepped
//!   expression values), `style_ctrl` and `gender_ctrl` are 100% bit-identical to static per-note
//!   conditioning.
//! - **Overshoot-Free Monotonicity (PCHIP)**: Multi-note stepped expressions across coalesced slurs
//!   follow Fritsch & Carlson (1980) monotone piecewise cubic Hermite interpolation, guaranteeing
//!   $C^1$ continuity without overshooting local extrema or `[min, max]` control bounds.

use crate::phrase::{PhraseLayout, PhraseNoteMelSlice, PhraseTimelineItem};
use crate::DspError;
use hifi_core::wavtool::WavtoolEnvelope;
use ndarray::Array2;
use std::ops::RangeInclusive;
use std::sync::Arc;

/// Log-Mel silence threshold (`ln(1e-5) + 1.0`) used to confirm voiced energy at slur seams.
const SLUR_VOICED_LOG_MEL_THRESHOLD: f32 = -10.512_925;

/// Reference comfortable mid-register MIDI pitch (`D4 = 62.0`, ~293.66 Hz) for `Hd` pitch-height coupling.
const HD_REF_MIDI: f64 = 62.0;

/// Pitch-height normalization span in semitones (`12.0` = 1 octave).
const HD_PITCH_SPAN_SEMITONES: f64 = 12.0;

/// Positive pitch-slope normalization scale in semitones/second (`24.0` = 2 octaves/sec).
const HD_POS_SLOPE_SCALE_ST_PER_SEC: f64 = 24.0;

/// Reference linear envelope plateau level around which `Hd` shifts between soft breathy onset/release
/// (`g_env < 0.85` -> `Hb+`, `Ht-`, `Hr-`) and firm loud core/peaks (`g_env >= 0.85` -> `Hb-`, `Ht+`, `Hr+`).
const HD_ENV_NEUTRAL_GAIN: f64 = 0.85;

/// Monotone Piecewise Cubic Hermite Interpolator (Fritsch & Carlson, SIAM J. Numer. Anal. 17(2), 1980).
///
/// Preserves monotonicity on every sub-interval `[xs[k], xs[k + 1]]` and guarantees zero overshoot
/// at local extrema and flat plateaus. Queries outside `[xs[0], xs[n - 1]]` clamp to endpoint values.
#[derive(Debug, Clone)]
pub struct PchipInterpolator {
    xs: Vec<f64>,
    ys: Vec<f64>,
    ds: Vec<f64>,
}

impl PchipInterpolator {
    /// Builds a Fritsch-Carlson monotonic cubic Hermite interpolator over strictly increasing `xs`.
    pub fn new(xs: &[f64], ys: &[f64]) -> Result<Self, DspError> {
        if xs.is_empty() || xs.len() != ys.len() {
            return Err(DspError::InvalidParameter {
                name: "xs/ys",
                reason: format!(
                    "PCHIP requires non-empty equal-length slices, got xs={} ys={}",
                    xs.len(),
                    ys.len()
                ),
            });
        }
        if !xs.iter().all(|v| v.is_finite()) || !ys.iter().all(|v| v.is_finite()) {
            return Err(DspError::InvalidParameter {
                name: "xs/ys",
                reason: "PCHIP knot coordinates and values must be finite".to_string(),
            });
        }
        for w in xs.windows(2) {
            if w[1] <= w[0] {
                return Err(DspError::InvalidParameter {
                    name: "xs",
                    reason: format!(
                        "PCHIP xs must be strictly increasing, found {} followed by {}",
                        w[0], w[1]
                    ),
                });
            }
        }

        let n = xs.len();
        if n == 1 {
            return Ok(Self {
                xs: xs.to_vec(),
                ys: ys.to_vec(),
                ds: vec![0.0],
            });
        }

        let mut h = Vec::with_capacity(n - 1);
        let mut delta = Vec::with_capacity(n - 1);
        for k in 0..(n - 1) {
            let hk = xs[k + 1] - xs[k];
            h.push(hk);
            delta.push((ys[k + 1] - ys[k]) / hk);
        }

        let mut ds = vec![0.0_f64; n];
        if n == 2 {
            ds[0] = delta[0];
            ds[1] = delta[0];
        } else {
            // Interior derivatives: Brodlie weighted harmonic mean when adjacent secants share strict sign
            for k in 1..(n - 1) {
                if delta[k - 1] * delta[k] > 0.0 {
                    let w1 = 2.0 * h[k] + h[k - 1];
                    let w2 = h[k] + 2.0 * h[k - 1];
                    let denom = (w1 / delta[k - 1]) + (w2 / delta[k]);
                    if denom.is_finite() && denom.abs() > 1e-30 {
                        ds[k] = (w1 + w2) / denom;
                    }
                }
            }

            // Endpoint derivatives: Fritsch-Carlson 3-point one-sided shape-preserving estimate
            ds[0] = Self::endpoint_slope(h[0], h[1], delta[0], delta[1]);
            ds[n - 1] = Self::endpoint_slope(h[n - 2], h[n - 3], delta[n - 2], delta[n - 3]);
        }

        Self::enforce_monotonicity_bounds(&delta, &mut ds);

        Ok(Self {
            xs: xs.to_vec(),
            ys: ys.to_vec(),
            ds,
        })
    }

    /// Builds a plateau-anchored $C^1$ PCHIP trajectory across a coalesced slur `[start_ms, end_ms]`,
    /// holding `anchor_vals[0]` smoothly from `start_ms` to `anchor_times_ms[0]`, passing through every
    /// note anchor `(anchor_times_ms[k], anchor_vals[k])` without overshoot, and holding
    /// `anchor_vals[last]` to `end_ms`.
    pub fn new_slur_trajectory(
        anchor_times_ms: &[f64],
        anchor_vals: &[f64],
        start_ms: f64,
        end_ms: f64,
    ) -> Result<Self, DspError> {
        if anchor_times_ms.is_empty() || anchor_times_ms.len() != anchor_vals.len() {
            return Err(DspError::InvalidParameter {
                name: "anchor_times_ms/anchor_vals",
                reason: "slur trajectory requires non-empty equal-length anchor slices".to_string(),
            });
        }

        let mut knots_x = Vec::with_capacity(anchor_times_ms.len() + 2);
        let mut knots_y = Vec::with_capacity(anchor_vals.len() + 2);

        let clean_val = |v: f64| if v.is_finite() { v } else { 0.0 };
        let first_val = clean_val(anchor_vals[0]);
        let first_t = if anchor_times_ms[0].is_finite() {
            anchor_times_ms[0]
        } else {
            0.0
        };

        if start_ms.is_finite() && first_t > start_ms + 1e-3 {
            knots_x.push(start_ms);
            knots_y.push(first_val);
        }

        for (&t_raw, &v_raw) in anchor_times_ms.iter().zip(anchor_vals.iter()) {
            let v = clean_val(v_raw);
            let mut t = if t_raw.is_finite() { t_raw } else { first_t };
            if let Some(&prev_x) = knots_x.last() {
                if t <= prev_x + 1e-3 {
                    t = prev_x + 1e-3;
                }
            }
            knots_x.push(t);
            knots_y.push(v);
        }

        let last_val = *knots_y.last().unwrap_or(&first_val);
        if let Some(&last_x) = knots_x.last() {
            if end_ms.is_finite() && end_ms > last_x + 1e-3 {
                knots_x.push(end_ms);
                knots_y.push(last_val);
            }
        }

        let mut interp = Self::new(&knots_x, &knots_y)?;
        // Enforce zero derivative at the outer slur endpoints so transitions into held plateaus are C1
        if let Some(first_d) = interp.ds.first_mut() {
            *first_d = 0.0;
        }
        if let Some(last_d) = interp.ds.last_mut() {
            *last_d = 0.0;
        }
        Ok(interp)
    }

    #[inline]
    fn endpoint_slope(h0: f64, h1: f64, del0: f64, del1: f64) -> f64 {
        if del0.abs() <= 1e-15 {
            return 0.0;
        }
        let d = ((2.0 * h0 + h1) * del0 - h0 * del1) / (h0 + h1);
        if !d.is_finite() || d * del0 <= 0.0 {
            0.0
        } else if del0 * del1 < 0.0 && d.abs() > 3.0 * del0.abs() {
            3.0 * del0
        } else {
            d
        }
    }

    fn enforce_monotonicity_bounds(delta: &[f64], ds: &mut [f64]) {
        for (k, &del) in delta.iter().enumerate() {
            if del.abs() <= 1e-15 {
                ds[k] = 0.0;
                ds[k + 1] = 0.0;
                continue;
            }
            if ds[k] * del < 0.0 {
                ds[k] = 0.0;
            }
            if ds[k + 1] * del < 0.0 {
                ds[k + 1] = 0.0;
            }
            let alpha = ds[k] / del;
            let beta = ds[k + 1] / del;
            let rad_sq = alpha * alpha + beta * beta;
            if rad_sq > 9.0 {
                let tau = 3.0 / rad_sq.sqrt();
                ds[k] = tau * alpha * del;
                ds[k + 1] = tau * beta * del;
            }
        }
    }

    /// Evaluates the PCHIP spline at `x`, clamping outside `[xs[0], xs[n - 1]]` to endpoint values.
    #[inline]
    pub fn evaluate(&self, x: f64) -> f64 {
        let n = self.xs.len();
        if n == 0 {
            return 0.0;
        }
        if !x.is_finite() || n == 1 || x <= self.xs[0] {
            return self.ys[0];
        }
        if x >= self.xs[n - 1] {
            return self.ys[n - 1];
        }

        let upper = self.xs.partition_point(|&xk| xk <= x);
        let k = upper.saturating_sub(1).min(n - 2);
        let h = self.xs[k + 1] - self.xs[k];
        if h <= 1e-15 {
            return self.ys[k];
        }

        let u = ((x - self.xs[k]) / h).clamp(0.0, 1.0);
        let u2 = u * u;
        let u3 = u2 * u;

        let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
        let h10 = u3 - 2.0 * u2 + u;
        let h01 = -2.0 * u3 + 3.0 * u2;
        let h11 = u3 - u2;

        let val = h00 * self.ys[k]
            + h10 * h * self.ds[k]
            + h01 * self.ys[k + 1]
            + h11 * h * self.ds[k + 1];

        let lo = self.ys[k].min(self.ys[k + 1]);
        let hi = self.ys[k].max(self.ys[k + 1]);
        val.clamp(lo, hi)
    }

    /// Evaluates the PCHIP spline across a slice of query positions.
    pub fn evaluate_slice(&self, queries: &[f64]) -> Vec<f64> {
        queries.iter().map(|&x| self.evaluate(x)).collect()
    }
}

/// Zero-phase 5-tap Hanning smoother (`radius = 2`) restricted to contiguous voiced frames.
fn smooth_voiced_5tap(vals: &[f64], voiced: &[bool]) -> Vec<f64> {
    const KERNEL_5: [f64; 5] = [0.25, 0.75, 1.0, 0.75, 0.25];
    let n = vals.len();
    let mut out = vec![0.0_f64; n];
    for i in 0..n {
        if !voiced.get(i).copied().unwrap_or(false) {
            continue;
        }
        let mut acc = 0.0_f64;
        let mut w_sum = 0.0_f64;
        for (k, &wk) in KERNEL_5.iter().enumerate() {
            let offset = k as isize - 2;
            let idx = i as isize + offset;
            if idx >= 0 && (idx as usize) < n {
                let u = idx as usize;
                // Only average across contiguous voiced frames (do not bridge across unvoiced gaps)
                let connected = if offset < 0 {
                    (u..i).all(|m| voiced[m])
                } else if offset > 0 {
                    ((i + 1)..=u).all(|m| voiced[m])
                } else {
                    true
                };
                if connected && voiced[u] {
                    acc += wk * vals[u];
                    w_sum += wk;
                }
            }
        }
        out[i] = if w_sum > 1e-12 { acc / w_sum } else { vals[i] };
    }
    out
}

/// Computes smooth per-frame dynamic expression modulation deltas `[delta_ht, delta_hr, delta_hb]`
/// driven by `WavtoolEnvelope` amplitude contour `env_gain`, normalized MIDI pitch height, and
/// positive pitch slope `max(0, d(midi)/dt)`.
///
/// - When `hd_curve[f] == 0.0` (including when all notes have `Hd == 0`), returns exact `[0.0, 0.0, 0.0]`.
/// - For `Hd > 0`:
///   - Loud peaks, high pitches, and ascending pitch slopes increase `Ht(t)` (glottal tension) and
///     `Hr(t)` (singer's formant ring) while tightening `Hb(t)` (`delta_hb < 0`, less breathiness).
///   - Soft attacks and releases relax `Ht(t)` and `Hr(t)` while naturally increasing breathiness
///     (`delta_hb > 0`).
pub fn compute_dynamic_expr_deltas(
    env_gain: &[f64],
    pitch_midi: &[f64],
    voiced: &[bool],
    hd_curve: &[f32],
    thop_sec: f64,
) -> Vec<[f32; 3]> {
    let n = env_gain
        .len()
        .min(pitch_midi.len())
        .min(voiced.len())
        .min(hd_curve.len());
    let mut out = vec![[0.0_f32; 3]; env_gain.len()];
    if n == 0 || !hd_curve[..n].iter().any(|&h| h.is_finite() && h != 0.0) {
        return out;
    }

    let dt = if thop_sec.is_finite() && thop_sec > 1e-5 {
        thop_sec
    } else {
        512.0 / 44_100.0
    };

    let mut raw_env = vec![0.0_f64; n];
    let mut raw_pitch = vec![0.0_f64; n];
    let mut raw_pos_slope = vec![0.0_f64; n];

    for f in 0..n {
        if !voiced[f] {
            continue;
        }
        let g = if env_gain[f].is_finite() {
            env_gain[f].clamp(0.0, 2.5)
        } else {
            1.0
        };
        raw_env[f] = (1.35 * (g - HD_ENV_NEUTRAL_GAIN)).tanh();

        let midi = if pitch_midi[f].is_finite() {
            pitch_midi[f].clamp(12.0, 120.0)
        } else {
            HD_REF_MIDI
        };
        raw_pitch[f] = ((midi - HD_REF_MIDI) / HD_PITCH_SPAN_SEMITONES).tanh();

        let has_prev = f > 0 && voiced[f - 1] && pitch_midi[f - 1].is_finite();
        let has_next = f + 1 < n && voiced[f + 1] && pitch_midi[f + 1].is_finite();
        let d_midi_dt = match (has_prev, has_next) {
            (true, true) => {
                let m_prev = pitch_midi[f - 1].clamp(12.0, 120.0);
                let m_next = pitch_midi[f + 1].clamp(12.0, 120.0);
                (m_next - m_prev) / (2.0 * dt)
            }
            (false, true) => {
                let m_next = pitch_midi[f + 1].clamp(12.0, 120.0);
                (m_next - midi) / dt
            }
            (true, false) => {
                let m_prev = pitch_midi[f - 1].clamp(12.0, 120.0);
                (midi - m_prev) / dt
            }
            (false, false) => 0.0,
        };
        raw_pos_slope[f] = (d_midi_dt.max(0.0) / HD_POS_SLOPE_SCALE_ST_PER_SEC).tanh();
    }

    let sm_env = smooth_voiced_5tap(&raw_env, &voiced[..n]);
    let sm_pitch = smooth_voiced_5tap(&raw_pitch, &voiced[..n]);
    let sm_slope = smooth_voiced_5tap(&raw_pos_slope, &voiced[..n]);

    for f in 0..n {
        let hd = hd_curve[f];
        if !voiced[f] || !hd.is_finite() || hd == 0.0 {
            continue;
        }
        let hd64 = (hd as f64).clamp(-1.0, 1.0);
        let e = sm_env[f];
        let p = sm_pitch[f];
        let s = sm_slope[f];

        let d_ht = hd64 * (0.34 * e + 0.16 * p + 0.18 * s);
        let d_hr = hd64 * (0.26 * e + 0.14 * p + 0.15 * s);
        let d_hb = -hd64 * (0.36 * e + 0.10 * p + 0.12 * s);
        out[f] = [d_ht as f32, d_hr as f32, d_hb as f32];
    }

    out
}

/// Builds `[5, n_frames]` per-frame `style_ctrl` matrix (`[ht, ho, hr, hb_delta, hg]`) for
/// single-note `StyleAdapterSession` execution.
///
/// When `dynamic_expr == 0.0` (`Hd == 0`), every row is filled bit-identically with `base_style_ctrl`.
#[allow(clippy::too_many_arguments)]
pub fn build_single_note_style_ctrl_matrix(
    base_style_ctrl: [f32; 5],
    dynamic_expr: f32,
    pitch_midi: &[f64],
    t_mel: &[f64],
    new_start_sec: f64,
    new_end_sec: f64,
    volume: f64,
    hop_size: usize,
    sample_rate: u32,
    n_frames: usize,
) -> Array2<f32> {
    let mut ctrl_mat = Array2::<f32>::zeros((5, n_frames));
    if n_frames == 0 {
        return ctrl_mat;
    }
    for (r, &v) in base_style_ctrl.iter().enumerate() {
        ctrl_mat.row_mut(r).fill(v);
    }
    if !dynamic_expr.is_finite() || dynamic_expr == 0.0 {
        return ctrl_mat;
    }

    let hd = dynamic_expr.clamp(-1.0, 1.0);
    let thop_sec = (hop_size.max(1) as f64) / (sample_rate.max(1) as f64);
    let dur_ms = if new_end_sec.is_finite() && new_start_sec.is_finite() {
        ((new_end_sec - new_start_sec) * 1000.0).max(1.0)
    } else {
        (n_frames as f64 * thop_sec * 1000.0).max(1.0)
    };
    let vol_pct = if volume.is_finite() {
        volume.clamp(0.0, 200.0)
    } else {
        100.0
    };
    let single_env = WavtoolEnvelope {
        p1_ms: 0.0,
        p2_ms: 35.0,
        p3_ms: 45.0,
        v1: 0.0,
        v2: vol_pct,
        v3: vol_pct,
        v4: 0.0,
        ovr_ms: 0.0,
        p4_ms: 0.0,
        p5_v5: None,
    };

    let start_s = if new_start_sec.is_finite() {
        new_start_sec
    } else {
        0.0
    };
    let mut env_gain = Vec::with_capacity(n_frames);
    let mut pitch_vec = Vec::with_capacity(n_frames);
    let voiced = vec![true; n_frames];
    let hd_curve = vec![hd; n_frames];

    for j in 0..n_frames {
        let tm = t_mel
            .get(j)
            .copied()
            .filter(|v| v.is_finite())
            .unwrap_or((j as f64 + 0.5) * thop_sec);
        let pos_ms = ((tm - start_s) * 1000.0).clamp(0.0, dur_ms);
        env_gain.push(single_env.evaluate_gain(pos_ms, dur_ms));
        let mp = pitch_midi
            .get(j)
            .copied()
            .filter(|v| v.is_finite())
            .or_else(|| pitch_midi.last().copied().filter(|v| v.is_finite()))
            .unwrap_or(HD_REF_MIDI);
        pitch_vec.push(mp);
    }

    let deltas = compute_dynamic_expr_deltas(&env_gain, &pitch_vec, &voiced, &hd_curve, thop_sec);
    for (j, &[d_ht, d_hr, d_hb]) in deltas.iter().enumerate() {
        ctrl_mat[[0, j]] = (base_style_ctrl[0] + d_ht).clamp(-1.0, 1.0);
        ctrl_mat[[1, j]] = base_style_ctrl[1].clamp(-1.0, 1.0);
        ctrl_mat[[2, j]] = (base_style_ctrl[2] + d_hr).clamp(-1.0, 1.0);
        ctrl_mat[[3, j]] = (base_style_ctrl[3] + d_hb).clamp(-1.0, 1.0);
        ctrl_mat[[4, j]] = base_style_ctrl[4].clamp(0.0, 1.0);
    }

    ctrl_mat
}

#[inline]
fn note_is_voiced_at_pos(slice: &PhraseNoteMelSlice, pos_ms: f64, thop_sec: f64) -> bool {
    let ncols = slice.mel_render.ncols();
    let nrows = slice.mel_render.nrows();
    if ncols == 0 || nrows == 0 {
        return false;
    }
    let note_sec = slice.new_start_sec + (slice.stp_ms + pos_ms) / 1000.0;
    let src_pos = (note_sec / thop_sec - 0.5).clamp(0.0, (ncols - 1) as f64);
    let col = (src_pos.round() as usize).min(ncols - 1);
    let check_bins = nrows.min(80);
    let mut max_log = f32::NEG_INFINITY;
    for m in 0..check_bins {
        let v = slice.mel_render[[m, col]];
        if v.is_finite() && v > max_log {
            max_log = v;
        }
    }
    max_log > SLUR_VOICED_LOG_MEL_THRESHOLD
}

#[inline]
fn are_notes_slur_coalesced(
    layout: &PhraseLayout,
    span_idx_a: usize,
    slice_a: &PhraseNoteMelSlice,
    span_idx_b: usize,
    slice_b: &PhraseNoteMelSlice,
    thop_sec: f64,
) -> bool {
    // Must be consecutive timeline items without intervening Silence or DirectAudio
    if span_idx_b != span_idx_a + 1 {
        return false;
    }
    let sp_a = &layout.spans[span_idx_a];
    let sp_b = &layout.spans[span_idx_b];
    let thop_ms = thop_sec * 1000.0;

    // Must not have a detached gap between spans
    if sp_b.start_ms > sp_a.end_ms + thop_ms * 1.1 {
        return false;
    }

    let same_source = (slice_a.source_id.is_some()
        && slice_a.source_id != Some(0)
        && slice_a.source_id == slice_b.source_id)
        || Arc::ptr_eq(&slice_a.mel_render, &slice_b.mel_render);

    let a_onset_sec = slice_a.new_start_sec + slice_a.stp_ms / 1000.0;
    let b_onset_sec = slice_b.new_start_sec + slice_b.stp_ms / 1000.0;

    if same_source {
        // Same voicebank source sample: coalesce unless note B explicitly re-articulates an earlier
        // unvoiced fixed-consonant onset from the start of the recording.
        let b_has_unvoiced_consonant_reattack = b_onset_sec + 0.015 < slice_b.anchor_start_sec
            && b_onset_sec < a_onset_sec + 0.015
            && !note_is_voiced_at_pos(slice_b, 0.0, thop_sec);
        if !b_has_unvoiced_consonant_reattack {
            return true;
        }
    }

    // Continuous legato slur with overlapping voiced boundary (`ovr_ms > 0`)
    if sp_b.start_ms < sp_a.end_ms - 1e-3 {
        let ov_mid_ms = 0.5 * (sp_b.start_ms + sp_a.end_ms.min(sp_b.end_ms));
        let pos_a = (ov_mid_ms - sp_a.start_ms).clamp(0.0, sp_a.dur_ms);
        let pos_b = (ov_mid_ms - sp_b.start_ms).clamp(0.0, sp_b.dur_ms);
        let b_mid_sec = slice_b.new_start_sec + (slice_b.stp_ms + pos_b) / 1000.0;
        let no_consonant_wall = b_mid_sec + 0.010 >= slice_b.anchor_start_sec;
        if no_consonant_wall
            && note_is_voiced_at_pos(slice_a, pos_a, thop_sec)
            && note_is_voiced_at_pos(slice_b, pos_b, thop_sec)
        {
            return true;
        }
    }

    false
}

/// Identifies contiguous runs (`len >= 2`) of active `MelNote` entries (indexed into
/// `mel_span_indices`) that slice from the same underlying voicebank sample or form a continuous
/// overlapping voiced legato slur.
pub fn detect_slur_coalesce_groups(
    layout: &PhraseLayout,
    mel_span_indices: &[usize],
    hop_size: usize,
    sample_rate: u32,
) -> Vec<RangeInclusive<usize>> {
    let mut groups = Vec::new();
    if mel_span_indices.len() < 2 || hop_size == 0 || sample_rate == 0 {
        return groups;
    }

    let thop_sec = (hop_size as f64) / (sample_rate as f64);
    let slices: Vec<(usize, &PhraseNoteMelSlice)> = mel_span_indices
        .iter()
        .filter_map(
            |&sp_idx| match &layout.items[layout.spans[sp_idx].item_index] {
                PhraseTimelineItem::MelNote(s) => Some((sp_idx, s)),
                _ => None,
            },
        )
        .collect();
    if slices.len() != mel_span_indices.len() {
        return groups;
    }

    let mut run_start = 0usize;
    for i in 0..(slices.len() - 1) {
        let (sp_a, sl_a) = slices[i];
        let (sp_b, sl_b) = slices[i + 1];
        if !are_notes_slur_coalesced(layout, sp_a, sl_a, sp_b, sl_b, thop_sec) {
            if i > run_start {
                groups.push(run_start..=i);
            }
            run_start = i + 1;
        }
    }
    if slices.len() - 1 > run_start {
        groups.push(run_start..=(slices.len() - 1));
    }

    groups
}

/// Computes the strictly increasing core anchor center timestamps `c_k` (in ms) for a slur group.
fn compute_slur_group_anchor_centers(
    layout: &PhraseLayout,
    mel_span_indices: &[usize],
    group: &RangeInclusive<usize>,
) -> (f64, f64, Vec<f64>) {
    let g0 = *group.start();
    let g1 = *group.end();
    let start_ms = layout.spans[mel_span_indices[g0]].start_ms;
    let end_ms = layout.spans[mel_span_indices[g1]].end_ms.max(start_ms);

    let mut centers = Vec::with_capacity(g1 - g0 + 1);
    for k in g0..=g1 {
        let sp_k = &layout.spans[mel_span_indices[k]];
        let core_s = if k == g0 {
            sp_k.start_ms
        } else {
            let sp_prev = &layout.spans[mel_span_indices[k - 1]];
            0.5 * (sp_prev.end_ms.min(sp_k.end_ms) + sp_k.start_ms)
        };
        let core_e = if k == g1 {
            sp_k.end_ms
        } else {
            let sp_next = &layout.spans[mel_span_indices[k + 1]];
            0.5 * (sp_k.end_ms + sp_next.start_ms.max(sp_k.start_ms))
        };
        let mut c = 0.5 * (core_s + core_e);
        if let Some(&prev_c) = centers.last() {
            if c <= prev_c + 1e-3 {
                c = prev_c + 1e-3;
            }
        }
        centers.push(c);
    }

    (start_ms, end_ms, centers)
}

struct CoalescedGroupSplines {
    entry_range: RangeInclusive<usize>,
    style_splines: [Option<PchipInterpolator>; 5],
    gender_spline: Option<PchipInterpolator>,
    hd_spline: Option<PchipInterpolator>,
}

/// Applies same-source/legato slur PCHIP expression spline coalescing and `Hd` dynamic expression
/// coupling onto active phrase frames (`style_ctrl_out[0..5, pad..pad+active_frames]` and
/// `gender_ctrl_out[pad..pad+active_frames]`).
///
/// Strictly a no-op (zero bytes modified, 100% bit-identical) when all notes have `Hd == 0` and
/// no coalesced slur carries stepped expression changes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_phrase_dynamic_expressions(
    layout: &PhraseLayout,
    mel_span_indices: &[usize],
    island_head_tail: &[(bool, bool)],
    pitch_active: &[f64],
    voiced_active: &[bool],
    style_ctrl_out: &mut Array2<f32>,
    gender_ctrl_out: &mut [f32],
    pad: usize,
    active_frames: usize,
    hop_size: usize,
    sample_rate: u32,
) {
    if mel_span_indices.is_empty() || active_frames == 0 || hop_size == 0 || sample_rate == 0 {
        return;
    }

    let slices: Vec<&PhraseNoteMelSlice> = mel_span_indices
        .iter()
        .filter_map(
            |&sp_idx| match &layout.items[layout.spans[sp_idx].item_index] {
                PhraseTimelineItem::MelNote(s) => Some(s),
                _ => None,
            },
        )
        .collect();
    if slices.len() != mel_span_indices.len() {
        return;
    }

    let any_hd = slices
        .iter()
        .any(|s| s.dynamic_expr.is_finite() && s.dynamic_expr != 0.0);

    let raw_groups = detect_slur_coalesce_groups(layout, mel_span_indices, hop_size, sample_rate);
    let mut group_splines: Vec<CoalescedGroupSplines> = Vec::new();

    for grp in raw_groups {
        let g0 = *grp.start();
        let g1 = *grp.end();
        let grp_slices = &slices[g0..=g1];

        let mut varies_any = false;
        let mut style_varies = [false; 5];
        for (c, sv) in style_varies.iter_mut().enumerate() {
            let v0 = grp_slices[0].style_ctrl[c];
            if grp_slices.iter().skip(1).any(|s| s.style_ctrl[c] != v0) {
                *sv = true;
                varies_any = true;
            }
        }
        let g_v0 = grp_slices[0].gender_ctrl;
        let gender_varies = grp_slices.iter().skip(1).any(|s| s.gender_ctrl != g_v0);
        if gender_varies {
            varies_any = true;
        }
        let hd_v0 = grp_slices[0].dynamic_expr;
        let hd_varies = any_hd && grp_slices.iter().skip(1).any(|s| s.dynamic_expr != hd_v0);

        if !varies_any && !hd_varies {
            continue;
        }

        let (start_ms, end_ms, centers) =
            compute_slur_group_anchor_centers(layout, mel_span_indices, &grp);

        let style_splines: [Option<PchipInterpolator>; 5] = std::array::from_fn(|c| {
            if !style_varies[c] {
                return None;
            }
            let vals: Vec<f64> = grp_slices
                .iter()
                .map(|s| {
                    let v = if s.style_ctrl[c].is_finite() {
                        s.style_ctrl[c]
                    } else {
                        0.0
                    };
                    if c == 4 {
                        v.clamp(0.0, 1.0) as f64
                    } else {
                        v.clamp(-1.0, 1.0) as f64
                    }
                })
                .collect();
            PchipInterpolator::new_slur_trajectory(&centers, &vals, start_ms, end_ms).ok()
        });

        let gender_spline = if gender_varies {
            let vals: Vec<f64> = grp_slices
                .iter()
                .map(|s| {
                    let v = if s.gender_ctrl.is_finite() {
                        s.gender_ctrl
                    } else {
                        0.0
                    };
                    v.clamp(-1.0, 1.0) as f64
                })
                .collect();
            PchipInterpolator::new_slur_trajectory(&centers, &vals, start_ms, end_ms).ok()
        } else {
            None
        };

        let hd_spline = if hd_varies {
            let vals: Vec<f64> = grp_slices
                .iter()
                .map(|s| {
                    let v = if s.dynamic_expr.is_finite() {
                        s.dynamic_expr
                    } else {
                        0.0
                    };
                    v.clamp(-1.0, 1.0) as f64
                })
                .collect();
            PchipInterpolator::new_slur_trajectory(&centers, &vals, start_ms, end_ms).ok()
        } else {
            None
        };

        group_splines.push(CoalescedGroupSplines {
            entry_range: grp,
            style_splines,
            gender_spline,
            hd_spline,
        });
    }

    // Strict zero-point identity fast path: touch nothing when neither slur variation nor Hd is active!
    if group_splines.is_empty() && !any_hd {
        return;
    }

    let mut entry_to_group: Vec<Option<usize>> = vec![None; slices.len()];
    for (gi, gs) in group_splines.iter().enumerate() {
        for slot in &mut entry_to_group[*gs.entry_range.start()..=*gs.entry_range.end()] {
            *slot = Some(gi);
        }
    }

    let sr = sample_rate as f64;
    let thop_sec = hop_size as f64 / sr;
    let thop_ms = thop_sec * 1000.0;

    let mut env_gain_active = vec![0.0_f64; if any_hd { active_frames } else { 0 }];
    let mut hd_curve_active = vec![0.0_f32; if any_hd { active_frames } else { 0 }];
    let mut hits: Vec<(usize, f64, f64)> = Vec::with_capacity(4);
    let mut norm_weights: Vec<(usize, f64)> = Vec::with_capacity(4);

    for f in 0..active_frames {
        if !voiced_active[f] {
            continue;
        }
        let f_start_ms = f as f64 * thop_ms;
        let f_end_ms = (f + 1) as f64 * thop_ms;
        let t_ms = (f as f64 + 0.5) * thop_ms;

        hits.clear();
        let mut raw_sum = 0.0_f64;
        let mut composite_env_gain = 0.0_f64;

        for (ei, &span_idx) in mel_span_indices.iter().enumerate() {
            let sp = &layout.spans[span_idx];
            let slice = slices[ei];
            let (is_head, is_tail) = island_head_tail.get(ei).copied().unwrap_or((true, true));

            if t_ms >= sp.start_ms && t_ms <= sp.end_ms {
                let pos_ms = (t_ms - sp.start_ms).clamp(0.0, sp.dur_ms);
                let w_raw = slice
                    .envelope
                    .evaluate_mel_blend_weight(pos_ms, sp.dur_ms, is_head, is_tail);
                hits.push((ei, pos_ms, w_raw));
                raw_sum += w_raw;
                if any_hd {
                    composite_env_gain += slice.envelope.evaluate_gain(pos_ms, sp.dur_ms);
                }
            } else if sp.dur_ms < thop_ms && sp.end_ms > f_start_ms && sp.start_ms < f_end_ms {
                let sample_t_ms = t_ms.clamp(sp.start_ms, sp.end_ms);
                let pos_ms = (sample_t_ms - sp.start_ms).clamp(0.0, sp.dur_ms);
                let overlap_frac = ((sp.end_ms.min(f_end_ms) - sp.start_ms.max(f_start_ms))
                    / thop_ms)
                    .clamp(0.05, 1.0);
                let w_raw = slice
                    .envelope
                    .evaluate_mel_blend_weight(pos_ms, sp.dur_ms, is_head, is_tail)
                    * overlap_frac;
                hits.push((ei, pos_ms, w_raw));
                raw_sum += w_raw;
                if any_hd {
                    composite_env_gain +=
                        slice.envelope.evaluate_gain(pos_ms, sp.dur_ms) * overlap_frac;
                }
            }
        }

        if hits.is_empty() {
            continue;
        }

        let zero_prior_ei = if raw_sum <= 1e-9 {
            hits.iter()
                .map(|&(ei, _, _)| {
                    let sp = &layout.spans[mel_span_indices[ei]];
                    let mid = 0.5 * (sp.start_ms + sp.end_ms);
                    (ei, (t_ms - mid).abs())
                })
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(ei, _)| ei)
        } else {
            None
        };
        let inv_denom = if zero_prior_ei.is_some() {
            1.0
        } else {
            1.0 / raw_sum
        };

        norm_weights.clear();
        for &(ei, _pos_ms, w_raw) in &hits {
            let w = match zero_prior_ei {
                Some(winner) => {
                    if ei == winner {
                        1.0
                    } else {
                        0.0
                    }
                }
                None => w_raw * inv_denom,
            };
            if w > 1e-12 {
                norm_weights.push((ei, w));
            }
        }

        let dst_col = pad + f;

        // 1. Apply PCHIP slur coalescing ONLY on channels where an active slur group varies
        if !group_splines.is_empty() {
            for c_idx in 0..5 {
                let touches_varying_group = norm_weights.iter().any(|&(ei, _)| {
                    entry_to_group[ei]
                        .is_some_and(|gi| group_splines[gi].style_splines[c_idx].is_some())
                });
                if touches_varying_group {
                    let mut acc = 0.0_f64;
                    for &(ei, w) in &norm_weights {
                        let val = match entry_to_group[ei]
                            .and_then(|gi| group_splines[gi].style_splines[c_idx].as_ref())
                        {
                            Some(spline) => spline.evaluate(t_ms),
                            None => slices[ei].style_ctrl[c_idx] as f64,
                        };
                        acc += w * val;
                    }
                    let clamped = if c_idx == 4 {
                        acc.clamp(0.0, 1.0)
                    } else {
                        acc.clamp(-1.0, 1.0)
                    };
                    style_ctrl_out[[c_idx, dst_col]] = clamped as f32;
                }
            }

            let touches_varying_gender = norm_weights.iter().any(|&(ei, _)| {
                entry_to_group[ei].is_some_and(|gi| group_splines[gi].gender_spline.is_some())
            });
            if touches_varying_gender {
                let mut g_acc = 0.0_f64;
                for &(ei, w) in &norm_weights {
                    let val = match entry_to_group[ei]
                        .and_then(|gi| group_splines[gi].gender_spline.as_ref())
                    {
                        Some(spline) => spline.evaluate(t_ms),
                        None => slices[ei].gender_ctrl as f64,
                    };
                    g_acc += w * val;
                }
                gender_ctrl_out[dst_col] = g_acc.clamp(-1.0, 1.0) as f32;
            }
        }

        // 2. Collect composite envelope gain & effective Hd coupling for frame f
        if any_hd {
            env_gain_active[f] = composite_env_gain;
            let mut hd_acc = 0.0_f64;
            let mut any_nonzero_hd_hit = false;
            for &(ei, w) in &norm_weights {
                let hd_e =
                    match entry_to_group[ei].and_then(|gi| group_splines[gi].hd_spline.as_ref()) {
                        Some(spline) => spline.evaluate(t_ms),
                        None => {
                            let v = slices[ei].dynamic_expr;
                            if v.is_finite() {
                                v as f64
                            } else {
                                0.0
                            }
                        }
                    };
                if hd_e != 0.0 {
                    any_nonzero_hd_hit = true;
                    hd_acc += w * hd_e;
                }
            }
            if any_nonzero_hd_hit {
                hd_curve_active[f] = hd_acc.clamp(-1.0, 1.0) as f32;
            }
        }
    }

    // 3. Apply frame-rate Hd dynamic expression deltas on Ht(t), Hr(t), and inverse Hb(t)
    if any_hd {
        let deltas = compute_dynamic_expr_deltas(
            &env_gain_active,
            pitch_active,
            voiced_active,
            &hd_curve_active,
            thop_sec,
        );
        for f in 0..active_frames {
            if !voiced_active[f] || hd_curve_active[f] == 0.0 {
                continue;
            }
            let dst_col = pad + f;
            let [d_ht, d_hr, d_hb] = deltas[f];
            style_ctrl_out[[0, dst_col]] = (style_ctrl_out[[0, dst_col]] + d_ht).clamp(-1.0, 1.0);
            style_ctrl_out[[1, dst_col]] = style_ctrl_out[[1, dst_col]].clamp(-1.0, 1.0);
            style_ctrl_out[[2, dst_col]] = (style_ctrl_out[[2, dst_col]] + d_hr).clamp(-1.0, 1.0);
            style_ctrl_out[[3, dst_col]] = (style_ctrl_out[[3, dst_col]] + d_hb).clamp(-1.0, 1.0);
            style_ctrl_out[[4, dst_col]] = style_ctrl_out[[4, dst_col]].clamp(0.0, 1.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    #[test]
    fn pchip_monotonic_steps_never_overshoot_and_hit_knots_exactly() {
        let xs = [100.0, 350.0, 600.0, 900.0];
        let ys = [0.0, 0.4, 0.8, 1.0];
        let pchip = PchipInterpolator::new(&xs, &ys).unwrap();

        for (&x, &y) in xs.iter().zip(ys.iter()) {
            assert_abs_diff_eq!(pchip.evaluate(x), y, epsilon = 1e-12);
        }
        // Clamped outside range
        assert_abs_diff_eq!(pchip.evaluate(0.0), 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(pchip.evaluate(1200.0), 1.0, epsilon = 1e-12);

        let mut prev = pchip.evaluate(0.0);
        for step in 0..=1000 {
            let t = (step as f64) * 1.1;
            let val = pchip.evaluate(t);
            assert!(
                (-1e-12..=1.0 + 1e-12).contains(&val),
                "PCHIP out of bounds [0, 1] at t={t}: {val}"
            );
            assert!(
                val + 1e-12 >= prev,
                "PCHIP violated monotonicity at t={t}: {val} < {prev}"
            );
            prev = val;
        }
    }

    #[test]
    fn pchip_non_monotonic_peak_and_plateau_have_zero_overshoot() {
        let xs = [0.0, 200.0, 400.0, 600.0, 800.0];
        let ys = [-0.4, 0.85, 0.85, -0.95, 0.2];
        let pchip = PchipInterpolator::new(&xs, &ys).unwrap();

        // Flat plateau [200, 400] must stay strictly flat at 0.85
        for step in 0..=40 {
            let t = 200.0 + (step as f64) * 5.0;
            assert_abs_diff_eq!(pchip.evaluate(t), 0.85, epsilon = 1e-12);
        }

        // Global min/max across dense grid must never exceed [-0.95, 0.85]
        for step in 0..=800 {
            let t = step as f64;
            let val = pchip.evaluate(t);
            assert!(
                (-0.95..=0.85).contains(&val),
                "PCHIP overshot [-0.95, 0.85] at t={t}: {val}"
            );
        }
    }

    #[test]
    fn hd_zero_yields_exact_bit_identity_for_single_note_and_deltas() {
        let base = [0.35_f32, -0.20, 0.50, 0.0, 0.45];
        let pitch = vec![64.0_f64; 32];
        let t_mel: Vec<f64> = (0..32).map(|i| i as f64 * (512.0 / 44_100.0)).collect();

        let mat = build_single_note_style_ctrl_matrix(
            base, 0.0, &pitch, &t_mel, 0.0, 0.35, 120.0, 512, 44_100, 32,
        );
        for col in 0..32 {
            for r in 0..5 {
                assert_eq!(
                    mat[[r, col]].to_bits(),
                    base[r].to_bits(),
                    "Bit mismatch at row={r}, col={col}"
                );
            }
        }

        let deltas = compute_dynamic_expr_deltas(
            &[1.2; 16],
            &[72.0; 16],
            &[true; 16],
            &[0.0_f32; 16],
            512.0 / 44_100.0,
        );
        for d in deltas {
            assert_eq!(d[0].to_bits(), 0.0_f32.to_bits());
            assert_eq!(d[1].to_bits(), 0.0_f32.to_bits());
            assert_eq!(d[2].to_bits(), 0.0_f32.to_bits());
        }
    }

    #[test]
    fn hd_couples_envelope_and_positive_pitch_slope_with_inverse_breathiness() {
        let n = 60usize;
        let thop = 512.0 / 44_100.0;
        let voiced = vec![true; n];
        let hd = vec![0.9_f32; n];

        // Soft attack (0..8) -> loud sustain + upward pitch climb (15..42) -> soft release (50..60)
        let mut env = vec![1.0_f64; n];
        for (i, slot) in env.iter_mut().enumerate().take(8) {
            *slot = (i as f64) / 8.0 * 0.4;
        }
        for slot in &mut env[20..40] {
            *slot = 1.35;
        }
        for (i, slot) in env.iter_mut().enumerate().take(n).skip(50) {
            *slot = ((n - 1 - i) as f64) / 10.0 * 0.3;
        }

        let mut pitch = vec![60.0_f64; n];
        for (i, slot) in pitch.iter_mut().enumerate() {
            if (20..=35).contains(&i) {
                *slot = 60.0 + ((i - 20) as f64) * 0.6;
            } else if i > 35 {
                *slot = 69.0;
            }
        }

        let deltas = compute_dynamic_expr_deltas(&env, &pitch, &voiced, &hd, thop);

        // Soft attack frame 1: lower tension/ring, INCREASED breathiness (d_hb > 0)
        let atk = deltas[1];
        assert!(
            atk[0] < -0.05,
            "Expected soft attack Ht delta < 0, got {}",
            atk[0]
        );
        assert!(
            atk[1] < -0.04,
            "Expected soft attack Hr delta < 0, got {}",
            atk[1]
        );
        assert!(
            atk[2] > 0.08,
            "Expected soft attack Hb delta > 0, got {}",
            atk[2]
        );

        // Loud ascending peak frame 28: higher tension/ring, TIGHTENED breathiness (d_hb < 0)
        let peak = deltas[28];
        assert!(
            peak[0] > 0.25,
            "Expected loud climbing peak Ht delta > 0, got {}",
            peak[0]
        );
        assert!(
            peak[1] > 0.20,
            "Expected loud climbing peak Hr delta > 0, got {}",
            peak[1]
        );
        assert!(
            peak[2] < -0.20,
            "Expected loud climbing peak Hb delta < 0, got {}",
            peak[2]
        );

        // Soft release frame 58 (even at high pitch 69, zero slope + low envelope relaxes & adds air)
        let rel = deltas[58];
        assert!(rel[0] < peak[0] - 0.30);
        assert!(
            rel[2] > 0.05,
            "Expected soft release Hb delta > 0, got {}",
            rel[2]
        );
    }
}
