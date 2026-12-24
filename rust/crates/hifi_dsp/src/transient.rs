//! Deterministic high-pass (`> 1.4 kHz`, zero-mean) plosive transient residual extraction
//! and local RMS-conserving injection onto the unvoiced fixed consonant head
//! (`t < new_con` and `f0_target < 45 Hz`, velocity-aligned `1/vel`).
//!
//! Designed for Melos Route A (`MelosHnsepTransientNet`, `neural/melos-hnsep.onnx`) to recover
//! sample-accurate `1.5-4 ms` stop-burst sharpness smeared by `hop=512` Mel vocoder synthesis
//! without disturbing voiced harmonic phase or local consonant loudness.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// Default high-pass cutoff frequency in Hz for plosive burst residual extraction (`> 1.4 kHz`).
pub const DEFAULT_TRANSIENT_HP_CUTOFF_HZ: f32 = 1400.0;

/// Default maximum target F0 (Hz) considered unvoiced for safe consonant-head injection.
pub const DEFAULT_TRANSIENT_UNVOICED_F0_HZ: f32 = 45.0;

/// Default soft-window ramp duration in milliseconds to avoid boundary clicks.
pub const DEFAULT_TRANSIENT_FADE_MS: f32 = 3.0;

/// Default local RMS conservation window duration in milliseconds (~1 hop at 44.1 kHz / 512).
const LOCAL_RMS_WINDOW_MS: f64 = 12.0;

/// Settling margin in milliseconds around the sliced source transient window before zero-phase HPF.
const HPF_MARGIN_MS: f64 = 15.0;

/// Configuration for post-vocoder plosive transient restoration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransientRestoreConfig {
    /// Master toggle (`processing.transient_restore`). Exact no-op when `false`.
    pub enabled: bool,
    /// Zero-phase high-pass cutoff frequency in Hz (default `1400.0`).
    pub hp_cutoff_hz: f32,
    /// Maximum target F0 (Hz) considered unvoiced (default `45.0`).
    pub unvoiced_f0_max_hz: f32,
    /// Soft Hann ramp half-width in milliseconds at active window edges (default `3.0`).
    pub fade_ms: f32,
    /// Residual blend strength in `[0.0, 1.0]` (default `1.0`).
    pub strength: f32,
    /// Safety ceiling for peak clamping after injection (default `1.0`).
    pub peak_clamp: f32,
}

impl Default for TransientRestoreConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            hp_cutoff_hz: DEFAULT_TRANSIENT_HP_CUTOFF_HZ,
            unvoiced_f0_max_hz: DEFAULT_TRANSIENT_UNVOICED_F0_HZ,
            fade_ms: DEFAULT_TRANSIENT_FADE_MS,
            strength: 1.0,
            peak_clamp: 1.0,
        }
    }
}

/// Time-alignment parameters mapping a rendered consonant head back to the source transient track.
#[derive(Debug, Clone, Copy)]
pub struct TransientAlignment<'a> {
    /// Audio sample rate in Hz (e.g. `44100`).
    pub sample_rate: u32,
    /// Source WAV offset corresponding to `render[0]` in seconds
    /// (`offset_ms / 1000.0 + stp_ms / 1000.0 / vel`).
    pub source_offset_sec: f64,
    /// UTAU velocity factor `vel = 2^(1 - velocity / 100)` (`t_src = source_offset_sec + t_rel / vel`).
    pub vel: f64,
    /// Vocoder-grid timestamp corresponding to `render[0]` in seconds (`new_start + stp_sec`).
    pub render_start_sec: f64,
    /// Consonant boundary timestamp `new_con` in vocoder-grid seconds.
    pub new_con_sec: f64,
    /// Mel frame timestamps in vocoder-grid seconds (`t_mel`).
    pub t_mel: &'a [f64],
    /// Target F0 contour in Hz aligned with `t_mel`.
    pub f0_target: &'a [f32],
    /// Amplitude gain multiplier matching `render`'s current scale (`1.0` after `apply_scale_inverse`).
    pub gain_scale: f32,
}

#[derive(Debug, Clone, Copy)]
struct BiquadCoeffs {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

impl BiquadCoeffs {
    /// 2nd-order Butterworth high-pass biquad (`Q = 1/sqrt(2)`).
    fn butterworth_highpass(sample_rate: u32, cutoff_hz: f32) -> Option<Self> {
        if sample_rate == 0 || !cutoff_hz.is_finite() {
            return None;
        }
        let sr = sample_rate as f64;
        let fc = (cutoff_hz as f64).clamp(20.0, 0.45 * sr);
        let w0 = 2.0 * PI * fc / sr;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * FRAC_1_SQRT_2);
        let a0 = 1.0 + alpha;
        if a0.abs() < 1e-12 || !a0.is_finite() {
            return None;
        }
        let inv_a0 = 1.0 / a0;
        let b0 = 0.5 * (1.0 + cos_w0) * inv_a0;
        let b1 = -(1.0 + cos_w0) * inv_a0;
        let b2 = 0.5 * (1.0 + cos_w0) * inv_a0;
        let a1 = -2.0 * cos_w0 * inv_a0;
        let a2 = (1.0 - alpha) * inv_a0;
        Some(Self { b0, b1, b2, a1, a2 })
    }

    #[inline]
    fn filter_forward_df2t(&self, src: &[f64], dst: &mut [f64]) {
        let mut z1 = 0.0_f64;
        let mut z2 = 0.0_f64;
        for (&x, y_slot) in src.iter().zip(dst.iter_mut()) {
            let y = self.b0 * x + z1;
            z1 = self.b1 * x - self.a1 * y + z2;
            z2 = self.b2 * x - self.a2 * y;
            *y_slot = y;
        }
    }

    #[inline]
    fn filter_backward_df2t(&self, src: &[f64], dst: &mut [f64]) {
        let mut z1 = 0.0_f64;
        let mut z2 = 0.0_f64;
        for (&x, y_slot) in src.iter().rev().zip(dst.iter_mut().rev()) {
            let y = self.b0 * x + z1;
            z1 = self.b1 * x - self.a1 * y + z2;
            z2 = self.b2 * x - self.a2 * y;
            *y_slot = y;
        }
    }
}

/// Extracts a deterministic, zero-phase, strictly zero-mean high-pass (`> cutoff_hz`) plosive
/// transient residual using a forward-backward 2nd-order Butterworth high-pass filter
/// (4th-order magnitude response `-24 dB/oct`, zero group delay).
///
/// Non-finite input samples are sanitized to `0.0`.
pub fn extract_highpass_transient_residual(
    transient: &[f32],
    sample_rate: u32,
    cutoff_hz: f32,
) -> Vec<f32> {
    let n = transient.len();
    if n == 0 {
        return Vec::new();
    }
    let Some(coeffs) = BiquadCoeffs::butterworth_highpass(sample_rate, cutoff_hz) else {
        return vec![0.0_f32; n];
    };

    let clean: Vec<f64> = transient
        .iter()
        .map(|&s| if s.is_finite() { s as f64 } else { 0.0 })
        .collect();

    if n < 3 {
        // Too short for biquad settling; subtract mean directly.
        let mean = clean.iter().sum::<f64>() / (n as f64);
        return clean.into_iter().map(|x| (x - mean) as f32).collect();
    }

    let mut fwd = vec![0.0_f64; n];
    let mut bwd = vec![0.0_f64; n];
    coeffs.filter_forward_df2t(&clean, &mut fwd);
    coeffs.filter_backward_df2t(&fwd, &mut bwd);

    let mean = bwd.iter().sum::<f64>() / (n as f64);
    bwd.into_iter()
        .map(|v| {
            let centered = v - mean;
            if centered.is_finite() {
                centered as f32
            } else {
                0.0
            }
        })
        .collect()
}

/// Nearest-timestamp F0 lookup in Hz from `(t_mel, f0_target)`.
/// Returns `f32::INFINITY` if inputs are empty or invalid so unvoiced gating fails closed.
#[inline]
fn lookup_f0_hz(t_mel: &[f64], f0_target: &[f32], t_sec: f64) -> f32 {
    let n = t_mel.len().min(f0_target.len());
    if n == 0 || !t_sec.is_finite() {
        return f32::INFINITY;
    }
    if n == 1 {
        let f = f0_target[0];
        return if f.is_finite() { f } else { f32::INFINITY };
    }
    let idx = t_mel[..n].partition_point(|&tm| tm < t_sec);
    let chosen = if idx == 0 {
        0
    } else if idx >= n {
        n - 1
    } else {
        let d_left = (t_sec - t_mel[idx - 1]).abs();
        let d_right = (t_mel[idx] - t_sec).abs();
        if d_left <= d_right {
            idx - 1
        } else {
            idx
        }
    };
    let f = f0_target[chosen];
    if f.is_finite() {
        f
    } else {
        f32::INFINITY
    }
}

/// Smooths a binary `[0.0, 1.0]` mask with a symmetric Hann kernel of half-width `radius`,
/// forcing a soft taper toward `0.0` at the right consonant boundary (`head_end`).
fn smooth_mask_hann(binary_mask: &[f32], radius: usize) -> Vec<f32> {
    let n = binary_mask.len();
    if n == 0 {
        return Vec::new();
    }
    if radius == 0 || n <= 2 {
        return binary_mask.to_vec();
    }
    let r = radius.min(n.saturating_sub(1));
    let k_len = 2 * r + 1;
    let mut kernel = Vec::with_capacity(k_len);
    let mut k_sum = 0.0_f64;
    for ki in 0..k_len {
        let phase = PI * ((ki + 1) as f64) / ((k_len + 1) as f64);
        let w = phase.sin().powi(2);
        kernel.push(w);
        k_sum += w;
    }
    let inv_sum = if k_sum > 1e-12 { 1.0 / k_sum } else { 1.0 };

    let mut out = vec![0.0_f32; n];
    for (i, slot) in out.iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        for (ki, &kw) in kernel.iter().enumerate() {
            let src_idx = i as isize + ki as isize - r as isize;
            // Beyond `n` (past `new_con`) is strictly `0.0` so the right edge tapers cleanly to 0.
            // Before `0` replicates index 0 if the very first sample is unvoiced.
            let m = if src_idx < 0 {
                binary_mask[0] as f64
            } else if (src_idx as usize) >= n {
                0.0
            } else {
                binary_mask[src_idx as usize] as f64
            };
            acc += kw * m;
        }
        *slot = (acc * inv_sum).clamp(0.0, 1.0) as f32;
    }
    out
}

/// Computes local centered windowed RMS in `O(N)` via cumulative squared sums.
fn windowed_rms(samples: &[f32], half_win: usize) -> Vec<f64> {
    let n = samples.len();
    if n == 0 {
        return Vec::new();
    }
    let mut prefix = Vec::with_capacity(n + 1);
    prefix.push(0.0_f64);
    let mut acc = 0.0_f64;
    for &s in samples {
        let x = if s.is_finite() { s as f64 } else { 0.0 };
        acc += x * x;
        prefix.push(acc);
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let lo = i.saturating_sub(half_win);
        let hi = (i + half_win + 1).min(n);
        let count = (hi - lo).max(1) as f64;
        let mean_sq = ((prefix[hi] - prefix[lo]).max(0.0)) / count;
        out.push(mean_sq.sqrt());
    }
    out
}

/// Injects the deterministic high-pass (`> 1.4 kHz`, zero-mean) plosive transient residual onto
/// `render`'s unvoiced fixed consonant head (`t < new_con` and `f0_target < 45 Hz`), velocity-aligned
/// via `1/vel`, soft-windowed to avoid clicks, with local RMS conservation and strict finite/clamp
/// guards.
///
/// Guaranteed exact no-op (returning `false` without touching `render`) when `transient` is `None`,
/// `cfg.enabled` is `false`, or no unvoiced fixed-consonant samples are present.
pub fn inject_plosive_transient_in_place(
    render: &mut [f32],
    transient: Option<&[f32]>,
    align: &TransientAlignment<'_>,
    cfg: &TransientRestoreConfig,
) -> bool {
    if !cfg.enabled || !cfg.strength.is_finite() || cfg.strength <= 0.0 {
        return false;
    }
    let Some(trans_src) = transient else {
        return false;
    };
    if render.is_empty()
        || trans_src.is_empty()
        || align.sample_rate == 0
        || !align.vel.is_finite()
        || align.vel <= 1e-6
        || !align.source_offset_sec.is_finite()
        || !align.render_start_sec.is_finite()
        || !align.new_con_sec.is_finite()
        || !align.gain_scale.is_finite()
        || align.gain_scale <= 0.0
    {
        return false;
    }

    let sr = align.sample_rate as f64;
    let head_dur_sec = align.new_con_sec - align.render_start_sec;
    if head_dur_sec <= 0.0 {
        return false;
    }
    let head_end = ((head_dur_sec * sr).ceil() as usize).min(render.len());
    if head_end == 0 {
        return false;
    }

    let f0_thresh = if cfg.unvoiced_f0_max_hz.is_finite() && cfg.unvoiced_f0_max_hz > 0.0 {
        cfg.unvoiced_f0_max_hz
    } else {
        DEFAULT_TRANSIENT_UNVOICED_F0_HZ
    };

    let mut binary_mask = vec![0.0_f32; head_end];
    let mut any_unvoiced = false;
    for (i, slot) in binary_mask.iter_mut().enumerate() {
        let t_voc = align.render_start_sec + (i as f64) / sr;
        if t_voc < align.new_con_sec
            && lookup_f0_hz(align.t_mel, align.f0_target, t_voc) < f0_thresh
        {
            *slot = 1.0;
            any_unvoiced = true;
        }
    }
    if !any_unvoiced {
        return false;
    }

    let fade_ms = if cfg.fade_ms.is_finite() && cfg.fade_ms >= 0.0 {
        cfg.fade_ms as f64
    } else {
        DEFAULT_TRANSIENT_FADE_MS as f64
    };
    let fade_samples = ((fade_ms * 0.001 * sr).round() as usize).min(head_end / 2);
    let mask = smooth_mask_hann(&binary_mask, fade_samples);

    // Slice source transient around `[t_src_min, t_src_max]` with settling margin for zero-phase HPF.
    let t_src_min = align.source_offset_sec;
    let t_src_max = align.source_offset_sec + ((head_end as f64) / sr) / align.vel;
    let margin_samples = ((HPF_MARGIN_MS * 0.001 * sr).ceil() as usize).max(64);
    let src_lo_raw = (t_src_min * sr).floor() as isize - margin_samples as isize;
    let src_hi_raw = (t_src_max * sr).ceil() as isize + margin_samples as isize + 2;
    let src_lo = src_lo_raw.clamp(0, trans_src.len() as isize) as usize;
    let src_hi = src_hi_raw.clamp(src_lo as isize, trans_src.len() as isize) as usize;
    if src_hi <= src_lo {
        return false;
    }

    let hp_window = extract_highpass_transient_residual(
        &trans_src[src_lo..src_hi],
        align.sample_rate,
        cfg.hp_cutoff_hz,
    );
    let hp_len = hp_window.len();
    if hp_len == 0 {
        return false;
    }

    let strength = cfg.strength.clamp(0.0, 1.0) * align.gain_scale;
    let mut aligned_res = vec![0.0_f32; head_end];
    let mut res_energy_sq = 0.0_f64;

    for i in 0..head_end {
        let m = mask[i];
        if m <= 0.0 {
            continue;
        }
        let t_src = align.source_offset_sec + ((i as f64) / sr) / align.vel;
        let abs_pos = t_src * sr;
        let rel_pos = abs_pos - (src_lo as f64);
        if rel_pos < 0.0 || rel_pos >= (hp_len as f64) {
            continue;
        }
        let idx0 = rel_pos.floor() as usize;
        let idx1 = (idx0 + 1).min(hp_len - 1);
        let frac = (rel_pos - idx0 as f64) as f32;
        let sample = hp_window[idx0] * (1.0 - frac) + hp_window[idx1] * frac;
        let weighted = sample * m * strength;
        if weighted.is_finite() {
            aligned_res[i] = weighted;
            res_energy_sq += (weighted as f64) * (weighted as f64);
        }
    }

    if (res_energy_sq / (head_end as f64)).sqrt() < 1e-7 {
        return false;
    }

    // Local RMS-conserving mix on `[0..head_end]`.
    let half_rms_win = ((LOCAL_RMS_WINDOW_MS * 0.0005 * sr).round() as usize).max(16);
    let base_slice = &render[..head_end];
    let base_rms = windowed_rms(base_slice, half_rms_win);

    let mut cand = vec![0.0_f32; head_end];
    for i in 0..head_end {
        let b = if base_slice[i].is_finite() {
            base_slice[i]
        } else {
            0.0
        };
        cand[i] = b + aligned_res[i];
    }
    let cand_rms = windowed_rms(&cand, half_rms_win);

    let peak_limit = if cfg.peak_clamp.is_finite() && cfg.peak_clamp > 0.0 {
        cfg.peak_clamp
    } else {
        1.0
    };

    for i in 0..head_end {
        let m = mask[i];
        if m <= 0.0 {
            continue;
        }
        let b = if render[i].is_finite() {
            render[i]
        } else {
            0.0
        };
        let mixed = if base_rms[i] > 1e-5 && cand_rms[i] > 1e-8 {
            // Preserve local window RMS strictly when base vocoder output has energy,
            // boosting transient crest sharpness without inflating consonant loudness.
            let scale = (base_rms[i] / cand_rms[i]).clamp(0.25, 1.0) as f32;
            b * (1.0 - m) + (cand[i] * scale) * m
        } else {
            // Vocoder dropped a quiet burst completely; inject bounded residual cleanly.
            b + aligned_res[i]
        };
        render[i] = if mixed.is_finite() {
            mixed.clamp(-peak_limit, peak_limit)
        } else {
            b.clamp(-peak_limit, peak_limit)
        };
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(xs: &[f32]) -> f64 {
        if xs.is_empty() {
            return 0.0;
        }
        let s: f64 = xs.iter().map(|&v| (v as f64) * (v as f64)).sum();
        (s / xs.len() as f64).sqrt()
    }

    #[test]
    fn highpass_extracts_plosive_burst_zero_mean_and_attenuates_low_freq() {
        let sr = 44_100u32;
        let n = 4410usize; // 100 ms
        let mut sig = vec![0.0_f32; n];
        for (i, slot) in sig.iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            // DC + 200 Hz low-frequency tone
            *slot = 0.35 + 0.5 * (2.0 * std::f32::consts::PI * 200.0 * t).sin();
        }
        let hp_low = extract_highpass_transient_residual(&sig, sr, DEFAULT_TRANSIENT_HP_CUTOFF_HZ);
        assert_eq!(hp_low.len(), n);
        assert!(hp_low.iter().all(|v| v.is_finite()));
        let mean_low: f64 = hp_low.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
        assert!(
            mean_low.abs() < 1e-6,
            "HP residual must be zero-mean, got {mean_low}"
        );
        // Interior attenuation of DC + 200 Hz should be > 40 dB (< 0.01 RMS)
        let interior_rms = rms(&hp_low[500..n - 500]);
        assert!(
            interior_rms < 0.01,
            "Expected 200 Hz + DC attenuated below 0.01 RMS, got {interior_rms}"
        );

        // Now test a crisp 4.5 kHz burst centered at sample 1000: zero-phase preserves exact peak location!
        let mut burst = vec![0.0_f32; n];
        let center = 1000usize;
        for (i, slot) in burst.iter_mut().enumerate() {
            let dt = (i as f32 - center as f32) / (0.0015 * sr as f32);
            let env = (-0.5 * dt * dt).exp();
            let t = i as f32 / sr as f32;
            *slot = 0.8 * env * (2.0 * std::f32::consts::PI * 4500.0 * t).cos();
        }
        let hp_burst =
            extract_highpass_transient_residual(&burst, sr, DEFAULT_TRANSIENT_HP_CUTOFF_HZ);
        let peak_in = burst
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap()
            .0;
        let peak_out = hp_burst
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap()
            .0;
        assert!(
            peak_in.abs_diff(peak_out) <= 2,
            "Zero-phase HPF must preserve burst arrival time (in={peak_in}, out={peak_out})"
        );
        assert!(
            hp_burst[peak_out].abs() > 0.5,
            "4.5 kHz burst amplitude should survive HPF, got {}",
            hp_burst[peak_out]
        );
    }

    #[test]
    fn exact_noop_when_disabled_none_or_voiced_only() {
        let sr = 44_100u32;
        let n = 4410usize;
        let base: Vec<f32> = (0..n).map(|i| 0.1 * ((i as f32) * 0.03).sin()).collect();
        let trans: Vec<f32> = (0..n).map(|i| 0.4 * ((i as f32) * 0.6).sin()).collect();
        let t_mel: Vec<f64> = (0..10).map(|k| k as f64 * (512.0 / sr as f64)).collect();
        let f0_uv = vec![0.0_f32; 10];
        let f0_voiced = vec![220.0_f32; 10];

        let align_uv = TransientAlignment {
            sample_rate: sr,
            source_offset_sec: 0.0,
            vel: 1.0,
            render_start_sec: 0.0,
            new_con_sec: 0.05,
            t_mel: &t_mel,
            f0_target: &f0_uv,
            gain_scale: 1.0,
        };

        // 1. transient == None -> bit-exact no-op
        let mut r1 = base.clone();
        assert!(!inject_plosive_transient_in_place(
            &mut r1,
            None,
            &align_uv,
            &TransientRestoreConfig::default()
        ));
        assert_eq!(r1, base);

        // 2. enabled == false -> bit-exact no-op
        let mut r2 = base.clone();
        let cfg_off = TransientRestoreConfig {
            enabled: false,
            ..TransientRestoreConfig::default()
        };
        assert!(!inject_plosive_transient_in_place(
            &mut r2,
            Some(&trans),
            &align_uv,
            &cfg_off
        ));
        assert_eq!(r2, base);

        // 3. f0_target >= 45 Hz everywhere -> bit-exact no-op
        let align_v = TransientAlignment {
            f0_target: &f0_voiced,
            ..align_uv
        };
        let mut r3 = base.clone();
        assert!(!inject_plosive_transient_in_place(
            &mut r3,
            Some(&trans),
            &align_v,
            &TransientRestoreConfig::default()
        ));
        assert_eq!(r3, base);
    }

    #[test]
    fn velocity_aligned_injection_conserves_local_rms_and_respects_boundaries() {
        let sr = 44_100u32;
        let hop = 512usize;
        let n = 8820usize; // 200 ms

        // Smeared low-crest noise floor in consonant head [0..80 ms], voiced sine after 80 ms
        let mut render = vec![0.0_f32; n];
        for (i, slot) in render.iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            *slot = 0.08 * (2.0 * std::f32::consts::PI * 1800.0 * t).sin()
                + 0.05 * (2.0 * std::f32::consts::PI * 3100.0 * t).cos();
        }
        let original = render.clone();

        // Source transient has a sharp 5 kHz plosive burst at t_src = 40 ms.
        // With vel = 0.5 (UTAU velocity = 200, 2x faster consonant), it must land at t_out = 20 ms!
        let mut trans = vec![0.0_f32; n];
        let src_center = (0.040 * sr as f64).round() as usize;
        for (i, slot) in trans.iter_mut().enumerate() {
            let dt = (i as f32 - src_center as f32) / (0.0012 * sr as f32);
            let env = (-0.5 * dt * dt).exp();
            let t = i as f32 / sr as f32;
            *slot = 0.55 * env * (2.0 * std::f32::consts::PI * 5000.0 * t).cos();
        }

        let n_frames = (n / hop) + 2;
        let t_mel: Vec<f64> = (0..n_frames)
            .map(|k| k as f64 * (hop as f64 / sr as f64))
            .collect();
        // Unvoiced (< 45 Hz) in [0..50 ms], voiced (261.6 Hz) after 50 ms
        let f0: Vec<f32> = t_mel
            .iter()
            .map(|&tm| if tm < 0.050 { 0.0 } else { 261.6 })
            .collect();

        let align = TransientAlignment {
            sample_rate: sr,
            source_offset_sec: 0.0,
            vel: 0.5,
            render_start_sec: 0.0,
            new_con_sec: 0.060,
            t_mel: &t_mel,
            f0_target: &f0,
            gain_scale: 1.0,
        };

        let modified = inject_plosive_transient_in_place(
            &mut render,
            Some(&trans),
            &align,
            &TransientRestoreConfig::default(),
        );
        assert!(modified);
        assert!(render.iter().all(|v| v.is_finite() && v.abs() <= 1.0));

        // Tail past new_con (60 ms -> sample 2646) must be 100% untouched bit-for-bit!
        let con_idx = (0.060 * sr as f64).ceil() as usize;
        assert_eq!(&render[con_idx..], &original[con_idx..]);

        // Peak delta must land right around t_out = 20 ms (sample 882) due to vel = 0.5!
        let peak_diff_idx = render[..con_idx]
            .iter()
            .zip(original[..con_idx].iter())
            .enumerate()
            .max_by(|a, b| (a.1 .0 - a.1 .1).abs().total_cmp(&(b.1 .0 - b.1 .1).abs()))
            .unwrap()
            .0;
        let expected_idx = (0.020 * sr as f64).round() as usize;
        assert!(
            peak_diff_idx.abs_diff(expected_idx) <= 10,
            "Expected velocity-aligned peak near {expected_idx} (20ms), got {peak_diff_idx}"
        );

        // Local RMS over the 12 ms window centered on the burst must stay conserved (within 15%)
        // while peak/crest sharpness increases!
        let win_lo = expected_idx.saturating_sub(264);
        let win_hi = (expected_idx + 264).min(con_idx);
        let rms_before = rms(&original[win_lo..win_hi]);
        let rms_after = rms(&render[win_lo..win_hi]);
        let peak_before = original[win_lo..win_hi]
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f32, f32::max);
        let peak_after = render[win_lo..win_hi]
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f32, f32::max);
        assert!(
            (rms_after - rms_before).abs() / rms_before.max(1e-6) < 0.15,
            "Local RMS must be conserved: before={rms_before:.4}, after={rms_after:.4}"
        );
        assert!(
            peak_after > peak_before * 1.4,
            "Expected plosive peak sharpness boost: before={peak_before:.4}, after={peak_after:.4}"
        );
    }

    #[test]
    fn guards_non_finite_and_clamps_extreme_transient() {
        let sr = 44_100u32;
        let n = 2205usize;
        let mut render = vec![0.0_f32; n];
        render[100] = f32::NAN;
        let mut trans = vec![0.0_f32; n];
        trans[400] = 50.0; // extreme spike
        trans[401] = -50.0;
        trans[402] = f32::INFINITY;

        let t_mel = vec![0.0, 0.02, 0.04];
        let f0 = vec![0.0_f32; 3];
        let align = TransientAlignment {
            sample_rate: sr,
            source_offset_sec: 0.0,
            vel: 1.0,
            render_start_sec: 0.0,
            new_con_sec: 0.04,
            t_mel: &t_mel,
            f0_target: &f0,
            gain_scale: 1.0,
        };
        let cfg = TransientRestoreConfig {
            peak_clamp: 0.95,
            ..TransientRestoreConfig::default()
        };
        let modified = inject_plosive_transient_in_place(&mut render, Some(&trans), &align, &cfg);
        assert!(modified);
        assert!(render.iter().all(|v| v.is_finite() && v.abs() <= 0.9501));
    }
}
