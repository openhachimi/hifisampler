//! Cross-note 1D Optimal-Transport (inverse-CDF / quantile) formant-trajectory coarticulation
//! morphing with harmonic-residual separation, `> 4.5 kHz` sibilant protection, strict frame
//! energy conservation, and smooth unvoiced/silence fallback.

/// Default upper frequency cutoff (Hz) above which sibilants/fricatives (`s`, `sh`, `ch`, `f`)
/// bypass frequency-axis warping and use standard constant-power bin-wise crossfade.
pub const DEFAULT_SIBILANT_CUTOFF_HZ: f64 = 4500.0;

/// Frequency bound (Hz) of the F0 + F1 voicing core used for smooth unvoiced-fricative detection.
const VOICING_CORE_MAX_HZ: f64 = 1500.0;

/// Minimum vocal-tract bin count required to perform envelope/residual Optimal-Transport warping.
const MIN_COART_WARP_BINS: usize = 6;

/// Safe internal log-Mel bounds (`ln(amp)`) preventing `exp` underflow/overflow on arbitrary inputs
/// while leaving standard `[-20.72 .. +10.0]` natural-log DRC spectra untouched.
const MIN_INTERNAL_LOG_MEL: f64 = -30.0;
const MAX_INTERNAL_LOG_MEL: f64 = 20.0;

/// Perceptual formant-density exponent (`beta = 0.5`, square-root amplitude compression) balancing
/// F1 and higher formants (F2/F3) in 1D Wasserstein quantile transport.
const FORMANT_DENSITY_BETA: f64 = 0.5;

/// Absolute perceptual floor (`~0.01 ln-Mel`) added to excess formant density so near-flat spectra
/// remain strictly positive and immune to floating-point rounding jitter.
const FORMANT_DENSITY_FLOOR: f64 = 5.0e-3;

/// Maximum stack-allocated vocal-tract bin count (covers standard 128-bin Mel without heap allocs).
const STACK_MAX_BINS: usize = 128;

/// Configuration for 1D Optimal-Transport cross-note formant coarticulation morphing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoartConfig {
    /// Number of Mel bins (default `128`).
    pub n_mels: usize,
    /// Lowest Mel filterbank frequency in Hz (default `40.0`).
    pub mel_fmin: f64,
    /// Highest Mel filterbank frequency in Hz (default `16_000.0`).
    pub mel_fmax: f64,
    /// Upper frequency cutoff in Hz (`~4.5 kHz`) protecting high-frequency sibilants from warping.
    pub sibilant_cutoff_hz: f64,
    /// Master enable switch (`true` by default; `false` reproduces exact bin-wise power crossfade).
    pub enabled: bool,
}

impl Default for CoartConfig {
    fn default() -> Self {
        Self {
            n_mels: 128,
            mel_fmin: 40.0,
            mel_fmax: 16_000.0,
            sibilant_cutoff_hz: DEFAULT_SIBILANT_CUTOFF_HZ,
            enabled: true,
        }
    }
}

impl CoartConfig {
    /// Builds a `CoartConfig` for `n_mels` bins with default 44.1 kHz Mel bounds (`40..16000 Hz`).
    #[inline]
    pub fn for_mel_bins(n_mels: usize, enabled: bool) -> Self {
        Self {
            n_mels,
            enabled,
            ..Self::default()
        }
    }

    /// Returns the first Mel bin index whose Slaney center frequency is `>= sibilant_cutoff_hz`.
    #[inline]
    pub fn sibilant_cutoff_bin(&self) -> usize {
        sibilant_cutoff_bin(
            self.n_mels,
            self.mel_fmin,
            self.mel_fmax,
            self.sibilant_cutoff_hz,
        )
    }
}

/// Smooth cubic Hermite (`C^1` critically damped smoothstep) easing `s = 3*tau^2 - 2*tau^3`
/// over clamped `tau in [0, 1]`.
#[inline]
pub fn hermite_ease(tau: f64) -> f64 {
    if !tau.is_finite() {
        return 0.5;
    }
    let t = tau.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn smoothstep_range(x: f64, edge0: f64, edge1: f64) -> f64 {
    if edge1 <= edge0 {
        return if x >= edge0 { 1.0 } else { 0.0 };
    }
    hermite_ease((x - edge0) / (edge1 - edge0))
}

#[inline]
fn sanitize_log_mel_f32(v: f32) -> f32 {
    if v.is_nan() {
        MIN_INTERNAL_LOG_MEL as f32
    } else {
        v.clamp(MIN_INTERNAL_LOG_MEL as f32, MAX_INTERNAL_LOG_MEL as f32)
    }
}

#[inline]
fn sanitize_log_mel(v: f32) -> f64 {
    sanitize_log_mel_f32(v) as f64
}

/// Computes the Slaney-scale center frequency (Hz) of Mel bin `bin` (`0 <= bin < n_mels`),
/// matching [`crate::mel::slaney_mel_filterbank`].
#[inline]
pub fn slaney_mel_bin_center_hz(bin: usize, n_mels: usize, f_min: f64, f_max: f64) -> f64 {
    if n_mels == 0 {
        return 0.0;
    }
    let fmin = if f_min.is_finite() && f_min >= 0.0 {
        f_min
    } else {
        40.0
    };
    let fmax = if f_max.is_finite() && f_max > fmin {
        f_max
    } else {
        (fmin + 16_000.0).max(8000.0)
    };

    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;
    let logstep = 6.4_f64.ln() / 27.0;

    let hz_to_mel = |f: f64| -> f64 {
        if f >= MIN_LOG_HZ {
            MIN_LOG_MEL + (f / MIN_LOG_HZ).ln() / logstep
        } else {
            f / F_SP
        }
    };
    let mel_to_hz = |m: f64| -> f64 {
        if m >= MIN_LOG_MEL {
            MIN_LOG_HZ * (logstep * (m - MIN_LOG_MEL)).exp()
        } else {
            F_SP * m
        }
    };

    let min_mel = hz_to_mel(fmin);
    let max_mel = hz_to_mel(fmax);
    let step = (max_mel - min_mel) / ((n_mels + 1) as f64);
    let idx = bin.min(n_mels - 1);
    mel_to_hz(min_mel + ((idx + 1) as f64) * step)
}

/// Returns the first Mel bin index in `0..=n_mels` whose Slaney center frequency reaches `cutoff_hz`.
#[inline]
pub fn sibilant_cutoff_bin(n_mels: usize, f_min: f64, f_max: f64, cutoff_hz: f64) -> usize {
    if n_mels == 0 {
        return 0;
    }
    let thr = if cutoff_hz.is_finite() && cutoff_hz > 0.0 {
        cutoff_hz
    } else {
        DEFAULT_SIBILANT_CUTOFF_HZ
    };
    for m in 0..n_mels {
        if slaney_mel_bin_center_hz(m, n_mels, f_min, f_max) >= thr {
            return m;
        }
    }
    n_mels
}

/// Separates a vocal-tract log-Mel vector `log_mel[0..M]` into a smooth macro-formant envelope
/// `env_out[0..M]` and fine harmonic residual `res_out[0..M] = log_mel - env_out`.
///
/// Uses a zero-phase reflected 9-tap B-spline binomial lifter
/// (`[1, 8, 28, 56, 70, 56, 28, 8, 1] / 256`, $\sigma = \sqrt{2}$ bins), which is strictly
/// variation-diminishing (zero Gibbs sidelobes on narrow peaks) while rejecting fine harmonic
/// comb ripples into `res_out`.
pub fn separate_formant_envelope_and_residual(
    log_mel: &[f64],
    env_out: &mut [f64],
    res_out: &mut [f64],
) {
    let n = log_mel.len().min(env_out.len()).min(res_out.len());
    if n == 0 {
        return;
    }
    if n == 1 {
        env_out[0] = log_mel[0];
        res_out[0] = 0.0;
        return;
    }

    // Pass 1: 9-tap zero-phase reflected B-spline binomial lowpass (`sigma = sqrt(2)` bins).
    smooth_9tap_reflected(&log_mel[..n], &mut env_out[..n]);

    // Pass 2: Locally-bounded Tukey twicing (`env1 + smooth9(log_mel - env1)`) restores macro-formant
    // peak curvature (`H''(0) = 0`) without introducing negative skirt undershoot below local minima.
    for i in 0..n {
        res_out[i] = log_mel[i] - env_out[i];
    }
    if n <= STACK_MAX_BINS {
        let mut corr = [0.0_f64; STACK_MAX_BINS];
        smooth_9tap_reflected(&res_out[..n], &mut corr[..n]);
        apply_bounded_twicing(
            &log_mel[..n],
            &corr[..n],
            &mut env_out[..n],
            &mut res_out[..n],
        );
    } else {
        let mut corr = vec![0.0_f64; n];
        smooth_9tap_reflected(&res_out[..n], &mut corr);
        apply_bounded_twicing(&log_mel[..n], &corr, &mut env_out[..n], &mut res_out[..n]);
    }
}

fn smooth_9tap_reflected(src: &[f64], dst: &mut [f64]) {
    const KERNEL_9: [f64; 9] = [
        1.0 / 256.0,
        8.0 / 256.0,
        28.0 / 256.0,
        56.0 / 256.0,
        70.0 / 256.0,
        56.0 / 256.0,
        28.0 / 256.0,
        8.0 / 256.0,
        1.0 / 256.0,
    ];
    let n = src.len().min(dst.len());
    let max_idx = (n - 1) as isize;
    for (i, out_slot) in dst[..n].iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        for (k, &wk) in KERNEL_9.iter().enumerate() {
            let raw = (i as isize) + (k as isize) - 4;
            let reflected = if raw < 0 {
                (-raw).min(max_idx)
            } else if raw > max_idx {
                (2 * max_idx - raw).max(0)
            } else {
                raw
            } as usize;
            acc += src[reflected] * wk;
        }
        *out_slot = acc;
    }
}

fn smooth_5tap_reflected(src: &[f64], dst: &mut [f64]) {
    const KERNEL_5: [f64; 5] = [1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0];
    let n = src.len().min(dst.len());
    if n == 0 {
        return;
    }
    if n == 1 {
        dst[0] = src[0];
        return;
    }
    let max_idx = (n - 1) as isize;
    for (i, out_slot) in dst[..n].iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        for (k, &wk) in KERNEL_5.iter().enumerate() {
            let raw = (i as isize) + (k as isize) - 2;
            let reflected = if raw < 0 {
                (-raw).min(max_idx)
            } else if raw > max_idx {
                (2 * max_idx - raw).max(0)
            } else {
                raw
            } as usize;
            acc += src[reflected] * wk;
        }
        *out_slot = acc;
    }
}

fn apply_bounded_twicing(log_mel: &[f64], corr: &[f64], env_out: &mut [f64], res_out: &mut [f64]) {
    let n = log_mel.len();
    for i in 0..n {
        let lo = i.saturating_sub(2);
        let hi = (i + 2).min(n - 1);
        let mut lmin = f64::INFINITY;
        let mut lmax = f64::NEG_INFINITY;
        for &v in &log_mel[lo..=hi] {
            if v < lmin {
                lmin = v;
            }
            if v > lmax {
                lmax = v;
            }
        }
        let e = (env_out[i] + corr[i]).clamp(lmin, lmax);
        env_out[i] = e;
        res_out[i] = log_mel[i] - e;
    }
}

/// Estimates continuous acoustic voicing confidence in `[0.0, 1.0]` for a single frame.
///
/// Smoothly falls to `0.0` on silence / sub-floor spectra (`log_rms_low <= -9.5`) and on
/// high-frequency-dominated unvoiced fricatives lacking low-band F0/F1 voicing or formant peaks.
fn spectral_voicing_confidence(
    pow_full: &[f64],
    env_low: &[f64],
    cutoff_bin: usize,
    voicing_core_bin: usize,
) -> f64 {
    let n = pow_full.len();
    let m = cutoff_bin.min(n);
    if m == 0 {
        return 0.0;
    }

    let sum_low: f64 = pow_full[..m].iter().copied().sum();
    let mean_low = (sum_low / (m as f64)).max(1.0e-30);
    let log_rms_low = 0.5 * mean_low.ln();

    // Gate 1: vocal-tract energy above silence floor (`-9.5` -> `0.0`, `-7.5` -> `1.0`).
    let energy_gate = smoothstep_range(log_rms_low, -9.5, -7.5);
    if energy_gate <= 0.0 {
        return 0.0;
    }

    // Gate 2: detect unvoiced sibilant/fricative hiss where `>= 4.5 kHz` energy strongly exceeds
    // `< 4.5 kHz` energy AND the `< 1.5 kHz` voicing core + formant prominence are weak.
    let fricative_gate = if n > m {
        let sum_high: f64 = pow_full[m..].iter().copied().sum();
        let mean_high = (sum_high / ((n - m) as f64)).max(1.0e-30);
        let high_to_low_ln = 0.5 * (mean_high / mean_low).ln();
        if high_to_low_ln > 0.7 {
            let core_m = voicing_core_bin.clamp(1, m);
            let mean_core =
                (pow_full[..core_m].iter().copied().sum::<f64>() / (core_m as f64)).max(1.0e-30);
            let log_rms_core = 0.5 * mean_core.ln();

            let mut env_min = f64::INFINITY;
            let mut env_max = f64::NEG_INFINITY;
            for &v in &env_low[..m] {
                if v < env_min {
                    env_min = v;
                }
                if v > env_max {
                    env_max = v;
                }
            }
            let prominence = (env_max - env_min).max(0.0);

            // Preserve full OT warping whenever either `< 1.5 kHz` F0/F1 voicing core is strong
            // OR `< 4.5 kHz` carries a distinct formant peak (`prominence >= 1.5` ln-Mel).
            let core_support = smoothstep_range(log_rms_core, -7.5, -5.0)
                .max(smoothstep_range(prominence, 0.8, 1.8));
            let hiss_excess = smoothstep_range(high_to_low_ln, 0.7, 2.0);
            1.0 - hiss_excess * (1.0 - core_support)
        } else {
            1.0
        }
    } else {
        1.0
    };

    (energy_gate * fricative_gate).clamp(0.0, 1.0)
}

/// Computes the exact 1D Wasserstein-2 displacement interpolant PDF `out_pdf[0..M]` between
/// strictly positive discrete densities `pdf_a[0..M]` and `pdf_b[0..M]` at transport fraction
/// `s in [0, 1]` via $O(M)$ piecewise-linear quantile (inverse-CDF) merging.
pub fn wasserstein_1d_barycenter_pdf(pdf_a: &[f64], pdf_b: &[f64], s: f64, out_pdf: &mut [f64]) {
    let m = pdf_a.len().min(pdf_b.len()).min(out_pdf.len());
    if m == 0 {
        return;
    }
    if m == 1 {
        out_pdf[0] = 1.0;
        return;
    }

    let s = s.clamp(0.0, 1.0);
    if m <= STACK_MAX_BINS {
        let mut cdf_a = [0.0_f64; STACK_MAX_BINS + 1];
        let mut cdf_b = [0.0_f64; STACK_MAX_BINS + 1];
        let mut knot_x = [0.0_f64; 2 * STACK_MAX_BINS + 2];
        let mut knot_u = [0.0_f64; 2 * STACK_MAX_BINS + 2];
        wasserstein_1d_inner(
            &pdf_a[..m],
            &pdf_b[..m],
            s,
            &mut out_pdf[..m],
            &mut cdf_a[..=m],
            &mut cdf_b[..=m],
            &mut knot_x[..=(2 * m + 1)],
            &mut knot_u[..=(2 * m + 1)],
        );
    } else {
        let mut cdf_a = vec![0.0_f64; m + 1];
        let mut cdf_b = vec![0.0_f64; m + 1];
        let mut knot_x = vec![0.0_f64; 2 * m + 2];
        let mut knot_u = vec![0.0_f64; 2 * m + 2];
        wasserstein_1d_inner(
            &pdf_a[..m],
            &pdf_b[..m],
            s,
            &mut out_pdf[..m],
            &mut cdf_a,
            &mut cdf_b,
            &mut knot_x,
            &mut knot_u,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn wasserstein_1d_inner(
    pdf_a: &[f64],
    pdf_b: &[f64],
    s: f64,
    out_pdf: &mut [f64],
    cdf_a: &mut [f64],
    cdf_b: &mut [f64],
    knot_x: &mut [f64],
    knot_u: &mut [f64],
) {
    let m = out_pdf.len();
    cdf_a[0] = 0.0;
    cdf_b[0] = 0.0;
    for i in 0..m {
        cdf_a[i + 1] = cdf_a[i] + pdf_a[i].max(1.0e-18);
        cdf_b[i + 1] = cdf_b[i] + pdf_b[i].max(1.0e-18);
    }
    let inv_a = 1.0 / cdf_a[m].max(1.0e-30);
    let inv_b = 1.0 / cdf_b[m].max(1.0e-30);
    for slot in &mut cdf_a[1..m] {
        *slot *= inv_a;
    }
    for slot in &mut cdf_b[1..m] {
        *slot *= inv_b;
    }
    cdf_a[m] = 1.0;
    cdf_b[m] = 1.0;

    #[inline]
    fn eval_quantile(cdf: &[f64], m: usize, hint_bin: &mut usize, u: f64) -> f64 {
        while *hint_bin + 1 < m && u > cdf[*hint_bin + 1] {
            *hint_bin += 1;
        }
        let b = *hint_bin;
        let u0 = cdf[b];
        let u1 = cdf[b + 1];
        let du = u1 - u0;
        if du > 1.0e-18 {
            (b as f64) + ((u - u0) / du).clamp(0.0, 1.0)
        } else {
            b as f64
        }
    }

    let m_f = m as f64;
    knot_x[0] = 0.0;
    knot_u[0] = 0.0;
    let mut k_len = 1usize;
    let mut pa = 1usize;
    let mut pb = 1usize;
    let mut bin_a = 0usize;
    let mut bin_b = 0usize;

    while pa <= m || pb <= m {
        let ua = if pa <= m { cdf_a[pa] } else { 2.0 };
        let ub = if pb <= m { cdf_b[pb] } else { 2.0 };

        let (u_next, exact_qa, exact_qb) = if (ua - ub).abs() <= 1.0e-14 {
            let qa = pa as f64;
            let qb = pb as f64;
            pa += 1;
            pb += 1;
            (0.5 * (ua + ub), Some(qa), Some(qb))
        } else if ua < ub {
            let qa = pa as f64;
            pa += 1;
            (ua, Some(qa), None)
        } else {
            let qb = pb as f64;
            pb += 1;
            (ub, None, Some(qb))
        };

        let u_clamped = u_next.clamp(knot_u[k_len - 1], 1.0);
        if u_clamped <= knot_u[k_len - 1] + 1.0e-15 && u_clamped < 1.0 {
            continue;
        }

        let qa = exact_qa.unwrap_or_else(|| eval_quantile(cdf_a, m, &mut bin_a, u_clamped));
        let qb = exact_qb.unwrap_or_else(|| eval_quantile(cdf_b, m, &mut bin_b, u_clamped));
        let x_next = ((1.0 - s) * qa + s * qb).clamp(knot_x[k_len - 1], m_f);

        knot_x[k_len] = x_next;
        knot_u[k_len] = u_clamped;
        k_len += 1;
    }

    knot_x[k_len - 1] = m_f;
    knot_u[k_len - 1] = 1.0;

    let mut seg = 0usize;
    let mut prev_f = 0.0_f64;
    for (bin_idx, dst) in out_pdf[..(m - 1)].iter_mut().enumerate() {
        let target_x = (bin_idx + 1) as f64;
        while seg + 1 < k_len && knot_x[seg + 1] < target_x {
            seg += 1;
        }
        let f_val = if seg + 1 < k_len {
            let x0 = knot_x[seg];
            let x1 = knot_x[seg + 1];
            let u0 = knot_u[seg];
            let u1 = knot_u[seg + 1];
            let dx = x1 - x0;
            if dx > 1.0e-15 {
                u0 + (u1 - u0) * ((target_x - x0) / dx).clamp(0.0, 1.0)
            } else {
                u1
            }
        } else {
            1.0
        }
        .clamp(prev_f, 1.0);

        *dst = (f_val - prev_f).max(0.0);
        prev_f = f_val;
    }
    out_pdf[m - 1] = (1.0 - prev_f).max(0.0);
}

/// Morphs an outgoing log-Mel frame `log_a` and incoming log-Mel frame `log_b` across overlap
/// progress `tau in [0, 1]`, writing linear power `amp^2` per bin into `out_power`.
///
/// Matches legacy `phrase.rs` linear-amplitude accumulation (`(log_v.exp() as f64)^2`) when
/// `config.enabled == false` or when falling back on unvoiced/silent frames.
pub fn morph_mel_power_into(
    log_a: &[f32],
    log_b: &[f32],
    tau: f64,
    config: &CoartConfig,
    out_power: &mut [f64],
) {
    morph_mel_power_with_voicing_into(log_a, log_b, tau, true, true, config, out_power);
}

/// Morphs an outgoing log-Mel frame `log_a` and incoming log-Mel frame `log_b` with explicit
/// voicing flags `(voiced_a, voiced_b)`, writing linear power `amp^2` per bin into `out_power`.
pub fn morph_mel_power_with_voicing_into(
    log_a: &[f32],
    log_b: &[f32],
    tau: f64,
    voiced_a: bool,
    voiced_b: bool,
    config: &CoartConfig,
    out_power: &mut [f64],
) {
    let n = log_a.len().min(log_b.len()).min(out_power.len());
    if n == 0 {
        return;
    }

    let tau = if tau.is_finite() {
        tau.clamp(0.0, 1.0)
    } else {
        0.5
    };
    let w_a = 1.0 - tau;
    let w_b = tau;

    if n <= STACK_MAX_BINS {
        let mut la = [0.0_f64; STACK_MAX_BINS];
        let mut lb = [0.0_f64; STACK_MAX_BINS];
        let mut pa = [0.0_f64; STACK_MAX_BINS];
        let mut pb = [0.0_f64; STACK_MAX_BINS];
        morph_mel_power_core(
            &log_a[..n],
            &log_b[..n],
            tau,
            w_a,
            w_b,
            voiced_a,
            voiced_b,
            config,
            &mut out_power[..n],
            &mut la[..n],
            &mut lb[..n],
            &mut pa[..n],
            &mut pb[..n],
        );
    } else {
        let mut la = vec![0.0_f64; n];
        let mut lb = vec![0.0_f64; n];
        let mut pa = vec![0.0_f64; n];
        let mut pb = vec![0.0_f64; n];
        morph_mel_power_core(
            &log_a[..n],
            &log_b[..n],
            tau,
            w_a,
            w_b,
            voiced_a,
            voiced_b,
            config,
            &mut out_power[..n],
            &mut la,
            &mut lb,
            &mut pa,
            &mut pb,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn morph_mel_power_core(
    log_a: &[f32],
    log_b: &[f32],
    tau: f64,
    w_a: f64,
    w_b: f64,
    voiced_a: bool,
    voiced_b: bool,
    config: &CoartConfig,
    out_power: &mut [f64],
    la: &mut [f64],
    lb: &mut [f64],
    pa: &mut [f64],
    pb: &mut [f64],
) {
    let n = out_power.len();

    for i in 0..n {
        let sa = sanitize_log_mel_f32(log_a[i]);
        let sb = sanitize_log_mel_f32(log_b[i]);
        la[i] = sa as f64;
        lb[i] = sb as f64;
        let amp_a = sa.exp() as f64;
        let amp_b = sb.exp() as f64;
        pa[i] = amp_a * amp_a;
        pb[i] = amp_b * amp_b;
        out_power[i] = w_a * amp_a * amp_a + w_b * amp_b * amp_b;
    }

    if !config.enabled || !voiced_a || !voiced_b {
        return;
    }
    if tau <= 0.0 {
        out_power.copy_from_slice(pa);
        return;
    }
    if tau >= 1.0 {
        out_power.copy_from_slice(pb);
        return;
    }

    let cutoff = sibilant_cutoff_bin(
        n,
        config.mel_fmin,
        config.mel_fmax,
        config.sibilant_cutoff_hz,
    )
    .min(n);
    if cutoff < MIN_COART_WARP_BINS {
        return;
    }
    let voicing_core =
        sibilant_cutoff_bin(n, config.mel_fmin, config.mel_fmax, VOICING_CORE_MAX_HZ)
            .clamp(1, cutoff);

    if cutoff <= STACK_MAX_BINS {
        let mut env_a = [0.0_f64; STACK_MAX_BINS];
        let mut res_a = [0.0_f64; STACK_MAX_BINS];
        let mut env_b = [0.0_f64; STACK_MAX_BINS];
        let mut res_b = [0.0_f64; STACK_MAX_BINS];
        let mut rho_a = [0.0_f64; STACK_MAX_BINS];
        let mut rho_b = [0.0_f64; STACK_MAX_BINS];
        let mut pdf_s = [0.0_f64; STACK_MAX_BINS];
        let mut pow_ot = [0.0_f64; STACK_MAX_BINS];
        warp_formant_band(
            tau,
            cutoff,
            voicing_core,
            la,
            lb,
            pa,
            pb,
            out_power,
            &mut env_a[..cutoff],
            &mut res_a[..cutoff],
            &mut env_b[..cutoff],
            &mut res_b[..cutoff],
            &mut rho_a[..cutoff],
            &mut rho_b[..cutoff],
            &mut pdf_s[..cutoff],
            &mut pow_ot[..cutoff],
        );
    } else {
        let mut env_a = vec![0.0_f64; cutoff];
        let mut res_a = vec![0.0_f64; cutoff];
        let mut env_b = vec![0.0_f64; cutoff];
        let mut res_b = vec![0.0_f64; cutoff];
        let mut rho_a = vec![0.0_f64; cutoff];
        let mut rho_b = vec![0.0_f64; cutoff];
        let mut pdf_s = vec![0.0_f64; cutoff];
        let mut pow_ot = vec![0.0_f64; cutoff];
        warp_formant_band(
            tau,
            cutoff,
            voicing_core,
            la,
            lb,
            pa,
            pb,
            out_power,
            &mut env_a,
            &mut res_a,
            &mut env_b,
            &mut res_b,
            &mut rho_a,
            &mut rho_b,
            &mut pdf_s,
            &mut pow_ot,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn warp_formant_band(
    tau: f64,
    cutoff: usize,
    voicing_core: usize,
    la: &[f64],
    lb: &[f64],
    pa: &[f64],
    pb: &[f64],
    out_power: &mut [f64],
    env_a: &mut [f64],
    res_a: &mut [f64],
    env_b: &mut [f64],
    res_b: &mut [f64],
    rho_a: &mut [f64],
    rho_b: &mut [f64],
    pdf_s: &mut [f64],
    pow_ot: &mut [f64],
) {
    separate_formant_envelope_and_residual(&la[..cutoff], env_a, res_a);
    separate_formant_envelope_and_residual(&lb[..cutoff], env_b, res_b);

    let conf_a = spectral_voicing_confidence(pa, env_a, cutoff, voicing_core);
    let conf_b = spectral_voicing_confidence(pb, env_b, cutoff, voicing_core);
    let sum_pa_low: f64 = pa[..cutoff].iter().copied().sum();
    let sum_pb_low: f64 = pb[..cutoff].iter().copied().sum();
    let max_low = sum_pa_low.max(sum_pb_low).max(1.0e-30);
    let min_low = sum_pa_low.min(sum_pb_low).max(1.0e-30);
    let level_ratio_db = 10.0 * (min_low / max_low).log10();
    // Attenuate OT morphing when one frame is 4..14 dB quieter (e.g. nasal closure, consonant
    // dip, or release fade overlapping a loud vowel), preventing a quiet flat spectrum from
    // hijacking the loud vowel's formant probability distribution.
    let level_match_gate = smoothstep_range(level_ratio_db, -14.0, -4.0);
    let gamma = (conf_a * conf_b * level_match_gate).clamp(0.0, 1.0);
    if gamma <= 1.0e-6 {
        return;
    }

    let target_low_power: f64 = out_power[..cutoff].iter().copied().sum();
    if target_low_power <= 1.0e-30 || !target_low_power.is_finite() {
        return;
    }

    // Smooth cubic Hermite easing across overlap progress `tau in [0, 1]`.
    let s = hermite_ease(tau);

    let mut base_a = f64::INFINITY;
    let mut base_b = f64::INFINITY;
    let mut min_log_a = f64::INFINITY;
    let mut min_log_b = f64::INFINITY;
    for i in 0..cutoff {
        if env_a[i] < base_a {
            base_a = env_a[i];
        }
        if env_b[i] < base_b {
            base_b = env_b[i];
        }
        if la[i] < min_log_a {
            min_log_a = la[i];
        }
        if lb[i] < min_log_b {
            min_log_b = lb[i];
        }
    }

    let mut z_a = 0.0_f64;
    let mut z_b = 0.0_f64;
    for i in 0..cutoff {
        let da =
            ((env_a[i] - base_a).max(0.0) * FORMANT_DENSITY_BETA).exp_m1() + FORMANT_DENSITY_FLOOR;
        let db =
            ((env_b[i] - base_b).max(0.0) * FORMANT_DENSITY_BETA).exp_m1() + FORMANT_DENSITY_FLOOR;
        rho_a[i] = da;
        rho_b[i] = db;
        z_a += da;
        z_b += db;
    }

    wasserstein_1d_barycenter_pdf(rho_a, rho_b, s, pdf_s);

    let z_s = (1.0 - s) * z_a + s * z_b;
    let base_s = (1.0 - s) * base_a + s * base_b;
    let floor_s = (1.0 - s) * min_log_a + s * min_log_b;
    let inv_beta = 1.0 / FORMANT_DENSITY_BETA;

    // Total variation distance between normalized formant PDFs (`0` when `env_a == env_b`).
    let inv_za = 1.0 / z_a.max(1.0e-30);
    let inv_zb = 1.0 / z_b.max(1.0e-30);
    let mut tv_dist = 0.0_f64;
    for i in 0..cutoff {
        tv_dist += (rho_a[i] * inv_za - rho_b[i] * inv_zb).abs();
    }
    tv_dist *= 0.5;

    // Reconstruct raw transported envelope into `rho_a` scratch, then de-alias discrete CDF knot
    // steps into `rho_b` scratch proportional to `4*s*(1-s)` and transport displacement `tv_dist`.
    for i in 0..cutoff {
        let rho_s = z_s * pdf_s[i];
        let excess = (rho_s - FORMANT_DENSITY_FLOOR).max(0.0);
        rho_a[i] = base_s + inv_beta * excess.ln_1p();
    }
    let dealias = (4.0 * s * (1.0 - s)) * smoothstep_range(tv_dist, 0.0, 0.12);
    if dealias > 1.0e-6 {
        smooth_5tap_reflected(&rho_a[..cutoff], &mut rho_b[..cutoff]);
    }

    let mut sum_ot = 0.0_f64;
    for i in 0..cutoff {
        let env_s = if dealias > 1.0e-6 {
            (1.0 - dealias) * rho_a[i] + dealias * rho_b[i]
        } else {
            rho_a[i]
        };

        // Attenuate source residual where that source's formant envelope has moved away from bin `i`,
        // preventing abandoned residual ripples while keeping active harmonic comb structure intact.
        let diff_a = (env_a[i] - env_s).max(0.0);
        let diff_b = (env_b[i] - env_s).max(0.0);
        let ga = 1.0 - smoothstep_range(diff_a, 0.0, 0.75);
        let gb = 1.0 - smoothstep_range(diff_b, 0.0, 0.75);
        let ra_eff = (ga * res_a[i]).clamp(-10.0, 10.0);
        let rb_eff = (gb * res_b[i]).clamp(-10.0, 10.0);

        let r_pow_s = (1.0 - s) * (2.0 * ra_eff).exp() + s * (2.0 * rb_eff).exp();
        let res_s = 0.5 * r_pow_s.max(1.0e-30).ln();

        let log_combined = (env_s + res_s)
            .max(floor_s)
            .clamp(MIN_INTERNAL_LOG_MEL, MAX_INTERNAL_LOG_MEL);
        let p = (2.0 * log_combined).exp();
        pow_ot[i] = p;
        sum_ot += p;
    }

    if sum_ot <= 1.0e-30 || !sum_ot.is_finite() {
        return;
    }

    let prelim_scale = target_low_power / sum_ot;
    for p in pow_ot.iter_mut() {
        *p *= prelim_scale;
    }

    // Smooth 3-bin spatial guard right below `cutoff` (~4.2..4.5 kHz) so the vocal-tract band
    // meets the unwarped `>= 4.5 kHz` sibilant band continuously without touching `>= cutoff`.
    let guard = if cutoff >= 16 { 3usize } else { 0usize };
    if guard > 0 {
        let g_start = cutoff - guard;
        let mut post_guard_sum: f64 = pow_ot[..g_start].iter().copied().sum();
        for k in 0..guard {
            let idx = g_start + k;
            let eta = hermite_ease(((k + 1) as f64) / ((guard + 1) as f64));
            pow_ot[idx] = (1.0 - eta) * pow_ot[idx] + eta * out_power[idx];
            post_guard_sum += pow_ot[idx];
        }
        if post_guard_sum > 1.0e-30 && post_guard_sum.is_finite() {
            let final_scale = target_low_power / post_guard_sum;
            for p in pow_ot.iter_mut() {
                *p *= final_scale;
            }
        }
    }

    // Guard dominant `< 1.5 kHz` F0/F1 voicing energy against being hollowed out into mid-high
    // bands when an incoming nasal/consonant frame has a flatter spectral centroid than an
    // outgoing vowel.
    let core_lin: f64 = out_power[..voicing_core].iter().copied().sum();
    let core_ot: f64 = pow_ot[..voicing_core].iter().copied().sum();
    let core_guard = if core_lin > 0.65 * target_low_power && core_ot < core_lin {
        let core_drop_db = 10.0 * (core_ot.max(1.0e-30) / core_lin.max(1.0e-30)).log10();
        smoothstep_range(core_drop_db, -3.0, -1.0)
    } else {
        1.0
    };
    let eff_gamma = (gamma * core_guard).clamp(0.0, 1.0);
    if eff_gamma <= 1.0e-6 {
        return;
    }

    // Convex blend in linear power domain by continuous confidence `eff_gamma in [0, 1]`
    // strictly preserves `sum(out_power[..cutoff]) == target_low_power` for every `eff_gamma`!
    for (dst, &p_ot) in out_power[..cutoff].iter_mut().zip(pow_ot.iter()) {
        *dst = (1.0 - eff_gamma) * (*dst) + eff_gamma * p_ot;
    }
}

/// Morphs two log-Mel frames (`ln(amp)`) across overlap progress `tau in [0, 1]` and returns
/// the morphed log-Mel frame (`[n_mels]`).
pub fn morph_log_mel_frame(
    log_a: &[f32],
    log_b: &[f32],
    tau: f64,
    config: &CoartConfig,
) -> Vec<f32> {
    morph_log_mel_frame_with_voicing(log_a, log_b, tau, true, true, config)
}

/// Morphs two log-Mel frames (`ln(amp)`) with explicit `(voiced_a, voiced_b)` flags across
/// overlap progress `tau in [0, 1]` and returns the morphed log-Mel frame (`[n_mels]`).
pub fn morph_log_mel_frame_with_voicing(
    log_a: &[f32],
    log_b: &[f32],
    tau: f64,
    voiced_a: bool,
    voiced_b: bool,
    config: &CoartConfig,
) -> Vec<f32> {
    let n = log_a.len().min(log_b.len());
    if n == 0 {
        return Vec::new();
    }
    if config.enabled && voiced_a && voiced_b && tau.is_finite() {
        if tau <= 0.0 {
            return log_a[..n]
                .iter()
                .map(|&v| sanitize_log_mel(v) as f32)
                .collect();
        }
        if tau >= 1.0 {
            return log_b[..n]
                .iter()
                .map(|&v| sanitize_log_mel(v) as f32)
                .collect();
        }
    }

    let mut pow = vec![0.0_f64; n];
    morph_mel_power_with_voicing_into(log_a, log_b, tau, voiced_a, voiced_b, config, &mut pow);
    pow.into_iter()
        .map(|p| (0.5 * p.max(1.0e-60).ln()) as f32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    fn make_formant_frame(
        n_mels: usize,
        floor_ln: f32,
        center_bin: f64,
        sigma: f64,
        amp_ln: f32,
    ) -> Vec<f32> {
        (0..n_mels)
            .map(|m| {
                let d = (m as f64 - center_bin) / sigma;
                floor_ln + amp_ln * ((-0.5 * d * d).exp() as f32)
            })
            .collect()
    }

    fn total_linear_power(log_mel: &[f32]) -> f64 {
        log_mel
            .iter()
            .map(|&v| {
                let a = v.exp() as f64;
                a * a
            })
            .sum()
    }

    fn argmax_bin(slice: &[f32]) -> usize {
        slice
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    #[test]
    fn formant_peak_glides_unimodally_through_midpoint_without_bimodal_ghosts() {
        let cfg = CoartConfig::default();
        let cutoff = cfg.sibilant_cutoff_bin();
        assert_eq!(cutoff, 85);

        let bin_a = 20usize;
        let bin_b = 56usize;
        let expected_mid = (bin_a + bin_b) / 2; // bin 38
        let frame_a = make_formant_frame(128, -8.0, bin_a as f64, 3.0, 7.5);
        let frame_b = make_formant_frame(128, -8.0, bin_b as f64, 3.0, 7.5);

        // Disabled (legacy bin-wise crossfade) produces bimodal ghost peaks at bins 20 and 56
        // with a deep valley at midpoint bin 38!
        let mut legacy_cfg = cfg;
        legacy_cfg.enabled = false;
        let legacy_mid = morph_log_mel_frame(&frame_a, &frame_b, 0.5, &legacy_cfg);
        assert!(
            legacy_mid[bin_a] > legacy_mid[expected_mid] + 5.0
                && legacy_mid[bin_b] > legacy_mid[expected_mid] + 5.0,
            "legacy crossfade sanity check: expected bimodal peaks at {bin_a} & {bin_b}"
        );

        // Enabled 1D OT coarticulation glides the single formant peak smoothly to `(A + B) / 2`!
        let morphed_mid = morph_log_mel_frame(&frame_a, &frame_b, 0.5, &cfg);
        let peak_bin = argmax_bin(&morphed_mid[..cutoff]);
        assert!(
            peak_bin.abs_diff(expected_mid) <= 1,
            "expected peak at midpoint {expected_mid}, got {peak_bin}"
        );
        assert!(
            morphed_mid[expected_mid] > morphed_mid[bin_a] + 5.0
                && morphed_mid[expected_mid] > morphed_mid[bin_b] + 5.0,
            "morphed midpoint must concentrate formant energy at {expected_mid}, not bimodal {bin_a}/{bin_b}"
        );

        // Strictly unimodal above -7.5 floor (zero secondary ghost maxima across vocal-tract band)
        let significant_peaks: Vec<usize> = (1..(cutoff - 1))
            .filter(|&m| {
                morphed_mid[m] > -7.5
                    && morphed_mid[m] > morphed_mid[m - 1]
                    && morphed_mid[m] >= morphed_mid[m + 1]
            })
            .collect();
        assert_eq!(
            significant_peaks.len(),
            1,
            "expected strictly 1 unimodal formant peak, found peaks at bins {significant_peaks:?}"
        );

        // Monotonic peak trajectory across overlap progress tau in [0, 1]
        let mut prev_centroid = 0.0_f64;
        for step in 0..=8 {
            let tau = (step as f64) / 8.0;
            let frame = morph_log_mel_frame(&frame_a, &frame_b, tau, &cfg);
            let mut num = 0.0_f64;
            let mut den = 0.0_f64;
            for (m, &v) in frame[..cutoff].iter().enumerate() {
                let p = (2.0 * (v as f64)).exp();
                num += (m as f64) * p;
                den += p;
            }
            let centroid = num / den;
            assert!(
                centroid >= prev_centroid - 1e-6,
                "formant centroid moved backwards at tau={tau}: {centroid} < {prev_centroid}"
            );
            prev_centroid = centroid;
        }
    }

    #[test]
    fn strict_energy_conservation_and_finite_outputs_on_extreme_edge_inputs() {
        let cfg = CoartConfig::default();

        // 1. Equal-energy and unequal-energy formant transitions conserve total linear frame power
        let frame_a = make_formant_frame(128, -7.0, 18.0, 3.5, 7.0);
        let mut frame_b = make_formant_frame(128, -6.0, 62.0, 4.0, 8.0);
        // Add upper-band sibilant energy as well
        frame_b[88..112].fill(-1.5);
        let e_a = total_linear_power(&frame_a);
        let e_b = total_linear_power(&frame_b);

        for step in 0..=20 {
            let tau = (step as f64) / 20.0;
            let out = morph_log_mel_frame(&frame_a, &frame_b, tau, &cfg);
            assert!(out.iter().all(|v| v.is_finite()));
            let e_out = total_linear_power(&out);
            let e_expected = (1.0 - tau) * e_a + tau * e_b;
            let rel_err = (e_out - e_expected).abs() / e_expected;
            assert!(
                rel_err < 1.0e-5,
                "energy mismatch at tau={tau}: got {e_out}, expected {e_expected} (rel_err={rel_err})"
            );
        }

        // 2. Silence, ln(0) = -inf, +inf, NaN, flat spectra, and out-of-range tau never produce NaN/Inf
        let silent_a = vec![-11.512925_f32; 128];
        let silent_b = vec![-20.723266_f32; 128];
        let out_silent = morph_log_mel_frame(&silent_a, &silent_b, 0.5, &cfg);
        assert!(out_silent.iter().all(|v| v.is_finite()));

        let mut nasty_a = vec![f32::NEG_INFINITY; 128];
        nasty_a[0] = f32::NAN;
        nasty_a[10] = f32::INFINITY;
        let mut nasty_b = vec![-100.0_f32; 128];
        nasty_b[95] = f32::NAN;
        for &bad_tau in &[-2.0, 0.0, 0.5, 1.0, 5.0, f64::NAN, f64::INFINITY] {
            let out = morph_log_mel_frame(&nasty_a, &nasty_b, bad_tau, &cfg);
            assert_eq!(out.len(), 128);
            assert!(
                out.iter().all(|v| v.is_finite()),
                "non-finite output for tau={bad_tau}"
            );
        }

        // 3. Tiny / empty slice lengths handled safely
        assert!(morph_log_mel_frame(&[], &[], 0.5, &cfg).is_empty());
        let tiny = morph_log_mel_frame(&[-2.0; 4], &[-2.0; 4], 0.5, &cfg);
        assert_eq!(tiny.len(), 4);
        for v in tiny {
            assert_abs_diff_eq!(v, -2.0, epsilon = 1e-6);
        }
    }

    #[test]
    fn high_frequency_sibilants_above_4500_hz_are_protected_from_warping() {
        let cfg = CoartConfig::default();
        let cutoff = cfg.sibilant_cutoff_bin();
        assert!(
            slaney_mel_bin_center_hz(cutoff, 128, 40.0, 16_000.0) >= 4500.0
                && slaney_mel_bin_center_hz(cutoff - 1, 128, 40.0, 16_000.0) < 4500.0
        );

        // Low-band vowel formants at distinct bins (22 vs 54) + distinct sibilant peaks above 4.5 kHz (92 vs 114)
        let mut frame_a = make_formant_frame(128, -8.0, 22.0, 3.0, 7.0);
        let mut frame_b = make_formant_frame(128, -8.0, 54.0, 3.0, 7.0);
        for m in cutoff..128 {
            let da = (m as f64 - 92.0) / 2.5;
            let db = (m as f64 - 114.0) / 2.5;
            frame_a[m] = -8.0 + 7.5 * ((-0.5 * da * da).exp() as f32);
            frame_b[m] = -8.0 + 7.5 * ((-0.5 * db * db).exp() as f32);
        }

        let mut legacy_cfg = cfg;
        legacy_cfg.enabled = false;

        for &tau in &[0.2, 0.5, 0.8] {
            let morphed = morph_log_mel_frame(&frame_a, &frame_b, tau, &cfg);
            let legacy = morph_log_mel_frame(&frame_a, &frame_b, tau, &legacy_cfg);

            // Every bin >= 4.5 kHz (`cutoff..128`) must match unwarped energy crossfade identically
            // (zero frequency smearing into intermediate bin 103!)
            for m in cutoff..128 {
                assert_abs_diff_eq!(morphed[m], legacy[m], epsilon = 1e-6);
            }
            // Meanwhile lower vowel formants (< 4.5 kHz) still glided cleanly to bin 38 at tau=0.5!
            if (tau - 0.5).abs() < 1e-9 {
                assert!(argmax_bin(&morphed[..cutoff]).abs_diff(38) <= 1);
            }
        }
    }

    #[test]
    fn exact_identity_when_disabled_and_smooth_fallback_on_unvoiced_or_silent_frames() {
        let frame_a = make_formant_frame(128, -7.5, 20.0, 3.0, 6.5);
        let frame_b = make_formant_frame(128, -7.0, 52.0, 3.5, 7.0);

        // 1. Exact bit-for-bit power match against legacy bin-wise crossfade when disabled
        let disabled_cfg = CoartConfig {
            enabled: false,
            ..CoartConfig::default()
        };
        let enabled_cfg = CoartConfig::default();
        let mut pow_disabled = vec![0.0_f64; 128];
        morph_mel_power_into(&frame_a, &frame_b, 0.37, &disabled_cfg, &mut pow_disabled);
        for m in 0..128 {
            let aa = frame_a[m].exp() as f64;
            let ab = frame_b[m].exp() as f64;
            let expected = (1.0 - 0.37) * aa * aa + 0.37 * ab * ab;
            assert_eq!(pow_disabled[m].to_bits(), expected.to_bits());
        }

        // 2. Exact endpoint identity at tau=0 and tau=1, and self-identity when frame_a == frame_b
        assert_eq!(
            morph_log_mel_frame(&frame_a, &frame_b, 0.0, &enabled_cfg),
            frame_a
        );
        assert_eq!(
            morph_log_mel_frame(&frame_a, &frame_b, 1.0, &enabled_cfg),
            frame_b
        );
        let self_mid = morph_log_mel_frame(&frame_a, &frame_a, 0.5, &enabled_cfg);
        for m in 0..128 {
            assert_abs_diff_eq!(self_mid[m], frame_a[m], epsilon = 1e-5);
        }

        // 3. Explicit unvoiced flag or silent incoming frame falls back to standard bin-wise crossfade
        let mut pow_unvoiced = vec![0.0_f64; 128];
        morph_mel_power_with_voicing_into(
            &frame_a,
            &frame_b,
            0.37,
            true,
            false,
            &enabled_cfg,
            &mut pow_unvoiced,
        );
        assert_eq!(pow_unvoiced, pow_disabled);

        let silent_frame = vec![-11.512925_f32; 128];
        let mut pow_with_silence = vec![0.0_f64; 128];
        let mut pow_with_silence_ref = vec![0.0_f64; 128];
        morph_mel_power_into(
            &frame_a,
            &silent_frame,
            0.5,
            &enabled_cfg,
            &mut pow_with_silence,
        );
        morph_mel_power_into(
            &frame_a,
            &silent_frame,
            0.5,
            &disabled_cfg,
            &mut pow_with_silence_ref,
        );
        assert_eq!(pow_with_silence, pow_with_silence_ref);

        // 4. Pure high-frequency unvoiced sibilant frame (`s`/`sh` hiss > 4.5 kHz, silent low band)
        // smoothly falls back to standard crossfade without dragging outgoing vowel formants
        let mut pure_sibilant = vec![-10.5_f32; 128];
        for slot in &mut pure_sibilant[90..122] {
            *slot = -0.5;
        }
        let sibilant_blend = morph_log_mel_frame(&frame_a, &pure_sibilant, 0.5, &enabled_cfg);
        let sibilant_legacy = morph_log_mel_frame(&frame_a, &pure_sibilant, 0.5, &disabled_cfg);
        for m in 0..128 {
            assert_abs_diff_eq!(sibilant_blend[m], sibilant_legacy[m], epsilon = 1e-5);
        }
    }

    #[test]
    fn loud_vowel_overlapping_quiet_flat_consonant_dip_preserves_low_voicing_core() {
        let cfg = CoartConfig::default();
        let legacy_cfg = CoartConfig {
            enabled: false,
            ..cfg
        };
        let voicing_core =
            sibilant_cutoff_bin(128, cfg.mel_fmin, cfg.mel_fmax, VOICING_CORE_MAX_HZ);

        // Loud outgoing vowel (strong F0/F1 peak around bin 14, ~400 Hz)
        let loud_vowel = make_formant_frame(128, -7.5, 14.0, 3.0, 7.2);
        // Quiet nasal/consonant dip (-16 dB quieter, flatter mid-high spectrum around bin 64)
        let quiet_consonant = make_formant_frame(128, -8.5, 64.0, 10.0, 4.0);

        let morphed = morph_log_mel_frame(&loud_vowel, &quiet_consonant, 0.5, &cfg);
        let legacy = morph_log_mel_frame(&loud_vowel, &quiet_consonant, 0.5, &legacy_cfg);

        let core_pow = |mel: &[f32]| -> f64 {
            mel[..voicing_core]
                .iter()
                .map(|&v| (2.0 * (v as f64)).exp())
                .sum()
        };
        let drop_db = 10.0 * (core_pow(&morphed) / core_pow(&legacy)).log10();
        assert!(
            drop_db > -1.0,
            "quiet consonant dip must not hollow out loud vowel F0/F1 voicing core (drop={drop_db:.2} dB)"
        );

        // Equal-energy loud vowel overlapping bright unvoiced mid-band burst (2.5-4.0 kHz)
        // must also protect dominant < 1.5 kHz voicing core from > 3 dB dropout.
        let mid_burst = make_formant_frame(128, -7.5, 72.0, 6.0, 7.0);
        let morphed_burst = morph_log_mel_frame(&loud_vowel, &mid_burst, 0.25, &cfg);
        let legacy_burst = morph_log_mel_frame(&loud_vowel, &mid_burst, 0.25, &legacy_cfg);
        let burst_drop_db = 10.0 * (core_pow(&morphed_burst) / core_pow(&legacy_burst)).log10();
        assert!(
            burst_drop_db > -2.5,
            "mid-band burst must not carve out dominant vowel F0/F1 core (drop={burst_drop_db:.2} dB)"
        );
    }
}
