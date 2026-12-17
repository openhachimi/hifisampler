//! Growl (`HG` flag) DSP effect — clean-room port of `util/growl.py`.

use crate::sos::{cached_butter_sos, sosfilt, ButterBand};

const MAX_VIBRATO_CENTS: f64 = 100.0;
const HP_CUTOFF_HZ: f64 = 20.0;
const MIN_NYQ_FRAC: f64 = 0.01;

/// Default growl square LFO modulation frequency in Hz (`80.0`).
pub const DEFAULT_GROWL_FREQ_HZ: f64 = 80.0;

/// Default growl highpass crossover frequency in Hz (`400.0`).
pub const DEFAULT_GROWL_CUTOFF_HZ: f64 = 400.0;

#[inline]
fn round_6(val: f64) -> f64 {
    (val * 1_000_000.0).round() / 1_000_000.0
}

fn highpass_split(audio: &[f32], sr: u32, cutoff: f64) -> (Vec<f32>, Vec<f32>) {
    let nyq = sr as f64 / 2.0;
    let norm = round_6((cutoff / nyq).clamp(MIN_NYQ_FRAC, 0.99));
    let sos = cached_butter_sos(4, norm, ButterBand::Highpass);

    let audio_f64: Vec<f64> = audio.iter().map(|&v| v as f64).collect();
    let filtered = sosfilt(&sos, &audio_f64, None);

    let mut high = Vec::with_capacity(audio.len());
    let mut complement = Vec::with_capacity(audio.len());
    for (&x, &h) in audio.iter().zip(filtered.iter()) {
        let hf = h as f32;
        high.push(hf);
        complement.push(x - hf);
    }
    (high, complement)
}

#[inline]
fn rms_f64(x: &[f32]) -> f64 {
    let n = x.len();
    if n == 0 {
        return 0.0;
    }
    let mut acc = 0.0_f64;
    for &v in x {
        let vf = v as f64;
        acc += vf * vf;
    }
    (acc / (n as f64)).sqrt()
}

fn square_lfo(num_samples: usize, sr: u32, freq: f64) -> Vec<f32> {
    let step = (2.0 * freq / sr as f64) as f32;
    let mut lfo = Vec::with_capacity(num_samples);
    for n in 0..num_samples {
        let half_cycles = ((n as f32) * step) as i32;
        let bit = half_cycles & 1;
        lfo.push(1.0_f32 - 2.0_f32 * (bit as f32));
    }
    lfo
}

fn apply_pitch_modulation(band: &[f32], sr: u32, lfo: &[f32], strength: f64) -> Vec<f32> {
    let n_samples = band.len();
    if n_samples == 0 {
        return Vec::new();
    }

    let exp_arg = strength * MAX_VIBRATO_CENTS / 1200.0;
    let r_pos = exp_arg.exp2();
    let r_neg = (-exp_arg).exp2();
    let half_diff = 0.5 * (r_pos - r_neg);

    let lfo0 = lfo[0] as f64;
    let sum_lfo: f64 = lfo.iter().map(|&v| v as f64).sum();
    let mean_lfo = sum_lfo / (n_samples as f64);

    let mut drift = Vec::with_capacity(n_samples);
    let mut cumsum = 0.0_f64;
    for (n, &lv) in lfo.iter().enumerate() {
        cumsum += lv as f64;
        let mut d = cumsum - lfo0;
        if mean_lfo != 0.0 {
            d -= (n as f64) * mean_lfo;
        }
        drift.push(d * half_diff);
    }

    if n_samples > 100 {
        let hp_norm = round_6((HP_CUTOFF_HZ / (sr as f64 / 2.0)).clamp(1e-6, 0.99));
        let sos2 = cached_butter_sos(2, hp_norm, ButterBand::Highpass);
        drift = sosfilt(&sos2, &drift, None);
    }

    let max_idx = (n_samples - 1) as f64;
    let mut modulated = Vec::with_capacity(n_samples);
    for (n, &d) in drift.iter().enumerate() {
        let idx = (n as f64 + d).clamp(0.0, max_idx);
        let i0 = idx as usize;
        let frac = (idx - i0 as f64) as f32;
        let i1 = (i0 + 1).min(n_samples - 1);
        let b0 = band[i0];
        let b1 = band[i1];
        modulated.push(b0 + (b1 - b0) * frac);
    }

    let rms_orig = rms_f64(band);
    let rms_new = rms_f64(&modulated);
    if rms_new > 1e-10 {
        let scale = (rms_orig / rms_new) as f32;
        for m in &mut modulated {
            *m *= scale;
        }
    }
    modulated
}

/// Applies growl pitch-vibrato modulation with full parameter control,
/// matching `util/growl.py::growl`.
///
/// - `frequency`: square LFO rate in Hz (default `80.0`)
/// - `strength`: normalized vibrato strength (`HG / 100.0`, e.g., `0.5` for `HG50`)
/// - `freq_low`: 4th-order Butterworth highpass split frequency in Hz (default `400.0`)
pub fn growl_with_params(
    audio: &[f32],
    sample_rate: u32,
    frequency: f64,
    strength: f64,
    freq_low: f64,
) -> Vec<f32> {
    if audio.is_empty()
        || sample_rate == 0
        || strength == 0.0
        || !strength.is_finite()
        || frequency <= 0.0
        || !frequency.is_finite()
    {
        return audio.to_vec();
    }

    if strength > 0.0 && strength <= 2.0 {
        let nyq = sample_rate as f64 / 2.0;
        let hp4_norm = round_6((freq_low / nyq).clamp(MIN_NYQ_FRAC, 0.99));
        let hp2_norm = round_6((HP_CUTOFF_HZ / nyq).clamp(1e-6, 0.99));
        let hp4_sos = cached_butter_sos(4, hp4_norm, ButterBand::Highpass);
        let hp2_sos = cached_butter_sos(2, hp2_norm, ButterBand::Highpass);
        if hp4_sos.len() == 2 && hp2_sos.len() == 1 {
            if let Some(out) = hifi_ivaldi::try_growl_wave_mod(
                audio,
                sample_rate,
                frequency,
                strength,
                &[hp4_sos[0], hp4_sos[1]],
                &hp2_sos[0],
            ) {
                return out;
            }
        }
    }

    let (band, mut complement) = highpass_split(audio, sample_rate, freq_low);
    let lfo = square_lfo(audio.len(), sample_rate, frequency);
    let modulated = apply_pitch_modulation(&band, sample_rate, &lfo, strength);

    for (c, &m) in complement.iter_mut().zip(modulated.iter()) {
        *c += m;
    }
    complement
}

/// Applies growl effect with default `80.0` Hz LFO and `400.0` Hz crossover split.
///
/// `strength` matches `util/growl.py`'s normalized parameter (`0.0..=1.0`, e.g. `hg as f64 / 100.0`).
pub fn growl(audio: &[f32], sample_rate: u32, strength: f64) -> Vec<f32> {
    growl_with_params(
        audio,
        sample_rate,
        DEFAULT_GROWL_FREQ_HZ,
        strength,
        DEFAULT_GROWL_CUTOFF_HZ,
    )
}

/// Applies UTAU `HG`-flag growl (`hg` clamped to `0..=100`, mapped to `strength = hg / 100.0`).
///
/// Matches `backend/resampler.py` lines 608-613. Returns `audio.to_vec()` untouched if `hg <= 0`.
pub fn apply_hg_growl(audio: &[f32], sample_rate: u32, hg: i32) -> Vec<f32> {
    if hg <= 0 || audio.is_empty() {
        return audio.to_vec();
    }
    let hg_clamped = hg.clamp(0, 100) as f64;
    growl(audio, sample_rate, hg_clamped / 100.0)
}

/// Applies continuous phrase-wide `HG` growl with a single uninterrupted 80 Hz square LFO phase
/// and sample-varying `strength_curve` (`0.0..=1.0`, i.e. `sum w_k * hg_k / 100.0`).
///
/// Eliminates span-boundary IIR cold-start transients and `1.4..2.8 kHz` comb-filtering flanging
/// that would occur when mixing overlapping notes with restarted LFO phases.
pub fn apply_hg_growl_curve(audio: &[f32], sample_rate: u32, strength_curve: &[f32]) -> Vec<f32> {
    let n_samples = audio.len();
    if n_samples == 0
        || sample_rate == 0
        || strength_curve.len() < n_samples
        || !strength_curve[..n_samples].iter().any(|&s| s > 1e-4)
    {
        return audio.to_vec();
    }

    let (band, mut complement) = highpass_split(audio, sample_rate, DEFAULT_GROWL_CUTOFF_HZ);
    let lfo = square_lfo(n_samples, sample_rate, DEFAULT_GROWL_FREQ_HZ);

    // Full-scale unit drift (for strength = 1.0), scaled locally by smooth half_diff(strength[n])
    let lfo0 = lfo[0] as f64;
    let sum_lfo: f64 = lfo.iter().map(|&v| v as f64).sum();
    let mean_lfo = sum_lfo / (n_samples as f64);

    let mut unit_drift = Vec::with_capacity(n_samples);
    let mut cumsum = 0.0_f64;
    for (n, &lv) in lfo.iter().enumerate() {
        cumsum += lv as f64;
        let mut d = cumsum - lfo0;
        if mean_lfo != 0.0 {
            d -= (n as f64) * mean_lfo;
        }
        unit_drift.push(d);
    }
    if n_samples > 100 {
        let hp_norm = round_6((HP_CUTOFF_HZ / (sample_rate as f64 / 2.0)).clamp(1e-4, 0.99));
        let sos2 = cached_butter_sos(2, hp_norm, ButterBand::Highpass);
        unit_drift = sosfilt(&sos2, &unit_drift, None);
    }

    let max_idx = (n_samples - 1) as f64;
    let mut active_orig_sq = 0.0_f64;
    let mut active_mod_sq = 0.0_f64;
    let mut modulated = Vec::with_capacity(n_samples);

    for (n, &ud) in unit_drift.iter().enumerate() {
        let s = (strength_curve[n] as f64).clamp(0.0, 1.0);
        if s <= 1e-5 {
            modulated.push(band[n]);
            continue;
        }
        let exp_arg = s * MAX_VIBRATO_CENTS / 1200.0;
        let half_diff = 0.5 * (exp_arg.exp2() - (-exp_arg).exp2());
        let d = ud * half_diff;
        let idx = (n as f64 + d).clamp(0.0, max_idx);
        let i0 = idx as usize;
        let frac = (idx - i0 as f64) as f32;
        let i1 = (i0 + 1).min(n_samples - 1);
        let m = band[i0] + (band[i1] - band[i0]) * frac;
        active_orig_sq += (band[n] as f64) * (band[n] as f64) * s;
        active_mod_sq += (m as f64) * (m as f64) * s;
        modulated.push(m);
    }

    if active_mod_sq > 1e-18 {
        let rms_comp = ((active_orig_sq / active_mod_sq).sqrt()).clamp(0.5, 2.0) as f32;
        for (n, m) in modulated.iter_mut().enumerate() {
            let w = strength_curve[n].clamp(0.0, 1.0);
            if w > 1e-5 {
                let comp = 1.0 + w * (rms_comp - 1.0);
                *m *= comp;
            }
        }
    }

    for (c, &m) in complement.iter_mut().zip(modulated.iter()) {
        *c += m;
    }
    complement
}

#[inline]
fn sample_frame_curve(curve: &[f32], pos: f64) -> f64 {
    if curve.is_empty() {
        return 0.0;
    }
    if curve.len() == 1 {
        return curve[0] as f64;
    }
    let clamped = pos.clamp(0.0, (curve.len() - 1) as f64);
    let i0 = clamped.floor() as usize;
    let i1 = (i0 + 1).min(curve.len() - 1);
    let frac = clamped - i0 as f64;
    (curve[i0] as f64) * (1.0 - frac) + (curve[i1] as f64) * frac
}

/// Applies Melos v0.3.1 ear-verified hybrid supraglottic FM roar & ventricular subharmonic growl.
///
/// Driven by `StyleAdapterSession`'s `growl_sub_ctrl` (`[3, T]` at `hop_size` frame intervals):
/// - `sub_div2_frames`: phase-locked `f0 / 2` period-doubling ventricular closure modulation
/// - `sub_div3_frames`: phase-locked `f0 / 3` high-register ventricular closure modulation
/// - `rough_am_frames`: organic ~72.5 Hz FM-fluttered supraglottic pitch-delay roar + ventricular bite
///
/// Splits at `170 Hz` so fundamentals on `A3/C4/D4+` participate in both false-cord pitch-delay
/// roar (`±125 cents` peak organic FM oscillation) and phase-locked `f0/2, f0/3` subharmonic pulse
/// shaping without harsh high-frequency vocoder static.
pub fn apply_neural_subharmonic_growl(
    audio: &[f32],
    sample_rate: u32,
    hop_size: usize,
    f0_frames_hz: &[f32],
    sub_div2_frames: &[f32],
    sub_div3_frames: &[f32],
    rough_am_frames: &[f32],
) -> Vec<f32> {
    let n_samples = audio.len();
    if n_samples == 0
        || sample_rate == 0
        || hop_size == 0
        || f0_frames_hz.is_empty()
        || (!sub_div2_frames.iter().any(|&v| v > 1e-4)
            && !sub_div3_frames.iter().any(|&v| v > 1e-4)
            && !rough_am_frames.iter().any(|&v| v > 1e-4))
    {
        return audio.to_vec();
    }

    let sr_f = sample_rate as f64;
    let hop_f = hop_size as f64;
    let two_pi = std::f64::consts::TAU;
    let six_pi = 3.0 * two_pi;

    let (band, mut complement) = highpass_split(audio, sample_rate, 170.0);

    // 1. Build organic irregular supraglottic ventricular LFO (~75 Hz FM-fluttered by 5.9 Hz & 13.7 Hz)
    //    and integrate into zero-DC pitch-modulation unit delay drift.
    let mut lfo_vec = Vec::with_capacity(n_samples);
    let mut psi_v = 0.0_f64;
    let mut lfo_sum = 0.0_f64;
    for n in 0..n_samples {
        let t_sec = (n as f64) / sr_f;
        let inst_freq =
            75.0 + 9.5 * (two_pi * 5.9 * t_sec).sin() + 5.8 * (two_pi * 13.7 * t_sec + 0.7).cos();
        psi_v += two_pi * inst_freq / sr_f;
        if psi_v >= two_pi {
            psi_v -= two_pi * (psi_v / two_pi).floor();
        }
        let lfo_val = (2.3 * (0.76 * psi_v.sin() + 0.24 * (2.0 * psi_v + 0.6).sin())).tanh();
        lfo_sum += lfo_val;
        lfo_vec.push(lfo_val);
    }
    let lfo_mean = lfo_sum / (n_samples as f64);
    let mut unit_drift = Vec::with_capacity(n_samples);
    let mut cum = 0.0_f64;
    for &lv in &lfo_vec {
        cum += lv - lfo_mean;
        unit_drift.push(cum);
    }
    if n_samples > 100 {
        let hp_norm = round_6((24.0 / (sr_f / 2.0)).clamp(1e-4, 0.99));
        let sos2 = cached_butter_sos(2, hp_norm, ButterBand::Highpass);
        unit_drift = sosfilt(&sos2, &unit_drift, None);
    }

    // 2. Compute voiced-onset / dynamic accent envelope per hop frame so false-cord bite peaks
    //    naturally on syllable attacks (~1.16x) and relaxes into raspy sustain (~0.78x) on steady tails.
    let n_frames = f0_frames_hz.len();
    let mut accent_frames = vec![0.85_f32; n_frames];
    let mut running_rms = 0.02_f64;
    let mut attack_boost = 0.0_f64;
    let mut prev_voiced = false;
    for f in 0..n_frames {
        let s0 = (f * hop_size).min(n_samples);
        let s1 = ((f + 1) * hop_size).min(n_samples);
        let f_rms = if s1 > s0 { rms_f64(&band[s0..s1]) } else { 0.0 };
        let is_voiced = f0_frames_hz[f] >= 45.0;
        if is_voiced && (!prev_voiced || f_rms > 1.32 * running_rms + 1e-4) {
            attack_boost = 0.38;
        } else {
            attack_boost *= 0.935; // ~175 ms natural decay at 11.6 ms hop
        }
        if is_voiced {
            running_rms = 0.85 * running_rms + 0.15 * f_rms;
        }
        prev_voiced = is_voiced;
        accent_frames[f] = (0.78 + attack_boost).clamp(0.78, 1.16) as f32;
    }

    // 3. Apply coupled supraglottic FM pitch-delay roar + crisp phase-locked f0/2 & f0/3 pulse shaping
    let max_idx = (n_samples - 1) as f64;
    let mut phi = 0.0_f64;
    let mut active_orig_sq = 0.0_f64;
    let mut active_mod_sq = 0.0_f64;
    let mut modulated = Vec::with_capacity(n_samples);
    let mut gate_weights = Vec::with_capacity(n_samples);

    for n in 0..n_samples {
        let frame_pos = ((n as f64) / hop_f - 0.5).max(0.0);
        let f0 = sample_frame_curve(f0_frames_hz, frame_pos);
        let accent = sample_frame_curve(&accent_frames, frame_pos);
        let g2 = (sample_frame_curve(sub_div2_frames, frame_pos) * accent).clamp(0.0, 1.15);
        let g3 = (sample_frame_curve(sub_div3_frames, frame_pos) * accent).clamp(0.0, 1.15);
        let gam = (sample_frame_curve(rough_am_frames, frame_pos) * accent).clamp(0.0, 1.15);

        if f0 >= 45.0 {
            phi += two_pi * f0 / sr_f;
            if phi >= six_pi {
                phi -= six_pi * (phi / six_pi).floor();
            }
        }

        let activity = g2.max(g3).max(gam).min(1.0);
        gate_weights.push(activity as f32);
        if activity <= 1e-5 || f0 < 45.0 {
            modulated.push(band[n]);
            continue;
        }

        let exp_arg = (gam * 92.0) / 1200.0;
        let half_diff = 0.5 * (exp_arg.exp2() - (-exp_arg).exp2());
        let idx = (n as f64 + unit_drift[n] * half_diff).clamp(0.0, max_idx);
        let i0 = idx as usize;
        let i1 = (i0 + 1).min(n_samples - 1);
        let frac = (idx - i0 as f64) as f32;
        let fm_growled = band[i0] + (band[i1] - band[i0]) * frac;

        let p2 = (1.45 * (0.5 * phi).cos()).tanh();
        let p3 = (1.45 * (phi / 3.0).cos()).tanh();
        let sub_mod = 1.0 + 0.40 * g2 * p2 + 0.26 * g3 * p3 + 0.22 * gam * lfo_vec[n];
        let m = (fm_growled as f64 * sub_mod) as f32;

        active_orig_sq += (band[n] as f64) * (band[n] as f64) * activity;
        active_mod_sq += (m as f64) * (m as f64) * activity;
        modulated.push(m);
    }

    if active_mod_sq > 1e-18 {
        let rms_comp = ((active_orig_sq / active_mod_sq).sqrt()).clamp(0.50, 1.80) as f32;
        for (m, &w) in modulated.iter_mut().zip(gate_weights.iter()) {
            if w > 1e-5 {
                *m *= 1.0 + w * (rms_comp - 1.0);
            }
        }
    }

    for (c, &m) in complement.iter_mut().zip(modulated.iter()) {
        *c += m;
    }
    complement
}
