//! AeroSep 48 kHz Dual-Mode Harmonic-Noise Vocal Separator (ONNX & Pure-Rust `.aspm`).
//!
//! Adapted from KCKT0112/AeroSep (<https://github.com/KCKT0112/AeroSep>).
//! Licensed under the MIT License (Copyright (c) 2026 AeroSep Contributors).

pub mod format;
pub mod ops;
pub mod stft;

use std::path::Path;
use std::sync::OnceLock;

use format::{AeroSepConfigMeta, AspmArchive};
use ops::{
    concat_channels_hwc, detect_avx2, gelu, DepthwiseConv2d, PointwiseConv2d, ResConvBlock2d,
    StridedDownConv4x4, TransposeUpConv4x4,
};
use stft::StftProcessor;

/// Native AeroSep sample rate (48,000 Hz).
pub const AEROSEP_SR: u32 = 48_000;
/// Native AeroSep STFT FFT size.
pub const AEROSEP_N_FFT: usize = 2048;
/// Native AeroSep STFT hop length (100 Hz frame rate at 48 kHz).
pub const AEROSEP_HOP: usize = 480;
/// Native AeroSep STFT Hann window length.
pub const AEROSEP_WIN: usize = 1920;
/// Native AeroSep active frequency bins (0..1024; bin 1024 Nyquist replicated).
pub const AEROSEP_ACTIVE_BINS: usize = 1024;

#[inline]
pub(crate) fn aero_worker_count() -> usize {
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2);
    (logical / 2).clamp(1, 4)
}

/// Parallel `chunks_mut` helper using `std::thread::scope` (zero external thread-pool dependency).
pub(crate) fn par_for_chunks_mut<T, F>(slice: &mut [T], chunk_size: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    if chunk_size == 0 || slice.is_empty() {
        return;
    }
    let n_chunks = slice.len() / chunk_size;
    let workers = aero_worker_count();
    if workers <= 1 || n_chunks < 8 {
        for (idx, chunk) in slice.chunks_exact_mut(chunk_size).enumerate() {
            f(idx, chunk);
        }
        return;
    }
    let chunks_per_worker = n_chunks.div_ceil(workers);
    let elems_per_worker = chunks_per_worker * chunk_size;
    let f_ref = &f;
    std::thread::scope(|s| {
        for (w_idx, band) in slice.chunks_mut(elems_per_worker).enumerate() {
            let start_chunk = w_idx * chunks_per_worker;
            s.spawn(move || {
                for (local_i, chunk) in band.chunks_exact_mut(chunk_size).enumerate() {
                    f_ref(start_chunk + local_i, chunk);
                }
            });
        }
    });
}

/// Parallel zipped `chunks_mut` helper for two equal-length buffers.
pub(crate) fn par_for_two_chunks_mut<T, F>(a: &mut [T], b: &mut [T], chunk_size: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T], &mut [T]) + Sync,
{
    debug_assert_eq!(a.len(), b.len());
    if chunk_size == 0 || a.is_empty() {
        return;
    }
    let n_chunks = a.len() / chunk_size;
    let workers = aero_worker_count();
    if workers <= 1 || n_chunks < 8 {
        for (idx, (ca, cb)) in a
            .chunks_exact_mut(chunk_size)
            .zip(b.chunks_exact_mut(chunk_size))
            .enumerate()
        {
            f(idx, ca, cb);
        }
        return;
    }
    let chunks_per_worker = n_chunks.div_ceil(workers);
    let elems_per_worker = chunks_per_worker * chunk_size;
    let f_ref = &f;
    std::thread::scope(|s| {
        for (w_idx, (ba, bb)) in a
            .chunks_mut(elems_per_worker)
            .zip(b.chunks_mut(elems_per_worker))
            .enumerate()
        {
            let start_chunk = w_idx * chunks_per_worker;
            s.spawn(move || {
                for (local_i, (ca, cb)) in ba
                    .chunks_exact_mut(chunk_size)
                    .zip(bb.chunks_exact_mut(chunk_size))
                    .enumerate()
                {
                    f_ref(start_chunk + local_i, ca, cb);
                }
            });
        }
    });
}

#[inline]
fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

struct PolyphaseTable {
    up: usize,
    down: usize,
    k_min: isize,
    n_taps: usize,
    table: Vec<f32>,
}

impl PolyphaseTable {
    fn build(src_sr: u32, dst_sr: u32) -> Self {
        let ratio = (dst_sr as f64) / (src_sr as f64);
        let cutoff = ratio.min(1.0) * 0.94;
        let half_zeros = 24usize;
        let radius = (half_zeros as f64) / cutoff;
        let g = gcd_u32(src_sr, dst_sr);
        let up = (dst_sr / g) as usize;
        let down = (src_sr / g) as usize;
        let k_min = (-radius).floor() as isize;
        let k_max = (1.0 + radius).ceil() as isize;
        let n_taps = (k_max - k_min + 1) as usize;
        let mut table = vec![0.0f32; up * n_taps];
        for p in 0..up {
            let frac = (p as f64) / (up as f64);
            let mut w_sum = 0.0f64;
            let row = &mut table[p * n_taps..(p + 1) * n_taps];
            for (ti, dk) in (k_min..=k_max).enumerate() {
                let dist = frac - (dk as f64);
                let ad = dist.abs();
                if ad >= radius {
                    continue;
                }
                let x = dist * cutoff;
                let sinc = if x.abs() < 1.0e-9 {
                    1.0
                } else {
                    let px = std::f64::consts::PI * x;
                    px.sin() / px
                };
                let u = 0.5 * (1.0 + dist / radius);
                let p2 = 2.0 * std::f64::consts::PI * u;
                let win = 0.3635819 - 0.4891775 * p2.cos() + 0.1365995 * (2.0 * p2).cos()
                    - 0.0106411 * (3.0 * p2).cos();
                let w = sinc * win * cutoff;
                row[ti] = w as f32;
                w_sum += w;
            }
            if w_sum.abs() > 1.0e-12 {
                let inv = (1.0 / w_sum) as f32;
                for v in row.iter_mut() {
                    *v *= inv;
                }
            }
        }
        Self {
            up,
            down,
            k_min,
            n_taps,
            table,
        }
    }

    fn apply(&self, input: &[f32], out_len: usize) -> Vec<f32> {
        let in_len = input.len() as isize;
        let in_len_usize = input.len();
        let mut out = vec![0.0f32; out_len];
        let compute_poly = |i: usize| -> f32 {
            let num = (i as u64) * (self.down as u64);
            let q = (num / (self.up as u64)) as isize;
            let p = (num % (self.up as u64)) as usize;
            let row = &self.table[p * self.n_taps..(p + 1) * self.n_taps];
            let base = q + self.k_min;
            let mut sum = 0.0f32;
            if base >= 0 && (base as usize) + self.n_taps <= in_len_usize {
                let src = &input[base as usize..(base as usize) + self.n_taps];
                for (&s, &w) in src.iter().zip(row.iter()) {
                    let sv = if s.is_finite() { s } else { 0.0 };
                    sum += sv * w;
                }
            } else {
                for (ti, &w) in row.iter().enumerate() {
                    let idx = (base + ti as isize).clamp(0, in_len - 1) as usize;
                    let sv = input[idx];
                    sum += if sv.is_finite() { sv } else { 0.0 } * w;
                }
            }
            sum
        };

        let workers = aero_worker_count();
        if workers <= 1 || out_len < 16_384 {
            for (i, dst) in out.iter_mut().enumerate() {
                *dst = compute_poly(i);
            }
        } else {
            let chunk_len = out_len.div_ceil(workers);
            std::thread::scope(|s| {
                for (w_idx, slice) in out.chunks_mut(chunk_len).enumerate() {
                    let start = w_idx * chunk_len;
                    s.spawn(move || {
                        for (j, dst) in slice.iter_mut().enumerate() {
                            *dst = compute_poly(start + j);
                        }
                    });
                }
            });
        }
        out
    }
}

static POLY_44100_TO_48000: OnceLock<PolyphaseTable> = OnceLock::new();
static POLY_48000_TO_44100: OnceLock<PolyphaseTable> = OnceLock::new();

/// High-precision Blackman-Nuttall windowed-sinc mono resampler (>90 dB stopband attenuation).
///
/// Uses an exact rational polyphase FIR table whenever `dst_sr / gcd(src_sr, dst_sr) <= 512`
/// (with `OnceLock`-cached tables for `44,100 <-> 48,000`), eliminating per-sample trig calls.
pub fn resample_sinc_mono(
    input: &[f32],
    src_sr: u32,
    dst_sr: u32,
    exact_out_len: Option<usize>,
) -> Vec<f32> {
    if src_sr == dst_sr || input.is_empty() {
        let mut v: Vec<f32> = input
            .iter()
            .map(|&x| if x.is_finite() { x } else { 0.0 })
            .collect();
        if let Some(target) = exact_out_len {
            v.resize(target, 0.0);
        }
        return v;
    }
    let ratio = (dst_sr as f64) / (src_sr as f64);
    let out_len = exact_out_len.unwrap_or_else(|| ((input.len() as f64) * ratio).round() as usize);
    if out_len == 0 {
        return Vec::new();
    }

    if src_sr == 44_100 && dst_sr == 48_000 {
        let tbl = POLY_44100_TO_48000.get_or_init(|| PolyphaseTable::build(44_100, 48_000));
        return tbl.apply(input, out_len);
    }
    if src_sr == 48_000 && dst_sr == 44_100 {
        let tbl = POLY_48000_TO_44100.get_or_init(|| PolyphaseTable::build(48_000, 44_100));
        return tbl.apply(input, out_len);
    }

    let g = gcd_u32(src_sr, dst_sr);
    let up = (dst_sr / g) as usize;
    if up <= 512 {
        let tbl = PolyphaseTable::build(src_sr, dst_sr);
        return tbl.apply(input, out_len);
    }

    let cutoff = ratio.min(1.0) * 0.94;
    let half_zeros = 24usize;
    let radius = (half_zeros as f64) / cutoff;
    let in_len = input.len() as isize;
    let mut out = vec![0.0f32; out_len];

    let block = 4096usize;
    let compute_sample = |i: usize| -> f32 {
        let center = (i as f64) / ratio;
        let left = (center - radius).floor() as isize;
        let right = (center + radius).ceil() as isize;
        let mut sum = 0.0f64;
        let mut w_sum = 0.0f64;
        for k in left..=right {
            let dist = center - (k as f64);
            let ad = dist.abs();
            if ad >= radius {
                continue;
            }
            let x = dist * cutoff;
            let sinc = if x.abs() < 1.0e-9 {
                1.0
            } else {
                let px = std::f64::consts::PI * x;
                px.sin() / px
            };
            let u = 0.5 * (1.0 + dist / radius);
            let p2 = 2.0 * std::f64::consts::PI * u;
            let win = 0.3635819 - 0.4891775 * p2.cos() + 0.1365995 * (2.0 * p2).cos()
                - 0.0106411 * (3.0 * p2).cos();
            let w = sinc * win * cutoff;
            let idx = k.clamp(0, in_len - 1) as usize;
            sum += (input[idx] as f64) * w;
            w_sum += w;
        }
        if w_sum.abs() > 1.0e-12 {
            (sum / w_sum) as f32
        } else {
            0.0
        }
    };

    let workers = aero_worker_count();
    if workers <= 1 || out_len < block * 2 {
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = compute_sample(i);
        }
    } else {
        let chunk_len = out_len.div_ceil(workers);
        std::thread::scope(|s| {
            for (w_idx, slice) in out.chunks_mut(chunk_len).enumerate() {
                let start = w_idx * chunk_len;
                s.spawn(move || {
                    for (j, dst) in slice.iter_mut().enumerate() {
                        *dst = compute_sample(start + j);
                    }
                });
            }
        });
    }
    out
}

/// Chunked overlap-add separation options for Pure-Rust `.aspm` inference.
#[derive(Debug, Clone)]
pub struct SeparationOptions {
    pub f0_hop_size: usize,
    pub chunk_samples: usize,
    pub overlap_samples: usize,
}

impl Default for SeparationOptions {
    fn default() -> Self {
        Self {
            f0_hop_size: 240,
            chunk_samples: 48_000 * 4,
            overlap_samples: 48_000 / 4,
        }
    }
}

/// Pure-Rust AeroSep `.aspm` (`FP16` / `Q8_0`) inference engine (zero ONNX Runtime dependency).
pub struct AspmSeparator {
    pub cfg: AeroSepConfigMeta,
    pub quant: String,
    stft: StftProcessor,
    bin_freqs: Vec<f32>,

    in_conv: PointwiseConv2d,
    enc1: Vec<ResConvBlock2d>,
    d1_conv: StridedDownConv4x4,
    enc2: Vec<ResConvBlock2d>,
    d2_conv: StridedDownConv4x4,
    mid: Vec<ResConvBlock2d>,
    up2: TransposeUpConv4x4,
    dec2_conv: PointwiseConv2d,
    dec2: Vec<ResConvBlock2d>,
    up1: TransposeUpConv4x4,
    dec1_conv: PointwiseConv2d,
    dec1: Vec<ResConvBlock2d>,

    sub_proj: PointwiseConv2d,
    sub_blk: ResConvBlock2d,
    sub_to_fine: PointwiseConv2d,

    fine_dw: DepthwiseConv2d,
    fine_pw1: PointwiseConv2d,
    fine_out: PointwiseConv2d,
}

impl AspmSeparator {
    pub fn load(path: &Path) -> Result<Self, String> {
        let arch = AspmArchive::load(path)?;
        let cfg = arch.header.model_config.clone();
        if cfg.sample_rate == 0 {
            return Err("ASPM model_config.sample_rate must be > 0".to_string());
        }
        if cfg.n_fft < 16 || cfg.n_fft % 2 != 0 {
            return Err(format!("ASPM invalid n_fft: {}", cfg.n_fft));
        }
        if cfg.hop_length == 0 || cfg.win_length == 0 || cfg.win_length > cfg.n_fft {
            return Err(format!(
                "ASPM invalid hop/win: hop={}, win={}, n_fft={}",
                cfg.hop_length, cfg.win_length, cfg.n_fft
            ));
        }
        if cfg.fold_factor == 0 || cfg.base_channels == 0 || cfg.fine_channels <= 6 {
            return Err(format!(
                "ASPM invalid channel config: fold={}, base_ch={}, fine_ch={}",
                cfg.fold_factor, cfg.base_channels, cfg.fine_channels
            ));
        }
        let fold4 = cfg
            .fold_factor
            .checked_mul(4)
            .ok_or_else(|| "ASPM fold_factor overflow".to_string())?;
        if cfg.active_bins == 0 || cfg.active_bins > cfg.n_fft / 2 || cfg.active_bins % fold4 != 0 {
            return Err(format!(
                "ASPM active_bins ({}) must be in 1..={} and divisible by 4 * fold_factor ({})",
                cfg.active_bins,
                cfg.n_fft / 2,
                cfg.fold_factor
            ));
        }
        let avx = detect_avx2();
        let stft = StftProcessor::new(cfg.n_fft, cfg.hop_length, cfg.win_length);
        let df = (cfg.sample_rate as f32) / (cfg.n_fft as f32);
        let bin_freqs: Vec<f32> = (0..cfg.active_bins).map(|k| (k as f32) * df).collect();

        let in_conv = PointwiseConv2d::from_archive(&arch, "in_conv", avx)?;
        let expected_in_ch = 6 * cfg.fold_factor;
        if in_conv.in_ch != expected_in_ch || in_conv.out_ch != cfg.base_channels {
            return Err(format!(
                "ASPM in_conv shape mismatch: got ({} -> {}), expected ({} -> {})",
                in_conv.in_ch, in_conv.out_ch, expected_in_ch, cfg.base_channels
            ));
        }
        let enc1 = vec![
            ResConvBlock2d::from_archive(&arch, "enc1.0", 1, avx)?,
            ResConvBlock2d::from_archive(&arch, "enc1.1", 2, avx)?,
        ];
        let d1_conv = StridedDownConv4x4::from_archive(&arch, "d1_conv", avx)?;
        let enc2 = vec![
            ResConvBlock2d::from_archive(&arch, "enc2.0", 1, avx)?,
            ResConvBlock2d::from_archive(&arch, "enc2.1", 2, avx)?,
            ResConvBlock2d::from_archive(&arch, "enc2.2", 4, avx)?,
        ];
        let d2_conv = StridedDownConv4x4::from_archive(&arch, "d2_conv", avx)?;
        let mid = vec![
            ResConvBlock2d::from_archive(&arch, "mid.0", 1, avx)?,
            ResConvBlock2d::from_archive(&arch, "mid.1", 2, avx)?,
            ResConvBlock2d::from_archive(&arch, "mid.2", 4, avx)?,
            ResConvBlock2d::from_archive(&arch, "mid.3", 8, avx)?,
        ];
        let up2 = TransposeUpConv4x4::from_archive(&arch, "up2", avx)?;
        let dec2_conv = PointwiseConv2d::from_archive(&arch, "dec2_conv", avx)?;
        let dec2 = vec![
            ResConvBlock2d::from_archive(&arch, "dec2.0", 1, avx)?,
            ResConvBlock2d::from_archive(&arch, "dec2.1", 2, avx)?,
        ];
        let up1 = TransposeUpConv4x4::from_archive(&arch, "up1", avx)?;
        let dec1_conv = PointwiseConv2d::from_archive(&arch, "dec1_conv", avx)?;
        let dec1 = vec![
            ResConvBlock2d::from_archive(&arch, "dec1.0", 1, avx)?,
            ResConvBlock2d::from_archive(&arch, "dec1.1", 1, avx)?,
        ];

        let sub_proj = PointwiseConv2d::from_archive(&arch, "sub_proj", avx)?;
        let sub_blk = ResConvBlock2d::from_archive(&arch, "sub_blk", 1, avx)?;
        let sub_to_fine = PointwiseConv2d::from_archive(&arch, "sub_to_fine", avx)?;

        let fine_dw = DepthwiseConv2d::from_archive(&arch, "fine_dw", 1, avx)?;
        let fine_pw1 = PointwiseConv2d::from_archive(&arch, "fine_pw1", avx)?;
        let fine_out = PointwiseConv2d::from_archive(&arch, "fine_out", avx)?;

        let expected_unfold_ch = (cfg.fine_channels - 6) * cfg.fold_factor;
        if sub_to_fine.out_ch != expected_unfold_ch
            || fine_dw.channels != cfg.fine_channels
            || fine_pw1.in_ch != cfg.fine_channels
            || fine_pw1.out_ch != cfg.fine_channels
            || fine_out.in_ch != cfg.fine_channels
            || fine_out.out_ch != 2
        {
            return Err(
                "ASPM fine refiner channel dimensions do not match model_config".to_string(),
            );
        }

        Ok(Self {
            quant: arch.header.quant.clone(),
            cfg,
            stft,
            bin_freqs,
            in_conv,
            enc1,
            d1_conv,
            enc2,
            d2_conv,
            mid,
            up2,
            dec2_conv,
            dec2,
            up1,
            dec1_conv,
            dec1,
            sub_proj,
            sub_blk,
            sub_to_fine,
            fine_dw,
            fine_pw1,
            fine_out,
        })
    }

    fn separate_chunk(&self, wav_48k: &[f32], f0_100hz: Option<&[f32]>) -> Vec<f32> {
        let n_len = wav_48k.len();
        if n_len == 0 {
            return Vec::new();
        }
        let (t_f, spec_re, spec_im) = self.stft.stft(wav_48k);
        let rem = (4 - (t_f % 4)) % 4;
        let t4 = t_f + rem;
        let f_bins = self.cfg.active_bins;
        let fold = self.cfg.fold_factor;
        let f_sub = f_bins / fold;
        let n_bins_full = self.stft.n_bins;

        let mut f0_vec = vec![0.0f32; t4];
        if let Some(f0_s) = f0_100hz {
            let n_copy = f0_s.len().min(t4);
            f0_vec[..n_copy].copy_from_slice(&f0_s[..n_copy]);
        }
        let has_f0 = f0_100hz.is_some();

        let mut x_full = vec![0.0f32; f_bins * t4 * 6];
        par_for_chunks_mut(&mut x_full, t4 * 6, |f, dst_f| {
            let freq = self.bin_freqs[f];
            let sp_off = f * t_f;
            for t in 0..t4 {
                let (re, im) = if t < t_f {
                    let sr = spec_re[sp_off + t];
                    let si = spec_im[sp_off + t];
                    (
                        if sr.is_finite() { sr } else { 0.0 },
                        if si.is_finite() { si } else { 0.0 },
                    )
                } else {
                    (0.0, 0.0)
                };
                let mag = (re * re + im * im + 1.0e-12).sqrt();
                let inv_m = mag.max(1.0e-7).powf(-0.7);
                let c_re = re * inv_m;
                let c_im = im * inv_m;
                let log_m = 0.2 * (mag + 1.0e-5).ln();

                let (comb_c, comb_s, v_map) = if has_f0 && f0_vec[t] >= 40.0 {
                    let phase = 2.0 * std::f32::consts::PI * freq / f0_vec[t];
                    (phase.cos(), phase.sin(), 1.0)
                } else {
                    (0.0, 0.0, 0.0)
                };

                let d = &mut dst_f[t * 6..(t + 1) * 6];
                d[0] = c_re;
                d[1] = c_im;
                d[2] = log_m;
                d[3] = comb_c;
                d[4] = comb_s;
                d[5] = v_map;
            }
        });

        let in_ch = 6 * fold;
        let mut x_fold = vec![0.0f32; f_sub * t4 * in_ch];
        par_for_chunks_mut(&mut x_fold, t4 * in_ch, |fs, dst_sub| {
            for fb in 0..fold {
                let f = fs * fold + fb;
                let src_row = &x_full[f * t4 * 6..(f + 1) * t4 * 6];
                for t in 0..t4 {
                    let s = &src_row[t * 6..(t + 1) * 6];
                    let d = &mut dst_sub[t * in_ch..(t + 1) * in_ch];
                    for feat in 0..6 {
                        d[feat * fold + fb] = s[feat];
                    }
                }
            }
        });

        let c1 = self.cfg.base_channels;
        let c2 = c1 * 2;
        let mut s1 = self.in_conv.forward(&x_fold, f_sub, t4, true);
        for blk in &self.enc1 {
            s1 = blk.forward(&s1, f_sub, t4);
        }

        let (f2, t2, mut s2) = self.d1_conv.forward(&s1, f_sub, t4, true);
        for blk in &self.enc2 {
            s2 = blk.forward(&s2, f2, t2);
        }

        let (f3, t3, mut h) = self.d2_conv.forward(&s2, f2, t2, true);
        for blk in &self.mid {
            h = blk.forward(&h, f3, t3);
        }

        let (uf2, ut2, up_h2) = self.up2.forward(&h, f3, t3);
        debug_assert_eq!((uf2, ut2), (f2, t2));
        let cat2 = concat_channels_hwc(&up_h2, c2, &s2, c2, f2, t2);
        let mut h2 = self.dec2_conv.forward(&cat2, f2, t2, true);
        for blk in &self.dec2 {
            h2 = blk.forward(&h2, f2, t2);
        }

        let (uf1, ut1, up_h1) = self.up1.forward(&h2, f2, t2);
        debug_assert_eq!((uf1, ut1), (f_sub, t4));
        let cat1 = concat_channels_hwc(&up_h1, c1, &s1, c1, f_sub, t4);
        let mut h1 = self.dec1_conv.forward(&cat1, f_sub, t4, true);
        for blk in &self.dec1 {
            h1 = blk.forward(&h1, f_sub, t4);
        }

        let sub_cat = concat_channels_hwc(&h1, c1, &x_fold, in_ch, f_sub, t4);
        let h_sub = self.sub_proj.forward(&sub_cat, f_sub, t4, true);
        let h_sub = self.sub_blk.forward(&h_sub, f_sub, t4);
        let u_fold = self.sub_to_fine.forward(&h_sub, f_sub, t4, false);

        let cf = self.cfg.fine_channels;
        let c_unfold = cf - 6;
        let uf_ch = c_unfold * fold;
        let mut f_in = vec![0.0f32; f_bins * t4 * cf];
        par_for_chunks_mut(&mut f_in, fold * t4 * cf, |fs, dst_sub_fine| {
            let uf_row = &u_fold[fs * t4 * uf_ch..(fs + 1) * t4 * uf_ch];
            for fb in 0..fold {
                let f = fs * fold + fb;
                let xf_row = &x_full[f * t4 * 6..(f + 1) * t4 * 6];
                let dst_f = &mut dst_sub_fine[fb * t4 * cf..(fb + 1) * t4 * cf];
                for t in 0..t4 {
                    let d = &mut dst_f[t * cf..(t + 1) * cf];
                    let u_t = &uf_row[t * uf_ch..(t + 1) * uf_ch];
                    for cu in 0..c_unfold {
                        d[cu] = u_t[cu * fold + fb];
                    }
                    d[c_unfold..cf].copy_from_slice(&xf_row[t * 6..(t + 1) * 6]);
                }
            }
        });

        let fd = self.fine_dw.forward(&f_in, f_bins, t4, true);
        let mut f_hid = self.fine_pw1.forward(&fd, f_bins, t4, false);
        par_for_chunks_mut(&mut f_hid, t4 * cf, |f, yh| {
            let x0 = &f_in[f * t4 * cf..(f + 1) * t4 * cf];
            for (y, &xv) in yh.iter_mut().zip(x0.iter()) {
                *y = gelu(*y + xv);
            }
        });
        let raw = self.fine_out.forward(&f_hid, f_bins, t4, false);

        let mut sh_re = vec![0.0f32; n_bins_full * t_f];
        let mut sh_im = vec![0.0f32; n_bins_full * t_f];
        par_for_two_chunks_mut(
            &mut sh_re[..f_bins * t_f],
            &mut sh_im[..f_bins * t_f],
            t_f,
            |f, dst_re, dst_im| {
                let r_row = &raw[f * t4 * 2..(f + 1) * t4 * 2];
                let sp_off = f * t_f;
                for t in 0..t_f {
                    let mr_raw = r_row[t * 2];
                    let mi_raw = r_row[t * 2 + 1];
                    let (mr, mi) = if mr_raw.is_finite() && mi_raw.is_finite() {
                        let m_mag = (mr_raw * mr_raw + mi_raw * mi_raw + 1.0e-12).sqrt();
                        let scale = m_mag.tanh() / (m_mag + 1.0e-8);
                        (mr_raw * scale, mi_raw * scale)
                    } else {
                        (0.0, 0.0)
                    };
                    let sr = spec_re[sp_off + t];
                    let si = spec_im[sp_off + t];
                    dst_re[t] = sr * mr - si * mi;
                    dst_im[t] = sr * mi + si * mr;
                }
            },
        );
        if f_bins == self.cfg.n_fft / 2 {
            let last_f = f_bins - 1;
            let r_row = &raw[last_f * t4 * 2..(last_f + 1) * t4 * 2];
            let nyq_off = f_bins * t_f;
            for t in 0..t_f {
                let mr_raw = r_row[t * 2];
                let mi_raw = r_row[t * 2 + 1];
                let m_mag = (mr_raw * mr_raw + mi_raw * mi_raw + 1.0e-12).sqrt();
                let mr = mr_raw * (m_mag.tanh() / (m_mag + 1.0e-8));
                sh_re[nyq_off + t] = spec_re[nyq_off + t] * mr;
                sh_im[nyq_off + t] = 0.0;
            }
        }

        self.stft.istft(&sh_re, &sh_im, t_f, n_len)
    }

    /// Separate a `48,000 Hz` mono waveform into harmonic waveform (chunked overlap-add for bounded L3).
    pub fn separate_harmonic_48k(&self, wav_48k: &[f32], opts: &SeparationOptions) -> Vec<f32> {
        let total = wav_48k.len();
        if total == 0 {
            return Vec::new();
        }
        let chunk = opts.chunk_samples.max(self.cfg.n_fft * 4);
        let overlap = opts.overlap_samples.min(chunk / 2);

        if total <= chunk {
            return self.separate_chunk(wav_48k, None);
        }

        let step = chunk - overlap;
        let mut acc = vec![0.0f32; total];
        let mut weight = vec![0.0f32; total];
        let mut pos = 0usize;
        while pos < total {
            let end = (pos + chunk).min(total);
            let pred = self.separate_chunk(&wav_48k[pos..end], None);
            let seg_len = pred.len();
            for i in 0..seg_len {
                let mut w = 1.0f32;
                if pos > 0 && overlap > 0 && i < overlap && seg_len >= overlap {
                    w = (i as f32) / ((overlap - 1).max(1) as f32);
                }
                if end < total && overlap > 0 && i + overlap >= seg_len && seg_len >= overlap {
                    let rem_i = i + overlap - seg_len;
                    let wf = 1.0 - (rem_i as f32) / ((overlap - 1).max(1) as f32);
                    w = w.min(wf);
                }
                acc[pos + i] += pred[i] * w;
                weight[pos + i] += w;
            }
            if end == total {
                break;
            }
            pos += step;
        }
        for (a, &w) in acc.iter_mut().zip(weight.iter()) {
            if w > 1.0e-8 {
                *a /= w;
            }
        }
        acc
    }

    /// Separate an arbitrary-sample-rate mono waveform into exact-conserved `(harmonic, noise)`.
    pub fn separate_at_sr(&self, wave: &[f32], sample_rate: u32) -> (Vec<f32>, Vec<f32>) {
        if wave.is_empty() {
            return (Vec::new(), Vec::new());
        }
        let target_sr = self.cfg.sample_rate;
        let opts = SeparationOptions::default();
        let harmonic = if sample_rate == target_sr {
            self.separate_harmonic_48k(wave, &opts)
        } else {
            let wav_48k = resample_sinc_mono(wave, sample_rate, target_sr, None);
            let harm_48k = self.separate_harmonic_48k(&wav_48k, &opts);
            resample_sinc_mono(&harm_48k, target_sr, sample_rate, Some(wave.len()))
        };
        let noise: Vec<f32> = wave
            .iter()
            .zip(harmonic.iter())
            .map(|(&x, &h)| x - h)
            .collect();
        (harmonic, noise)
    }
}
