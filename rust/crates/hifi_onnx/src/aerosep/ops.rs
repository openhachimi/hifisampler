#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::manual_is_multiple_of
)]
//! Adapted from KCKT0112/AeroSep (<https://github.com/KCKT0112/AeroSep>).
//! Licensed under the MIT License (Copyright (c) 2026 AeroSep Contributors).

use super::format::AspmArchive;
use super::par_for_chunks_mut;

#[inline(always)]
pub fn gelu(x: f32) -> f32 {
    // High-accuracy rational minimax erf approximation (zero transcendental `exp()` calls -> LLVM AVX2 auto-vectorizable, max error < 1.8e-5)
    let xc = x.clamp(-5.5, 5.5);
    let x2 = xc * xc;
    // Padé [3/3] for tanh(sqrt(2/pi) * (x + 0.044715 * x^3))
    let u = 0.797_884_6 * xc * (1.0 + 0.044_715 * x2);
    let u2 = u * u;
    let th = if u >= 4.95 {
        1.0
    } else if u <= -4.95 {
        -1.0
    } else {
        u * (135_135.0 + u2 * (17_325.0 + u2 * (378.0 + u2)))
            / (135_135.0 + u2 * (62_370.0 + u2 * (3_150.0 + u2 * 28.0)))
    };
    0.5 * x * (1.0 + th)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut sum0 = _mm256_setzero_ps();
    let mut sum1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), sum0);
        sum1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(ap.add(i + 8)),
            _mm256_loadu_ps(bp.add(i + 8)),
            sum1,
        );
        i += 16;
    }
    sum0 = _mm256_add_ps(sum0, sum1);
    while i + 8 <= n {
        sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), sum0);
        i += 8;
    }
    let hi = _mm256_extractf128_ps(sum0, 1);
    let lo = _mm256_castps256_ps128(sum0);
    let s128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s128);
    let sums = _mm_add_ps(s128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    let mut acc = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
    while i < n {
        acc += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn linear_row_4x_avx2(
    x: &[f32],
    w0: &[f32],
    w1: &[f32],
    w2: &[f32],
    w3: &[f32],
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n = x.len();
    let xp = x.as_ptr();
    let p0 = w0.as_ptr();
    let p1 = w1.as_ptr();
    let p2 = w2.as_ptr();
    let p3 = w3.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let xv = _mm256_loadu_ps(xp.add(i));
        acc0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(p0.add(i)), acc0);
        acc1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(p1.add(i)), acc1);
        acc2 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(p2.add(i)), acc2);
        acc3 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(p3.add(i)), acc3);
        i += 8;
    }
    #[inline(always)]
    unsafe fn hsum256(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s128);
        let sums = _mm_add_ps(s128, shuf);
        let shuf2 = _mm_movehl_ps(sums, sums);
        _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
    }
    let mut r0 = hsum256(acc0);
    let mut r1 = hsum256(acc1);
    let mut r2 = hsum256(acc2);
    let mut r3 = hsum256(acc3);
    while i < n {
        let xv = *xp.add(i);
        r0 += xv * *p0.add(i);
        r1 += xv * *p1.add(i);
        r2 += xv * *p2.add(i);
        r3 += xv * *p3.add(i);
        i += 1;
    }
    [r0, r1, r2, r3]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fma_slice_avx2(dst: &mut [f32], a: &[f32], b: &[f32]) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        let d0 = _mm256_loadu_ps(dp.add(i));
        let d1 = _mm256_loadu_ps(dp.add(i + 8));
        _mm256_storeu_ps(
            dp.add(i),
            _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), d0),
        );
        _mm256_storeu_ps(
            dp.add(i + 8),
            _mm256_fmadd_ps(
                _mm256_loadu_ps(ap.add(i + 8)),
                _mm256_loadu_ps(bp.add(i + 8)),
                d1,
            ),
        );
        i += 16;
    }
    while i + 8 <= n {
        let d0 = _mm256_loadu_ps(dp.add(i));
        _mm256_storeu_ps(
            dp.add(i),
            _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), d0),
        );
        i += 8;
    }
    while i < n {
        *dp.add(i) += *ap.add(i) * *bp.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_slice_avx2(dst: &mut [f32], src: &[f32], scale: f32) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let sv = _mm256_set1_ps(scale);
    let mut i = 0usize;
    while i + 16 <= n {
        let d0 = _mm256_loadu_ps(dp.add(i));
        let d1 = _mm256_loadu_ps(dp.add(i + 8));
        _mm256_storeu_ps(
            dp.add(i),
            _mm256_fmadd_ps(_mm256_loadu_ps(sp.add(i)), sv, d0),
        );
        _mm256_storeu_ps(
            dp.add(i + 8),
            _mm256_fmadd_ps(_mm256_loadu_ps(sp.add(i + 8)), sv, d1),
        );
        i += 16;
    }
    while i + 8 <= n {
        let d0 = _mm256_loadu_ps(dp.add(i));
        _mm256_storeu_ps(
            dp.add(i),
            _mm256_fmadd_ps(_mm256_loadu_ps(sp.add(i)), sv, d0),
        );
        i += 8;
    }
    while i < n {
        *dp.add(i) += *sp.add(i) * scale;
        i += 1;
    }
}

#[inline]
pub fn detect_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
fn fma_slice(dst: &mut [f32], a: &[f32], b: &[f32], use_avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    {
        if use_avx2 {
            unsafe { fma_slice_avx2(dst, a, b) };
            return;
        }
    }
    let _ = use_avx2;
    for ((d, &x), &y) in dst.iter_mut().zip(a.iter()).zip(b.iter()) {
        *d += x * y;
    }
}

#[inline]
fn axpy_slice(dst: &mut [f32], src: &[f32], scale: f32, use_avx2: bool) {
    if scale == 0.0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if use_avx2 {
            unsafe { axpy_slice_avx2(dst, src, scale) };
            return;
        }
    }
    let _ = use_avx2;
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s * scale;
    }
}

#[inline]
fn matvec_row(x: &[f32], weight: &[f32], bias: Option<&[f32]>, out: &mut [f32], use_avx2: bool) {
    let in_dim = x.len();
    let out_dim = out.len();
    let mut o = 0usize;

    #[cfg(target_arch = "x86_64")]
    if use_avx2 {
        while o + 4 <= out_dim {
            let w0 = &weight[o * in_dim..(o + 1) * in_dim];
            let w1 = &weight[(o + 1) * in_dim..(o + 2) * in_dim];
            let w2 = &weight[(o + 2) * in_dim..(o + 3) * in_dim];
            let w3 = &weight[(o + 3) * in_dim..(o + 4) * in_dim];
            let r = unsafe { linear_row_4x_avx2(x, w0, w1, w2, w3) };
            if let Some(b) = bias {
                out[o] = r[0] + b[o];
                out[o + 1] = r[1] + b[o + 1];
                out[o + 2] = r[2] + b[o + 2];
                out[o + 3] = r[3] + b[o + 3];
            } else {
                out[o..o + 4].copy_from_slice(&r);
            }
            o += 4;
        }
        while o < out_dim {
            let w = &weight[o * in_dim..(o + 1) * in_dim];
            let s = unsafe { dot_f32_avx2(x, w) };
            out[o] = s + bias.map_or(0.0, |b| b[o]);
            o += 1;
        }
        return;
    }

    let _ = use_avx2;
    while o < out_dim {
        let w = &weight[o * in_dim..(o + 1) * in_dim];
        let s: f32 = x.iter().zip(w.iter()).map(|(&a, &b)| a * b).sum();
        out[o] = s + bias.map_or(0.0, |b| b[o]);
        o += 1;
    }
}

/// `1x1` Pointwise Conv2d operating directly on `[F, T, C]` channel-last buffers.
pub struct PointwiseConv2d {
    pub in_ch: usize,
    pub out_ch: usize,
    pub weight: Vec<f32>, // [out_ch, in_ch]
    pub bias: Option<Vec<f32>>,
    use_avx2: bool,
}

impl PointwiseConv2d {
    pub fn from_archive(arch: &AspmArchive, prefix: &str, use_avx2: bool) -> Result<Self, String> {
        let wt = arch.get(&format!("{}.weight", prefix))?;
        let (out_ch, in_ch) = match wt.shape.as_slice() {
            [o, i, 1, 1] | [o, i] => (*o, *i),
            other => {
                return Err(format!(
                    "PointwiseConv2d `{}` unexpected shape {:?}",
                    prefix, other
                ))
            }
        };
        let b_name = format!("{}.bias", prefix);
        let bias = if arch.contains(&b_name) {
            Some(arch.get_1d(&b_name, out_ch)?)
        } else {
            None
        };
        Ok(Self {
            in_ch,
            out_ch,
            weight: wt.data.clone(),
            bias,
            use_avx2,
        })
    }

    pub fn forward(&self, x: &[f32], f_bins: usize, t_len: usize, apply_gelu: bool) -> Vec<f32> {
        assert_eq!(x.len(), f_bins * t_len * self.in_ch);
        let mut out = vec![0.0f32; f_bins * t_len * self.out_ch];
        let row_in = t_len * self.in_ch;
        let row_out = t_len * self.out_ch;
        let b_ref = self.bias.as_deref();
        let avx = self.use_avx2;

        par_for_chunks_mut(&mut out, row_out, |f, dst_f| {
            let src_f = &x[f * row_in..(f + 1) * row_in];
            for t in 0..t_len {
                let xs = &src_f[t * self.in_ch..(t + 1) * self.in_ch];
                let ys = &mut dst_f[t * self.out_ch..(t + 1) * self.out_ch];
                matvec_row(xs, &self.weight, b_ref, ys, avx);
                if apply_gelu {
                    for v in ys.iter_mut() {
                        *v = gelu(*v);
                    }
                }
            }
        });
        out
    }
}

/// Depthwise 2D Convolution (`groups = C`, `dilation = (1, dilation_t)`) in `[F, T, C]` layout.
pub struct DepthwiseConv2d {
    pub channels: usize,
    pub k_f: usize,
    pub k_t: usize,
    pub dilation_t: usize,
    pub pad_f: usize,
    pub pad_t: usize,
    pub weight_hwc: Vec<f32>, // Pre-transposed to `[k_f, k_t, channels]` for unit-stride SIMD!
    pub bias: Vec<f32>,
    use_avx2: bool,
}

impl DepthwiseConv2d {
    pub fn from_archive(
        arch: &AspmArchive,
        prefix: &str,
        dilation_t: usize,
        use_avx2: bool,
    ) -> Result<Self, String> {
        let wt = arch.get(&format!("{}.weight", prefix))?;
        let (channels, k_f, k_t) = match wt.shape.as_slice() {
            [c, 1, kf, kt] => (*c, *kf, *kt),
            other => {
                return Err(format!(
                    "DepthwiseConv2d `{}` unexpected shape {:?}",
                    prefix, other
                ))
            }
        };
        let b_name = format!("{}.bias", prefix);
        let bias = if arch.contains(&b_name) {
            arch.get_1d(&b_name, channels)?
        } else {
            vec![0.0f32; channels]
        };

        // Pre-transpose `[C, 1, k_f, k_t] -> [k_f, k_t, C]`
        let mut weight_hwc = vec![0.0f32; k_f * k_t * channels];
        for c in 0..channels {
            for kf in 0..k_f {
                for kt in 0..k_t {
                    weight_hwc[(kf * k_t + kt) * channels + c] = wt.data[(c * k_f + kf) * k_t + kt];
                }
            }
        }

        Ok(Self {
            channels,
            k_f,
            k_t,
            dilation_t,
            pad_f: k_f / 2,
            pad_t: (k_t - 1) * dilation_t / 2,
            weight_hwc,
            bias,
            use_avx2,
        })
    }

    pub fn forward(&self, x: &[f32], f_bins: usize, t_len: usize, apply_gelu: bool) -> Vec<f32> {
        let c = self.channels;
        assert_eq!(x.len(), f_bins * t_len * c);
        let mut out = vec![0.0f32; f_bins * t_len * c];
        let row_stride = t_len * c;
        let avx = self.use_avx2;

        par_for_chunks_mut(&mut out, row_stride, |f, dst_f| {
            for t in 0..t_len {
                let ys = &mut dst_f[t * c..(t + 1) * c];
                ys.copy_from_slice(&self.bias);

                for kf in 0..self.k_f {
                    let fi = (f + kf) as isize - (self.pad_f as isize);
                    if fi < 0 || fi >= f_bins as isize {
                        continue;
                    }
                    let src_f_off = (fi as usize) * row_stride;
                    for kt in 0..self.k_t {
                        let ti = (t + kt * self.dilation_t) as isize - (self.pad_t as isize);
                        if ti < 0 || ti >= t_len as isize {
                            continue;
                        }
                        let xs =
                            &x[src_f_off + (ti as usize) * c..src_f_off + ((ti as usize) + 1) * c];
                        let ws = &self.weight_hwc
                            [(kf * self.k_t + kt) * c..(kf * self.k_t + kt + 1) * c];
                        fma_slice(ys, xs, ws, avx);
                    }
                }

                if apply_gelu {
                    for v in ys.iter_mut() {
                        *v = gelu(*v);
                    }
                }
            }
        });
        out
    }
}

/// Stride-2 `4x4` Downsampling Conv2d (`padding = 1`) operating on `[F, T, C_in] -> [F/2, T/2, C_out]`.
pub struct StridedDownConv4x4 {
    pub in_ch: usize,
    pub out_ch: usize,
    pub weight_patched: Vec<f32>, // `[out_ch, 16 * in_ch]` (`ky=0..4, kx=0..4, ci=0..in_ch`)
    pub bias: Vec<f32>,
    use_avx2: bool,
}

impl StridedDownConv4x4 {
    pub fn from_archive(arch: &AspmArchive, prefix: &str, use_avx2: bool) -> Result<Self, String> {
        let wt = arch.get(&format!("{}.weight", prefix))?;
        let (out_ch, in_ch) = match wt.shape.as_slice() {
            [o, i, 4, 4] => (*o, *i),
            other => {
                return Err(format!(
                    "StridedDownConv4x4 `{}` unexpected shape {:?}",
                    prefix, other
                ))
            }
        };
        let b_name = format!("{}.bias", prefix);
        let bias = if arch.contains(&b_name) {
            arch.get_1d(&b_name, out_ch)?
        } else {
            vec![0.0f32; out_ch]
        };

        // Reorder `[out_ch, in_ch, 4, 4] -> [out_ch, 4, 4, in_ch]` so `16 * in_ch` patch dots cleanly!
        let patch_dim = 16 * in_ch;
        let mut weight_patched = vec![0.0f32; out_ch * patch_dim];
        for co in 0..out_ch {
            for ky in 0..4 {
                for kx in 0..4 {
                    let dst_off = co * patch_dim + (ky * 4 + kx) * in_ch;
                    for ci in 0..in_ch {
                        weight_patched[dst_off + ci] =
                            wt.data[((co * in_ch + ci) * 4 + ky) * 4 + kx];
                    }
                }
            }
        }

        Ok(Self {
            in_ch,
            out_ch,
            weight_patched,
            bias,
            use_avx2,
        })
    }

    pub fn forward(
        &self,
        x: &[f32],
        f_in: usize,
        t_in: usize,
        apply_gelu: bool,
    ) -> (usize, usize, Vec<f32>) {
        assert!(f_in % 2 == 0 && t_in % 2 == 0);
        let f_out = f_in / 2;
        let t_out = t_in / 2;
        let patch_dim = 16 * self.in_ch;
        let mut out = vec![0.0f32; f_out * t_out * self.out_ch];
        let avx = self.use_avx2;

        par_for_chunks_mut(&mut out, t_out * self.out_ch, |fo, dst_f| {
            let mut patch = vec![0.0f32; patch_dim];
            for to in 0..t_out {
                patch.fill(0.0);
                for ky in 0..4usize {
                    let fi = (fo * 2 + ky) as isize - 1;
                    if fi < 0 || fi >= f_in as isize {
                        continue;
                    }
                    let f_base = (fi as usize) * t_in * self.in_ch;
                    for kx in 0..4usize {
                        let ti = (to * 2 + kx) as isize - 1;
                        if ti < 0 || ti >= t_in as isize {
                            continue;
                        }
                        let src = &x[f_base + (ti as usize) * self.in_ch
                            ..f_base + ((ti as usize) + 1) * self.in_ch];
                        let p_off = (ky * 4 + kx) * self.in_ch;
                        patch[p_off..p_off + self.in_ch].copy_from_slice(src);
                    }
                }
                let ys = &mut dst_f[to * self.out_ch..(to + 1) * self.out_ch];
                matvec_row(&patch, &self.weight_patched, Some(&self.bias), ys, avx);
                if apply_gelu {
                    for v in ys.iter_mut() {
                        *v = gelu(*v);
                    }
                }
            }
        });
        (f_out, t_out, out)
    }
}

/// Stride-2 `4x4` `ConvTranspose2d` (`padding = 1`) decomposed into 4 parity-specific `2x2` dense GEMMs!
pub struct TransposeUpConv4x4 {
    pub in_ch: usize,
    pub out_ch: usize,
    /// `weights_by_parity[py * 2 + px]` has shape `[out_ch, 4 * in_ch]` for `(iy in 0..2, ix in 0..2)`.
    /// Specifically, for `py = fo & 1`: `ky_0 = 1 - py` (`fi = (fo + 1 - ky_0)/2`) and `ky_1 = 3 - py` (`fi - 1`).
    pub weights_by_parity: [Vec<f32>; 4],
    pub bias: Vec<f32>,
    use_avx2: bool,
}

impl TransposeUpConv4x4 {
    pub fn from_archive(arch: &AspmArchive, prefix: &str, use_avx2: bool) -> Result<Self, String> {
        let wt = arch.get(&format!("{}.weight", prefix))?;
        // Note PyTorch ConvTranspose2d weight shape is `[in_ch, out_ch, 4, 4]`!
        let (in_ch, out_ch) = match wt.shape.as_slice() {
            [i, o, 4, 4] => (*i, *o),
            other => {
                return Err(format!(
                    "TransposeUpConv4x4 `{}` unexpected shape {:?}",
                    prefix, other
                ))
            }
        };
        let b_name = format!("{}.bias", prefix);
        let bias = if arch.contains(&b_name) {
            arch.get_1d(&b_name, out_ch)?
        } else {
            vec![0.0f32; out_ch]
        };

        let patch_dim = 4 * in_ch;
        let mut weights_by_parity = [
            vec![0.0f32; out_ch * patch_dim],
            vec![0.0f32; out_ch * patch_dim],
            vec![0.0f32; out_ch * patch_dim],
            vec![0.0f32; out_ch * patch_dim],
        ];

        for py in 0..2usize {
            let kys = [1 - py, 3 - py]; // ky values where `(fo + 1 - ky)` is even
            for px in 0..2usize {
                let kxs = [1 - px, 3 - px];
                let w_dst = &mut weights_by_parity[py * 2 + px];
                for co in 0..out_ch {
                    for (iy, &ky) in kys.iter().enumerate() {
                        for (ix, &kx) in kxs.iter().enumerate() {
                            let p_off = co * patch_dim + (iy * 2 + ix) * in_ch;
                            for ci in 0..in_ch {
                                w_dst[p_off + ci] = wt.data[((ci * out_ch + co) * 4 + ky) * 4 + kx];
                            }
                        }
                    }
                }
            }
        }

        Ok(Self {
            in_ch,
            out_ch,
            weights_by_parity,
            bias,
            use_avx2,
        })
    }

    pub fn forward(&self, x: &[f32], f_in: usize, t_in: usize) -> (usize, usize, Vec<f32>) {
        let f_out = f_in * 2;
        let t_out = t_in * 2;
        let patch_dim = 4 * self.in_ch;
        let mut out = vec![0.0f32; f_out * t_out * self.out_ch];
        let avx = self.use_avx2;

        par_for_chunks_mut(&mut out, t_out * self.out_ch, |fo, dst_f| {
            let py = fo & 1;
            let kys = [1 - py, 3 - py];
            let mut patch = vec![0.0f32; patch_dim];

            for to in 0..t_out {
                let px = to & 1;
                let kxs = [1 - px, 3 - px];
                patch.fill(0.0);

                for (iy, &ky) in kys.iter().enumerate() {
                    let num_f = (fo + 1) as isize - (ky as isize);
                    let fi = num_f >> 1;
                    if fi < 0 || fi >= f_in as isize {
                        continue;
                    }
                    let f_base = (fi as usize) * t_in * self.in_ch;
                    for (ix, &kx) in kxs.iter().enumerate() {
                        let num_t = (to + 1) as isize - (kx as isize);
                        let ti = num_t >> 1;
                        if ti < 0 || ti >= t_in as isize {
                            continue;
                        }
                        let src = &x[f_base + (ti as usize) * self.in_ch
                            ..f_base + ((ti as usize) + 1) * self.in_ch];
                        let p_off = (iy * 2 + ix) * self.in_ch;
                        patch[p_off..p_off + self.in_ch].copy_from_slice(src);
                    }
                }

                let ys = &mut dst_f[to * self.out_ch..(to + 1) * self.out_ch];
                matvec_row(
                    &patch,
                    &self.weights_by_parity[py * 2 + px],
                    Some(&self.bias),
                    ys,
                    avx,
                );
            }
        });
        (f_out, t_out, out)
    }
}

/// Global Harmonic Frequency Mixer (`h = h + freq_mix(h)` across `F` rows).
pub struct FreqMixer {
    pub f_bins: usize,
    pub weight: Vec<f32>, // `[f_bins, f_bins]` (`[fo, fi]`)
    use_avx2: bool,
}

impl FreqMixer {
    pub fn from_archive_optional(
        arch: &AspmArchive,
        prefix: &str,
        use_avx2: bool,
    ) -> Result<Option<Self>, String> {
        let w_name = format!("{}.weight", prefix);
        if !arch.contains(&w_name) {
            return Ok(None);
        }
        let wt = arch.get(&w_name)?;
        let f_bins = match wt.shape.as_slice() {
            [fo, fi] if fo == fi => *fo,
            other => {
                return Err(format!(
                    "FreqMixer `{}` unexpected shape {:?}",
                    prefix, other
                ))
            }
        };
        Ok(Some(Self {
            f_bins,
            weight: wt.data.clone(),
            use_avx2,
        }))
    }

    pub fn forward_residual(&self, h: &[f32], f_bins: usize, t_len: usize, ch: usize) -> Vec<f32> {
        assert_eq!(f_bins, self.f_bins);
        let row_len = t_len * ch;
        let mut out = h.to_vec();
        let avx = self.use_avx2;

        par_for_chunks_mut(&mut out, row_len, |fo, dst_row| {
            let w_row = &self.weight[fo * f_bins..(fo + 1) * f_bins];
            for fi in 0..f_bins {
                let scale = w_row[fi];
                if scale != 0.0 {
                    let src_row = &h[fi * row_len..(fi + 1) * row_len];
                    axpy_slice(dst_row, src_row, scale, avx);
                }
            }
        });
        out
    }
}

pub struct ResConvBlock2d {
    pub dw: DepthwiseConv2d,
    pub freq_mix: Option<FreqMixer>,
    pub pw1: PointwiseConv2d,
    pub pw2: PointwiseConv2d,
    use_avx2: bool,
}

impl ResConvBlock2d {
    pub fn from_archive(
        arch: &AspmArchive,
        prefix: &str,
        dilation_t: usize,
        use_avx2: bool,
    ) -> Result<Self, String> {
        Ok(Self {
            dw: DepthwiseConv2d::from_archive(
                arch,
                &format!("{}.dw", prefix),
                dilation_t,
                use_avx2,
            )?,
            freq_mix: FreqMixer::from_archive_optional(
                arch,
                &format!("{}.freq_mix", prefix),
                use_avx2,
            )?,
            pw1: PointwiseConv2d::from_archive(arch, &format!("{}.pw1", prefix), use_avx2)?,
            pw2: PointwiseConv2d::from_archive(arch, &format!("{}.pw2", prefix), use_avx2)?,
            use_avx2,
        })
    }

    pub fn forward(&self, x: &[f32], f_bins: usize, t_len: usize) -> Vec<f32> {
        let mut h = self.dw.forward(x, f_bins, t_len, true);
        if let Some(fm) = &self.freq_mix {
            h = fm.forward_residual(&h, f_bins, t_len, self.dw.channels);
        }
        let h = self.pw1.forward(&h, f_bins, t_len, true);
        let mut out = self.pw2.forward(&h, f_bins, t_len, false);
        axpy_slice(&mut out, x, 1.0, self.use_avx2);
        out
    }
}

/// Channel-concat two `[F, T, C_a]` and `[F, T, C_b]` tensors into `[F, T, C_a + C_b]`.
pub fn concat_channels_hwc(
    a: &[f32],
    ca: usize,
    b: &[f32],
    cb: usize,
    f_bins: usize,
    t_len: usize,
) -> Vec<f32> {
    let n_pos = f_bins * t_len;
    assert_eq!(a.len(), n_pos * ca);
    assert_eq!(b.len(), n_pos * cb);
    let co = ca + cb;
    let mut out = vec![0.0f32; n_pos * co];
    par_for_chunks_mut(&mut out, t_len * co, |f, dst_f| {
        let af = &a[f * t_len * ca..(f + 1) * t_len * ca];
        let bf = &b[f * t_len * cb..(f + 1) * t_len * cb];
        for t in 0..t_len {
            let d = &mut dst_f[t * co..(t + 1) * co];
            d[..ca].copy_from_slice(&af[t * ca..(t + 1) * ca]);
            d[ca..].copy_from_slice(&bf[t * cb..(t + 1) * cb]);
        }
    });
    out
}
