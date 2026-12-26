#![allow(clippy::needless_range_loop, clippy::manual_is_multiple_of)]
//! Adapted from KCKT0112/AeroSep (<https://github.com/KCKT0112/AeroSep>).
//! Licensed under the MIT License (Copyright (c) 2026 AeroSep Contributors).

use realfft::num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use std::sync::Arc;

pub struct StftProcessor {
    pub n_fft: usize,
    pub hop_length: usize,
    pub win_length: usize,
    pub n_bins: usize,
    window_padded: Vec<f32>,
    r2c: Arc<dyn RealToComplex<f32>>,
    c2r: Arc<dyn ComplexToReal<f32>>,
}

#[inline]
fn reflect_index(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = (2 * (len - 1)) as isize;
    let mut m = idx.rem_euclid(period);
    if m >= len as isize {
        m = period - m;
    }
    m as usize
}

impl StftProcessor {
    pub fn new(n_fft: usize, hop_length: usize, win_length: usize) -> Self {
        assert!(n_fft % 2 == 0 && win_length <= n_fft && hop_length > 0);
        let mut planner = RealFftPlanner::<f32>::new();
        let r2c = planner.plan_fft_forward(n_fft);
        let c2r = planner.plan_fft_inverse(n_fft);

        // PyTorch periodic Hann window of `win_length`, center-padded to `n_fft`
        let pad_left = (n_fft - win_length) / 2;
        let mut window_padded = vec![0.0f32; n_fft];
        for i in 0..win_length {
            let phase = (2.0 * std::f64::consts::PI * (i as f64)) / (win_length as f64);
            window_padded[pad_left + i] = (0.5 * (1.0 - phase.cos())) as f32;
        }

        Self {
            n_fft,
            hop_length,
            win_length,
            n_bins: n_fft / 2 + 1,
            window_padded,
            r2c,
            c2r,
        }
    }

    /// Forward `center=True, pad_mode="reflect"` STFT returning `(n_frames, spec_re, spec_im)`
    /// stored in `[n_bins, n_frames]` row-major layout (`idx = bin * n_frames + t`).
    pub fn stft(&self, wav: &[f32]) -> (usize, Vec<f32>, Vec<f32>) {
        let n = wav.len();
        let pad = self.n_fft / 2;
        let padded_len = n + 2 * pad;
        let mut padded = Vec::with_capacity(padded_len);
        for i in 0..padded_len {
            let src_i = (i as isize) - (pad as isize);
            padded.push(wav[reflect_index(src_i, n)]);
        }

        let n_frames = 1 + (padded_len - self.n_fft) / self.hop_length;
        let n_bins = self.n_bins;

        let mut in_buf = self.r2c.make_input_vec();
        let mut out_buf = self.r2c.make_output_vec();
        let mut scratch = self.r2c.make_scratch_vec();
        let mut frames_c: Vec<Vec<Complex32>> = Vec::with_capacity(n_frames);
        for t in 0..n_frames {
            let s0 = t * self.hop_length;
            let src = &padded[s0..s0 + self.n_fft];
            for i in 0..self.n_fft {
                in_buf[i] = src[i] * self.window_padded[i];
            }
            self.r2c
                .process_with_scratch(&mut in_buf, &mut out_buf, &mut scratch)
                .expect("r2c FFT failed");
            frames_c.push(out_buf.clone());
        }

        let mut re = vec![0.0f32; n_bins * n_frames];
        let mut im = vec![0.0f32; n_bins * n_frames];
        for (t, fc) in frames_c.iter().enumerate() {
            for b in 0..n_bins {
                let idx = b * n_frames + t;
                re[idx] = fc[b].re;
                im[idx] = fc[b].im;
            }
        }
        (n_frames, re, im)
    }

    /// Inverse `center=True` NOLA iSTFT from `[n_bins, n_frames]` `spec_re`, `spec_im` to `length` samples.
    pub fn istft(
        &self,
        spec_re: &[f32],
        spec_im: &[f32],
        n_frames: usize,
        length: usize,
    ) -> Vec<f32> {
        let n_bins = self.n_bins;
        assert_eq!(spec_re.len(), n_bins * n_frames);
        assert_eq!(spec_im.len(), n_bins * n_frames);

        let inv_n = 1.0f32 / (self.n_fft as f32);
        let mut in_c = self.c2r.make_input_vec();
        let mut out_t = self.c2r.make_output_vec();
        let mut scratch = self.c2r.make_scratch_vec();
        let mut frames_t: Vec<Vec<f32>> = Vec::with_capacity(n_frames);
        for t in 0..n_frames {
            for b in 0..n_bins {
                let idx = b * n_frames + t;
                in_c[b] = Complex32::new(spec_re[idx], spec_im[idx]);
            }
            in_c[0].im = 0.0;
            in_c[n_bins - 1].im = 0.0;
            self.c2r
                .process_with_scratch(&mut in_c, &mut out_t, &mut scratch)
                .expect("c2r iFFT failed");
            let mut w_frame = Vec::with_capacity(self.n_fft);
            for i in 0..self.n_fft {
                w_frame.push(out_t[i] * inv_n * self.window_padded[i]);
            }
            frames_t.push(w_frame);
        }

        let full_len = (n_frames.saturating_sub(1)) * self.hop_length + self.n_fft;
        let mut acc = vec![0.0f32; full_len];
        let mut win_sq = vec![0.0f32; full_len];
        for (t, frm) in frames_t.iter().enumerate() {
            let s0 = t * self.hop_length;
            for i in 0..self.n_fft {
                acc[s0 + i] += frm[i];
                let w = self.window_padded[i];
                win_sq[s0 + i] += w * w;
            }
        }

        let pad = self.n_fft / 2;
        let mut out = Vec::with_capacity(length);
        for i in 0..length {
            let pos = pad + i;
            if pos < full_len && win_sq[pos] > 1.0e-11 {
                out.push(acc[pos] / win_sq[pos]);
            } else {
                out.push(0.0);
            }
        }
        out
    }
}
