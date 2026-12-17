//! Safe, panic-free Rust wrappers over Ivaldi cross-device multi-ISA DSP kernels.
//!
//! Each `try_*` entry point returns `Some(...)` when the compiled multi-ISA kernel executes
//! cleanly (`rc == 0`), and `None` when the `kernels` feature is disabled, input lengths exceed
//! the C ABI `i32` / contract guard ceiling, or the kernel signals dynamic DEOPT (`rc == -1`).
//! Callers seamlessly fall back to their pure-Rust reference implementation on `None`.

#[cfg(feature = "kernels")]
mod ffi {
    include!(concat!(
        env!("OUT_DIR"),
        "/melos_lufs_kweight_kernel_ffi.rs"
    ));
    include!(concat!(
        env!("OUT_DIR"),
        "/melos_polyphase_fir_kernel_ffi.rs"
    ));
    include!(concat!(env!("OUT_DIR"), "/melos_mel_drc_kernel_ffi.rs"));
    include!(concat!(env!("OUT_DIR"), "/melos_akima_pitch_kernel_ffi.rs"));
    include!(concat!(
        env!("OUT_DIR"),
        "/melos_growl_wave_mod_kernel_ffi.rs"
    ));
}

/// Active runtime ISA tier detected via stateless `cpuid + xgetbv`:
/// `0` = kernels disabled, `1` = generic (`x86-64` / `aarch64`), `3` = `x86-64-v3` (AVX2+FMA), `4` = `x86-64-v4` (AVX-512).
#[inline]
pub fn active_isa_tier() -> i32 {
    #[cfg(feature = "kernels")]
    {
        unsafe { ffi::melos_akima_pitch_kernel_ivaldi_tier_level() }
    }
    #[cfg(not(feature = "kernels"))]
    {
        0
    }
}

/// Mono ITU-R BS.1770-4 K-weighted integrated LUFS measurement.
///
/// Returns `Some(f64::NEG_INFINITY)` when silent/fully gated (`out_gated_blocks == 0`),
/// `Some(lufs)` on valid measurement, or `None` to fall back to pure Rust.
pub fn try_lufs_kweight(
    audio: &[f32],
    sos: &[[f64; 6]; 2],
    block_samples: usize,
    hop_samples: usize,
) -> Option<f64> {
    #[cfg(feature = "kernels")]
    {
        if audio.is_empty() {
            return Some(f64::NEG_INFINITY);
        }
        let n = i32::try_from(audio.len()).ok()?;
        let bs = i32::try_from(block_samples).ok()?;
        let hs = i32::try_from(hop_samples).ok()?;
        let sos_flat: [f64; 12] = [
            sos[0][0], sos[0][1], sos[0][2], sos[0][3], sos[0][4], sos[0][5], sos[1][0], sos[1][1],
            sos[1][2], sos[1][3], sos[1][4], sos[1][5],
        ];
        let mut out_lufs = 0.0_f64;
        let mut out_gated_blocks = 0_i32;
        let rc = unsafe {
            ffi::melos_lufs_kweight_kernel(
                audio.as_ptr(),
                n,
                sos_flat.as_ptr(),
                bs,
                hs,
                &mut out_lufs,
                &mut out_gated_blocks,
            )
        };
        if rc != 0 {
            return None;
        }
        if out_gated_blocks <= 0 {
            Some(f64::NEG_INFINITY)
        } else if out_lufs.is_finite() {
            Some(out_lufs)
        } else {
            None
        }
    }
    #[cfg(not(feature = "kernels"))]
    {
        let _ = (audio, sos, block_samples, hop_samples);
        None
    }
}

/// Rational polyphase FIR resampling with `padtype = "line"` linear boundary extension.
pub fn try_polyphase_resample(
    x: &[f32],
    branches_flat: &[f32],
    up: usize,
    down: usize,
    branch_len: usize,
    half_len: usize,
    n_out: usize,
) -> Option<Vec<f32>> {
    #[cfg(feature = "kernels")]
    {
        if x.is_empty() || up == 0 || down == 0 || branch_len == 0 {
            return None;
        }
        let expected_branches = up.checked_mul(branch_len)?;
        if branches_flat.len() != expected_branches {
            return None;
        }
        let n_in_i = i32::try_from(x.len()).ok()?;
        let up_i = i32::try_from(up).ok()?;
        let down_i = i32::try_from(down).ok()?;
        let bl_i = i32::try_from(branch_len).ok()?;
        let hl_i = i32::try_from(half_len).ok()?;
        let n_out_i = i32::try_from(n_out).ok()?;

        let mut y = vec![0.0_f32; n_out];
        let rc = unsafe {
            ffi::melos_polyphase_fir_kernel(
                x.as_ptr(),
                n_in_i,
                branches_flat.as_ptr(),
                up_i,
                down_i,
                bl_i,
                hl_i,
                n_out_i,
                y.as_mut_ptr(),
            )
        };
        if rc == 0 {
            Some(y)
        } else {
            None
        }
    }
    #[cfg(not(feature = "kernels"))]
    {
        let _ = (x, branches_flat, up, down, branch_len, half_len, n_out);
        None
    }
}

/// Fused complex STFT magnitude + sparse Slaney Mel projection + transpose + natural-log DRC.
#[allow(clippy::too_many_arguments)]
pub fn try_mel_drc(
    spec_re: &[f32],
    spec_im: &[f32],
    n_frames: usize,
    n_bins: usize,
    row_k_start: &[i32],
    row_offset: &[i32],
    row_len: &[i32],
    weights: &[f32],
    mag_scale: f32,
    clip_val: f32,
    drc_c: f32,
) -> Option<Vec<f32>> {
    #[cfg(feature = "kernels")]
    {
        let n_mels = row_k_start.len();
        if row_offset.len() != n_mels || row_len.len() != n_mels || n_mels == 0 || n_bins == 0 {
            return None;
        }
        let spec_total = n_frames.checked_mul(n_bins)?;
        if spec_re.len() != spec_total || spec_im.len() != spec_total {
            return None;
        }
        let out_total = n_mels.checked_mul(n_frames)?;
        if !mag_scale.is_finite()
            || !clip_val.is_finite()
            || !drc_c.is_finite()
            || clip_val <= 0.0
            || drc_c <= 0.0
        {
            return None;
        }
        // Rust-side soundness gate: verify every CSR interval stays strictly inside `n_bins` & `weights.len()`
        for m in 0..n_mels {
            let rl = row_len[m];
            if rl < 0 {
                return None;
            }
            if rl > 0 {
                let ks = usize::try_from(row_k_start[m]).ok()?;
                let ro = usize::try_from(row_offset[m]).ok()?;
                let rl_u = rl as usize;
                if ks.checked_add(rl_u)? > n_bins || ro.checked_add(rl_u)? > weights.len() {
                    return None;
                }
            }
        }
        let nf_i = i32::try_from(n_frames).ok()?;
        let nb_i = i32::try_from(n_bins).ok()?;
        let nm_i = i32::try_from(n_mels).ok()?;
        let nw_i = i32::try_from(weights.len()).ok()?;

        let mut out_mel = vec![0.0_f32; out_total];
        let rc = unsafe {
            ffi::melos_mel_drc_kernel(
                spec_re.as_ptr(),
                spec_im.as_ptr(),
                nf_i,
                nb_i,
                row_k_start.as_ptr(),
                row_offset.as_ptr(),
                row_len.as_ptr(),
                nm_i,
                weights.as_ptr(),
                nw_i,
                mag_scale,
                clip_val,
                drc_c,
                out_mel.as_mut_ptr(),
            )
        };
        if rc == 0 {
            Some(out_mel)
        } else {
            None
        }
    }
    #[cfg(not(feature = "kernels"))]
    {
        let _ = (
            spec_re,
            spec_im,
            n_frames,
            n_bins,
            row_k_start,
            row_offset,
            row_len,
            weights,
            mag_scale,
            clip_val,
            drc_c,
        );
        None
    }
}

/// Akima 1D cubic spline construction + clamped evaluation + MIDI-to-Hz F0 synthesis.
pub fn try_akima_pitch(x: &[f64], y: &[f64], xq: &[f64]) -> Option<(Vec<f64>, Vec<f32>)> {
    #[cfg(feature = "kernels")]
    {
        if x.len() < 2 || x.len() != y.len() {
            return None;
        }
        // Rust-side parity & soundness guard: match Akima1DInterpolator's strict finite & increasing contract
        for i in 0..x.len() {
            if !x[i].is_finite() || !y[i].is_finite() {
                return None;
            }
            if i > 0 && x[i] <= x[i - 1] {
                return None;
            }
        }
        if xq.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let nk_i = i32::try_from(x.len()).ok()?;
        let nq_i = i32::try_from(xq.len()).ok()?;
        let mut out_midi = vec![0.0_f64; xq.len()];
        let mut out_f0_hz = vec![0.0_f32; xq.len()];
        let rc = unsafe {
            ffi::melos_akima_pitch_kernel(
                x.as_ptr(),
                y.as_ptr(),
                nk_i,
                xq.as_ptr(),
                nq_i,
                out_midi.as_mut_ptr(),
                out_f0_hz.as_mut_ptr(),
            )
        };
        if rc == 0 {
            Some((out_midi, out_f0_hz))
        } else {
            None
        }
    }
    #[cfg(not(feature = "kernels"))]
    {
        let _ = (x, y, xq);
        None
    }
}

/// Fused HG growl effect (4th-order HP split + square LFO + drift HP + clamped gather + RMS match + mix).
pub fn try_growl_wave_mod(
    audio: &[f32],
    sample_rate: u32,
    lfo_freq: f64,
    strength: f64,
    hp4_sos: &[[f64; 6]; 2],
    hp2_sos: &[f64; 6],
) -> Option<Vec<f32>> {
    #[cfg(feature = "kernels")]
    {
        let n_i = i32::try_from(audio.len()).ok()?;
        let sr_i = i32::try_from(sample_rate).ok()?;
        let hp4_flat: [f64; 12] = [
            hp4_sos[0][0],
            hp4_sos[0][1],
            hp4_sos[0][2],
            hp4_sos[0][3],
            hp4_sos[0][4],
            hp4_sos[0][5],
            hp4_sos[1][0],
            hp4_sos[1][1],
            hp4_sos[1][2],
            hp4_sos[1][3],
            hp4_sos[1][4],
            hp4_sos[1][5],
        ];
        let mut out_audio = vec![0.0_f32; audio.len()];
        let rc = unsafe {
            ffi::melos_growl_wave_mod_kernel(
                audio.as_ptr(),
                n_i,
                sr_i,
                lfo_freq,
                strength,
                hp4_flat.as_ptr(),
                hp2_sos.as_ptr(),
                out_audio.as_mut_ptr(),
            )
        };
        if rc == 0 {
            Some(out_audio)
        } else {
            None
        }
    }
    #[cfg(not(feature = "kernels"))]
    {
        let _ = (audio, sample_rate, lfo_freq, strength, hp4_sos, hp2_sos);
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isa_tier_and_wrappers_smoke() {
        let tier = active_isa_tier();
        #[cfg(feature = "kernels")]
        assert!(tier >= 1, "expected active ISA tier >= 1, got {tier}");
        #[cfg(not(feature = "kernels"))]
        assert_eq!(tier, 0);

        let x = [0.0_f64, 1.0, 2.0, 3.0];
        let y = [60.0_f64, 63.0, 66.0, 69.0];
        let xq = [0.0_f64, 1.5, 3.0];
        let res = try_akima_pitch(&x, &y, &xq);
        #[cfg(feature = "kernels")]
        {
            let (m, f) = res.expect("akima kernel should succeed");
            assert!((m[2] - 69.0).abs() < 1e-9);
            assert!((f[2] - 440.0).abs() < 1e-2);
        }
        #[cfg(not(feature = "kernels"))]
        assert!(res.is_none());

        // Soundness guard: OOB CSR interval MUST be rejected on the Rust side before FFI
        assert!(try_mel_drc(
            &[1.0; 4],
            &[0.0; 4],
            1,
            4,
            &[2],
            &[0],
            &[3],
            &[1.0; 3],
            1.0,
            1e-9,
            1.0
        )
        .is_none());
        // Parity guard: non-increasing x knots MUST return None so Rust Akima returns Err
        assert!(try_akima_pitch(&[0.0, 1.0, 1.0], &[60.0, 62.0, 64.0], &[0.5]).is_none());

        // 4-thread concurrent reentrancy smoke test
        #[cfg(feature = "kernels")]
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    let (m, f) = try_akima_pitch(&x, &y, &xq).expect("concurrent akima failed");
                    assert!((m[2] - 69.0).abs() < 1e-9);
                    assert!((f[2] - 440.0).abs() < 1e-2);
                });
            }
        });
    }
}
