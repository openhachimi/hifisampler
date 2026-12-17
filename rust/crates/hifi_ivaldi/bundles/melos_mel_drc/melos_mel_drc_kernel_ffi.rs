// Auto-generated Rust FFI binding for Ivaldi portable multi-ISA kernel `melos_mel_drc_kernel`.
// Link statically via build.rs: `println!("cargo:rustc-link-lib=static=melos_mel_drc_kernel");`

#[allow(dead_code)]
extern "C" {
    /// Invoke verified Ivaldi kernel `melos_mel_drc_kernel` via cross-device runtime ISA dispatch
    /// (returns 0 on success, -1 on DEOPT guard).
    ///
    /// Input accuracy domain preconditions (memory safety holds across all inputs):
    /// - Buffer `spec_re` (f32[n_frames * n_bins]): elements in `[-2048.0, 2048.0]`
    /// - Buffer `spec_im` (f32[n_frames * n_bins]): elements in `[-2048.0, 2048.0]`
    /// - Buffer `weights` (f32[n_weights]): elements in `[0.0, 8.0]`
    pub fn melos_mel_drc_kernel(
        spec_re: *const f32,
        spec_im: *const f32,
        n_frames: i32,
        n_bins: i32,
        row_k_start: *const i32,
        row_offset: *const i32,
        row_len: *const i32,
        n_mels: i32,
        weights: *const f32,
        n_weights: i32,
        mag_scale: f32,
        clip_val: f32,
        drc_c: f32,
        out_mel: *mut f32,
    ) -> i32;

    /// Query active ISA tier on current CPU (`1` = generic, `3` = x86-64-v3 AVX2+FMA, `4` = x86-64-v4 AVX-512).
    pub fn melos_mel_drc_kernel_ivaldi_tier_level() -> i32;

    /// Deterministically invoke a specific compiled ISA tier (`1`, `3`, or `4`); returns `-2` if unsupported.
    pub fn melos_mel_drc_kernel_ivaldi_call_tier(
        tier_level: i32,
        spec_re: *const f32,
        spec_im: *const f32,
        n_frames: i32,
        n_bins: i32,
        row_k_start: *const i32,
        row_offset: *const i32,
        row_len: *const i32,
        n_mels: i32,
        weights: *const f32,
        n_weights: i32,
        mag_scale: f32,
        clip_val: f32,
        drc_c: f32,
        out_mel: *mut f32,
    ) -> i32;
}
