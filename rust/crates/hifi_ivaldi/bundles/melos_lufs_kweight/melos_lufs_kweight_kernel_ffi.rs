// Auto-generated Rust FFI binding for Ivaldi portable multi-ISA kernel `melos_lufs_kweight_kernel`.
// Link statically via build.rs: `println!("cargo:rustc-link-lib=static=melos_lufs_kweight_kernel");`

#[allow(dead_code)]
extern "C" {
    /// Invoke verified Ivaldi kernel `melos_lufs_kweight_kernel` via cross-device runtime ISA dispatch
    /// (returns 0 on success, -1 on DEOPT guard).
    ///
    /// Input accuracy domain preconditions (memory safety holds across all inputs):
    /// - Buffer `audio` (f32[n]): elements in `[-10.0, 10.0]`
    /// - Buffer `sos` (f64[12]): elements in `[-16.0, 16.0]`
    pub fn melos_lufs_kweight_kernel(
        audio: *const f32,
        n: i32,
        sos: *const f64,
        block_samples: i32,
        hop_samples: i32,
        out_lufs: *mut f64,
        out_gated_blocks: *mut i32,
    ) -> i32;

    /// Query active ISA tier on current CPU (`1` = generic, `3` = x86-64-v3 AVX2+FMA, `4` = x86-64-v4 AVX-512).
    pub fn melos_lufs_kweight_kernel_ivaldi_tier_level() -> i32;

    /// Deterministically invoke a specific compiled ISA tier (`1`, `3`, or `4`); returns `-2` if unsupported.
    pub fn melos_lufs_kweight_kernel_ivaldi_call_tier(
        tier_level: i32,
        audio: *const f32,
        n: i32,
        sos: *const f64,
        block_samples: i32,
        hop_samples: i32,
        out_lufs: *mut f64,
        out_gated_blocks: *mut i32,
    ) -> i32;
}
