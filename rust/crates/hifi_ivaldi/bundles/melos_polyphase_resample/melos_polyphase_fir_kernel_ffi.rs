// Auto-generated Rust FFI binding for Ivaldi portable multi-ISA kernel `melos_polyphase_fir_kernel`.
// Link statically via build.rs: `println!("cargo:rustc-link-lib=static=melos_polyphase_fir_kernel");`

#[allow(dead_code)]
extern "C" {
    /// Invoke verified Ivaldi kernel `melos_polyphase_fir_kernel` via cross-device runtime ISA dispatch
    /// (returns 0 on success, -1 on DEOPT guard).
    ///
    /// Input accuracy domain preconditions (memory safety holds across all inputs):
    /// - Buffer `x` (f32[n_in]): elements in `[-10.0, 10.0]`
    /// - Buffer `branches` (f32[up * branch_len]): elements in `[-8.0, 8.0]`
    pub fn melos_polyphase_fir_kernel(
        x: *const f32,
        n_in: i32,
        branches: *const f32,
        up: i32,
        down: i32,
        branch_len: i32,
        half_len: i32,
        n_out: i32,
        y: *mut f32,
    ) -> i32;

    /// Query active ISA tier on current CPU (`1` = generic, `3` = x86-64-v3 AVX2+FMA, `4` = x86-64-v4 AVX-512).
    pub fn melos_polyphase_fir_kernel_ivaldi_tier_level() -> i32;

    /// Deterministically invoke a specific compiled ISA tier (`1`, `3`, or `4`); returns `-2` if unsupported.
    pub fn melos_polyphase_fir_kernel_ivaldi_call_tier(
        tier_level: i32,
        x: *const f32,
        n_in: i32,
        branches: *const f32,
        up: i32,
        down: i32,
        branch_len: i32,
        half_len: i32,
        n_out: i32,
        y: *mut f32,
    ) -> i32;
}
