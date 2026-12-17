// Auto-generated Rust FFI binding for Ivaldi portable multi-ISA kernel `melos_akima_pitch_kernel`.
// Link statically via build.rs: `println!("cargo:rustc-link-lib=static=melos_akima_pitch_kernel");`

#[allow(dead_code)]
extern "C" {
    /// Invoke verified Ivaldi kernel `melos_akima_pitch_kernel` via cross-device runtime ISA dispatch
    /// (returns 0 on success, -1 on DEOPT guard).
    ///
    /// Input accuracy domain preconditions (memory safety holds across all inputs):
    /// - Buffer `y` (f64[n_knots]): elements in `[-128.0, 256.0]`
    pub fn melos_akima_pitch_kernel(
        x: *const f64,
        y: *const f64,
        n_knots: i32,
        xq: *const f64,
        n_query: i32,
        out_midi: *mut f64,
        out_f0_hz: *mut f32,
    ) -> i32;

    /// Query active ISA tier on current CPU (`1` = generic, `3` = x86-64-v3 AVX2+FMA, `4` = x86-64-v4 AVX-512).
    pub fn melos_akima_pitch_kernel_ivaldi_tier_level() -> i32;

    /// Deterministically invoke a specific compiled ISA tier (`1`, `3`, or `4`); returns `-2` if unsupported.
    pub fn melos_akima_pitch_kernel_ivaldi_call_tier(
        tier_level: i32,
        x: *const f64,
        y: *const f64,
        n_knots: i32,
        xq: *const f64,
        n_query: i32,
        out_midi: *mut f64,
        out_f0_hz: *mut f32,
    ) -> i32;
}
