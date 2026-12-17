//! `ivaldi-build`: Zero-LLM, Zero-Dependency Cargo `build.rs` Driver for Ivaldi Lockfile Bundles.
//!
//! Compiles plain-text `ivaldi.lock.json` bundles (zero `.a`/`.lib` binaries committed in Git,
//! zero Python or LLM API keys required at `cargo build` time) into native static libraries with
//! runtime CPUID+XGETBV multi-ISA dispatch across Linux (`x86_64`/`aarch64`), macOS (`arm64`/`x86_64`),
//! and Windows (`gnu` & `msvc`).
//!
//! # Example (`build.rs`)
//! ```no_run
//! use std::path::Path;
//!
//! fn main() {
//!     ivaldi_build::build_lock_bundle(
//!         Path::new("bundles/melos_akima_pitch/ivaldi.lock.json"),
//!         ivaldi_build::BuildOptions::default(),
//!     )
//!     .expect("failed to build Ivaldi lockfile bundle");
//! }
//! ```

pub mod json;
pub mod lockfile;
pub mod sha256;
pub mod toolchain;

use std::env;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use crate::lockfile::{
    load_and_verify_lock_bundle, render_portable_dispatch_c, render_tier_wrapper_c,
    VerifiedTierSource,
};
use crate::sha256::sha256_hex;
use crate::toolchain::{
    compile_object, create_static_archive, discover_toolchain, flags_for_tier,
    tier_applicable_to_arch, TargetInfo,
};

#[derive(Debug, Clone)]
pub struct BuildError {
    pub message: String,
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for BuildError {}

impl From<String> for BuildError {
    fn from(message: String) -> Self {
        Self { message }
    }
}

#[derive(Debug, Clone)]
pub struct BuildOptions {
    /// Optional 64-hex LF-canonical SHA-256 pin for `ivaldi.lock.json` (external trust anchor).
    pub expected_lock_sha256: Option<String>,
    /// Override output directory (defaults to Cargo's `OUT_DIR`).
    pub out_dir: Option<PathBuf>,
    /// Override target triple/arch/os/env (defaults to Cargo's `CARGO_CFG_TARGET_*` / `TARGET`).
    pub target: Option<TargetInfo>,
    /// Whether to print `cargo:rustc-link-*` and `cargo:rerun-if-changed=*` directives to stdout.
    pub emit_cargo_directives: bool,
}

impl Default for BuildOptions {
    fn default() -> Self {
        Self {
            expected_lock_sha256: None,
            out_dir: None,
            target: None,
            emit_cargo_directives: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct BuildOutput {
    pub spec_id: String,
    pub symbol_name: String,
    pub target: TargetInfo,
    pub static_lib: PathBuf,
    pub archive_sha256: String,
    pub lock_sha256: String,
    pub compiled_tiers: Vec<String>,
    pub ffi_rs_out: Option<PathBuf>,
}

/// Verify and compile a single `ivaldi.lock.json` bundle into a static archive in `OUT_DIR`.
pub fn build_lock_bundle(
    lock_path: &Path,
    options: BuildOptions,
) -> Result<BuildOutput, BuildError> {
    let bundle = load_and_verify_lock_bundle(lock_path, options.expected_lock_sha256.as_deref())?;
    let target = options.target.unwrap_or_else(TargetInfo::from_env);

    let out_root = match options.out_dir {
        Some(p) => p,
        None => PathBuf::from(env::var("OUT_DIR").map_err(|_| {
            "OUT_DIR not set; pass BuildOptions::out_dir outside build.rs".to_string()
        })?),
    };
    fs::create_dir_all(&out_root)
        .map_err(|e| format!("failed to create out_dir '{}': {e}", out_root.display()))?;

    let tc = discover_toolchain(&target)?;

    let active_tiers: Vec<&VerifiedTierSource> = bundle
        .tiers
        .iter()
        .filter(|t| tier_applicable_to_arch(&t.tier, &target.arch))
        .collect();
    if !active_tiers.iter().any(|t| t.tier == "generic") {
        return Err(BuildError::from(format!(
            "lockfile '{}' has no applicable `generic` tier for target arch '{}'",
            bundle.lock_path.display(),
            target.arch
        )));
    }

    // Isolated relative build staging directory inside `out_root`
    let stage_dir = out_root.join(format!("ivaldi_stage_{}", bundle.symbol_name));
    if stage_dir.exists() {
        let _ = fs::remove_dir_all(&stage_dir);
    }
    fs::create_dir_all(&stage_dir)
        .map_err(|e| format!("failed to create stage dir '{}': {e}", stage_dir.display()))?;

    let obj_ext = target.object_ext();
    let mut members: Vec<String> = Vec::with_capacity(active_tiers.len() + 1);
    let mut compiled_tiers: Vec<String> = Vec::with_capacity(active_tiers.len());

    // 1. Compile target-matched stateless runtime CPUID+XGETBV dispatcher under baseline `generic` ISA
    let disp_c = render_portable_dispatch_c(&bundle.symbol_name, &bundle.params, &active_tiers)?;
    let disp_src = "dispatch.c";
    let disp_obj = format!("dispatch.{obj_ext}");
    fs::write(stage_dir.join(disp_src), disp_c.as_bytes())
        .map_err(|e| format!("failed writing dispatch.c: {e}"))?;
    let disp_flags = flags_for_tier("generic", "ieee_strict", &[], &target, tc.cc_kind)?;
    compile_object(&tc, &stage_dir, disp_src, &disp_obj, &disp_flags)?;
    members.push(disp_obj);

    // 2. Compile each verified locked tier source from verified in-memory LF bytes (zero TOCTOU)
    for t in &active_tiers {
        let inner_name = format!("inner_{}.c", t.c_ident);
        let wrap_name = format!("tier_{}.c", t.c_ident);
        let obj_name = format!("tier_{}.{obj_ext}", t.c_ident);

        fs::write(stage_dir.join(&inner_name), &t.source_lf_bytes)
            .map_err(|e| format!("failed writing '{inner_name}': {e}"))?;
        let wrap_c = render_tier_wrapper_c(&bundle.symbol_name, &t.c_ident, &inner_name);
        fs::write(stage_dir.join(&wrap_name), wrap_c.as_bytes())
            .map_err(|e| format!("failed writing '{wrap_name}': {e}"))?;

        let t_flags = flags_for_tier(
            &t.tier,
            &bundle.math_mode,
            &bundle.extra_flags,
            &target,
            tc.cc_kind,
        )?;
        compile_object(&tc, &stage_dir, &wrap_name, &obj_name, &t_flags)?;
        members.push(obj_name);
        compiled_tiers.push(t.tier.clone());
    }

    // 3. Deterministically archive into `lib<sym>.a` (Unix/Win-GNU) or `<sym>.lib` (Win-MSVC)
    let archive_name = target.archive_filename(&bundle.symbol_name);
    create_static_archive(&tc, &target, &stage_dir, &archive_name, &members)?;
    let staged_archive = stage_dir.join(&archive_name);
    let final_archive = out_root.join(&archive_name);
    let archive_bytes = fs::read(&staged_archive)
        .map_err(|e| format!("failed reading archive '{}': {e}", staged_archive.display()))?;
    let archive_sha256 = sha256_hex(&archive_bytes);
    if final_archive.exists() {
        let _ = fs::remove_file(&final_archive);
    }
    fs::rename(&staged_archive, &final_archive).map_err(|e| {
        format!(
            "failed promoting archive '{}': {e}",
            final_archive.display()
        )
    })?;

    // 4. Copy generated Rust FFI bindings into `out_root` for `include!(concat!(env!("OUT_DIR"), "/..._ffi.rs"))`
    let mut ffi_rs_out = None;
    if let Some(ref ffi_src) = bundle.rust_ffi_path {
        if let Some(fname) = ffi_src.file_name() {
            let dst = out_root.join(fname);
            fs::copy(ffi_src, &dst)
                .map_err(|e| format!("failed copying FFI binding '{}': {e}", ffi_src.display()))?;
            ffi_rs_out = Some(dst);
        }
    }

    // 5. Emit Cargo link & rerun-if-changed directives
    if options.emit_cargo_directives {
        println!("cargo:rerun-if-changed={}", bundle.lock_path.display());
        for t in &bundle.tiers {
            println!("cargo:rerun-if-changed={}", t.source_path.display());
        }
        if let Some(ref ffi_src) = bundle.rust_ffi_path {
            println!("cargo:rerun-if-changed={}", ffi_src.display());
        }
        println!("cargo:rerun-if-env-changed=IVALDI_CC");
        println!("cargo:rerun-if-env-changed=CC");
        println!("cargo:rerun-if-env-changed=IVALDI_AR");
        println!("cargo:rerun-if-env-changed=AR");
        println!("cargo:rustc-link-search=native={}", out_root.display());
        println!("cargo:rustc-link-lib=static={}", bundle.symbol_name);
        if matches!(
            target.os.as_str(),
            "linux" | "freebsd" | "netbsd" | "openbsd" | "android"
        ) {
            println!("cargo:rustc-link-lib=m");
        }
    }

    Ok(BuildOutput {
        spec_id: bundle.spec_id,
        symbol_name: bundle.symbol_name,
        target,
        static_lib: final_archive,
        archive_sha256,
        lock_sha256: bundle.lock_sha256,
        compiled_tiers,
        ffi_rs_out,
    })
}

/// Verify and compile multiple `ivaldi.lock.json` bundles in one `build.rs` call.
pub fn build_lock_bundles(
    lock_paths: &[&Path],
    options: &BuildOptions,
) -> Result<Vec<BuildOutput>, BuildError> {
    let mut results = Vec::with_capacity(lock_paths.len());
    for &p in lock_paths {
        results.push(build_lock_bundle(p, options.clone())?);
    }
    Ok(results)
}
