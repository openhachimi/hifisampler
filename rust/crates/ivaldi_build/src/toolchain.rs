//! Cross-OS/Cross-Arch C compiler & static archiver discovery and ISA flag mapping.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetInfo {
    pub triple: String,
    pub arch: String, // "x86_64" | "aarch64" | ...
    pub os: String,   // "windows" | "linux" | "macos" | ...
    pub env: String,  // "gnu" | "msvc" | "" | ...
}

impl TargetInfo {
    /// Detect target from Cargo `build.rs` environment variables (falling back to host constants for `cargo test`).
    pub fn from_env() -> Self {
        let arch = env::var("CARGO_CFG_TARGET_ARCH")
            .unwrap_or_else(|_| std::env::consts::ARCH.to_string());
        let os =
            env::var("CARGO_CFG_TARGET_OS").unwrap_or_else(|_| std::env::consts::OS.to_string());
        let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_else(|_| {
            if cfg!(target_env = "msvc") {
                "msvc".to_string()
            } else if cfg!(target_env = "gnu") {
                "gnu".to_string()
            } else {
                String::new()
            }
        });
        let triple = env::var("TARGET").unwrap_or_else(|_| {
            match (os.as_str(), arch.as_str(), target_env.as_str()) {
                ("windows", "x86_64", "msvc") => "x86_64-pc-windows-msvc".to_string(),
                ("windows", "x86_64", _) => "x86_64-pc-windows-gnu".to_string(),
                ("windows", "aarch64", "msvc") => "aarch64-pc-windows-msvc".to_string(),
                ("macos", "aarch64", _) => "aarch64-apple-darwin".to_string(),
                ("macos", "x86_64", _) => "x86_64-apple-darwin".to_string(),
                ("linux", "aarch64", _) => "aarch64-unknown-linux-gnu".to_string(),
                ("linux", "x86_64", _) => "x86_64-unknown-linux-gnu".to_string(),
                _ => format!("{arch}-unknown-{os}"),
            }
        });
        Self {
            triple,
            arch,
            os,
            env: target_env,
        }
    }

    pub fn is_windows(&self) -> bool {
        self.os == "windows"
    }

    pub fn is_msvc(&self) -> bool {
        self.os == "windows" && self.env == "msvc"
    }

    pub fn is_macos(&self) -> bool {
        self.os == "macos"
    }

    pub fn archive_filename(&self, symbol_name: &str) -> String {
        if self.is_msvc() {
            format!("{symbol_name}.lib")
        } else {
            format!("lib{symbol_name}.a")
        }
    }

    /// Map Rust target triple into Clang's canonical `--target=` triple.
    pub fn clang_target_triple(&self) -> String {
        match self.triple.as_str() {
            "x86_64-pc-windows-gnu" => "x86_64-w64-windows-gnu".to_string(),
            "aarch64-pc-windows-gnu" => "aarch64-w64-windows-gnu".to_string(),
            "aarch64-apple-darwin" => "arm64-apple-darwin".to_string(),
            other => other.to_string(),
        }
    }

    pub fn object_ext(&self) -> &'static str {
        if self.is_msvc() {
            "obj"
        } else {
            "o"
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompilerKind {
    Clang,
    Gcc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArchiverKind {
    LlvmAr,
    GnuAr,
    AppleLibtool,
    BsdAr,
    MsvcLib,
}

#[derive(Debug, Clone)]
pub struct DetectedToolchain {
    pub cc: PathBuf,
    pub cc_kind: CompilerKind,
    pub ar: PathBuf,
    pub ar_kind: ArchiverKind,
}

fn probe_program(prog: &Path, arg: &str) -> Option<String> {
    let out = Command::new(prog).arg(arg).output().ok()?;
    let mut text = String::from_utf8_lossy(&out.stdout).to_string();
    text.push('\n');
    text.push_str(&String::from_utf8_lossy(&out.stderr));
    if out.status.success() || !text.trim().is_empty() {
        Some(text)
    } else {
        None
    }
}

fn classify_compiler(prog: &Path) -> Option<CompilerKind> {
    let ver = probe_program(prog, "--version")?;
    let lower = ver.to_ascii_lowercase();
    if lower.contains("clang") {
        Some(CompilerKind::Clang)
    } else if lower.contains("gcc") || lower.contains("free software foundation") {
        Some(CompilerKind::Gcc)
    } else {
        None
    }
}

fn classify_archiver(prog: &Path, target: &TargetInfo) -> Option<ArchiverKind> {
    let fname = prog
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if fname == "libtool" && target.is_macos() {
        if probe_program(prog, "-V").is_some() {
            return Some(ArchiverKind::AppleLibtool);
        }
        return None;
    }
    if fname == "lib.exe" || fname == "lib" {
        if probe_program(prog, "/?").is_some() {
            return Some(ArchiverKind::MsvcLib);
        }
        return None;
    }
    if fname.contains("llvm-ar") {
        if probe_program(prog, "--version").is_some() {
            return Some(ArchiverKind::LlvmAr);
        }
        return None;
    }
    if let Some(ver) = probe_program(prog, "--version") {
        let lower = ver.to_ascii_lowercase();
        if lower.contains("llvm") {
            return Some(ArchiverKind::LlvmAr);
        }
        if lower.contains("gnu") {
            return Some(ArchiverKind::GnuAr);
        }
    }
    // macOS BSD `ar` exits non-zero on `--version` / no-args and prints `usage:  ar ...`
    if target.is_macos() && fname == "ar" {
        if let Ok(out) = Command::new(prog).output() {
            let combined = format!(
                "{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            )
            .to_ascii_lowercase();
            if combined.contains("usage:") && combined.contains("ar") {
                return Some(ArchiverKind::BsdAr);
            }
        }
    }
    None
}

fn windows_clang_fallback_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    paths.push(PathBuf::from(r"C:\Program Files\LLVM\bin\clang.exe"));
    for year in ["2022", "2025", "2019"] {
        for edition in ["Enterprise", "Professional", "Community", "BuildTools"] {
            paths.push(PathBuf::from(format!(
                r"C:\Program Files\Microsoft Visual Studio\{year}\{edition}\VC\Tools\Llvm\x64\bin\clang.exe"
            )));
            paths.push(PathBuf::from(format!(
                r"C:\Program Files (x86)\Microsoft Visual Studio\{year}\{edition}\VC\Tools\Llvm\x64\bin\clang.exe"
            )));
        }
    }
    paths
}

fn windows_llvm_ar_fallback_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    paths.push(PathBuf::from(r"C:\Program Files\LLVM\bin\llvm-ar.exe"));
    for year in ["2022", "2025", "2019"] {
        for edition in ["Enterprise", "Professional", "Community", "BuildTools"] {
            paths.push(PathBuf::from(format!(
                r"C:\Program Files\Microsoft Visual Studio\{year}\{edition}\VC\Tools\Llvm\x64\bin\llvm-ar.exe"
            )));
            paths.push(PathBuf::from(format!(
                r"C:\Program Files (x86)\Microsoft Visual Studio\{year}\{edition}\VC\Tools\Llvm\x64\bin\llvm-ar.exe"
            )));
        }
    }
    paths
}

pub fn discover_toolchain(target: &TargetInfo) -> Result<DetectedToolchain, String> {
    // Fail closed if explicit `IVALDI_CC` is set and unusable (never silently fall back)
    let (cc, cc_kind) = if let Ok(v) = env::var("IVALDI_CC") {
        let trimmed = v.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            let kind = classify_compiler(&p).ok_or_else(|| {
                format!("explicit IVALDI_CC='{trimmed}' is not an executable Clang/GCC compiler")
            })?;
            if target.is_msvc() && kind != CompilerKind::Clang {
                return Err(format!(
                    "explicit IVALDI_CC='{trimmed}' is not Clang (Windows MSVC target requires Clang)"
                ));
            }
            (p, kind)
        } else {
            discover_default_cc(target)?
        }
    } else {
        discover_default_cc(target)?
    };

    // Fail closed if explicit `IVALDI_AR` is set and unusable
    let (ar, ar_kind) = if let Ok(v) = env::var("IVALDI_AR") {
        let trimmed = v.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            let kind = classify_archiver(&p, target).ok_or_else(|| {
                format!("explicit IVALDI_AR='{trimmed}' is not a supported archiver (`llvm-ar`, `ar`, `libtool`, or `lib.exe`)")
            })?;
            (p, kind)
        } else {
            discover_default_ar(&cc, target)?
        }
    } else {
        discover_default_ar(&cc, target)?
    };

    Ok(DetectedToolchain {
        cc,
        cc_kind,
        ar,
        ar_kind,
    })
}

fn discover_default_cc(target: &TargetInfo) -> Result<(PathBuf, CompilerKind), String> {
    let mut cc_candidates: Vec<PathBuf> = Vec::new();
    if let Ok(v) = env::var("CC") {
        if !v.trim().is_empty() {
            cc_candidates.push(PathBuf::from(v.trim()));
        }
    }
    // Always prefer clang (supports `--target=...` & exact Ivaldi flags across all OSes)
    cc_candidates.push(PathBuf::from("clang"));
    if target.is_windows() {
        cc_candidates.extend(windows_clang_fallback_paths());
    }
    if !target.is_msvc() {
        cc_candidates.push(PathBuf::from("cc"));
        cc_candidates.push(PathBuf::from("gcc"));
    }

    for cand in cc_candidates {
        if let Some(kind) = classify_compiler(&cand) {
            if target.is_msvc() && kind != CompilerKind::Clang {
                continue;
            }
            return Ok((cand, kind));
        }
    }
    Err(if target.is_msvc() {
        "No Clang compiler found for Windows MSVC target (install LLVM/Clang or set IVALDI_CC)"
            .to_string()
    } else {
        "No compatible C compiler (`clang`, `cc`, or `gcc`) found on PATH (or set IVALDI_CC)"
            .to_string()
    })
}

fn discover_default_ar(cc: &Path, target: &TargetInfo) -> Result<(PathBuf, ArchiverKind), String> {
    let mut ar_candidates: Vec<PathBuf> = Vec::new();
    if let Ok(v) = env::var("AR") {
        if !v.trim().is_empty() {
            ar_candidates.push(PathBuf::from(v.trim()));
        }
    }
    // Check sibling `llvm-ar` next to discovered `clang` first
    if let Some(parent) = cc.parent() {
        if !parent.as_os_str().is_empty() {
            let sib = parent.join(if cfg!(windows) {
                "llvm-ar.exe"
            } else {
                "llvm-ar"
            });
            if sib.is_file() {
                ar_candidates.push(sib);
            }
        }
    }
    ar_candidates.push(PathBuf::from("llvm-ar"));
    if target.is_windows() {
        ar_candidates.extend(windows_llvm_ar_fallback_paths());
    }
    if target.is_msvc() {
        ar_candidates.push(PathBuf::from("lib.exe"));
    } else if target.is_macos() {
        ar_candidates.push(PathBuf::from("/usr/bin/libtool"));
        ar_candidates.push(PathBuf::from("ar"));
    } else {
        ar_candidates.push(PathBuf::from("ar"));
    }

    for cand in ar_candidates {
        if let Some(kind) = classify_archiver(&cand, target) {
            return Ok((cand, kind));
        }
    }
    Err("No compatible static archiver (`llvm-ar`, `ar`, `libtool`, or `lib.exe`) found (or set IVALDI_AR)".to_string())
}

/// Filter locked tiers down to those supported by `target.arch`.
pub fn tier_applicable_to_arch(tier_name: &str, arch: &str) -> bool {
    match arch {
        "x86_64" => matches!(tier_name, "generic" | "x86-64-v3" | "x86-64-v4"),
        _ => tier_name == "generic",
    }
}

/// Build strict per-tier compiler flags that NEVER escalate beyond `tier_name`.
pub fn flags_for_tier(
    tier_name: &str,
    math_mode: &str,
    extra_flags: &[String],
    target: &TargetInfo,
    cc_kind: CompilerKind,
) -> Result<Vec<String>, String> {
    let mut flags: Vec<String> = vec!["-O3".to_string()];

    // Always pass canonical `--target=` to Clang so MSVC vs GNU and cross-compilation never mismatch host defaults
    if cc_kind == CompilerKind::Clang {
        flags.push(format!("--target={}", target.clang_target_triple()));
    }

    // Reproducibility & PIC hygiene
    flags.push("-fno-ident".to_string());
    flags.push("-ffile-prefix-map=.=.".to_string());
    if target.is_windows() {
        if cc_kind == CompilerKind::Clang {
            flags.push("-mno-incremental-linker-compatible".to_string());
        }
    } else {
        flags.push("-fPIC".to_string());
    }

    // Strict ISA tier ceiling flags
    let allow_fma = match (target.arch.as_str(), tier_name) {
        ("x86_64", "generic") => {
            for f in [
                "-march=x86-64",
                "-mno-sse3",
                "-mno-ssse3",
                "-mno-sse4.1",
                "-mno-sse4.2",
                "-mno-avx",
                "-mno-avx2",
                "-mno-avx512f",
                "-mno-fma",
                "-mno-bmi",
                "-mno-bmi2",
                "-mno-f16c",
                "-mno-lzcnt",
                "-mno-popcnt",
            ] {
                flags.push(f.to_string());
            }
            false
        }
        ("x86_64", "x86-64-v3") => {
            for f in [
                "-march=x86-64-v3",
                "-mno-avx512f",
                "-mno-avx512vl",
                "-mno-avx512bw",
                "-mno-avx512dq",
                "-mno-avx512cd",
            ] {
                flags.push(f.to_string());
            }
            true
        }
        ("x86_64", "x86-64-v4") => {
            for f in [
                "-march=x86-64-v4",
                "-mno-avx512vbmi",
                "-mno-avx512vbmi2",
                "-mno-avx512vnni",
                "-mno-avx512bitalg",
                "-mno-avx512vpopcntdq",
                "-mno-avx512vp2intersect",
                "-mno-gfni",
                "-mno-vaes",
                "-mno-vpclmulqdq",
            ] {
                flags.push(f.to_string());
            }
            true
        }
        ("aarch64", "generic") => {
            if !target.is_macos() {
                flags.push("-march=armv8-a".to_string());
            }
            false
        }
        (_, "generic") => false,
        (arch, t) => return Err(format!("tier '{t}' is not supported on arch '{arch}'")),
    };

    // Math mode flags (mirroring `compiler_swarm/portability.py`)
    let mut saw_no_math_errno = false;
    let mut saw_fma_in_extra = false;
    for raw in extra_flags {
        match raw.as_str() {
            "-fno-math-errno" => saw_no_math_errno = true,
            "-mfma" => saw_fma_in_extra = true,
            _ => {}
        }
    }

    match math_mode {
        "ieee_strict" => {
            if saw_no_math_errno {
                flags.push("-fno-math-errno".to_string());
            }
            flags.push("-fno-fast-math".to_string());
            if saw_fma_in_extra && allow_fma && target.arch == "x86_64" {
                flags.push("-mfma".to_string());
            }
            flags.push("-ffp-contract=off".to_string());
        }
        "fma_fast" => {
            if allow_fma && target.arch == "x86_64" {
                flags.push("-mfma".to_string());
            }
            flags.push("-ffp-contract=fast".to_string());
            flags.push("-fno-math-errno".to_string());
        }
        other => return Err(format!("unsupported math_mode '{other}'")),
    }

    Ok(flags)
}

/// Compile a single C translation unit inside `work_dir` using relative filenames for reproducible object paths.
pub fn compile_object(
    tc: &DetectedToolchain,
    work_dir: &Path,
    src_rel: &str,
    obj_rel: &str,
    flags: &[String],
) -> Result<(), String> {
    let out = Command::new(&tc.cc)
        .current_dir(work_dir)
        .arg("-c")
        .args(flags)
        .arg(src_rel)
        .arg("-o")
        .arg(obj_rel)
        .output()
        .map_err(|e| format!("failed to spawn C compiler '{}': {e}", tc.cc.display()))?;

    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        return Err(format!(
            "C compilation of '{src_rel}' failed (exit {:?}):\n{stderr}\n{stdout}",
            out.status.code()
        ));
    }
    if !work_dir.join(obj_rel).is_file() {
        return Err(format!(
            "compiler succeeded but did not produce '{obj_rel}'"
        ));
    }
    Ok(())
}

/// Archive compiled objects into a deterministic static library (`.a` or `.lib`).
pub fn create_static_archive(
    tc: &DetectedToolchain,
    target: &TargetInfo,
    work_dir: &Path,
    archive_name: &str,
    members: &[String],
) -> Result<(), String> {
    let archive_path = work_dir.join(archive_name);
    if archive_path.exists() {
        let _ = std::fs::remove_file(&archive_path);
    }

    let mut cmd = Command::new(&tc.ar);
    cmd.current_dir(work_dir);
    match tc.ar_kind {
        ArchiverKind::LlvmAr => {
            if target.is_msvc() {
                cmd.arg("--format=coff");
            }
            cmd.arg("rcsD").arg(archive_name).args(members);
        }
        ArchiverKind::GnuAr => {
            cmd.arg("rcsD").arg(archive_name).args(members);
        }
        ArchiverKind::AppleLibtool => {
            cmd.arg("-static")
                .arg("-D")
                .arg("-o")
                .arg(archive_name)
                .args(members);
        }
        ArchiverKind::BsdAr => {
            cmd.arg("rcs").arg(archive_name).args(members);
        }
        ArchiverKind::MsvcLib => {
            cmd.arg("/NOLOGO")
                .arg(format!("/OUT:{archive_name}"))
                .args(members);
        }
    }

    let out = cmd
        .output()
        .map_err(|e| format!("failed to spawn archiver '{}': {e}", tc.ar.display()))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        return Err(format!(
            "static archive creation '{archive_name}' failed (exit {:?}):\n{stderr}\n{stdout}",
            out.status.code()
        ));
    }
    if !archive_path.is_file() {
        return Err(format!(
            "archiver succeeded but did not produce '{archive_name}'"
        ));
    }
    Ok(())
}
