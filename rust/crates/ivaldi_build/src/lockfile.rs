//! Strict `ivaldi.lock/v1` parser, SHA-256 tamper verifier, path containment guard, and C codegen.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Component, Path, PathBuf};

use crate::json::{parse_json, JsonValue};
use crate::sha256::{is_valid_sha256_hex, normalize_lf, sha256_hex};

pub const LOCK_SCHEMA: &str = "ivaldi.lock/v1";

#[derive(Debug, Clone)]
pub struct ParamMeta {
    pub name: String,
    pub kind: String,      // "buffer" | "scalar"
    pub dtype: String,     // "i8".."u64", "f32", "f64"
    pub direction: String, // "in" | "out" | "inout"
}

impl ParamMeta {
    pub fn c_param_decl(&self) -> Result<String, String> {
        let c_ty = match self.dtype.as_str() {
            "i8" => "int8_t",
            "u8" => "uint8_t",
            "i16" => "int16_t",
            "u16" => "uint16_t",
            "i32" => "int32_t",
            "u32" => "uint32_t",
            "i64" => "int64_t",
            "u64" => "uint64_t",
            "f32" => "float",
            "f64" => "double",
            other => {
                return Err(format!(
                    "unsupported dtype '{other}' on param '{}'",
                    self.name
                ))
            }
        };
        match (self.kind.as_str(), self.direction.as_str()) {
            ("buffer", "in") => Ok(format!("const {c_ty}* {}", self.name)),
            ("buffer", "out" | "inout") => Ok(format!("{c_ty}* {}", self.name)),
            ("scalar", "in") => Ok(format!("{c_ty} {}", self.name)),
            ("scalar", "out" | "inout") => Ok(format!("{c_ty}* {}", self.name)),
            (k, d) => Err(format!(
                "unsupported param kind/direction ({k}, {d}) on '{}'",
                self.name
            )),
        }
    }
}

#[derive(Debug, Clone)]
pub struct VerifiedTierSource {
    pub tier: String,
    pub level: i32,
    pub c_ident: String,
    pub source_relpath: String,
    pub source_path: PathBuf,
    pub source_sha256: String,
    /// Verified LF-canonical C source bytes read once from disk (zero TOCTOU).
    pub source_lf_bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct VerifiedLockBundle {
    pub bundle_dir: PathBuf,
    pub lock_path: PathBuf,
    pub lock_sha256: String,
    pub spec_id: String,
    pub symbol_name: String,
    pub math_mode: String,
    pub extra_flags: Vec<String>,
    pub params: Vec<ParamMeta>,
    pub rust_ffi_path: Option<PathBuf>,
    pub header_path: Option<PathBuf>,
    pub tiers: Vec<VerifiedTierSource>,
}

pub fn is_valid_c_ident(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Resolve a lockfile relative path strictly inside `bundle_dir` (blocking `..`, absolute paths, and symlink escapes).
pub fn resolve_contained_relpath(
    bundle_dir: &Path,
    rel: &str,
    label: &str,
) -> Result<PathBuf, String> {
    if rel.is_empty() || rel.contains('\\') {
        return Err(format!(
            "lockfile {label} must be a non-empty POSIX relative path, got '{rel}'"
        ));
    }
    let rel_path = Path::new(rel);
    if rel_path.is_absolute() {
        return Err(format!(
            "lockfile {label} must be relative inside bundle dir, got '{rel}'"
        ));
    }
    for comp in rel_path.components() {
        match comp {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!("lockfile {label} path traversal blocked: '{rel}'"));
            }
        }
    }
    let canonical_base = fs::canonicalize(bundle_dir).map_err(|e| {
        format!(
            "cannot canonicalize bundle dir '{}': {e}",
            bundle_dir.display()
        )
    })?;
    let candidate = bundle_dir.join(rel_path);
    let canonical_target = fs::canonicalize(&candidate).map_err(|e| {
        format!(
            "locked {label} missing or unreadable ('{}'): {e}",
            candidate.display()
        )
    })?;
    if !canonical_target.starts_with(&canonical_base) {
        return Err(format!(
            "lockfile {label} symlink/path escape blocked: '{}' escapes '{}'",
            canonical_target.display(),
            canonical_base.display()
        ));
    }
    Ok(canonical_target)
}

/// Parse and verify an `ivaldi.lock.json` file and every locked tier C source (read-once, zero TOCTOU).
pub fn load_and_verify_lock_bundle(
    lock_path: &Path,
    expected_lock_sha256: Option<&str>,
) -> Result<VerifiedLockBundle, String> {
    let canonical_lock = fs::canonicalize(lock_path)
        .map_err(|e| format!("cannot read lockfile '{}': {e}", lock_path.display()))?;
    let bundle_dir = canonical_lock
        .parent()
        .ok_or_else(|| "lockfile has no parent directory".to_string())?
        .to_path_buf();

    let raw_lock = fs::read(&canonical_lock)
        .map_err(|e| format!("failed reading '{}': {e}", canonical_lock.display()))?;
    let lf_lock = normalize_lf(&raw_lock);
    let lock_sha256 = sha256_hex(&lf_lock);

    if let Some(pin_raw) = expected_lock_sha256 {
        let pin = pin_raw.trim().to_ascii_lowercase();
        if !is_valid_sha256_hex(&pin) || pin != lock_sha256 {
            return Err(format!(
                "lockfile SHA-256 pin mismatch for '{}': expected '{}', got '{}'",
                canonical_lock.display(),
                pin_raw,
                lock_sha256
            ));
        }
    }

    let lock_text = String::from_utf8(lf_lock).map_err(|e| {
        format!(
            "lockfile '{}' is not valid UTF-8: {e}",
            canonical_lock.display()
        )
    })?;
    let root = parse_json(&lock_text)
        .map_err(|e| format!("failed parsing JSON '{}': {e}", canonical_lock.display()))?;

    let schema = root
        .get("schema")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| "lockfile missing string 'schema'".to_string())?;
    if schema != LOCK_SCHEMA {
        return Err(format!(
            "unsupported lockfile schema '{schema}'; expected '{LOCK_SCHEMA}'"
        ));
    }

    let spec_id = root
        .get("spec_id")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "lockfile missing 'spec_id'".to_string())?
        .to_string();

    let symbol_name = root
        .get("symbol_name")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| "lockfile missing 'symbol_name'".to_string())?
        .to_string();
    if !is_valid_c_ident(&symbol_name) {
        return Err(format!("invalid C identifier symbol_name '{symbol_name}'"));
    }

    let spec_snapshot = root
        .get("spec_snapshot")
        .ok_or_else(|| "lockfile missing 'spec_snapshot'".to_string())?;
    let params_arr = spec_snapshot
        .get("params")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| "lockfile 'spec_snapshot.params' must be an array".to_string())?;

    let mut params = Vec::with_capacity(params_arr.len());
    for (idx, item) in params_arr.iter().enumerate() {
        let name = item
            .get("name")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| format!("spec_snapshot.params[{idx}] missing 'name'"))?
            .to_string();
        if !is_valid_c_ident(&name) {
            return Err(format!("invalid C identifier param name '{name}'"));
        }
        let kind = item
            .get("kind")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| format!("param '{name}' missing 'kind'"))?
            .to_string();
        let dtype = item
            .get("dtype")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| format!("param '{name}' missing 'dtype'"))?
            .to_string();
        let direction = item
            .get("direction")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| format!("param '{name}' missing 'direction'"))?
            .to_string();
        let pm = ParamMeta {
            name,
            kind,
            dtype,
            direction,
        };
        // Validate C declaration syntax upfront
        let _ = pm.c_param_decl()?;
        params.push(pm);
    }

    let compile_profile = spec_snapshot.get("compile_profile");
    let math_mode = compile_profile
        .and_then(|cp| cp.get("math_mode"))
        .and_then(JsonValue::as_str)
        .unwrap_or("ieee_strict")
        .to_string();
    if !matches!(math_mode.as_str(), "ieee_strict" | "fma_fast") {
        return Err(format!(
            "unsupported compile_profile.math_mode '{math_mode}'"
        ));
    }
    let mut extra_flags = Vec::new();
    if let Some(arr) = compile_profile
        .and_then(|cp| cp.get("extra_flags"))
        .and_then(JsonValue::as_array)
    {
        for f in arr {
            if let Some(s) = f.as_str() {
                for tok in s.split_whitespace() {
                    extra_flags.push(tok.to_string());
                }
            }
        }
    }

    let tiers_arr = root
        .get("tiers")
        .and_then(JsonValue::as_array)
        .filter(|a| !a.is_empty())
        .ok_or_else(|| "lockfile 'tiers' must be a non-empty array".to_string())?;

    let mut seen_tiers = BTreeSet::new();
    let mut seen_levels = BTreeSet::new();
    let mut tiers = Vec::with_capacity(tiers_arr.len());
    for (idx, t_val) in tiers_arr.iter().enumerate() {
        let tier = t_val
            .get("tier")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| format!("tiers[{idx}] missing 'tier'"))?
            .to_string();
        if !seen_tiers.insert(tier.clone()) {
            return Err(format!("duplicate tier entry '{tier}' in lockfile"));
        }
        let level_i64 = t_val
            .get("level")
            .and_then(JsonValue::as_i64)
            .ok_or_else(|| format!("tiers[{idx}] ('{tier}') missing integer 'level'"))?;
        let level = i32::try_from(level_i64)
            .map_err(|_| format!("tier '{tier}' level out of range: {level_i64}"))?;
        if !seen_levels.insert(level) {
            return Err(format!("duplicate tier level {level} in lockfile"));
        }
        let c_ident = t_val
            .get("c_ident")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| format!("tier '{tier}' missing 'c_ident'"))?
            .to_string();
        if !is_valid_c_ident(&c_ident) {
            return Err(format!("invalid c_ident '{c_ident}' for tier '{tier}'"));
        }
        let valid_canonical = matches!(
            (tier.as_str(), level, c_ident.as_str()),
            ("generic", 1, "generic")
                | ("x86-64-v3", 3, "x86_64_v3")
                | ("x86-64-v4", 4, "x86_64_v4")
        );
        if !valid_canonical {
            return Err(format!(
                "non-canonical tier tuple (tier='{tier}', level={level}, c_ident='{c_ident}')"
            ));
        }
        let source_relpath = t_val
            .get("source_relpath")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| format!("tier '{tier}' missing 'source_relpath'"))?
            .to_string();
        let expected_sha = t_val
            .get("source_sha256")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| format!("tier '{tier}' missing 'source_sha256'"))?
            .to_ascii_lowercase();
        if !is_valid_sha256_hex(&expected_sha) {
            return Err(format!(
                "tier '{tier}' has invalid source_sha256 '{expected_sha}'"
            ));
        }

        let source_path = resolve_contained_relpath(
            &bundle_dir,
            &source_relpath,
            &format!("tier '{tier}' source"),
        )?;
        let raw_src = fs::read(&source_path)
            .map_err(|e| format!("failed reading '{}': {e}", source_path.display()))?;
        let lf_src = normalize_lf(&raw_src);
        let actual_sha = sha256_hex(&lf_src);
        if actual_sha != expected_sha {
            return Err(format!(
                "source SHA-256 tamper/mismatch for tier '{tier}' ('{}'): expected {expected_sha}, got {actual_sha}",
                source_path.display()
            ));
        }

        tiers.push(VerifiedTierSource {
            tier,
            level,
            c_ident,
            source_relpath,
            source_path,
            source_sha256: actual_sha,
            source_lf_bytes: lf_src,
        });
    }

    if !seen_tiers.contains("generic") {
        return Err("lockfile missing mandatory 'generic' baseline tier".to_string());
    }
    tiers.sort_by_key(|t| t.level);

    let rust_ffi_path = match root.get("rust_ffi_file").and_then(JsonValue::as_str) {
        Some(rel) if !rel.is_empty() => Some(resolve_contained_relpath(
            &bundle_dir,
            rel,
            "rust_ffi_file",
        )?),
        _ => None,
    };
    let header_path = match root.get("header_file").and_then(JsonValue::as_str) {
        Some(rel) if !rel.is_empty() => {
            Some(resolve_contained_relpath(&bundle_dir, rel, "header_file")?)
        }
        _ => None,
    };

    Ok(VerifiedLockBundle {
        bundle_dir,
        lock_path: canonical_lock,
        lock_sha256,
        spec_id,
        symbol_name,
        math_mode,
        extra_flags,
        params,
        rust_ffi_path,
        header_path,
        tiers,
    })
}

pub fn render_portable_export_preamble() -> &'static str {
    concat!(
        "#ifndef IVALDI_EXPORT\n",
        "#if defined(_WIN32) || defined(__CYGWIN__)\n",
        "#  if defined(IVALDI_STATIC_OBJECT)\n",
        "#    define IVALDI_EXPORT\n",
        "#  else\n",
        "#    define IVALDI_EXPORT __declspec(dllexport)\n",
        "#  endif\n",
        "#elif defined(__GNUC__) || defined(__clang__)\n",
        "#  define IVALDI_EXPORT __attribute__((visibility(\"default\")))\n",
        "#else\n",
        "#  define IVALDI_EXPORT\n",
        "#endif\n",
        "#endif\n",
    )
}

pub fn render_tier_wrapper_c(symbol_name: &str, c_ident: &str, inner_filename: &str) -> String {
    format!(
        "/* Auto-generated Ivaldi portable ISA tier translation unit wrapper */\n\
         #define IVALDI_STATIC_OBJECT 1\n\
         {preamble}\
         #define {sym} {sym}_ivaldi_{ident}\n\
         #include \"{inner}\"\n",
        preamble = render_portable_export_preamble(),
        sym = symbol_name,
        ident = c_ident,
        inner = inner_filename,
    )
}

/// Generate a 100% `.bss`/`.data`-free runtime CPUID+XGETBV dispatcher matching ONLY `active_tiers`.
///
/// Crucially, when compiling an `x86_64`-authored lockfile on `aarch64` (e.g., Apple Silicon or Linux ARM64),
/// `active_tiers` contains ONLY `generic`, so the dispatcher references zero `x86_64_v3`/`v4` symbols!
pub fn render_portable_dispatch_c(
    symbol_name: &str,
    params: &[ParamMeta],
    active_tiers: &[&VerifiedTierSource],
) -> Result<String, String> {
    let has_generic = active_tiers.iter().any(|t| t.level == 1);
    if !has_generic {
        return Err("active_tiers must include baseline `generic` (level 1)".to_string());
    }
    let has_v3 = active_tiers.iter().any(|t| t.level == 3);
    let has_v4 = active_tiers.iter().any(|t| t.level == 4);

    let mut decl_parts = Vec::with_capacity(params.len());
    let mut name_parts = Vec::with_capacity(params.len());
    for p in params {
        decl_parts.push(p.c_param_decl()?);
        name_parts.push(p.name.as_str());
    }
    let param_decls = if decl_parts.is_empty() {
        "void".to_string()
    } else {
        decl_parts.join(", ")
    };
    let param_names = name_parts.join(", ");
    let call_tier_decls = if decl_parts.is_empty() {
        "int32_t ivaldi_requested_tier".to_string()
    } else {
        format!("int32_t ivaldi_requested_tier, {param_decls}")
    };

    let mut out = String::with_capacity(3072);
    out.push_str(
        "/* Auto-generated Ivaldi Zero-Dependency Cross-Device Runtime ISA Dispatcher */\n",
    );
    out.push_str("#include <stdint.h>\n");
    out.push_str("#define IVALDI_STATIC_OBJECT 1\n");
    out.push_str(render_portable_export_preamble());
    out.push('\n');

    for t in active_tiers {
        out.push_str(&format!(
            "extern int32_t {symbol_name}_ivaldi_{}({param_decls});\n",
            t.c_ident
        ));
    }

    out.push('\n');
    if has_v3 || has_v4 {
        out.push_str(concat!(
            "#if defined(__x86_64__) || defined(_M_X64)\n",
            "#if defined(_MSC_VER) && !defined(__clang__) && !defined(__GNUC__)\n",
            "#include <intrin.h>\n",
            "static __inline void ivaldi_cpuid_query(uint32_t leaf, uint32_t subleaf, uint32_t out[4]) {\n",
            "    int regs[4];\n",
            "    __cpuidex(regs, (int)leaf, (int)subleaf);\n",
            "    out[0] = (uint32_t)regs[0];\n",
            "    out[1] = (uint32_t)regs[1];\n",
            "    out[2] = (uint32_t)regs[2];\n",
            "    out[3] = (uint32_t)regs[3];\n",
            "}\n",
            "static __inline uint64_t ivaldi_xgetbv_query(uint32_t idx) {\n",
            "    return (uint64_t)_xgetbv((unsigned int)idx);\n",
            "}\n",
            "#else\n",
            "static inline void ivaldi_cpuid_query(uint32_t leaf, uint32_t subleaf, uint32_t out[4]) {\n",
            "    __asm__ __volatile__(\"cpuid\"\n",
            "                         : \"=a\"(out[0]), \"=b\"(out[1]), \"=c\"(out[2]), \"=d\"(out[3])\n",
            "                         : \"a\"(leaf), \"c\"(subleaf));\n",
            "}\n",
            "static inline uint64_t ivaldi_xgetbv_query(uint32_t idx) {\n",
            "    uint32_t eax, edx;\n",
            "    __asm__ __volatile__(\"xgetbv\" : \"=a\"(eax), \"=d\"(edx) : \"c\"(idx));\n",
            "    return ((uint64_t)edx << 32) | eax;\n",
            "}\n",
            "#endif\n",
            "static inline int32_t ivaldi_detect_host_tier(void) {\n",
            "    uint32_t r0[4];\n",
            "    ivaldi_cpuid_query(0u, 0u, r0);\n",
            "    if (r0[0] < 7u) return 1;\n",
            "    uint32_t r1[4];\n",
            "    ivaldi_cpuid_query(1u, 0u, r1);\n",
            "    const uint32_t need_ecx1 = (1u << 27) | (1u << 28) | (1u << 12) | (1u << 22) | (1u << 29) | (1u << 23) | (1u << 20);\n",
            "    if ((r1[2] & need_ecx1) != need_ecx1) return 1;\n",
            "    const uint64_t xcr0 = ivaldi_xgetbv_query(0u);\n",
            "    if ((xcr0 & 0x6ULL) != 0x6ULL) return 1;\n",
            "    uint32_t r7[4];\n",
            "    ivaldi_cpuid_query(7u, 0u, r7);\n",
            "    const uint32_t need_ebx7_v3 = (1u << 3) | (1u << 5) | (1u << 8);\n",
            "    if ((r7[1] & need_ebx7_v3) != need_ebx7_v3) return 1;\n",
            "    uint32_t r_ext[4];\n",
            "    ivaldi_cpuid_query(0x80000000u, 0u, r_ext);\n",
            "    if (r_ext[0] < 0x80000001u) return 1;\n",
            "    ivaldi_cpuid_query(0x80000001u, 0u, r_ext);\n",
            "    if ((r_ext[2] & (1u << 5)) == 0u) return 1;\n",
        ));
        if has_v4 {
            out.push_str(concat!(
                "    const uint32_t need_ebx7_v4 = (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31);\n",
                "    if (((r7[1] & need_ebx7_v4) == need_ebx7_v4) && ((xcr0 & 0xE6ULL) == 0xE6ULL)) {\n",
                "        return 4;\n",
                "    }\n",
            ));
        }
        if has_v3 {
            out.push_str("    return 3;\n");
        } else {
            out.push_str("    return 1;\n");
        }
        out.push_str("}\n#else\nstatic inline int32_t ivaldi_detect_host_tier(void) { return 1; }\n#endif\n\n");
    } else {
        out.push_str("static inline int32_t ivaldi_detect_host_tier(void) { return 1; }\n\n");
    }

    out.push_str(&format!(
        "IVALDI_EXPORT int32_t {symbol_name}_ivaldi_tier_level(void) {{\n    return ivaldi_detect_host_tier();\n}}\n\n"
    ));

    out.push_str(&format!(
        "IVALDI_EXPORT int32_t {symbol_name}_ivaldi_call_tier({call_tier_decls}) {{\n\
         \x20   const int32_t host_max = ivaldi_detect_host_tier();\n\
         \x20   if (ivaldi_requested_tier > host_max) {{\n\
         \x20       return -2;\n\
         \x20   }}\n"
    ));
    if has_v4 {
        out.push_str(&format!(
            "    if (ivaldi_requested_tier == 4) return {symbol_name}_ivaldi_x86_64_v4({param_names});\n"
        ));
    }
    if has_v3 {
        out.push_str(&format!(
            "    if (ivaldi_requested_tier == 3) return {symbol_name}_ivaldi_x86_64_v3({param_names});\n"
        ));
    }
    out.push_str(&format!(
        "    if (ivaldi_requested_tier == 1) return {symbol_name}_ivaldi_generic({param_names});\n\
         \x20   return -2;\n\
         }}\n\n"
    ));

    out.push_str(&format!(
        "IVALDI_EXPORT int32_t {symbol_name}({param_decls}) {{\n\
         \x20   const int32_t tier = ivaldi_detect_host_tier();\n"
    ));
    if has_v4 {
        out.push_str(&format!(
            "    if (tier >= 4) return {symbol_name}_ivaldi_x86_64_v4({param_names});\n"
        ));
    }
    if has_v3 {
        out.push_str(&format!(
            "    if (tier >= 3) return {symbol_name}_ivaldi_x86_64_v3({param_names});\n"
        ));
    }
    out.push_str(&format!(
        "    return {symbol_name}_ivaldi_generic({param_names});\n\
         }}\n"
    ));
    Ok(out)
}
