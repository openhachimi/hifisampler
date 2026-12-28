use std::path::{Path, PathBuf};
use std::sync::Arc;

use hifi_dsp::HnsepStft;
use ndarray::{s, Array3, Array4, ArrayView3, ArrayView4};

use crate::device::{DevicePreference, ExecutionProvider, SessionConfig};
use crate::error::OnnxError;
use crate::runtime::OrtRuntime;
use crate::session::OrtSession;

/// Preferred Route A Melos 3-output HN-SEP ONNX relative paths.
pub const PREFERRED_MELOS_HNSEP_ONNX_PATHS: &[&str] =
    &["neural/melos-hnsep.onnx", "neural/melos-hnsep_fp16.onnx"];

/// Lightweight ultra-fast FCHnsep Lynx1D d256 ONNX relative paths.
pub const FCHNSEP_ONNX_PATHS: &[&str] = &["neural/fchnsep_lynx1d_d256.onnx", "neural/fchnsep.onnx"];

/// Balanced AeroSep 48 kHz model relative paths (ONNX or Pure-Rust `.aspm`).
pub const AEROSEP_MODEL_PATHS: &[&str] = &[
    "neural/aerosep_48k.onnx",
    "neural/aerosep_48k_fp16.aspm",
    "neural/aerosep_48k_q8.aspm",
    "neural/aerosep.onnx",
    "neural/aerosep.aspm",
];

/// Legacy 1-output VR HN-SEP ONNX relative fallback paths.
pub const LEGACY_HNSEP_ONNX_PATHS: &[&str] = &["hnsep/vr/model.onnx", "hnsep/vr/model_fp16.onnx"];

/// Default relative path candidates for the HN-SEP ONNX model, preferring
/// `neural/melos-hnsep.onnx` when present and falling back to `hnsep/vr/model.onnx`.
pub const DEFAULT_HNSEP_ONNX_PATHS: &[&str] = &[
    "neural/melos-hnsep.onnx",
    "neural/melos-hnsep_fp16.onnx",
    "neural/fchnsep_lynx1d_d256.onnx",
    "hnsep/vr/model.onnx",
    "hnsep/vr/model_fp16.onnx",
];

/// Minimum time frames enforced via edge-replication for 3-output `MelosHnsepTransientNet`
/// (prevents DirectML short-window shape failures on 10-30ms UTAU notes).
pub const MIN_HNSEP_THREE_WAY_FRAMES: usize = 8;

/// Threshold below which 3-output `MelosHnsepTransientNet` skips the transient ISTFT completely.
pub const TRANSIENT_GATE_SKIP_THRESHOLD: f32 = 0.08;

/// Auto-detected HN-SEP model topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HnsepModelKind {
    /// Legacy 1-output `hnsep/vr/model.onnx` (`input -> output`, uses `32 * hop` padding).
    LegacyTwoWay,
    /// Lightweight 1-output `fchnsep_lynx1d_d256.onnx` (`input -> output`, stride-1, no `32 * hop` pad).
    FchTwoWay,
    /// Melos Route A 3-output `neural/melos-hnsep.onnx` (`input -> output, mask_trans, trans_gate`,
    /// no `32 * hop` padding, only `T < 8` edge-padding).
    MelosThreeWay,
    /// AeroSep 48 kHz Dual-Mode ONNX (`spec_re, spec_im, f0_100hz -> mask_re, mask_im`).
    AeroSepOnnx,
    /// AeroSep 48 kHz Pure-Rust `.aspm` (`FP16` or `Q8_0`, zero ONNX Runtime dependency).
    AeroSepAspm,
}

impl HnsepModelKind {
    /// Stable short tag used to isolate HN-SEP disk caches across different separator models.
    ///
    /// `MelosThreeWay` returns `""` to remain backwards-compatible with existing
    /// `<stem>_hnsep.melos.bin` caches created by Melos v0.6.0.
    pub fn cache_tag(self) -> &'static str {
        match self {
            Self::MelosThreeWay => "",
            Self::FchTwoWay => "fchnsep",
            Self::AeroSepOnnx => "aerosep_onnx",
            Self::AeroSepAspm => "aerosep_aspm",
            Self::LegacyTwoWay => "vr",
        }
    }
}

/// Raw STFT-domain complex masks and frame-level transient gate returned by HN-SEP ONNX inference.
#[derive(Debug, Clone)]
pub struct HnsepMaskOutput {
    /// Harmonic complex mask `[B, 2, F, T]`.
    pub mask_harm: Array4<f32>,
    /// Optional plosive-transient complex mask `[B, 2, F, T]` (`Some` in 3-output mode).
    pub mask_trans: Option<Array4<f32>>,
    /// Optional frame-level transient gate `[B, 1, T]` in `[0, 1]` (`Some` in 3-output mode).
    pub trans_gate: Option<Array3<f32>>,
    /// Maximum finite value in `trans_gate` (`0.0` in legacy 1-output mode).
    pub trans_gate_max: f32,
}

/// Waveform-domain 3-way harmonic / breath / plosive-transient separation with exact conservation:
/// `wave[i] == harmonic[i] + breath[i] + transient.as_deref().map_or(0.0, |t| t[i])`.
#[derive(Debug, Clone)]
pub struct HnsepSeparation {
    pub harmonic: Vec<f32>,
    pub breath: Vec<f32>,
    pub transient: Option<Vec<f32>>,
    pub trans_gate_max: f32,
}

/// Metadata parsed from sibling `config.yaml` and ONNX input tensor shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HnsepConfig {
    pub n_fft: usize,
    pub hop_length: usize,
    pub expected_freq_bins: Option<usize>,
}

impl Default for HnsepConfig {
    fn default() -> Self {
        Self {
            n_fft: 2048,
            hop_length: 512,
            expected_freq_bins: Some(1025),
        }
    }
}

fn is_supported_hnsep_ext(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("onnx") || e.eq_ignore_ascii_case("aspm"))
}

fn search_relative_candidates(
    search_root: &Path,
    candidates: &[&str],
) -> Result<PathBuf, OnnxError> {
    let mut checked = Vec::new();
    for rel in candidates {
        let cand = search_root.join(rel);
        if !checked.contains(&cand) {
            checked.push(cand.clone());
            if cand.is_file() {
                return Ok(cand);
            }
        }
    }
    for base in [
        std::env::current_dir().ok(),
        std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf)),
    ]
    .into_iter()
    .flatten()
    {
        let mut cur = Some(base.as_path());
        for _ in 0..=6 {
            let Some(dir) = cur else { break };
            for rel in candidates {
                let cand = dir.join(rel);
                if !checked.contains(&cand) {
                    checked.push(cand.clone());
                    if cand.is_file() {
                        return Ok(cand);
                    }
                }
            }
            cur = dir.parent();
        }
    }
    Err(OnnxError::ModelNotFound {
        path: PathBuf::from(candidates.first().copied().unwrap_or("hnsep")),
        checked,
    })
}

/// Discover an HN-SEP model by named preset (`"melos"`, `"fchnsep"`, `"aerosep"`, `"vr"`, `"off"`,
/// `"custom"`, or `"auto"`).
///
/// Explicit presets (`"melos"`, `"fchnsep"`, `"aerosep"`, `"vr"`) fail clearly when their weights
/// are missing instead of silently loading a different separator model.
pub fn discover_hnsep_preset(
    search_root: &Path,
    preset: &str,
    configured_path: &str,
) -> Result<Option<PathBuf>, OnnxError> {
    match preset.trim().to_ascii_lowercase().as_str() {
        "off" | "none" | "disabled" | "false" => Ok(None),
        "melos" => search_relative_candidates(search_root, PREFERRED_MELOS_HNSEP_ONNX_PATHS).map(Some),
        "fchnsep" | "fch" | "lynx1d" => {
            search_relative_candidates(search_root, FCHNSEP_ONNX_PATHS).map(Some)
        }
        "aerosep" | "aero" => {
            search_relative_candidates(search_root, AEROSEP_MODEL_PATHS).map(Some)
        }
        "vr" | "legacy" => search_relative_candidates(search_root, LEGACY_HNSEP_ONNX_PATHS).map(Some),
        "" | "auto" | "custom" => discover_hnsep_path(search_root, configured_path),
        other => Err(OnnxError::InvalidInput {
            message: format!(
                "Unknown hnsep_model preset '{other}' (expected one of: melos, fchnsep, aerosep, vr, off, custom)"
            ),
        }),
    }
}

/// Auto-discovery helper preferring `neural/melos-hnsep.onnx` when present and falling back
/// cleanly to `hnsep/vr/model.onnx`, while respecting explicit `configured_path == ""` no-HNSEP mode.
pub fn discover_hnsep_path(
    search_root: &Path,
    configured_path: &str,
) -> Result<Option<PathBuf>, OnnxError> {
    let trimmed = configured_path.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }

    let mut checked = Vec::new();
    let is_auto = trimmed.eq_ignore_ascii_case("auto");

    if !is_auto {
        let raw = PathBuf::from(trimmed);
        let candidate = if raw.is_absolute() {
            raw
        } else {
            search_root.join(raw)
        };

        if is_supported_hnsep_ext(&candidate) {
            checked.push(candidate.clone());
            if candidate.is_file() {
                return Ok(Some(candidate));
            }
        } else {
            let sibling_onnx = candidate.with_extension("onnx");
            checked.push(sibling_onnx.clone());
            if sibling_onnx.is_file() {
                return Ok(Some(sibling_onnx));
            }
        }
    }

    for rel in DEFAULT_HNSEP_ONNX_PATHS {
        let cand = search_root.join(rel);
        if !checked.contains(&cand) {
            checked.push(cand.clone());
            if cand.is_file() {
                return Ok(Some(cand));
            }
        }
    }

    let fallback_ref = if is_auto {
        PathBuf::from(DEFAULT_HNSEP_ONNX_PATHS[0])
    } else {
        search_root.join(trimmed)
    };
    resolve_hnsep_path(&fallback_ref).map(Some)
}

/// Resolve an HN-SEP path (supporting `.pt` -> sibling `.onnx` resolution matching Python config).
pub fn resolve_hnsep_path(configured_path: impl AsRef<Path>) -> Result<PathBuf, OnnxError> {
    let raw = configured_path.as_ref();
    let mut checked = Vec::new();

    if is_supported_hnsep_ext(raw) {
        checked.push(raw.to_path_buf());
        if raw.is_file() {
            return Ok(raw.to_path_buf());
        }
    } else {
        // Resolve `.pt` / `.pth` / `.ckpt` config path to sibling `.onnx` (e.g. `model.pt` -> `model.onnx`).
        let sibling_onnx = raw.with_extension("onnx");
        checked.push(sibling_onnx.clone());
        if sibling_onnx.is_file() {
            return Ok(sibling_onnx);
        }
    }

    if let Some(parent) = raw.parent() {
        for fallback_name in [
            "melos-hnsep.onnx",
            "melos-hnsep_fp16.onnx",
            "model.onnx",
            "model_fp16.onnx",
        ] {
            let candidate = parent.join(fallback_name);
            if !checked.contains(&candidate) {
                checked.push(candidate.clone());
                if candidate.is_file() {
                    return Ok(candidate);
                }
            }
        }
    }

    for rel in DEFAULT_HNSEP_ONNX_PATHS {
        let p = PathBuf::from(rel);
        if !checked.contains(&p) {
            checked.push(p.clone());
            if p.is_file() {
                log::warn!(
                    "Configured HN-SEP path '{}' not found; using default '{}'",
                    raw.display(),
                    p.display()
                );
                return Ok(p);
            }
        }
    }

    for base in [
        std::env::current_dir().ok(),
        std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf)),
    ]
    .into_iter()
    .flatten()
    {
        let mut cur = Some(base.as_path());
        for _ in 0..=6 {
            let Some(dir) = cur else { break };
            for rel in DEFAULT_HNSEP_ONNX_PATHS {
                let candidate = dir.join(rel);
                if !checked.contains(&candidate) {
                    checked.push(candidate.clone());
                    if candidate.is_file() {
                        return Ok(candidate);
                    }
                }
            }
            cur = dir.parent();
        }
    }

    Err(OnnxError::ModelNotFound {
        path: raw.to_path_buf(),
        checked,
    })
}

fn edge_pad_time_4d(arr: ArrayView4<'_, f32>, target_frames: usize) -> Array4<f32> {
    let (b, c, f, t) = arr.dim();
    let padded_t = t.max(target_frames);
    let mut out = Array4::<f32>::zeros((b, c, f, padded_t));
    if t == 0 {
        return out;
    }
    out.slice_mut(s![.., .., .., ..t]).assign(&arr);
    let last_slice = arr.slice(s![.., .., .., t - 1..t]);
    for ti in t..padded_t {
        out.slice_mut(s![.., .., .., ti..ti + 1])
            .assign(&last_slice);
    }
    out
}

fn match_mask_freq_and_time(
    raw_arr: Array4<f32>,
    expected_batch: usize,
    expected_freq: usize,
    expected_time: usize,
    label: &str,
) -> Result<Array4<f32>, OnnxError> {
    let (ob, oc, of, ot) = raw_arr.dim();
    if ob != expected_batch || oc != 2 || ot < expected_time {
        return Err(OnnxError::ShapeMismatch {
            expected: format!(
                "[{expected_batch}, 2, {expected_freq}, >={expected_time}] ({label})"
            ),
            actual: format!("[{ob}, {oc}, {of}, {ot}]"),
        });
    }
    let cropped = if ot == expected_time {
        raw_arr
    } else {
        raw_arr.slice(s![.., .., .., ..expected_time]).to_owned()
    };

    if of == expected_freq {
        Ok(cropped)
    } else if of == 1025 && expected_freq == 1024 {
        Ok(cropped.slice(s![.., .., ..1024, ..]).to_owned())
    } else if of == 1024 && expected_freq == 1025 {
        let mut padded = Array4::<f32>::zeros((ob, oc, 1025, expected_time));
        padded.slice_mut(s![.., .., ..1024, ..]).assign(&cropped);
        let last_bin = cropped.slice(s![.., .., 1023..1024, ..]);
        padded
            .slice_mut(s![.., .., 1024..1025, ..])
            .assign(&last_bin);
        Ok(padded)
    } else {
        Err(OnnxError::ShapeMismatch {
            expected: format!("[{expected_batch}, 2, {expected_freq}, {expected_time}] ({label})"),
            actual: format!("[{ob}, {oc}, {of}, {ot}]"),
        })
    }
}

struct AeroSepOnnxState {
    session: OrtSession,
    stft: crate::aerosep::stft::StftProcessor,
    spec_re_name: String,
    spec_im_name: String,
    f0_name: Option<String>,
    mask_re_name: String,
    mask_im_name: String,
}

enum HnsepBackend {
    StandardOnnx(OrtSession),
    AeroSepOnnx(Box<AeroSepOnnxState>),
    AeroSepAspm {
        separator: Box<crate::aerosep::AspmSeparator>,
        model_path: PathBuf,
    },
}

/// Legacy `v0.6.0` / `v0.6.1` shipped `melos-hnsep.onnx` exact byte size (preserves `""` cache tag
/// for existing `v0.6.0` caches while automatically isolating `v0.6.2+` / updated weights).
const LEGACY_V060_MELOS_HNSEP_BYTES: u64 = 9_957_304;

/// Maximum direct waveform length (`12s` @ 44.1 kHz) for `MelosThreeWay` before automatic
/// chunked overlap-add prevents DirectML VRAM spikes on long 20–30s VCV voicebanks.
const MELOS_THREE_WAY_MAX_DIRECT_SAMPLES: usize = 12 * 44_100;
const MELOS_THREE_WAY_CHUNK_SAMPLES: usize = 8 * 44_100;
const MELOS_THREE_WAY_OVERLAP_SAMPLES: usize = 44_100 / 2;

fn file_content_fingerprint(path: &Path) -> Option<(u64, u32)> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).ok()?;
    let len = f.metadata().ok()?.len();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in &len.to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let mut buf = [0u8; 65536];
    loop {
        let n = f.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        for &b in &buf[..n] {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    let folded = ((h >> 32) as u32) ^ (h as u32);
    Some((len, folded))
}

fn compute_hnsep_cache_tag(
    kind: HnsepModelKind,
    model_path: &Path,
    aspm_quant: Option<&str>,
) -> String {
    let fname = model_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match kind {
        HnsepModelKind::MelosThreeWay => {
            if let Some((len, fp)) = file_content_fingerprint(model_path) {
                if fname == "melos-hnsep.onnx" && len == LEGACY_V060_MELOS_HNSEP_BYTES {
                    String::new()
                } else {
                    format!("melos_{fp:08x}")
                }
            } else if fname.starts_with("melos-hnsep") || fname.starts_with("melos_hnsep") {
                String::new()
            } else {
                format!("melos_{:08x}", fnv1a32(fname.as_bytes()))
            }
        }
        HnsepModelKind::FchTwoWay => {
            if fname.contains("fchnsep_lynx1d_d256") || fname == "fchnsep.onnx" {
                "fchnsep".to_string()
            } else {
                format!("fch_{:08x}", fnv1a32(fname.as_bytes()))
            }
        }
        HnsepModelKind::AeroSepOnnx => {
            if fname == "aerosep_48k.onnx" || fname == "aerosep.onnx" {
                "aerosep_onnx".to_string()
            } else {
                format!("aerosep_onnx_{:08x}", fnv1a32(fname.as_bytes()))
            }
        }
        HnsepModelKind::AeroSepAspm => {
            let q = aspm_quant.unwrap_or("").to_ascii_lowercase();
            if q.contains("q8") || fname.contains("_q8") {
                "aerosep_q8".to_string()
            } else if q.contains("fp16") || q.contains("f16") || fname.contains("fp16") {
                "aerosep_fp16".to_string()
            } else {
                format!("aerosep_aspm_{:08x}", fnv1a32(fname.as_bytes()))
            }
        }
        HnsepModelKind::LegacyTwoWay => {
            if fname == "model.onnx" || fname == "model_fp16.onnx" {
                "vr".to_string()
            } else {
                format!("custom_{:08x}", fnv1a32(fname.as_bytes()))
            }
        }
    }
}

#[inline]
fn fnv1a32(bytes: &[u8]) -> u32 {
    let mut h: u32 = 0x811c_9dc5;
    for &b in bytes {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// Inference session for harmonic-noise / plosive-transient separation.
///
/// Auto-detects at model load time:
/// - **Legacy 1-output** `hnsep/vr/model.onnx` (`input -> output`): preserves `32 * hop` padding
///   and 2-way `y_harm / y_breath` separation bit-compatibly.
/// - **Lightweight 1-output** `fchnsep_lynx1d_d256.onnx` (`input -> output`): stride-1 44.1 kHz
///   2-way separation without `32 * hop` padding.
/// - **Route A 3-output** `neural/melos-hnsep.onnx` (`input -> output, mask_trans, trans_gate`):
///   skips `32 * hop` padding (edge-padding only when `T < 8`), and skips transient ISTFT
///   completely when `trans_gate_max < 0.08`.
/// - **AeroSep 48 kHz ONNX** (`spec_re, spec_im, f0_100hz -> mask_re, mask_im`): resamples to
///   48 kHz, runs AeroSep STFT (`n_fft=2048, hop=480, win=1920`), and resamples back with exact
///   waveform conservation `breath = wave - harmonic`.
/// - **AeroSep 48 kHz Pure-Rust `.aspm`** (`FP16` / `Q8_0`): zero ONNX Runtime dependency.
pub struct HnsepSession {
    backend: HnsepBackend,
    config: HnsepConfig,
    model_kind: HnsepModelKind,
    cache_tag: String,
    input_name: String,
    output_name: String,
    mask_trans_name: Option<String>,
    trans_gate_name: Option<String>,
}

impl HnsepSession {
    /// Load an HN-SEP model (`.onnx` or `.aspm`, resolving `.pt` config paths to sibling `.onnx`).
    pub fn load(path: impl AsRef<Path>, device: DevicePreference) -> Result<Self, OnnxError> {
        Self::load_with_config(path, &SessionConfig::with_device(device))
    }

    /// Load an HN-SEP model with full [`SessionConfig`].
    pub fn load_with_config(
        path: impl AsRef<Path>,
        config: &SessionConfig,
    ) -> Result<Self, OnnxError> {
        let resolved = resolve_hnsep_path(path)?;
        if resolved
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("aspm"))
        {
            return Self::from_aspm_file(resolved);
        }
        let inner = OrtSession::from_file(resolved, config)?;
        Self::from_session(inner)
    }

    /// Load an HN-SEP model using an explicit [`OrtRuntime`].
    pub fn load_with_runtime(
        runtime: Arc<OrtRuntime>,
        path: impl AsRef<Path>,
        config: &SessionConfig,
    ) -> Result<Self, OnnxError> {
        let resolved = resolve_hnsep_path(path)?;
        if resolved
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("aspm"))
        {
            return Self::from_aspm_file(resolved);
        }
        let inner = OrtSession::from_file_with_runtime(runtime, resolved, config)?;
        Self::from_session(inner)
    }

    fn from_aspm_file(path: PathBuf) -> Result<Self, OnnxError> {
        let sep = crate::aerosep::AspmSeparator::load(&path).map_err(|message| {
            OnnxError::InvalidModel {
                path: path.clone(),
                message,
            }
        })?;
        let cfg = HnsepConfig {
            n_fft: sep.cfg.n_fft,
            hop_length: sep.cfg.hop_length,
            expected_freq_bins: Some(sep.cfg.active_bins),
        };
        let cache_tag =
            compute_hnsep_cache_tag(HnsepModelKind::AeroSepAspm, &path, Some(&sep.quant));
        Ok(Self {
            backend: HnsepBackend::AeroSepAspm {
                separator: Box::new(sep),
                model_path: path,
            },
            config: cfg,
            model_kind: HnsepModelKind::AeroSepAspm,
            cache_tag,
            input_name: "spec_re".to_string(),
            output_name: "mask_re".to_string(),
            mask_trans_name: None,
            trans_gate_name: None,
        })
    }

    fn from_session(inner: OrtSession) -> Result<Self, OnnxError> {
        let inputs = inner.inputs();
        let outputs = inner.outputs();

        // Auto-detect AeroSep 48 kHz ONNX (`spec_re`, `spec_im`, optional `f0_100hz` -> `mask_re`, `mask_im`)
        let aero_re_in = inputs.iter().find(|m| m.name == "spec_re");
        let aero_im_in = inputs.iter().find(|m| m.name == "spec_im");
        let aero_re_out = outputs.iter().find(|m| m.name == "mask_re");
        let aero_im_out = outputs.iter().find(|m| m.name == "mask_im");
        if let (Some(in_re), Some(in_im), Some(out_re), Some(out_im)) =
            (aero_re_in, aero_im_in, aero_re_out, aero_im_out)
        {
            let f0_name = inputs
                .iter()
                .find(|m| m.name == "f0_100hz" || m.name == "f0")
                .map(|m| m.name.clone());
            let spec_re_name = in_re.name.clone();
            let spec_im_name = in_im.name.clone();
            let mask_re_name = out_re.name.clone();
            let mask_im_name = out_im.name.clone();
            let stft = crate::aerosep::stft::StftProcessor::new(
                crate::aerosep::AEROSEP_N_FFT,
                crate::aerosep::AEROSEP_HOP,
                crate::aerosep::AEROSEP_WIN,
            );
            let cfg = HnsepConfig {
                n_fft: crate::aerosep::AEROSEP_N_FFT,
                hop_length: crate::aerosep::AEROSEP_HOP,
                expected_freq_bins: Some(crate::aerosep::AEROSEP_ACTIVE_BINS),
            };
            let cache_tag =
                compute_hnsep_cache_tag(HnsepModelKind::AeroSepOnnx, inner.model_path(), None);
            return Ok(Self {
                input_name: spec_re_name.clone(),
                output_name: mask_re_name.clone(),
                mask_trans_name: None,
                trans_gate_name: None,
                model_kind: HnsepModelKind::AeroSepOnnx,
                cache_tag,
                config: cfg,
                backend: HnsepBackend::AeroSepOnnx(Box::new(AeroSepOnnxState {
                    session: inner,
                    stft,
                    spec_re_name,
                    spec_im_name,
                    f0_name,
                    mask_re_name,
                    mask_im_name,
                })),
            });
        }

        let in_meta = inputs
            .iter()
            .find(|m| m.name == "input")
            .or_else(|| inputs.first())
            .ok_or_else(|| OnnxError::InvalidModel {
                path: inner.model_path().to_path_buf(),
                message: "HN-SEP ONNX model has no inputs".to_string(),
            })?;

        let out_meta = outputs
            .iter()
            .find(|m| m.name == "output" || m.name == "mask_harm")
            .or_else(|| outputs.first())
            .ok_or_else(|| OnnxError::InvalidModel {
                path: inner.model_path().to_path_buf(),
                message: "HN-SEP ONNX model has no outputs".to_string(),
            })?;

        let mask_trans_meta = outputs.iter().find(|m| m.name == "mask_trans").or_else(|| {
            outputs
                .get(1)
                .filter(|m| m.name != out_meta.name && m.dims.len() == 4)
        });
        let trans_gate_meta = outputs.iter().find(|m| m.name == "trans_gate").or_else(|| {
            outputs
                .get(2)
                .filter(|m| m.name != out_meta.name && (2..=3).contains(&m.dims.len()))
        });

        let fname_lower = inner
            .model_path()
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let is_fch = fname_lower.contains("fch") || fname_lower.contains("lynx1d");

        let (model_kind, mask_trans_name, trans_gate_name) =
            match (mask_trans_meta, trans_gate_meta) {
                (Some(mt), Some(tg)) => (
                    HnsepModelKind::MelosThreeWay,
                    Some(mt.name.clone()),
                    Some(tg.name.clone()),
                ),
                _ if is_fch => (HnsepModelKind::FchTwoWay, None, None),
                _ => (HnsepModelKind::LegacyTwoWay, None, None),
            };

        let expected_freq_bins = in_meta
            .dims
            .get(2)
            .copied()
            .filter(|&d| d > 0)
            .map(|d| d as usize);

        let mut cfg = read_sibling_config_yaml(inner.model_path());
        cfg.expected_freq_bins = expected_freq_bins;
        let cache_tag = compute_hnsep_cache_tag(model_kind, inner.model_path(), None);

        Ok(Self {
            input_name: in_meta.name.clone(),
            output_name: out_meta.name.clone(),
            mask_trans_name,
            trans_gate_name,
            model_kind,
            cache_tag,
            config: cfg,
            backend: HnsepBackend::StandardOnnx(inner),
        })
    }

    fn prepare_spec_for_model(
        &self,
        spec: ArrayView4<'_, f32>,
    ) -> Result<(Array4<f32>, usize, usize), OnnxError> {
        let (batch, channels, freq_bins, time_frames) = spec.dim();
        if batch == 0 || channels != 2 || time_frames == 0 {
            return Err(OnnxError::ShapeMismatch {
                expected: "[B>=1, 2, F, T>0]".to_string(),
                actual: format!("[{batch}, {channels}, {freq_bins}, {time_frames}]"),
            });
        }

        let target_freq = self.config.expected_freq_bins.unwrap_or(freq_bins);
        if freq_bins != target_freq
            && !((freq_bins == 1024 && target_freq == 1025)
                || (freq_bins == 1025 && target_freq == 1024))
        {
            return Err(OnnxError::ShapeMismatch {
                expected: format!("[{batch}, 2, {target_freq}, {time_frames}]"),
                actual: format!("[{batch}, 2, {freq_bins}, {time_frames}]"),
            });
        }

        let freq_matched: Array4<f32> = if freq_bins == target_freq {
            spec.to_owned()
        } else if freq_bins == 1024 && target_freq == 1025 {
            let mut padded = Array4::<f32>::zeros((batch, 2, 1025, time_frames));
            padded.slice_mut(s![.., .., ..1024, ..]).assign(&spec);
            padded
        } else {
            spec.slice(s![.., .., ..1024, ..]).to_owned()
        };

        let needs_min_pad = self.model_kind == HnsepModelKind::MelosThreeWay
            && time_frames < MIN_HNSEP_THREE_WAY_FRAMES;
        let final_in = if needs_min_pad {
            edge_pad_time_4d(freq_matched.view(), MIN_HNSEP_THREE_WAY_FRAMES)
        } else {
            freq_matched
        };
        let run_time = final_in.dim().3;
        Ok((final_in, target_freq, run_time))
    }

    /// Run 3-way (or legacy 1-output) HN-SEP mask inference on `[B, 2, F, T]`, returning
    /// `(HnsepMaskOutput, gpu_wait_ms)`.
    ///
    /// In `MelosThreeWay` mode, inputs with `T < 8` are edge-replicated to 8 frames before ORT
    /// execution and sliced back cleanly to `T`.
    pub fn forward_three_way_timed(
        &self,
        spec: ArrayView4<'_, f32>,
    ) -> Result<(HnsepMaskOutput, f64), OnnxError> {
        let (batch, _, freq_bins, time_frames) = spec.dim();
        let (prepared_in, target_freq, run_time) = self.prepare_spec_for_model(spec)?;

        let std_input = prepared_in.as_standard_layout();
        let input_slice = std_input
            .as_slice()
            .ok_or_else(|| OnnxError::InvalidInput {
                message: "HN-SEP input array could not be viewed as contiguous slice".to_string(),
            })?;
        let in_dims = [batch as i64, 2i64, target_freq as i64, run_time as i64];

        let inner = match &self.backend {
            HnsepBackend::StandardOnnx(sess) => sess,
            HnsepBackend::AeroSepOnnx(_) | HnsepBackend::AeroSepAspm { .. } => {
                return Err(OnnxError::InvalidInput {
                    message: format!(
                        "forward_three_way_timed expects 44.1 kHz [B,2,F,T] STFT tensor; use separate_three_way_with_stft_sr for {:?}",
                        self.model_kind
                    ),
                });
            }
        };

        match self.model_kind {
            HnsepModelKind::LegacyTwoWay | HnsepModelKind::FchTwoWay => {
                let (mut outputs, gpu_wait_ms) = inner.run_f32_timed(
                    &[(&self.input_name, &in_dims, input_slice)],
                    &[&self.output_name],
                )?;
                let (out_dims, out_vec) = outputs.pop().ok_or_else(|| OnnxError::InvalidInput {
                    message: "HN-SEP returned empty output vector".to_string(),
                })?;
                if out_dims.len() != 4 {
                    return Err(OnnxError::ShapeMismatch {
                        expected: "4D tensor [B, 2, F, T]".to_string(),
                        actual: format!("{out_dims:?}"),
                    });
                }
                let raw_arr = Array4::from_shape_vec(
                    (
                        out_dims[0] as usize,
                        out_dims[1] as usize,
                        out_dims[2] as usize,
                        out_dims[3] as usize,
                    ),
                    out_vec,
                )
                .map_err(|e| OnnxError::InvalidInput {
                    message: format!("failed to build HN-SEP output array: {e}"),
                })?;
                let mask_harm =
                    match_mask_freq_and_time(raw_arr, batch, freq_bins, time_frames, "output")?;
                Ok((
                    HnsepMaskOutput {
                        mask_harm,
                        mask_trans: None,
                        trans_gate: None,
                        trans_gate_max: 0.0,
                    },
                    gpu_wait_ms,
                ))
            }
            HnsepModelKind::MelosThreeWay => {
                let mt_name =
                    self.mask_trans_name
                        .as_deref()
                        .ok_or_else(|| OnnxError::InvalidModel {
                            path: inner.model_path().to_path_buf(),
                            message: "3-way HN-SEP missing mask_trans output name".to_string(),
                        })?;
                let tg_name =
                    self.trans_gate_name
                        .as_deref()
                        .ok_or_else(|| OnnxError::InvalidModel {
                            path: inner.model_path().to_path_buf(),
                            message: "3-way HN-SEP missing trans_gate output name".to_string(),
                        })?;

                let (outputs, gpu_wait_ms) = inner.run_f32_timed(
                    &[(&self.input_name, &in_dims, input_slice)],
                    &[&self.output_name, mt_name, tg_name],
                )?;
                if outputs.len() != 3 {
                    return Err(OnnxError::InvalidInput {
                        message: format!("3-way HN-SEP expected 3 outputs, got {}", outputs.len()),
                    });
                }
                let mut iter = outputs.into_iter();
                let (h_dims, mut h_vec) = iter.next().expect("checked len == 3");
                let (t_dims, mut t_vec) = iter.next().expect("checked len == 3");
                let (g_dims, mut g_vec) = iter.next().expect("checked len == 3");

                for v in &mut h_vec {
                    if !v.is_finite() {
                        *v = 0.0;
                    }
                }
                for v in &mut t_vec {
                    if !v.is_finite() {
                        *v = 0.0;
                    }
                }
                for v in &mut g_vec {
                    if !v.is_finite() {
                        *v = 0.0;
                    }
                }

                if h_dims.len() != 4 || t_dims.len() != 4 {
                    return Err(OnnxError::ShapeMismatch {
                        expected: "4D tensors [B, 2, F, T] for output and mask_trans".to_string(),
                        actual: format!("output={h_dims:?}, mask_trans={t_dims:?}"),
                    });
                }

                let raw_harm = Array4::from_shape_vec(
                    (
                        h_dims[0] as usize,
                        h_dims[1] as usize,
                        h_dims[2] as usize,
                        h_dims[3] as usize,
                    ),
                    h_vec,
                )
                .map_err(|e| OnnxError::InvalidInput {
                    message: format!("failed to build HN-SEP mask_harm array: {e}"),
                })?;
                let raw_trans = Array4::from_shape_vec(
                    (
                        t_dims[0] as usize,
                        t_dims[1] as usize,
                        t_dims[2] as usize,
                        t_dims[3] as usize,
                    ),
                    t_vec,
                )
                .map_err(|e| OnnxError::InvalidInput {
                    message: format!("failed to build HN-SEP mask_trans array: {e}"),
                })?;

                let mask_harm =
                    match_mask_freq_and_time(raw_harm, batch, freq_bins, time_frames, "output")?;
                let mask_trans = match_mask_freq_and_time(
                    raw_trans,
                    batch,
                    freq_bins,
                    time_frames,
                    "mask_trans",
                )?;

                let raw_gate: Array3<f32> = if g_dims.len() == 3 {
                    Array3::from_shape_vec(
                        (g_dims[0] as usize, g_dims[1] as usize, g_dims[2] as usize),
                        g_vec,
                    )
                    .map_err(|e| OnnxError::InvalidInput {
                        message: format!("failed to build HN-SEP trans_gate array: {e}"),
                    })?
                } else if g_dims.len() == 2 {
                    Array3::from_shape_vec((g_dims[0] as usize, 1, g_dims[1] as usize), g_vec)
                        .map_err(|e| OnnxError::InvalidInput {
                            message: format!("failed to reshape 2D trans_gate array: {e}"),
                        })?
                } else {
                    return Err(OnnxError::ShapeMismatch {
                        expected: "3D [B, 1, T] or 2D [B, T] tensor for trans_gate".to_string(),
                        actual: format!("{g_dims:?}"),
                    });
                };

                let (gb, gc, gt) = raw_gate.dim();
                if gb != batch || gc != 1 || gt < time_frames {
                    return Err(OnnxError::ShapeMismatch {
                        expected: format!("[{batch}, 1, >={time_frames}] (trans_gate)"),
                        actual: format!("[{gb}, {gc}, {gt}]"),
                    });
                }
                let trans_gate = if gt == time_frames {
                    raw_gate
                } else {
                    raw_gate.slice(s![.., .., ..time_frames]).to_owned()
                };
                let trans_gate_max = trans_gate
                    .iter()
                    .copied()
                    .filter(|v| v.is_finite())
                    .fold(0.0_f32, f32::max);

                Ok((
                    HnsepMaskOutput {
                        mask_harm,
                        mask_trans: Some(mask_trans),
                        trans_gate: Some(trans_gate),
                        trans_gate_max,
                    },
                    gpu_wait_ms,
                ))
            }
            HnsepModelKind::AeroSepOnnx | HnsepModelKind::AeroSepAspm => unreachable!(),
        }
    }

    /// Run 3-way (or legacy 1-output) HN-SEP mask inference on `[B, 2, F, T]`.
    pub fn forward_three_way(
        &self,
        spec: ArrayView4<'_, f32>,
    ) -> Result<HnsepMaskOutput, OnnxError> {
        self.forward_three_way_timed(spec).map(|(out, _)| out)
    }

    /// Run HN-SEP bounded complex harmonic mask inference on `[B, 2, F, T]` (`channel 0 = real`,
    /// `channel 1 = imag`), returning `(mask_harm, gpu_wait_ms)`.
    ///
    /// Supports both `[B, 2, 1025, T]` (exact `n_fft/2 + 1`) and `[B, 2, 1024, T]` transparently,
    /// returning an output mask tensor matching the caller's input `[B, 2, F, T]` dimensions.
    pub fn forward_timed(
        &self,
        spec: ArrayView4<'_, f32>,
    ) -> Result<(Array4<f32>, f64), OnnxError> {
        let (out, wait_ms) = self.forward_three_way_timed(spec)?;
        Ok((out.mask_harm, wait_ms))
    }

    /// Run HN-SEP bounded complex harmonic mask inference on `[B, 2, F, T]`.
    pub fn forward(&self, spec: ArrayView4<'_, f32>) -> Result<Array4<f32>, OnnxError> {
        self.forward_timed(spec).map(|(arr, _)| arr)
    }

    /// Convenience wrapper accepting separate `[B, F, T]` real & imaginary tensors,
    /// returning `(mask_real, mask_imag, gpu_wait_ms)`.
    pub fn forward_complex_timed(
        &self,
        real: ArrayView3<'_, f32>,
        imag: ArrayView3<'_, f32>,
    ) -> Result<(Array3<f32>, Array3<f32>, f64), OnnxError> {
        if real.dim() != imag.dim() {
            return Err(OnnxError::ShapeMismatch {
                expected: format!("imag shape {:?}", real.dim()),
                actual: format!("imag shape {:?}", imag.dim()),
            });
        }
        let (b, f, t) = real.dim();
        let mut stacked = Array4::<f32>::zeros((b, 2, f, t));
        stacked.slice_mut(s![.., 0, .., ..]).assign(&real);
        stacked.slice_mut(s![.., 1, .., ..]).assign(&imag);
        let (mask, gpu_wait_ms) = self.forward_timed(stacked.view())?;
        let mask_real = mask.slice(s![.., 0, .., ..]).to_owned();
        let mask_imag = mask.slice(s![.., 1, .., ..]).to_owned();
        Ok((mask_real, mask_imag, gpu_wait_ms))
    }

    /// Convenience wrapper accepting separate `[B, F, T]` real & imaginary tensors.
    pub fn forward_complex(
        &self,
        real: ArrayView3<'_, f32>,
        imag: ArrayView3<'_, f32>,
    ) -> Result<(Array3<f32>, Array3<f32>), OnnxError> {
        self.forward_complex_timed(real, imag)
            .map(|(r, i, _)| (r, i))
    }

    /// Perform full waveform 3-way separation (`harmonic`, `breath`, optional `transient`) using
    /// an [`HnsepStft`] configured from this session's `n_fft` / `hop_length` (assuming 44.1 kHz).
    pub fn separate_three_way(&self, wave: &[f32]) -> Result<HnsepSeparation, OnnxError> {
        self.separate_three_way_sr(wave, 44_100)
    }

    /// Perform full waveform separation at an explicit `sample_rate` (supporting 44.1 kHz STFT
    /// models as well as 48 kHz AeroSep ONNX / `.aspm` models with automatic resampling).
    pub fn separate_three_way_sr(
        &self,
        wave: &[f32],
        sample_rate: u32,
    ) -> Result<HnsepSeparation, OnnxError> {
        match &self.backend {
            HnsepBackend::AeroSepOnnx(_) | HnsepBackend::AeroSepAspm { .. } => {
                self.separate_aerosep_at_sr(wave, sample_rate)
            }
            HnsepBackend::StandardOnnx(_) => {
                let stft =
                    HnsepStft::new(self.config.n_fft, self.config.hop_length).map_err(|e| {
                        OnnxError::InvalidInput {
                            message: format!("failed to initialize HnsepStft: {e}"),
                        }
                    })?;
                self.separate_three_way_with_stft_sr(wave, sample_rate, &stft)
            }
        }
    }

    /// Perform full waveform 3-way separation using a caller-owned [`HnsepStft`] instance (44.1 kHz).
    pub fn separate_three_way_with_stft(
        &self,
        wave: &[f32],
        stft: &HnsepStft,
    ) -> Result<HnsepSeparation, OnnxError> {
        self.separate_three_way_with_stft_sr(wave, 44_100, stft)
    }

    /// Perform full waveform separation using a caller-owned [`HnsepStft`] and explicit `sample_rate`.
    pub fn separate_three_way_with_stft_sr(
        &self,
        wave: &[f32],
        sample_rate: u32,
        stft: &HnsepStft,
    ) -> Result<HnsepSeparation, OnnxError> {
        if wave.is_empty() {
            return Ok(HnsepSeparation {
                harmonic: Vec::new(),
                breath: Vec::new(),
                transient: None,
                trans_gate_max: 0.0,
            });
        }

        if matches!(
            self.model_kind,
            HnsepModelKind::AeroSepOnnx | HnsepModelKind::AeroSepAspm
        ) {
            return self.separate_aerosep_at_sr(wave, sample_rate);
        }

        // Prevent DirectML VRAM spikes on long 15–30s VCV voicebank recordings via chunked OLA.
        if self.model_kind == HnsepModelKind::MelosThreeWay
            && wave.len() > MELOS_THREE_WAY_MAX_DIRECT_SAMPLES
        {
            return self.separate_three_way_chunked_ola(wave, stft);
        }

        self.separate_three_way_single_chunk(wave, stft)
    }

    fn separate_three_way_single_chunk(
        &self,
        wave: &[f32],
        stft: &HnsepStft,
    ) -> Result<HnsepSeparation, OnnxError> {
        let prepared = match self.model_kind {
            HnsepModelKind::LegacyTwoWay => stft.prepare_input(wave),
            HnsepModelKind::FchTwoWay | HnsepModelKind::MelosThreeWay => {
                stft.prepare_input_direct(wave)
            }
            HnsepModelKind::AeroSepOnnx | HnsepModelKind::AeroSepAspm => unreachable!(),
        }
        .map_err(|e| OnnxError::InvalidInput {
            message: format!("HN-SEP STFT prepare failed: {e}"),
        })?;

        let mask_out = self.forward_three_way(prepared.tensor.view())?;
        let harmonic = stft
            .reconstruct_from_mask(&prepared, mask_out.mask_harm.view())
            .map_err(|e| OnnxError::InvalidInput {
                message: format!("HN-SEP harmonic ISTFT failed: {e}"),
            })?;

        let transient = if self.model_kind == HnsepModelKind::MelosThreeWay
            && mask_out.trans_gate_max >= TRANSIENT_GATE_SKIP_THRESHOLD
        {
            if let Some(ref mask_trans) = mask_out.mask_trans {
                let t_wav = stft
                    .reconstruct_from_mask(&prepared, mask_trans.view())
                    .map_err(|e| OnnxError::InvalidInput {
                        message: format!("HN-SEP transient ISTFT failed: {e}"),
                    })?;
                Some(t_wav)
            } else {
                None
            }
        } else {
            None
        };

        let breath: Vec<f32> = if let Some(ref tr) = transient {
            wave.iter()
                .zip(harmonic.iter())
                .zip(tr.iter())
                .map(|((&y, &h), &t)| y - h - t)
                .collect()
        } else {
            wave.iter()
                .zip(harmonic.iter())
                .map(|(&y, &h)| y - h)
                .collect()
        };

        Ok(HnsepSeparation {
            harmonic,
            breath,
            transient,
            trans_gate_max: mask_out.trans_gate_max,
        })
    }

    /// Bounded-VRAM overlap-add separation for long (`>12s`) `MelosThreeWay` recordings with
    /// exact sample-level waveform conservation (`harmonic + breath + transient == wave`).
    fn separate_three_way_chunked_ola(
        &self,
        wave: &[f32],
        stft: &HnsepStft,
    ) -> Result<HnsepSeparation, OnnxError> {
        let total = wave.len();
        let chunk = MELOS_THREE_WAY_CHUNK_SAMPLES;
        let overlap = MELOS_THREE_WAY_OVERLAP_SAMPLES.min(chunk / 2);
        let step = chunk - overlap;

        let mut h_acc = vec![0.0f32; total];
        let mut t_acc = vec![0.0f32; total];
        let mut w_acc = vec![0.0f32; total];
        let mut any_trans = false;
        let mut max_gate = 0.0f32;

        let mut pos = 0usize;
        while pos < total {
            let end = (pos + chunk).min(total);
            let seg = self.separate_three_way_single_chunk(&wave[pos..end], stft)?;
            let seg_len = seg.harmonic.len();
            max_gate = max_gate.max(seg.trans_gate_max);
            if seg.transient.is_some() {
                any_trans = true;
            }
            for i in 0..seg_len {
                let mut w = 1.0f32;
                if pos > 0 && overlap > 0 && i < overlap && seg_len >= overlap {
                    w = (i as f32) / ((overlap - 1).max(1) as f32);
                }
                if end < total && overlap > 0 && i + overlap >= seg_len && seg_len >= overlap {
                    let rem_i = i + overlap - seg_len;
                    let wf = 1.0 - (rem_i as f32) / ((overlap - 1).max(1) as f32);
                    w = w.min(wf);
                }
                h_acc[pos + i] += seg.harmonic[i] * w;
                if let Some(ref tr) = seg.transient {
                    t_acc[pos + i] += tr[i] * w;
                }
                w_acc[pos + i] += w;
            }
            if end == total {
                break;
            }
            pos += step;
        }

        for i in 0..total {
            let w = w_acc[i];
            if w > 1.0e-8 {
                h_acc[i] /= w;
                if any_trans {
                    t_acc[i] /= w;
                }
            }
        }

        let transient = if any_trans { Some(t_acc) } else { None };
        let breath: Vec<f32> = if let Some(ref tr) = transient {
            wave.iter()
                .zip(h_acc.iter())
                .zip(tr.iter())
                .map(|((&y, &h), &t)| y - h - t)
                .collect()
        } else {
            wave.iter()
                .zip(h_acc.iter())
                .map(|(&y, &h)| y - h)
                .collect()
        };

        Ok(HnsepSeparation {
            harmonic: h_acc,
            breath,
            transient,
            trans_gate_max: max_gate,
        })
    }

    fn run_aerosep_onnx_chunk_48k(&self, wav_48k: &[f32]) -> Result<Vec<f32>, OnnxError> {
        let HnsepBackend::AeroSepOnnx(state) = &self.backend else {
            return Err(OnnxError::InvalidInput {
                message: "run_aerosep_onnx_chunk_48k called on non-AeroSepOnnx session".to_string(),
            });
        };
        let AeroSepOnnxState {
            session,
            stft,
            spec_re_name,
            spec_im_name,
            f0_name,
            mask_re_name,
            mask_im_name,
        } = state.as_ref();

        let n_len = wav_48k.len();
        if n_len == 0 {
            return Ok(Vec::new());
        }
        let (t_f, spec_re, spec_im) = stft.stft(wav_48k);
        let rem = (4 - (t_f % 4)) % 4;
        let t4 = t_f + rem;
        let f_bins = crate::aerosep::AEROSEP_ACTIVE_BINS;
        let n_bins_full = stft.n_bins;

        let mut re_in = vec![0.0f32; f_bins * t4];
        let mut im_in = vec![0.0f32; f_bins * t4];
        for f in 0..f_bins {
            let src_off = f * t_f;
            let dst_off = f * t4;
            re_in[dst_off..dst_off + t_f].copy_from_slice(&spec_re[src_off..src_off + t_f]);
            im_in[dst_off..dst_off + t_f].copy_from_slice(&spec_im[src_off..src_off + t_f]);
        }
        let f0_in = vec![0.0f32; t4];

        let spec_dims = [1i64, f_bins as i64, t4 as i64];
        let f0_dims = [1i64, t4 as i64];
        let mut feeds: Vec<(&str, &[i64], &[f32])> = vec![
            (spec_re_name.as_str(), &spec_dims, &re_in),
            (spec_im_name.as_str(), &spec_dims, &im_in),
        ];
        if let Some(ref f0n) = f0_name {
            feeds.push((f0n.as_str(), &f0_dims, &f0_in));
        }

        let (outputs, _) =
            session.run_f32_timed(&feeds, &[mask_re_name.as_str(), mask_im_name.as_str()])?;
        if outputs.len() != 2 {
            return Err(OnnxError::InvalidInput {
                message: format!("AeroSep ONNX expected 2 outputs, got {}", outputs.len()),
            });
        }
        let (re_dims, mask_re) = &outputs[0];
        let (im_dims, mask_im) = &outputs[1];
        let expected_numel = f_bins * t4;
        if mask_re.len() < expected_numel || mask_im.len() < expected_numel {
            return Err(OnnxError::ShapeMismatch {
                expected: format!("[1, {f_bins}, {t4}]"),
                actual: format!("mask_re={re_dims:?}, mask_im={im_dims:?}"),
            });
        }

        let mut sh_re = vec![0.0f32; n_bins_full * t_f];
        let mut sh_im = vec![0.0f32; n_bins_full * t_f];
        for f in 0..f_bins {
            let sp_off = f * t_f;
            let m_off = f * t4;
            for t in 0..t_f {
                let mr = mask_re[m_off + t];
                let mi = mask_im[m_off + t];
                let mr = if mr.is_finite() { mr } else { 0.0 };
                let mi = if mi.is_finite() { mi } else { 0.0 };
                let sr = spec_re[sp_off + t];
                let si = spec_im[sp_off + t];
                sh_re[sp_off + t] = sr * mr - si * mi;
                sh_im[sp_off + t] = sr * mi + si * mr;
            }
        }
        if f_bins < n_bins_full {
            let nyq_off = f_bins * t_f;
            let last_m_off = (f_bins - 1) * t4;
            for t in 0..t_f {
                let mr = mask_re[last_m_off + t];
                let mr = if mr.is_finite() { mr } else { 0.0 };
                sh_re[nyq_off + t] = spec_re[nyq_off + t] * mr;
                sh_im[nyq_off + t] = 0.0;
            }
        }

        Ok(stft.istft(&sh_re, &sh_im, t_f, n_len))
    }

    fn separate_aerosep_at_sr(
        &self,
        wave: &[f32],
        sample_rate: u32,
    ) -> Result<HnsepSeparation, OnnxError> {
        if wave.is_empty() {
            return Ok(HnsepSeparation {
                harmonic: Vec::new(),
                breath: Vec::new(),
                transient: None,
                trans_gate_max: 0.0,
            });
        }

        match &self.backend {
            HnsepBackend::AeroSepAspm { separator, .. } => {
                let (harmonic, breath) = separator.separate_at_sr(wave, sample_rate);
                Ok(HnsepSeparation {
                    harmonic,
                    breath,
                    transient: None,
                    trans_gate_max: 0.0,
                })
            }
            HnsepBackend::AeroSepOnnx(_) => {
                let target_sr = crate::aerosep::AEROSEP_SR;
                let wav_48k = if sample_rate == target_sr {
                    wave.to_vec()
                } else {
                    crate::aerosep::resample_sinc_mono(wave, sample_rate, target_sr, None)
                };

                // Chunk long audio (> 16s) with 0.5s crossfade to keep GPU VRAM bounded.
                let total = wav_48k.len();
                let chunk = (target_sr as usize) * 8;
                let overlap = (target_sr as usize) / 2;
                let harm_48k = if total <= chunk * 2 {
                    self.run_aerosep_onnx_chunk_48k(&wav_48k)?
                } else {
                    let step = chunk - overlap;
                    let mut acc = vec![0.0f32; total];
                    let mut weight = vec![0.0f32; total];
                    let mut pos = 0usize;
                    while pos < total {
                        let end = (pos + chunk).min(total);
                        let pred = self.run_aerosep_onnx_chunk_48k(&wav_48k[pos..end])?;
                        let seg_len = pred.len();
                        for i in 0..seg_len {
                            let mut w = 1.0f32;
                            if pos > 0 && overlap > 0 && i < overlap && seg_len >= overlap {
                                w = (i as f32) / ((overlap - 1).max(1) as f32);
                            }
                            if end < total
                                && overlap > 0
                                && i + overlap >= seg_len
                                && seg_len >= overlap
                            {
                                let rem_i = i + overlap - seg_len;
                                let wf = 1.0 - (rem_i as f32) / ((overlap - 1).max(1) as f32);
                                w = w.min(wf);
                            }
                            acc[pos + i] += pred[i] * w;
                            weight[pos + i] += w;
                        }
                        if end == total {
                            break;
                        }
                        pos += step;
                    }
                    for (a, &w) in acc.iter_mut().zip(weight.iter()) {
                        if w > 1.0e-8 {
                            *a /= w;
                        }
                    }
                    acc
                };

                let harmonic = if sample_rate == target_sr {
                    harm_48k
                } else {
                    crate::aerosep::resample_sinc_mono(
                        &harm_48k,
                        target_sr,
                        sample_rate,
                        Some(wave.len()),
                    )
                };
                let breath: Vec<f32> = wave
                    .iter()
                    .zip(harmonic.iter())
                    .map(|(&y, &h)| y - h)
                    .collect();
                Ok(HnsepSeparation {
                    harmonic,
                    breath,
                    transient: None,
                    trans_gate_max: 0.0,
                })
            }
            HnsepBackend::StandardOnnx(_) => unreachable!(),
        }
    }

    /// Backwards-compatible 2-way waveform separation returning `(harmonic, aperiodic)` where
    /// `aperiodic[i] = wave[i] - harmonic[i]`.
    pub fn separate(&self, wave: &[f32]) -> Result<(Vec<f32>, Vec<f32>), OnnxError> {
        let sep = self.separate_three_way(wave)?;
        let aperiodic = if let Some(ref tr) = sep.transient {
            sep.breath
                .iter()
                .zip(tr.iter())
                .map(|(&b, &t)| b + t)
                .collect()
        } else {
            sep.breath
        };
        Ok((sep.harmonic, aperiodic))
    }

    /// Run a short dummy forward pass to warm up execution provider kernels.
    pub fn warmup(&self) -> Result<(), OnnxError> {
        match &self.backend {
            HnsepBackend::StandardOnnx(_) => {
                let f = self.config.expected_freq_bins.unwrap_or(1025);
                let dummy = Array4::<f32>::zeros((1, 2, f, 32));
                let _ = self.forward_three_way(dummy.view())?;
                Ok(())
            }
            HnsepBackend::AeroSepOnnx(state) => {
                let AeroSepOnnxState {
                    session,
                    spec_re_name,
                    spec_im_name,
                    f0_name,
                    mask_re_name,
                    mask_im_name,
                    ..
                } = state.as_ref();
                let f_bins = crate::aerosep::AEROSEP_ACTIVE_BINS;
                let t4 = 16usize;
                let zeros_spec = vec![0.0f32; f_bins * t4];
                let zeros_f0 = vec![0.0f32; t4];
                let spec_dims = [1i64, f_bins as i64, t4 as i64];
                let f0_dims = [1i64, t4 as i64];
                let mut feeds: Vec<(&str, &[i64], &[f32])> = vec![
                    (spec_re_name.as_str(), &spec_dims, &zeros_spec),
                    (spec_im_name.as_str(), &spec_dims, &zeros_spec),
                ];
                if let Some(ref f0n) = f0_name {
                    feeds.push((f0n.as_str(), &f0_dims, &zeros_f0));
                }
                let _ = session
                    .run_f32_timed(&feeds, &[mask_re_name.as_str(), mask_im_name.as_str()])?;
                Ok(())
            }
            HnsepBackend::AeroSepAspm { .. } => Ok(()),
        }
    }

    pub fn config(&self) -> &HnsepConfig {
        &self.config
    }

    pub fn model_kind(&self) -> HnsepModelKind {
        self.model_kind
    }

    pub fn cache_tag(&self) -> &str {
        self.cache_tag.as_str()
    }

    pub fn is_three_way(&self) -> bool {
        self.model_kind == HnsepModelKind::MelosThreeWay
    }

    pub fn requires_32hop_padding(&self) -> bool {
        self.model_kind == HnsepModelKind::LegacyTwoWay
    }

    pub fn execution_provider(&self) -> &ExecutionProvider {
        match &self.backend {
            HnsepBackend::StandardOnnx(s) => s.execution_provider(),
            HnsepBackend::AeroSepOnnx(state) => state.session.execution_provider(),
            HnsepBackend::AeroSepAspm { .. } => &ExecutionProvider::Cpu,
        }
    }

    pub fn is_gpu_ep(&self) -> bool {
        match &self.backend {
            HnsepBackend::StandardOnnx(s) => s.is_gpu_ep(),
            HnsepBackend::AeroSepOnnx(state) => state.session.is_gpu_ep(),
            HnsepBackend::AeroSepAspm { .. } => false,
        }
    }

    pub fn fallback_reason(&self) -> Option<&str> {
        match &self.backend {
            HnsepBackend::StandardOnnx(s) => s.fallback_reason(),
            HnsepBackend::AeroSepOnnx(state) => state.session.fallback_reason(),
            HnsepBackend::AeroSepAspm { .. } => None,
        }
    }

    pub fn model_path(&self) -> &Path {
        match &self.backend {
            HnsepBackend::StandardOnnx(s) => s.model_path(),
            HnsepBackend::AeroSepOnnx(state) => state.session.model_path(),
            HnsepBackend::AeroSepAspm { model_path, .. } => model_path.as_path(),
        }
    }
}

fn read_sibling_config_yaml(model_path: &Path) -> HnsepConfig {
    let mut cfg = HnsepConfig::default();
    let Some(parent) = model_path.parent() else {
        return cfg;
    };
    let yaml_path = parent.join("config.yaml");
    let Ok(contents) = std::fs::read_to_string(&yaml_path) else {
        return cfg;
    };
    for line in contents.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        let Some((key, val)) = line.split_once(':') else {
            continue;
        };
        let key = key.trim();
        let val = val.trim().trim_matches('"').trim_matches('\'');
        match key {
            "n_fft" => {
                if let Ok(n) = val.parse::<usize>() {
                    if n > 0 {
                        cfg.n_fft = n;
                    }
                }
            }
            "hop_length" => {
                if let Ok(h) = val.parse::<usize>() {
                    if h > 0 {
                        cfg.hop_length = h;
                    }
                }
            }
            _ => {}
        }
    }
    cfg
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pb_varint(out: &mut Vec<u8>, mut v: u64) {
        while v >= 0x80 {
            out.push(((v as u8) & 0x7F) | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }

    fn pb_tag_varint(out: &mut Vec<u8>, field: u32, v: u64) {
        pb_varint(out, (field as u64) << 3);
        pb_varint(out, v);
    }

    fn pb_tag_bytes(out: &mut Vec<u8>, field: u32, data: &[u8]) {
        pb_varint(out, ((field as u64) << 3) | 2);
        pb_varint(out, data.len() as u64);
        out.extend_from_slice(data);
    }

    fn pb_tag_str(out: &mut Vec<u8>, field: u32, s: &str) {
        pb_tag_bytes(out, field, s.as_bytes());
    }

    enum DimSpec<'a> {
        Val(i64),
        Param(&'a str),
    }

    fn pb_value_info(name: &str, dims: &[DimSpec<'_>]) -> Vec<u8> {
        let mut shape = Vec::new();
        for d in dims {
            let mut dim_msg = Vec::new();
            match d {
                DimSpec::Val(v) => pb_tag_varint(&mut dim_msg, 1, *v as u64),
                DimSpec::Param(p) => pb_tag_str(&mut dim_msg, 2, p),
            }
            pb_tag_bytes(&mut shape, 1, &dim_msg);
        }
        let mut tensor_type = Vec::new();
        pb_tag_varint(&mut tensor_type, 1, 1); // TensorProto.FLOAT = 1
        pb_tag_bytes(&mut tensor_type, 2, &shape);

        let mut type_proto = Vec::new();
        pb_tag_bytes(&mut type_proto, 1, &tensor_type);

        let mut vi = Vec::new();
        pb_tag_str(&mut vi, 1, name);
        pb_tag_bytes(&mut vi, 2, &type_proto);
        vi
    }

    fn pb_tensor_f32(name: &str, dims: &[i64], values: &[f32]) -> Vec<u8> {
        let mut t = Vec::new();
        for &d in dims {
            pb_tag_varint(&mut t, 1, d as u64);
        }
        pb_tag_varint(&mut t, 2, 1); // FLOAT
        let mut raw = Vec::with_capacity(values.len() * 4);
        for &v in values {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        pb_tag_bytes(&mut t, 9, &raw); // raw_data
        pb_tag_str(&mut t, 8, name);
        t
    }

    fn pb_attr_int(name: &str, val: i64) -> Vec<u8> {
        let mut a = Vec::new();
        pb_tag_str(&mut a, 1, name);
        pb_tag_varint(&mut a, 3, val as u64); // i
        pb_tag_varint(&mut a, 20, 2); // AttributeType.INT = 2
        a
    }

    fn pb_attr_ints(name: &str, vals: &[i64]) -> Vec<u8> {
        let mut a = Vec::new();
        pb_tag_str(&mut a, 1, name);
        for &v in vals {
            pb_tag_varint(&mut a, 8, v as u64); // AttributeProto.ints = field 8
        }
        pb_tag_varint(&mut a, 20, 7); // AttributeType.INTS = 7
        a
    }

    fn pb_node(
        op_type: &str,
        name: &str,
        inputs: &[&str],
        outputs: &[&str],
        attrs: &[Vec<u8>],
    ) -> Vec<u8> {
        let mut n = Vec::new();
        for &i in inputs {
            pb_tag_str(&mut n, 1, i);
        }
        for &o in outputs {
            pb_tag_str(&mut n, 2, o);
        }
        pb_tag_str(&mut n, 3, name);
        pb_tag_str(&mut n, 4, op_type);
        for a in attrs {
            pb_tag_bytes(&mut n, 5, a);
        }
        n
    }

    /// Constructs a minimal, 100% valid Opset-17 3-output ONNX model (`input -> output, mask_trans, trans_gate`)
    /// with zero `If` nodes:
    /// - `output` (`mask_harm`) = `[B, 2, 1025, T]` with real mask `harm_gain`, imag `0.0`
    /// - `mask_trans` = `[B, 2, 1025, T]` with real mask `trans_gain`, imag `0.0`
    /// - `trans_gate` = `[B, 1, T]` filled with `gate_val`
    fn build_synthetic_three_way_hnsep_onnx(
        harm_gain: f32,
        trans_gain: f32,
        gate_val: f32,
    ) -> Vec<u8> {
        let mut graph = Vec::new();

        // Nodes:
        // z = Mul(input, c_zero)                               -> [B, 2, 1025, T]
        // output = Add(z, c_harm)                              -> [B, 2, 1025, T]
        // mask_trans = Add(z, c_trans)                         -> [B, 2, 1025, T]
        // r1 = ReduceMean(z, axes=[1], keepdims=1)             -> [B, 1, 1025, T]
        // r2 = ReduceMean(r1, axes=[2], keepdims=0)            -> [B, 1, T]
        // trans_gate = Add(r2, c_gate)                         -> [B, 1, T]
        let nodes = [
            pb_node("Mul", "n_zero", &["input", "c_zero"], &["z"], &[]),
            pb_node("Add", "n_harm", &["z", "c_harm"], &["output"], &[]),
            pb_node("Add", "n_trans", &["z", "c_trans"], &["mask_trans"], &[]),
            pb_node(
                "ReduceMean",
                "n_red1",
                &["z"],
                &["r1"],
                &[pb_attr_ints("axes", &[1]), pb_attr_int("keepdims", 1)],
            ),
            pb_node(
                "ReduceMean",
                "n_red2",
                &["r1"],
                &["r2"],
                &[pb_attr_ints("axes", &[2]), pb_attr_int("keepdims", 0)],
            ),
            pb_node("Add", "n_gate", &["r2", "c_gate"], &["trans_gate"], &[]),
        ];
        for node in &nodes {
            pb_tag_bytes(&mut graph, 1, node);
        }

        pb_tag_str(&mut graph, 2, "melos_hnsep_synthetic_3way");

        let inits = [
            // Use non-zero tiny scale so ORT's algebraic optimizer preserves dynamic `[B, 2, 1025, T]` shape.
            pb_tensor_f32("c_zero", &[1], &[1e-12]),
            pb_tensor_f32("c_harm", &[1, 2, 1, 1], &[harm_gain, 0.0]),
            pb_tensor_f32("c_trans", &[1, 2, 1, 1], &[trans_gain, 0.0]),
            pb_tensor_f32("c_gate", &[1, 1, 1], &[gate_val]),
        ];
        for init in &inits {
            pb_tag_bytes(&mut graph, 5, init);
        }

        let in_vi = pb_value_info(
            "input",
            &[
                DimSpec::Param("B"),
                DimSpec::Val(2),
                DimSpec::Val(1025),
                DimSpec::Param("T"),
            ],
        );
        pb_tag_bytes(&mut graph, 11, &in_vi);

        let out_harm = pb_value_info(
            "output",
            &[
                DimSpec::Param("B"),
                DimSpec::Val(2),
                DimSpec::Val(1025),
                DimSpec::Param("T"),
            ],
        );
        let out_trans = pb_value_info(
            "mask_trans",
            &[
                DimSpec::Param("B"),
                DimSpec::Val(2),
                DimSpec::Val(1025),
                DimSpec::Param("T"),
            ],
        );
        let out_gate = pb_value_info(
            "trans_gate",
            &[DimSpec::Param("B"), DimSpec::Val(1), DimSpec::Param("T")],
        );
        pb_tag_bytes(&mut graph, 12, &out_harm);
        pb_tag_bytes(&mut graph, 12, &out_trans);
        pb_tag_bytes(&mut graph, 12, &out_gate);

        let mut opset = Vec::new();
        pb_tag_varint(&mut opset, 2, 17);

        let mut model = Vec::new();
        pb_tag_varint(&mut model, 1, 8); // ir_version = 8
        pb_tag_bytes(&mut model, 7, &graph);
        pb_tag_bytes(&mut model, 8, &opset);
        model
    }

    #[test]
    fn discover_hnsep_path_prefers_melos_and_respects_empty_disable() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();

        // Explicit empty string disables HN-SEP cleanly.
        assert_eq!(discover_hnsep_path(root, "").unwrap(), None);
        assert_eq!(discover_hnsep_path(root, "   ").unwrap(), None);

        // Only legacy model present -> auto and default melos path both fall back to legacy.
        let legacy = root.join("hnsep").join("vr").join("model.onnx");
        std::fs::create_dir_all(legacy.parent().unwrap()).unwrap();
        std::fs::write(&legacy, b"legacy").unwrap();
        assert_eq!(
            discover_hnsep_path(root, "auto").unwrap().as_deref(),
            Some(legacy.as_path())
        );
        assert_eq!(
            discover_hnsep_path(root, "./neural/melos-hnsep.onnx")
                .unwrap()
                .as_deref(),
            Some(legacy.as_path())
        );

        // Once neural/melos-hnsep.onnx is installed, auto and default path prefer it over legacy.
        let melos = root.join("neural").join("melos-hnsep.onnx");
        std::fs::create_dir_all(melos.parent().unwrap()).unwrap();
        std::fs::write(&melos, b"melos").unwrap();
        assert_eq!(
            discover_hnsep_path(root, "auto").unwrap().as_deref(),
            Some(melos.as_path())
        );
        assert_eq!(
            discover_hnsep_path(root, "./neural/melos-hnsep.onnx")
                .unwrap()
                .as_deref(),
            Some(melos.as_path())
        );
        // Explicit legacy path is still respected when user selects it directly.
        assert_eq!(
            discover_hnsep_path(root, "./hnsep/vr/model.onnx")
                .unwrap()
                .as_deref(),
            Some(legacy.as_path())
        );
    }

    #[test]
    fn synthetic_three_way_onnx_auto_detects_conserves_waveform_and_pads_short_t() {
        if crate::loader::resolve_ort_library_path(None).is_err() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let onnx_path = dir.path().join("melos-hnsep.onnx");
        let bytes = build_synthetic_three_way_hnsep_onnx(0.60, 0.25, 0.75);
        std::fs::write(&onnx_path, &bytes).unwrap();

        let sess = HnsepSession::load(&onnx_path, DevicePreference::Cpu)
            .expect("synthetic 3-output Opset-17 ONNX model must load");
        assert_eq!(sess.model_kind(), HnsepModelKind::MelosThreeWay);
        assert!(sess.is_three_way());
        assert!(!sess.requires_32hop_padding());
        sess.warmup().expect("3-way warmup must succeed");

        // 1. Short-frame (T = 3 < 8) edge-padding safety & exact output slicing back to T = 3
        let tiny_spec = Array4::<f32>::from_elem((1, 2, 1025, 3), 0.15);
        let tiny_out = sess.forward_three_way(tiny_spec.view()).unwrap();
        assert_eq!(tiny_out.mask_harm.dim(), (1, 2, 1025, 3));
        assert_eq!(tiny_out.mask_trans.as_ref().unwrap().dim(), (1, 2, 1025, 3));
        assert_eq!(tiny_out.trans_gate.as_ref().unwrap().dim(), (1, 1, 3));
        assert!((tiny_out.trans_gate_max - 0.75).abs() < 1e-5);
        assert!((tiny_out.mask_harm[[0, 0, 10, 1]] - 0.60).abs() < 1e-5);
        assert!((tiny_out.mask_trans.as_ref().unwrap()[[0, 0, 10, 1]] - 0.25).abs() < 1e-5);

        // 2. Full waveform 3-way separation with exact conservation
        let sr = 44_100.0_f32;
        let wave: Vec<f32> = (0..4410)
            .map(|i| {
                let t = i as f32 / sr;
                0.4 * (2.0 * std::f32::consts::PI * 330.0 * t).sin()
                    + 0.2 * (2.0 * std::f32::consts::PI * 2400.0 * t).cos()
            })
            .collect();
        let sep = sess.separate_three_way(&wave).unwrap();
        assert_eq!(sep.harmonic.len(), wave.len());
        assert_eq!(sep.breath.len(), wave.len());
        let tr = sep
            .transient
            .as_ref()
            .expect("transient must be reconstructed when trans_gate_max >= 0.08");
        assert_eq!(tr.len(), wave.len());
        assert!((sep.trans_gate_max - 0.75).abs() < 1e-5);

        // Exact sample-by-sample waveform conservation: harmonic + breath + transient == wave
        for i in 0..wave.len() {
            let recon = sep.harmonic[i] + sep.breath[i] + tr[i];
            assert!(
                (recon - wave[i]).abs() < 1e-5,
                "Conservation error at {i}: recon={recon}, wave={}",
                wave[i]
            );
        }
        // Interior scaling matches constant masks (0.60 harmonic, 0.25 transient, 0.15 breath)
        for i in 1024..3000 {
            assert!((sep.harmonic[i] - 0.60 * wave[i]).abs() < 1e-3);
            assert!((tr[i] - 0.25 * wave[i]).abs() < 1e-3);
            assert!((sep.breath[i] - 0.15 * wave[i]).abs() < 1e-3);
        }

        // 3. Tiny 100-sample audio (T = 2 < 8) succeeds with exact conservation
        let short_wave = &wave[..100];
        let short_sep = sess.separate_three_way(short_wave).unwrap();
        assert_eq!(short_sep.harmonic.len(), 100);
        let short_tr = short_sep.transient.as_ref().unwrap();
        for i in 0..100 {
            assert!(
                (short_sep.harmonic[i] + short_sep.breath[i] + short_tr[i] - short_wave[i]).abs()
                    < 1e-5
            );
        }

        // 4. Backwards-compatible 2-way separate() preserves harmonic + aperiodic == wave
        let (h2, ap2) = sess.separate(&wave).unwrap();
        for i in 0..wave.len() {
            assert!((h2[i] + ap2[i] - wave[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn synthetic_three_way_onnx_skips_transient_istft_below_gate_threshold() {
        if crate::loader::resolve_ort_library_path(None).is_err() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let onnx_path = dir.path().join("melos-hnsep-lowgate.onnx");
        let bytes = build_synthetic_three_way_hnsep_onnx(0.70, 0.25, 0.02);
        std::fs::write(&onnx_path, &bytes).unwrap();

        let sess = HnsepSession::load(&onnx_path, DevicePreference::Cpu).unwrap();
        assert!(sess.is_three_way());

        let wave: Vec<f32> = (0..2205)
            .map(|i| 0.35 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 44_100.0).sin())
            .collect();
        let sep = sess.separate_three_way(&wave).unwrap();
        assert!(
            sep.trans_gate_max < TRANSIENT_GATE_SKIP_THRESHOLD,
            "gate max should be 0.02, got {}",
            sep.trans_gate_max
        );
        assert!(
            sep.transient.is_none(),
            "transient ISTFT must be skipped when trans_gate_max < 0.08"
        );
        for i in 0..wave.len() {
            assert!((sep.harmonic[i] + sep.breath[i] - wave[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn melos_three_way_cache_tag_fingerprints_updated_weights_and_chunks_long_wav() {
        let dir = tempfile::tempdir().unwrap();
        let p1 = dir.path().join("melos-hnsep.onnx");
        let p2 = dir.path().join("melos-hnsep-v2.onnx");
        let b1 = build_synthetic_three_way_hnsep_onnx(0.60, 0.25, 0.75);
        let b2 = build_synthetic_three_way_hnsep_onnx(0.75, 0.15, 0.80);
        std::fs::write(&p1, &b1).unwrap();
        std::fs::write(&p2, &b2).unwrap();

        let tag1 = compute_hnsep_cache_tag(HnsepModelKind::MelosThreeWay, &p1, None);
        let tag2 = compute_hnsep_cache_tag(HnsepModelKind::MelosThreeWay, &p2, None);
        assert!(tag1.starts_with("melos_"), "expected fingerprinted tag, got {tag1}");
        assert!(tag2.starts_with("melos_"), "expected fingerprinted tag, got {tag2}");
        assert_ne!(tag1, tag2, "updated weights must auto-invalidate prior disk caches");

        // Verify streaming full-file hash detects a single-byte mutation deep inside the interior (>16 KB).
        let mid_a = dir.path().join("mid_a.onnx");
        let mid_b = dir.path().join("mid_b.onnx");
        let mut blob = vec![0x5Au8; 40_000];
        std::fs::write(&mid_a, &blob).unwrap();
        blob[20_000] ^= 0x01;
        std::fs::write(&mid_b, &blob).unwrap();
        let fp_a = file_content_fingerprint(&mid_a).unwrap();
        let fp_b = file_content_fingerprint(&mid_b).unwrap();
        assert_eq!(fp_a.0, fp_b.0);
        assert_ne!(fp_a.1, fp_b.1, "full-file fingerprint must detect interior byte changes");

        if crate::loader::resolve_ort_library_path(None).is_err() {
            return;
        }
        // Verify >12s long waveform triggers chunked OLA with exact conservation
        let sess = HnsepSession::load(&p1, DevicePreference::Cpu).unwrap();
        assert_eq!(sess.cache_tag(), tag1);
        let n_long = 13 * 44_100;
        let wave: Vec<f32> = (0..n_long)
            .map(|i| 0.35 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 44_100.0).sin())
            .collect();
        let sep = sess.separate_three_way(&wave).unwrap();
        let tr = sep.transient.as_ref().unwrap();
        assert_eq!(sep.harmonic.len(), n_long);
        for i in (0..n_long).step_by(37) {
            let recon = sep.harmonic[i] + sep.breath[i] + tr[i];
            assert!((recon - wave[i]).abs() < 1e-5, "chunked OLA conservation err at {i}");
        }
    }
}
