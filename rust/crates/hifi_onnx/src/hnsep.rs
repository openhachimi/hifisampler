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

/// Legacy 1-output VR HN-SEP ONNX relative fallback paths.
pub const LEGACY_HNSEP_ONNX_PATHS: &[&str] = &["hnsep/vr/model.onnx", "hnsep/vr/model_fp16.onnx"];

/// Default relative path candidates for the HN-SEP ONNX model, preferring
/// `neural/melos-hnsep.onnx` when present and falling back to `hnsep/vr/model.onnx`.
pub const DEFAULT_HNSEP_ONNX_PATHS: &[&str] = &[
    "neural/melos-hnsep.onnx",
    "neural/melos-hnsep_fp16.onnx",
    "hnsep/vr/model.onnx",
    "hnsep/vr/model_fp16.onnx",
];

/// Minimum time frames enforced via edge-replication for 3-output `MelosHnsepTransientNet`
/// (prevents DirectML short-window shape failures on 10-30ms UTAU notes).
pub const MIN_HNSEP_THREE_WAY_FRAMES: usize = 8;

/// Threshold below which 3-output `MelosHnsepTransientNet` skips the transient ISTFT completely.
pub const TRANSIENT_GATE_SKIP_THRESHOLD: f32 = 0.08;

/// Auto-detected HN-SEP ONNX topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HnsepModelKind {
    /// Legacy 1-output `hnsep/vr/model.onnx` (`input -> output`, uses `32 * hop` padding).
    LegacyTwoWay,
    /// Melos Route A 3-output `neural/melos-hnsep.onnx` (`input -> output, mask_trans, trans_gate`,
    /// no `32 * hop` padding, only `T < 8` edge-padding).
    MelosThreeWay,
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

        if candidate
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("onnx"))
        {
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

    if raw
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("onnx"))
    {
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

/// ONNX Runtime inference session for harmonic-noise / plosive-transient separation.
///
/// Auto-detects at model load time:
/// - **Legacy 1-output** `hnsep/vr/model.onnx` (`input -> output`): preserves `32 * hop` padding
///   and 2-way `y_harm / y_breath` separation bit-compatibly.
/// - **Route A 3-output** `neural/melos-hnsep.onnx` (`input -> output, mask_trans, trans_gate`):
///   skips `32 * hop` padding (edge-padding only when `T < 8`), and skips transient ISTFT
///   completely when `trans_gate_max < 0.08`.
pub struct HnsepSession {
    inner: OrtSession,
    config: HnsepConfig,
    model_kind: HnsepModelKind,
    input_name: String,
    output_name: String,
    mask_trans_name: Option<String>,
    trans_gate_name: Option<String>,
}

impl HnsepSession {
    /// Load an HN-SEP ONNX model (resolving `.pt` config paths to sibling `.onnx` if present).
    pub fn load(path: impl AsRef<Path>, device: DevicePreference) -> Result<Self, OnnxError> {
        Self::load_with_config(path, &SessionConfig::with_device(device))
    }

    /// Load an HN-SEP ONNX model with full [`SessionConfig`].
    pub fn load_with_config(
        path: impl AsRef<Path>,
        config: &SessionConfig,
    ) -> Result<Self, OnnxError> {
        let resolved = resolve_hnsep_path(path)?;
        let inner = OrtSession::from_file(resolved, config)?;
        Self::from_session(inner)
    }

    /// Load an HN-SEP ONNX model using an explicit [`OrtRuntime`].
    pub fn load_with_runtime(
        runtime: Arc<OrtRuntime>,
        path: impl AsRef<Path>,
        config: &SessionConfig,
    ) -> Result<Self, OnnxError> {
        let resolved = resolve_hnsep_path(path)?;
        let inner = OrtSession::from_file_with_runtime(runtime, resolved, config)?;
        Self::from_session(inner)
    }

    fn from_session(inner: OrtSession) -> Result<Self, OnnxError> {
        let inputs = inner.inputs();
        let outputs = inner.outputs();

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

        let (model_kind, mask_trans_name, trans_gate_name) =
            match (mask_trans_meta, trans_gate_meta) {
                (Some(mt), Some(tg)) => (
                    HnsepModelKind::MelosThreeWay,
                    Some(mt.name.clone()),
                    Some(tg.name.clone()),
                ),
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

        Ok(Self {
            input_name: in_meta.name.clone(),
            output_name: out_meta.name.clone(),
            mask_trans_name,
            trans_gate_name,
            model_kind,
            config: cfg,
            inner,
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

        match self.model_kind {
            HnsepModelKind::LegacyTwoWay => {
                let (mut outputs, gpu_wait_ms) = self.inner.run_f32_timed(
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
                            path: self.inner.model_path().to_path_buf(),
                            message: "3-way HN-SEP missing mask_trans output name".to_string(),
                        })?;
                let tg_name =
                    self.trans_gate_name
                        .as_deref()
                        .ok_or_else(|| OnnxError::InvalidModel {
                            path: self.inner.model_path().to_path_buf(),
                            message: "3-way HN-SEP missing trans_gate output name".to_string(),
                        })?;

                let (outputs, gpu_wait_ms) = self.inner.run_f32_timed(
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
    /// an [`HnsepStft`] configured from this session's `n_fft` / `hop_length`.
    ///
    /// - Legacy 1-output models keep `32 * hop` padding and return `transient = None`,
    ///   `breath = wave - harmonic`.
    /// - 3-output `MelosHnsepTransientNet` skips `32 * hop` padding (edge-padding only when `T < 8`),
    ///   skips the transient ISTFT completely when `trans_gate_max < 0.08`, and guarantees exact
    ///   waveform conservation `breath = wave - harmonic - transient`.
    pub fn separate_three_way(&self, wave: &[f32]) -> Result<HnsepSeparation, OnnxError> {
        let stft = HnsepStft::new(self.config.n_fft, self.config.hop_length).map_err(|e| {
            OnnxError::InvalidInput {
                message: format!("failed to initialize HnsepStft: {e}"),
            }
        })?;
        self.separate_three_way_with_stft(wave, &stft)
    }

    /// Perform full waveform 3-way separation using a caller-owned [`HnsepStft`] instance.
    pub fn separate_three_way_with_stft(
        &self,
        wave: &[f32],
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

        let prepared = match self.model_kind {
            HnsepModelKind::LegacyTwoWay => stft.prepare_input(wave),
            HnsepModelKind::MelosThreeWay => stft.prepare_input_direct(wave),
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
        let f = self.config.expected_freq_bins.unwrap_or(1025);
        let dummy = Array4::<f32>::zeros((1, 2, f, 32));
        let _ = self.forward_three_way(dummy.view())?;
        Ok(())
    }

    pub fn config(&self) -> &HnsepConfig {
        &self.config
    }

    pub fn model_kind(&self) -> HnsepModelKind {
        self.model_kind
    }

    pub fn is_three_way(&self) -> bool {
        self.model_kind == HnsepModelKind::MelosThreeWay
    }

    pub fn requires_32hop_padding(&self) -> bool {
        self.model_kind == HnsepModelKind::LegacyTwoWay
    }

    pub fn execution_provider(&self) -> &ExecutionProvider {
        self.inner.execution_provider()
    }

    pub fn is_gpu_ep(&self) -> bool {
        self.inner.is_gpu_ep()
    }

    pub fn fallback_reason(&self) -> Option<&str> {
        self.inner.fallback_reason()
    }

    pub fn model_path(&self) -> &Path {
        self.inner.model_path()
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
}
