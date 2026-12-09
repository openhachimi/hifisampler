use std::path::{Path, PathBuf};
use std::sync::Arc;

use ndarray::{ArrayView2, ArrayView3};

use crate::device::{DevicePreference, ExecutionProvider, SessionConfig};
use crate::error::OnnxError;
use crate::runtime::OrtRuntime;
use crate::session::OrtSession;

/// Default relative path for the PC-NSF-HiFiGAN ONNX vocoder model.
pub const DEFAULT_VOCODER_ONNX_PATH: &str = "pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/model.onnx";

/// Resolve a configured vocoder path to an `.onnx` file (no `.ckpt` PyTorch loading).
///
/// If a `.ckpt` path is supplied, this checks for a sibling `.onnx` file (e.g. `model.onnx`)
/// before falling back to [`DEFAULT_VOCODER_ONNX_PATH`].
pub fn resolve_vocoder_path(configured_path: impl AsRef<Path>) -> Result<PathBuf, OnnxError> {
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
        // Pure-ONNX engine: map `.ckpt` or extensionless path to sibling `.onnx`.
        let sibling_onnx = raw.with_extension("onnx");
        checked.push(sibling_onnx.clone());
        if sibling_onnx.is_file() {
            return Ok(sibling_onnx);
        }
        if let Some(parent) = raw.parent() {
            let model_onnx = parent.join("model.onnx");
            checked.push(model_onnx.clone());
            if model_onnx.is_file() {
                return Ok(model_onnx);
            }
        }
    }

    let default_rel = PathBuf::from(DEFAULT_VOCODER_ONNX_PATH);
    checked.push(default_rel.clone());
    if default_rel.is_file() {
        log::warn!(
            "Configured vocoder path '{}' not found; using default '{}'",
            raw.display(),
            default_rel.display()
        );
        return Ok(default_rel);
    }

    // Also search ancestor directories (useful when running inside `rust/` or test binaries).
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
            let candidate = dir.join(DEFAULT_VOCODER_ONNX_PATH);
            if !checked.contains(&candidate) {
                checked.push(candidate.clone());
                if candidate.is_file() {
                    return Ok(candidate);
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

/// ONNX Runtime inference session for the PC-NSF-HiFiGAN vocoder (`mel` + `f0` -> `waveform`).
pub struct VocoderSession {
    inner: OrtSession,
    mel_input_name: String,
    f0_input_name: String,
    output_name: String,
    n_mels: usize,
}

impl VocoderSession {
    /// Load a vocoder ONNX model with [`DevicePreference`].
    pub fn load(path: impl AsRef<Path>, device: DevicePreference) -> Result<Self, OnnxError> {
        Self::load_with_config(path, &SessionConfig::with_device(device))
    }

    /// Load a vocoder ONNX model with full [`SessionConfig`].
    pub fn load_with_config(
        path: impl AsRef<Path>,
        config: &SessionConfig,
    ) -> Result<Self, OnnxError> {
        let resolved = resolve_vocoder_path(path)?;
        let inner = OrtSession::from_file(resolved, config)?;
        Self::from_session(inner)
    }

    /// Load a vocoder ONNX model using an explicit [`OrtRuntime`].
    pub fn load_with_runtime(
        runtime: Arc<OrtRuntime>,
        path: impl AsRef<Path>,
        config: &SessionConfig,
    ) -> Result<Self, OnnxError> {
        let resolved = resolve_vocoder_path(path)?;
        let inner = OrtSession::from_file_with_runtime(runtime, resolved, config)?;
        Self::from_session(inner)
    }

    fn from_session(inner: OrtSession) -> Result<Self, OnnxError> {
        let inputs = inner.inputs();
        let outputs = inner.outputs();

        let mel_meta = inputs
            .iter()
            .find(|m| m.name == "mel")
            .or_else(|| inputs.first())
            .ok_or_else(|| OnnxError::InvalidModel {
                path: inner.model_path().to_path_buf(),
                message: "vocoder ONNX model has no inputs".to_string(),
            })?;

        let f0_meta = inputs
            .iter()
            .find(|m| m.name == "f0")
            .or_else(|| inputs.get(1))
            .ok_or_else(|| OnnxError::InvalidModel {
                path: inner.model_path().to_path_buf(),
                message: "vocoder ONNX model requires 2 inputs (mel, f0)".to_string(),
            })?;

        let out_meta = outputs
            .iter()
            .find(|m| m.name == "waveform")
            .or_else(|| outputs.first())
            .ok_or_else(|| OnnxError::InvalidModel {
                path: inner.model_path().to_path_buf(),
                message: "vocoder ONNX model has no outputs".to_string(),
            })?;

        let n_mels = mel_meta
            .dims
            .get(2)
            .copied()
            .filter(|&d| d > 0)
            .unwrap_or(128) as usize;

        Ok(Self {
            mel_input_name: mel_meta.name.clone(),
            f0_input_name: f0_meta.name.clone(),
            output_name: out_meta.name.clone(),
            n_mels,
            inner,
        })
    }
}

/// Maximum Mel frame count synthesized in a single unchunked vocoder pass (~17.8s at 44.1kHz / hop 512).
/// Longer phrases are split into context-padded windows around minimum-energy frames to prevent
/// DirectML D3D12 intermediate activation OOM and Windows 2-second WDDM TDR resets.
const VOCODER_CHUNK_THRESHOLD_FRAMES: usize = 1536;
const VOCODER_CHUNK_TARGET_FRAMES: usize = 1280;
const VOCODER_CHUNK_SEARCH_RADIUS: usize = 128;
const VOCODER_CHUNK_HALF_OVERLAP_FRAMES: usize = 4;
const VOCODER_CHUNK_CONTEXT_FRAMES: usize = 16;
const VOCODER_MIN_TAIL_FRAMES: usize = 256;
const MAX_VOCODER_FRAMES: usize = 160_000;

fn compute_vocoder_chunk_splits(mel_frames_by_bins: ArrayView2<'_, f32>) -> Vec<usize> {
    let frames = mel_frames_by_bins.nrows();
    if frames <= VOCODER_CHUNK_THRESHOLD_FRAMES {
        return vec![0, frames];
    }

    let mut splits = Vec::with_capacity(frames / VOCODER_CHUNK_TARGET_FRAMES + 2);
    splits.push(0);
    let mut cur = 0usize;

    while frames.saturating_sub(cur) > VOCODER_CHUNK_THRESHOLD_FRAMES {
        let target = cur + VOCODER_CHUNK_TARGET_FRAMES;
        let min_lo = cur + VOCODER_MIN_TAIL_FRAMES;
        let max_hi = frames.saturating_sub(VOCODER_MIN_TAIL_FRAMES);
        if min_lo >= max_hi {
            break;
        }
        let lo = target
            .saturating_sub(VOCODER_CHUNK_SEARCH_RADIUS)
            .clamp(min_lo, max_hi);
        let hi = (target + VOCODER_CHUNK_SEARCH_RADIUS).clamp(lo, max_hi);

        let mut best_t = target.clamp(lo, hi);
        let mut best_energy = f32::INFINITY;
        for t in lo..=hi {
            let energy: f32 = mel_frames_by_bins
                .row(t)
                .iter()
                .map(|&v| v.clamp(-20.0, 20.0).exp())
                .sum();
            if energy < best_energy {
                best_energy = energy;
                best_t = t;
            }
        }
        splits.push(best_t);
        cur = best_t;
    }

    splits.push(frames);
    splits
}

fn synthesize_chunked_with<F>(
    mel: ArrayView3<'_, f32>,
    f0: ArrayView2<'_, f32>,
    mut run_window: F,
) -> Result<(Vec<f32>, f64), OnnxError>
where
    F: FnMut(ArrayView3<'_, f32>, ArrayView2<'_, f32>) -> Result<(Vec<f32>, f64), OnnxError>,
{
    let (batch, frames, _) = mel.dim();
    if batch != 1 || frames <= VOCODER_CHUNK_THRESHOLD_FRAMES {
        return run_window(mel, f0);
    }

    let splits = compute_vocoder_chunk_splits(mel.index_axis(ndarray::Axis(0), 0));
    if splits.len() <= 2 {
        return run_window(mel, f0);
    }

    let num_chunks = splits.len() - 1;
    let half_ov = VOCODER_CHUNK_HALF_OVERLAP_FRAMES;
    let ov_frames = half_ov * 2;
    let ctx = VOCODER_CHUNK_CONTEXT_FRAMES;

    let mut total_wait_ms = 0.0_f64;
    let mut hop_samples_opt: Option<usize> = None;
    let mut out_wav: Vec<f32> = Vec::new();

    for k in 0..num_chunks {
        let valid_start = if k == 0 { 0 } else { splits[k] - half_ov };
        let valid_end = if k + 1 == num_chunks {
            frames
        } else {
            splits[k + 1] + half_ov
        };
        let in_start = valid_start.saturating_sub(ctx);
        let in_end = (valid_end + ctx).min(frames);
        let in_frames = in_end - in_start;

        let (chunk_wav, wait_ms) = run_window(
            mel.slice(ndarray::s![.., in_start..in_end, ..]),
            f0.slice(ndarray::s![.., in_start..in_end]),
        )?;
        total_wait_ms += wait_ms;

        let hop_samples = match hop_samples_opt {
            Some(h) => h,
            None => {
                if in_frames == 0 || chunk_wav.is_empty() || chunk_wav.len() % in_frames != 0 {
                    return Err(OnnxError::ShapeMismatch {
                        expected: format!("chunk waveform divisible by {in_frames} frames"),
                        actual: format!("{} samples", chunk_wav.len()),
                    });
                }
                let h = chunk_wav.len() / in_frames;
                hop_samples_opt = Some(h);
                out_wav.resize(frames * h, 0.0);
                h
            }
        };

        if chunk_wav.len() != in_frames * hop_samples {
            return Err(OnnxError::ShapeMismatch {
                expected: format!(
                    "{} samples ({in_frames} * {hop_samples})",
                    in_frames * hop_samples
                ),
                actual: format!("{} samples", chunk_wav.len()),
            });
        }

        let trim_l = (valid_start - in_start) * hop_samples;
        let trim_r = (in_end - valid_end) * hop_samples;
        let valid_wav = &chunk_wav[trim_l..chunk_wav.len() - trim_r];
        let ov_samples = ov_frames * hop_samples;
        let dst_base = valid_start * hop_samples;

        let steady_local_start = if k == 0 { 0 } else { ov_samples };
        let steady_local_end = if k + 1 == num_chunks {
            valid_wav.len()
        } else {
            valid_wav.len() - ov_samples
        };

        // 1. Fade-in overlap with previous chunk: weight = sin^2(pi/2 * (i + 0.5) / ov_samples)
        if k > 0 {
            let inv_n = 1.0 / (ov_samples as f64);
            for i in 0..ov_samples {
                let theta = std::f64::consts::FRAC_PI_2 * ((i as f64) + 0.5) * inv_n;
                let w_in = theta.sin().powi(2) as f32;
                out_wav[dst_base + i] += valid_wav[i] * w_in;
            }
        }

        // 2. Interior steady-state region: weight = 1.0
        out_wav[dst_base + steady_local_start..dst_base + steady_local_end]
            .copy_from_slice(&valid_wav[steady_local_start..steady_local_end]);

        // 3. Fade-out overlap into next chunk: weight = cos^2(pi/2 * (i + 0.5) / ov_samples)
        if k + 1 < num_chunks {
            let inv_n = 1.0 / (ov_samples as f64);
            for i in 0..ov_samples {
                let theta = std::f64::consts::FRAC_PI_2 * ((i as f64) + 0.5) * inv_n;
                let w_out = theta.cos().powi(2) as f32;
                out_wav[dst_base + steady_local_end + i] = valid_wav[steady_local_end + i] * w_out;
            }
        }
    }

    Ok((out_wav, total_wait_ms))
}

impl VocoderSession {
    fn synthesize_single_timed(
        &self,
        mel: ArrayView3<'_, f32>,
        f0: ArrayView2<'_, f32>,
    ) -> Result<(Vec<f32>, f64), OnnxError> {
        let (batch, frames, mel_bins) = mel.dim();
        let (f0_batch, f0_frames) = f0.dim();

        let mel_std = mel.as_standard_layout();
        let f0_std = f0.as_standard_layout();
        let mel_slice = mel_std.as_slice().ok_or_else(|| OnnxError::InvalidInput {
            message: "mel array could not be viewed as contiguous slice".to_string(),
        })?;
        let f0_slice = f0_std.as_slice().ok_or_else(|| OnnxError::InvalidInput {
            message: "f0 array could not be viewed as contiguous slice".to_string(),
        })?;

        let mel_dims = [batch as i64, frames as i64, mel_bins as i64];
        let f0_dims = [f0_batch as i64, f0_frames as i64];

        let (mut outputs, gpu_wait_ms) = self.inner.run_f32_timed(
            &[
                (&self.mel_input_name, &mel_dims, mel_slice),
                (&self.f0_input_name, &f0_dims, f0_slice),
            ],
            &[&self.output_name],
        )?;

        let (_, waveform) = outputs.pop().ok_or_else(|| OnnxError::InvalidInput {
            message: "vocoder returned empty output vector".to_string(),
        })?;
        Ok((waveform, gpu_wait_ms))
    }

    /// Run vocoder inference on `mel` `[B, T, n_mels]` (`[1, T, 128]`) and `f0` `[B, T]` (`[1, T]`),
    /// returning `(waveform, gpu_wait_ms)`.
    pub fn synthesize_timed(
        &self,
        mel: ArrayView3<'_, f32>,
        f0: ArrayView2<'_, f32>,
    ) -> Result<(Vec<f32>, f64), OnnxError> {
        let (batch, frames, mel_bins) = mel.dim();
        let (f0_batch, f0_frames) = f0.dim();

        if batch == 0 || frames == 0 {
            return Err(OnnxError::ShapeMismatch {
                expected: format!("[1, T>0, {}]", self.n_mels),
                actual: format!("[{batch}, {frames}, {mel_bins}]"),
            });
        }
        if frames > MAX_VOCODER_FRAMES {
            return Err(OnnxError::InvalidInput {
                message: format!(
                    "vocoder frame count {frames} exceeds safety limit ({MAX_VOCODER_FRAMES})"
                ),
            });
        }
        if mel_bins != self.n_mels {
            return Err(OnnxError::ShapeMismatch {
                expected: format!("[{batch}, {frames}, {}]", self.n_mels),
                actual: format!("[{batch}, {frames}, {mel_bins}]"),
            });
        }
        if f0_batch != batch || f0_frames != frames {
            return Err(OnnxError::ShapeMismatch {
                expected: format!("f0 shape [{batch}, {frames}]"),
                actual: format!("f0 shape [{f0_batch}, {f0_frames}]"),
            });
        }

        synthesize_chunked_with(mel, f0, |m_win, f_win| {
            self.synthesize_single_timed(m_win, f_win)
        })
    }

    /// Run vocoder inference on `mel` `[B, T, n_mels]` (`[1, T, 128]`) and `f0` `[B, T]` (`[1, T]`).
    pub fn synthesize(
        &self,
        mel: ArrayView3<'_, f32>,
        f0: ArrayView2<'_, f32>,
    ) -> Result<Vec<f32>, OnnxError> {
        self.synthesize_timed(mel, f0).map(|(wav, _)| wav)
    }

    /// Convenience wrapper taking `[T, 128]` Mel frames and `[T]` F0 slice, returning `(waveform, gpu_wait_ms)`.
    pub fn synthesize_frames_timed(
        &self,
        mel_frames_by_bins: ArrayView2<'_, f32>,
        f0: &[f32],
    ) -> Result<(Vec<f32>, f64), OnnxError> {
        let mel_3d = mel_frames_by_bins.insert_axis(ndarray::Axis(0));
        let f0_2d =
            ArrayView2::from_shape((1, f0.len()), f0).map_err(|e| OnnxError::InvalidInput {
                message: format!("failed to reshape f0 slice: {e}"),
            })?;
        self.synthesize_timed(mel_3d, f0_2d)
    }

    /// Convenience wrapper taking `[T, 128]` Mel frames and `[T]` F0 slice.
    pub fn synthesize_frames(
        &self,
        mel_frames_by_bins: ArrayView2<'_, f32>,
        f0: &[f32],
    ) -> Result<Vec<f32>, OnnxError> {
        self.synthesize_frames_timed(mel_frames_by_bins, f0)
            .map(|(wav, _)| wav)
    }

    /// Convenience wrapper taking `[128, T]` (`[n_mels, n_frames]`, matching `hifi_dsp`) and `[T]` F0,
    /// returning `(waveform, gpu_wait_ms)`.
    pub fn synthesize_mels_by_frames_timed(
        &self,
        mel_bins_by_frames: ArrayView2<'_, f32>,
        f0: &[f32],
    ) -> Result<(Vec<f32>, f64), OnnxError> {
        self.synthesize_frames_timed(mel_bins_by_frames.t(), f0)
    }

    /// Convenience wrapper taking `[128, T]` (`[n_mels, n_frames]`, matching `hifi_dsp`) and `[T]` F0.
    pub fn synthesize_mels_by_frames(
        &self,
        mel_bins_by_frames: ArrayView2<'_, f32>,
        f0: &[f32],
    ) -> Result<Vec<f32>, OnnxError> {
        self.synthesize_mels_by_frames_timed(mel_bins_by_frames, f0)
            .map(|(wav, _)| wav)
    }

    /// Run a short dummy forward pass to warm up execution provider kernels (matching `backend/models.py`).
    pub fn warmup(&self) -> Result<(), OnnxError> {
        let dummy_mel = ndarray::Array3::<f32>::zeros((1, 20, self.n_mels));
        let dummy_f0 = ndarray::Array2::<f32>::from_elem((1, 20), 440.0);
        let _ = self.synthesize(dummy_mel.view(), dummy_f0.view())?;
        Ok(())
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

    pub fn n_mels(&self) -> usize {
        self.n_mels
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, Array3};

    #[test]
    fn chunked_vocoder_reconstructs_exact_signal_and_picks_silence_splits() {
        let total_frames = 3200usize;
        let hop = 512usize;
        let mut mel = Array3::<f32>::from_elem((1, total_frames, 128), -2.0);
        // Place low-energy silence dips near expected split points (1260 and 2510)
        mel.slice_mut(ndarray::s![0, 1255..1265, ..]).fill(-11.5);
        mel.slice_mut(ndarray::s![0, 2505..2515, ..]).fill(-11.5);

        let splits = compute_vocoder_chunk_splits(mel.index_axis(ndarray::Axis(0), 0));
        assert_eq!(splits.first().copied(), Some(0));
        assert_eq!(splits.last().copied(), Some(total_frames));
        assert!(splits.len() >= 4);
        assert!((1255..1265).contains(&splits[1]), "splits={splits:?}");
        assert!((2505..2515).contains(&splits[2]), "splits={splits:?}");

        // Deterministic synthetic window function whose global sample index is encoded via f0:
        // verify partition-of-unity (`sin^2 + cos^2 == 1`) reproduces a constant/ramp signal seamlessly!
        let mut f0_ramp = Array2::<f32>::zeros((1, total_frames));
        for t in 0..total_frames {
            f0_ramp[[0, t]] = t as f32;
        }
        let mut window_calls = 0usize;
        let (wav, wait_ms) = synthesize_chunked_with(mel.view(), f0_ramp.view(), |m_w, f_w| {
            window_calls += 1;
            let w_frames = m_w.dim().1;
            assert!(
                w_frames <= VOCODER_CHUNK_THRESHOLD_FRAMES + 2 * VOCODER_CHUNK_CONTEXT_FRAMES + 16
            );
            let mut buf = Vec::with_capacity(w_frames * hop);
            for t in 0..w_frames {
                let base_frame = f_w[[0, t]] as usize;
                for s in 0..hop {
                    let global_sample = (base_frame * hop + s) as f32;
                    buf.push((global_sample * 0.001).sin());
                }
            }
            Ok((buf, 1.5))
        })
        .unwrap();

        assert!(window_calls >= 3);
        assert!((wait_ms - (window_calls as f64) * 1.5).abs() < 1e-9);
        assert_eq!(wav.len(), total_frames * hop);
        for (idx, &sample) in wav.iter().enumerate() {
            let expected = ((idx as f32) * 0.001).sin();
            assert!(
                (sample - expected).abs() < 1e-5,
                "mismatch at sample {idx}: got {sample}, expected {expected}"
            );
        }
    }
}
