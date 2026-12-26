use crate::phrase_mgr::{PhraseBatchRequest, WavtoolStepRequest};
use crate::stats::StatsCollector;
use hifi_core::utau::{note_to_midi, parse_flags, parse_tempo, UtauFlags};
use hifi_onnx::HnsepMaskOutput;
use ndarray::{Array2, Array4, ArrayView2};
use std::path::{Path, PathBuf};

/// Errors produced during note synthesis.
#[derive(Debug)]
pub enum ResampleError {
    InputNotFound(String),
    BadInput(String),
    Internal(String),
}

impl std::fmt::Display for ResampleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ResampleError::InputNotFound(msg) => write!(f, "{msg}"),
            ResampleError::BadInput(msg) => write!(f, "{msg}"),
            ResampleError::Internal(msg) => write!(f, "{msg}"),
        }
    }
}

/// Build the exact `.melos.bin` feature cache path for `in_file` and `flags`.
pub fn build_feature_cache_path(in_file: &Path, flags: &UtauFlags) -> PathBuf {
    build_feature_cache_path_with_hnsep_tag(in_file, flags, "")
}

/// Build the `.melos.bin` feature cache path, optionally suffixed with an active HN-SEP model tag
/// so switching HN-SEP models never serves stale separated Mel features from another model.
pub fn build_feature_cache_path_with_hnsep_tag(
    in_file: &Path,
    flags: &UtauFlags,
    hnsep_tag: &str,
) -> PathBuf {
    let stem = in_file
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("audio");
    let base_name = flags.feature_cache_filename(stem);
    let tag = hnsep_tag.trim();
    if tag.is_empty() {
        in_file.with_file_name(base_name)
    } else if let Some(prefix) = base_name.strip_suffix(".melos.bin") {
        in_file.with_file_name(format!("{prefix}_{tag}.melos.bin"))
    } else {
        in_file.with_file_name(format!("{base_name}_{tag}"))
    }
}

/// Unpacked synthesis arguments passed into `Resampler`.
#[derive(Debug, Clone)]
pub struct ResampleJob {
    pub in_file: PathBuf,
    pub out_file: String,
    pub pitch_midi: f64,
    pub velocity: f64,
    pub flags: UtauFlags,
    pub offset_ms: f64,
    pub length_ms: usize,
    pub consonant_ms: f64,
    pub cutoff_ms: f64,
    pub volume: f64,
    pub modulation: f64,
    pub tempo: f64,
    pub pitch_string: String,
}

impl ResampleJob {
    pub fn from_raw_args(raw_args: &[String]) -> Result<Self, ResampleError> {
        if raw_args.len() < 4 {
            return Err(ResampleError::BadInput(format!(
                "Expected at least 4 UTAU arguments, got {}",
                raw_args.len()
            )));
        }

        let normalized_storage: Vec<String>;
        let args: &[String] = if raw_args.len() == 12 && raw_args[10].trim().starts_with('!') {
            // Classic UTAU unquoted empty `@set flag=` shifts 13 positional args down to 12
            // (`!tempo` lands at index 10 instead of 11). Re-insert empty flags at index 4.
            let mut v = Vec::with_capacity(13);
            v.extend_from_slice(&raw_args[..4]);
            v.push(String::new());
            v.extend_from_slice(&raw_args[4..]);
            normalized_storage = v;
            &normalized_storage
        } else {
            raw_args
        };

        fn arg_or<'a>(args: &'a [String], i: usize, def: &'a str) -> &'a str {
            args.get(i).map(String::as_str).unwrap_or(def)
        }

        fn parse_f64_arg(raw: &str, err_msg: &str) -> Result<f64, ResampleError> {
            let s = raw.trim();
            let v = if s.contains(',') && !s.contains('.') {
                s.replace(',', ".").parse::<f64>()
            } else {
                s.parse::<f64>()
            }
            .map_err(|_| ResampleError::BadInput(err_msg.to_string()))?;
            if !v.is_finite() {
                return Err(ResampleError::BadInput(err_msg.to_string()));
            }
            Ok(v)
        }

        let pitch_midi =
            note_to_midi(&args[2]).map_err(|e| ResampleError::BadInput(e.to_string()))? as f64;
        let velocity: f64 = parse_f64_arg(&args[3], &format!("Invalid velocity: {}", args[3]))?;
        let flags = parse_flags(arg_or(args, 4, ""));
        let offset_ms: f64 = parse_f64_arg(arg_or(args, 5, "0"), "Invalid offset")?;
        let length_raw: f64 = parse_f64_arg(arg_or(args, 6, "1000"), "Invalid length")?;
        let length_ms = (length_raw.round() as isize).max(1) as usize;
        let consonant_ms: f64 = parse_f64_arg(arg_or(args, 7, "0"), "Invalid consonant")?;
        let cutoff_ms: f64 = parse_f64_arg(arg_or(args, 8, "0"), "Invalid cutoff")?;
        let volume: f64 = parse_f64_arg(arg_or(args, 9, "100"), "Invalid volume")?;
        let modulation: f64 = parse_f64_arg(arg_or(args, 10, "0"), "Invalid modulation")?;
        let tempo = parse_tempo(arg_or(args, 11, "!100"))
            .map_err(|e| ResampleError::BadInput(e.to_string()))?;
        let pitch_string = arg_or(args, 12, "AA").to_string();

        Ok(Self {
            in_file: PathBuf::from(&args[0]),
            out_file: args[1].clone(),
            pitch_midi,
            velocity,
            flags,
            offset_ms,
            length_ms,
            consonant_ms,
            cutoff_ms,
            volume,
            modulation,
            tempo,
            pitch_string,
        })
    }

    /// Normalized dynamic expression coupling `Hd / 100.0` in `[-1.0, 1.0]` (`0.0` when `Hd == 0`).
    #[inline]
    pub fn dynamic_expr_ctrl(&self) -> f32 {
        (self.flags.hd() as f32 / 100.0).clamp(-1.0, 1.0)
    }
}

/// Abstract ONNX inference sessions for HN-SEP and PC-NSF-HiFiGAN vocoder.
///
/// Implementers MUST guarantee internal thread-safety and GPU serialization (for example via
/// `OrtRuntime::lock_gpu()`), allowing multiple HTTP workers to invoke DSP and ONNX overlap
/// concurrently without an outer mutex in `RealResampleEngine`.
pub trait OnnxRunner: Send + Sync {
    fn hnsep_uses_gpu(&self) -> bool;
    fn vocoder_uses_gpu(&self) -> bool;
    fn run_hnsep_mask(&self, stft_tensor: &Array4<f32>) -> Result<Array4<f32>, ResampleError>;

    /// Whether the loaded HN-SEP session is a Route A 3-output `MelosHnsepTransientNet`
    /// (`output`, `mask_trans`, `trans_gate`, without legacy `32 * hop` padding).
    fn hnsep_is_three_way(&self) -> bool {
        false
    }

    /// Run 3-way HN-SEP complex mask inference on `[1, 2, F, T]`.
    /// Defaults to wrapping `run_hnsep_mask` as legacy 2-way separation (`mask_trans = None`).
    fn run_hnsep_three_way_masks(
        &self,
        stft_tensor: &Array4<f32>,
    ) -> Result<HnsepMaskOutput, ResampleError> {
        let mask_harm = self.run_hnsep_mask(stft_tensor)?;
        Ok(HnsepMaskOutput {
            mask_harm,
            mask_trans: None,
            trans_gate: None,
            trans_gate_max: 0.0,
        })
    }
    /// Short cache isolation tag for the active HN-SEP model (`""` for default Melos 3-way,
    /// `"fchnsep"`, `"aerosep_onnx"`, `"aerosep_fp16"`, `"aerosep_q8"`, `"vr"`, etc.).
    fn hnsep_cache_tag(&self) -> &str {
        ""
    }

    /// Optional `(n_fft, hop_length)` from the actually loaded HN-SEP session (used to initialize
    /// `HnsepStft` accurately even when `hnsep_model` preset points to a different directory).
    fn hnsep_stft_params(&self) -> Option<(usize, usize)> {
        None
    }

    /// Run full waveform HN-SEP separation at `sample_rate`, returning exact-conserved
    /// `(harmonic, breath, optional transient)`.
    ///
    /// Default implementation delegates to 44.1 kHz `HnsepStft` + `run_hnsep_mask` /
    /// `run_hnsep_three_way_masks` for mock/test runners.
    fn separate_hnsep_wave(
        &self,
        wave: &[f32],
        _sample_rate: u32,
        stft: &hifi_dsp::HnsepStft,
    ) -> Result<hifi_onnx::HnsepSeparation, ResampleError> {
        if wave.is_empty() {
            return Ok(hifi_onnx::HnsepSeparation {
                harmonic: Vec::new(),
                breath: Vec::new(),
                transient: None,
                trans_gate_max: 0.0,
            });
        }
        if !self.hnsep_is_three_way() {
            let prepared = stft
                .prepare_input(wave)
                .map_err(|e| ResampleError::Internal(e.to_string()))?;
            let mask = self.run_hnsep_mask(&prepared.tensor)?;
            let harmonic = stft
                .reconstruct_from_mask(&prepared, mask.view())
                .map_err(|e| ResampleError::Internal(e.to_string()))?;
            let breath = wave
                .iter()
                .zip(harmonic.iter())
                .map(|(&y, &h)| y - h)
                .collect();
            return Ok(hifi_onnx::HnsepSeparation {
                harmonic,
                breath,
                transient: None,
                trans_gate_max: 0.0,
            });
        }
        let prepared = stft
            .prepare_input_direct(wave)
            .map_err(|e| ResampleError::Internal(e.to_string()))?;
        let mask_out = self.run_hnsep_three_way_masks(&prepared.tensor)?;
        let harmonic = stft
            .reconstruct_from_mask(&prepared, mask_out.mask_harm.view())
            .map_err(|e| ResampleError::Internal(e.to_string()))?;
        let transient = if mask_out.trans_gate_max >= hifi_onnx::TRANSIENT_GATE_SKIP_THRESHOLD {
            if let Some(ref mask_trans) = mask_out.mask_trans {
                let tr = stft
                    .reconstruct_from_mask(&prepared, mask_trans.view())
                    .map_err(|e| ResampleError::Internal(e.to_string()))?;
                Some(tr)
            } else {
                None
            }
        } else {
            None
        };
        let breath = if let Some(ref tr) = transient {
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
        Ok(hifi_onnx::HnsepSeparation {
            harmonic,
            breath,
            transient,
            trans_gate_max: mask_out.trans_gate_max,
        })
    }

    fn run_vocoder(
        &self,
        mel_n_mels_by_t: ArrayView2<f32>,
        f0: &[f32],
    ) -> Result<Vec<f32>, ResampleError>;

    fn has_sustain_coart(&self) -> bool {
        false
    }

    fn has_pitch_formant(&self) -> bool {
        false
    }

    fn has_style_adapter(&self) -> bool {
        false
    }

    fn run_sustain_coart(
        &self,
        mel_coarse: ArrayView2<f32>,
        _f0_hz: &[f32],
        _edit_mask: &[f32],
        _anchor_mask: &[f32],
    ) -> Result<Array2<f32>, ResampleError> {
        Ok(mel_coarse.to_owned())
    }

    fn run_pitch_formant(
        &self,
        mel_in: ArrayView2<f32>,
        _f0_target: &[f32],
        _gender_ctrl: &[f32],
    ) -> Result<Array2<f32>, ResampleError> {
        Ok(mel_in.to_owned())
    }

    fn run_style_adapter(
        &self,
        mel_in: ArrayView2<f32>,
        _f0_hz: &[f32],
        _style_ctrl: ArrayView2<f32>,
    ) -> Result<(Array2<f32>, Array2<f32>), ResampleError> {
        let frames = mel_in.ncols();
        Ok((mel_in.to_owned(), Array2::<f32>::zeros((3, frames))))
    }
}

/// Thread-safe server resampler engine matching `backend/resampler.py`.
pub trait ResampleEngine: Send + Sync {
    fn resample(&self, raw_args: &[String], stats: &StatsCollector) -> Result<(), ResampleError>;

    /// Prepares acoustic features (Mel + F0 + fry + P-gain) without running the GPU vocoder,
    /// persisting a `MELOSNT1` sidecar and writing a minimal valid WAV stub for `melos`.
    fn prepare_phrase_note(
        &self,
        _raw_args: &[String],
        _stats: &StatsCollector,
    ) -> Result<(), ResampleError> {
        Err(ResampleError::Internal(
            "Phrase preparation is not supported by this engine".into(),
        ))
    }

    /// Accumulates or executes continuous phrase synthesis for a `melos-wavtool` step.
    fn process_wavtool_step(
        &self,
        _req: WavtoolStepRequest,
        _stats: &StatsCollector,
    ) -> Result<(), ResampleError> {
        Err(ResampleError::Internal(
            "Phrase wavtool synthesis is not supported by this engine".into(),
        ))
    }

    /// One-shot batch continuous phrase synthesis endpoint.
    fn render_phrase_batch(
        &self,
        _req: PhraseBatchRequest,
        _stats: &StatsCollector,
    ) -> Result<(), ResampleError> {
        Err(ResampleError::Internal(
            "Phrase batch rendering is not supported by this engine".into(),
        ))
    }

    /// Pre-computes acoustic features for an upcoming `temp.bat` note into L1 RAM without writing
    /// stub or sidecar files until the actual note step arrives.
    fn prefetch_phrase_note(&self, _raw_args: &[String]) -> Result<(), ResampleError> {
        Ok(())
    }

    /// Returns the number of asynchronous background I/O tasks (e.g. stub WAV backfills) currently in flight.
    fn pending_background_tasks(&self) -> usize {
        0
    }

    /// Blocks until all queued asynchronous background I/O tasks have finished flushing to disk.
    fn flush_background_tasks(&self) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_filename_uses_isolated_melos_bin_extension() {
        let wav = Path::new("/tmp/sample.wav");

        let f_default = parse_flags("");
        assert_eq!(
            build_feature_cache_path(wav, &f_default)
                .file_name()
                .unwrap()
                .to_string_lossy(),
            "sample_Hb100_Ht0_Hv100_g0.melos.bin"
        );

        let f_ht = parse_flags("Ht50Ho40Hr-30g-10");
        assert_eq!(
            build_feature_cache_path(wav, &f_ht)
                .file_name()
                .unwrap()
                .to_string_lossy(),
            "sample_Hb100_Ho40_Hr-30_Ht50v3_Hv100_g-10.melos.bin"
        );
    }

    #[test]
    fn job_unpacking_defaults_and_clamping() {
        let job = ResampleJob::from_raw_args(&[
            "in.wav".into(),
            "out.wav".into(),
            "A4".into(),
            "100".into(),
            "G0He0A".into(),
            "0".into(),
            "240.6".into(),
            "0".into(),
            "0".into(),
            "100".into(),
            "0".into(),
            "!0".into(),
            "AA".into(),
        ])
        .unwrap();
        assert_eq!(job.pitch_midi, 69.0);
        assert_eq!(job.length_ms, 241);
        assert_eq!(job.tempo, 1.0);
        assert!(!job.flags.force_generate());
        assert!(!job.flags.he_loop());
        assert_eq!(job.flags.hd(), 0);
        assert_eq!(job.dynamic_expr_ctrl().to_bits(), 0.0_f32.to_bits());

        let job_hd = ResampleJob::from_raw_args(&[
            "in.wav".into(),
            "out.wav".into(),
            "C4".into(),
            "100".into(),
            "Ht30Hd-75".into(),
        ])
        .unwrap();
        assert_eq!(job_hd.flags.hd(), -75);
        assert!((job_hd.dynamic_expr_ctrl() - (-0.75)).abs() < 1e-6);
    }
}
