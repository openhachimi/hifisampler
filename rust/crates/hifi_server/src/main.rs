use hifi_onnx::{
    discover_hnsep_preset, DevicePreference as OnnxDevicePreference, ExecutionProvider,
    HnsepMaskOutput, HnsepSeparation, HnsepSession, OnnxError, PitchFormantSession, SessionConfig,
    StyleAdapterSession, SustainCoartSession, VocoderSession, DEFAULT_HNSEP_ONNX_PATHS,
    DEFAULT_PITCH_FORMANT_ONNX_PATHS, DEFAULT_STYLE_ADAPTER_ONNX_PATHS,
    DEFAULT_SUSTAIN_COART_ONNX_PATHS, DEFAULT_VOCODER_ONNX_PATH,
};
use hifi_server::config::{
    resolve_asset_path, DevicePreference as ServerDevicePreference, ServerConfig,
};
use hifi_server::pipeline::RealResampleEngine;
use hifi_server::resampler::{OnnxRunner, ResampleError};
use hifi_server::run_server_with_factory;
use ndarray::{Array2, Array4, ArrayView2};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::Instant;

struct RealOnnxRunner {
    vocoder: RwLock<VocoderSession>,
    hnsep: Option<RwLock<HnsepSession>>,
    sustain_coart: Option<RwLock<SustainCoartSession>>,
    pitch_formant: Option<RwLock<PitchFormantSession>>,
    style_adapter: Option<RwLock<StyleAdapterSession>>,
    cpu_session_cfg: SessionConfig,
    server_root: PathBuf,
    vocoder_path: String,
    hnsep_cache_tag: String,
    hnsep_stft_params: Option<(usize, usize)>,
    sustain_coart_path: String,
    pitch_formant_path: String,
    style_adapter_path: String,
}

impl RealOnnxRunner {
    fn load_and_warmup(
        cfg: &ServerConfig,
        server_root: &Path,
        http_workers: usize,
    ) -> Result<(Self, bool), String> {
        let session_cfg = SessionConfig {
            device: map_device_preference(cfg.device_preference),
            workers_hint: http_workers,
            ..SessionConfig::default()
        };
        let hnsep_pref = cfg.hnsep_device_preference.unwrap_or(cfg.device_preference);
        let hnsep_session_cfg = SessionConfig {
            device: map_device_preference(hnsep_pref),
            workers_hint: http_workers,
            ..SessionConfig::default()
        };
        let cpu_session_cfg = SessionConfig {
            device: OnnxDevicePreference::Cpu,
            ..session_cfg.clone()
        };

        let t0 = Instant::now();
        let mut vocoder = load_session_with_fallbacks(
            "vocoder",
            server_root,
            &cfg.vocoder_path,
            &[DEFAULT_VOCODER_ONNX_PATH],
            |p| VocoderSession::load_with_config(p, &session_cfg),
        )?;
        if let Some(reason) = vocoder.fallback_reason() {
            tracing::warn!("Vocoder EP fallback: {reason}");
        }
        if let Err(err) = vocoder.warmup() {
            if vocoder.is_gpu_ep() {
                tracing::warn!(
                    "Vocoder warmup failed on {} ({err}); retrying on CPUExecutionProvider",
                    vocoder.execution_provider()
                );
                vocoder = load_session_with_fallbacks(
                    "vocoder (CPU fallback)",
                    server_root,
                    &cfg.vocoder_path,
                    &[DEFAULT_VOCODER_ONNX_PATH],
                    |p| VocoderSession::load_with_config(p, &cpu_session_cfg),
                )?;
                vocoder
                    .warmup()
                    .map_err(|e| format!("Vocoder warmup failed on CPU fallback: {e}"))?;
            } else {
                return Err(format!("Vocoder warmup failed: {err}"));
            }
        }
        tracing::info!(
            "Loaded vocoder '{}' on {} (gpu={}, {:.1}ms)",
            vocoder.model_path().display(),
            vocoder.execution_provider(),
            vocoder.is_gpu_ep(),
            t0.elapsed().as_secs_f64() * 1000.0
        );

        let hnsep_preset = cfg.effective_hnsep_preset();
        let is_auto_or_custom = matches!(
            hnsep_preset.trim().to_ascii_lowercase().as_str(),
            "" | "auto" | "custom"
        );
        let hnsep = match discover_hnsep_preset(server_root, hnsep_preset, &cfg.hnsep_model_path) {
            Ok(None) => {
                tracing::info!("HN-SEP disabled (hnsep_model='{hnsep_preset}')");
                None
            }
            Ok(Some(resolved_path)) => {
                let t_hnsep = Instant::now();
                let mut sep = if is_auto_or_custom {
                    HnsepSession::load_with_config(&resolved_path, &hnsep_session_cfg).or_else(
                        |_| {
                            load_session_with_fallbacks(
                                "HN-SEP",
                                server_root,
                                &cfg.hnsep_model_path,
                                DEFAULT_HNSEP_ONNX_PATHS,
                                |p| HnsepSession::load_with_config(p, &hnsep_session_cfg),
                            )
                        },
                    )?
                } else {
                    HnsepSession::load_with_config(&resolved_path, &hnsep_session_cfg).map_err(
                        |e| {
                            format!(
                                "Failed to load HN-SEP preset '{hnsep_preset}' from '{}': {e}",
                                resolved_path.display()
                            )
                        },
                    )?
                };
                if let Some(reason) = sep.fallback_reason() {
                    tracing::warn!("HN-SEP EP fallback: {reason}");
                }
                if let Err(err) = sep.warmup() {
                    if sep.is_gpu_ep() {
                        tracing::warn!(
                            "HN-SEP warmup failed on {} ({err}); retrying on CPUExecutionProvider",
                            sep.execution_provider()
                        );
                        sep = HnsepSession::load_with_config(&resolved_path, &cpu_session_cfg)
                            .map_err(|e| {
                                format!(
                                    "Failed to load HN-SEP '{}' on CPU fallback: {e}",
                                    resolved_path.display()
                                )
                            })?;
                        sep.warmup()
                            .map_err(|e| format!("HN-SEP warmup failed on CPU fallback: {e}"))?;
                    } else {
                        return Err(format!("HN-SEP warmup failed: {err}"));
                    }
                }
                tracing::info!(
                    "Loaded HN-SEP '{}' (preset='{}', kind={:?}, cache_tag='{}') on {} (gpu={}, {:.1}ms)",
                    sep.model_path().display(),
                    hnsep_preset,
                    sep.model_kind(),
                    sep.cache_tag(),
                    sep.execution_provider(),
                    sep.is_gpu_ep(),
                    t_hnsep.elapsed().as_secs_f64() * 1000.0
                );
                Some(sep)
            }
            Err(err) => {
                let extra_hint = if hnsep_preset.eq_ignore_ascii_case("aerosep")
                    || hnsep_preset.eq_ignore_ascii_case("aero")
                {
                    " (AeroSep weights are not bundled due to GTSinger non-commercial license; download aerosep_48k.onnx or aerosep_48k_q8.aspm / aerosep_48k_fp16.aspm from https://github.com/KCKT0112/AeroSep/releases and place it under ./neural/)"
                } else {
                    ""
                };
                return Err(format!(
                    "Failed to discover HN-SEP model for preset='{hnsep_preset}' path='{}': {err}{extra_hint}",
                    cfg.hnsep_model_path
                ));
            }
        };

        let neural_pref = cfg
            .neural_device_preference
            .unwrap_or(cfg.device_preference);
        let neural_session_cfg = SessionConfig {
            device: map_device_preference(neural_pref),
            workers_hint: http_workers,
            ..SessionConfig::default()
        };

        let sustain_coart = load_optional_neural_session::<SustainCoartSession>(
            &OptionalNeuralSpec {
                kind: "SustainCoart",
                fallback_desc: "mechanical sustain/overlap DSP",
                enabled: cfg.neural_sustain_coart,
                configured: &cfg.sustain_coart_path,
                default_rels: DEFAULT_SUSTAIN_COART_ONNX_PATHS,
            },
            server_root,
            &neural_session_cfg,
            &cpu_session_cfg,
        );

        let pitch_formant = load_optional_neural_session::<PitchFormantSession>(
            &OptionalNeuralSpec {
                kind: "PitchFormant",
                fallback_desc: "analytical n_fft gender DSP",
                enabled: cfg.neural_pitch_formant,
                configured: &cfg.pitch_formant_path,
                default_rels: DEFAULT_PITCH_FORMANT_ONNX_PATHS,
            },
            server_root,
            &neural_session_cfg,
            &cpu_session_cfg,
        );

        let style_adapter = load_optional_neural_session::<StyleAdapterSession>(
            &OptionalNeuralSpec {
                kind: "StyleAdapter",
                fallback_desc: "analytical LF/Klatt DSP",
                enabled: cfg.neural_style_adapter,
                configured: &cfg.style_adapter_path,
                default_rels: DEFAULT_STYLE_ADAPTER_ONNX_PATHS,
            },
            server_root,
            &neural_session_cfg,
            &cpu_session_cfg,
        );

        let directml_active = matches!(vocoder.execution_provider(), ExecutionProvider::DirectMl)
            || hnsep
                .as_ref()
                .is_some_and(|h| matches!(h.execution_provider(), ExecutionProvider::DirectMl))
            || sustain_coart
                .as_ref()
                .is_some_and(|s| matches!(s.execution_provider(), ExecutionProvider::DirectMl))
            || pitch_formant
                .as_ref()
                .is_some_and(|s| matches!(s.execution_provider(), ExecutionProvider::DirectMl))
            || style_adapter
                .as_ref()
                .is_some_and(|s| matches!(s.execution_provider(), ExecutionProvider::DirectMl));

        let hnsep_cache_tag = hnsep
            .as_ref()
            .map(|h| h.cache_tag().to_string())
            .unwrap_or_default();
        let hnsep_stft_params = hnsep
            .as_ref()
            .map(|h| (h.config().n_fft, h.config().hop_length));

        Ok((
            Self {
                vocoder: RwLock::new(vocoder),
                hnsep: hnsep.map(RwLock::new),
                sustain_coart: sustain_coart.map(RwLock::new),
                pitch_formant: pitch_formant.map(RwLock::new),
                style_adapter: style_adapter.map(RwLock::new),
                cpu_session_cfg,
                server_root: server_root.to_path_buf(),
                vocoder_path: cfg.vocoder_path.clone(),
                hnsep_cache_tag,
                hnsep_stft_params,
                sustain_coart_path: cfg.sustain_coart_path.clone(),
                pitch_formant_path: cfg.pitch_formant_path.clone(),
                style_adapter_path: cfg.style_adapter_path.clone(),
            },
            directml_active,
        ))
    }
}

impl OnnxRunner for RealOnnxRunner {
    fn hnsep_uses_gpu(&self) -> bool {
        self.hnsep
            .as_ref()
            .is_some_and(|lock| lock.read().unwrap_or_else(|e| e.into_inner()).is_gpu_ep())
    }

    fn vocoder_uses_gpu(&self) -> bool {
        self.vocoder
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .is_gpu_ep()
    }

    fn run_hnsep_mask(&self, stft_tensor: &Array4<f32>) -> Result<Array4<f32>, ResampleError> {
        self.run_hnsep_three_way_masks(stft_tensor)
            .map(|out| out.mask_harm)
    }

    fn hnsep_is_three_way(&self) -> bool {
        self.hnsep.as_ref().is_some_and(|lock| {
            lock.read()
                .unwrap_or_else(|e| e.into_inner())
                .is_three_way()
        })
    }

    fn run_hnsep_three_way_masks(
        &self,
        stft_tensor: &Array4<f32>,
    ) -> Result<HnsepMaskOutput, ResampleError> {
        let Some(hnsep_lock) = self.hnsep.as_ref() else {
            return Err(ResampleError::Internal(
                "HN-SEP model is disabled or unavailable".into(),
            ));
        };
        let (first_res, was_gpu) = {
            let guard = hnsep_lock.read().unwrap_or_else(|e| e.into_inner());
            (
                guard.forward_three_way(stft_tensor.view()),
                guard.is_gpu_ep(),
            )
        };
        match first_res {
            Ok(mask) => Ok(mask),
            Err(err) if was_gpu => {
                {
                    let mut wguard = hnsep_lock.write().unwrap_or_else(|e| e.into_inner());
                    if wguard.is_gpu_ep() {
                        tracing::warn!(
                            "HN-SEP runtime inference failed on {} ({err}); hot-swapping to CPUExecutionProvider and retrying",
                            wguard.execution_provider()
                        );
                        let cpu_path = wguard.model_path().to_path_buf();
                        let cpu_sep =
                            HnsepSession::load_with_config(&cpu_path, &self.cpu_session_cfg)
                                .map_err(|e| ResampleError::Internal(e.to_string()))?;
                        let _ = cpu_sep.warmup();
                        *wguard = cpu_sep;
                    }
                }
                let guard = hnsep_lock.read().unwrap_or_else(|e| e.into_inner());
                guard.forward_three_way(stft_tensor.view()).map_err(|e| {
                    ResampleError::Internal(format!(
                        "HN-SEP inference failed after CPU fallback: {e}"
                    ))
                })
            }
            Err(err) => Err(ResampleError::Internal(format!(
                "HN-SEP inference failed: {err}"
            ))),
        }
    }

    fn hnsep_cache_tag(&self) -> &str {
        self.hnsep_cache_tag.as_str()
    }

    fn hnsep_stft_params(&self) -> Option<(usize, usize)> {
        self.hnsep_stft_params
    }

    fn separate_hnsep_wave(
        &self,
        wave: &[f32],
        sample_rate: u32,
        stft: &hifi_dsp::HnsepStft,
    ) -> Result<HnsepSeparation, ResampleError> {
        let Some(hnsep_lock) = self.hnsep.as_ref() else {
            return Err(ResampleError::Internal(
                "HN-SEP model is disabled or unavailable".into(),
            ));
        };
        let (first_res, was_gpu) = {
            let guard = hnsep_lock.read().unwrap_or_else(|e| e.into_inner());
            (
                guard.separate_three_way_with_stft_sr(wave, sample_rate, stft),
                guard.is_gpu_ep(),
            )
        };
        match first_res {
            Ok(sep) => Ok(sep),
            Err(err) if was_gpu => {
                {
                    let mut wguard = hnsep_lock.write().unwrap_or_else(|e| e.into_inner());
                    if wguard.is_gpu_ep() {
                        tracing::warn!(
                            "HN-SEP runtime separation failed on {} ({err}); hot-swapping to CPUExecutionProvider and retrying",
                            wguard.execution_provider()
                        );
                        let cpu_path = wguard.model_path().to_path_buf();
                        let cpu_sep =
                            HnsepSession::load_with_config(&cpu_path, &self.cpu_session_cfg)
                                .map_err(|e| ResampleError::Internal(e.to_string()))?;
                        let _ = cpu_sep.warmup();
                        *wguard = cpu_sep;
                    }
                }
                let guard = hnsep_lock.read().unwrap_or_else(|e| e.into_inner());
                guard
                    .separate_three_way_with_stft_sr(wave, sample_rate, stft)
                    .map_err(|e| {
                        ResampleError::Internal(format!(
                            "HN-SEP separation failed after CPU fallback: {e}"
                        ))
                    })
            }
            Err(err) => Err(ResampleError::Internal(format!(
                "HN-SEP separation failed: {err}"
            ))),
        }
    }

    fn run_vocoder(
        &self,
        mel_n_mels_by_t: ArrayView2<f32>,
        f0: &[f32],
    ) -> Result<Vec<f32>, ResampleError> {
        let (first_res, was_gpu) = {
            let guard = self.vocoder.read().unwrap_or_else(|e| e.into_inner());
            (
                guard.synthesize_mels_by_frames(mel_n_mels_by_t, f0),
                guard.is_gpu_ep(),
            )
        };
        match first_res {
            Ok(wav) => Ok(wav),
            Err(err) if was_gpu => {
                {
                    let mut wguard = self.vocoder.write().unwrap_or_else(|e| e.into_inner());
                    if wguard.is_gpu_ep() {
                        tracing::warn!(
                            "Vocoder runtime inference failed on {} ({err}); hot-swapping to CPUExecutionProvider and retrying",
                            wguard.execution_provider()
                        );
                        let cpu_voc = load_session_with_fallbacks(
                            "vocoder (runtime CPU fallback)",
                            &self.server_root,
                            &self.vocoder_path,
                            &[DEFAULT_VOCODER_ONNX_PATH],
                            |p| VocoderSession::load_with_config(p, &self.cpu_session_cfg),
                        )
                        .map_err(ResampleError::Internal)?;
                        let _ = cpu_voc.warmup();
                        *wguard = cpu_voc;
                    }
                }
                let guard = self.vocoder.read().unwrap_or_else(|e| e.into_inner());
                guard
                    .synthesize_mels_by_frames(mel_n_mels_by_t, f0)
                    .map_err(|e| {
                        ResampleError::Internal(format!(
                            "Vocoder inference failed after CPU fallback: {e}"
                        ))
                    })
            }
            Err(err) => Err(ResampleError::Internal(format!(
                "Vocoder inference failed: {err}"
            ))),
        }
    }

    fn has_sustain_coart(&self) -> bool {
        self.sustain_coart.is_some()
    }

    fn has_pitch_formant(&self) -> bool {
        self.pitch_formant.is_some()
    }

    fn has_style_adapter(&self) -> bool {
        self.style_adapter.is_some()
    }

    fn run_pitch_formant(
        &self,
        mel_in: ArrayView2<f32>,
        f0_target: &[f32],
        gender_ctrl: &[f32],
    ) -> Result<Array2<f32>, ResampleError> {
        let Some(pf_lock) = self.pitch_formant.as_ref() else {
            return Ok(mel_in.to_owned());
        };
        let (first_res, was_gpu) = {
            let guard = pf_lock.read().unwrap_or_else(|e| e.into_inner());
            (
                guard.transform(mel_in, f0_target, gender_ctrl),
                guard.is_gpu_ep(),
            )
        };
        match first_res {
            Ok(out) => Ok(out),
            Err(err) if was_gpu => {
                {
                    let mut wguard = pf_lock.write().unwrap_or_else(|e| e.into_inner());
                    if wguard.is_gpu_ep() {
                        tracing::warn!(
                            "PitchFormant failed on {} ({err}); hot-swapping to CPUExecutionProvider",
                            wguard.execution_provider()
                        );
                        let cpu_pf = load_session_with_fallbacks(
                            "PitchFormant (runtime CPU fallback)",
                            &self.server_root,
                            &self.pitch_formant_path,
                            DEFAULT_PITCH_FORMANT_ONNX_PATHS,
                            |p| PitchFormantSession::load_with_config(p, &self.cpu_session_cfg),
                        )
                        .map_err(ResampleError::Internal)?;
                        let _ = cpu_pf.warmup();
                        *wguard = cpu_pf;
                    }
                }
                let guard = pf_lock.read().unwrap_or_else(|e| e.into_inner());
                guard
                    .transform(mel_in, f0_target, gender_ctrl)
                    .map_err(|e| ResampleError::Internal(format!("PitchFormant CPU failed: {e}")))
            }
            Err(err) => Err(ResampleError::Internal(format!(
                "PitchFormant inference failed: {err}"
            ))),
        }
    }

    fn run_sustain_coart(
        &self,
        mel_coarse: ArrayView2<f32>,
        f0_hz: &[f32],
        edit_mask: &[f32],
        anchor_mask: &[f32],
    ) -> Result<Array2<f32>, ResampleError> {
        let Some(sc_lock) = self.sustain_coart.as_ref() else {
            return Ok(mel_coarse.to_owned());
        };
        let (first_res, was_gpu) = {
            let guard = sc_lock.read().unwrap_or_else(|e| e.into_inner());
            (
                guard.refine(mel_coarse, f0_hz, edit_mask, anchor_mask),
                guard.is_gpu_ep(),
            )
        };
        match first_res {
            Ok(out) => Ok(out),
            Err(err) if was_gpu => {
                {
                    let mut wguard = sc_lock.write().unwrap_or_else(|e| e.into_inner());
                    if wguard.is_gpu_ep() {
                        tracing::warn!(
                            "SustainCoart failed on {} ({err}); hot-swapping to CPUExecutionProvider",
                            wguard.execution_provider()
                        );
                        let cpu_sc = load_session_with_fallbacks(
                            "SustainCoart (runtime CPU fallback)",
                            &self.server_root,
                            &self.sustain_coart_path,
                            DEFAULT_SUSTAIN_COART_ONNX_PATHS,
                            |p| SustainCoartSession::load_with_config(p, &self.cpu_session_cfg),
                        )
                        .map_err(ResampleError::Internal)?;
                        let _ = cpu_sc.warmup();
                        *wguard = cpu_sc;
                    }
                }
                let guard = sc_lock.read().unwrap_or_else(|e| e.into_inner());
                guard
                    .refine(mel_coarse, f0_hz, edit_mask, anchor_mask)
                    .map_err(|e| ResampleError::Internal(format!("SustainCoart CPU failed: {e}")))
            }
            Err(err) => Err(ResampleError::Internal(format!(
                "SustainCoart inference failed: {err}"
            ))),
        }
    }

    fn run_style_adapter(
        &self,
        mel_in: ArrayView2<f32>,
        f0_hz: &[f32],
        style_ctrl: ArrayView2<f32>,
    ) -> Result<(Array2<f32>, Array2<f32>), ResampleError> {
        let Some(sa_lock) = self.style_adapter.as_ref() else {
            return Ok((mel_in.to_owned(), Array2::<f32>::zeros((3, mel_in.ncols()))));
        };
        let (first_res, was_gpu) = {
            let guard = sa_lock.read().unwrap_or_else(|e| e.into_inner());
            (guard.adapt(mel_in, f0_hz, style_ctrl), guard.is_gpu_ep())
        };
        match first_res {
            Ok(out) => Ok((out.mel_styled, out.growl_sub_ctrl)),
            Err(err) if was_gpu => {
                {
                    let mut wguard = sa_lock.write().unwrap_or_else(|e| e.into_inner());
                    if wguard.is_gpu_ep() {
                        tracing::warn!(
                            "StyleAdapter failed on {} ({err}); hot-swapping to CPUExecutionProvider",
                            wguard.execution_provider()
                        );
                        let cpu_sa = load_session_with_fallbacks(
                            "StyleAdapter (runtime CPU fallback)",
                            &self.server_root,
                            &self.style_adapter_path,
                            DEFAULT_STYLE_ADAPTER_ONNX_PATHS,
                            |p| StyleAdapterSession::load_with_config(p, &self.cpu_session_cfg),
                        )
                        .map_err(ResampleError::Internal)?;
                        let _ = cpu_sa.warmup();
                        *wguard = cpu_sa;
                    }
                }
                let guard = sa_lock.read().unwrap_or_else(|e| e.into_inner());
                let out = guard.adapt(mel_in, f0_hz, style_ctrl).map_err(|e| {
                    ResampleError::Internal(format!("StyleAdapter CPU failed: {e}"))
                })?;
                Ok((out.mel_styled, out.growl_sub_ctrl))
            }
            Err(err) => Err(ResampleError::Internal(format!(
                "StyleAdapter inference failed: {err}"
            ))),
        }
    }
}

fn has_any_model_candidate(server_root: &Path, configured: &str, default_rels: &[&str]) -> bool {
    if resolve_asset_path(server_root, configured).is_file() {
        return true;
    }
    default_rels
        .iter()
        .any(|rel| server_root.join(rel).is_file())
}

fn map_device_preference(pref: ServerDevicePreference) -> OnnxDevicePreference {
    match pref {
        ServerDevicePreference::Auto => OnnxDevicePreference::Auto,
        ServerDevicePreference::Cpu => OnnxDevicePreference::Cpu,
        ServerDevicePreference::Cuda => OnnxDevicePreference::Cuda,
        ServerDevicePreference::Rocm => OnnxDevicePreference::Rocm,
        ServerDevicePreference::DirectMl => OnnxDevicePreference::DirectMl,
        ServerDevicePreference::CoreMl => OnnxDevicePreference::CoreMl,
    }
}

fn load_session_with_fallbacks<T>(
    kind: &str,
    server_root: &Path,
    configured: &str,
    default_rels: &[&str],
    mut load_fn: impl FnMut(&Path) -> Result<T, OnnxError>,
) -> Result<T, String> {
    let primary = resolve_asset_path(server_root, configured);
    match load_fn(&primary) {
        Ok(session) => Ok(session),
        Err(primary_err) => {
            let mut last_err = format!(
                "Failed to load {kind} from '{}': {primary_err}",
                primary.display()
            );
            for rel in default_rels {
                let candidate = server_root.join(rel);
                if candidate.is_file() && candidate != primary {
                    tracing::warn!(
                        "Configured {kind} '{}' failed ({primary_err}); trying '{}'",
                        primary.display(),
                        candidate.display()
                    );
                    match load_fn(&candidate) {
                        Ok(session) => return Ok(session),
                        Err(e) => {
                            last_err = format!(
                                "Failed to load {kind} from '{}' or '{}': {e}",
                                primary.display(),
                                candidate.display()
                            );
                        }
                    }
                }
            }
            Err(last_err)
        }
    }
}

struct OptionalNeuralSpec<'a> {
    kind: &'a str,
    fallback_desc: &'a str,
    enabled: bool,
    configured: &'a str,
    default_rels: &'a [&'a str],
}

trait OptionalNeuralSession: Sized {
    fn load_cfg(path: &Path, cfg: &SessionConfig) -> Result<Self, OnnxError>;
    fn warmup_session(&self) -> Result<(), OnnxError>;
    fn is_gpu(&self) -> bool;
    fn ep_label(&self) -> String;
    fn path_buf(&self) -> PathBuf;
}

macro_rules! impl_optional_neural_session {
    ($ty:ty) => {
        impl OptionalNeuralSession for $ty {
            fn load_cfg(path: &Path, cfg: &SessionConfig) -> Result<Self, OnnxError> {
                <$ty>::load_with_config(path, cfg)
            }
            fn warmup_session(&self) -> Result<(), OnnxError> {
                self.warmup()
            }
            fn is_gpu(&self) -> bool {
                self.is_gpu_ep()
            }
            fn ep_label(&self) -> String {
                self.execution_provider().to_string()
            }
            fn path_buf(&self) -> PathBuf {
                self.model_path().to_path_buf()
            }
        }
    };
}

impl_optional_neural_session!(SustainCoartSession);
impl_optional_neural_session!(PitchFormantSession);
impl_optional_neural_session!(StyleAdapterSession);

fn load_optional_neural_session<T: OptionalNeuralSession>(
    spec: &OptionalNeuralSpec<'_>,
    server_root: &Path,
    primary_cfg: &SessionConfig,
    cpu_cfg: &SessionConfig,
) -> Option<T> {
    let kind = spec.kind;
    let fallback_desc = spec.fallback_desc;
    if !spec.enabled || spec.configured.trim().is_empty() {
        return None;
    }
    if !has_any_model_candidate(server_root, spec.configured, spec.default_rels) {
        tracing::info!(
            "Melos {kind} ONNX not installed at '{}'; using {fallback_desc}",
            spec.configured
        );
        return None;
    }
    let t0 = Instant::now();
    let mut sess = match load_session_with_fallbacks(
        kind,
        server_root,
        spec.configured,
        spec.default_rels,
        |p| T::load_cfg(p, primary_cfg),
    ) {
        Ok(s) => s,
        Err(err) => {
            tracing::warn!("{kind} model unavailable ({err}); using {fallback_desc}");
            return None;
        }
    };
    if let Err(err) = sess.warmup_session() {
        if sess.is_gpu() {
            tracing::warn!(
                "{kind} warmup failed on {} ({err}); retrying on CPUExecutionProvider",
                sess.ep_label()
            );
            let cpu_label = format!("{kind} (CPU fallback)");
            match load_session_with_fallbacks(
                &cpu_label,
                server_root,
                spec.configured,
                spec.default_rels,
                |p| T::load_cfg(p, cpu_cfg),
            ) {
                Ok(cpu_sess) => match cpu_sess.warmup_session() {
                    Ok(()) => sess = cpu_sess,
                    Err(e) => {
                        tracing::warn!(
                            "{kind} CPU warmup failed ({e}); degrading to {fallback_desc}"
                        );
                        return None;
                    }
                },
                Err(e) => {
                    tracing::warn!("{kind} CPU fallback unavailable ({e}); using {fallback_desc}");
                    return None;
                }
            }
        } else {
            tracing::warn!("{kind} warmup failed ({err}); degrading to {fallback_desc}");
            return None;
        }
    }
    tracing::info!(
        "Loaded Melos {kind} '{}' on {} (gpu={}, {:.1}ms)",
        sess.path_buf().display(),
        sess.ep_label(),
        sess.is_gpu(),
        t0.elapsed().as_secs_f64() * 1000.0
    );
    Some(sess)
}

fn main() {
    let code = run_server_with_factory(Box::new(|cfg, root| {
        let workers = cfg.max_workers.resolve_http_workers();
        let (runner, directml_active) = RealOnnxRunner::load_and_warmup(cfg, root, workers)?;
        tracing::info!(
            "HTTP inference concurrency configured: workers={workers}, directml_active={directml_active}"
        );
        let engine = Arc::new(RealResampleEngine::new(cfg.clone(), Arc::new(runner))?);
        Ok((engine, workers))
    }));
    std::process::exit(code);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_preference_maps_all_variants() {
        assert_eq!(
            map_device_preference(ServerDevicePreference::Auto),
            OnnxDevicePreference::Auto
        );
        assert_eq!(
            map_device_preference(ServerDevicePreference::Cpu),
            OnnxDevicePreference::Cpu
        );
        assert_eq!(
            map_device_preference(ServerDevicePreference::Cuda),
            OnnxDevicePreference::Cuda
        );
        assert_eq!(
            map_device_preference(ServerDevicePreference::Rocm),
            OnnxDevicePreference::Rocm
        );
        assert_eq!(
            map_device_preference(ServerDevicePreference::DirectMl),
            OnnxDevicePreference::DirectMl
        );
        assert_eq!(
            map_device_preference(ServerDevicePreference::CoreMl),
            OnnxDevicePreference::CoreMl
        );
    }
}
