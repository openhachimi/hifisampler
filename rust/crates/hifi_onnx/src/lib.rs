//! `hifi_onnx`: Clean-room, pure-ONNX dynamic inference wrapper for `hifisampler-rs`.
//!
//! Dynamically loads ONNX Runtime (`onnxruntime.dll` / `libonnxruntime.so` / `libonnxruntime.dylib`)
//! via `OrtGetApiBase` without PyTorch or static ORT link dependencies, supporting cross-platform
//! Execution Providers (`DirectML`, `CUDA`, `ROCm`, `CoreML`, `MIGraphX`, `CPU`) with automatic
//! fallback to CPU on any provider initialization failure.
//!
//! GPU forward passes on `VocoderSession` and `HnsepSession` are automatically serialized across
//! worker threads via an internal runtime GPU mutex whenever `is_gpu_ep()` is `true`.

pub mod aerosep;
pub mod device;
pub mod error;
pub(crate) mod ffi;
pub mod hnsep;
pub mod loader;
pub mod neural;
pub mod runtime;
pub mod session;
pub mod vocoder;

pub use device::{
    detect_high_performance_dml_device_id, DevicePreference, ExecutionProvider, SessionConfig,
};
pub use error::OnnxError;
pub use hnsep::{
    discover_hnsep_path, discover_hnsep_preset, resolve_hnsep_path, HnsepConfig, HnsepMaskOutput,
    HnsepModelKind, HnsepSeparation, HnsepSession, AEROSEP_MODEL_PATHS, DEFAULT_HNSEP_ONNX_PATHS,
    FCHNSEP_ONNX_PATHS, LEGACY_HNSEP_ONNX_PATHS, MIN_HNSEP_THREE_WAY_FRAMES,
    PREFERRED_MELOS_HNSEP_ONNX_PATHS, TRANSIENT_GATE_SKIP_THRESHOLD,
};
pub use loader::{resolve_ort_library_candidates, resolve_ort_library_path};
pub use neural::{
    apply_physiological_sustain_vitality, PitchFormantSession, StyleAdapterOutput,
    StyleAdapterSession, SustainCoartSession, DEFAULT_PITCH_FORMANT_ONNX_PATHS,
    DEFAULT_STYLE_ADAPTER_ONNX_PATHS, DEFAULT_SUSTAIN_COART_ONNX_PATHS,
};
pub use runtime::OrtRuntime;
pub use session::{OrtSession, TensorMeta, TensorOutput};
pub use vocoder::{resolve_vocoder_path, VocoderSession, DEFAULT_VOCODER_ONNX_PATH};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi::{f16_bits_to_f32, f32_to_f16_bits};

    #[test]
    fn device_preference_parsing_matches_config_aliases() {
        assert_eq!(
            DevicePreference::from_config_str("auto"),
            DevicePreference::Auto
        );
        assert_eq!(
            DevicePreference::from_config_str(""),
            DevicePreference::Auto
        );
        assert_eq!(
            DevicePreference::from_config_str("CPU"),
            DevicePreference::Cpu
        );
        assert_eq!(
            DevicePreference::from_config_str("cuda"),
            DevicePreference::Cuda
        );
        assert_eq!(
            DevicePreference::from_config_str("rocm"),
            DevicePreference::Rocm
        );
        assert_eq!(
            DevicePreference::from_config_str("hip"),
            DevicePreference::Rocm
        );
        assert_eq!(
            DevicePreference::from_config_str("dml"),
            DevicePreference::DirectMl
        );
        assert_eq!(
            DevicePreference::from_config_str("DirectML"),
            DevicePreference::DirectMl
        );
        assert_eq!(
            DevicePreference::from_config_str("coreml"),
            DevicePreference::CoreMl
        );
        assert_eq!(
            DevicePreference::from_config_str("mps"),
            DevicePreference::CoreMl
        );
        assert_eq!(
            DevicePreference::from_config_str("unknown"),
            DevicePreference::Auto
        );
    }

    #[test]
    fn execution_provider_gpu_flags() {
        assert!(!ExecutionProvider::Cpu.is_gpu_ep());
        assert!(ExecutionProvider::DirectMl.is_gpu_ep());
        assert!(ExecutionProvider::Cuda.is_gpu_ep());
        assert!(ExecutionProvider::Rocm.is_gpu_ep());
        assert!(ExecutionProvider::CoreMl.is_gpu_ep());
        assert_eq!(
            ExecutionProvider::Rocm.provider_name(),
            "ROCMExecutionProvider"
        );
        assert_eq!(
            ExecutionProvider::DirectMl.provider_name(),
            "DmlExecutionProvider"
        );
    }

    #[test]
    fn f16_f32_conversion_roundtrip() {
        for &val in &[0.0f32, -0.0, 1.0, -1.0, 0.5, 440.0, 1e-3, -12.25] {
            let bits = f32_to_f16_bits(val);
            let back = f16_bits_to_f32(bits);
            assert!(
                (val - back).abs() <= val.abs() * 1e-3 + 1e-6,
                "f16 roundtrip mismatch for {val}: got {back}"
            );
        }
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::INFINITY)).is_infinite());
        assert!(f16_bits_to_f32(f32_to_f16_bits(f32::NAN)).is_nan());
    }

    #[test]
    fn session_config_defaults_and_uniform_worker_threads() {
        let cfg = SessionConfig::default();
        assert!(!cfg.enable_cpu_mem_arena);

        let cfg_w1 = SessionConfig {
            workers_hint: 1,
            ..SessionConfig::default()
        };
        let cfg_w2 = SessionConfig {
            workers_hint: 2,
            ..SessionConfig::default()
        };

        // Serialized GPU EPs receive full physical intra-op threads (not starved by workers_hint),
        // while CPUExecutionProvider divides physical cores across concurrent HTTP workers.
        assert_eq!(
            cfg_w1.effective_intra_op_threads(&ExecutionProvider::DirectMl),
            cfg_w1.effective_intra_op_threads(&ExecutionProvider::Cpu)
        );
        assert!(
            cfg_w2.effective_intra_op_threads(&ExecutionProvider::DirectMl)
                >= cfg_w2.effective_intra_op_threads(&ExecutionProvider::Cpu)
        );

        let cands = resolve_ort_library_candidates(None);
        for c in &cands {
            let low = c.to_string_lossy().replace('/', "\\").to_ascii_lowercase();
            assert!(
                !low.contains("\\system32\\onnxruntime.dll"),
                "leaked System32 ORT: {low}"
            );
            assert_ne!(low, "onnxruntime.dll");
        }

        #[cfg(target_os = "windows")]
        {
            if let Some(dev_id) = detect_high_performance_dml_device_id() {
                assert!(dev_id >= 0);
            }
        }
    }
}
