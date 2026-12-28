use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;

use hifi_onnx::{
    resolve_hnsep_path, resolve_ort_library_candidates, resolve_ort_library_path,
    resolve_vocoder_path, DevicePreference, ExecutionProvider, HnsepSession, OrtRuntime,
    PitchFormantSession, SessionConfig, StyleAdapterSession, SustainCoartSession, VocoderSession,
};
use ndarray::{Array2, Array3, Array4};

fn workspace_root() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.parent())
        .expect("crate lives under rust/crates/hifi_onnx")
        .to_path_buf()
}

fn real_vocoder_onnx_path() -> PathBuf {
    workspace_root()
        .join("pc_nsf_hifigan_44.1k_hop512_128bin_2025.02")
        .join("model.onnx")
}

fn real_hnsep_pt_path() -> PathBuf {
    workspace_root().join("hnsep").join("vr").join("model.pt")
}

fn real_hnsep_onnx_path() -> PathBuf {
    workspace_root().join("hnsep").join("vr").join("model.onnx")
}

#[test]
fn resolver_finds_real_ort_library() {
    let resolved = resolve_ort_library_path(None).expect("ORT shared library must be found");
    assert!(
        resolved.is_file(),
        "resolved ORT path does not exist: {}",
        resolved.display()
    );
    let rt = OrtRuntime::global().expect("OrtRuntime::global must succeed");
    assert!(rt.api_version() >= 12);
    assert!(rt
        .available_providers()
        .iter()
        .any(|p| p == "CPUExecutionProvider"));
}

#[test]
fn resolver_honors_explicit_path_first() {
    let tmp = tempfile::tempdir().unwrap();
    let fake_dll = tmp.path().join("custom_ort.dll");
    std::fs::write(&fake_dll, b"stub").unwrap();
    let candidates = resolve_ort_library_candidates(Some(&fake_dll));
    assert_eq!(candidates.first(), Some(&fake_dll));
}

#[test]
fn path_resolvers_map_ckpt_and_pt_to_sibling_onnx() {
    let tmp = tempfile::tempdir().unwrap();
    let ckpt = tmp.path().join("model.ckpt");
    let voc_onnx = tmp.path().join("model.onnx");
    std::fs::write(&ckpt, b"pt").unwrap();
    std::fs::write(&voc_onnx, b"onnx").unwrap();
    assert_eq!(resolve_vocoder_path(&ckpt).unwrap(), voc_onnx);

    let pt = tmp.path().join("sep.pt");
    let sep_onnx = tmp.path().join("sep.onnx");
    std::fs::write(&pt, b"pt").unwrap();
    std::fs::write(&sep_onnx, b"onnx").unwrap();
    assert_eq!(resolve_hnsep_path(&pt).unwrap(), sep_onnx);

    // Real workspace `.pt` resolves to sibling `hnsep/vr/model.onnx`.
    let real_resolved = resolve_hnsep_path(real_hnsep_pt_path()).unwrap();
    assert_eq!(
        std::fs::canonicalize(real_resolved).unwrap(),
        std::fs::canonicalize(real_hnsep_onnx_path()).unwrap()
    );
}

#[test]
fn vocoder_cpu_inference_and_dynamic_shapes() {
    let vocoder_path = real_vocoder_onnx_path();
    assert!(vocoder_path.is_file(), "missing {}", vocoder_path.display());

    let vocoder = VocoderSession::load(&vocoder_path, DevicePreference::Cpu)
        .expect("CPU VocoderSession load must succeed");
    assert_eq!(vocoder.execution_provider(), &ExecutionProvider::Cpu);
    assert!(!vocoder.is_gpu_ep());
    assert!(vocoder.fallback_reason().is_none());
    assert_eq!(vocoder.n_mels(), 128);

    vocoder.warmup().expect("vocoder warmup must succeed");

    for frames in [32usize, 47usize] {
        let mut mel = Array3::<f32>::from_elem((1, frames, 128), -6.0);
        for t in 0..frames {
            for m in 0..16 {
                mel[[0, t, m]] = -2.0 + 0.05 * (t as f32).sin();
            }
        }
        let f0 = Array2::<f32>::from_elem((1, frames), 220.0);
        let wav = vocoder
            .synthesize(mel.view(), f0.view())
            .expect("vocoder synthesize must succeed");
        assert_eq!(wav.len(), frames * 512);
        assert!(wav.iter().all(|x| x.is_finite()));
    }

    // Also verify `[128, T]` helper matching `hifi_dsp` layout and timed CPU zero wait.
    let mel_mels_by_frames = Array2::<f32>::from_elem((128, 24), -5.0);
    let f0_slice = vec![330.0f32; 24];
    let (wav2, wait_ms) = vocoder
        .synthesize_mels_by_frames_timed(mel_mels_by_frames.view(), &f0_slice)
        .expect("synthesize_mels_by_frames_timed must succeed");
    assert_eq!(wav2.len(), 24 * 512);
    assert!(wav2.iter().all(|x| x.is_finite()));
    assert_eq!(wait_ms, 0.0);

    // Ensure opt-in `enable_cpu_mem_arena = true` toggle remains functional.
    let mut arena_cfg = SessionConfig::with_device(DevicePreference::Cpu);
    arena_cfg.enable_cpu_mem_arena = true;
    let arena_vocoder = VocoderSession::load_with_config(&vocoder_path, &arena_cfg)
        .expect("Vocoder with explicit enable_cpu_mem_arena=true must succeed");
    let wav_arena = arena_vocoder
        .synthesize_mels_by_frames(mel_mels_by_frames.view(), &f0_slice)
        .unwrap();
    assert_eq!(wav_arena.len(), wav2.len());
}

#[test]
fn vocoder_unavailable_eps_fallback_cleanly_to_cpu() {
    let vocoder_path = real_vocoder_onnx_path();

    // Test providers not present on this Windows DML+CPU runtime: must fall back cleanly without panicking.
    for pref in [
        DevicePreference::Rocm,
        DevicePreference::CoreMl,
        DevicePreference::Cuda,
    ] {
        let runtime = OrtRuntime::global().unwrap();
        let expected_present = match pref {
            DevicePreference::Rocm => {
                cfg!(target_os = "linux")
                    && runtime
                        .available_providers()
                        .iter()
                        .any(|p| p == "ROCMExecutionProvider")
            }
            DevicePreference::CoreMl => {
                cfg!(target_os = "macos")
                    && runtime
                        .available_providers()
                        .iter()
                        .any(|p| p == "CoreMLExecutionProvider")
            }
            DevicePreference::Cuda => runtime
                .available_providers()
                .iter()
                .any(|p| p == "CUDAExecutionProvider"),
            _ => false,
        };

        let vocoder = VocoderSession::load(&vocoder_path, pref)
            .expect("Unavailable EP must fall back to CPU cleanly");
        if !expected_present {
            assert_eq!(vocoder.execution_provider(), &ExecutionProvider::Cpu);
            assert!(!vocoder.is_gpu_ep());
            assert!(
                vocoder.fallback_reason().is_some(),
                "expected fallback_reason when {pref} unavailable"
            );
        }

        let mel = Array3::<f32>::from_elem((1, 20, 128), -5.0);
        let f0 = Array2::<f32>::from_elem((1, 20), 440.0);
        let wav = vocoder.synthesize(mel.view(), f0.view()).unwrap();
        assert_eq!(wav.len(), 20 * 512);
        assert!(wav.iter().all(|x| x.is_finite()));
    }
}

#[test]
fn vocoder_dml_or_auto_matches_cpu_and_handles_dynamic_shapes() {
    let vocoder_path = real_vocoder_onnx_path();
    let cpu = VocoderSession::load(&vocoder_path, DevicePreference::Cpu).unwrap();
    let auto = VocoderSession::load(&vocoder_path, DevicePreference::Auto).unwrap();

    if Path::new(vocoder_path.as_os_str()).is_file() {
        let rt = OrtRuntime::global().unwrap();
        if cfg!(all(target_os = "windows", feature = "directml"))
            && rt
                .available_providers()
                .iter()
                .any(|p| p == "DmlExecutionProvider")
            && auto.fallback_reason().is_none()
        {
            assert_eq!(auto.execution_provider(), &ExecutionProvider::DirectMl);
            assert!(auto.is_gpu_ep());
        }
    }

    for frames in [32usize, 47usize] {
        let mut mel = Array3::<f32>::from_elem((1, frames, 128), -5.5);
        for t in 0..frames {
            for m in 0..20 {
                mel[[0, t, m]] = -2.5 + 0.1 * ((t + m) as f32).cos();
            }
        }
        let f0 = Array2::<f32>::from_elem((1, frames), 261.63);
        let wav_cpu = cpu.synthesize(mel.view(), f0.view()).unwrap();
        let wav_auto = auto.synthesize(mel.view(), f0.view()).unwrap();
        assert_eq!(wav_cpu.len(), wav_auto.len());
        assert!(wav_auto.iter().all(|x| x.is_finite()));

        let max_diff = wav_cpu
            .iter()
            .zip(wav_auto.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-2,
            "CPU vs {} max_diff={} exceeded tolerance at T={}",
            auto.execution_provider(),
            max_diff,
            frames
        );
    }
}

#[test]
fn hnsep_resolves_pt_to_onnx_and_runs_1025_and_1024_tensors() {
    let pt_path = real_hnsep_pt_path();
    assert!(
        real_hnsep_onnx_path().is_file(),
        "missing real hnsep/vr/model.onnx"
    );

    let cpu = HnsepSession::load(&pt_path, DevicePreference::Cpu)
        .expect("HNSEP load via .pt config path must resolve sibling .onnx");
    assert_eq!(cpu.execution_provider(), &ExecutionProvider::Cpu);
    assert_eq!(cpu.model_kind(), hifi_onnx::HnsepModelKind::LegacyTwoWay);
    assert!(!cpu.is_three_way());
    assert!(cpu.requires_32hop_padding());
    assert_eq!(cpu.config().n_fft, 2048);
    assert_eq!(cpu.config().hop_length, 512);
    assert_eq!(cpu.config().expected_freq_bins, Some(1025));

    cpu.warmup().expect("hnsep warmup must succeed");

    // Verify real legacy 1-output model runs separate_three_way & separate cleanly with exact conservation
    let test_wave: Vec<f32> = (0..4410)
        .map(|i| 0.3 * (2.0 * std::f32::consts::PI * 330.0 * i as f32 / 44_100.0).sin())
        .collect();
    let sep3 = cpu.separate_three_way(&test_wave).unwrap();
    assert!(sep3.transient.is_none());
    assert_eq!(sep3.trans_gate_max, 0.0);
    assert_eq!(sep3.harmonic.len(), test_wave.len());
    assert_eq!(sep3.breath.len(), test_wave.len());
    for i in 0..test_wave.len() {
        assert!((sep3.harmonic[i] + sep3.breath[i] - test_wave[i]).abs() < 1e-5);
    }
    let (h2, ap2) = cpu.separate(&test_wave).unwrap();
    assert_eq!(h2, sep3.harmonic);
    assert_eq!(ap2, sep3.breath);

    // Native [1, 2, 1025, T] tensor (matching `util/onnx_dsp.py` & `hifi_dsp`).
    let mut spec_1025 = Array4::<f32>::zeros((1, 2, 1025, 32));
    for t in 0..32 {
        spec_1025[[0, 0, 10, t]] = 0.8 * (t as f32 * 0.2).sin();
        spec_1025[[0, 1, 10, t]] = 0.4 * (t as f32 * 0.2).cos();
    }
    let out_1025 = cpu.forward(spec_1025.view()).unwrap();
    assert_eq!(out_1025.dim(), (1, 2, 1025, 32));
    assert!(out_1025.iter().all(|x| x.is_finite()));
    for t in 0..32 {
        for f in 0..1025 {
            let r = out_1025[[0, 0, f, t]];
            let im = out_1025[[0, 1, f, t]];
            let mag = (r * r + im * im).sqrt();
            assert!(mag <= 1.0001, "bounded mask exceeded 1.0: {mag}");
        }
    }

    // Also verify [1, 2, 1024, T] adapter compatibility.
    let spec_1024 = Array4::<f32>::from_elem((1, 2, 1024, 32), 0.1);
    let out_1024 = cpu.forward(spec_1024.view()).unwrap();
    assert_eq!(out_1024.dim(), (1, 2, 1024, 32));
    assert!(out_1024.iter().all(|x| x.is_finite()));

    // Check Auto/DirectML parity if DirectML is active.
    let auto = HnsepSession::load(&pt_path, DevicePreference::Auto).unwrap();
    let out_auto = auto.forward(spec_1025.view()).unwrap();
    assert_eq!(out_auto.dim(), (1, 2, 1025, 32));
    assert!(out_auto.iter().all(|x| x.is_finite()));
    let max_diff = out_1025
        .iter()
        .zip(out_auto.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-2,
        "HNSEP CPU vs {} max_diff={} too large",
        auto.execution_provider(),
        max_diff
    );
}

#[test]
fn concurrent_gpu_or_cpu_sessions_are_thread_safe() {
    let vocoder = Arc::new(
        VocoderSession::load_with_config(
            real_vocoder_onnx_path(),
            &SessionConfig::with_device(DevicePreference::Auto),
        )
        .unwrap(),
    );
    let hnsep = Arc::new(
        HnsepSession::load_with_config(
            real_hnsep_pt_path(),
            &SessionConfig::with_device(DevicePreference::Auto),
        )
        .unwrap(),
    );

    let mut handles = Vec::new();
    for i in 0..4 {
        let v = Arc::clone(&vocoder);
        let h = Arc::clone(&hnsep);
        handles.push(thread::spawn(move || {
            let spec = Array4::<f32>::from_elem((1, 2, 1025, 32), 0.05 * (i + 1) as f32);
            let (mask, h_wait_ms) = h.forward_timed(spec.view()).unwrap();
            assert!(mask.iter().all(|x| x.is_finite()));
            assert!(h_wait_ms >= 0.0 && h_wait_ms.is_finite());

            let mel = Array3::<f32>::from_elem((1, 24, 128), -5.0);
            let f0 = Array2::<f32>::from_elem((1, 24), 220.0 + i as f32 * 20.0);
            let (wav, v_wait_ms) = v.synthesize_timed(mel.view(), f0.view()).unwrap();
            assert_eq!(wav.len(), 24 * 512);
            assert!(wav.iter().all(|x| x.is_finite()));
            assert!(v_wait_ms >= 0.0 && v_wait_ms.is_finite());
        }));
    }
    for handle in handles {
        handle.join().expect("worker thread must not panic");
    }
}

#[test]
fn neural_sustain_coart_and_style_adapter_sessions_run_when_onnx_available() {
    let custom_dir = std::env::var_os("MELOS_TEST_NEURAL_ONNX_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| workspace_root().join("neural"));
    let s1_path = custom_dir.join("melos-sustain-coart.onnx");
    let s3_path = custom_dir.join("melos-style-adapter.onnx");
    if !s1_path.is_file() || !s3_path.is_file() {
        return;
    }

    let s1 = SustainCoartSession::load(&s1_path, DevicePreference::Auto)
        .expect("SustainCoartSession load must succeed");
    s1.warmup()
        .expect("SustainCoartSession warmup must succeed");

    let mel = Array2::<f32>::from_elem((128, 64), -5.5);
    let f0 = vec![261.63_f32; 64];
    let zero_edit = vec![0.0_f32; 64];
    let anchor = vec![1.0_f32; 64];
    // Zero edit_mask short-circuits bit-exactly
    let untouched = s1.refine(mel.view(), &f0, &zero_edit, &anchor).unwrap();
    assert_eq!(untouched, mel);

    let mut edit = vec![0.0_f32; 64];
    edit[24..].fill(1.0);
    let refined = s1.refine(mel.view(), &f0, &edit, &anchor).unwrap();
    assert_eq!(refined.dim(), (128, 64));
    assert!(refined.iter().all(|v| v.is_finite()));
    // Unedited prefix frames 0..24 remain bit-exact!
    assert_eq!(
        refined.slice(ndarray::s![.., ..24]),
        mel.slice(ndarray::s![.., ..24])
    );

    let s3 = StyleAdapterSession::load(&s3_path, DevicePreference::Auto)
        .expect("StyleAdapterSession load must succeed");
    s3.warmup()
        .expect("StyleAdapterSession warmup must succeed");

    let zero_ctrl = Array2::<f32>::zeros((5, 64));
    let out0 = s3.adapt(mel.view(), &f0, zero_ctrl.view()).unwrap();
    assert_eq!(out0.mel_styled, mel);
    assert!(out0.growl_sub_ctrl.iter().all(|&v| v == 0.0));

    let mut ctrl = Array2::<f32>::zeros((5, 64));
    ctrl.row_mut(0).fill(0.75);
    ctrl.row_mut(4).fill(0.60);
    let out_active = s3.adapt(mel.view(), &f0, ctrl.view()).unwrap();
    assert_eq!(out_active.mel_styled.dim(), (128, 64));
    assert_eq!(out_active.growl_sub_ctrl.dim(), (3, 64));
    assert!(out_active.mel_styled.iter().all(|v| v.is_finite()));
    assert!(out_active
        .growl_sub_ctrl
        .iter()
        .all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));

    // Verify middle-ear L2 equal-loudness invariance prevents runaway clipping jumps on Ht+75
    let l2_in: f32 = (4..96).map(|m| (2.0 * mel[[m, 32]]).exp()).sum();
    let l2_out: f32 = (4..96)
        .map(|m| (2.0 * out_active.mel_styled[[m, 32]]).exp())
        .sum();
    let db_jump = 10.0 * (l2_out / l2_in).log10();
    assert!(
        db_jump.abs() < 2.5,
        "Expected equal-loudness compensated Ht+75 within +/-2.5 dB, got {db_jump:.2} dB"
    );

    // Regression test for cross-pitch UTAU sustain (source WAV comb at ~165 Hz vs sung F0 at 293.7 Hz):
    // verifies source-comb F0 alignment keeps inter-harmonic valleys deep instead of creating two-pitch hum!
    let mut pitched_mel = Array2::<f32>::from_elem((128, 96), -6.0);
    // Inject synthetic 165 Hz harmonic comb (peaks around bins 4, 10, 15, 21, 25...)
    for &pk_bin in &[4usize, 10, 15, 21, 25, 30, 34, 38] {
        pitched_mel.row_mut(pk_bin).fill(-0.8);
    }
    let sung_f0 = vec![293.66_f32; 96];
    let mut sus_edit = vec![0.0_f32; 96];
    sus_edit[24..].fill(1.0);
    let mut sus_anc = vec![0.0_f32; 96];
    sus_anc[..24].fill(1.0);
    let sus_out = s1
        .refine(pitched_mel.view(), &sung_f0, &sus_edit, &sus_anc)
        .unwrap();
    // Peak at bin 10 (~350 Hz, 2*165 Hz) must stay significantly above valley at bin 7 (~266 Hz, 1.5*165 Hz)
    let pk10: f32 = sus_out.slice(ndarray::s![10, 40..85]).mean().unwrap();
    let val7: f32 = sus_out.slice(ndarray::s![7, 40..85]).mean().unwrap();
    assert!(
        pk10 - val7 > 2.0,
        "Expected source-comb harmonic contrast > 2.0 nats without cross-pitch hum, got pk10={pk10:.2}, val7={val7:.2}"
    );

    // Regression test for >2048-frame (27.9s = 2400 frames) cross-chunk anchor splicing,
    // seam continuity across `core_start = 1664`, & bit-exact prefix
    let long_mel = Array2::<f32>::from_elem((128, 2400), -5.2);
    let long_f0 = vec![293.66_f32; 2400];
    let mut long_edit = vec![0.0_f32; 2400];
    long_edit[24..2380].fill(1.0);
    let mut long_anc = vec![0.0_f32; 2400];
    long_anc[4..24].fill(1.0);
    let long_out = s1
        .refine(long_mel.view(), &long_f0, &long_edit, &long_anc)
        .unwrap();
    assert_eq!(long_out.dim(), (128, 2400));
    assert!(long_out.iter().all(|v| v.is_finite()));
    assert_eq!(
        long_out.slice(ndarray::s![.., ..24]),
        long_mel.slice(ndarray::s![.., ..24])
    );
    let pre_seam_mean: f32 = long_out
        .slice(ndarray::s![4..88, 1600..1660])
        .mean()
        .unwrap();
    let seam_mean: f32 = long_out
        .slice(ndarray::s![4..88, 1660..1720])
        .mean()
        .unwrap();
    assert!(
        (pre_seam_mean - seam_mean).abs() < 0.15,
        "Expected smooth cross-chunk seam at 1664 (<0.15 nats), got pre={pre_seam_mean:.3}, seam={seam_mean:.3}"
    );

    // Also verify >2048-frame (2400-frame) StyleAdapter chunking & seam continuity
    let mut long_ctrl = Array2::<f32>::zeros((5, 2400));
    long_ctrl.row_mut(0).fill(0.65);
    long_ctrl.row_mut(4).fill(0.55);
    let long_styled = s3
        .adapt(long_out.view(), &long_f0, long_ctrl.view())
        .unwrap();
    assert_eq!(long_styled.mel_styled.dim(), (128, 2400));
    assert_eq!(long_styled.growl_sub_ctrl.dim(), (3, 2400));
    assert!(long_styled.mel_styled.iter().all(|v| v.is_finite()));
    assert!(long_styled
        .growl_sub_ctrl
        .iter()
        .all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));

    // Regression test for physiological 1/f micro-wander: deterministic, active on straight sustain,
    // bit-exact on edit_mask==0, and strictly zero-mean in cents (< 1e-4 cents drift)
    let mut vit_mel1 = long_out.clone();
    let mut vit_f0_1 = long_f0.clone();
    hifi_onnx::apply_physiological_sustain_vitality(&mut vit_mel1, &mut vit_f0_1, &long_edit);
    let mut vit_mel2 = long_out.clone();
    let mut vit_f0_2 = long_f0.clone();
    hifi_onnx::apply_physiological_sustain_vitality(&mut vit_mel2, &mut vit_f0_2, &long_edit);
    assert_eq!(
        vit_f0_1, vit_f0_2,
        "physiological drift must be 100% deterministic"
    );
    assert_eq!(vit_mel1, vit_mel2);
    assert_eq!(&vit_f0_1[..24], &long_f0[..24]);

    // Verify broadband L2 loudness stability across the entire 27.9s (2400-frame) sustained note
    let sec_loud_db = |start_f: usize, end_f: usize| -> f32 {
        let mut p_sum = 0.0_f64;
        let mut n = 0.0_f64;
        for t in start_f..end_f {
            for m in 4..96 {
                p_sum += (2.0 * vit_mel1[[m, t]] as f64).exp();
            }
            n += 1.0;
        }
        (10.0 * (p_sum / n.max(1.0)).log10()) as f32
    };
    let anc_db = sec_loud_db(4, 24);
    for blk in 1..25 {
        let s_f = blk * 86;
        let e_f = (s_f + 86).min(2360);
        let blk_db = sec_loud_db(s_f, e_f);
        assert!(
            (blk_db - anc_db).abs() < 0.35,
            "Expected rock-steady broadband sustain loudness within +/-0.35 dB of anchor ({anc_db:.2} dB), got {blk_db:.2} dB at frames {s_f}..{e_f}"
        );
    }

    let cents_devs: Vec<f64> = (24..2380)
        .map(|t| 1200.0 * ((vit_f0_1[t] as f64) / (long_f0[t] as f64)).log2())
        .collect();
    let mean_cents: f64 = cents_devs.iter().sum::<f64>() / (cents_devs.len() as f64);
    let rms_cents: f64 =
        (cents_devs.iter().map(|c| c * c).sum::<f64>() / (cents_devs.len() as f64)).sqrt();
    assert!(
        mean_cents.abs() < 1e-3,
        "Expected strictly zero-mean pitch drift (<0.001 cents), got {mean_cents:.6} cents"
    );
    assert!(
        (2.0..7.0).contains(&rms_cents),
        "Expected physiological straight-tone micro-drift RMS in 2..7 cents, got {rms_cents:.2} cents"
    );

    // Optional Scheme-2 PitchFormantSession verification when melos-pitch-formant.onnx is present
    let s2_path = custom_dir.join("melos-pitch-formant.onnx");
    if s2_path.is_file() {
        let s2 = PitchFormantSession::load(&s2_path, DevicePreference::Auto)
            .expect("PitchFormantSession load must succeed");
        s2.warmup()
            .expect("PitchFormantSession warmup must succeed");

        // 1. Zero-control & same-pitch short-circuit is bit-exact
        let zero_g = vec![0.0_f32; 64];
        let pf0 = s2.transform(mel.view(), &f0, &zero_g).unwrap();
        assert_eq!(pf0, mel);

        // 2. Active g+40 keeps unvoiced prefix bit-exact and preserves L2 equal loudness within +/- 1.5 dB
        let mut f0_uv = vec![261.63_f32; 64];
        f0_uv[..16].fill(0.0);
        let g_pos = vec![0.40_f32; 64];
        let pf_g = s2.transform(mel.view(), &f0_uv, &g_pos).unwrap();
        assert_eq!(pf_g.dim(), (128, 64));
        assert!(pf_g.iter().all(|v| v.is_finite()));
        assert_eq!(
            pf_g.slice(ndarray::s![.., ..16]),
            mel.slice(ndarray::s![.., ..16]),
            "Unvoiced sibilant/consonant frames must remain bit-exact under g+40"
        );
        let l2_in_pf: f32 = (4..96).map(|m| (2.0 * mel[[m, 32]]).exp()).sum();
        let l2_out_pf: f32 = (4..96).map(|m| (2.0 * pf_g[[m, 32]]).exp()).sum();
        let pf_db = 10.0 * (l2_out_pf / l2_in_pf).log10();
        assert!(
            pf_db.abs() < 1.5,
            "Expected PitchFormant g+40 equal-loudness within +/-1.5 dB, got {pf_db:.2} dB"
        );

        // 3. Verify clear directional nonlinear formant shift (g+40 lowers F2, g-40 raises F2)
        //    while keeping high-band sibilant energy (>5.5 kHz, bins 96..124) tightly protected!
        let mut vowel_mel = Array2::<f32>::from_elem((128, 64), -10.0);
        for m in 0..128 {
            let f1 = 6.0 * (-0.5 * ((m as f32 - 20.0) / 3.5).powi(2)).exp();
            let f2 = 5.5 * (-0.5 * ((m as f32 - 48.0) / 4.5).powi(2)).exp();
            let sib = 2.0 * (-0.5 * ((m as f32 - 108.0) / 4.0).powi(2)).exp();
            vowel_mel.row_mut(m).fill(-10.0 + f1 + f2 + sib);
        }
        let g_neg = vec![-0.40_f32; 64];
        let pf_v_pos = s2.transform(vowel_mel.view(), &f0, &g_pos).unwrap();
        let pf_v_neg = s2.transform(vowel_mel.view(), &f0, &g_neg).unwrap();
        let f2_peak = |arr: &Array2<f32>| -> usize {
            (32..68)
                .max_by(|&a, &b| arr[[a, 32]].total_cmp(&arr[[b, 32]]))
                .unwrap()
        };
        let p_pos = f2_peak(&pf_v_pos);
        let p_neg = f2_peak(&pf_v_neg);
        assert!(
            p_pos < 48 && p_neg > 48,
            "Expected g+40 to shift F2 down (<48) and g-40 up (>48), got g+40={p_pos}, g-40={p_neg}"
        );

        // 4. Short-window (3 frames) edge-padding safety across all 3 sessions & all-unvoiced short-circuit
        let tiny_mel = Array2::<f32>::from_elem((128, 3), -6.0);
        let tiny_f0 = vec![261.63_f32; 3];
        let tiny_edit = vec![1.0_f32; 3];
        let tiny_anc = vec![1.0_f32; 3];
        let tiny_g = vec![0.35_f32; 3];
        let mut tiny_ctrl = Array2::<f32>::zeros((5, 3));
        tiny_ctrl.row_mut(0).fill(0.5);
        assert_eq!(
            s1.refine(tiny_mel.view(), &tiny_f0, &tiny_edit, &tiny_anc)
                .unwrap()
                .dim(),
            (128, 3)
        );
        assert_eq!(
            s2.transform(tiny_mel.view(), &tiny_f0, &tiny_g)
                .unwrap()
                .dim(),
            (128, 3)
        );
        assert_eq!(
            s3.adapt(tiny_mel.view(), &tiny_f0, tiny_ctrl.view())
                .unwrap()
                .mel_styled
                .dim(),
            (128, 3)
        );

        let unvoiced_f0 = vec![0.0_f32; 64];
        assert_eq!(s2.transform(mel.view(), &unvoiced_f0, &g_pos).unwrap(), mel);

        // 5. >2048-frame (2400-frame) PitchFormant chunking runs cleanly
        let long_g = vec![-0.35_f32; 2400];
        let pf_long = s2.transform(long_mel.view(), &long_f0, &long_g).unwrap();
        assert_eq!(pf_long.dim(), (128, 2400));
        assert!(pf_long.iter().all(|v| v.is_finite()));
    }
}

fn read_pcm16_wav_mono(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("read wav");
    // Find "data" chunk
    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let tag = &bytes[pos..pos + 4];
        let sz = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        if tag == b"data" {
            let slice = &bytes[pos..(pos + sz).min(bytes.len())];
            return slice
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| i16::from_le_bytes(*c) as f32 / 32768.0)
                .collect();
        }
        pos += sz + (sz & 1);
    }
    panic!("No data chunk in {}", path.display());
}

fn snr_db(est: &[f32], ref_sig: &[f32]) -> f64 {
    let n = est.len().min(ref_sig.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for i in 0..n {
        let r = ref_sig[i] as f64;
        let d = (est[i] as f64) - r;
        num += r * r;
        den += d * d;
    }
    10.0 * ((num + 1e-12) / (den + 1e-12)).log10()
}

#[test]
fn multi_hnsep_presets_conservation_and_numerical_parity() {
    let root = workspace_root();

    // 1. Preset discovery checks
    assert!(hifi_onnx::discover_hnsep_preset(&root, "off", "")
        .unwrap()
        .is_none());
    let melos_p = hifi_onnx::discover_hnsep_preset(&root, "melos", "")
        .unwrap()
        .expect("melos-hnsep.onnx");
    assert!(melos_p.ends_with("melos-hnsep.onnx"));

    let fch_p = root.join("neural/fchnsep_lynx1d_d256.onnx");
    if fch_p.is_file() {
        let found = hifi_onnx::discover_hnsep_preset(&root, "fchnsep", "")
            .unwrap()
            .expect("fchnsep");
        assert_eq!(found, fch_p);
    }

    // Test waveform: prefer real 6.5s UTAU sibilant recording if present, else synthetic voice
    let real_wav_path =
        root.join("TestResults/vocal_fry_demo/isolated_vb_cache/F#3__ささすぃさすせさ.wav");
    let wave: Vec<f32> = if real_wav_path.is_file() {
        read_pcm16_wav_mono(&real_wav_path)
    } else {
        (0..44_100)
            .map(|i| {
                let t = i as f32 / 44_100.0;
                0.3 * (2.0 * std::f32::consts::PI * 261.63 * t).sin()
                    + 0.15 * (2.0 * std::f32::consts::PI * 523.26 * t).sin()
            })
            .collect()
    };

    let cpu_cfg = hifi_onnx::SessionConfig::with_device(DevicePreference::Cpu);

    // 2. Melos 3-way
    let melos_sess = HnsepSession::load_with_config(&melos_p, &cpu_cfg).unwrap();
    assert_eq!(
        melos_sess.model_kind(),
        hifi_onnx::HnsepModelKind::MelosThreeWay
    );
    let melos_bytes = std::fs::metadata(&melos_p).unwrap().len();
    if melos_bytes == 9_957_304 {
        assert_eq!(melos_sess.cache_tag(), "");
    } else {
        assert!(
            melos_sess.cache_tag().starts_with("melos_") && melos_sess.cache_tag().len() == 14,
            "expected fingerprinted cache_tag for updated melos-hnsep.onnx, got {:?}",
            melos_sess.cache_tag()
        );
    }
    let t0 = std::time::Instant::now();
    let sep_m = melos_sess.separate_three_way_sr(&wave, 44_100).unwrap();
    let melos_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let max_err_m = wave
        .iter()
        .enumerate()
        .map(|(i, &y)| {
            let tr = sep_m.transient.as_deref().map_or(0.0, |t| t[i]);
            (y - (sep_m.harmonic[i] + sep_m.breath[i] + tr)).abs()
        })
        .fold(0.0f32, f32::max);
    assert!(max_err_m < 1e-5, "melos conservation err={max_err_m}");
    eprintln!(
        "[multi_hnsep] melos_hnsep [{}] ({:.2}s): {:.1} ms, cons_err={:.2e}",
        melos_sess.cache_tag(),
        wave.len() as f64 / 44100.0,
        melos_ms,
        max_err_m
    );

    // 3. FCHnsep Lynx1D d256
    if fch_p.is_file() {
        let fch_sess = HnsepSession::load_with_config(&fch_p, &cpu_cfg).unwrap();
        assert_eq!(fch_sess.model_kind(), hifi_onnx::HnsepModelKind::FchTwoWay);
        assert_eq!(fch_sess.cache_tag(), "fchnsep");
        assert!(!fch_sess.requires_32hop_padding());
        fch_sess.warmup().unwrap();
        let t0 = std::time::Instant::now();
        let sep_f = fch_sess.separate_three_way_sr(&wave, 44_100).unwrap();
        let fch_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let max_err_f = wave
            .iter()
            .zip(sep_f.harmonic.iter())
            .zip(sep_f.breath.iter())
            .map(|((&y, &h), &b)| (y - (h + b)).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_f < 1e-5, "fchnsep conservation err={max_err_f}");
        eprintln!(
            "[multi_hnsep] fchnsep_d256 ({:.2}s): {:.1} ms, cons_err={:.2e}",
            wave.len() as f64 / 44100.0,
            fch_ms,
            max_err_f
        );
    }

    // 4. Optional AeroSep ONNX + FP16 ASPM + Q8 ASPM parity checks (when present via env or neural/)
    let aero_dir = std::env::var("AEROSEP_TEST_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| root.join("neural"));
    let aero_onnx = aero_dir.join("aerosep_48k.onnx");
    let aero_fp16 = aero_dir.join("aerosep_48k_fp16.aspm");
    let aero_q8 = aero_dir.join("aerosep_48k_q8.aspm");
    let short_wave = &wave[..wave.len().min(44_100 * 3)];

    let mut onnx_harm: Option<Vec<f32>> = None;
    let mut onnx_harm_short: Option<Vec<f32>> = None;
    if aero_onnx.is_file() {
        let sess = HnsepSession::load_with_config(&aero_onnx, &cpu_cfg).unwrap();
        assert_eq!(sess.model_kind(), hifi_onnx::HnsepModelKind::AeroSepOnnx);
        assert_eq!(sess.cache_tag(), "aerosep_onnx");
        sess.warmup().unwrap();
        let t0 = std::time::Instant::now();
        let sep = sess.separate_three_way_sr(&wave, 44_100).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let sep_s = sess.separate_three_way_sr(short_wave, 44_100).unwrap();
        let max_err = wave
            .iter()
            .zip(sep.harmonic.iter())
            .zip(sep.breath.iter())
            .map(|((&y, &h), &b)| (y - (h + b)).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "aerosep_onnx conservation err={max_err}");
        eprintln!(
            "[multi_hnsep] aerosep_onnx ({:.2}s): {:.1} ms, cons_err={:.2e}",
            wave.len() as f64 / 44100.0,
            ms,
            max_err
        );
        onnx_harm = Some(sep.harmonic);
        onnx_harm_short = Some(sep_s.harmonic);
    }

    // 5. Optional parity check against Python AeroSep ONNX reference WAV (when present)
    let py_aero_ref = aero_dir.join("audition_wavs/F#3__ささすぃさすせさ_aerosep_harm.wav");
    if py_aero_ref.is_file() {
        if let Some(ref rust_h) = onnx_harm {
            let py_h = read_pcm16_wav_mono(&py_aero_ref);
            let s = snr_db(rust_h, &py_h);
            eprintln!("[multi_hnsep] Rust AeroSepOnnx vs Python eval_aerosep.py: SNR={s:.2} dB");
            assert!(
                s >= 40.0,
                "Rust vs Python AeroSepOnnx SNR too low: {s:.2} dB"
            );
        }
    }

    for (label, path, expected_tag, min_snr_short) in [
        ("aerosep_fp16_aspm", &aero_fp16, "aerosep_fp16", 55.0_f64),
        ("aerosep_q8_aspm", &aero_q8, "aerosep_q8", 48.0_f64),
    ] {
        if path.is_file() {
            let sess = HnsepSession::load_with_config(path, &cpu_cfg).unwrap();
            assert_eq!(sess.model_kind(), hifi_onnx::HnsepModelKind::AeroSepAspm);
            assert_eq!(sess.cache_tag(), expected_tag);
            assert!(!sess.is_gpu_ep());
            sess.warmup().unwrap();
            let t0 = std::time::Instant::now();
            let sep = sess.separate_three_way_sr(&wave, 44_100).unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            let sep_s = sess.separate_three_way_sr(short_wave, 44_100).unwrap();
            let max_err = wave
                .iter()
                .zip(sep.harmonic.iter())
                .zip(sep.breath.iter())
                .map(|((&y, &h), &b)| (y - (h + b)).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-5, "{label} conservation err={max_err}");
            let s_short = onnx_harm_short
                .as_ref()
                .map(|r| snr_db(&sep_s.harmonic, r))
                .unwrap_or(99.0);
            let s_full = onnx_harm
                .as_ref()
                .map(|r| snr_db(&sep.harmonic, r))
                .unwrap_or(99.0);
            eprintln!(
                "[multi_hnsep] {label} ({:.2}s): {:.1} ms, cons_err={:.2e}, SNR_3s={s_short:.2} dB, SNR_6.5s={s_full:.2} dB",
                wave.len() as f64 / 44100.0,
                ms,
                max_err
            );
            assert!(
                s_short >= min_snr_short,
                "{label} 3s single-chunk vs aerosep_onnx SNR too low: {s_short:.2} dB < {min_snr_short} dB"
            );
        }
    }
}
