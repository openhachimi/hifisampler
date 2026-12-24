use axum::body::Body;
use axum::http::{Request, StatusCode};
use hifi_core::audio::{read_wav, write_wav, AudioBuffer, DEFAULT_SAMPLE_RATE};
use hifi_server::config::ServerConfig;
use hifi_server::phrase_mgr::{
    note_sidecar_path, PhraseBatchNoteSpec, PhraseBatchRequest, PhrasePrefetchRequest,
    WavtoolStepRequest,
};
use hifi_server::pipeline::RealResampleEngine;
use hifi_server::resampler::{OnnxRunner, ResampleEngine, ResampleError};
use hifi_server::routes::{build_router, AppState};
use hifi_server::stats::StatsCollector;
use ndarray::{Array2, Array4, ArrayView2};
use std::f32::consts::PI;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use tower::ServiceExt;
use uuid::Uuid;

struct CountingMockOnnx {
    vocoder_calls: AtomicUsize,
}

impl CountingMockOnnx {
    fn new() -> Self {
        Self {
            vocoder_calls: AtomicUsize::new(0),
        }
    }
}

impl OnnxRunner for CountingMockOnnx {
    fn hnsep_uses_gpu(&self) -> bool {
        false
    }

    fn vocoder_uses_gpu(&self) -> bool {
        false
    }

    fn run_hnsep_mask(&self, stft_tensor: &Array4<f32>) -> Result<Array4<f32>, ResampleError> {
        let (_, _, f, t) = stft_tensor.dim();
        let mut mask = Array4::<f32>::zeros((1, 2, f, t));
        mask.slice_mut(ndarray::s![0, 0, .., ..]).fill(0.8);
        Ok(mask)
    }

    fn run_vocoder(&self, _mel: ArrayView2<f32>, f0: &[f32]) -> Result<Vec<f32>, ResampleError> {
        self.vocoder_calls.fetch_add(1, Ordering::SeqCst);
        let hop = 512usize;
        let sr = 44100.0_f32;
        let total = f0.len().max(1) * hop;
        let mut out = Vec::with_capacity(total);
        let mut phase = 0.0_f32;
        for i in 0..total {
            let hz = f0[(i / hop).min(f0.len().saturating_sub(1))];
            phase += 2.0 * PI * hz / sr;
            out.push(0.25 * phase.sin());
        }
        Ok(out)
    }
}

fn generate_sine_wav(path: &Path, dur_sec: f32) {
    let n = (DEFAULT_SAMPLE_RATE as f32 * dur_sec) as usize;
    let samples: Vec<f32> = (0..n)
        .map(|i| 0.4 * (2.0 * PI * 440.0 * i as f32 / DEFAULT_SAMPLE_RATE as f32).sin())
        .collect();
    write_wav(path, &AudioBuffer::new(samples, DEFAULT_SAMPLE_RATE, 1)).unwrap();
}

fn env_tokens(ovr_ms: f64) -> Vec<String> {
    [
        "0",
        "25",
        "25",
        "0",
        "100",
        "100",
        "0",
        &ovr_ms.to_string(),
        "0",
        "100",
        "100",
    ]
    .into_iter()
    .map(String::from)
    .collect()
}

fn make_resampler_args(in_wav: &Path, out_wav: &Path, tone: &str, len_ms: &str) -> Vec<String> {
    vec![
        in_wav.to_string_lossy().into_owned(),
        out_wav.to_string_lossy().into_owned(),
        tone.to_string(),
        "100".to_string(),
        "".to_string(),
        "0".to_string(),
        len_ms.to_string(),
        "0".to_string(),
        "0".to_string(),
        "100".to_string(),
        "0".to_string(),
        "!120".to_string(),
        "AA".to_string(),
    ]
}

#[test]
fn eight_note_temp_bat_phrase_uses_single_vocoder_call_and_backfills_stubs() {
    let tmp = std::env::temp_dir().join(format!("hifi_phrase_8n_{}", Uuid::new_v4().simple()));
    fs::create_dir_all(&tmp).unwrap();
    let in_wav = tmp.join("src.wav");
    generate_sine_wav(&in_wav, 0.5);

    let onnx = Arc::new(CountingMockOnnx::new());
    let engine = RealResampleEngine::new(ServerConfig::default(), onnx.clone()).unwrap();
    let stats = StatsCollector::default();

    let tones = ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5"];
    let mut note_outs = Vec::with_capacity(8);

    // 8 sequential /phrase/prepare calls -> 0 vocoder calls
    for (i, tone) in tones.iter().enumerate() {
        let out_wav = tmp.join(format!("res-{i:04}.wav"));
        let args = make_resampler_args(&in_wav, &out_wav, tone, "300");
        engine.prepare_phrase_note(&args, &stats).unwrap();
        assert!(note_sidecar_path(&out_wav).exists());
        assert_eq!(read_wav(&out_wav).unwrap().samples.len(), 64);
        note_outs.push(out_wav);
    }
    assert_eq!(onnx.vocoder_calls.load(Ordering::SeqCst), 0);

    let phrase_out = tmp.join("cat-8notes.wav");
    // Steps 0..7 in temp.bat mode (expected_steps = 8, batch_id = 1001)
    for (i, note_wav) in note_outs.iter().enumerate() {
        let ovr = if i == 0 { 0.0 } else { 50.0 };
        engine
            .process_wavtool_step(
                WavtoolStepRequest {
                    output_file: phrase_out.to_string_lossy().into_owned(),
                    input_file: note_wav.to_string_lossy().into_owned(),
                    stp_ms: 0.0,
                    dur_ms: 250.0,
                    envelope: env_tokens(ovr),
                    commit: false,
                    batch_id: Some(1001),
                    expected_steps: Some(8),
                    fallback_resampler_args: None,
                    force_direct_audio: false,
                    request_id: None,
                },
                &stats,
            )
            .unwrap();
        if i < 7 {
            assert_eq!(onnx.vocoder_calls.load(Ordering::SeqCst), 0);
            assert!(!phrase_out.exists());
        }
    }

    // Step 7 triggers exactly ONE vocoder pass!
    assert_eq!(onnx.vocoder_calls.load(Ordering::SeqCst), 1);
    assert!(phrase_out.exists());

    // Expected duration: 8 * 250ms - 7 * 50ms = 1650ms -> round(1.65 * 44100) = 72765 samples
    let rendered = read_wav(&phrase_out).unwrap();
    let expected_samples = (1.650 * 44100.0_f64).round() as usize;
    assert_eq!(rendered.samples.len(), expected_samples);
    assert!(rendered.samples.iter().all(|v| v.is_finite()));
    let peak = rendered
        .samples
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f32, f32::max);
    assert!(
        peak > 0.05,
        "phrase output unexpectedly silent: peak={peak}"
    );

    // All 8 stub note WAVs are backfilled asynchronously in the background worker; flush and verify!
    engine.flush_background_tasks();
    for note_wav in &note_outs {
        let backfilled = read_wav(note_wav).unwrap();
        assert!(backfilled.samples.len() > 64);
        let n_peak = backfilled
            .samples
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f32, f32::max);
        assert!(n_peak > 0.01, "stub not backfilled: {}", note_wav.display());
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn batch_id_change_resets_incomplete_session_and_fallback_recovers_missing_sidecar() {
    let tmp = std::env::temp_dir().join(format!("hifi_phrase_rst_{}", Uuid::new_v4().simple()));
    fs::create_dir_all(&tmp).unwrap();
    let in_wav = tmp.join("src.wav");
    generate_sine_wav(&in_wav, 0.5);

    let onnx = Arc::new(CountingMockOnnx::new());
    let engine = RealResampleEngine::new(ServerConfig::default(), onnx.clone()).unwrap();
    let stats = StatsCollector::default();
    let phrase_out = tmp.join("cat-reset.wav");

    // Partial aborted batch 77 step 0
    let n0 = tmp.join("res-0.wav");
    engine
        .prepare_phrase_note(&make_resampler_args(&in_wav, &n0, "C4", "250"), &stats)
        .unwrap();
    engine
        .process_wavtool_step(
            WavtoolStepRequest {
                output_file: phrase_out.to_string_lossy().into_owned(),
                input_file: n0.to_string_lossy().into_owned(),
                stp_ms: 0.0,
                dur_ms: 200.0,
                envelope: env_tokens(0.0),
                commit: false,
                batch_id: Some(77),
                expected_steps: Some(3),
                fallback_resampler_args: None,
                force_direct_audio: false,
                request_id: None,
            },
            &stats,
        )
        .unwrap();
    assert_eq!(onnx.vocoder_calls.load(Ordering::SeqCst), 0);

    // New batch 88 with missing .melos recovered via fallback_resampler_args
    let n_missing_0 = tmp.join("cached-0.wav");
    let n_missing_1 = tmp.join("cached-1.wav");
    write_wav(
        &n_missing_0,
        &AudioBuffer::new(vec![0.0_f32; 64], DEFAULT_SAMPLE_RATE, 1),
    )
    .unwrap();
    write_wav(
        &n_missing_1,
        &AudioBuffer::new(vec![0.0_f32; 64], DEFAULT_SAMPLE_RATE, 1),
    )
    .unwrap();

    for (idx, (path, tone, ovr)) in [(&n_missing_0, "E4", 0.0), (&n_missing_1, "G4", 40.0)]
        .into_iter()
        .enumerate()
    {
        engine
            .process_wavtool_step(
                WavtoolStepRequest {
                    output_file: phrase_out.to_string_lossy().into_owned(),
                    input_file: path.to_string_lossy().into_owned(),
                    stp_ms: 0.0,
                    dur_ms: 200.0,
                    envelope: env_tokens(ovr),
                    commit: false,
                    batch_id: Some(88),
                    expected_steps: Some(2),
                    fallback_resampler_args: Some(make_resampler_args(&in_wav, path, tone, "250")),
                    force_direct_audio: false,
                    request_id: None,
                },
                &stats,
            )
            .unwrap();
        if idx == 0 {
            assert_eq!(onnx.vocoder_calls.load(Ordering::SeqCst), 0);
        }
    }

    assert_eq!(onnx.vocoder_calls.load(Ordering::SeqCst), 1);
    let wav = read_wav(&phrase_out).unwrap();
    // Must be ONLY batch 88's length: 200 + 200 - 40 = 360ms -> 15876 samples (not polluted by batch 77!)
    assert_eq!(wav.samples.len(), (0.360 * 44100.0_f64).round() as usize);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn unix_wavtool_mode_resets_when_output_deleted_and_single_note_post_writes_no_melos() {
    let tmp = std::env::temp_dir().join(format!("hifi_phrase_unix_{}", Uuid::new_v4().simple()));
    fs::create_dir_all(&tmp).unwrap();
    let in_wav = tmp.join("src.wav");
    generate_sine_wav(&in_wav, 0.5);

    let onnx = Arc::new(CountingMockOnnx::new());
    let engine = RealResampleEngine::new(ServerConfig::default(), onnx.clone()).unwrap();
    let stats = StatsCollector::default();

    let n0 = tmp.join("unix-n0.wav");
    let n1 = tmp.join("unix-n1.wav");
    engine
        .resample(&make_resampler_args(&in_wav, &n0, "C4", "250"), &stats)
        .unwrap();
    engine
        .resample(&make_resampler_args(&in_wav, &n1, "D4", "250"), &stats)
        .unwrap();

    // Critical E2E hygiene: single-note POST / MUST NOT write .melos onto disk
    assert!(!note_sidecar_path(&n0).exists());
    assert!(!note_sidecar_path(&n1).exists());

    let phrase_out = tmp.join("unix-cat.wav");
    // UnixWavtool deletes output before step 0
    engine
        .process_wavtool_step(
            WavtoolStepRequest {
                output_file: phrase_out.to_string_lossy().into_owned(),
                input_file: n0.to_string_lossy().into_owned(),
                stp_ms: 0.0,
                dur_ms: 200.0,
                envelope: env_tokens(0.0),
                commit: false,
                batch_id: None,
                expected_steps: None,
                fallback_resampler_args: None,
                force_direct_audio: false,
                request_id: None,
            },
            &stats,
        )
        .unwrap();
    assert_eq!(read_wav(&phrase_out).unwrap().samples.len(), 8820);

    engine
        .process_wavtool_step(
            WavtoolStepRequest {
                output_file: phrase_out.to_string_lossy().into_owned(),
                input_file: n1.to_string_lossy().into_owned(),
                stp_ms: 0.0,
                dur_ms: 200.0,
                envelope: env_tokens(40.0),
                commit: false,
                batch_id: None,
                expected_steps: None,
                fallback_resampler_args: None,
                force_direct_audio: false,
                request_id: None,
            },
            &stats,
        )
        .unwrap();
    assert_eq!(
        read_wav(&phrase_out).unwrap().samples.len(),
        (0.360 * 44100.0_f64).round() as usize
    );

    // Delete output_file to simulate next UnixWavtool phrase start -> resets to 200ms
    fs::remove_file(&phrase_out).unwrap();
    engine
        .process_wavtool_step(
            WavtoolStepRequest {
                output_file: phrase_out.to_string_lossy().into_owned(),
                input_file: n0.to_string_lossy().into_owned(),
                stp_ms: 0.0,
                dur_ms: 200.0,
                envelope: env_tokens(0.0),
                commit: false,
                batch_id: None,
                expected_steps: None,
                fallback_resampler_args: None,
                force_direct_audio: false,
                request_id: None,
            },
            &stats,
        )
        .unwrap();
    assert_eq!(read_wav(&phrase_out).unwrap().samples.len(), 8820);

    let _ = fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn phrase_http_routes_enforce_readiness_anti_csrf_and_batch_render() {
    let tmp = std::env::temp_dir().join(format!("hifi_phrase_http_{}", Uuid::new_v4().simple()));
    fs::create_dir_all(&tmp).unwrap();
    let in_wav = tmp.join("src.wav");
    let direct_wav = tmp.join("direct.wav");
    generate_sine_wav(&in_wav, 0.5);
    generate_sine_wav(&direct_wav, 0.3);

    let onnx = Arc::new(CountingMockOnnx::new());
    let engine: Arc<dyn ResampleEngine> =
        Arc::new(RealResampleEngine::new(ServerConfig::default(), onnx.clone()).unwrap());
    let state = AppState::new(2, engine);
    let app = build_router(state.clone());

    // Not ready -> 503
    let r503 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/phrase/prepare")
                .body(Body::from("a.wav b.wav C4 100"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r503.status(), StatusCode::SERVICE_UNAVAILABLE);

    state.set_ready(true);

    // Anti-CSRF -> 403
    let r403 = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/phrase/wavtool")
                .header("Origin", "https://attacker.example")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r403.status(), StatusCode::FORBIDDEN);

    // POST /phrase/render batch with MelNote + Silence + DirectAudio
    let batch_out = tmp.join("batch.wav");
    let batch_req = PhraseBatchRequest {
        output_file: batch_out.to_string_lossy().into_owned(),
        notes: vec![
            PhraseBatchNoteSpec {
                resampler_args: Some(make_resampler_args(
                    &in_wav,
                    &tmp.join("unused.wav"),
                    "C4",
                    "250",
                )),
                wav_file: None,
                is_silence: false,
                stp_ms: 0.0,
                dur_ms: 200.0,
                envelope: env_tokens(0.0),
            },
            PhraseBatchNoteSpec {
                resampler_args: None,
                wav_file: None,
                is_silence: true,
                stp_ms: 0.0,
                dur_ms: 100.0,
                envelope: vec![],
            },
            PhraseBatchNoteSpec {
                resampler_args: None,
                wav_file: Some(direct_wav.to_string_lossy().into_owned()),
                is_silence: false,
                stp_ms: 0.0,
                dur_ms: 150.0,
                envelope: env_tokens(0.0),
            },
        ],
    };
    let resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/phrase/render")
                .header("Content-Type", "application/json")
                .body(Body::from(serde_json::to_string(&batch_req).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(onnx.vocoder_calls.load(Ordering::SeqCst), 1);

    let out = read_wav(&batch_out).unwrap();
    assert_eq!(out.samples.len(), (0.450 * 44100.0_f64).round() as usize);

    let _ = fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn rejects_non_wav_output_and_respects_external_wav_overwrite() {
    let tmp = std::env::temp_dir().join(format!("hifi_phrase_ext_{}", Uuid::new_v4().simple()));
    fs::create_dir_all(&tmp).unwrap();
    let in_wav = tmp.join("src.wav");
    generate_sine_wav(&in_wav, 0.5);

    let onnx = Arc::new(CountingMockOnnx::new());
    let engine: Arc<dyn ResampleEngine> =
        Arc::new(RealResampleEngine::new(ServerConfig::default(), onnx.clone()).unwrap());
    let state = AppState::new(2, engine.clone());
    state.set_ready(true);
    let app = build_router(state);

    // 1. Non-.wav output_file rejected with HTTP 400 on /phrase/wavtool and /phrase/render
    let bad_wt = WavtoolStepRequest {
        output_file: tmp.join("bad.txt").to_string_lossy().into_owned(),
        input_file: in_wav.to_string_lossy().into_owned(),
        stp_ms: 0.0,
        dur_ms: 200.0,
        envelope: vec![],
        commit: true,
        batch_id: None,
        expected_steps: None,
        fallback_resampler_args: None,
        force_direct_audio: false,
        request_id: None,
    };
    let resp_wt = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/phrase/wavtool")
                .header("Content-Type", "application/json")
                .body(Body::from(serde_json::to_string(&bad_wt).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_wt.status(), StatusCode::BAD_REQUEST);

    let bad_batch = PhraseBatchRequest {
        output_file: tmp.join("bad.exe").to_string_lossy().into_owned(),
        notes: vec![],
    };
    let resp_batch = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/phrase/render")
                .header("Content-Type", "application/json")
                .body(Body::from(serde_json::to_string(&bad_batch).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp_batch.status(), StatusCode::BAD_REQUEST);

    // 2. Prepare note, then externally overwrite note WAV -> cache/sidecar invalidated -> DirectAudio (0 vocoder calls)
    let stats = StatsCollector::default();
    let note_out = tmp.join("res-0.wav");
    engine
        .prepare_phrase_note(
            &make_resampler_args(&in_wav, &note_out, "C4", "250"),
            &stats,
        )
        .unwrap();
    assert!(note_sidecar_path(&note_out).exists());

    std::thread::sleep(std::time::Duration::from_millis(25));
    let ext_samples = vec![0.123_f32; 8820];
    write_wav(
        &note_out,
        &AudioBuffer::new(ext_samples, DEFAULT_SAMPLE_RATE, 1),
    )
    .unwrap();

    let phrase_out = tmp.join("cat-ext.wav");
    engine
        .process_wavtool_step(
            WavtoolStepRequest {
                output_file: phrase_out.to_string_lossy().into_owned(),
                input_file: note_out.to_string_lossy().into_owned(),
                stp_ms: 0.0,
                dur_ms: 200.0,
                envelope: env_tokens(0.0),
                commit: true,
                batch_id: Some(500),
                expected_steps: Some(1),
                fallback_resampler_args: Some(make_resampler_args(&in_wav, &note_out, "C4", "250")),
                force_direct_audio: false,
                request_id: None,
            },
            &stats,
        )
        .unwrap();

    assert_eq!(onnx.vocoder_calls.load(Ordering::SeqCst), 0);
    assert_eq!(read_wav(&note_out).unwrap().samples.len(), 8820);
    assert_eq!(read_wav(&phrase_out).unwrap().samples.len(), 8820);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn missing_breath_wav_degrades_to_silence_and_request_id_deduplicates_retries() {
    let tmp = std::env::temp_dir().join(format!("hifi_phrase_p02_{}", Uuid::new_v4().simple()));
    fs::create_dir_all(&tmp).unwrap();
    let in_wav = tmp.join("src.wav");
    generate_sine_wav(&in_wav, 0.5);

    let onnx = Arc::new(CountingMockOnnx::new());
    let engine = RealResampleEngine::new(ServerConfig::default(), onnx.clone()).unwrap();
    let stats = StatsCollector::default();

    let n0 = tmp.join("res-0.wav");
    let n2 = tmp.join("res-2.wav");
    engine
        .prepare_phrase_note(&make_resampler_args(&in_wav, &n0, "C4", "250"), &stats)
        .unwrap();
    engine
        .prepare_phrase_note(&make_resampler_args(&in_wav, &n2, "E4", "250"), &stats)
        .unwrap();

    let phrase_out = tmp.join("cat-breath.wav");
    // Step 0 (sent TWICE with same `request_id` simulating client HTTP retry!)
    let req0 = WavtoolStepRequest {
        output_file: phrase_out.to_string_lossy().into_owned(),
        input_file: n0.to_string_lossy().into_owned(),
        stp_ms: 0.0,
        dur_ms: 200.0,
        envelope: env_tokens(0.0),
        commit: false,
        batch_id: Some(9001),
        expected_steps: Some(3),
        fallback_resampler_args: None,
        force_direct_audio: false,
        request_id: Some(424242),
    };
    engine.process_wavtool_step(req0.clone(), &stats).unwrap();
    engine.process_wavtool_step(req0, &stats).unwrap();
    assert_eq!(onnx.vocoder_calls.load(Ordering::SeqCst), 0);

    // Step 1: Missing breath/rest WAV (`br-missing.wav` does NOT exist on disk!)
    // Must degrade cleanly to a 100ms silence step instead of aborting the 3-note phrase!
    engine
        .process_wavtool_step(
            WavtoolStepRequest {
                output_file: phrase_out.to_string_lossy().into_owned(),
                input_file: tmp.join("br-missing.wav").to_string_lossy().into_owned(),
                stp_ms: 0.0,
                dur_ms: 100.0,
                envelope: env_tokens(0.0),
                commit: false,
                batch_id: Some(9001),
                expected_steps: Some(3),
                fallback_resampler_args: None,
                force_direct_audio: false,
                request_id: Some(424243),
            },
            &stats,
        )
        .unwrap();
    assert_eq!(onnx.vocoder_calls.load(Ordering::SeqCst), 0);

    // Step 2 (final step, also retried once after commit!)
    let req2 = WavtoolStepRequest {
        output_file: phrase_out.to_string_lossy().into_owned(),
        input_file: n2.to_string_lossy().into_owned(),
        stp_ms: 0.0,
        dur_ms: 200.0,
        envelope: env_tokens(0.0),
        commit: false,
        batch_id: Some(9001),
        expected_steps: Some(3),
        fallback_resampler_args: None,
        force_direct_audio: false,
        request_id: Some(424244),
    };
    engine.process_wavtool_step(req2.clone(), &stats).unwrap();
    engine.process_wavtool_step(req2, &stats).unwrap();

    assert_eq!(onnx.vocoder_calls.load(Ordering::SeqCst), 1);
    let rendered = read_wav(&phrase_out).unwrap();
    // 200ms + 100ms (silence) + 200ms = 500ms -> 22050 samples
    assert_eq!(rendered.samples.len(), 22050);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn mixed_melos_and_external_engine_phrase_evicts_stale_sidecars_and_crossfades_cleanly() {
    let tmp = std::env::temp_dir().join(format!("hifi_phrase_mix_{}", Uuid::new_v4().simple()));
    fs::create_dir_all(&tmp).unwrap();
    let in_wav = tmp.join("src.wav");
    generate_sine_wav(&in_wav, 0.5);

    let onnx = Arc::new(CountingMockOnnx::new());
    let engine = RealResampleEngine::new(ServerConfig::default(), onnx.clone()).unwrap();
    let stats = StatsCollector::default();

    let n0 = tmp.join("shared-0.wav");
    let n1 = tmp.join("shared-1.wav");
    let n2 = tmp.join("shared-2.wav");

    // Prepare all 3 notes with Melos first (so `n1` has BOTH L1 NotePrepCache + `.melos` sidecar!)
    engine
        .prepare_phrase_note(&make_resampler_args(&in_wav, &n0, "C4", "250"), &stats)
        .unwrap();
    engine
        .prepare_phrase_note(&make_resampler_args(&in_wav, &n1, "D4", "250"), &stats)
        .unwrap();
    engine
        .prepare_phrase_note(&make_resampler_args(&in_wav, &n2, "E4", "250"), &stats)
        .unwrap();
    assert!(note_sidecar_path(&n1).exists());

    // Now simulate an external resampler (e.g. moresampler) overwriting `n1` with a constant +0.35 DC signal,
    // WITHOUT sleeping (same filesystem mtime tick hazard!) while `force_direct_audio: true` is passed from temp.bat!
    write_wav(
        &n1,
        &AudioBuffer::new(vec![0.35_f32; 11_025], DEFAULT_SAMPLE_RATE, 1),
    )
    .unwrap();

    let phrase_out = tmp.join("cat-mixed.wav");
    for (idx, (path, ovr, force_ext)) in [(&n0, 0.0, false), (&n1, 25.0, true), (&n2, 25.0, false)]
        .into_iter()
        .enumerate()
    {
        engine
            .process_wavtool_step(
                WavtoolStepRequest {
                    output_file: phrase_out.to_string_lossy().into_owned(),
                    input_file: path.to_string_lossy().into_owned(),
                    stp_ms: 0.0,
                    dur_ms: 200.0,
                    envelope: env_tokens(ovr),
                    commit: false,
                    batch_id: Some(7700),
                    expected_steps: Some(3),
                    fallback_resampler_args: None,
                    force_direct_audio: force_ext,
                    request_id: Some(8800 + idx as u64),
                },
                &stats,
            )
            .unwrap();
    }

    // Both Melos notes (0 and 2) vocoded together in ONE GPU call; stale `.melos` for `n1` evicted!
    assert_eq!(onnx.vocoder_calls.load(Ordering::SeqCst), 1);
    assert!(!note_sidecar_path(&n1).exists());

    // 200 + 200 + 200 - 25 - 25 = 550 ms -> 24,255 samples
    let rendered = read_wav(&phrase_out).unwrap();
    assert_eq!(rendered.samples.len(), 24_255);

    // Center of external note `n1` is around 275 ms (~sample 12,127), strictly outside Melos spans
    // ([0..200ms] and [350..550ms]), so it must hold the exact +0.35 DC signal from the external engine!
    for &s in &rendered.samples[11_000..13_000] {
        assert!(
            (s - 0.35).abs() < 2e-3,
            "external DirectAudio center region corrupted by Melos vocoder bleed or stale cache: sample={s}"
        );
    }

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn regression_serverless_standalone_prefix_hands_over_to_hifiserver_and_mixed_antiphase_locks() {
    use hifi_core::wavtool::{execute_standalone_wavtool_step, WavtoolEnvelope};
    use std::f64::consts::PI;

    let tmp =
        std::env::temp_dir().join(format!("hifi_phrase_handover_{}", Uuid::new_v4().simple()));
    fs::create_dir_all(&tmp).unwrap();
    let in_wav = tmp.join("src.wav");
    generate_sine_wav(&in_wav, 0.5);

    // 1) Simulate UnixWavtool mixed phrase where Step 0 (external WAV, 200ms, p3=40ms) runs via
    // standalone `melos-wavtool` BEFORE `hifiserver` boots, and Step 1 (Melos note, 200ms, ovr=40ms)
    // routes to `hifiserver` `/phrase/wavtool`. `hifiserver` MUST adopt Step 0's 200ms prefix!
    let ext_n0 = tmp.join("ext-prefix.wav");
    write_wav(
        &ext_n0,
        &AudioBuffer::new(vec![0.42_f32; 11_025], DEFAULT_SAMPLE_RATE, 1),
    )
    .unwrap();
    let phrase_out = tmp.join("unix-handover.wav");
    let e0 = WavtoolEnvelope {
        p1_ms: 0.0,
        p2_ms: 5.0,
        p3_ms: 40.0,
        v1: 0.0,
        v2: 100.0,
        v3: 100.0,
        v4: 0.0,
        ovr_ms: 0.0,
        p4_ms: 0.0,
        p5_v5: None,
    };
    execute_standalone_wavtool_step(
        &phrase_out,
        &ext_n0.to_string_lossy(),
        0.0,
        200.0,
        &e0,
        Some(DEFAULT_SAMPLE_RATE),
        None,
    )
    .unwrap();
    assert!(hifi_core::wavtool::has_active_standalone_cursor(
        &phrase_out
    ));

    let onnx = Arc::new(CountingMockOnnx::new());
    let engine = RealResampleEngine::new(ServerConfig::default(), onnx.clone()).unwrap();
    let stats = StatsCollector::default();
    let mel_n1 = tmp.join("mel-step1.wav");
    engine
        .prepare_phrase_note(&make_resampler_args(&in_wav, &mel_n1, "C4", "250"), &stats)
        .unwrap();
    engine
        .process_wavtool_step(
            WavtoolStepRequest {
                output_file: phrase_out.to_string_lossy().into_owned(),
                input_file: mel_n1.to_string_lossy().into_owned(),
                stp_ms: 0.0,
                dur_ms: 200.0,
                envelope: vec![
                    "0".into(),
                    "40".into(),
                    "35".into(),
                    "0".into(),
                    "100".into(),
                    "100".into(),
                    "0".into(),
                    "40".into(),
                ],
                commit: false,
                batch_id: None,
                expected_steps: None,
                fallback_resampler_args: None,
                force_direct_audio: false,
                request_id: Some(99001),
            },
            &stats,
        )
        .unwrap();

    assert!(!hifi_core::wavtool::has_active_standalone_cursor(
        &phrase_out
    ));
    let handover_wav = read_wav(&phrase_out).unwrap();
    // 200ms adopted prefix + 200ms Melos note - 40ms overlap = 360ms = 15,876 samples (NOT wiped to 8820!)
    assert_eq!(handover_wav.samples.len(), 15_876);
    // Adopted Step 0 body [30ms..130ms] = [1323..5733] must still hold ~0.42!
    for &s in &handover_wav.samples[1323..5733] {
        assert!(
            (s - 0.42).abs() < 2e-3,
            "adopted standalone prefix lost during hifiserver handover: {s}"
        );
    }

    // 2) Verify `hifiserver` DirectAudio mixer applies P0-1 voicing-gated phase lock on 180° anti-phase vowels!
    let sr = DEFAULT_SAMPLE_RATE;
    let f0 = 200.0_f64;
    let n_samp = 13_230usize;
    let d1: Vec<f32> = (0..n_samp)
        .map(|i| 0.5 * (2.0 * PI * f0 * (i as f64) / (sr as f64)).sin() as f32)
        .collect();
    let d2_inv: Vec<f32> = (0..n_samp)
        .map(|i| -0.5 * (2.0 * PI * f0 * (i as f64) / (sr as f64)).sin() as f32)
        .collect();
    let p_d1 = tmp.join("da1.wav");
    let p_d2 = tmp.join("da2_inv.wav");
    write_wav(&p_d1, &AudioBuffer::new(d1, sr, 1)).unwrap();
    write_wav(&p_d2, &AudioBuffer::new(d2_inv, sr, 1)).unwrap();

    let batch_da_out = tmp.join("server_da_phaselock.wav");
    engine
        .render_phrase_batch(
            PhraseBatchRequest {
                output_file: batch_da_out.to_string_lossy().into_owned(),
                notes: vec![
                    PhraseBatchNoteSpec {
                        resampler_args: None,
                        wav_file: Some(p_d1.to_string_lossy().into_owned()),
                        is_silence: false,
                        stp_ms: 0.0,
                        dur_ms: 230.0,
                        envelope: vec![
                            "0".into(),
                            "5".into(),
                            "60".into(),
                            "0".into(),
                            "100".into(),
                            "100".into(),
                            "0".into(),
                            "0".into(),
                        ],
                    },
                    PhraseBatchNoteSpec {
                        resampler_args: None,
                        wav_file: Some(p_d2.to_string_lossy().into_owned()),
                        is_silence: false,
                        stp_ms: 0.0,
                        dur_ms: 230.0,
                        envelope: vec![
                            "0".into(),
                            "60".into(),
                            "5".into(),
                            "0".into(),
                            "100".into(),
                            "100".into(),
                            "0".into(),
                            "60".into(),
                        ],
                    },
                ],
            },
            &stats,
        )
        .unwrap();
    let da_rendered = read_wav(&batch_da_out).unwrap();
    assert_eq!(da_rendered.samples.len(), 17_640);
    let mid_sub = &da_rendered.samples[8467..9172];
    let mid_rms = (mid_sub
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        / (mid_sub.len() as f64))
        .sqrt();
    assert!(
        mid_rms > 0.31 && mid_rms < 0.39,
        "hifiserver DirectAudio mixer failed to phase-lock anti-phase overlap: mid_rms={mid_rms}"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn phrase_decouples_per_note_volume_lufs_and_local_lookahead_limiter_without_sibling_ducking() {
    let tmp = std::env::temp_dir().join(format!("melos_acoustic_p0_{}", Uuid::new_v4().simple()));
    fs::create_dir_all(&tmp).unwrap();
    let in_wav = tmp.join("src.wav");
    generate_sine_wav(&in_wav, 0.5);

    let onnx = Arc::new(CountingMockOnnx::new());
    let cfg = ServerConfig {
        peak_limit: 0.9,
        ..ServerConfig::default()
    };
    let engine = RealResampleEngine::new(cfg, onnx).unwrap();
    let stats = StatsCollector::default();

    // Note 0: loud volume=450 (0.25 * 4.5 = 1.125 > 0.9 peak_limit before lookahead limiting), P0
    // Note 1: normal volume=100, P0
    // Note 2: quiet volume=25 (-12 dB relative to Note 1), P0
    let mut args0 = make_resampler_args(&in_wav, &tmp.join("n0.wav"), "C4", "350");
    args0[9] = "450".into();
    args0[4] = "P0".into();

    let mut args1 = make_resampler_args(&in_wav, &tmp.join("n1.wav"), "E4", "350");
    args1[9] = "100".into();
    args1[4] = "P0HG50".into();

    let mut args2 = make_resampler_args(&in_wav, &tmp.join("n2.wav"), "G4", "350");
    args2[9] = "25".into();
    args2[4] = "P0".into();

    // Baseline phrase without the loud Note 0, to prove Note 0's peak limiting does NOT duck Note 2!
    let out_full = tmp.join("phrase_full.wav");
    engine
        .render_phrase_batch(
            PhraseBatchRequest {
                output_file: out_full.to_string_lossy().into_owned(),
                notes: vec![
                    PhraseBatchNoteSpec {
                        resampler_args: Some(args0),
                        wav_file: None,
                        is_silence: false,
                        stp_ms: 0.0,
                        dur_ms: 300.0,
                        envelope: env_tokens(0.0),
                    },
                    PhraseBatchNoteSpec {
                        resampler_args: Some(args1.clone()),
                        wav_file: None,
                        is_silence: false,
                        stp_ms: 0.0,
                        dur_ms: 300.0,
                        envelope: env_tokens(40.0),
                    },
                    PhraseBatchNoteSpec {
                        resampler_args: Some(args2.clone()),
                        wav_file: None,
                        is_silence: false,
                        stp_ms: 0.0,
                        dur_ms: 300.0,
                        envelope: env_tokens(40.0),
                    },
                ],
            },
            &stats,
        )
        .unwrap();

    let out_no_spike = tmp.join("phrase_no_spike.wav");
    engine
        .render_phrase_batch(
            PhraseBatchRequest {
                output_file: out_no_spike.to_string_lossy().into_owned(),
                notes: vec![
                    PhraseBatchNoteSpec {
                        resampler_args: Some({
                            let mut a = args1;
                            a[4] = "P0".into();
                            a
                        }),
                        wav_file: None,
                        is_silence: false,
                        stp_ms: 0.0,
                        dur_ms: 300.0,
                        envelope: env_tokens(0.0),
                    },
                    PhraseBatchNoteSpec {
                        resampler_args: Some(args2),
                        wav_file: None,
                        is_silence: false,
                        stp_ms: 0.0,
                        dur_ms: 300.0,
                        envelope: env_tokens(40.0),
                    },
                ],
            },
            &stats,
        )
        .unwrap();

    let wav_full = read_wav(&out_full).unwrap();
    let wav_ref = read_wav(&out_no_spike).unwrap();
    let max_peak = wav_full
        .samples
        .iter()
        .map(|s| s.abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_peak <= 0.901,
        "lookahead peak limiter exceeded 0.9 ceiling: {max_peak}"
    );

    // Compare Note 1 (vol=100) vs Note 2 (vol=25) in wav_ref: RMS ratio must be ~4.0 (+12.04 dB)
    let rms_slice = |s: &[f32]| -> f64 {
        (s.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / (s.len() as f64)).sqrt()
    };
    let n1_rms = rms_slice(&wav_ref.samples[2205..8820]); // 50..200 ms
    let n2_rms = rms_slice(&wav_ref.samples[14112..20727]); // 320..470 ms
    let ratio = n1_rms / n2_rms.max(1e-9);
    assert!(
        (ratio - 4.0).abs() < 0.15,
        "expected 4.0x linear volume ratio (100 vs 25), got {ratio} (n1={n1_rms}, n2={n2_rms})"
    );

    // Note 2 inside `wav_full` (580..730 ms = 25578..32193) must NOT be globally ducked by Note 0!
    let n2_full_rms = rms_slice(&wav_full.samples[25578..32193]);
    assert!(
        (n2_full_rms - n2_rms).abs() / n2_rms < 0.03,
        "isolated loud note 0 globally ducked note 2! n2_full_rms={n2_full_rms} vs n2_rms={n2_rms}"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn step0_phrase_prefetch_accelerates_exact_matches_and_falls_back_on_arg_mismatch() {
    let tmp = std::env::temp_dir().join(format!("melos_prefetch_{}", Uuid::new_v4().simple()));
    fs::create_dir_all(&tmp).unwrap();
    let in_wav = tmp.join("src.wav");
    generate_sine_wav(&in_wav, 0.5);

    let onnx = Arc::new(CountingMockOnnx::new());
    let engine: Arc<dyn ResampleEngine> =
        Arc::new(RealResampleEngine::new(ServerConfig::default(), onnx.clone()).unwrap());
    let state = AppState::new(2, engine.clone());
    state.set_ready(true);
    let app = build_router(state);

    let n0 = tmp.join("pf-0.wav");
    let n1 = tmp.join("pf-1.wav");
    let n2 = tmp.join("pf-2.wav");
    let args0 = make_resampler_args(&in_wav, &n0, "C4", "250");
    let args1 = make_resampler_args(&in_wav, &n1, "E4", "250");
    let args2_prefetched = make_resampler_args(&in_wav, &n2, "G4", "250");

    let req = PhrasePrefetchRequest {
        current_args: args0,
        upcoming_args: vec![args1.clone(), args2_prefetched],
    };
    let resp = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/phrase/prefetch")
                .header("Content-Type", "application/json")
                .body(Body::from(serde_json::to_string(&req).unwrap()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(note_sidecar_path(&n0).exists());

    // Wait briefly for background prefetch of n1 & n2
    tokio::time::sleep(std::time::Duration::from_millis(80)).await;
    // Prefetch MUST NOT touch disk prematurely
    assert!(!n1.exists());
    assert!(!note_sidecar_path(&n1).exists());

    // Exact arg match on n1 consumes L1 prefetched PreparedNote and writes stub + sidecar
    let stats = StatsCollector::default();
    engine.prepare_phrase_note(&args1, &stats).unwrap();
    assert!(note_sidecar_path(&n1).exists());
    assert_eq!(read_wav(&n1).unwrap().samples.len(), 64);

    // Mismatched arg on n2 (A4 instead of G4) cleanly discards stale prefetch and synthesizes A4!
    let args2_actual = make_resampler_args(&in_wav, &n2, "A4", "250");
    engine.prepare_phrase_note(&args2_actual, &stats).unwrap();
    let loaded_n2 = hifi_server::phrase_mgr::load_note_sidecar(&note_sidecar_path(&n2))
        .unwrap()
        .unwrap();
    assert!(
        (loaded_n2.pitch_render[0] - 69.0).abs() < 1e-6,
        "expected A4 (69.0) after arg mismatch fallback, got {}",
        loaded_n2.pitch_render[0]
    );

    let _ = fs::remove_dir_all(&tmp);
}

struct NeuralCountingMockOnnx {
    hnsep_calls: AtomicUsize,
    style_calls: AtomicUsize,
    sustain_calls: AtomicUsize,
    vocoder_calls: AtomicUsize,
}

impl NeuralCountingMockOnnx {
    fn new() -> Self {
        Self {
            hnsep_calls: AtomicUsize::new(0),
            style_calls: AtomicUsize::new(0),
            sustain_calls: AtomicUsize::new(0),
            vocoder_calls: AtomicUsize::new(0),
        }
    }
}

impl OnnxRunner for NeuralCountingMockOnnx {
    fn hnsep_uses_gpu(&self) -> bool {
        false
    }

    fn vocoder_uses_gpu(&self) -> bool {
        false
    }

    fn has_sustain_coart(&self) -> bool {
        true
    }

    fn has_style_adapter(&self) -> bool {
        true
    }

    fn run_hnsep_mask(&self, stft_tensor: &Array4<f32>) -> Result<Array4<f32>, ResampleError> {
        self.hnsep_calls.fetch_add(1, Ordering::SeqCst);
        let (_, _, f, t) = stft_tensor.dim();
        Ok(Array4::<f32>::from_elem((1, 2, f, t), 0.5))
    }

    fn run_style_adapter(
        &self,
        mel_in: ArrayView2<f32>,
        _f0_hz: &[f32],
        style_ctrl: ArrayView2<f32>,
    ) -> Result<(Array2<f32>, Array2<f32>), ResampleError> {
        self.style_calls.fetch_add(1, Ordering::SeqCst);
        let frames = mel_in.ncols();
        let mut mel_out = mel_in.to_owned();
        for t in 0..frames {
            let ht = style_ctrl[[0, t]];
            for m in 0..mel_out.nrows() {
                mel_out[[m, t]] += 0.15 * ht;
            }
        }
        let mut gr = Array2::<f32>::zeros((3, frames));
        for t in 0..frames {
            let hg = style_ctrl[[4, t]].clamp(0.0, 1.0);
            gr[[0, t]] = 0.6 * hg;
            gr[[1, t]] = 0.3 * hg;
            gr[[2, t]] = 0.7 * hg;
        }
        Ok((mel_out, gr))
    }

    fn run_sustain_coart(
        &self,
        mel_coarse: ArrayView2<f32>,
        _f0_hz: &[f32],
        edit_mask: &[f32],
        _anchor_mask: &[f32],
    ) -> Result<Array2<f32>, ResampleError> {
        assert!(
            edit_mask.iter().any(|&m| m > 0.5),
            "SustainCoart must only be invoked when edit_mask has active frames"
        );
        self.sustain_calls.fetch_add(1, Ordering::SeqCst);
        Ok(mel_coarse.to_owned())
    }

    fn run_vocoder(&self, _mel: ArrayView2<f32>, f0: &[f32]) -> Result<Vec<f32>, ResampleError> {
        self.vocoder_calls.fetch_add(1, Ordering::SeqCst);
        let hop = 512usize;
        let total = f0.len().max(1) * hop;
        let out: Vec<f32> = (0..total)
            .map(|i| 0.25 * (2.0 * PI * 330.0 * (i as f32) / 44100.0).sin())
            .collect();
        Ok(out)
    }
}

#[test]
fn v03_neural_style_and_sustain_coart_collapse_base_cache_and_run_single_phrase_pass() {
    let tmp = std::env::temp_dir().join(format!("melos_v03_neural_test_{}", Uuid::new_v4()));
    fs::create_dir_all(&tmp).unwrap();
    let in_wav = tmp.join("sample_a.wav");
    generate_sine_wav(&in_wav, 0.45);

    let onnx = Arc::new(NeuralCountingMockOnnx::new());
    let cfg = ServerConfig::default();
    let engine = RealResampleEngine::new(cfg, Arc::clone(&onnx) as Arc<dyn OnnxRunner>).unwrap();
    let stats = StatsCollector::default();

    let out_phrase = tmp.join("phrase_v03.wav");
    let mut args1 = make_resampler_args(&in_wav, &tmp.join("n1.wav"), "C4", "1400");
    args1[4] = "Ht60Ho35Hr45HG70P80".to_string();
    let mut args2 = make_resampler_args(&in_wav, &tmp.join("n2.wav"), "E4", "500");
    args2[4] = "Ht-45Ho-30Hr-40P80".to_string();

    let batch_req = PhraseBatchRequest {
        output_file: out_phrase.to_string_lossy().to_string(),
        notes: vec![
            PhraseBatchNoteSpec {
                is_silence: false,
                resampler_args: Some(args1),
                wav_file: None,
                stp_ms: 0.0,
                dur_ms: 1350.0,
                envelope: env_tokens(0.0),
            },
            PhraseBatchNoteSpec {
                is_silence: false,
                resampler_args: Some(args2),
                wav_file: None,
                stp_ms: 0.0,
                dur_ms: 480.0,
                envelope: env_tokens(60.0),
            },
        ],
    };

    engine.render_phrase_batch(batch_req, &stats).unwrap();

    assert_eq!(onnx.hnsep_calls.load(Ordering::SeqCst), 0);
    let cache_bins: Vec<_> = fs::read_dir(&tmp)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".melos.bin"))
        .collect();
    assert_eq!(
        cache_bins.len(),
        1,
        "Expected single collapsed base .melos.bin cache, found: {:?}",
        cache_bins.iter().map(|e| e.file_name()).collect::<Vec<_>>()
    );

    assert_eq!(onnx.style_calls.load(Ordering::SeqCst), 1);
    assert_eq!(onnx.sustain_calls.load(Ordering::SeqCst), 1);
    assert_eq!(onnx.vocoder_calls.load(Ordering::SeqCst), 1);

    let rendered = read_wav(&out_phrase).unwrap();
    assert!(rendered.samples.len() > 44_100);
    assert!(rendered.samples.iter().any(|&s| s.abs() > 0.02));

    let _ = fs::remove_dir_all(&tmp);
}

struct StyleCaptureMockOnnx {
    captured_style: std::sync::Mutex<Vec<Array2<f32>>>,
}

impl StyleCaptureMockOnnx {
    fn new() -> Self {
        Self {
            captured_style: std::sync::Mutex::new(Vec::new()),
        }
    }

    fn take_last_style(&self) -> Array2<f32> {
        self.captured_style
            .lock()
            .unwrap()
            .pop()
            .expect("Expected StyleAdapterSession call")
    }
}

impl OnnxRunner for StyleCaptureMockOnnx {
    fn hnsep_uses_gpu(&self) -> bool {
        false
    }

    fn vocoder_uses_gpu(&self) -> bool {
        false
    }

    fn has_style_adapter(&self) -> bool {
        true
    }

    fn run_hnsep_mask(&self, stft_tensor: &Array4<f32>) -> Result<Array4<f32>, ResampleError> {
        let (_, _, f, t) = stft_tensor.dim();
        Ok(Array4::<f32>::from_elem((1, 2, f, t), 0.5))
    }

    fn run_style_adapter(
        &self,
        mel_in: ArrayView2<f32>,
        _f0_hz: &[f32],
        style_ctrl: ArrayView2<f32>,
    ) -> Result<(Array2<f32>, Array2<f32>), ResampleError> {
        self.captured_style
            .lock()
            .unwrap()
            .push(style_ctrl.to_owned());
        let frames = mel_in.ncols();
        let mut mel_out = mel_in.to_owned();
        for t in 0..frames {
            let delta =
                0.12 * style_ctrl[[0, t]] + 0.08 * style_ctrl[[2, t]] - 0.06 * style_ctrl[[3, t]];
            for m in 0..mel_out.nrows() {
                mel_out[[m, t]] += delta;
            }
        }
        Ok((mel_out, Array2::<f32>::zeros((3, frames))))
    }

    fn run_vocoder(&self, mel: ArrayView2<f32>, f0: &[f32]) -> Result<Vec<f32>, ResampleError> {
        let hop = 512usize;
        let total = f0.len().max(1) * hop;
        let out: Vec<f32> = (0..total)
            .map(|i| {
                let col = (i / hop).min(mel.ncols().saturating_sub(1));
                let amp = (mel[[0, col]] * 0.05).exp().clamp(0.05, 0.5);
                amp * (2.0 * PI * 330.0 * (i as f32) / 44100.0).sin()
            })
            .collect();
        Ok(out)
    }
}

#[test]
fn dynamic_expr_hd_zero_point_single_note_phrase_pchip_and_melos_yaml_manifest() {
    // 1. Validate rust/melos.yaml parses cleanly and declares Hd (-100..=100, default 0)
    let manifest_path =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../melos.yaml");
    let yaml_raw = fs::read_to_string(&manifest_path).expect("rust/melos.yaml readable");
    let yaml_doc: serde_yaml::Value =
        serde_yaml::from_str(&yaml_raw).expect("rust/melos.yaml must be valid YAML");
    let hd_entry = &yaml_doc["expressions"]["Hd"];
    assert_eq!(hd_entry["flag"].as_str(), Some("Hd"));
    assert_eq!(hd_entry["min"].as_i64(), Some(-100));
    assert_eq!(hd_entry["max"].as_i64(), Some(100));
    assert_eq!(hd_entry["default_value"].as_i64(), Some(0));
    assert_eq!(hd_entry["is_flag"].as_bool(), Some(true));
    assert_eq!(hd_entry["skip_output_if_default"].as_bool(), Some(true));

    let tmp = std::env::temp_dir().join(format!("melos_dyn_expr_e2e_{}", Uuid::new_v4()));
    fs::create_dir_all(&tmp).unwrap();
    let in_wav = tmp.join("vowel_a.wav");
    generate_sine_wav(&in_wav, 0.60);

    let onnx = Arc::new(StyleCaptureMockOnnx::new());
    let engine = RealResampleEngine::new(
        ServerConfig::default(),
        Arc::clone(&onnx) as Arc<dyn OnnxRunner>,
    )
    .unwrap();
    let stats = StatsCollector::default();

    // 2. Single-note Hd=0 bit-exact identity vs omitted Hd, and Hd=85 frame-rate activation (even at Ht0)
    let single_no_hd = tmp.join("single_no_hd.wav");
    let mut args_no_hd = make_resampler_args(&in_wav, &single_no_hd, "D4", "350");
    args_no_hd[4] = "Ht35P0".to_string();
    engine.resample(&args_no_hd, &stats).unwrap();
    let ctrl_no_hd = onnx.take_last_style();

    let single_hd0 = tmp.join("single_hd0.wav");
    let mut args_hd0 = make_resampler_args(&in_wav, &single_hd0, "D4", "350");
    args_hd0[4] = "Ht35Hd0P0".to_string();
    engine.resample(&args_hd0, &stats).unwrap();
    let ctrl_hd0 = onnx.take_last_style();

    assert_eq!(ctrl_no_hd.dim(), ctrl_hd0.dim());
    for (a, b) in ctrl_no_hd.iter().zip(ctrl_hd0.iter()) {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "Single-note Hd=0 must be bit-identical"
        );
    }
    assert_eq!(
        fs::read(&single_no_hd).unwrap(),
        fs::read(&single_hd0).unwrap()
    );

    let single_hd85 = tmp.join("single_hd85.wav");
    let mut args_hd85 = make_resampler_args(&in_wav, &single_hd85, "G4", "350");
    args_hd85[4] = "Hd85P0".to_string();
    engine.resample(&args_hd85, &stats).unwrap();
    let ctrl_hd85 = onnx.take_last_style();
    let min_ht = ctrl_hd85
        .row(0)
        .iter()
        .copied()
        .fold(f32::INFINITY, f32::min);
    let max_ht = ctrl_hd85
        .row(0)
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(
        max_ht - min_ht > 0.12,
        "Single-note Hd85 must produce time-varying Ht(t) curve, got range [{min_ht}, {max_ht}]"
    );
    assert!(ctrl_hd85.row(3).iter().any(|&hb| hb > 0.05));
    assert!(ctrl_hd85.row(3).iter().any(|&hb| hb < -0.05));

    // 3. Multi-note /phrase/prepare + /phrase/wavtool sidecar round-trip with same-source PCHIP slur
    let n1 = tmp.join("slur1.wav");
    let n2 = tmp.join("slur2.wav");
    let n3 = tmp.join("slur3.wav");
    let mut p_args1 = make_resampler_args(&in_wav, &n1, "C4", "300");
    p_args1[4] = "Ht0HG0P0".to_string();
    let mut p_args2 = make_resampler_args(&in_wav, &n2, "D4", "300");
    p_args2[4] = "Ht40HG25P0".to_string();
    let mut p_args3 = make_resampler_args(&in_wav, &n3, "E4", "300");
    p_args3[4] = "Ht80HG60P0".to_string();

    engine.prepare_phrase_note(&p_args1, &stats).unwrap();
    engine.prepare_phrase_note(&p_args2, &stats).unwrap();
    engine.prepare_phrase_note(&p_args3, &stats).unwrap();

    // Evict L1 RAM cache to force disk .melos sidecar deserialization of `source_id` & `hd`!
    engine.note_prep_cache.lock().unwrap().remove(&n1);
    engine.note_prep_cache.lock().unwrap().remove(&n2);
    engine.note_prep_cache.lock().unwrap().remove(&n3);

    let out_slur = tmp.join("slur_phrase.wav");
    for (idx, (nw, ovr, commit)) in [(&n1, 0.0, false), (&n2, 50.0, false), (&n3, 50.0, true)]
        .into_iter()
        .enumerate()
    {
        engine
            .process_wavtool_step(
                WavtoolStepRequest {
                    output_file: out_slur.to_string_lossy().to_string(),
                    input_file: nw.to_string_lossy().to_string(),
                    stp_ms: 0.0,
                    dur_ms: 280.0,
                    envelope: env_tokens(ovr),
                    commit,
                    batch_id: Some(42),
                    expected_steps: Some(3),
                    fallback_resampler_args: None,
                    force_direct_audio: false,
                    request_id: Some(100 + idx as u64),
                },
                &stats,
            )
            .unwrap();
    }
    engine.flush_background_tasks();

    let slur_ctrl = onnx.take_last_style();
    let cols = slur_ctrl.ncols();
    let mut prev_ht = slur_ctrl[[0, 0]];
    let mut prev_hg = slur_ctrl[[4, 0]];
    for t in 0..cols {
        let ht = slur_ctrl[[0, t]];
        let hg = slur_ctrl[[4, t]];
        assert!((0.0..=0.8 + 1e-6).contains(&ht), "Slur Ht overshot: {ht}");
        assert!((0.0..=0.6 + 1e-6).contains(&hg), "Slur HG overshot: {hg}");
        assert!(ht + 1e-6 >= prev_ht, "Slur Ht non-monotonic at col={t}");
        assert!(hg + 1e-6 >= prev_hg, "Slur HG non-monotonic at col={t}");
        prev_ht = ht;
        prev_hg = hg;
    }

    let _ = fs::remove_dir_all(&tmp);
}
