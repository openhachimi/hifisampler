use hifi_core::audio::{write_wav, AudioBuffer, DEFAULT_SAMPLE_RATE};
use hifi_core::utau::parse_flags;
use hifi_server::beacon::write_locator_beacon_to;
use hifi_server::config::ServerConfig;
use hifi_server::pipeline::RealResampleEngine;
use hifi_server::resampler::{build_feature_cache_path, OnnxRunner, ResampleEngine, ResampleError};
use hifi_server::routes::{
    build_router, is_process_alive, run_idle_watchdog, run_parent_pid_watcher, AppState,
};
use hifi_server::stats::StatsCollector;
use ndarray::{Array4, ArrayView2};
use std::f32::consts::PI;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use uuid::Uuid;

struct FakeOnnxRunner {
    hnsep_calls: AtomicUsize,
    vocoder_calls: AtomicUsize,
}

impl FakeOnnxRunner {
    fn new() -> Self {
        Self {
            hnsep_calls: AtomicUsize::new(0),
            vocoder_calls: AtomicUsize::new(0),
        }
    }
}

impl OnnxRunner for FakeOnnxRunner {
    fn hnsep_uses_gpu(&self) -> bool {
        false
    }

    fn vocoder_uses_gpu(&self) -> bool {
        false
    }

    fn run_hnsep_mask(&self, stft_tensor: &Array4<f32>) -> Result<Array4<f32>, ResampleError> {
        self.hnsep_calls.fetch_add(1, Ordering::SeqCst);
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

fn generate_sine_wav(path: &std::path::Path, dur_sec: f32) {
    let n = (DEFAULT_SAMPLE_RATE as f32 * dur_sec) as usize;
    let samples: Vec<f32> = (0..n)
        .map(|i| 0.4 * (2.0 * PI * 440.0 * i as f32 / DEFAULT_SAMPLE_RATE as f32).sin())
        .collect();
    write_wav(path, &AudioBuffer::new(samples, DEFAULT_SAMPLE_RATE, 1)).unwrap();
}

#[test]
fn real_dsp_pipeline_caches_hnsep_tension_fry_growl_lufs_and_nul() {
    let tmp = std::env::temp_dir().join(format!("hifi_real_pipe_{}", Uuid::new_v4().simple()));
    std::fs::create_dir_all(&tmp).unwrap();
    let in_wav = tmp.join("note.wav");
    generate_sine_wav(&in_wav, 0.35);
    let out_wav = tmp.join("out.wav");

    let onnx = Arc::new(FakeOnnxRunner::new());
    let engine = RealResampleEngine::new(ServerConfig::default(), onnx.clone()).unwrap();
    let stats = StatsCollector::default();

    // 1. Null preview warms .hifi.bin cache without calling vocoder or recording stats
    engine
        .resample(
            &[
                in_wav.to_string_lossy().into_owned(),
                "nul".to_string(),
                "A4".to_string(),
                "100".to_string(),
            ],
            &stats,
        )
        .unwrap();
    let default_cache = build_feature_cache_path(&in_wav, &parse_flags(""));
    assert!(default_cache.exists());
    assert_eq!(onnx.vocoder_calls.load(Ordering::SeqCst), 0);
    assert_eq!(stats.snapshot(0, true, None).total_requests, 0);

    // 2. Real render hits warmed .hifi.bin cache and runs vocoder + records stats
    engine
        .resample(
            &[
                in_wav.to_string_lossy().into_owned(),
                out_wav.to_string_lossy().into_owned(),
                "A4".to_string(),
                "100".to_string(),
                "P86A30".to_string(),
                "0".to_string(),
                "250".to_string(),
            ],
            &stats,
        )
        .unwrap();
    assert!(out_wav.exists());
    assert_eq!(onnx.vocoder_calls.load(Ordering::SeqCst), 1);
    let snap = stats.snapshot(0, true, None);
    assert_eq!(snap.total_requests, 1);
    assert_eq!(snap.cache_hits, 1);

    // 3. Ht50Ho40Hr-30HG30 exercises HNSEP + tension + Klatt + growl + v3 cache tag
    let out_fx = tmp.join("out_fx.wav");
    engine
        .resample(
            &[
                in_wav.to_string_lossy().into_owned(),
                out_fx.to_string_lossy().into_owned(),
                "C4".to_string(),
                "100".to_string(),
                "Ht50Ho40Hr-30HG30".to_string(),
                "0".to_string(),
                "250".to_string(),
            ],
            &stats,
        )
        .unwrap();
    assert!(out_fx.exists());
    assert_eq!(onnx.hnsep_calls.load(Ordering::SeqCst), 1);
    let v3_cache = build_feature_cache_path(&in_wav, &parse_flags("Ht50Ho40Hr-30HG30"));
    assert!(v3_cache.exists());

    // 4. Deep scoop triggers vocal fry path and reuses _hnsep cache when Hb120Hv80 runs
    let out_fry = tmp.join("out_fry.wav");
    engine
        .resample(
            &[
                in_wav.to_string_lossy().into_owned(),
                out_fry.to_string_lossy().into_owned(),
                "A3".to_string(),
                "100".to_string(),
                "Hb120Hv80".to_string(),
                "0".to_string(),
                "300".to_string(),
                "0".to_string(),
                "0".to_string(),
                "100".to_string(),
                "0".to_string(),
                "!120".to_string(),
                "AA#5//".to_string(),
            ],
            &stats,
        )
        .unwrap();
    assert!(out_fry.exists());
    assert_eq!(onnx.hnsep_calls.load(Ordering::SeqCst), 1);
    assert_eq!(stats.snapshot(0, true, None).hnsep_cache_hits, 1);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn live_http_loopback_client_server_roundtrip_and_stats_schema() {
    let tmp = std::env::temp_dir().join(format!("hifi_http_e2e_{}", Uuid::new_v4().simple()));
    std::fs::create_dir_all(&tmp).unwrap();
    let in_wav = tmp.join("note.wav");
    generate_sine_wav(&in_wav, 0.25);
    let out_wav = tmp.join("out.wav");

    let onnx = Arc::new(FakeOnnxRunner::new());
    let engine = Arc::new(RealResampleEngine::new(ServerConfig::default(), onnx).unwrap());
    let state = AppState::new(2, engine);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let router = build_router(state.clone());

    let shutdown = state.shutdown_notify.clone();
    let srv_handle = tokio::spawn(async move {
        axum::serve(listener, router)
            .with_graceful_shutdown(async move { shutdown.notified().await })
            .await
            .unwrap();
    });

    let (payload, media) = hifi_client::http::build_request_payload_with_protocol(
        &[
            in_wav.to_string_lossy().into_owned(),
            out_wav.to_string_lossy().into_owned(),
            "C4".into(),
            "100".into(),
        ],
        "json",
    );
    let outcome_503 = tokio::task::spawn_blocking({
        let payload = payload.clone();
        move || hifi_client::launcher::try_optimistic_post(port, &payload, media)
    })
    .await
    .unwrap();
    assert_eq!(
        outcome_503,
        hifi_client::launcher::FastPathOutcome::NeedsEnsureServer
    );

    state.set_ready(true);
    let outcome_ok = tokio::task::spawn_blocking(move || {
        hifi_client::launcher::try_optimistic_post(port, &payload, media)
    })
    .await
    .unwrap();
    assert_eq!(
        outcome_ok,
        hifi_client::launcher::FastPathOutcome::Succeeded
    );
    assert!(out_wav.exists());

    // Missing input -> 404
    let missing_payload = serde_json::json!({
        "args": [tmp.join("missing.wav").to_string_lossy(), out_wav.to_string_lossy(), "C4", "100"]
    })
    .to_string();
    let missing_resp = tokio::task::spawn_blocking(move || {
        hifi_client::http::http_request_loopback(
            port,
            "POST",
            "/",
            Some((&missing_payload, "application/json")),
            Duration::from_secs(1),
            Duration::from_secs(5),
        )
        .unwrap()
    })
    .await
    .unwrap();
    assert_eq!(missing_resp.status, 404);

    let stats_resp = tokio::task::spawn_blocking(move || {
        hifi_client::http::http_request_loopback(
            port,
            "GET",
            "/stats",
            None,
            Duration::from_secs(1),
            Duration::from_secs(2),
        )
        .unwrap()
    })
    .await
    .unwrap();
    assert_eq!(stats_resp.status, 200);
    let json_val: serde_json::Value = serde_json::from_str(&stats_resp.body).unwrap();
    assert_eq!(
        json_val.get("total_requests").and_then(|v| v.as_u64()),
        Some(2)
    );
    assert_eq!(
        json_val.get("success_count").and_then(|v| v.as_u64()),
        Some(1)
    );
    assert_eq!(
        json_val.get("error_count").and_then(|v| v.as_u64()),
        Some(1)
    );

    state.shutdown_notify.notify_waiters();
    srv_handle.await.unwrap();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn idle_watchdog_and_parent_pid_watcher_trigger_shutdown() {
    let onnx = Arc::new(FakeOnnxRunner::new());
    let engine = Arc::new(RealResampleEngine::new(ServerConfig::default(), onnx).unwrap());
    let state = AppState::new(1, engine);
    state.set_ready(true);
    state.touch_activity();

    let watchdog = tokio::spawn(run_idle_watchdog(state.clone(), 1));
    tokio::time::timeout(Duration::from_secs(4), state.shutdown_notify.notified())
        .await
        .expect("idle watchdog should trigger shutdown");
    watchdog.await.unwrap();

    let dir = std::env::temp_dir().join(format!("hifi_beacon_int_{}", Uuid::new_v4().simple()));
    let beacon = dir.join("server.json");
    write_locator_beacon_to(&beacon, &dir, 8572, true).unwrap();
    assert!(beacon.exists());
    let _ = std::fs::remove_dir_all(&dir);

    assert!(is_process_alive(std::process::id()));
    let state2 = AppState::new_initializing();
    let watcher = tokio::spawn(run_parent_pid_watcher(state2.clone(), 999_999_999));
    tokio::time::timeout(Duration::from_secs(4), state2.shutdown_notify.notified())
        .await
        .expect("parent watcher should trigger on nonexistent pid");
    watcher.await.unwrap();
}

#[test]
fn concurrent_workers_overlap_without_outer_gpu_lock() {
    use std::sync::{Condvar, Mutex};

    struct ConcurrentBarrierRunner {
        in_flight: Mutex<usize>,
        cv: Condvar,
        peak_concurrent: AtomicUsize,
    }

    impl OnnxRunner for ConcurrentBarrierRunner {
        fn hnsep_uses_gpu(&self) -> bool {
            true
        }

        fn vocoder_uses_gpu(&self) -> bool {
            true
        }

        fn run_hnsep_mask(&self, stft_tensor: &Array4<f32>) -> Result<Array4<f32>, ResampleError> {
            let (_, _, f, t) = stft_tensor.dim();
            Ok(Array4::<f32>::zeros((1, 2, f, t)))
        }

        fn run_vocoder(
            &self,
            _mel: ArrayView2<f32>,
            f0: &[f32],
        ) -> Result<Vec<f32>, ResampleError> {
            let mut count = self.in_flight.lock().unwrap();
            *count += 1;
            self.peak_concurrent.fetch_max(*count, Ordering::SeqCst);
            if *count < 2 {
                let (guard, timed_out) = self
                    .cv
                    .wait_timeout_while(count, Duration::from_secs(3), |c| *c < 2)
                    .unwrap();
                count = guard;
                assert!(
                    !timed_out.timed_out(),
                    "two workers should enter OnnxRunner concurrently when outer gpu_infer_lock is removed"
                );
            } else {
                self.cv.notify_all();
            }
            drop(count);
            Ok(vec![0.0; f0.len().max(1) * 512])
        }
    }

    let tmp = std::env::temp_dir().join(format!("hifi_conc_{}", Uuid::new_v4().simple()));
    std::fs::create_dir_all(&tmp).unwrap();
    let wav1 = tmp.join("note1.wav");
    let wav2 = tmp.join("note2.wav");
    generate_sine_wav(&wav1, 0.25);
    generate_sine_wav(&wav2, 0.25);
    let out1 = tmp.join("out1.wav");
    let out2 = tmp.join("out2.wav");

    let runner = Arc::new(ConcurrentBarrierRunner {
        in_flight: Mutex::new(0),
        cv: Condvar::new(),
        peak_concurrent: AtomicUsize::new(0),
    });
    let engine =
        Arc::new(RealResampleEngine::new(ServerConfig::default(), runner.clone()).unwrap());
    let stats = Arc::new(StatsCollector::default());

    let e1 = engine.clone();
    let s1 = stats.clone();
    let args1 = vec![
        wav1.to_string_lossy().into_owned(),
        out1.to_string_lossy().into_owned(),
        "C4".to_string(),
        "100".to_string(),
    ];
    let t1 = std::thread::spawn(move || e1.resample(&args1, &s1));

    let e2 = engine.clone();
    let s2 = stats.clone();
    let args2 = vec![
        wav2.to_string_lossy().into_owned(),
        out2.to_string_lossy().into_owned(),
        "D4".to_string(),
        "100".to_string(),
    ];
    let t2 = std::thread::spawn(move || e2.resample(&args2, &s2));

    t1.join().unwrap().unwrap();
    t2.join().unwrap().unwrap();
    assert_eq!(runner.peak_concurrent.load(Ordering::SeqCst), 2);
    assert_eq!(stats.snapshot(0, true, None).success_count, 2);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn three_way_hnsep_protects_transient_from_hb_hv_and_honors_transient_restore_flag() {
    use hifi_onnx::HnsepMaskOutput;
    use ndarray::Array3;
    use std::sync::Mutex;

    struct ThreeWayMockRunner {
        gate_val: f32,
        hnsep_calls: AtomicUsize,
        last_mel: Mutex<Option<ndarray::Array2<f32>>>,
    }

    impl OnnxRunner for ThreeWayMockRunner {
        fn hnsep_uses_gpu(&self) -> bool {
            false
        }
        fn vocoder_uses_gpu(&self) -> bool {
            false
        }
        fn hnsep_is_three_way(&self) -> bool {
            true
        }
        fn run_hnsep_mask(&self, stft_tensor: &Array4<f32>) -> Result<Array4<f32>, ResampleError> {
            self.run_hnsep_three_way_masks(stft_tensor)
                .map(|o| o.mask_harm)
        }
        fn run_hnsep_three_way_masks(
            &self,
            stft_tensor: &Array4<f32>,
        ) -> Result<HnsepMaskOutput, ResampleError> {
            self.hnsep_calls.fetch_add(1, Ordering::SeqCst);
            let (b, _, f, t) = stft_tensor.dim();
            let mut mask_harm = Array4::<f32>::zeros((b, 2, f, t));
            mask_harm.slice_mut(ndarray::s![.., 0, .., ..]).fill(0.5);
            let mut mask_trans = Array4::<f32>::zeros((b, 2, f, t));
            mask_trans.slice_mut(ndarray::s![.., 0, .., ..]).fill(0.3);
            let trans_gate = Array3::<f32>::from_elem((b, 1, t), self.gate_val);
            Ok(HnsepMaskOutput {
                mask_harm,
                mask_trans: Some(mask_trans),
                trans_gate: Some(trans_gate),
                trans_gate_max: self.gate_val,
            })
        }
        fn run_vocoder(&self, mel: ArrayView2<f32>, f0: &[f32]) -> Result<Vec<f32>, ResampleError> {
            *self.last_mel.lock().unwrap() = Some(mel.to_owned());
            Ok(vec![0.05_f32; f0.len().max(1) * 512])
        }
    }

    let tmp = std::env::temp_dir().join(format!("hifi_routea_{}", Uuid::new_v4().simple()));
    std::fs::create_dir_all(&tmp).unwrap();
    let in_wav = tmp.join("plosive.wav");
    generate_sine_wav(&in_wav, 0.30);

    // 1. Active transient gate (0.8 >= 0.08): Hb0Hv0 suppresses harmonic & breath,
    //    but y_trans (0.3 * wave) remains protected -> Mel energy stays well above silence floor!
    let runner_active = Arc::new(ThreeWayMockRunner {
        gate_val: 0.80,
        hnsep_calls: AtomicUsize::new(0),
        last_mel: Mutex::new(None),
    });
    let engine_active =
        RealResampleEngine::new(ServerConfig::default(), runner_active.clone()).unwrap();
    let stats = StatsCollector::default();
    let out_active = tmp.join("out_hb0hv0_active.wav");
    engine_active
        .resample(
            &[
                in_wav.to_string_lossy().into_owned(),
                out_active.to_string_lossy().into_owned(),
                "A4".to_string(),
                "100".to_string(),
                "Hb0Hv1".to_string(),
                "0".to_string(),
                "200".to_string(),
            ],
            &stats,
        )
        .unwrap();
    assert!(out_active.exists());
    assert_eq!(runner_active.hnsep_calls.load(Ordering::SeqCst), 1);
    let mel_active = runner_active.last_mel.lock().unwrap().clone().unwrap();
    let max_mel_active = mel_active.iter().copied().fold(f32::NEG_INFINITY, f32::max);

    // 2. Inactive transient gate (0.02 < 0.08): transient ISTFT skipped, so y_trans is None
    //    and Hb0Hv1 attenuates almost everything -> peak Mel is much lower than active y_trans!
    let in_wav2 = tmp.join("vowel.wav");
    generate_sine_wav(&in_wav2, 0.30);
    let runner_low = Arc::new(ThreeWayMockRunner {
        gate_val: 0.02,
        hnsep_calls: AtomicUsize::new(0),
        last_mel: Mutex::new(None),
    });
    let cfg_no_tr = ServerConfig {
        transient_restore: false,
        ..ServerConfig::default()
    };
    let engine_low = RealResampleEngine::new(cfg_no_tr, runner_low.clone()).unwrap();
    let out_low = tmp.join("out_hb0hv1_low.wav");
    engine_low
        .resample(
            &[
                in_wav2.to_string_lossy().into_owned(),
                out_low.to_string_lossy().into_owned(),
                "A4".to_string(),
                "100".to_string(),
                "Hb0Hv1".to_string(),
                "0".to_string(),
                "200".to_string(),
            ],
            &stats,
        )
        .unwrap();
    let mel_low = runner_low.last_mel.lock().unwrap().clone().unwrap();
    let max_mel_low = mel_low.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    assert!(
        max_mel_active > max_mel_low + 2.0,
        "Protected y_trans under Hb0Hv1 must retain >2 nats more energy than skipped-transient run (active={max_mel_active:.2}, low={max_mel_low:.2})"
    );

    // 3. melos-server.default.yaml loads cleanly with transient_restore = true
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let loaded = hifi_server::config::load_server_config(&root, None).unwrap();
    assert!(loaded.transient_restore);

    let _ = std::fs::remove_dir_all(&tmp);
}
