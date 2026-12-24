use hifi_core::audio::{write_wav, AudioBuffer, DEFAULT_SAMPLE_RATE};
use hifi_core::utau::midi_to_hz;
use hifi_server::config::{load_server_config, ServerConfig};
use hifi_server::phrase_mgr::{PhraseBatchNoteSpec, PhraseBatchRequest};
use hifi_server::pipeline::RealResampleEngine;
use hifi_server::resampler::{OnnxRunner, ResampleEngine, ResampleError};
use hifi_server::stats::StatsCollector;
use hifi_server::vb_profile::{sibilant_cutoff_bin, PitchRegister, MAX_ANCHOR_DELTA_LN};
use ndarray::{Array2, Array4, ArrayView2};
use std::f32::consts::PI;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tempfile::tempdir;

/// Mock ONNX runner that captures the exact Mel spectrogram and F0 vector entering the vocoder.
struct CapturingOnnxRunner {
    captured_mels: Mutex<Vec<Array2<f32>>>,
}

impl CapturingOnnxRunner {
    fn new() -> Self {
        Self {
            captured_mels: Mutex::new(Vec::new()),
        }
    }

    fn take_last_mel(&self) -> Array2<f32> {
        self.captured_mels
            .lock()
            .unwrap()
            .pop()
            .expect("expected vocoder call")
    }
}

impl OnnxRunner for CapturingOnnxRunner {
    fn hnsep_uses_gpu(&self) -> bool {
        false
    }

    fn vocoder_uses_gpu(&self) -> bool {
        false
    }

    fn run_hnsep_mask(&self, stft_tensor: &Array4<f32>) -> Result<Array4<f32>, ResampleError> {
        let (_, _, f, t) = stft_tensor.dim();
        let mut mask = Array4::<f32>::zeros((1, 2, f, t));
        mask.slice_mut(ndarray::s![0, 0, .., ..]).fill(0.85);
        Ok(mask)
    }

    fn run_vocoder(&self, mel: ArrayView2<f32>, f0: &[f32]) -> Result<Vec<f32>, ResampleError> {
        self.captured_mels.lock().unwrap().push(mel.to_owned());
        let hop = 512usize;
        let sr = 44100.0_f32;
        let total = f0.len().max(1) * hop;
        let mut out = Vec::with_capacity(total);
        let mut phase = 0.0_f32;
        for i in 0..total {
            let hz = f0[(i / hop).min(f0.len().saturating_sub(1))];
            phase += 2.0 * PI * hz / sr;
            out.push(0.22 * phase.sin());
        }
        Ok(out)
    }
}

/// Synthesizes a multi-harmonic voiced vowel `.wav` at `f0_hz` whose harmonic rolloff `rolloff_exp`
/// controls the voicebank register's natural spectral brightness (`rolloff_exp = 2.4` -> dark chest,
/// `rolloff_exp = 0.65` -> bright head/ring register), optionally preceded by a high-frequency
/// sibilant onset (`> 5.5 kHz` `/s/` frication).
fn write_synthetic_register_wav(
    path: &Path,
    f0_hz: f32,
    rolloff_exp: f32,
    dur_sec: f32,
    sibilant_lead_sec: f32,
) {
    let sr = DEFAULT_SAMPLE_RATE as f32;
    let total = (sr * dur_sec) as usize;
    let sib_samples = (sr * sibilant_lead_sec) as usize;
    let mut samples = vec![0.0_f32; total];

    // Deterministic LCG + 3rd-order high-pass filtered sibilant `/s/` burst (`> 6 kHz` dominant,
    // `-50 dB` below 1.5 kHz) on [0..sib_samples).
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut n1 = 0.0_f32;
    let mut n2 = 0.0_f32;
    let mut n3 = 0.0_f32;
    for (i, slot) in samples.iter_mut().enumerate() {
        let t = i as f32 / sr;
        if i < sib_samples {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let n0 = (((rng >> 33) as f32) / ((1u64 << 31) as f32)) - 0.5;
            let hp = n0 - 3.0 * n1 + 3.0 * n2 - n3;
            n3 = n2;
            n2 = n1;
            n1 = n0;
            *slot = 0.12 * hp;
        } else {
            let mut acc = 0.0_f32;
            let mut h = 1usize;
            while (h as f32) * f0_hz < 4400.0 && h <= 28 {
                let fh = (h as f32) * f0_hz;
                let amp = 1.0 / (h as f32).powf(rolloff_exp);
                acc += amp * (2.0 * PI * fh * t + (h as f32) * 0.37).sin();
                h += 1;
            }
            *slot = acc;
        }
    }

    // Normalize vowel body peak to 0.42
    let body_peak = samples[sib_samples.min(total)..]
        .iter()
        .map(|v| v.abs())
        .fold(1e-4_f32, f32::max);
    let gain = 0.42 / body_peak;
    for x in &mut samples[sib_samples.min(total)..] {
        *x *= gain;
    }

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    write_wav(path, &AudioBuffer::new(samples, DEFAULT_SAMPLE_RATE, 1)).unwrap();
}

#[test]
fn multipitch_voicebank_cold_indexes_siblings_and_transfers_register_tilt_with_opt_out_identity() {
    let dir = tempdir().unwrap();
    let vb_root = dir.path().join("MultipitchSinger");
    fs::create_dir_all(&vb_root).unwrap();
    fs::write(vb_root.join("character.txt"), "name=MultipitchSinger\n").unwrap();

    // Subfolder multipitch layout (`C3/a.wav` dark chest, `G3/a.wav` mid-low, `A4/a.wav` bright head, `C5/a.wav` super-high ring)
    let wav_c3 = vb_root.join("C3").join("a.wav");
    let wav_g3 = vb_root.join("G3").join("a.wav");
    let wav_a4 = vb_root.join("A4").join("a.wav");
    let wav_c5 = vb_root.join("C5").join("a.wav");

    write_synthetic_register_wav(&wav_c3, midi_to_hz(48.0) as f32, 2.35, 0.45, 0.0);
    write_synthetic_register_wav(&wav_g3, midi_to_hz(55.0) as f32, 1.75, 0.45, 0.0);
    write_synthetic_register_wav(&wav_a4, midi_to_hz(69.0) as f32, 0.95, 0.45, 0.0);
    write_synthetic_register_wav(&wav_c5, midi_to_hz(72.0) as f32, 0.65, 0.45, 0.0);

    let stats = StatsCollector::default();

    // Baseline engine with `intra_vb_anchor: false`
    let onnx_off = Arc::new(CapturingOnnxRunner::new());
    let cfg_off = ServerConfig {
        intra_vb_anchor: false,
        auto_vocal_fry: false,
        ..ServerConfig::default()
    };
    let engine_off = RealResampleEngine::new(cfg_off, onnx_off.clone()).unwrap();

    // Active engine with `intra_vb_anchor: true` (default)
    let onnx_on = Arc::new(CapturingOnnxRunner::new());
    let cfg_on = ServerConfig {
        intra_vb_anchor: true,
        auto_vocal_fry: false,
        ..ServerConfig::default()
    };
    let engine_on = RealResampleEngine::new(cfg_on, onnx_on.clone()).unwrap();

    // 1. Cold-index sibling pitch subfolders (`C3`, `G3`, `A4`, `C5`) strictly read-only without
    //    writing any cache files into `G3/`, `A4/`, or `C5/`. (In unoptimized debug tests, use a
    //    generous budget for uncached WAV RFFT so debug-mode CPU contention never flakes; production
    //    `ensure_indexed` enforces strict `COLD_SCAN_BUDGET = 12 ms < 15 ms`.)
    engine_on.vb_profiles.ensure_indexed_with_budget(
        &wav_c3,
        Some(&engine_on.mel_analyzer),
        Duration::from_secs(2),
    );
    let out_off = dir.path().join("out_off.wav");
    let out_on = dir.path().join("out_on.wav");
    let args_off = vec![
        wav_c3.to_string_lossy().into_owned(),
        out_off.to_string_lossy().into_owned(),
        "C5".to_string(),
        "100".to_string(),
        "".to_string(),
        "0".to_string(),
        "320".to_string(),
    ];
    let args_on = vec![
        wav_c3.to_string_lossy().into_owned(),
        out_on.to_string_lossy().into_owned(),
        "C5".to_string(),
        "100".to_string(),
        "".to_string(),
        "0".to_string(),
        "320".to_string(),
    ];

    engine_off.resample(&args_off, &stats).unwrap();
    engine_on.resample(&args_on, &stats).unwrap();

    // Verify strictly read-only on untouched sibling folders (`G3`, `A4`, `C5` must contain ONLY `a.wav`!)
    for untouched_sub in ["G3", "A4", "C5"] {
        let names: Vec<String> = fs::read_dir(vb_root.join(untouched_sub))
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            names,
            vec!["a.wav".to_string()],
            "vb_profile cold scan must never write files into sibling voicebank folders"
        );
    }

    // Verify all 4 registers (`MidLow`, `Mid`, `High`, `SuperHigh`) were indexed under `vb_root`
    let snap = engine_on.vb_profiles.snapshot_for_file(&wav_c3).unwrap();
    assert_eq!(snap.observed_bucket_count(), 4);
    assert!(snap.bucket_envelope(PitchRegister::MidLow).is_some());
    assert!(snap.bucket_envelope(PitchRegister::Mid).is_some());
    assert!(snap.bucket_envelope(PitchRegister::High).is_some());
    assert!(snap.bucket_envelope(PitchRegister::SuperHigh).is_some());

    let mel_off = onnx_off.take_last_mel();
    let mel_on = onnx_on.take_last_mel();
    assert_eq!(mel_off.dim(), mel_on.dim());

    let sib_bin = sibilant_cutoff_bin();
    let frames = mel_on.ncols();
    let mut upper_boost_sum = 0.0_f32;
    let mut lower_cut_sum = 0.0_f32;

    for t in 4..frames.saturating_sub(4) {
        let mut frame_delta_sum = 0.0_f32;
        for m in 0..128 {
            let diff = mel_on[[m, t]] - mel_off[[m, t]];
            frame_delta_sum += diff;
            assert!(
                diff.abs() <= MAX_ANCHOR_DELTA_LN + 1e-6,
                "clamp violated at m={m}, t={t}: diff={diff}"
            );
            if m >= sib_bin {
                assert_eq!(diff, 0.0, "sibilant band >=5kHz altered at m={m}, t={t}");
            }
            if (6..22).contains(&m) {
                lower_cut_sum += diff;
            } else if (48..76).contains(&m) {
                upper_boost_sum += diff;
            }
        }
        assert!(
            frame_delta_sum.abs() < 1e-4,
            "zero-mean loudness violated at t={t}: sum={frame_delta_sum}"
        );
    }
    assert!(
        upper_boost_sum > 1.5 && lower_cut_sum < -1.5,
        "pitching dark C3 sample up to C5 must transfer singer's brighter SuperHigh macro tilt (low={lower_cut_sum}, high={upper_boost_sum})"
    );

    // 2. Unshifted render (`C3/a.wav` rendered at native `C3`) MUST be 100% bit-exact with `intra_vb_anchor: false`!
    let out_native_off = dir.path().join("native_off.wav");
    let out_native_on = dir.path().join("native_on.wav");
    engine_off
        .resample(
            &[
                wav_c3.to_string_lossy().into_owned(),
                out_native_off.to_string_lossy().into_owned(),
                "C3".to_string(),
                "100".to_string(),
                "".to_string(),
                "0".to_string(),
                "300".to_string(),
            ],
            &stats,
        )
        .unwrap();
    engine_on
        .resample(
            &[
                wav_c3.to_string_lossy().into_owned(),
                out_native_on.to_string_lossy().into_owned(),
                "C3".to_string(),
                "100".to_string(),
                "".to_string(),
                "0".to_string(),
                "300".to_string(),
            ],
            &stats,
        )
        .unwrap();
    assert_eq!(onnx_on.take_last_mel(), onnx_off.take_last_mel());
    assert_eq!(
        fs::read(&out_native_on).unwrap(),
        fs::read(&out_native_off).unwrap(),
        "unshifted note output WAV must be 100% bit-exact!"
    );
}

#[test]
fn single_sample_voicebank_and_sibilant_onset_preserve_exact_identity_in_phrase_and_single_note() {
    let dir = tempdir().unwrap();

    // 1. Single-sample folder (1 observed pitch zone): pitching C4 -> C5 is 100% bit-identical to `intra_vb_anchor: false`
    let single_dir = dir.path().join("SingleSample");
    let single_wav = single_dir.join("solo.wav");
    write_synthetic_register_wav(&single_wav, midi_to_hz(60.0) as f32, 1.5, 0.40, 0.0);

    let onnx_a = Arc::new(CapturingOnnxRunner::new());
    let onnx_b = Arc::new(CapturingOnnxRunner::new());
    let eng_a = RealResampleEngine::new(
        ServerConfig {
            intra_vb_anchor: true,
            ..ServerConfig::default()
        },
        onnx_a.clone(),
    )
    .unwrap();
    let eng_b = RealResampleEngine::new(
        ServerConfig {
            intra_vb_anchor: false,
            ..ServerConfig::default()
        },
        onnx_b.clone(),
    )
    .unwrap();
    let stats = StatsCollector::default();

    let out_a = dir.path().join("solo_a.wav");
    let out_b = dir.path().join("solo_b.wav");
    eng_a
        .resample(
            &[
                single_wav.to_string_lossy().into_owned(),
                out_a.to_string_lossy().into_owned(),
                "C5".to_string(),
                "100".to_string(),
            ],
            &stats,
        )
        .unwrap();
    eng_b
        .resample(
            &[
                single_wav.to_string_lossy().into_owned(),
                out_b.to_string_lossy().into_owned(),
                "C5".to_string(),
                "100".to_string(),
            ],
            &stats,
        )
        .unwrap();
    assert_eq!(onnx_a.take_last_mel(), onnx_b.take_last_mel());
    assert_eq!(fs::read(&out_a).unwrap(), fs::read(&out_b).unwrap());

    // 2. CV sample (`sa_C3.wav`) with 120ms `/s/` sibilant onset + vowel body in a 2-pitch voicebank:
    //    Leading sibilant frames MUST stay 100% untouched while vowel core is anchored in BOTH single-note and phrase batch!
    let cv_vb = dir.path().join("SibilantCVBank");
    fs::create_dir_all(&cv_vb).unwrap();
    fs::write(cv_vb.join("oto.ini"), "sa_C3.wav=sa,0,130,50,0,0\n").unwrap();
    let sa_c3 = cv_vb.join("sa_C3.wav");
    let sa_c5 = cv_vb.join("sa_C5.wav");
    write_synthetic_register_wav(&sa_c3, midi_to_hz(48.0) as f32, 2.3, 0.50, 0.14);
    write_synthetic_register_wav(&sa_c5, midi_to_hz(72.0) as f32, 0.7, 0.50, 0.14);

    let onnx_cv_on = Arc::new(CapturingOnnxRunner::new());
    let onnx_cv_off = Arc::new(CapturingOnnxRunner::new());
    let eng_cv_on = RealResampleEngine::new(
        ServerConfig {
            intra_vb_anchor: true,
            auto_vocal_fry: false,
            ..ServerConfig::default()
        },
        onnx_cv_on.clone(),
    )
    .unwrap();
    let eng_cv_off = RealResampleEngine::new(
        ServerConfig {
            intra_vb_anchor: false,
            auto_vocal_fry: false,
            ..ServerConfig::default()
        },
        onnx_cv_off.clone(),
    )
    .unwrap();

    // Ensure both `sa_C3.wav` and `sa_C5.wav` sibling WAVs are cold-indexed cleanly under debug builds.
    eng_cv_on.vb_profiles.ensure_indexed_with_budget(
        &sa_c3,
        Some(&eng_cv_on.mel_analyzer),
        Duration::from_secs(2),
    );

    let batch_req_on = PhraseBatchRequest {
        output_file: dir
            .path()
            .join("phrase_on.wav")
            .to_string_lossy()
            .into_owned(),
        notes: vec![PhraseBatchNoteSpec {
            resampler_args: Some(vec![
                sa_c3.to_string_lossy().into_owned(),
                dir.path().join("n0_on.wav").to_string_lossy().into_owned(),
                "C5".to_string(),
                "100".to_string(),
                "".to_string(),
                "0".to_string(),
                "420".to_string(),
                "140".to_string(),
                "0".to_string(),
                "100".to_string(),
                "0".to_string(),
                "!120".to_string(),
                "AA".to_string(),
            ]),
            wav_file: None,
            is_silence: false,
            stp_ms: 0.0,
            dur_ms: 400.0,
            envelope: vec![
                "0".into(),
                "5".into(),
                "35".into(),
                "0".into(),
                "100".into(),
                "100".into(),
                "0".into(),
            ],
        }],
    };
    let mut batch_req_off = batch_req_on.clone();
    batch_req_off.output_file = dir
        .path()
        .join("phrase_off.wav")
        .to_string_lossy()
        .into_owned();

    eng_cv_on.render_phrase_batch(batch_req_on, &stats).unwrap();
    eng_cv_off
        .render_phrase_batch(batch_req_off, &stats)
        .unwrap();

    let p_mel_on = onnx_cv_on.take_last_mel();
    let p_mel_off = onnx_cv_off.take_last_mel();
    assert_eq!(p_mel_on.dim(), p_mel_off.dim());

    let sib_bin = sibilant_cutoff_bin();
    let mut sibilant_frames_verified = 0usize;
    let mut vowel_frames_anchored = 0usize;
    for t in 0..p_mel_on.ncols() {
        // Identify high-band sibilant onset frames directly from p_mel_off
        let low_mean: f32 = (4..40).map(|m| p_mel_off[[m, t]]).sum::<f32>() / 36.0;
        let hi_mean: f32 =
            (sib_bin..120).map(|m| p_mel_off[[m, t]]).sum::<f32>() / ((120 - sib_bin) as f32);
        if hi_mean > low_mean + 0.5 && hi_mean > -12.0 {
            sibilant_frames_verified += 1;
            for m in 0..128 {
                assert_eq!(
                    p_mel_on[[m, t]],
                    p_mel_off[[m, t]],
                    "sibilant onset frame {t} bin {m} must remain 100% untouched!"
                );
            }
        } else if low_mean > hi_mean + 1.5 && low_mean > -8.0 {
            let any_diff =
                (0..sib_bin).any(|m| (p_mel_on[[m, t]] - p_mel_off[[m, t]]).abs() > 1e-3);
            if any_diff {
                vowel_frames_anchored += 1;
            }
            for m in sib_bin..128 {
                assert_eq!(p_mel_on[[m, t]], p_mel_off[[m, t]]);
            }
        }
    }
    assert!(
        sibilant_frames_verified >= 3,
        "expected >=3 sibilant onset frames in phrase Mel, found {sibilant_frames_verified}"
    );
    assert!(
        vowel_frames_anchored >= 10,
        "expected >=10 anchored vowel frames in phrase Mel, found {vowel_frames_anchored}"
    );

    // 3. Default repository `melos-server.default.yaml` parses `intra_vb_anchor: true` cleanly
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let loaded_default = load_server_config(repo_root, None).unwrap();
    assert!(loaded_default.intra_vb_anchor);
}
