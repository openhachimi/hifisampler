use crate::args::is_null_output;
use crate::cache_locks::{hnsep_disk_cache_path, HnsepCache};
use crate::config::ServerConfig;
use crate::incremental_phrase::{
    PhraseIncrementalContext, PhraseVocodeOutcome, PhraseWaveformPatchCache,
};
use crate::phrase_mgr::{
    cleanup_legacy_whd_dat, compute_resampler_args_hash, compute_source_sample_id,
    is_melos_stub_wav, is_sidecar_fresh_for_wav, load_note_sidecar_with_fingerprint,
    normalize_path_key, note_sidecar_path, save_note_sidecar,
    synthesize_phrase_steps_with_neural_and_incremental, write_stub_wav, NotePrepCache,
    PhraseBatchRequest, PhraseLufsConfig, PhraseNeuralHooks, PhraseRenderResult,
    PhraseSessionStore, PhraseStepKind, PhraseStepRecord, PreparedNote, PreparedTransient,
    SidecarConfigFingerprint, WavtoolStepRequest, MAX_PHRASE_DURATION_MS,
};
use crate::resampler::{
    build_feature_cache_path, OnnxRunner, ResampleEngine, ResampleError, ResampleJob,
};
use crate::stats::{ResampleStats, StatsCollector};
use crate::vb_profile::VoicebankProfileStore;
use hifi_core::audio::{
    read_wav_with_target_rate, resolve_audio_path, write_wav, AudioBuffer, AudioError,
};
use hifi_core::cache::{stat_sig, CacheManager, CachedFeatures, StatSig};
use hifi_core::utau::{pitch_string_to_cents, UtauFlags};
use hifi_core::wavtool::{take_active_standalone_cursor, WavtoolEnvelope};
use hifi_dsp::{
    apply_tension_and_coupling_with_config, build_single_note_style_ctrl_matrix,
    inject_plosive_transient_in_place, resample_mel_and_pitch, HnsepStft, MelConfig,
    MelSpectrogram, ResampleTimeParams, TensionConfig, TransientAlignment, TransientRestoreConfig,
};
use hifi_effects::{
    apply_amplitude_modulation, apply_hg_growl, apply_lf_vocal_fry_in_place,
    apply_neural_subharmonic_growl, apply_scale_inverse, apply_volume_and_peak_limit, peak_abs,
    prepare_vocal_fry_excitation, VocalFryInput,
};
use hifi_lufs::{loudness_norm_fast, LoudnessNormOptions};
use ndarray::Array2;
use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime};

const MAX_STEP_DURATION_MS: f64 = 600_000.0;
const MAX_PHRASE_STEPS: usize = 4_096;
const MAX_TRANSIENT_RAM_ITEMS: usize = 64;

type SharedWave = Arc<Vec<f32>>;

#[derive(Clone)]
struct TransientCacheEntry {
    src_sig: Option<StatSig>,
    transient: Option<SharedWave>,
}

struct CachedHnsepResult {
    harmonic: SharedWave,
    transient: Option<SharedWave>,
    cache_hit: bool,
}

/// Bounded RAM LRU caching optional Route A separated plosive-transient waveforms per source WAV.
#[derive(Default)]
struct TransientWaveCache {
    order: VecDeque<String>,
    entries: HashMap<String, TransientCacheEntry>,
}

impl TransientWaveCache {
    fn get(&mut self, source_wav: &Path, force_generate: bool) -> Option<Option<SharedWave>> {
        let key = normalize_path_key(source_wav);
        if force_generate {
            if self.entries.remove(&key).is_some() {
                self.order.retain(|k| k != &key);
            }
            return None;
        }
        let cur_sig = stat_sig(source_wav);
        if let Some(entry) = self.entries.get(&key).cloned() {
            let stale = matches!((cur_sig, entry.src_sig), (Some(c), Some(p)) if c != p);
            if !stale {
                self.order.retain(|k| k != &key);
                self.order.push_back(key);
                return Some(entry.transient);
            }
            self.entries.remove(&key);
            self.order.retain(|k| k != &key);
        }
        None
    }

    fn insert(&mut self, source_wav: &Path, transient: Option<SharedWave>) {
        let key = normalize_path_key(source_wav);
        let src_sig = stat_sig(source_wav);
        if self.entries.contains_key(&key) {
            self.order.retain(|k| k != &key);
        } else {
            while self.entries.len() >= MAX_TRANSIENT_RAM_ITEMS {
                if let Some(evicted) = self.order.pop_front() {
                    self.entries.remove(&evicted);
                } else {
                    break;
                }
            }
        }
        self.order.push_back(key.clone());
        self.entries
            .insert(key, TransientCacheEntry { src_sig, transient });
    }
}

#[derive(serde::Deserialize)]
struct HnsepYamlMeta {
    n_fft: Option<usize>,
    hop_length: Option<usize>,
}

#[inline]
fn rms_energy(samples: &[f32]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&x| (x as f64) * (x as f64)).sum();
    (sum_sq / samples.len() as f64).sqrt()
}

fn validate_phrase_output_path(raw: &str) -> Result<PathBuf, ResampleError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ResampleError::BadInput(
            "Empty phrase output_file path".into(),
        ));
    }
    if is_null_output(trimmed) {
        return Ok(PathBuf::from(trimmed));
    }
    let path = PathBuf::from(trimmed);
    let is_wav = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("wav"));
    if !is_wav {
        return Err(ResampleError::BadInput(format!(
            "Phrase output_file must have a .wav extension or be a null device, got '{trimmed}'"
        )));
    }
    Ok(path)
}

fn validate_step_timing(stp_ms: f64, dur_ms: f64) -> Result<(), ResampleError> {
    if !stp_ms.is_finite() || !dur_ms.is_finite() {
        return Err(ResampleError::BadInput(
            "stp_ms and dur_ms must be finite numbers".into(),
        ));
    }
    if !(0.0..=MAX_STEP_DURATION_MS).contains(&dur_ms) {
        return Err(ResampleError::BadInput(format!(
            "dur_ms out of bounds [0, {MAX_STEP_DURATION_MS}]: {dur_ms}"
        )));
    }
    if !(-60_000.0..=MAX_STEP_DURATION_MS).contains(&stp_ms) {
        return Err(ResampleError::BadInput(format!(
            "stp_ms out of bounds [-60000, {MAX_STEP_DURATION_MS}]: {stp_ms}"
        )));
    }
    Ok(())
}

struct BackfillTask {
    note_path: PathBuf,
    samples: Vec<f32>,
    expected_gen: u64,
}

#[derive(Default)]
struct BackfillShared {
    pending: Mutex<usize>,
    cv: Condvar,
    generations: Mutex<HashMap<String, u64>>,
}

impl BackfillShared {
    fn bump_generation(&self, path: &Path) -> u64 {
        let key = normalize_path_key(path);
        let mut guard = self.generations.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() >= 4096 && !guard.contains_key(&key) {
            guard.clear();
        }
        let next = guard.get(&key).copied().unwrap_or(0).wrapping_add(1);
        guard.insert(key, next);
        next
    }

    fn current_generation(&self, path: &Path) -> u64 {
        let key = normalize_path_key(path);
        self.generations
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .copied()
            .unwrap_or(0)
    }
}

fn execute_fenced_backfill(
    task: BackfillTask,
    sample_rate: u32,
    cache_manager: &CacheManager,
    note_prep_cache: &Mutex<NotePrepCache>,
    shared: &BackfillShared,
) {
    let n_lock = cache_manager.get_lock(&task.note_path);
    let _n_guard = n_lock.lock().unwrap_or_else(|e| e.into_inner());

    // Generation + stub fencing: never overwrite a newer `/phrase/prepare` stub or an external WAV!
    if shared.current_generation(&task.note_path) != task.expected_gen {
        return;
    }
    if task.note_path.is_file() && !is_melos_stub_wav(&task.note_path) {
        return;
    }

    let note_buf = AudioBuffer::new(task.samples, sample_rate, 1);
    if let Err(e) = write_wav(&task.note_path, &note_buf) {
        tracing::warn!(
            "Background stub backfill failed for '{}': {e}",
            task.note_path.display()
        );
        return;
    }
    let sidecar = note_sidecar_path(&task.note_path);
    if sidecar.is_file() {
        let touch_time = fs::metadata(&task.note_path)
            .and_then(|m| m.modified())
            .map(|mt| mt.max(SystemTime::now()))
            .unwrap_or_else(|_| SystemTime::now());
        if let Ok(f) = fs::File::options().write(true).open(&sidecar) {
            let _ = f.set_modified(touch_time);
        }
    }
    let mut cache = note_prep_cache.lock().unwrap_or_else(|e| e.into_inner());
    cache.mark_backfilled(&task.note_path);
}

/// Full synthesis pipeline orchestrator backed by `hifi_core`, `hifi_lufs`, `hifi_dsp`,
/// `hifi_effects`, and an `OnnxRunner`.
pub struct RealResampleEngine {
    pub config: ServerConfig,
    pub cache_manager: Arc<CacheManager>,
    pub hnsep_cache: HnsepCache,
    transient_cache: Mutex<TransientWaveCache>,
    pub mel_analyzer: MelSpectrogram,
    pub hnsep_stft: HnsepStft,
    pub onnx: Arc<dyn OnnxRunner>,
    pub note_prep_cache: Arc<Mutex<NotePrepCache>>,
    pub phrase_sessions: Mutex<PhraseSessionStore>,
    pub vb_profiles: VoicebankProfileStore,
    pub phrase_patch_cache: Arc<PhraseWaveformPatchCache>,
    backfill_shared: Arc<BackfillShared>,
    backfill_tx: Option<Sender<BackfillTask>>,
    backfill_worker: Mutex<Option<JoinHandle<()>>>,
}

impl Drop for RealResampleEngine {
    fn drop(&mut self) {
        self.backfill_tx.take();
        if let Some(handle) = self
            .backfill_worker
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let _ = handle.join();
        }
    }
}

impl RealResampleEngine {
    pub fn new(config: ServerConfig, onnx: Arc<dyn OnnxRunner>) -> Result<Self, String> {
        let mel_analyzer = MelSpectrogram::new(MelConfig {
            sample_rate: config.sample_rate,
            n_fft: config.n_fft,
            win_size: config.win_size,
            hop_length: config.origin_hop_size,
            f_min: config.mel_fmin as f64,
            f_max: config.mel_fmax as f64,
            n_mels: config.n_mels,
            center: false,
        })
        .map_err(|e| format!("Failed to initialize MelSpectrogram: {e}"))?;

        let (hnsep_n_fft, hnsep_hop) = Path::new(&config.hnsep_model_path)
            .parent()
            .map(|d| d.join("config.yaml"))
            .and_then(|p| fs::read_to_string(p).ok())
            .and_then(|s| serde_yaml::from_str::<HnsepYamlMeta>(&s).ok())
            .map(|m| {
                (
                    m.n_fft.filter(|&v| v > 0).unwrap_or(config.n_fft),
                    m.hop_length.filter(|&v| v > 0).unwrap_or(config.hop_size),
                )
            })
            .unwrap_or((config.n_fft, config.hop_size));

        let hnsep_stft = HnsepStft::new(hnsep_n_fft, hnsep_hop)
            .map_err(|e| format!("Failed to initialize HnsepStft: {e}"))?;

        let cache_manager = Arc::new(CacheManager::new());
        let note_prep_cache = Arc::new(Mutex::new(NotePrepCache::default()));
        let backfill_shared = Arc::new(BackfillShared::default());
        let (tx, rx) = mpsc::channel::<BackfillTask>();
        let worker_cm = Arc::clone(&cache_manager);
        let worker_npc = Arc::clone(&note_prep_cache);
        let worker_shared = Arc::clone(&backfill_shared);
        let worker_sr = config.sample_rate;
        let worker = std::thread::Builder::new()
            .name("melos-backfill".into())
            .spawn(move || {
                while let Ok(task) = rx.recv() {
                    execute_fenced_backfill(
                        task,
                        worker_sr,
                        &worker_cm,
                        &worker_npc,
                        &worker_shared,
                    );
                    let mut p = worker_shared
                        .pending
                        .lock()
                        .unwrap_or_else(|e| e.into_inner());
                    *p = p.saturating_sub(1);
                    if *p == 0 {
                        worker_shared.cv.notify_all();
                    }
                }
            })
            .ok();

        Ok(Self {
            config,
            cache_manager,
            hnsep_cache: HnsepCache::default(),
            transient_cache: Mutex::new(TransientWaveCache::default()),
            mel_analyzer,
            hnsep_stft,
            onnx,
            note_prep_cache,
            phrase_sessions: Mutex::new(PhraseSessionStore::default()),
            vb_profiles: VoicebankProfileStore::new(),
            phrase_patch_cache: Arc::new(PhraseWaveformPatchCache::default()),
            backfill_shared,
            backfill_tx: worker.is_some().then_some(tx),
            backfill_worker: Mutex::new(worker),
        })
    }

    #[inline]
    fn sidecar_fingerprint(&self) -> SidecarConfigFingerprint {
        let style_on = self.config.neural_style_adapter && self.onnx.has_style_adapter();
        let sustain_on = self.neural_sustain_enabled();
        let pf_on = self.neural_pitch_formant_enabled();
        let mode_bits = (self.config.loop_mode as u8)
            | ((sustain_on as u8) << 1)
            | ((style_on as u8) << 2)
            | ((pf_on as u8) << 3)
            | ((self.config.intra_vb_anchor as u8) << 4)
            | ((self.config.transient_restore as u8) << 5);
        SidecarConfigFingerprint {
            sample_rate: self.config.sample_rate,
            hop_size: self.config.hop_size as u32,
            origin_hop_size: self.config.origin_hop_size as u32,
            n_mels: self.config.n_mels as u32,
            n_fft: self.config.n_fft as u32,
            mode_bits,
        }
    }

    #[inline]
    fn phrase_lufs_config(&self) -> PhraseLufsConfig {
        PhraseLufsConfig {
            wave_norm: self.config.wave_norm,
            trim_silence: self.config.trim_silence,
            silence_threshold: self.config.silence_threshold as f64,
            coart_morph: self.config.coart_morph,
        }
    }

    #[inline]
    fn neural_style_for_flags(&self, _flags: &UtauFlags) -> bool {
        self.config.neural_style_adapter && self.onnx.has_style_adapter()
    }

    #[inline]
    fn neural_sustain_enabled(&self) -> bool {
        self.config.neural_sustain_coart && self.onnx.has_sustain_coart()
    }

    #[inline]
    fn neural_pitch_formant_enabled(&self) -> bool {
        self.config.neural_pitch_formant && self.onnx.has_pitch_formant()
    }

    #[inline]
    fn build_note_style_ctrl(&self, flags: &UtauFlags) -> [f32; 5] {
        if self.neural_style_for_flags(flags) {
            // Preserve dedicated 24-MB `HN-SEP` complex STFT harmonic/breath separation for `Hb`/`Hv`
            // (already applied during `get_features`), while routing `Ht`, `Ho`, `Hr`, and `HG` through
            // `StyleAdapterSession` at the target sung `f0_hz`!
            [
                (flags.ht() as f32 / 100.0).clamp(-1.0, 1.0),
                (flags.ho() as f32 / 100.0).clamp(-1.0, 1.0),
                (flags.hr() as f32 / 100.0).clamp(-1.0, 1.0),
                0.0,
                (flags.hg().max(0) as f32 / 100.0).clamp(0.0, 1.0),
            ]
        } else {
            [0.0; 5]
        }
    }

    fn needs_hnsep(flags: &UtauFlags) -> bool {
        flags.ht() != 0 || flags.ho() != 0 || flags.hr() != 0 || flags.hb() != flags.hv()
    }

    fn read_wave_cached(&self, in_file: &Path) -> Result<Arc<AudioBuffer>, ResampleError> {
        let resolved = resolve_audio_path(in_file).map_err(|e| match e {
            AudioError::FileNotFound(_) => {
                ResampleError::InputNotFound(in_file.display().to_string())
            }
            other => ResampleError::Internal(other.to_string()),
        })?;

        if let Some(cached) = self.cache_manager.load_wav_cache_arc(&resolved) {
            return Ok(cached);
        }

        let buf = Arc::new(
            read_wav_with_target_rate(&resolved, Some(self.config.sample_rate)).map_err(
                |e| match e {
                    AudioError::FileNotFound(_) => {
                        ResampleError::InputNotFound(resolved.display().to_string())
                    }
                    other => ResampleError::Internal(other.to_string()),
                },
            )?,
        );
        self.cache_manager
            .save_wav_cache_arc(&resolved, Arc::clone(&buf));
        Ok(buf)
    }

    fn separate_hnsep_cached(
        &self,
        in_file: &Path,
        raw_wave: &[f32],
        force_generate: bool,
    ) -> Result<CachedHnsepResult, ResampleError> {
        let hnsep_path = hnsep_disk_cache_path(in_file);
        let hlock = self.cache_manager.get_lock(&hnsep_path);
        let _hguard = hlock.lock().unwrap_or_else(|e| e.into_inner());

        let three_way = self.onnx.hnsep_is_three_way();
        let cached_h = self.hnsep_cache.load(&hnsep_path, in_file, force_generate);
        if !three_way {
            if let Some(harmonic) = cached_h {
                return Ok(CachedHnsepResult {
                    harmonic,
                    transient: None,
                    cache_hit: true,
                });
            }
            let prepared = self
                .hnsep_stft
                .prepare_input(raw_wave)
                .map_err(|e| ResampleError::Internal(e.to_string()))?;
            let mask = self.onnx.run_hnsep_mask(&prepared.tensor)?;
            let separated = self
                .hnsep_stft
                .reconstruct_from_mask(&prepared, mask.view())
                .map_err(|e| ResampleError::Internal(e.to_string()))?;
            let harmonic = self.hnsep_cache.save(&hnsep_path, in_file, separated);
            return Ok(CachedHnsepResult {
                harmonic,
                transient: None,
                cache_hit: false,
            });
        }

        let cached_t = self
            .transient_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(in_file, force_generate);
        if let (Some(harmonic), Some(transient)) = (cached_h, cached_t) {
            return Ok(CachedHnsepResult {
                harmonic,
                transient,
                cache_hit: true,
            });
        }

        let prepared = self
            .hnsep_stft
            .prepare_input_direct(raw_wave)
            .map_err(|e| ResampleError::Internal(e.to_string()))?;
        let mask_out = self.onnx.run_hnsep_three_way_masks(&prepared.tensor)?;
        let harmonic_vec = self
            .hnsep_stft
            .reconstruct_from_mask(&prepared, mask_out.mask_harm.view())
            .map_err(|e| ResampleError::Internal(e.to_string()))?;

        let transient_arc: Option<SharedWave> =
            if mask_out.trans_gate_max >= hifi_onnx::TRANSIENT_GATE_SKIP_THRESHOLD {
                if let Some(ref mask_trans) = mask_out.mask_trans {
                    let tr_vec = self
                        .hnsep_stft
                        .reconstruct_from_mask(&prepared, mask_trans.view())
                        .map_err(|e| ResampleError::Internal(e.to_string()))?;
                    Some(Arc::new(tr_vec))
                } else {
                    None
                }
            } else {
                None
            };

        let harmonic = self.hnsep_cache.save(&hnsep_path, in_file, harmonic_vec);
        self.transient_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(in_file, transient_arc.clone());
        Ok(CachedHnsepResult {
            harmonic,
            transient: transient_arc,
            cache_hit: false,
        })
    }

    /// Runs 3-way `MelosHnsepTransientNet` on a short consonant-head slice (`~0.25..0.45 s`)
    /// for neutral notes that did not already trigger full-WAV HN-SEP separation, avoiding
    /// running the separator over multi-second VCV recordings just to restore a short plosive onset.
    fn extract_short_window_transient(&self, wave_slice: &[f32]) -> Option<SharedWave> {
        if wave_slice.len() < 64 || !self.onnx.hnsep_is_three_way() {
            return None;
        }
        let prepared = self.hnsep_stft.prepare_input_direct(wave_slice).ok()?;
        let mask_out = self.onnx.run_hnsep_three_way_masks(&prepared.tensor).ok()?;
        if mask_out.trans_gate_max < hifi_onnx::TRANSIENT_GATE_SKIP_THRESHOLD {
            return None;
        }
        let mask_trans = mask_out.mask_trans.as_ref()?;
        let tr_vec = self
            .hnsep_stft
            .reconstruct_from_mask(&prepared, mask_trans.view())
            .ok()?;
        Some(Arc::new(tr_vec))
    }

    fn get_features(
        &self,
        job: &ResampleJob,
    ) -> Result<(Arc<CachedFeatures>, bool, bool, usize), ResampleError> {
        // When `MelosStyleAdapterNet` and/or `MelosPitchFormantNet` are active, Ht/Ho/Hr/HG and `g`
        // are applied post-cache in Mel domain at target `f0_hz` (collapsing `.melos.bin` storage
        // to a single neutral base cache while keeping full 1025-bin `HN-SEP` for `Hb/Hv`)!
        let style_on = self.neural_style_for_flags(&job.flags);
        let pf_on = self.neural_pitch_formant_enabled();
        let neutral_flags_owned: Option<UtauFlags> = (style_on || pf_on).then(|| {
            let g_flag = if pf_on { 0 } else { job.flags.gender() };
            let hb = job.flags.hb();
            let hv = job.flags.hv();
            let ht = if style_on { 0 } else { job.flags.ht() };
            let ho = if style_on { 0 } else { job.flags.ho() };
            let hr = if style_on { 0 } else { job.flags.hr() };
            let force_tag = if job.flags.force_generate() { "G" } else { "" };
            let mut s = String::new();
            if hb != 100 || hv != 100 {
                s.push_str(&format!("Hb{hb}Hv{hv}"));
            }
            if ht != 0 {
                s.push_str(&format!("Ht{ht}"));
            }
            if ho != 0 {
                s.push_str(&format!("Ho{ho}"));
            }
            if hr != 0 {
                s.push_str(&format!("Hr{hr}"));
            }
            s.push_str(&format!("g{g_flag}{force_tag}"));
            UtauFlags::parse(&s)
        });
        let eff_flags: &UtauFlags = neutral_flags_owned.as_ref().unwrap_or(&job.flags);

        let features_path = build_feature_cache_path(&job.in_file, eff_flags);
        let force_generate = eff_flags.force_generate();
        let lock = self.cache_manager.get_lock(&features_path);
        let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());

        let is_neutral_base = eff_flags.hb() == 100
            && eff_flags.hv() == 100
            && eff_flags.ht() == 0
            && eff_flags.ho() == 0
            && eff_flags.hr() == 0
            && eff_flags.gender() == 0;

        if let Some(hit) = self.cache_manager.load_features_cache_arc(
            &features_path,
            force_generate,
            Some(&job.in_file),
        ) {
            if self.config.intra_vb_anchor {
                if is_neutral_base {
                    self.vb_profiles.register_base_mel(
                        &job.in_file,
                        hit.mel_origin.view(),
                        Some(&self.mel_analyzer),
                        false,
                    );
                } else {
                    self.vb_profiles
                        .ensure_indexed(&job.in_file, Some(&self.mel_analyzer));
                }
            }
            return Ok((hit, true, false, 0));
        }

        tracing::info!(
            "{} not found or forcing generation. Generating features.",
            features_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("cache")
        );

        let wave_buf = self.read_wave_cached(&job.in_file)?;
        let raw_wave: &[f32] = &wave_buf.samples;
        let input_samples = raw_wave.len();
        let mut wave: Cow<'_, [f32]> = Cow::Borrowed(raw_wave);

        let breath = eff_flags.hb();
        let voicing = eff_flags.hv();
        let tension = eff_flags.ht();
        let openness = eff_flags.ho();
        let singer_formant = eff_flags.hr();
        let gender = eff_flags.gender();
        let mut hnsep_cache_hit = false;

        if Self::needs_hnsep(eff_flags) {
            let CachedHnsepResult {
                harmonic,
                transient: transient_opt,
                cache_hit: hit,
            } = self.separate_hnsep_cached(&job.in_file, raw_wave, force_generate)?;
            hnsep_cache_hit = hit;

            let harmonic_raw: &[f32] = &harmonic;
            let harmonic_aligned: Cow<'_, [f32]> = if harmonic_raw.len() == raw_wave.len() {
                Cow::Borrowed(harmonic_raw)
            } else {
                let mut padded = vec![0.0_f32; raw_wave.len()];
                let copy_n = harmonic_raw.len().min(raw_wave.len());
                padded[..copy_n].copy_from_slice(&harmonic_raw[..copy_n]);
                Cow::Owned(padded)
            };
            let harmonic_slice: &[f32] = &harmonic_aligned;

            let transient_aligned: Option<Cow<'_, [f32]>> = transient_opt.as_ref().map(|tr_arc| {
                let tr_raw: &[f32] = tr_arc;
                if tr_raw.len() == raw_wave.len() {
                    Cow::Borrowed(tr_raw)
                } else {
                    let mut padded = vec![0.0_f32; raw_wave.len()];
                    let copy_n = tr_raw.len().min(raw_wave.len());
                    padded[..copy_n].copy_from_slice(&tr_raw[..copy_n]);
                    Cow::Owned(padded)
                }
            });

            // Exact waveform conservation: y_breath = raw_wave - y_harm - y_trans.
            // In 3-way mode, `Hb` scales ONLY `y_breath` and `Hv` scales ONLY `y_harm`,
            // leaving `y_trans` protected from breath attenuation or blow-up.
            let aperiodic: Vec<f32> = if let Some(ref tr_cow) = transient_aligned {
                let tr_slice: &[f32] = tr_cow;
                raw_wave
                    .iter()
                    .zip(harmonic_slice.iter())
                    .zip(tr_slice.iter())
                    .map(|((&w, &h), &t)| w - h - t)
                    .collect()
            } else {
                raw_wave
                    .iter()
                    .zip(harmonic_slice.iter())
                    .map(|(&w, &h)| w - h)
                    .collect()
            };

            if tension != 0 || openness != 0 || singer_formant != 0 {
                let b_tension = -(tension as f64) / 50.0;
                let tension_cfg = TensionConfig {
                    sample_rate: self.config.sample_rate,
                    n_fft: self.config.n_fft,
                    hop_size: self.config.hop_size,
                    win_size: self.config.win_size,
                };
                let (seg_mod, ap_mod) = apply_tension_and_coupling_with_config(
                    harmonic_slice,
                    &aperiodic,
                    b_tension,
                    openness as f64,
                    singer_formant as f64,
                    voicing > 0,
                    breath > 0,
                    &tension_cfg,
                )
                .map_err(|e| ResampleError::Internal(e.to_string()))?;
                let b_scale = breath as f32 / 100.0;
                let v_scale = voicing as f32 / 100.0;
                wave = if let Some(ref tr_cow) = transient_aligned {
                    let tr_slice: &[f32] = tr_cow;
                    Cow::Owned(
                        ap_mod
                            .iter()
                            .zip(seg_mod.iter())
                            .zip(tr_slice.iter())
                            .map(|((&a, &s), &t)| b_scale * a + v_scale * s + t)
                            .collect(),
                    )
                } else {
                    Cow::Owned(
                        ap_mod
                            .iter()
                            .zip(seg_mod.iter())
                            .map(|(&a, &s)| b_scale * a + v_scale * s)
                            .collect(),
                    )
                };
            } else {
                let b_scale = breath as f32 / 100.0;
                let v_scale = voicing as f32 / 100.0;
                wave = if let Some(ref tr_cow) = transient_aligned {
                    let tr_slice: &[f32] = tr_cow;
                    Cow::Owned(
                        aperiodic
                            .iter()
                            .zip(harmonic_slice.iter())
                            .zip(tr_slice.iter())
                            .map(|((&a, &h), &t)| b_scale * a + v_scale * h + t)
                            .collect(),
                    )
                } else {
                    Cow::Owned(
                        aperiodic
                            .iter()
                            .zip(harmonic_slice.iter())
                            .map(|(&a, &h)| b_scale * a + v_scale * h)
                            .collect(),
                    )
                };
            }
        } else if breath != 100 || voicing != 100 {
            let scale_factor = breath as f32 / 100.0;
            wave = Cow::Owned(raw_wave.iter().map(|&x| x * scale_factor).collect());
        }

        let wave_max = peak_abs(&wave);
        let scale = if wave_max >= 0.5 {
            let s = 0.5 / wave_max;
            let s32 = s as f32;
            for x in wave.to_mut().iter_mut() {
                *x *= s32;
            }
            s
        } else {
            1.0
        };

        let mel_origin = self
            .mel_analyzer
            .compute_compressed_with_gender(&wave, gender as f64, 1.0)
            .map_err(|e| ResampleError::Internal(e.to_string()))?;

        let saved = self
            .cache_manager
            .save_features_cache_arc(
                &features_path,
                &mel_origin,
                scale,
                force_generate,
                Some(&job.in_file),
            )
            .map_err(|e| ResampleError::Internal(e.to_string()))?;

        if self.config.intra_vb_anchor {
            if is_neutral_base {
                self.vb_profiles.register_base_mel(
                    &job.in_file,
                    saved.mel_origin.view(),
                    Some(&self.mel_analyzer),
                    force_generate,
                );
            } else {
                self.vb_profiles
                    .ensure_indexed(&job.in_file, Some(&self.mel_analyzer));
            }
        }

        Ok((saved, false, hnsep_cache_hit, input_samples))
    }

    fn build_prepared_note(
        &self,
        job: &ResampleJob,
        features: &CachedFeatures,
    ) -> Result<PreparedNote, ResampleError> {
        let pitchbend_i32 = pitch_string_to_cents(&job.pitch_string)
            .map_err(|e| ResampleError::BadInput(e.to_string()))?;

        let time_params = ResampleTimeParams {
            sample_rate: self.config.sample_rate,
            hop_size: self.config.hop_size,
            origin_hop_size: self.config.origin_hop_size,
            fill: self.config.fill,
            // When `SustainCoartSession` is active, feed clean linear-stretched vowel formants
            // instead of mechanical ping-pong reversals unless the note explicitly requests `He` loop!
            loop_mode: (self.config.loop_mode && !self.neural_sustain_enabled())
                || job.flags.he_loop(),
            base_pitch_midi: job.pitch_midi,
            velocity: job.velocity,
            offset_ms: job.offset_ms,
            length_ms: job.length_ms as f64,
            consonant_ms: job.consonant_ms,
            cutoff_ms: job.cutoff_ms,
            t_flag: job.flags.t_flag() as f64,
            tempo: job.tempo,
            modulation: job.modulation,
            neural_sweet_spot: self.neural_sustain_enabled() && !job.flags.he_loop(),
        };

        let mut resampled =
            resample_mel_and_pitch(features.mel_origin.view(), &pitchbend_i32, &time_params)
                .map_err(|e| ResampleError::Internal(e.to_string()))?;

        if self.config.intra_vb_anchor {
            // If `g` was baked into `mel_origin` (when `PitchFormantSession` is inactive), pass
            // the apparent comb shift `g * 0.06` semitones so comb-estimated `f0_src` unshifts cleanly.
            let baked_gender_st = if self.neural_pitch_formant_enabled() {
                0.0
            } else {
                (job.flags.gender() as f32) * 0.06
            };
            self.vb_profiles.apply_cross_pitch_anchor(
                &job.in_file,
                features.mel_origin.view(),
                baked_gender_st,
                &mut resampled.mel_render,
                &resampled.f0_render,
            );
        }

        let hg_active = job.flags.hg() > 0;
        let fry_ctx = if self.config.auto_vocal_fry && !hg_active {
            let pb_f64: Vec<f64> = pitchbend_i32.iter().map(|&c| c as f64).collect();
            prepare_vocal_fry_excitation(&VocalFryInput {
                pitchbend: &pb_f64,
                base_pitch_midi: job.pitch_midi,
                t_flag_val: job.flags.t_flag() as f64,
                tempo: job.tempo,
                new_start: resampled.new_start,
                new_end: resampled.new_end,
                t_mel: &resampled.t_mel,
                f0_render: &resampled.f0_render,
                mel_render: resampled.mel_render.view(),
                sr: self.config.sample_rate,
                n_fft: self.config.n_fft,
                mel_fmin: self.config.mel_fmin as f64,
                mel_fmax: self.config.mel_fmax as f64,
                new_con: Some(resampled.new_con),
            })
        } else {
            None
        };

        let p_strength = job.flags.p_strength().map(|p| p.clamp(0, 100) as u8);

        let a_mod_pitch = Arc::new(resampled.pitch_render);
        let (mel_render, f0_render, pitch_render) = match fry_ctx {
            Some(ref ctx) => {
                let effective_midi: Vec<f64> = ctx
                    .f0_mod
                    .iter()
                    .map(|&hz| 69.0 + 12.0 * (hz.max(1.0) as f64 / 440.0).log2())
                    .collect();
                (
                    Arc::new(ctx.mel_mod.clone()),
                    ctx.f0_mod.clone(),
                    Arc::new(effective_midi),
                )
            }
            None => (
                Arc::new(resampled.mel_render),
                resampled.f0_render,
                Arc::clone(&a_mod_pitch),
            ),
        };

        let transient_restore = if self.config.transient_restore && self.onnx.hnsep_is_three_way() {
            let has_unvoiced_con_head = resampled.new_con > resampled.new_start + 1.0e-4
                && resampled
                    .t_mel
                    .iter()
                    .zip(f0_render.iter())
                    .any(|(&t_m, &f0_v)| {
                        t_m >= resampled.new_start - 0.025
                            && t_m <= resampled.new_con + 0.025
                            && f0_v.is_finite()
                            && f0_v < hifi_dsp::DEFAULT_TRANSIENT_UNVOICED_F0_HZ
                    });

            if !has_unvoiced_con_head {
                None
            } else {
                let vel = (1.0 - job.velocity / 100.0).exp2();
                let src_offset_sec = job.offset_ms / 1000.0;
                let cached_t = self
                    .transient_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .get(&job.in_file, false);
                match cached_t {
                    Some(opt) => opt.map(|transient_wave| {
                        Arc::new(PreparedTransient {
                            transient_wave,
                            source_offset_sec: src_offset_sec,
                            vel,
                            new_con_sec: resampled.new_con,
                        })
                    }),
                    None => match self.read_wave_cached(&job.in_file) {
                        Ok(wave_buf) => {
                            let sr_f = self.config.sample_rate.max(1) as f64;
                            let con_src_dur = ((resampled.new_con - resampled.new_start).max(0.0)
                                / vel.max(1.0e-4))
                                + 0.020;
                            let pad_sec = 0.080;
                            let win_lo =
                                ((src_offset_sec - pad_sec).max(0.0) * sr_f).floor() as usize;
                            let win_hi = (((src_offset_sec + con_src_dur + pad_sec) * sr_f).ceil()
                                as usize)
                                .min(wave_buf.samples.len());
                            if win_hi > win_lo + 64 {
                                self.extract_short_window_transient(
                                    &wave_buf.samples[win_lo..win_hi],
                                )
                                .map(|transient_wave| {
                                    Arc::new(PreparedTransient {
                                        transient_wave,
                                        source_offset_sec: src_offset_sec - (win_lo as f64 / sr_f),
                                        vel,
                                        new_con_sec: resampled.new_con,
                                    })
                                })
                            } else {
                                None
                            }
                        }
                        Err(_) => None,
                    },
                }
            }
        } else {
            None
        };

        Ok(PreparedNote {
            mel_render,
            f0_render,
            pitch_render,
            a_mod_pitch,
            t_mel: resampled.t_mel,
            new_start: resampled.new_start,
            new_end: resampled.new_end,
            cut_l: resampled.cut_l,
            cut_r: resampled.cut_r,
            scale: features.scale,
            p_gain: 1.0,
            p_strength,
            volume: job.volume,
            a_mod: job.flags.a_mod(),
            hg: job.flags.hg(),
            fry_ctx,
            fingerprint: self.sidecar_fingerprint(),
            style_ctrl: self.build_note_style_ctrl(&job.flags),
            gender_ctrl: if self.neural_pitch_formant_enabled() {
                (job.flags.gender() as f32 / 100.0).clamp(-1.0, 1.0)
            } else {
                0.0
            },
            anchor_start_sec: resampled.anchor_start_sec,
            anchor_end_sec: resampled.anchor_end_sec,
            sustain_edit_start_sec: if job.flags.he_loop() {
                None
            } else {
                resampled.sustain_edit_start_sec
            },
            hd: if self.neural_style_for_flags(&job.flags) {
                job.flags.hd()
            } else {
                0
            },
            source_id: compute_source_sample_id(&job.in_file),
            transient_restore,
        })
    }

    fn synthesize_and_save(
        &self,
        job: &ResampleJob,
        features: &CachedFeatures,
    ) -> Result<(usize, f64, f64), ResampleError> {
        let mut prepared = self.build_prepared_note(job, features)?;

        let t_synth0 = Instant::now();
        let n_frames = prepared.mel_render.ncols();
        let mut mel_work: Cow<'_, Array2<f32>> = Cow::Borrowed(prepared.mel_render.as_ref());
        let mut f0_work: Vec<f32> = if prepared.f0_render.len() == n_frames {
            prepared.f0_render.clone()
        } else {
            let mut v = vec![0.0_f32; n_frames];
            let copy_n = prepared.f0_render.len().min(n_frames);
            v[..copy_n].copy_from_slice(&prepared.f0_render[..copy_n]);
            v
        };
        let mut single_growl_sub: Option<Array2<f32>> = None;
        let mut single_edit_mask: Option<Vec<f32>> = None;

        // 0. Run Single-Note Scheme-2 `PitchFormantSession` FIRST to re-align wide pitch-shift
        //    harmonic combs onto `f0_work` and apply sibilant-safe nonlinear `g` formant shifts!
        if self.neural_pitch_formant_enabled() && n_frames > 0 {
            let g_vec = vec![prepared.gender_ctrl; n_frames];
            match self
                .onnx
                .run_pitch_formant(mel_work.view(), &f0_work, &g_vec)
            {
                Ok(aligned) => {
                    mel_work = Cow::Owned(aligned);
                }
                Err(err) => {
                    tracing::warn!(
                        "Single-note PitchFormant fallback to base Mel ({n_frames} frames): {err}"
                    );
                }
            }
        }

        // 1. Run Single-Note Scheme-1 `SustainCoartSession` SECOND on neutral Mel (before StyleAdapter
        //    so 8-15s sustained tails never wash out `Ht/Ho/Hr/HG` vocal style flags!)
        if self.neural_sustain_enabled() && prepared.t_mel.len() == n_frames && n_frames > 0 {
            if let Some(edit_s) = prepared.sustain_edit_start_sec {
                let mut raw_edit = vec![0.0_f32; n_frames];
                for (j, &tm) in prepared.t_mel.iter().enumerate() {
                    if tm >= edit_s && tm <= prepared.new_end && f0_work[j] >= 45.0 {
                        raw_edit[j] = 1.0;
                    }
                }
                if raw_edit.iter().any(|&m| m > 0.5) {
                    const HANN_7: [f32; 7] =
                        [0.0, 0.0732233, 0.25, 0.3535534, 0.25, 0.0732233, 0.0];
                    let mut edit_mask = vec![0.0_f32; n_frames];
                    let mut anchor_mask = vec![0.0_f32; n_frames];
                    for (j, &tm) in prepared.t_mel.iter().enumerate() {
                        let mut sm = 0.0_f32;
                        for (k, &hk) in HANN_7.iter().enumerate() {
                            let idx = (j as isize + k as isize - 3).clamp(0, n_frames as isize - 1)
                                as usize;
                            sm += raw_edit[idx] * hk;
                        }
                        edit_mask[j] = (raw_edit[j] * 0.85).max(sm).clamp(0.0, 1.0);
                        if f0_work[j] >= 45.0
                            && edit_mask[j] < 0.03
                            && tm >= prepared.anchor_start_sec
                            && tm <= prepared.anchor_end_sec + 0.008
                        {
                            anchor_mask[j] = 1.0;
                        }
                    }
                    if !anchor_mask.iter().any(|&a| a > 0.5) {
                        for (j, &tm) in prepared.t_mel.iter().enumerate() {
                            if f0_work[j] >= 45.0
                                && edit_mask[j] < 0.03
                                && tm >= prepared.anchor_start_sec
                            {
                                anchor_mask[j] = 1.0;
                            }
                        }
                    }
                    match self.onnx.run_sustain_coart(
                        mel_work.view(),
                        &f0_work,
                        &edit_mask,
                        &anchor_mask,
                    ) {
                        Ok(refined) => {
                            mel_work = Cow::Owned(refined);
                            single_edit_mask = Some(edit_mask);
                        }
                        Err(err) => {
                            tracing::warn!(
                                "Single-note SustainCoart fallback to coarse Mel ({n_frames} frames): {err}"
                            );
                        }
                    }
                }
            }
        }

        // 2. Run Single-Note Scheme-3 `StyleAdapterSession` SECOND so `Ht/Ho/Hr/HG` (and per-frame
        //    `Hd` dynamic expression modulation) apply across the entire sustained note and
        //    `growl_sub` aligns 1:1 with the final Mel!
        if self.config.neural_style_adapter
            && self.onnx.has_style_adapter()
            && (prepared.style_ctrl.iter().any(|&v| v.abs() > 1e-4) || prepared.hd != 0)
            && n_frames > 0
        {
            let dyn_hd = if prepared.hd == 0 {
                0.0
            } else {
                (prepared.hd.clamp(-100, 100) as f32 / 100.0).clamp(-1.0, 1.0)
            };
            let ctrl_mat = build_single_note_style_ctrl_matrix(
                prepared.style_ctrl,
                dyn_hd,
                &prepared.pitch_render,
                &prepared.t_mel,
                prepared.new_start,
                prepared.new_end,
                prepared.volume,
                self.config.hop_size,
                self.config.sample_rate,
                n_frames,
            );
            if ctrl_mat.iter().any(|&v| v.abs() > 1e-4) {
                match self
                    .onnx
                    .run_style_adapter(mel_work.view(), &f0_work, ctrl_mat.view())
                {
                    Ok((styled, gr_sub)) => {
                        mel_work = Cow::Owned(styled);
                        if prepared.hg > 0 {
                            single_growl_sub = Some(gr_sub);
                        }
                    }
                    Err(err) => {
                        tracing::warn!(
                            "Single-note StyleAdapter fallback to unstyled Mel ({n_frames} frames): {err}"
                        );
                    }
                }
            }
        }

        // 3. Inject deterministic, zero-mean physiological 1/f micro-wander & breath/glottal shimmer
        if let Some(ref em) = single_edit_mask {
            hifi_onnx::apply_physiological_sustain_vitality(mel_work.to_mut(), &mut f0_work, em);
        }

        let wav_con = self.onnx.run_vocoder(mel_work.view(), &f0_work)?;

        let mut render = if wav_con.is_empty() {
            Vec::new()
        } else {
            let cut_l = prepared.cut_l.min(wav_con.len().saturating_sub(1));
            let cut_r = prepared.cut_r.max(cut_l + 1).min(wav_con.len());
            wav_con[cut_l..cut_r].to_vec()
        };
        let synthesis_ms = t_synth0.elapsed().as_secs_f64() * 1000.0;

        let t_post0 = Instant::now();
        if prepared.a_mod != 0 {
            let thop = self.config.hop_size as f64 / self.config.sample_rate as f64;
            apply_amplitude_modulation(
                &mut render,
                prepared.a_mod,
                &prepared.a_mod_pitch,
                &prepared.t_mel,
                thop,
                prepared.new_start,
                prepared.new_end,
            );
        }

        apply_scale_inverse(&mut render, features.scale);

        if self.config.transient_restore {
            if let Some(ref tr) = prepared.transient_restore {
                let align = TransientAlignment {
                    sample_rate: self.config.sample_rate,
                    source_offset_sec: tr.source_offset_sec,
                    vel: tr.vel,
                    render_start_sec: prepared.new_start,
                    new_con_sec: tr.new_con_sec,
                    t_mel: &prepared.t_mel,
                    f0_target: &f0_work,
                    gain_scale: 1.0,
                };
                inject_plosive_transient_in_place(
                    &mut render,
                    Some(tr.transient_wave.as_slice()),
                    &align,
                    &TransientRestoreConfig::default(),
                );
            }
        }

        if prepared.hg > 0 {
            if let Some(ref gr_sub) = single_growl_sub {
                let f_lo = (prepared.cut_l / self.config.hop_size).min(n_frames);
                let f_hi = prepared
                    .cut_r
                    .div_ceil(self.config.hop_size)
                    .clamp(f_lo, n_frames);
                if f_hi > f_lo {
                    let f0_sl = &f0_work[f_lo..f_hi];
                    let g2: Vec<f32> = gr_sub.slice(ndarray::s![0, f_lo..f_hi]).to_vec();
                    let g3: Vec<f32> = gr_sub.slice(ndarray::s![1, f_lo..f_hi]).to_vec();
                    let gam: Vec<f32> = gr_sub.slice(ndarray::s![2, f_lo..f_hi]).to_vec();
                    render = apply_neural_subharmonic_growl(
                        &render,
                        self.config.sample_rate,
                        self.config.hop_size,
                        f0_sl,
                        &g2,
                        &g3,
                        &gam,
                    );
                } else {
                    render = apply_hg_growl(&render, self.config.sample_rate, prepared.hg);
                }
            } else {
                render = apply_hg_growl(&render, self.config.sample_rate, prepared.hg);
            }
        }

        if self.config.wave_norm {
            if let Some(p_strength) = job.flags.p_strength() {
                if p_strength > 0 {
                    let rms_before = rms_energy(&render);
                    render = loudness_norm_fast(
                        &render,
                        self.config.sample_rate,
                        LoudnessNormOptions {
                            target_loudness: -16.0,
                            strength: p_strength as f64,
                            trim_silence: self.config.trim_silence,
                            silence_threshold: self.config.silence_threshold as f64,
                            exclude_tail_pad_in_measure: true,
                            ..LoudnessNormOptions::default()
                        },
                    )
                    .map_err(|e| ResampleError::Internal(e.to_string()))?;
                    let rms_after = rms_energy(&render);
                    if rms_before > 1e-9 {
                        prepared.p_gain = (rms_after / rms_before).clamp(0.01, 100.0);
                    }
                }
            }
        }

        if let Some(ref ctx) = prepared.fry_ctx {
            apply_lf_vocal_fry_in_place(&mut render, Some(ctx), self.config.sample_rate);
        }

        apply_volume_and_peak_limit(&mut render, job.volume, self.config.peak_limit as f64);

        let output_samples = render.len();
        let out_path = Path::new(&job.out_file);
        {
            let out_lock = self.cache_manager.get_lock(out_path);
            let _out_guard = out_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.backfill_shared.bump_generation(out_path);
            let out_buf = AudioBuffer::new(render, self.config.sample_rate, 1);
            write_wav(out_path, &out_buf).map_err(|e| ResampleError::Internal(e.to_string()))?;

            // Keep prepared note in L1 RAM (never write .melos sidecar on single-note POST /) so
            // POSIX UnixWavtool can still splice in Mel domain without polluting E2E output folders.
            let mut cache = self
                .note_prep_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            cache.insert(out_path, Arc::new(prepared), false);
        }

        let postprocess_ms = t_post0.elapsed().as_secs_f64() * 1000.0;
        Ok((output_samples, synthesis_ms, postprocess_ms))
    }

    fn resolve_wavtool_step_kind(
        &self,
        req: &WavtoolStepRequest,
    ) -> Result<PhraseStepKind, ResampleError> {
        let trimmed_in = req.input_file.trim();
        if trimmed_in.is_empty() || is_null_output(trimmed_in) {
            return Ok(PhraseStepKind::Silence);
        }

        let input_path = Path::new(trimmed_in);
        let sidecar = note_sidecar_path(input_path);
        let expected_fp = self.sidecar_fingerprint();

        if req.force_direct_audio {
            let in_lock = self.cache_manager.get_lock(input_path);
            let _in_guard = in_lock.lock().unwrap_or_else(|e| e.into_inner());
            {
                let mut cache = self
                    .note_prep_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                cache.remove(input_path);
            }
            if sidecar.exists() {
                let _ = fs::remove_file(&sidecar);
            }
            let resolved = resolve_audio_path(input_path).map_err(|e| match e {
                AudioError::FileNotFound(_) => {
                    ResampleError::InputNotFound(input_path.display().to_string())
                }
                other => ResampleError::Internal(other.to_string()),
            })?;
            return Ok(PhraseStepKind::DirectAudio { wav_path: resolved });
        }

        let is_missing_or_stub = {
            let in_lock = self.cache_manager.get_lock(input_path);
            let _in_guard = in_lock.lock().unwrap_or_else(|e| e.into_inner());

            // 1. Check L1 RAM NotePrepCache
            {
                let mut cache = self
                    .note_prep_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if let Some((prepared, is_stub)) = cache.get(input_path) {
                    if prepared.fingerprint == expected_fp {
                        return Ok(PhraseStepKind::MelNote {
                            prepared,
                            note_out_file: is_stub.then(|| input_path.to_path_buf()),
                            needs_backfill: is_stub,
                        });
                    }
                    cache.remove(input_path);
                }
            }

            let is_stub = is_melos_stub_wav(input_path);

            // 2. Check sibling `<out_file>.melos` binary sidecar on disk (rejecting stale/mismatched sidecars)
            if is_sidecar_fresh_for_wav(input_path, &sidecar) || is_stub {
                match load_note_sidecar_with_fingerprint(&sidecar, Some(expected_fp)) {
                    Ok(Some(note)) => {
                        let prepared = Arc::new(note);
                        let needs_backfill = !input_path.is_file() || is_stub;
                        let mut cache = self
                            .note_prep_cache
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        cache.insert(input_path, Arc::clone(&prepared), needs_backfill);
                        return Ok(PhraseStepKind::MelNote {
                            prepared,
                            note_out_file: needs_backfill.then(|| input_path.to_path_buf()),
                            needs_backfill,
                        });
                    }
                    Ok(None) => {}
                    Err(err) => {
                        tracing::warn!(
                            "Ignoring incompatible/corrupt sidecar '{}': {err}",
                            sidecar.display()
                        );
                    }
                }
            } else if sidecar.exists() && !is_stub {
                tracing::info!(
                    "Removing stale .melos sidecar '{}' because '{}' was overwritten externally.",
                    sidecar.display(),
                    input_path.display()
                );
                let _ = fs::remove_file(&sidecar);
            }

            !input_path.is_file() || is_stub
        };

        // 3. Fallback: recover Mel+F0 directly from temp.bat resampler args only if WAV is missing or stub
        if is_missing_or_stub {
            if let Some(ref fallback_args) = req.fallback_resampler_args {
                let job = ResampleJob::from_raw_args(fallback_args)?;
                let (features, _, _, _) = self.get_features(&job)?;
                let prepared = Arc::new(self.build_prepared_note(&job, &features)?);
                let in_lock = self.cache_manager.get_lock(input_path);
                let _in_guard = in_lock.lock().unwrap_or_else(|e| e.into_inner());
                let is_stub = !input_path.is_file() || is_melos_stub_wav(input_path);
                let _ = save_note_sidecar(&sidecar, &prepared);
                let mut cache = self
                    .note_prep_cache
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                cache.insert(input_path, Arc::clone(&prepared), is_stub);
                return Ok(PhraseStepKind::MelNote {
                    prepared,
                    note_out_file: is_stub.then(|| input_path.to_path_buf()),
                    needs_backfill: is_stub,
                });
            }
        }

        // 4. External resampler WAV or OpenUtau `$direct=True` source WAV
        let resolved = resolve_audio_path(input_path).map_err(|e| match e {
            AudioError::FileNotFound(_) => {
                ResampleError::InputNotFound(input_path.display().to_string())
            }
            other => ResampleError::Internal(other.to_string()),
        })?;
        Ok(PhraseStepKind::DirectAudio { wav_path: resolved })
    }

    fn execute_phrase_synthesis(
        &self,
        output_path: &Path,
        steps: &[PhraseStepRecord],
        stats: &StatsCollector,
    ) -> Result<(usize, f64, f64), ResampleError> {
        let mut pf_ms = 0.0_f64;
        let mut style_ms = 0.0_f64;
        let mut sustain_ms = 0.0_f64;
        let mut voc_ms = 0.0_f64;
        let t_post_total0 = Instant::now();

        let use_pf = self.neural_pitch_formant_enabled();
        let use_style = self.config.neural_style_adapter && self.onnx.has_style_adapter();
        let use_sustain = self.neural_sustain_enabled();

        let mut pf_cb = |mel: ndarray::ArrayView2<f32>,
                         f0: &[f32],
                         g_ctrl: &[f32]|
         -> Result<Array2<f32>, String> {
            let t0 = Instant::now();
            let res = self
                .onnx
                .run_pitch_formant(mel, f0, g_ctrl)
                .map_err(|e| e.to_string())?;
            pf_ms += t0.elapsed().as_secs_f64() * 1000.0;
            Ok(res)
        };

        let mut style_cb = |mel: ndarray::ArrayView2<f32>,
                            f0: &[f32],
                            ctrl: ndarray::ArrayView2<f32>|
         -> Result<(Array2<f32>, Array2<f32>), String> {
            let t0 = Instant::now();
            let res = self
                .onnx
                .run_style_adapter(mel, f0, ctrl)
                .map_err(|e| e.to_string())?;
            style_ms += t0.elapsed().as_secs_f64() * 1000.0;
            Ok(res)
        };

        let mut sustain_cb = |mel: ndarray::ArrayView2<f32>,
                              f0: &[f32],
                              edit_m: &[f32],
                              anc_m: &[f32]|
         -> Result<Array2<f32>, String> {
            let t0 = Instant::now();
            let res = self
                .onnx
                .run_sustain_coart(mel, f0, edit_m, anc_m)
                .map_err(|e| e.to_string())?;
            sustain_ms += t0.elapsed().as_secs_f64() * 1000.0;
            Ok(res)
        };

        let hooks = PhraseNeuralHooks {
            pitch_formant: use_pf.then_some(&mut pf_cb as _),
            style_adapter: use_style.then_some(&mut style_cb as _),
            sustain_coart: use_sustain.then_some(&mut sustain_cb as _),
        };

        let is_null_out = is_null_output(&output_path.to_string_lossy());
        let mut vocode_outcome: Option<PhraseVocodeOutcome> = None;
        let incremental_ctx = (!is_null_out).then(|| PhraseIncrementalContext {
            cache: &self.phrase_patch_cache,
            output_path,
            enabled: self.config.incremental_vocoder,
            outcome: &mut vocode_outcome,
        });

        let rendered = synthesize_phrase_steps_with_neural_and_incremental(
            steps,
            self.config.n_mels,
            self.config.hop_size,
            self.config.sample_rate,
            self.config.peak_limit as f64,
            self.phrase_lufs_config(),
            hooks,
            incremental_ctx,
            |mel_view, f0| {
                let t0 = Instant::now();
                let wav = self
                    .onnx
                    .run_vocoder(mel_view, f0)
                    .map_err(|e| e.to_string())?;
                voc_ms += t0.elapsed().as_secs_f64() * 1000.0;
                Ok(wav)
            },
        )
        .map_err(ResampleError::Internal)?;

        match vocode_outcome {
            Some(PhraseVocodeOutcome::FullVocode { .. }) => stats.record_phrase_full_vocode(),
            Some(PhraseVocodeOutcome::IncrementalPatch { .. }) => {
                stats.record_phrase_incremental_patch();
            }
            Some(PhraseVocodeOutcome::ExactCacheHit { .. }) => {
                stats.record_phrase_exact_cache_hit();
            }
            None => {}
        }

        let synthesis_ms = pf_ms + style_ms + sustain_ms + voc_ms;

        let total_elapsed_ms = t_post_total0.elapsed().as_secs_f64() * 1000.0;
        let postprocess_ms = (total_elapsed_ms - synthesis_ms).max(0.0);

        let PhraseRenderResult {
            waveform,
            backfills,
        } = rendered;
        let output_samples = waveform.len();

        {
            let out_lock = self.cache_manager.get_lock(output_path);
            let _out_guard = out_lock.lock().unwrap_or_else(|e| e.into_inner());

            cleanup_legacy_whd_dat(output_path);
            if !is_null_output(&output_path.to_string_lossy()) {
                let out_buf = AudioBuffer::new(waveform, self.config.sample_rate, 1);
                write_wav(output_path, &out_buf)
                    .map_err(|e| ResampleError::Internal(e.to_string()))?;
            }
        }

        if !backfills.is_empty() {
            let mut seen = std::collections::HashSet::with_capacity(backfills.len());
            for (note_path, samples) in backfills {
                if !seen.insert(normalize_path_key(&note_path)) {
                    continue;
                }
                let is_wav = note_path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("wav"));
                if !is_wav {
                    continue;
                }
                let expected_gen = self.backfill_shared.current_generation(&note_path);
                let task = BackfillTask {
                    note_path,
                    samples,
                    expected_gen,
                };
                if let Some(ref tx) = self.backfill_tx {
                    {
                        let mut p = self
                            .backfill_shared
                            .pending
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        *p += 1;
                    }
                    if let Err(send_err) = tx.send(task) {
                        {
                            let mut p = self
                                .backfill_shared
                                .pending
                                .lock()
                                .unwrap_or_else(|e| e.into_inner());
                            *p = p.saturating_sub(1);
                            if *p == 0 {
                                self.backfill_shared.cv.notify_all();
                            }
                        }
                        execute_fenced_backfill(
                            send_err.0,
                            self.config.sample_rate,
                            &self.cache_manager,
                            &self.note_prep_cache,
                            &self.backfill_shared,
                        );
                    }
                } else {
                    execute_fenced_backfill(
                        task,
                        self.config.sample_rate,
                        &self.cache_manager,
                        &self.note_prep_cache,
                        &self.backfill_shared,
                    );
                }
            }
        }

        Ok((output_samples, synthesis_ms, postprocess_ms))
    }
}

impl ResampleEngine for RealResampleEngine {
    fn resample(&self, raw_args: &[String], stats: &StatsCollector) -> Result<(), ResampleError> {
        let t0 = Instant::now();
        let job = ResampleJob::from_raw_args(raw_args)?;

        let t_feat0 = Instant::now();
        let (features, cache_hit, hnsep_cache_hit, input_samples) = self.get_features(&job)?;
        let feature_ms = t_feat0.elapsed().as_secs_f64() * 1000.0;

        if is_null_output(&job.out_file) {
            tracing::info!("Null output file. Skipping...");
            return Ok(());
        }

        let (output_samples, synthesis_ms, postprocess_ms) =
            self.synthesize_and_save(&job, &features)?;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let note_name = job
            .in_file
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("note")
            .to_string();

        stats.record(ResampleStats::success(
            note_name,
            feature_ms,
            synthesis_ms,
            postprocess_ms,
            total_ms,
            cache_hit,
            hnsep_cache_hit,
            input_samples,
            output_samples,
        ));
        Ok(())
    }

    fn prepare_phrase_note(
        &self,
        raw_args: &[String],
        stats: &StatsCollector,
    ) -> Result<(), ResampleError> {
        let t0 = Instant::now();
        let job = ResampleJob::from_raw_args(raw_args)?;
        if is_null_output(&job.out_file) {
            tracing::info!("Null output file in /phrase/prepare. Skipping...");
            return Ok(());
        }

        let out_path = Path::new(&job.out_file);
        let sidecar = note_sidecar_path(out_path);
        let args_hash = compute_resampler_args_hash(raw_args);
        let expected_fp = self.sidecar_fingerprint();

        // Fast-path L1 hit from Step-0 `POST /phrase/prefetch` (verified by exact 13-arg FNV-1a hash)
        let prefetched_hit = {
            let mut cache = self
                .note_prep_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            cache
                .take_prefetched(out_path, args_hash)
                .filter(|p| p.fingerprint == expected_fp)
        };

        let (prepared, feature_ms, cache_hit, hnsep_cache_hit, input_samples) =
            if let Some(hit) = prefetched_hit {
                (hit, 0.0, true, false, 0)
            } else {
                let t_feat0 = Instant::now();
                let (features, c_hit, h_hit, in_samp) = self.get_features(&job)?;
                let f_ms = t_feat0.elapsed().as_secs_f64() * 1000.0;
                let prep = Arc::new(self.build_prepared_note(&job, &features)?);
                (prep, f_ms, c_hit, h_hit, in_samp)
            };

        let t_prep0 = Instant::now();
        {
            let out_lock = self.cache_manager.get_lock(out_path);
            let _out_guard = out_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.backfill_shared.bump_generation(out_path);
            // Write `.melos` sidecar FIRST so an interrupted prepare never leaves a silent stub WAV without a sidecar.
            save_note_sidecar(&sidecar, &prepared)
                .map_err(|e| ResampleError::Internal(e.to_string()))?;
            if let Err(err) = write_stub_wav(out_path, self.config.sample_rate) {
                let _ = fs::remove_file(&sidecar);
                return Err(ResampleError::Internal(err));
            }
            let mut cache = self
                .note_prep_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            cache.insert(out_path, prepared, true);
        }

        let postprocess_ms = t_prep0.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let note_name = job
            .in_file
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("note");
        stats.record(ResampleStats::success(
            format!("prep:{note_name}"),
            feature_ms,
            0.0,
            postprocess_ms,
            total_ms,
            cache_hit,
            hnsep_cache_hit,
            input_samples,
            0,
        ));
        Ok(())
    }

    fn process_wavtool_step(
        &self,
        req: WavtoolStepRequest,
        stats: &StatsCollector,
    ) -> Result<(), ResampleError> {
        let t0 = Instant::now();
        let output_path = validate_phrase_output_path(&req.output_file)?;
        validate_step_timing(req.stp_ms, req.dur_ms)?;
        let envelope = WavtoolEnvelope::parse(&req.envelope).map_err(ResampleError::BadInput)?;
        let kind = match self.resolve_wavtool_step_kind(&req) {
            Ok(k) => k,
            Err(ResampleError::InputNotFound(missing)) => {
                tracing::warn!(
                    "Wavtool input WAV not found ('{missing}'); substituting {:.1}ms silence step so phrase renders cleanly.",
                    req.dur_ms
                );
                PhraseStepKind::Silence
            }
            Err(err) if req.expected_steps.is_some_and(|exp| exp > 1) => {
                tracing::warn!(
                    "Wavtool step input failed in multi-note batch ({err}); substituting {:.1}ms silence step.",
                    req.dur_ms
                );
                PhraseStepKind::Silence
            }
            Err(err) => return Err(err),
        };
        let step = PhraseStepRecord {
            kind,
            stp_ms: req.stp_ms,
            dur_ms: req.dur_ms,
            envelope,
        };

        let session_arc = {
            let mut store = self
                .phrase_sessions
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            store.get_or_create(&output_path, req.batch_id)
        };

        let (snapshot_steps, should_synthesize) = {
            let mut session = session_arc.lock().unwrap_or_else(|e| e.into_inner());
            let batch_changed = req.batch_id.is_some() && session.batch_id != req.batch_id;
            if !batch_changed
                && session.has_seen_request_id(req.request_id)
                && (!session.committed || output_path.exists())
            {
                return Ok(());
            }

            let same_batch = req.batch_id.is_some() && session.batch_id == req.batch_id;
            let stale_timeout = if same_batch {
                Duration::from_secs(600)
            } else {
                Duration::from_secs(30)
            };
            let stale_uncommitted = !session.steps.is_empty()
                && !session.committed
                && session.last_touched.elapsed() > stale_timeout;
            let repeat_committed_batch = session.committed
                && session.steps.is_empty()
                && req.batch_id.is_some()
                && session.batch_id == req.batch_id;
            let output_missing_restart = if req.batch_id.is_none() {
                !session.steps.is_empty()
                    && (!output_path.exists()
                        || (session.last_written_output_sig.is_some()
                            && stat_sig(&output_path) != session.last_written_output_sig))
            } else {
                session.committed && !output_path.exists()
            };
            if batch_changed
                || stale_uncommitted
                || repeat_committed_batch
                || output_missing_restart
            {
                session.reset(req.batch_id);
            }
            if session.steps.is_empty() && req.batch_id.is_none() {
                if let Some(prefix) = take_active_standalone_cursor(&output_path) {
                    if let Ok(mut existing_buf) =
                        read_wav_with_target_rate(&output_path, Some(self.config.sample_rate))
                    {
                        // Restore unquantized 32-bit float overlap tail from `MWCURS03` when rates match.
                        if prefix.sample_rate == self.config.sample_rate
                            && existing_buf.samples.len() == prefix.total_samples
                            && !prefix.tail_f32.is_empty()
                            && prefix.tail_f32.len() <= existing_buf.samples.len()
                        {
                            let tail_start = existing_buf.samples.len() - prefix.tail_f32.len();
                            existing_buf.samples[tail_start..].copy_from_slice(&prefix.tail_f32);
                        }
                        session.attempted_steps += prefix.steps_done as usize;
                        session.steps.push(PhraseStepRecord {
                            kind: PhraseStepKind::PreRenderedAudio {
                                samples: Arc::new(existing_buf.samples),
                            },
                            stp_ms: 0.0,
                            dur_ms: prefix.cursor_ms,
                            envelope: WavtoolEnvelope::default(),
                        });
                    }
                }
            }
            if session.steps.len() >= MAX_PHRASE_STEPS {
                return Err(ResampleError::BadInput(format!(
                    "Phrase step count exceeds limit ({MAX_PHRASE_STEPS})"
                )));
            }
            if session.batch_id.is_none() {
                session.batch_id = req.batch_id;
            }
            session.last_touched = Instant::now();
            session.record_request_id(req.request_id);
            session.attempted_steps += 1;
            session.steps.push(step);

            let final_commit = req.commit
                || req.expected_steps.is_some_and(|exp| {
                    session.steps.len() >= exp || session.attempted_steps >= exp
                });
            let should_synth = final_commit || req.expected_steps.is_none();
            if final_commit {
                session.committed = true;
            }
            let cloned = if should_synth {
                let out = session.steps.clone();
                if final_commit {
                    session.steps.clear();
                }
                out
            } else {
                Vec::new()
            };
            (cloned, should_synth)
        };

        if should_synthesize {
            let (output_samples, synthesis_ms, postprocess_ms) =
                self.execute_phrase_synthesis(&output_path, &snapshot_steps, stats)?;
            if req.batch_id.is_none() {
                let mut session = session_arc.lock().unwrap_or_else(|e| e.into_inner());
                session.last_written_output_sig = stat_sig(&output_path);
            }
            let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let out_name = output_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("phrase");
            stats.record(ResampleStats::success(
                format!("phrase:{out_name}"),
                0.0,
                synthesis_ms,
                postprocess_ms,
                total_ms,
                false,
                false,
                snapshot_steps.len(),
                output_samples,
            ));
        }

        Ok(())
    }

    fn render_phrase_batch(
        &self,
        req: PhraseBatchRequest,
        stats: &StatsCollector,
    ) -> Result<(), ResampleError> {
        let t0 = Instant::now();
        let output_path = validate_phrase_output_path(&req.output_file)?;
        if req.notes.len() > MAX_PHRASE_STEPS {
            return Err(ResampleError::BadInput(format!(
                "Phrase batch note count {} exceeds limit ({MAX_PHRASE_STEPS})",
                req.notes.len()
            )));
        }
        let mut steps = Vec::with_capacity(req.notes.len());
        let mut cache_hits = 0usize;
        let mut cursor_ms = 0.0_f64;
        let mut max_end_ms = 0.0_f64;

        let t_feat0 = Instant::now();
        for (idx, note) in req.notes.into_iter().enumerate() {
            validate_step_timing(note.stp_ms, note.dur_ms)?;
            let envelope =
                WavtoolEnvelope::parse(&note.envelope).map_err(ResampleError::BadInput)?;
            let ovr = if envelope.ovr_ms.is_finite() {
                envelope.ovr_ms
            } else {
                0.0
            };
            let start_ms = if idx == 0 {
                0.0
            } else {
                (cursor_ms - ovr).max(0.0)
            };
            cursor_ms = start_ms + note.dur_ms;
            if cursor_ms > max_end_ms {
                max_end_ms = cursor_ms;
            }
            if max_end_ms > MAX_PHRASE_DURATION_MS {
                return Err(ResampleError::BadInput(format!(
                    "Phrase duration {:.1} ms exceeds safety limit ({:.1} ms)",
                    max_end_ms, MAX_PHRASE_DURATION_MS
                )));
            }
            let kind = if note.is_silence {
                PhraseStepKind::Silence
            } else if let Some(ref raw_args) = note.resampler_args {
                let job = ResampleJob::from_raw_args(raw_args)?;
                let (features, hit, _, _) = self.get_features(&job)?;
                if hit {
                    cache_hits += 1;
                }
                let prepared = Arc::new(self.build_prepared_note(&job, &features)?);
                PhraseStepKind::MelNote {
                    prepared,
                    note_out_file: None,
                    needs_backfill: false,
                }
            } else if let Some(ref wav_file) = note.wav_file {
                let resolved = resolve_audio_path(Path::new(wav_file)).map_err(|e| match e {
                    AudioError::FileNotFound(_) => ResampleError::InputNotFound(wav_file.clone()),
                    other => ResampleError::Internal(other.to_string()),
                })?;
                PhraseStepKind::DirectAudio { wav_path: resolved }
            } else {
                PhraseStepKind::Silence
            };
            steps.push(PhraseStepRecord {
                kind,
                stp_ms: note.stp_ms,
                dur_ms: note.dur_ms,
                envelope,
            });
        }
        let feature_ms = t_feat0.elapsed().as_secs_f64() * 1000.0;

        let (output_samples, synthesis_ms, postprocess_ms) =
            self.execute_phrase_synthesis(&output_path, &steps, stats)?;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let out_name = output_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("phrase");
        stats.record(ResampleStats::success(
            format!("batch:{out_name}"),
            feature_ms,
            synthesis_ms,
            postprocess_ms,
            total_ms,
            cache_hits == steps.len() && !steps.is_empty(),
            false,
            steps.len(),
            output_samples,
        ));
        Ok(())
    }

    fn prefetch_phrase_note(&self, raw_args: &[String]) -> Result<(), ResampleError> {
        let job = ResampleJob::from_raw_args(raw_args)?;
        if is_null_output(&job.out_file) {
            return Ok(());
        }
        let out_path = Path::new(&job.out_file);
        if out_path.is_file() && !is_melos_stub_wav(out_path) {
            return Ok(());
        }
        let args_hash = compute_resampler_args_hash(raw_args);
        {
            let mut cache = self
                .note_prep_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if cache.get(out_path).is_some() || cache.has_prefetched(out_path, args_hash) {
                return Ok(());
            }
        }

        let (features, _, _, _) = self.get_features(&job)?;
        let prepared = Arc::new(self.build_prepared_note(&job, &features)?);
        let mut cache = self
            .note_prep_cache
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if cache.get(out_path).is_none() {
            cache.insert_prefetched(out_path, args_hash, prepared);
        }
        Ok(())
    }

    fn pending_background_tasks(&self) -> usize {
        *self
            .backfill_shared
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    fn flush_background_tasks(&self) {
        let mut pending = self
            .backfill_shared
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        while *pending > 0 {
            let (guard, timeout) = self
                .backfill_shared
                .cv
                .wait_timeout(pending, Duration::from_secs(10))
                .unwrap_or_else(|e| e.into_inner());
            pending = guard;
            if timeout.timed_out() {
                break;
            }
        }
    }
}
