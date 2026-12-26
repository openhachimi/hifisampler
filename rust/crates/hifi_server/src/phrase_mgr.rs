//! Phrase-level continuous Mel+F0 synthesis manager, `MELOSNT2` note sidecar I/O,
//! bounded L1 `NotePrepCache`, and session-isolated `PhraseSessionStore`.

use crate::incremental_phrase::{
    compute_pre_neural_frame_hashes, synthesize_phrase_waveform_incremental_with_hashes,
    PhraseIncrementalContext, PhraseVocodeOutcome, NEURAL_RF_MARGIN_FRAMES,
};
use hifi_core::audio::{read_wav_raw, read_wav_with_target_rate, write_wav, AudioBuffer};
use hifi_core::cache::{rename_with_retry, stat_sig, StatSig};
use hifi_core::wavtool::{
    compute_voicing_gated_phase_lag, mix_note_with_adaptive_crossfade,
    render_note_with_segmented_envelope, transparent_soft_clip, StandaloneWavtoolConfig,
    WavtoolEnvelope, SOFT_CLIP_THRESHOLD,
};
use hifi_dsp::{
    build_spliced_phrase_mel_and_f0_with_options, inject_plosive_transient_in_place,
    layout_phrase_timeline, mel_island_head_tail, PhraseNoteMelSlice, PhraseSpliceOptions,
    PhraseTimelineItem, TransientAlignment, TransientRestoreConfig, PHRASE_PAD_FRAMES,
};
use hifi_effects::{
    apply_hg_growl_curve, apply_lf_vocal_fry_in_place, apply_lookahead_peak_limit,
    apply_neural_subharmonic_growl, apply_volume_and_peak_limit, gradient_1d_uniform,
    interp_1d_clamped, FryExcitationResult,
};
use hifi_lufs::{compute_lufs_target_gain, LoudnessNormOptions};
use ndarray::{Array2, ArrayView2};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use uuid::Uuid;

pub const MELOS_NOTE_MAGIC: &[u8; 8] = b"MELOSNT2";
pub const MELOS_NOTE_VERSION: u32 = 2;
const MAX_SIDECAR_MELS: usize = 512;
const MAX_SIDECAR_FRAMES: usize = 262_144;
const MAX_SIDECAR_MEL_ELEMENTS: usize = 16_777_216;
const MAX_SIDECAR_CUT_SAMPLES: usize = 84_672_000;
pub const MAX_PHRASE_DURATION_MS: f64 = 1_800_000.0;

const MAX_NOTE_PREP_RAM_ITEMS: usize = 512;
const MAX_ACTIVE_PHRASE_SESSIONS: usize = 64;
const PHRASE_SESSION_TTL: Duration = Duration::from_secs(600);
const STUB_WAV_SAMPLE_COUNT: usize = 64;

/// Acoustic configuration fingerprint embedded in `MELOSNT2` sidecars so server config changes
/// (`sample_rate`, `hop_size`, `origin_hop_size`, `n_mels`, `n_fft`) automatically invalidate stale sidecars.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SidecarConfigFingerprint {
    pub sample_rate: u32,
    pub hop_size: u32,
    pub origin_hop_size: u32,
    pub n_mels: u32,
    pub n_fft: u32,
    /// Active engine mode bitmask (`bit0=loop_mode_cfg, bit1=neural_sustain, bit2=neural_style,
    /// bit3=neural_pitch_formant, bit4=intra_vb_anchor, bit5=transient_restore`, max 7 bits)
    /// stored in `flags_buf[3] >> 1` so toggling modes automatically invalidates stale sidecars.
    pub mode_bits: u8,
    /// FNV-1a 32-bit hash of the active HN-SEP cache tag (`0` for default Melos 3-way `""`),
    /// stored in the trailing extension block so switching HN-SEP models invalidates stale sidecars
    /// without breaking 7-bit `mode_bits` or v0.6.0 default-model sidecar compatibility.
    pub hnsep_tag_hash: u32,
}

impl Default for SidecarConfigFingerprint {
    fn default() -> Self {
        Self {
            sample_rate: 44_100,
            hop_size: 512,
            origin_hop_size: 128,
            n_mels: 128,
            n_fft: 2048,
            mode_bits: 0,
            hnsep_tag_hash: 0,
        }
    }
}

/// Deterministic FNV-1a 32-bit hash for HN-SEP cache tags (`""` maps to `0` for v0.6.0 parity).
pub fn hnsep_tag_fingerprint_hash(tag: &str) -> u32 {
    let t = tag.trim();
    if t.is_empty() {
        return 0;
    }
    let mut h: u32 = 0x811c_9dc5;
    for &b in t.as_bytes() {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    if h == 0 {
        1
    } else {
        h
    }
}

/// Post-vocoder loudness normalization & overlap coarticulation options applied in phrase synthesis.
#[derive(Debug, Clone, Copy)]
pub struct PhraseLufsConfig {
    pub wave_norm: bool,
    pub trim_silence: bool,
    pub silence_threshold: f64,
    pub coart_morph: bool,
}

impl Default for PhraseLufsConfig {
    fn default() -> Self {
        Self {
            wave_norm: true,
            trim_silence: true,
            silence_threshold: -52.0,
            coart_morph: true,
        }
    }
}

/// Returns sibling `<out_file>.melos` sidecar path (`res-xxxx.wav` -> `res-xxxx.wav.melos`),
/// matching OpenUtau's `DeleteCacheFiles()` prefix glob (`res-xxxx*`).
pub fn note_sidecar_path(out_file: &Path) -> PathBuf {
    let mut os = out_file.as_os_str().to_os_string();
    os.push(".melos");
    PathBuf::from(os)
}

fn lexical_clean_path(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut stack: Vec<Component<'_>> = Vec::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(stack.last(), Some(Component::Normal(_))) {
                    stack.pop();
                } else if !matches!(
                    stack.last(),
                    Some(Component::RootDir | Component::Prefix(_))
                ) {
                    stack.push(comp);
                }
            }
            other => stack.push(other),
        }
    }
    stack.iter().collect()
}

#[inline]
pub fn normalize_path_key(path: &Path) -> String {
    let raw = path.to_string_lossy();
    let trimmed = raw.trim().trim_matches('"');
    if cfg!(windows) {
        let mut s = trimmed.replace('/', "\\");
        if s.len() >= 8 && s.as_bytes()[..8].eq_ignore_ascii_case(br"\\?\unc\") {
            s = format!(r"\\{}", &s[8..]);
        } else if let Some(rest) = s.strip_prefix(r"\\?\") {
            s = rest.to_string();
        }
        lexical_clean_path(Path::new(&s))
            .to_string_lossy()
            .to_ascii_lowercase()
    } else {
        lexical_clean_path(Path::new(trimmed))
            .to_string_lossy()
            .into_owned()
    }
}

/// Computes a deterministic non-zero 64-bit FNV-1a identifier for a voicebank source audio path,
/// enabling same-source slur PCHIP expression coalescing across split notes.
#[inline]
pub fn compute_source_sample_id(in_file: &Path) -> u64 {
    let norm = normalize_path_key(in_file);
    if norm.is_empty() {
        return 0;
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in norm.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    if h == 0 {
        1
    } else {
        h
    }
}

/// Optional Route A plosive transient residual metadata carried in-memory on [`PreparedNote`]
/// for post-vocoder unvoiced consonant-head restoration (`t < new_con` and `f0_target < 45 Hz`).
#[derive(Debug, Clone)]
pub struct PreparedTransient {
    pub transient_wave: Arc<Vec<f32>>,
    pub source_offset_sec: f64,
    pub vel: f64,
    pub new_con_sec: f64,
}

/// Prepared acoustic payload for a single note without needing a prior GPU vocoder run.
#[derive(Debug, Clone)]
pub struct PreparedNote {
    /// Post-fry (if any) log-Mel matrix `[n_mels, n_frames]`.
    pub mel_render: Arc<Array2<f32>>,
    /// Post-fry (if any) F0 in Hz `[n_frames]`.
    pub f0_render: Vec<f32>,
    /// Effective MIDI pitch curve corresponding to `f0_render` `[n_frames]`.
    pub pitch_render: Arc<Vec<f64>>,
    /// Pre-fry MIDI pitch curve used for `A`-flag slope modulation `[n_frames]`.
    pub a_mod_pitch: Arc<Vec<f64>>,
    /// Frame timestamps in seconds `[n_frames]`.
    pub t_mel: Vec<f64>,
    pub new_start: f64,
    pub new_end: f64,
    pub cut_l: usize,
    pub cut_r: usize,
    pub scale: f64,
    pub p_gain: f64,
    /// Optional UTAU `P`-flag loudness normalization strength (`0..=100`) evaluated post-vocoder.
    /// `Some(1..=100)` measures LUFS on the synthesized note waveform; `Some(0)` disables `P` (`1.0`);
    /// `None` falls back to `p_gain`.
    pub p_strength: Option<u8>,
    pub volume: f64,
    pub a_mod: i32,
    pub hg: i32,
    pub fry_ctx: Option<FryExcitationResult>,
    pub fingerprint: SidecarConfigFingerprint,
    /// Normalized 5D vocal style controls `[ht, ho, hr, hb_delta, hg]` for `StyleAdapterSession`.
    pub style_ctrl: [f32; 5],
    /// Normalized UTAU gender control `g / 100.0` in `[-1..1]` for `PitchFormantSession`.
    pub gender_ctrl: f32,
    pub anchor_start_sec: f64,
    pub anchor_end_sec: f64,
    pub sustain_edit_start_sec: Option<f64>,
    /// Raw UTAU `Hd` dynamic expression coupling flag (`-100..=100`, default `0`).
    pub hd: i32,
    /// Deterministic 64-bit FNV-1a identifier of the underlying voicebank source WAV (`0` if unknown).
    pub source_id: u64,
    /// Optional in-memory Route A plosive transient residual for unvoiced consonant-head restoration.
    pub transient_restore: Option<Arc<PreparedTransient>>,
}

/// Binary `MELOSNT2` sidecar serialization errors.
#[derive(Debug)]
pub enum SidecarError {
    Io(io::Error),
    Invalid(String),
}

impl std::fmt::Display for SidecarError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SidecarError::Io(e) => write!(f, "Sidecar I/O error: {e}"),
            SidecarError::Invalid(msg) => write!(f, "Invalid MELOSNT2 sidecar: {msg}"),
        }
    }
}

impl From<io::Error> for SidecarError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

fn write_f32_slice<W: Write>(w: &mut W, data: &[f32]) -> io::Result<()> {
    for &v in data {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn write_f64_slice<W: Write>(w: &mut W, data: &[f64]) -> io::Result<()> {
    for &v in data {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn read_u32_le<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_i32_le<R: Read>(r: &mut R) -> io::Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}

fn read_u64_le<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_f64_le<R: Read>(r: &mut R) -> io::Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}

fn read_f32_vec<R: Read>(r: &mut R, len: usize) -> Result<Vec<f32>, SidecarError> {
    let byte_len = len
        .checked_mul(4)
        .ok_or_else(|| SidecarError::Invalid("f32 slice size overflow".into()))?;
    let mut buf = vec![0u8; byte_len];
    r.read_exact(&mut buf)?;
    let mut out = Vec::with_capacity(len);
    for &chunk in buf.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(chunk);
        if !v.is_finite() {
            return Err(SidecarError::Invalid(
                "Non-finite f32 value in sidecar".into(),
            ));
        }
        out.push(v);
    }
    Ok(out)
}

fn read_f64_vec<R: Read>(r: &mut R, len: usize) -> Result<Vec<f64>, SidecarError> {
    let byte_len = len
        .checked_mul(8)
        .ok_or_else(|| SidecarError::Invalid("f64 slice size overflow".into()))?;
    let mut buf = vec![0u8; byte_len];
    r.read_exact(&mut buf)?;
    let mut out = Vec::with_capacity(len);
    for &chunk in buf.as_chunks::<8>().0 {
        let v = f64::from_le_bytes(chunk);
        if !v.is_finite() {
            return Err(SidecarError::Invalid(
                "Non-finite f64 value in sidecar".into(),
            ));
        }
        out.push(v);
    }
    Ok(out)
}

/// Atomically writes `PreparedNote` to `<out_file>.melos` in `MELOSNT2` format.
pub fn save_note_sidecar(path: &Path, note: &PreparedNote) -> Result<(), SidecarError> {
    let n_mels = note.mel_render.nrows();
    let n_frames = note.mel_render.ncols();
    if n_frames != note.f0_render.len()
        || n_frames != note.pitch_render.len()
        || n_frames != note.t_mel.len()
        || n_frames != note.a_mod_pitch.len()
    {
        return Err(SidecarError::Invalid(
            "Inconsistent PreparedNote vector lengths".into(),
        ));
    }
    if note.cut_l > note.cut_r || note.cut_r > MAX_SIDECAR_CUT_SAMPLES {
        return Err(SidecarError::Invalid(format!(
            "Invalid cut bounds ({}..{})",
            note.cut_l, note.cut_r
        )));
    }

    let safe_dest = hifi_core::audio::to_os_long_path(path);
    if let Some(parent) = safe_dest.parent() {
        if !parent.as_os_str().is_empty() {
            let safe_parent = hifi_core::audio::to_os_long_path(parent);
            fs::create_dir_all(&safe_parent)?;
        }
    }

    let stem = safe_dest
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("note");
    let tmp_name = format!(".melos.{}.{}.tmp", stem, Uuid::new_v4().simple());
    let raw_tmp = match safe_dest.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.join(&tmp_name),
        _ => PathBuf::from(&tmp_name),
    };
    let tmp_path = hifi_core::audio::to_os_long_path(&raw_tmp).into_owned();

    struct TmpCleanup<'a>(&'a Path);
    impl<'a> Drop for TmpCleanup<'a> {
        fn drop(&mut self) {
            if self.0.exists() {
                let _ = fs::remove_file(self.0);
            }
        }
    }
    let cleanup = TmpCleanup(&tmp_path);

    {
        let file = File::create(&tmp_path)?;
        let mut w = BufWriter::new(file);
        w.write_all(MELOS_NOTE_MAGIC)?;
        w.write_all(&MELOS_NOTE_VERSION.to_le_bytes())?;
        w.write_all(&note.fingerprint.sample_rate.to_le_bytes())?;
        w.write_all(&note.fingerprint.hop_size.to_le_bytes())?;
        w.write_all(&note.fingerprint.origin_hop_size.to_le_bytes())?;
        w.write_all(&note.fingerprint.n_mels.to_le_bytes())?;
        w.write_all(&note.fingerprint.n_fft.to_le_bytes())?;
        w.write_all(&(n_mels as u32).to_le_bytes())?;
        w.write_all(&(n_frames as u32).to_le_bytes())?;
        w.write_all(&note.new_start.to_le_bytes())?;
        w.write_all(&note.new_end.to_le_bytes())?;
        w.write_all(&note.scale.to_le_bytes())?;
        w.write_all(&note.p_gain.to_le_bytes())?;
        w.write_all(&note.volume.to_le_bytes())?;
        w.write_all(&(note.cut_l as u64).to_le_bytes())?;
        w.write_all(&(note.cut_r as u64).to_le_bytes())?;
        w.write_all(&note.a_mod.to_le_bytes())?;
        w.write_all(&note.hg.to_le_bytes())?;

        let has_amod: u8 = if note.a_mod != 0 { 1 } else { 0 };
        let has_fry: u8 = if note.fry_ctx.is_some() { 1 } else { 0 };
        let p_strength_tag: u8 = match note.p_strength {
            None => 255,
            Some(v) => v.min(100),
        };
        let v03_meta_flag: u8 = 1 | ((note.fingerprint.mode_bits & 0x7F) << 1);
        w.write_all(&[has_amod, has_fry, p_strength_tag, v03_meta_flag])?;

        let mel_owned;
        let mel_slice = match note.mel_render.as_slice() {
            Some(s) => s,
            None => {
                mel_owned = note.mel_render.iter().copied().collect::<Vec<f32>>();
                &mel_owned
            }
        };
        write_f32_slice(&mut w, mel_slice)?;
        write_f32_slice(&mut w, &note.f0_render)?;
        write_f64_slice(&mut w, &note.pitch_render)?;
        write_f64_slice(&mut w, &note.t_mel)?;

        if has_amod != 0 {
            write_f64_slice(&mut w, &note.a_mod_pitch)?;
        }

        if let Some(ref fry) = note.fry_ctx {
            if fry.fry_env.len() != n_frames || fry.f0_eff.len() != n_frames {
                return Err(SidecarError::Invalid(
                    "FryExcitationResult vector lengths do not match n_frames".into(),
                ));
            }
            w.write_all(&fry.seed.to_le_bytes())?;
            w.write_all(&fry.new_start.to_le_bytes())?;
            w.write_all(&fry.new_end.to_le_bytes())?;
            write_f64_slice(&mut w, &fry.fry_env)?;
            write_f64_slice(&mut w, &fry.f0_eff)?;
        }

        // Trailing Melos v0.3/v0.4 neural metadata block (`flags_buf[3] & 1 == 1`: 48 bytes base + 12 bytes dynamic-expr ext)
        write_f32_slice(&mut w, &note.style_ctrl)?;
        w.write_all(&note.anchor_start_sec.to_le_bytes())?;
        w.write_all(&note.anchor_end_sec.to_le_bytes())?;
        let sustain_tag = note.sustain_edit_start_sec.unwrap_or(-1.0);
        w.write_all(&sustain_tag.to_le_bytes())?;
        w.write_all(&note.gender_ctrl.to_le_bytes())?;
        w.write_all(&note.hd.clamp(-100, 100).to_le_bytes())?;
        w.write_all(&note.source_id.to_le_bytes())?;
        w.write_all(&note.fingerprint.hnsep_tag_hash.to_le_bytes())?;
        w.flush()?;
    }

    rename_with_retry(&tmp_path, path)?;
    std::mem::forget(cleanup);
    Ok(())
}

/// Reads and validates a `PreparedNote` from `<out_file>.melos`, verifying `expected_fp` when supplied.
pub fn load_note_sidecar_with_fingerprint(
    path: &Path,
    expected_fp: Option<SidecarConfigFingerprint>,
) -> Result<Option<PreparedNote>, SidecarError> {
    let safe_path = hifi_core::audio::to_os_long_path(path);
    let file = match File::open(&safe_path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(SidecarError::Io(e)),
    };
    let file_len = file.metadata()?.len();
    let mut r = BufReader::new(file);

    let mut magic = [0u8; 8];
    if r.read_exact(&mut magic).is_err() || &magic != MELOS_NOTE_MAGIC {
        return Err(SidecarError::Invalid("Bad magic header".into()));
    }
    let version = read_u32_le(&mut r)?;
    if version != MELOS_NOTE_VERSION {
        return Err(SidecarError::Invalid(format!(
            "Unsupported version {version}"
        )));
    }
    let mut fingerprint = SidecarConfigFingerprint {
        sample_rate: read_u32_le(&mut r)?,
        hop_size: read_u32_le(&mut r)?,
        origin_hop_size: read_u32_le(&mut r)?,
        n_mels: read_u32_le(&mut r)?,
        n_fft: read_u32_le(&mut r)?,
        mode_bits: 0,
        hnsep_tag_hash: 0,
    };

    let n_mels = read_u32_le(&mut r)? as usize;
    let n_frames = read_u32_le(&mut r)? as usize;
    if n_mels == 0 || n_mels > MAX_SIDECAR_MELS || n_frames == 0 || n_frames > MAX_SIDECAR_FRAMES {
        return Err(SidecarError::Invalid(format!(
            "Invalid shape ({n_mels}, {n_frames})"
        )));
    }

    let new_start = read_f64_le(&mut r)?;
    let new_end = read_f64_le(&mut r)?;
    let scale = read_f64_le(&mut r)?;
    let p_gain = read_f64_le(&mut r)?;
    let volume = read_f64_le(&mut r)?;
    if !new_start.is_finite()
        || !new_end.is_finite()
        || new_end < new_start
        || !scale.is_finite()
        || scale <= 0.0
        || !p_gain.is_finite()
        || p_gain <= 0.0
        || !volume.is_finite()
    {
        return Err(SidecarError::Invalid(
            "Non-finite or invalid scalar metadata".into(),
        ));
    }

    let cut_l_u64 = read_u64_le(&mut r)?;
    let cut_r_u64 = read_u64_le(&mut r)?;
    if cut_l_u64 > cut_r_u64 || cut_r_u64 > (MAX_SIDECAR_CUT_SAMPLES as u64) {
        return Err(SidecarError::Invalid(format!(
            "Sidecar cut bounds ({cut_l_u64}..{cut_r_u64}) exceed safety limit"
        )));
    }
    let cut_l = cut_l_u64 as usize;
    let cut_r = cut_r_u64 as usize;
    let a_mod = read_i32_le(&mut r)?;
    let hg = read_i32_le(&mut r)?;

    let mut flags_buf = [0u8; 4];
    r.read_exact(&mut flags_buf)?;
    let has_amod = flags_buf[0] != 0;
    let has_fry = flags_buf[1] != 0;
    let has_v03_meta = (flags_buf[3] & 1) != 0;
    fingerprint.mode_bits = (flags_buf[3] >> 1) & 0x7F;
    if let Some(exp) = expected_fp {
        let header_match = fingerprint.sample_rate == exp.sample_rate
            && fingerprint.hop_size == exp.hop_size
            && fingerprint.origin_hop_size == exp.origin_hop_size
            && fingerprint.n_mels == exp.n_mels
            && fingerprint.n_fft == exp.n_fft
            && fingerprint.mode_bits == exp.mode_bits;
        if !header_match {
            return Err(SidecarError::Invalid(format!(
                "Sidecar acoustic fingerprint {:?} does not match server config {:?}",
                fingerprint, exp
            )));
        }
    }
    let p_strength = match flags_buf[2] {
        255 => None,
        v if v <= 100 => Some(v),
        other => {
            return Err(SidecarError::Invalid(format!(
                "Invalid sidecar p_strength byte {other}"
            )));
        }
    };

    let mel_len = n_mels
        .checked_mul(n_frames)
        .filter(|&len| len <= MAX_SIDECAR_MEL_ELEMENTS)
        .ok_or_else(|| SidecarError::Invalid("Mel shape exceeds safety limit".into()))?;
    let expected_bytes = (108u64)
        .checked_add((mel_len as u64).saturating_mul(4))
        .and_then(|n| n.checked_add((n_frames as u64).saturating_mul(20)))
        .and_then(|n| {
            if has_amod {
                n.checked_add((n_frames as u64).saturating_mul(8))
            } else {
                Some(n)
            }
        })
        .and_then(|n| {
            if has_fry {
                n.checked_add(20)
                    .and_then(|m| m.checked_add((n_frames as u64).saturating_mul(16)))
            } else {
                Some(n)
            }
        })
        .and_then(|n| {
            if has_v03_meta {
                n.checked_add(44)
            } else {
                Some(n)
            }
        })
        .ok_or_else(|| SidecarError::Invalid("Sidecar payload size overflow".into()))?;
    if file_len < expected_bytes {
        return Err(SidecarError::Invalid(format!(
            "Truncated sidecar: expected >= {expected_bytes} bytes, got {file_len}"
        )));
    }
    let mel_raw = read_f32_vec(&mut r, mel_len)?;
    let mel_render = Array2::from_shape_vec((n_mels, n_frames), mel_raw)
        .map_err(|e| SidecarError::Invalid(format!("Mel reshape error: {e}")))?;

    let f0_render = read_f32_vec(&mut r, n_frames)?;
    let pitch_render = Arc::new(read_f64_vec(&mut r, n_frames)?);
    let t_mel = read_f64_vec(&mut r, n_frames)?;

    let a_mod_pitch = if has_amod {
        Arc::new(read_f64_vec(&mut r, n_frames)?)
    } else {
        Arc::clone(&pitch_render)
    };

    let fry_ctx = if has_fry {
        let seed = read_u32_le(&mut r)?;
        let f_start = read_f64_le(&mut r)?;
        let f_end = read_f64_le(&mut r)?;
        if !f_start.is_finite() || !f_end.is_finite() {
            return Err(SidecarError::Invalid("Non-finite fry bounds".into()));
        }
        let fry_env = read_f64_vec(&mut r, n_frames)?;
        let f0_eff = read_f64_vec(&mut r, n_frames)?;
        Some(FryExcitationResult {
            mel_mod: mel_render.clone(),
            f0_mod: f0_render.clone(),
            fry_env,
            f0_eff,
            t_mel: t_mel.clone(),
            new_start: f_start,
            new_end: f_end,
            seed,
        })
    } else {
        None
    };

    let (
        style_ctrl,
        gender_ctrl,
        anchor_start_sec,
        anchor_end_sec,
        sustain_edit_start_sec,
        hd,
        source_id,
    ) = if has_v03_meta {
        let sc_vec = read_f32_vec(&mut r, 5)?;
        let mut sc = [0.0_f32; 5];
        sc.copy_from_slice(&sc_vec);
        let a_s = read_f64_le(&mut r)?;
        let a_e = read_f64_le(&mut r)?;
        let sus_raw = read_f64_le(&mut r)?;
        if !a_s.is_finite() || !a_e.is_finite() || !sus_raw.is_finite() {
            return Err(SidecarError::Invalid(
                "Non-finite v0.3 neural bounds".into(),
            ));
        }
        let g_ctrl = if file_len >= expected_bytes.saturating_add(4) {
            let mut g_buf = [0u8; 4];
            if r.read_exact(&mut g_buf).is_ok() {
                let g = f32::from_le_bytes(g_buf);
                if g.is_finite() {
                    g.clamp(-1.0, 1.0)
                } else {
                    0.0
                }
            } else {
                0.0
            }
        } else {
            0.0
        };
        let hd_val = if file_len >= expected_bytes.saturating_add(8) {
            read_i32_le(&mut r).map(|v| v.clamp(-100, 100)).unwrap_or(0)
        } else {
            0
        };
        let src_id = if file_len >= expected_bytes.saturating_add(16) {
            read_u64_le(&mut r).unwrap_or(0)
        } else {
            0
        };
        let hnsep_hash = if file_len >= expected_bytes.saturating_add(20) {
            read_u32_le(&mut r).unwrap_or(0)
        } else {
            0
        };
        fingerprint.hnsep_tag_hash = hnsep_hash;
        let sus = (sus_raw >= 0.0).then_some(sus_raw);
        (sc, g_ctrl, a_s, a_e, sus, hd_val, src_id)
    } else {
        (
            [0.0, 0.0, 0.0, 0.0, (hg.clamp(0, 100) as f32) / 100.0],
            0.0,
            new_start,
            (new_start + 0.20).min(new_end),
            None,
            0,
            0,
        )
    };

    if let Some(exp) = expected_fp {
        if fingerprint != exp {
            return Err(SidecarError::Invalid(format!(
                "Sidecar acoustic fingerprint {:?} does not match server config {:?}",
                fingerprint, exp
            )));
        }
    }

    Ok(Some(PreparedNote {
        mel_render: Arc::new(mel_render),
        f0_render,
        pitch_render,
        a_mod_pitch,
        t_mel,
        new_start,
        new_end,
        cut_l,
        cut_r,
        scale,
        p_gain,
        p_strength,
        volume,
        a_mod,
        hg,
        fry_ctx,
        fingerprint,
        style_ctrl,
        gender_ctrl,
        anchor_start_sec,
        anchor_end_sec,
        sustain_edit_start_sec,
        hd,
        source_id,
        transient_restore: None,
    }))
}

/// Reads and validates a `PreparedNote` from `<out_file>.melos` without config fingerprint constraint.
pub fn load_note_sidecar(path: &Path) -> Result<Option<PreparedNote>, SidecarError> {
    load_note_sidecar_with_fingerprint(path, None)
}

/// Writes a minimal valid 64-sample 16-bit mono PCM WAV stub cleanly for OpenUtau checks.
pub fn write_stub_wav(path: &Path, sample_rate: u32) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let stub = AudioBuffer::new(vec![0.0_f32; STUB_WAV_SAMPLE_COUNT], sample_rate, 1);
    write_wav(path, &stub).map_err(|e| e.to_string())
}

/// Returns `true` iff `path` is an exact 64-sample all-zero mono PCM stub written by Melos
/// (never misclassifying short non-zero external resampler WAVs).
pub fn is_melos_stub_wav(path: &Path) -> bool {
    let safe = hifi_core::audio::to_os_long_path(path);
    let Ok(meta) = fs::metadata(&safe) else {
        return false;
    };
    if !meta.is_file() || meta.len() > 256 {
        return false;
    }
    read_wav_raw(path).is_ok_and(|buf| {
        buf.channels == 1
            && buf.samples.len() == STUB_WAV_SAMPLE_COUNT
            && buf.samples.iter().all(|&s| s == 0.0)
    })
}

/// Checks that sibling `.melos` sidecar is at least as fresh as `<wav_path>` when `<wav_path>` exists.
pub fn is_sidecar_fresh_for_wav(wav_path: &Path, sidecar_path: &Path) -> bool {
    let Some(w_sig) = stat_sig(wav_path) else {
        return true;
    };
    let Some(s_sig) = stat_sig(sidecar_path) else {
        return false;
    };
    s_sig.mtime_ns >= w_sig.mtime_ns
}

/// Computes an exact 64-bit FNV-1a signature over a resampler argument vector
/// (normalizing `in_file` and `out_file` path keys and delimiting all arguments)
/// so prefetched L1 `PreparedNote` entries are only consumed when `melos.exe`'s
/// actual `env::args()` match `temp.bat` 100%.
pub fn compute_resampler_args_hash(raw_args: &[String]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x100000001b3);
    };
    for (idx, arg) in raw_args.iter().enumerate() {
        if idx <= 1 {
            let norm = normalize_path_key(Path::new(arg));
            feed(norm.as_bytes());
        } else {
            feed(arg.trim().as_bytes());
        }
    }
    h
}

#[derive(Clone)]
struct CachedNoteEntry {
    prepared: Arc<PreparedNote>,
    is_stub: bool,
    wav_sig: Option<StatSig>,
}

/// Bounded L1 RAM LRU tracking prepared note features, prefetched batch hints, and stub WAV status.
pub struct NotePrepCache {
    order: VecDeque<String>,
    map: HashMap<String, CachedNoteEntry>,
    prefetch_order: VecDeque<String>,
    prefetched: HashMap<String, (u64, Arc<PreparedNote>)>,
}

impl Default for NotePrepCache {
    fn default() -> Self {
        Self {
            order: VecDeque::with_capacity(MAX_NOTE_PREP_RAM_ITEMS),
            map: HashMap::with_capacity(MAX_NOTE_PREP_RAM_ITEMS),
            prefetch_order: VecDeque::with_capacity(MAX_NOTE_PREP_RAM_ITEMS),
            prefetched: HashMap::with_capacity(MAX_NOTE_PREP_RAM_ITEMS),
        }
    }
}

impl NotePrepCache {
    pub fn insert_prefetched(
        &mut self,
        out_file: &Path,
        args_hash: u64,
        prepared: Arc<PreparedNote>,
    ) {
        let key = normalize_path_key(out_file);
        if self.prefetched.contains_key(&key) {
            self.prefetch_order.retain(|k| k != &key);
        } else {
            while self.prefetched.len() >= MAX_NOTE_PREP_RAM_ITEMS {
                if let Some(evicted) = self.prefetch_order.pop_front() {
                    self.prefetched.remove(&evicted);
                } else {
                    break;
                }
            }
        }
        self.prefetch_order.push_back(key.clone());
        self.prefetched.insert(key, (args_hash, prepared));
    }

    pub fn take_prefetched(
        &mut self,
        out_file: &Path,
        expected_args_hash: u64,
    ) -> Option<Arc<PreparedNote>> {
        let key = normalize_path_key(out_file);
        let (stored_hash, prepared) = self.prefetched.remove(&key)?;
        self.prefetch_order.retain(|k| k != &key);
        (stored_hash == expected_args_hash).then_some(prepared)
    }

    pub fn has_prefetched(&self, out_file: &Path, expected_args_hash: u64) -> bool {
        let key = normalize_path_key(out_file);
        self.prefetched
            .get(&key)
            .is_some_and(|(h, _)| *h == expected_args_hash)
    }

    pub fn insert(&mut self, out_file: &Path, prepared: Arc<PreparedNote>, is_stub: bool) {
        let key = normalize_path_key(out_file);
        if self.prefetched.remove(&key).is_some() {
            self.prefetch_order.retain(|k| k != &key);
        }
        if self.map.contains_key(&key) {
            self.order.retain(|k| k != &key);
        } else {
            while self.map.len() >= MAX_NOTE_PREP_RAM_ITEMS {
                if let Some(evicted) = self.order.pop_front() {
                    self.map.remove(&evicted);
                } else {
                    break;
                }
            }
        }
        let wav_sig = stat_sig(out_file);
        self.order.push_back(key.clone());
        self.map.insert(
            key,
            CachedNoteEntry {
                prepared,
                is_stub,
                wav_sig,
            },
        );
    }

    pub fn get(&mut self, out_file: &Path) -> Option<(Arc<PreparedNote>, bool)> {
        let key = normalize_path_key(out_file);
        let cur_sig = stat_sig(out_file);
        if let Some(entry) = self.map.get(&key).cloned() {
            if cur_sig != entry.wav_sig {
                self.map.remove(&key);
                self.order.retain(|k| k != &key);
                return None;
            }
            self.order.retain(|k| k != &key);
            self.order.push_back(key);
            return Some((entry.prepared, entry.is_stub));
        }
        None
    }

    pub fn remove(&mut self, out_file: &Path) {
        let key = normalize_path_key(out_file);
        if self.map.remove(&key).is_some() {
            self.order.retain(|k| k != &key);
        }
        if self.prefetched.remove(&key).is_some() {
            self.prefetch_order.retain(|k| k != &key);
        }
    }

    pub fn mark_backfilled(&mut self, out_file: &Path) {
        let key = normalize_path_key(out_file);
        let new_sig = stat_sig(out_file);
        if let Some(entry) = self.map.get_mut(&key) {
            entry.is_stub = false;
            entry.wav_sig = new_sig;
        }
    }
}

/// JSON request payload for `POST /phrase/prefetch` (Step-0 `temp.bat` concurrent note preparation).
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct PhrasePrefetchRequest {
    pub current_args: Vec<String>,
    #[serde(default)]
    pub upcoming_args: Vec<Vec<String>>,
}

/// JSON request payload for `POST /phrase/wavtool`.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct WavtoolStepRequest {
    pub output_file: String,
    pub input_file: String,
    pub stp_ms: f64,
    pub dur_ms: f64,
    #[serde(default)]
    pub envelope: Vec<String>,
    #[serde(default)]
    pub commit: bool,
    #[serde(default)]
    pub batch_id: Option<u64>,
    #[serde(default)]
    pub expected_steps: Option<usize>,
    #[serde(default)]
    pub fallback_resampler_args: Option<Vec<String>>,
    #[serde(default)]
    pub force_direct_audio: bool,
    #[serde(default)]
    pub request_id: Option<u64>,
}

/// JSON note specification inside `POST /phrase/render`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PhraseBatchNoteSpec {
    #[serde(default)]
    pub resampler_args: Option<Vec<String>>,
    #[serde(default)]
    pub wav_file: Option<String>,
    #[serde(default)]
    pub is_silence: bool,
    pub stp_ms: f64,
    pub dur_ms: f64,
    #[serde(default)]
    pub envelope: Vec<String>,
}

/// JSON request payload for `POST /phrase/render`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PhraseBatchRequest {
    pub output_file: String,
    pub notes: Vec<PhraseBatchNoteSpec>,
}

#[derive(Clone)]
pub enum PhraseStepKind {
    MelNote {
        prepared: Arc<PreparedNote>,
        note_out_file: Option<PathBuf>,
        needs_backfill: bool,
    },
    DirectAudio {
        wav_path: PathBuf,
    },
    /// Pre-rendered audio prefix adopted from an active standalone `MWCURS03` cursor when a
    /// `UnixWavtool` phrase starts on external/rest steps before `hifiserver` boots and then
    /// transitions to `melos` notes (already carries baked envelopes, mixed 1:1).
    PreRenderedAudio {
        samples: Arc<Vec<f32>>,
    },
    Silence,
}

#[derive(Clone)]
pub struct PhraseStepRecord {
    pub kind: PhraseStepKind,
    pub stp_ms: f64,
    pub dur_ms: f64,
    pub envelope: WavtoolEnvelope,
}

const MAX_SEEN_REQUEST_IDS: usize = 128;

pub struct PhraseSession {
    pub batch_id: Option<u64>,
    pub committed: bool,
    pub last_touched: Instant,
    pub attempted_steps: usize,
    pub last_written_output_sig: Option<StatSig>,
    pub seen_request_ids: VecDeque<u64>,
    pub steps: Vec<PhraseStepRecord>,
}

impl PhraseSession {
    fn new(batch_id: Option<u64>) -> Self {
        Self {
            batch_id,
            committed: false,
            last_touched: Instant::now(),
            attempted_steps: 0,
            last_written_output_sig: None,
            seen_request_ids: VecDeque::with_capacity(16),
            steps: Vec::new(),
        }
    }

    pub fn reset(&mut self, batch_id: Option<u64>) {
        self.batch_id = batch_id;
        self.committed = false;
        self.last_touched = Instant::now();
        self.attempted_steps = 0;
        self.last_written_output_sig = None;
        self.seen_request_ids.clear();
        self.steps.clear();
    }

    pub fn has_seen_request_id(&self, req_id: Option<u64>) -> bool {
        req_id.is_some_and(|id| self.seen_request_ids.contains(&id))
    }

    pub fn record_request_id(&mut self, req_id: Option<u64>) {
        let Some(id) = req_id else {
            return;
        };
        if self.seen_request_ids.contains(&id) {
            return;
        }
        if self.seen_request_ids.len() >= MAX_SEEN_REQUEST_IDS {
            self.seen_request_ids.pop_front();
        }
        self.seen_request_ids.push_back(id);
    }
}

/// Per-output-path isolated store with bounded session count and TTL pruning.
///
/// Always acquire `PhraseSessionStore` briefly only to obtain the per-output `Arc<Mutex<PhraseSession>>`,
/// then drop the outer store lock before mutating session state or running GPU synthesis.
#[derive(Default)]
pub struct PhraseSessionStore {
    sessions: HashMap<String, Arc<Mutex<PhraseSession>>>,
}

impl PhraseSessionStore {
    pub fn get_or_create(
        &mut self,
        output_file: &Path,
        batch_id: Option<u64>,
    ) -> Arc<Mutex<PhraseSession>> {
        let now = Instant::now();
        // Prune idle sessions safely without locking any session that is currently busy.
        self.sessions.retain(|_, arc| {
            if let Ok(guard) = arc.try_lock() {
                now.duration_since(guard.last_touched) < PHRASE_SESSION_TTL
            } else {
                true
            }
        });

        let key = normalize_path_key(output_file);
        if let Some(existing) = self.sessions.get(&key) {
            return Arc::clone(existing);
        }

        while self.sessions.len() >= MAX_ACTIVE_PHRASE_SESSIONS {
            let mut oldest_key: Option<(String, Instant)> = None;
            for (k, arc) in &self.sessions {
                if let Ok(guard) = arc.try_lock() {
                    if oldest_key
                        .as_ref()
                        .is_none_or(|(_, t)| guard.last_touched < *t)
                    {
                        oldest_key = Some((k.clone(), guard.last_touched));
                    }
                }
            }
            if let Some((evict_k, _)) = oldest_key {
                self.sessions.remove(&evict_k);
            } else {
                break;
            }
        }

        let session = Arc::new(Mutex::new(PhraseSession::new(batch_id)));
        self.sessions.insert(key, Arc::clone(&session));
        session
    }
}

/// Removes legacy `<output>.whd` / `<output>.dat` files left by classic wavtools so OpenUtau
/// does not overwrite the final continuous WAV during `temp.bat` teardown.
pub fn cleanup_legacy_whd_dat(output_file: &Path) {
    for ext in [".whd", ".dat"] {
        let mut os = output_file.as_os_str().to_os_string();
        os.push(ext);
        let p = PathBuf::from(os);
        if p.exists() {
            let _ = fs::remove_file(p);
        }
    }
}

/// Result of synthesizing a continuous phrase waveform, along with pre-envelope note backfill info.
pub struct PhraseRenderResult {
    pub waveform: Vec<f32>,
    pub backfills: Vec<(PathBuf, Vec<f32>)>,
}

/// Evaluates `A`-flag pitch-slope modulation curve over note's `Mel` timestamps.
fn compute_a_mod_frame_gains(
    note: &PreparedNote,
    hop_size: usize,
    sample_rate: u32,
) -> Option<Vec<f64>> {
    if note.a_mod == 0 || note.a_mod_pitch.len() <= 1 || note.t_mel.len() <= 1 {
        return None;
    }
    let thop = (hop_size as f64) / (sample_rate.max(1) as f64);
    if thop <= 0.0 || !thop.is_finite() {
        return None;
    }
    let a_clamped = (note.a_mod as f64).clamp(-100.0, 100.0);
    let dp = gradient_1d_uniform(&note.a_mod_pitch, thop);
    Some(
        dp.iter()
            .map(|&d| 5.0_f64.powf(1.0e-4 * a_clamped * d))
            .collect(),
    )
}

pub type PhraseStyleAdapterFn<'a> = &'a mut dyn FnMut(
    ArrayView2<f32>,
    &[f32],
    ArrayView2<f32>,
)
    -> Result<(Array2<f32>, Array2<f32>), String>;

pub type PhraseSustainCoartFn<'a> =
    &'a mut dyn FnMut(ArrayView2<f32>, &[f32], &[f32], &[f32]) -> Result<Array2<f32>, String>;

pub type PhrasePitchFormantFn<'a> =
    &'a mut dyn FnMut(ArrayView2<f32>, &[f32], &[f32]) -> Result<Array2<f32>, String>;

/// Optional Melos v0.4 phrase-level neural Mel processors (`PitchFormant`, `SustainCoart`, `StyleAdapter`).
#[derive(Default)]
pub struct PhraseNeuralHooks<'a> {
    pub pitch_formant: Option<PhrasePitchFormantFn<'a>>,
    pub style_adapter: Option<PhraseStyleAdapterFn<'a>>,
    pub sustain_coart: Option<PhraseSustainCoartFn<'a>>,
}

/// Executes single-Vocoder-pass continuous Mel+F0 synthesis and sample-accurate post-processing
/// across a complete sequence of `PhraseStepRecord`s.
pub fn synthesize_phrase_steps<F>(
    steps: &[PhraseStepRecord],
    n_mels: usize,
    hop_size: usize,
    sample_rate: u32,
    peak_limit: f64,
    lufs_cfg: PhraseLufsConfig,
    run_vocoder: F,
) -> Result<PhraseRenderResult, String>
where
    F: FnOnce(&Array2<f32>, &[f32]) -> Result<Vec<f32>, String>,
{
    synthesize_phrase_steps_with_neural(
        steps,
        n_mels,
        hop_size,
        sample_rate,
        peak_limit,
        lufs_cfg,
        PhraseNeuralHooks::default(),
        run_vocoder,
    )
}

/// Executes continuous phrase synthesis with optional Melos v0.3 neural `StyleAdapter` and
/// 4-step `SustainCoart` Rectified-Flow refinement before the single vocoder pass.
#[allow(clippy::too_many_arguments)]
pub fn synthesize_phrase_steps_with_neural<F>(
    steps: &[PhraseStepRecord],
    n_mels: usize,
    hop_size: usize,
    sample_rate: u32,
    peak_limit: f64,
    lufs_cfg: PhraseLufsConfig,
    neural_hooks: PhraseNeuralHooks<'_>,
    run_vocoder: F,
) -> Result<PhraseRenderResult, String>
where
    F: FnOnce(&Array2<f32>, &[f32]) -> Result<Vec<f32>, String>,
{
    synthesize_phrase_steps_core(
        steps,
        n_mels,
        hop_size,
        sample_rate,
        peak_limit,
        lufs_cfg,
        neural_hooks,
        PhraseVocoderDriver::FullOnce(run_vocoder),
    )
}

/// Executes continuous phrase synthesis with optional neural Mel hooks and sub-phrase dirty-frame
/// incremental patch vocoding (`PhraseWaveformPatchCache`).
#[allow(clippy::too_many_arguments)]
pub fn synthesize_phrase_steps_with_neural_and_incremental<F>(
    steps: &[PhraseStepRecord],
    n_mels: usize,
    hop_size: usize,
    sample_rate: u32,
    peak_limit: f64,
    lufs_cfg: PhraseLufsConfig,
    neural_hooks: PhraseNeuralHooks<'_>,
    incremental_ctx: Option<PhraseIncrementalContext<'_>>,
    mut run_vocoder: F,
) -> Result<PhraseRenderResult, String>
where
    F: FnMut(ArrayView2<f32>, &[f32]) -> Result<Vec<f32>, String>,
{
    type DummyOnceFn = fn(&Array2<f32>, &[f32]) -> Result<Vec<f32>, String>;
    match incremental_ctx {
        Some(ctx) => synthesize_phrase_steps_core::<DummyOnceFn>(
            steps,
            n_mels,
            hop_size,
            sample_rate,
            peak_limit,
            lufs_cfg,
            neural_hooks,
            PhraseVocoderDriver::Incremental {
                ctx,
                run: &mut run_vocoder,
            },
        ),
        None => synthesize_phrase_steps_core(
            steps,
            n_mels,
            hop_size,
            sample_rate,
            peak_limit,
            lufs_cfg,
            neural_hooks,
            PhraseVocoderDriver::FullOnce(|mel: &Array2<f32>, f0: &[f32]| {
                run_vocoder(mel.view(), f0)
            }),
        ),
    }
}

type PhraseSliceVocoderFn<'a> =
    &'a mut dyn FnMut(ArrayView2<f32>, &[f32]) -> Result<Vec<f32>, String>;

enum PhraseVocoderDriver<'a, FOnce> {
    FullOnce(FOnce),
    Incremental {
        ctx: PhraseIncrementalContext<'a>,
        run: PhraseSliceVocoderFn<'a>,
    },
}

#[allow(clippy::too_many_arguments)]
fn synthesize_phrase_steps_core<F>(
    steps: &[PhraseStepRecord],
    n_mels: usize,
    hop_size: usize,
    sample_rate: u32,
    peak_limit: f64,
    lufs_cfg: PhraseLufsConfig,
    mut neural_hooks: PhraseNeuralHooks<'_>,
    mut vocoder_driver: PhraseVocoderDriver<'_, F>,
) -> Result<PhraseRenderResult, String>
where
    F: FnOnce(&Array2<f32>, &[f32]) -> Result<Vec<f32>, String>,
{
    let mut timeline_items: Vec<PhraseTimelineItem> = Vec::with_capacity(steps.len());
    for step in steps {
        match &step.kind {
            PhraseStepKind::MelNote { prepared, .. } => {
                timeline_items.push(PhraseTimelineItem::MelNote(PhraseNoteMelSlice {
                    mel_render: Arc::clone(&prepared.mel_render),
                    pitch_render: Arc::clone(&prepared.pitch_render),
                    new_start_sec: prepared.new_start,
                    new_end_sec: prepared.new_end,
                    stp_ms: step.stp_ms,
                    dur_ms: step.dur_ms,
                    envelope: step.envelope.clone(),
                    scale: prepared.scale,
                    p_gain: prepared.p_gain,
                    volume: prepared.volume,
                    style_ctrl: prepared.style_ctrl,
                    gender_ctrl: prepared.gender_ctrl,
                    anchor_start_sec: prepared.anchor_start_sec,
                    anchor_end_sec: prepared.anchor_end_sec,
                    sustain_edit_start_sec: prepared.sustain_edit_start_sec,
                    dynamic_expr: if prepared.hd == 0 {
                        0.0
                    } else {
                        (prepared.hd.clamp(-100, 100) as f32 / 100.0).clamp(-1.0, 1.0)
                    },
                    source_id: (prepared.source_id != 0).then_some(prepared.source_id),
                }));
            }
            PhraseStepKind::DirectAudio { .. } | PhraseStepKind::PreRenderedAudio { .. } => {
                timeline_items.push(PhraseTimelineItem::DirectAudio {
                    dur_ms: step.dur_ms,
                    envelope: step.envelope.clone(),
                });
            }
            PhraseStepKind::Silence => {
                timeline_items.push(PhraseTimelineItem::Silence {
                    dur_ms: step.dur_ms,
                    ovr_ms: step.envelope.ovr_ms,
                });
            }
        }
    }

    let layout = layout_phrase_timeline(&timeline_items, sample_rate);
    if layout.total_duration_ms > MAX_PHRASE_DURATION_MS {
        return Err(format!(
            "Phrase duration {:.1} ms exceeds safety limit ({:.1} ms)",
            layout.total_duration_ms, MAX_PHRASE_DURATION_MS
        ));
    }
    if layout.total_samples == 0 {
        return Ok(PhraseRenderResult {
            waveform: Vec::new(),
            backfills: Vec::new(),
        });
    }

    let total_samples = layout.total_samples;
    let sr_f = sample_rate.max(1) as f64;
    let thop_sec = (hop_size as f64) / sr_f;
    let mut neural_growl_active: Option<(Vec<f32>, Array2<f32>)> = None;
    let splice_opts = PhraseSpliceOptions::with_coart_morph(lufs_cfg.coart_morph);
    let mut render = match build_spliced_phrase_mel_and_f0_with_options(
        &layout,
        n_mels,
        hop_size,
        sample_rate,
        splice_opts,
    ) {
        Some(mut spliced) => {
            let expected_cols = spliced.f0.len();
            let mut ran_sustain = false;

            // When `SustainCoart` is enabled alongside incremental vocoding, compute pre-neural
            // per-frame key hashes BEFORE `SustainCoart`'s global `mel_coarse.mean()` flow seed
            // perturbs untouched frames across the phrase on single-note edits.
            let incremental_pre_neural_hashes = match (&vocoder_driver, &neural_hooks.sustain_coart)
            {
                (PhraseVocoderDriver::Incremental { ctx, .. }, Some(_)) if ctx.enabled => {
                    let neural_mode_bits = (neural_hooks.pitch_formant.is_some() as u8)
                        | ((neural_hooks.sustain_coart.is_some() as u8) << 1)
                        | ((neural_hooks.style_adapter.is_some() as u8) << 2);
                    Some(Arc::new(compute_pre_neural_frame_hashes(
                        spliced.mel.view(),
                        &spliced.f0,
                        spliced.style_ctrl.view(),
                        &spliced.gender_ctrl,
                        &spliced.edit_mask,
                        &spliced.anchor_mask,
                        neural_mode_bits,
                    )))
                }
                _ => None,
            };
            let incremental_dirty_margin = if incremental_pre_neural_hashes.is_some() {
                NEURAL_RF_MARGIN_FRAMES
            } else {
                0
            };

            // Fast path: when the entire pre-neural phrase matches a cached render bit-for-bit
            // and no neural `HG` subharmonic growl envelope is needed from `StyleAdapter`, reuse
            // the cached raw vocoder waveform directly and skip all upstream neural ONNX sessions!
            let needs_neural_growl = neural_hooks.style_adapter.is_some()
                && spliced.style_ctrl.row(4).iter().any(|&v| v.abs() > 1e-4);
            let pre_neural_exact_wav = match (&mut vocoder_driver, &incremental_pre_neural_hashes) {
                (PhraseVocoderDriver::Incremental { ctx, .. }, Some(pre_hashes))
                    if ctx.enabled && !needs_neural_growl =>
                {
                    ctx.cache
                        .try_exact_hit(
                            ctx.output_path,
                            n_mels,
                            expected_cols,
                            hop_size,
                            sample_rate,
                            spliced.phrase_scale,
                            pre_hashes,
                        )
                        .inspect(|_| {
                            *ctx.outcome = Some(PhraseVocodeOutcome::ExactCacheHit {
                                total_frames: expected_cols,
                            });
                        })
                }
                _ => None,
            };

            let wav_padded = if let Some(cached_wav) = pre_neural_exact_wav {
                cached_wav
            } else {
                // 0. Run `PitchFormant` FIRST to align source harmonic comb onto `f0_target` and apply
                //    sibilant-safe nonlinear vocal-tract gender shifting (`g`) before sustain & style!
                if let Some(pf_fn) = neural_hooks.pitch_formant.as_mut() {
                    match pf_fn(spliced.mel.view(), &spliced.f0, &spliced.gender_ctrl) {
                        Ok(aligned)
                            if aligned.dim() == (n_mels, expected_cols)
                                && aligned.iter().all(|v| v.is_finite()) =>
                        {
                            spliced.mel = aligned;
                        }
                        Ok(aligned) => {
                            tracing::warn!(
                                "Phrase PitchFormant returned invalid shape {:?} (expected ({n_mels}, {expected_cols})) or non-finite; falling back to input Mel",
                                aligned.dim()
                            );
                        }
                        Err(err) => {
                            tracing::warn!(
                                "Phrase PitchFormant failed ({err}); falling back to input Mel"
                            );
                        }
                    }
                }

                // 1. Run `SustainCoart` SECOND on pitch/formant-aligned neutral Mel so 8-15s sustained tails and
                //    cross-note coarticulation transitions never wash out `StyleAdapter`'s `Ht/Ho/Hr/HG`!
                if let Some(refine_fn) = neural_hooks.sustain_coart.as_mut() {
                    if spliced.edit_mask.iter().any(|&m| m > 1e-4) {
                        match refine_fn(
                            spliced.mel.view(),
                            &spliced.f0,
                            &spliced.edit_mask,
                            &spliced.anchor_mask,
                        ) {
                            Ok(refined)
                                if refined.dim() == (n_mels, expected_cols)
                                    && refined.iter().all(|v| v.is_finite()) =>
                            {
                                spliced.mel = refined;
                                ran_sustain = true;
                            }
                            Ok(refined) => {
                                tracing::warn!(
                                    "Phrase SustainCoart returned invalid shape {:?} (expected ({n_mels}, {expected_cols})) or non-finite; falling back to coarse phrase Mel",
                                    refined.dim()
                                );
                            }
                            Err(err) => {
                                tracing::warn!(
                                    "Phrase SustainCoart failed ({err}); falling back to coarse phrase Mel"
                                );
                            }
                        }
                    }
                }

                // 2. Run `StyleAdapter` SECOND so vocal tension/openness/ring/growl apply uniformly across
                //    the entire sustained phrase and `growl_sub` aligns 1:1 with the final refined Mel!
                let mut pending_growl_sub: Option<Array2<f32>> = None;
                if let Some(adapt_fn) = neural_hooks.style_adapter.as_mut() {
                    if spliced.style_ctrl.iter().any(|&v| v.abs() > 1e-4) {
                        match adapt_fn(spliced.mel.view(), &spliced.f0, spliced.style_ctrl.view()) {
                            Ok((mel_styled, growl_sub))
                                if mel_styled.dim() == (n_mels, expected_cols)
                                    && mel_styled.iter().all(|v| v.is_finite()) =>
                            {
                                spliced.mel = mel_styled;
                                pending_growl_sub = Some(growl_sub);
                            }
                            Ok((mel_styled, _)) => {
                                tracing::warn!(
                                    "Phrase StyleAdapter returned invalid shape {:?} (expected ({n_mels}, {expected_cols})) or non-finite; falling back to unstyled phrase Mel",
                                    mel_styled.dim()
                                );
                            }
                            Err(err) => {
                                tracing::warn!(
                                    "Phrase StyleAdapter failed ({err}); falling back to unstyled phrase Mel"
                                );
                            }
                        }
                    }
                }

                // 3. Inject deterministic, zero-mean (<1e-6 cents) physiological 1/f vocal-fold micro-wander
                //    & coupled breath/glottal shimmer on sustained runs right before PC-NSF-HiFiGAN!
                if ran_sustain {
                    hifi_onnx::apply_physiological_sustain_vitality(
                        &mut spliced.mel,
                        &mut spliced.f0,
                        &spliced.edit_mask,
                    );
                }

                if let Some(growl_sub) = pending_growl_sub {
                    let pad = PHRASE_PAD_FRAMES;
                    let act = spliced.active_frames;
                    if pad + act <= spliced.f0.len() && pad + act <= growl_sub.ncols() {
                        let f0_act = spliced.f0[pad..pad + act].to_vec();
                        let gr_act = growl_sub.slice(ndarray::s![.., pad..pad + act]).to_owned();
                        neural_growl_active = Some((f0_act, gr_act));
                    }
                }

                match vocoder_driver {
                    PhraseVocoderDriver::FullOnce(run_vocoder) => {
                        run_vocoder(&spliced.mel, &spliced.f0)?
                    }
                    PhraseVocoderDriver::Incremental { ctx, run } => {
                        let (wav, outcome) = synthesize_phrase_waveform_incremental_with_hashes(
                            ctx.cache,
                            ctx.output_path,
                            ctx.enabled,
                            spliced.mel.view(),
                            &spliced.f0,
                            incremental_pre_neural_hashes,
                            incremental_dirty_margin,
                            hop_size,
                            sample_rate,
                            spliced.phrase_scale,
                            run,
                        )?;
                        *ctx.outcome = Some(outcome);
                        wav
                    }
                }
            };
            let mut buf = vec![0.0_f32; total_samples];
            if spliced.crop_start < wav_padded.len() {
                let avail = (wav_padded.len() - spliced.crop_start).min(total_samples);
                buf[..avail]
                    .copy_from_slice(&wav_padded[spliced.crop_start..spliced.crop_start + avail]);
            }
            if spliced.phrase_scale != 1.0
                && spliced.phrase_scale > 1e-12
                && spliced.phrase_scale.is_finite()
            {
                let inv = (1.0 / spliced.phrase_scale) as f32;
                for x in &mut buf {
                    *x *= inv;
                }
            }
            buf
        }
        None => vec![0.0_f32; total_samples],
    };

    // Identify active MelNote span indices and per-island boundary flags.
    let mel_span_indices: Vec<usize> = layout
        .spans
        .iter()
        .enumerate()
        .filter(|(_, sp)| sp.is_mel_note && sp.dur_ms > 0.0)
        .map(|(i, _)| i)
        .collect();
    let island_flags: HashMap<usize, (bool, bool)> = mel_span_indices
        .iter()
        .map(|&idx| (idx, mel_island_head_tail(&layout, &mel_span_indices, idx)))
        .collect();

    // 1. Restore pre-analysis `1.0 / scale_k` smoothly across overlapping MelNote spans before HG & LUFS.
    let any_non_unity_scale = mel_span_indices.iter().any(|&span_idx| {
        let step = &steps[layout.spans[span_idx].item_index];
        matches!(&step.kind, PhraseStepKind::MelNote { prepared, .. } if (prepared.scale - 1.0).abs() > 1e-6 && prepared.scale > 1e-6 && prepared.scale.is_finite())
    });
    if any_non_unity_scale {
        let mut num = vec![0.0_f64; total_samples];
        let mut den = vec![0.0_f64; total_samples];
        for &span_idx in &mel_span_indices {
            let span = &layout.spans[span_idx];
            let PhraseStepKind::MelNote { prepared, .. } = &steps[span.item_index].kind else {
                continue;
            };
            let inv_scale = if prepared.scale > 1e-6 && prepared.scale.is_finite() {
                1.0 / prepared.scale
            } else {
                1.0
            };
            let (is_head, is_tail) = island_flags.get(&span_idx).copied().unwrap_or((true, true));
            let s0 = span.start_sample.min(total_samples);
            let s1 = span.end_sample.min(total_samples);
            for dst in s0..s1 {
                let pos_ms = ((dst - span.start_sample) as f64) * 1000.0 / sr_f;
                let w = span
                    .envelope
                    .evaluate_mel_blend_weight(pos_ms, span.dur_ms, is_head, is_tail)
                    .max(1e-6);
                num[dst] += inv_scale * w;
                den[dst] += w;
            }
        }
        for (i, sample) in render.iter_mut().enumerate() {
            if den[i] > 0.0 {
                *sample = ((*sample as f64) * (num[i] / den[i])) as f32;
            }
        }
    }

    // 1b. Route A post-vocoder plosive transient restoration on unvoiced fixed consonant heads.
    let transient_cfg = TransientRestoreConfig::default();
    for &span_idx in &mel_span_indices {
        let span = &layout.spans[span_idx];
        let step = &steps[span.item_index];
        let PhraseStepKind::MelNote { prepared, .. } = &step.kind else {
            continue;
        };
        let Some(ref tr) = prepared.transient_restore else {
            continue;
        };
        let s0 = span.start_sample.min(total_samples);
        let s1 = span.end_sample.min(total_samples);
        if s1 <= s0 || tr.vel <= 1e-6 {
            continue;
        }
        let stp_sec = step.stp_ms / 1000.0;
        let align = TransientAlignment {
            sample_rate,
            source_offset_sec: tr.source_offset_sec + stp_sec / tr.vel,
            vel: tr.vel,
            render_start_sec: prepared.new_start + stp_sec,
            new_con_sec: tr.new_con_sec,
            t_mel: &prepared.t_mel,
            f0_target: &prepared.f0_render,
            gain_scale: 1.0,
        };
        inject_plosive_transient_in_place(
            &mut render[s0..s1],
            Some(tr.transient_wave.as_slice()),
            &align,
            &transient_cfg,
        );
    }

    // 2. Continuous-LFO phrase-wide HG growl (`apply_hg_growl_curve`): single uninterrupted 80 Hz
    //    phase across note boundaries (eliminates span IIR clicks & overlap LFO flanging).
    let any_hg = mel_span_indices.iter().any(|&span_idx| {
        let step = &steps[layout.spans[span_idx].item_index];
        matches!(&step.kind, PhraseStepKind::MelNote { prepared, .. } if prepared.hg > 0)
    });
    if any_hg {
        if let Some((ref f0_act, ref gr_act)) = neural_growl_active {
            let g2: Vec<f32> = gr_act.row(0).to_vec();
            let g3: Vec<f32> = gr_act.row(1).to_vec();
            let gam: Vec<f32> = gr_act.row(2).to_vec();
            render = apply_neural_subharmonic_growl(
                &render,
                sample_rate,
                hop_size,
                f0_act,
                &g2,
                &g3,
                &gam,
            );
        } else {
            let mut hg_num = vec![0.0_f64; total_samples];
            let mut hg_den = vec![0.0_f64; total_samples];
            for &span_idx in &mel_span_indices {
                let span = &layout.spans[span_idx];
                let PhraseStepKind::MelNote { prepared, .. } = &steps[span.item_index].kind else {
                    continue;
                };
                let strength = (prepared.hg.clamp(0, 100) as f64) / 100.0;
                let (is_head, is_tail) =
                    island_flags.get(&span_idx).copied().unwrap_or((true, true));
                let s0 = span.start_sample.min(total_samples);
                let s1 = span.end_sample.min(total_samples);
                for dst in s0..s1 {
                    let pos_ms = ((dst - span.start_sample) as f64) * 1000.0 / sr_f;
                    let w = span
                        .envelope
                        .evaluate_mel_blend_weight(pos_ms, span.dur_ms, is_head, is_tail)
                        .max(1e-6);
                    hg_num[dst] += strength * w;
                    hg_den[dst] += w;
                }
            }
            let mut strength_curve = vec![0.0_f32; total_samples];
            for i in 0..total_samples {
                if hg_den[i] > 0.0 {
                    strength_curve[i] = (hg_num[i] / hg_den[i]).clamp(0.0, 1.0) as f32;
                }
            }
            render = apply_hg_growl_curve(&render, sample_rate, &strength_curve);
        }
    }

    // 3. Per-span post-vocoder `P`-flag LUFS normalization gain (measured on each note's
    //    synthesized waveform rather than raw source WAV, matching single-note loudness).
    let min_core_samples = ((sample_rate as usize) / 25).max(64); // 40 ms minimum core window
    let mut span_p_gains = vec![1.0_f64; layout.spans.len()];
    for (mel_pos, &span_idx) in mel_span_indices.iter().enumerate() {
        let span = &layout.spans[span_idx];
        let PhraseStepKind::MelNote { prepared, .. } = &steps[span.item_index].kind else {
            continue;
        };
        let s0 = span.start_sample.min(total_samples);
        let s1 = span.end_sample.min(total_samples);
        if s1 <= s0 {
            continue;
        }
        let p_gain = match prepared.p_strength {
            Some(0) => 1.0,
            Some(p_str) if lufs_cfg.wave_norm => {
                let prev_end = if mel_pos > 0 {
                    layout.spans[mel_span_indices[mel_pos - 1]]
                        .end_sample
                        .min(total_samples)
                } else {
                    0
                };
                let next_start = if mel_pos + 1 < mel_span_indices.len() {
                    layout.spans[mel_span_indices[mel_pos + 1]]
                        .start_sample
                        .min(total_samples)
                } else {
                    total_samples
                };
                let core_s0 = s0.max(prev_end).min(s1);
                let core_s1 = s1.min(next_start).max(core_s0);
                let (m0, m1) = if core_s1.saturating_sub(core_s0) >= min_core_samples {
                    (core_s0, core_s1)
                } else {
                    (s0, s1)
                };
                let opts = LoudnessNormOptions {
                    target_loudness: -16.0,
                    strength: p_str.min(100) as f64,
                    trim_silence: lufs_cfg.trim_silence,
                    silence_threshold: lufs_cfg.silence_threshold,
                    exclude_tail_pad_in_measure: true,
                    ..LoudnessNormOptions::default()
                };
                compute_lufs_target_gain(&render[m0..m1], sample_rate, opts)
                    .unwrap_or(1.0)
                    .clamp(0.01, 100.0)
            }
            Some(_) => 1.0,
            None => {
                if prepared.p_gain.is_finite() && prepared.p_gain > 0.0 {
                    prepared.p_gain
                } else {
                    1.0
                }
            }
        };
        span_p_gains[span_idx] = p_gain;
    }

    // 4. Haloed post-`P` LF vocal fry shaper (`±80 ms` zero-phase IIR padding + neighbor masking +
    //    partition-of-unity crossfade with clean sibling notes).
    let any_fry = mel_span_indices.iter().any(|&span_idx| {
        let step = &steps[layout.spans[span_idx].item_index];
        matches!(
            &step.kind,
            PhraseStepKind::MelNote { prepared, .. }
                if prepared
                    .fry_ctx
                    .as_ref()
                    .is_some_and(|c| c.fry_env.iter().copied().fold(0.0_f64, f64::max) > 1e-4)
        )
    });
    if any_fry {
        let halo_samples = ((0.080 * sr_f).round() as usize).max(64);
        let base_render = render.clone();
        let mut fx_accum = vec![0.0_f64; total_samples];
        let mut weight_accum = vec![0.0_f64; total_samples];

        for &span_idx in &mel_span_indices {
            let span = &layout.spans[span_idx];
            if span.end_sample <= span.start_sample {
                continue;
            }
            let step = &steps[span.item_index];
            let PhraseStepKind::MelNote { prepared, .. } = &step.kind else {
                continue;
            };
            let s0 = span.start_sample.min(total_samples);
            let s1 = span.end_sample.min(total_samples);
            if s1 <= s0 {
                continue;
            }
            let (is_head, is_tail) = island_flags.get(&span_idx).copied().unwrap_or((true, true));
            let has_fry = prepared
                .fry_ctx
                .as_ref()
                .is_some_and(|c| c.fry_env.iter().copied().fold(0.0_f64, f64::max) > 1e-4);

            if has_fry {
                if let Some(ref ctx) = prepared.fry_ctx {
                    let halo_s0 = s0.saturating_sub(halo_samples);
                    let halo_s1 = (s1 + halo_samples).min(total_samples);
                    let lead = s0 - halo_s0;
                    let span_len = s1 - s0;
                    let p_gain = span_p_gains[span_idx];
                    let p_f32 = p_gain as f32;
                    let inv_p_f32 = (1.0 / p_gain.max(1e-6)) as f32;

                    let mut halo_seg: Vec<f32> = base_render[halo_s0..halo_s1]
                        .iter()
                        .map(|&x| x * p_f32)
                        .collect();

                    let note_t0 = ctx.new_start + step.stp_ms / 1000.0;
                    let note_t1 = note_t0 + (span_len as f64) / sr_f;
                    let mut shifted_ctx = ctx.clone();
                    shifted_ctx.new_start = note_t0 - (lead as f64) / sr_f;
                    shifted_ctx.new_end = shifted_ctx.new_start + (halo_seg.len() as f64) / sr_f;
                    for (j, &tm) in shifted_ctx.t_mel.iter().enumerate() {
                        if tm < note_t0 - thop_sec || tm > note_t1 + thop_sec {
                            if let Some(slot) = shifted_ctx.fry_env.get_mut(j) {
                                *slot = 0.0;
                            }
                        }
                    }

                    apply_lf_vocal_fry_in_place(&mut halo_seg, Some(&shifted_ctx), sample_rate);

                    let core_slice = &halo_seg[lead..lead + span_len];
                    for (local_i, &fx_scaled) in core_slice.iter().enumerate() {
                        let dst = s0 + local_i;
                        let pos_ms = ((dst - span.start_sample) as f64) * 1000.0 / sr_f;
                        let w = span
                            .envelope
                            .evaluate_mel_blend_weight(pos_ms, span.dur_ms, is_head, is_tail)
                            .max(1e-6);
                        fx_accum[dst] += ((fx_scaled * inv_p_f32) as f64) * w;
                        weight_accum[dst] += w;
                    }
                    continue;
                }
            }

            // Clean non-fry MelNote span contributes untouched `base_render` to partition-of-unity blend.
            for dst in s0..s1 {
                let pos_ms = ((dst - span.start_sample) as f64) * 1000.0 / sr_f;
                let w = span
                    .envelope
                    .evaluate_mel_blend_weight(pos_ms, span.dur_ms, is_head, is_tail)
                    .max(1e-6);
                fx_accum[dst] += (base_render[dst] as f64) * w;
                weight_accum[dst] += w;
            }
        }

        for i in 0..total_samples {
            if weight_accum[i] > 0.0 {
                render[i] = (fx_accum[i] / weight_accum[i]) as f32;
            }
        }
    }

    // Precompute A-flag modulation frame gains per MelNote span (if non-zero).
    let amod_gains: Vec<Option<Vec<f64>>> = steps
        .iter()
        .map(|step| match &step.kind {
            PhraseStepKind::MelNote { prepared, .. } => {
                compute_a_mod_frame_gains(prepared, hop_size, sample_rate)
            }
            _ => None,
        })
        .collect();

    // 5. Collect pre-envelope backfills for any stub WAVs (matching single-note resampler levels:
    //    includes `1/scale`, `HG`, post-vocoder `P` LUFS, `LF` fry, `A`-mod, and `volume`).
    let mut backfills: Vec<(PathBuf, Vec<f32>)> = Vec::new();
    for (span_idx, span) in layout.spans.iter().enumerate() {
        let step = &steps[span.item_index];
        if let PhraseStepKind::MelNote {
            prepared,
            note_out_file: Some(ref path),
            needs_backfill: true,
        } = &step.kind
        {
            let s0 = span.start_sample.min(total_samples);
            let s1 = span.end_sample.min(total_samples);
            let stp_samples =
                ((step.stp_ms.max(0.0) * sr_f / 1000.0).round() as isize).max(0) as usize;
            let expected_len = prepared
                .cut_r
                .saturating_sub(prepared.cut_l)
                .max(stp_samples + s1.saturating_sub(s0))
                .min(MAX_SIDECAR_CUT_SAMPLES);
            let mut note_wav = vec![0.0_f32; expected_len];
            if stp_samples > 0 && s0 > 0 {
                let copy_front = stp_samples.min(s0);
                let src_front = s0 - copy_front;
                let dst_front = stp_samples - copy_front;
                note_wav[dst_front..stp_samples].copy_from_slice(&render[src_front..s0]);
            }
            let body_copy = s1
                .saturating_sub(s0)
                .min(expected_len.saturating_sub(stp_samples));
            if body_copy > 0 {
                note_wav[stp_samples..stp_samples + body_copy]
                    .copy_from_slice(&render[s0..s0 + body_copy]);
            }
            let p_f32 = span_p_gains[span_idx] as f32;
            if (p_f32 - 1.0).abs() > 1e-6 {
                for sample in &mut note_wav {
                    *sample *= p_f32;
                }
            }
            if let Some(gains) = amod_gains[span.item_index].as_deref() {
                for (idx, sample) in note_wav.iter_mut().enumerate() {
                    let t_audio = prepared.new_start + (idx as f64) / sr_f;
                    let g_amod = interp_1d_clamped(&prepared.t_mel, gains, t_audio) as f32;
                    *sample *= g_amod;
                }
            }
            apply_volume_and_peak_limit(&mut note_wav, prepared.volume, peak_limit);
            backfills.push((path.clone(), note_wav));
        }
    }

    // 6. Apply sample-accurate UTAU amplitude envelope + `A`-mod + post-vocoder `P`-gain + `volume`
    //    in the linear waveform domain, followed by local 5ms-lookahead peak limiting.
    if !mel_span_indices.is_empty() {
        let mut e_wave = vec![0.0_f64; total_samples];
        for &span_idx in &mel_span_indices {
            let span = &layout.spans[span_idx];
            let step = &steps[span.item_index];
            let PhraseStepKind::MelNote { prepared, .. } = &step.kind else {
                continue;
            };
            let s0 = span.start_sample.min(total_samples);
            let s1 = span.end_sample.min(total_samples);
            let stp_sec = step.stp_ms / 1000.0;
            let frame_gains = amod_gains[span.item_index].as_deref();
            let vol_gain = if prepared.volume.is_finite() {
                (prepared.volume / 100.0).max(0.0)
            } else {
                1.0
            };
            let note_gain = span_p_gains[span_idx] * vol_gain;

            for (n, e_slot) in e_wave[s0..s1].iter_mut().enumerate() {
                let pos_ms = ((s0 + n - span.start_sample) as f64) * 1000.0 / sr_f;
                let g_env = span.envelope.evaluate_gain(pos_ms, span.dur_ms);
                if g_env <= 0.0 {
                    continue;
                }
                let g_amod = match frame_gains {
                    Some(gains) => {
                        let t_audio = prepared.new_start + stp_sec + (pos_ms / 1000.0);
                        interp_1d_clamped(&prepared.t_mel, gains, t_audio)
                    }
                    None => 1.0,
                };
                *e_slot += g_env * g_amod * note_gain;
            }
        }
        for (x, &e) in render.iter_mut().zip(e_wave.iter()) {
            *x = ((*x as f64) * e) as f32;
        }
        apply_lookahead_peak_limit(&mut render, peak_limit, sample_rate);
    }

    // Mix any adopted standalone `PreRenderedAudio` prefixes 1:1 first (their note envelopes and
    // release tails are already baked in) so subsequent MelNote / DirectAudio steps overlap cleanly.
    let wt_cfg = StandaloneWavtoolConfig::from_env();
    for span in &layout.spans {
        let step = &steps[span.item_index];
        let PhraseStepKind::PreRenderedAudio { ref samples } = step.kind else {
            continue;
        };
        let s0 = span.start_sample.min(total_samples);
        let s1 = span.end_sample.min(total_samples);
        let avail = (s1.saturating_sub(s0)).min(samples.len());
        for i in 0..avail {
            render[s0 + i] += samples[i];
        }
        if wt_cfg.soft_clip {
            for slot in &mut render[s0..s0 + avail] {
                if !slot.is_finite() || slot.abs() > SOFT_CLIP_THRESHOLD {
                    *slot = transparent_soft_clip(*slot);
                }
            }
        }
    }

    // Mix DirectAudio items (e.g. OpenUtau $direct=True or external third-party resampler WAVs)
    // with standalone P0-1/P0-2/P0-3 parity (voicing-gated zero-drift phase lock, segmented
    // envelope + p2/p3==0 edge de-click, bidirectional correlation-adaptive crossfade, and
    // threshold-transparent soft-clip) without ducking the Melos phrase.
    for (span_idx, span) in layout.spans.iter().enumerate() {
        if !span.is_direct_audio {
            continue;
        }
        let step = &steps[span.item_index];
        let PhraseStepKind::DirectAudio { wav_path } = &step.kind else {
            continue;
        };
        let buf = match read_wav_with_target_rate(wav_path, Some(sample_rate)) {
            Ok(b) => b,
            Err(e) if steps.len() > 1 => {
                tracing::warn!(
                    "DirectAudio WAV '{}' unreadable in multi-note phrase ({e}); substituting {:.1}ms silence.",
                    wav_path.display(),
                    span.dur_ms
                );
                continue;
            }
            Err(e) => {
                return Err(format!(
                    "Failed to read DirectAudio WAV '{}': {e}",
                    wav_path.display()
                ));
            }
        };
        let stp_samples = (step.stp_ms * sr_f / 1000.0).round() as isize;
        let s0 = span.start_sample.min(total_samples);
        let s1 = span.end_sample.min(total_samples);
        let step_len = s1.saturating_sub(s0);
        if step_len == 0 {
            continue;
        }

        let prev_rendered_end = layout.spans[..span_idx]
            .iter()
            .filter(|sp| sp.is_mel_note || sp.is_direct_audio)
            .map(|sp| sp.end_sample)
            .max()
            .unwrap_or(0)
            .min(total_samples);
        let next_mel_span = layout.spans[(span_idx + 1)..]
            .iter()
            .find(|sp| sp.is_mel_note && sp.end_sample > sp.start_sample);
        let next_mel_rel = next_mel_span
            .map(|sp| sp.start_sample.min(total_samples).saturating_sub(s0))
            .unwrap_or(step_len)
            .min(step_len);

        let exist_ovr_len = prev_rendered_end
            .saturating_sub(s0)
            .min(step_len)
            .min(next_mel_rel);
        let lag = if wt_cfg.phase_lock && exist_ovr_len > 0 {
            compute_voicing_gated_phase_lag(
                &render[s0..s0 + exist_ovr_len],
                &buf.samples,
                stp_samples,
                span.envelope.ovr_ms,
                sample_rate,
            )
        } else {
            0
        };

        let note_buf = render_note_with_segmented_envelope(
            &buf.samples,
            stp_samples + lag,
            step_len,
            span.dur_ms,
            sample_rate,
            &span.envelope,
            wt_cfg.edge_declick,
        );

        if let Some(next_sp) = next_mel_span.filter(|_| {
            next_mel_rel >= exist_ovr_len && next_mel_rel > 0 && next_mel_rel < step_len
        }) {
            mix_note_with_adaptive_crossfade(
                &mut render[s0..s0 + next_mel_rel],
                &note_buf[..next_mel_rel],
                exist_ovr_len,
                span.envelope.ovr_ms,
                span.dur_ms,
                sample_rate,
                &span.envelope,
                wt_cfg.crossfade_mode,
            );
            let tail_len = step_len - next_mel_rel;
            let mut tail_dst = note_buf[next_mel_rel..].to_vec();
            mix_note_with_adaptive_crossfade(
                &mut tail_dst,
                &render[s0 + next_mel_rel..s1],
                tail_len,
                next_sp.envelope.ovr_ms,
                next_sp.dur_ms,
                sample_rate,
                &next_sp.envelope,
                wt_cfg.crossfade_mode,
            );
            render[s0 + next_mel_rel..s1].copy_from_slice(&tail_dst);
        } else {
            mix_note_with_adaptive_crossfade(
                &mut render[s0..s1],
                &note_buf,
                exist_ovr_len,
                span.envelope.ovr_ms,
                span.dur_ms,
                sample_rate,
                &span.envelope,
                wt_cfg.crossfade_mode,
            );
        }

        if wt_cfg.soft_clip {
            for slot in &mut render[s0..s1] {
                if !slot.is_finite() || slot.abs() > SOFT_CLIP_THRESHOLD {
                    *slot = transparent_soft_clip(*slot);
                }
            }
        }
    }

    Ok(PhraseRenderResult {
        waveform: render,
        backfills,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;
    use tempfile::tempdir;

    #[test]
    fn melos_sidecar_roundtrip_and_corruption_rejection() {
        let dir = tempdir().unwrap();
        let wav_path = dir.path().join("res-0001.wav");
        let sidecar_path = note_sidecar_path(&wav_path);
        assert_eq!(
            sidecar_path.file_name().unwrap().to_str().unwrap(),
            "res-0001.wav.melos"
        );

        let n_mels = 4;
        let n_frames = 12;
        let mel = Array2::from_elem((n_mels, n_frames), -1.25_f32);
        let f0 = vec![440.0_f32; n_frames];
        let pitch = Arc::new(vec![69.0_f64; n_frames]);
        let a_mod_pitch = Arc::new(vec![70.0_f64; n_frames]);
        let t_mel: Vec<f64> = (0..n_frames)
            .map(|i| i as f64 * (512.0 / 44100.0))
            .collect();

        let note = PreparedNote {
            mel_render: Arc::new(mel),
            f0_render: f0,
            pitch_render: pitch,
            a_mod_pitch,
            t_mel: t_mel.clone(),
            new_start: 0.02,
            new_end: 0.14,
            cut_l: 882,
            cut_r: 6174,
            scale: 0.5,
            p_gain: 1.25,
            p_strength: Some(85),
            volume: 95.0,
            a_mod: 20,
            hg: 15,
            fry_ctx: Some(FryExcitationResult {
                mel_mod: Array2::from_elem((n_mels, n_frames), -1.25_f32),
                f0_mod: vec![440.0_f32; n_frames],
                fry_env: vec![0.3_f64; n_frames],
                f0_eff: vec![430.0_f64; n_frames],
                t_mel,
                new_start: 0.02,
                new_end: 0.14,
                seed: 777,
            }),
            fingerprint: SidecarConfigFingerprint::default(),
            style_ctrl: [0.25, -0.1, 0.4, 0.0, 0.15],
            gender_ctrl: 0.20,
            anchor_start_sec: 0.02,
            anchor_end_sec: 0.12,
            sustain_edit_start_sec: Some(0.11),
            hd: -65,
            source_id: 0x1234_5678_9ABC_DEF0,
            transient_restore: None,
        };

        save_note_sidecar(&sidecar_path, &note).unwrap();
        let loaded = load_note_sidecar_with_fingerprint(
            &sidecar_path,
            Some(SidecarConfigFingerprint::default()),
        )
        .unwrap()
        .unwrap();
        assert_eq!(loaded.mel_render.shape(), &[n_mels, n_frames]);
        assert_abs_diff_eq!(loaded.scale, 0.5, epsilon = 1e-12);
        assert_abs_diff_eq!(loaded.p_gain, 1.25, epsilon = 1e-12);
        assert_eq!(loaded.p_strength, Some(85));
        assert_eq!(loaded.cut_l, 882);
        assert_eq!(loaded.a_mod, 20);
        assert_eq!(loaded.hg, 15);
        assert_eq!(loaded.hd, -65);
        assert_eq!(loaded.source_id, 0x1234_5678_9ABC_DEF0);
        assert_eq!(loaded.fry_ctx.as_ref().unwrap().seed, 777);
        assert_abs_diff_eq!(loaded.a_mod_pitch[0], 70.0, epsilon = 1e-12);

        // Mismatched config fingerprint -> rejected cleanly
        let mismatched_fp = SidecarConfigFingerprint {
            hop_size: 256,
            ..SidecarConfigFingerprint::default()
        };
        assert!(load_note_sidecar_with_fingerprint(&sidecar_path, Some(mismatched_fp)).is_err());

        // Stub WAV exact check vs non-zero short external WAV
        write_stub_wav(&wav_path, 44_100).unwrap();
        assert!(is_melos_stub_wav(&wav_path));
        let ext_short = dir.path().join("ext_short.wav");
        write_wav(&ext_short, &AudioBuffer::new(vec![0.1_f32; 64], 44_100, 1)).unwrap();
        assert!(!is_melos_stub_wav(&ext_short));

        // Corrupt bytes -> rejected cleanly
        let mut raw = fs::read(&sidecar_path).unwrap();
        raw[0] = b'X';
        fs::write(&sidecar_path, &raw).unwrap();
        assert!(load_note_sidecar(&sidecar_path).is_err());

        // Missing file -> Ok(None)
        let missing = note_sidecar_path(&dir.path().join("nope.wav"));
        assert!(load_note_sidecar(&missing).unwrap().is_none());

        // Truncated file claiming huge (512, 200_000) header must fail immediately without OOM
        let dos_path = dir.path().join("dos.wav.melos");
        let mut fake = Vec::with_capacity(108);
        fake.extend_from_slice(MELOS_NOTE_MAGIC);
        fake.extend_from_slice(&MELOS_NOTE_VERSION.to_le_bytes());
        fake.extend_from_slice(&44_100u32.to_le_bytes());
        fake.extend_from_slice(&512u32.to_le_bytes());
        fake.extend_from_slice(&128u32.to_le_bytes());
        fake.extend_from_slice(&128u32.to_le_bytes());
        fake.extend_from_slice(&2048u32.to_le_bytes());
        fake.extend_from_slice(&(512u32).to_le_bytes());
        fake.extend_from_slice(&(200_000u32).to_le_bytes());
        fake.extend_from_slice(&0.0_f64.to_le_bytes());
        fake.extend_from_slice(&1.0_f64.to_le_bytes());
        fake.extend_from_slice(&1.0_f64.to_le_bytes());
        fake.extend_from_slice(&1.0_f64.to_le_bytes());
        fake.extend_from_slice(&100.0_f64.to_le_bytes());
        fake.extend_from_slice(&0u64.to_le_bytes());
        fake.extend_from_slice(&0u64.to_le_bytes());
        fake.extend_from_slice(&0i32.to_le_bytes());
        fake.extend_from_slice(&0i32.to_le_bytes());
        fake.extend_from_slice(&[0u8, 0u8, 255u8, 0u8]);
        fs::write(&dos_path, &fake).unwrap();
        assert!(load_note_sidecar(&dos_path).is_err());
    }
}
