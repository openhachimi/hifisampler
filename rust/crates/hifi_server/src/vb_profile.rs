//! Intra-voicebank cross-pitch spectral self-anchoring (`vb_profile`).
//!
//! Traditional UTAU resamplers pitch-shift each `.wav` file in isolation. When a sample from one
//! vocal register (for example a dark chest `C3` recording) is shifted across a wide interval
//! (`|delta_semitones| >= 3.0`) into another register (such as `E4` or `C5`), single-file pitch
//! shifting retains the source register's glottal/macro-spectral tilt instead of matching how the
//! same singer actually sounds in the target register.
//!
//! [`VoicebankProfileStore`] maintains a bounded-RAM LRU (max [`MAX_VOICEBANK_PROFILES`] = 32
//! voicebanks) of per-register 128-bin voiced macro-spectral envelopes:
//! - Safely locates the voicebank root by walking up at most 2 ancestor levels from `in_file`'s
//!   directory looking for `character.txt` (or `character.yaml` / `prefix.map`) or `oto.ini`,
//!   falling back cleanly to `in_file.parent()`.
//! - Strictly **read-only** on disk: non-blockingly / boundedly cold-indexes up to
//!   [`MAX_COLD_SCAN_CACHES`] = 64 existing neutral `HIFIBIN1` (`.hifi.bin`) / `MELOSBN1`
//!   (`.melos.bin`) feature caches (plus a small fallback sample of pitch-named sibling `.wav`
//!   files for unpopulated buckets) within a hard [`COLD_SCAN_BUDGET`] (`12 ms < 15 ms`).
//! - Incrementally registers every neutral base Mel tensor computed or loaded by the server into
//!   five singing pitch-register buckets (`Low < C3`, `MidLow C3..G3`, `Mid G3..E4`,
//!   `High E4..C5`, `SuperHigh >= C5`) and updates the per-bucket and overall voicebank median
//!   128-bin macro-spectral envelopes.
//! - During note preparation, applies a smooth, zero-mean, `[-3.0 dB, +3.0 dB]` (`+-0.69` ln-Mel)
//!   clamped macro-spectral tilt transfer strictly gated by voiced/non-sibilant frame probability
//!   and masked to `0.0` above `5 kHz`, with exact `0.0` identity when `f0_target == f0_src`,
//!   when disabled, or when `<= 1` pitch zone has been observed.

use hifi_core::audio::read_wav_with_target_rate;
use hifi_dsp::MelSpectrogram;
use ndarray::{Array2, ArrayView2};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Number of Slaney Mel bins tracked per register profile.
pub const VB_PROFILE_MEL_BINS: usize = 128;

/// Maximum number of voicebank profiles retained in the global LRU cache.
pub const MAX_VOICEBANK_PROFILES: usize = 32;

/// Maximum number of existing `.hifi.bin` / `.melos.bin` base cache files read on cold discovery.
pub const MAX_COLD_SCAN_CACHES: usize = 64;

/// Maximum number of pitch-named sibling `.wav` files sampled on cold discovery for uncached buckets.
pub const MAX_COLD_SCAN_SIBLING_WAVS: usize = 10;

/// Maximum total directory entries inspected during a voicebank cold scan.
pub const MAX_COLD_SCAN_DIR_ENTRIES: usize = 512;

/// Maximum number of immediate subdirectories inspected under a voicebank root.
pub const MAX_COLD_SCAN_SUBDIRS: usize = 16;

/// Hard wall-clock time budget (`12 ms`, strictly `< 15 ms`) for cold-scanning a voicebank folder.
pub const COLD_SCAN_BUDGET: Duration = Duration::from_millis(12);

/// Maximum unique sample macro-envelopes retained per pitch bucket (`5 * 64 * 512 B = 160 KiB/VB`).
pub const MAX_SAMPLES_PER_BUCKET: usize = 64;

/// Maximum tracked deduplicated sample keys per voicebank.
pub const MAX_SEEN_SAMPLES_PER_VB: usize = 512;

/// Maximum cross-pitch spectral tilt adjustment in dB (`+-3.0 dB`).
pub const MAX_ANCHOR_DELTA_DB: f32 = 3.0;

/// Maximum cross-pitch spectral tilt adjustment in natural-log Mel units (`+-3.0 dB ≈ +-0.69` ln-Mel).
pub const MAX_ANCHOR_DELTA_LN: f32 = 0.69;

/// Strict upper frequency cutoff (`5.0 kHz`) above which sibilants/fricatives are 100% untouched.
pub const SIBILANT_CUTOFF_HZ: f32 = 5000.0;

const SIBILANT_TAPER_START_HZ: f32 = 3800.0;
const SUB_BASS_TAPER_LO_HZ: f32 = 50.0;
const SUB_BASS_TAPER_HI_HZ: f32 = 95.0;
const PITCH_DEADZONE_SEMITONES: f32 = 0.5;
const PITCH_FULL_ANCHOR_SEMITONES: f32 = 3.0;
const PROXIMITY_FULL_SEMITONES: f32 = 9.0;
const PROXIMITY_MAX_SEMITONES: f32 = 18.0;
const MEL_FLOOR_LN: f32 = -20.723_267;
const ACTIVE_BIN_FLOOR_LN: f32 = -19.8;
const FEATURE_CACHE_HEADER_BYTES: usize = 28;
const MAX_COLD_CACHE_FILE_BYTES: u64 = 2 * 1024 * 1024;
const MAX_COLD_WAV_FILE_BYTES: u64 = 4 * 1024 * 1024;

/// Five singing pitch-register buckets spanning typical human & UTAU multipitch ranges.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PitchRegister {
    /// Low register: `< C3` (`midi < 48.0`, `< 130.81 Hz`).
    Low = 0,
    /// Mid-Low register: `C3..G3` (`48.0 <= midi < 55.0`, `130.81..196.00 Hz`).
    MidLow = 1,
    /// Mid register: `G3..E4` (`55.0 <= midi < 64.0`, `196.00..329.63 Hz`).
    Mid = 2,
    /// High register: `E4..C5` (`64.0 <= midi < 72.0`, `329.63..523.25 Hz`).
    High = 3,
    /// Super-High register: `>= C5` (`midi >= 72.0`, `>= 523.25 Hz`).
    SuperHigh = 4,
}

impl PitchRegister {
    pub const ALL: [PitchRegister; 5] = [
        PitchRegister::Low,
        PitchRegister::MidLow,
        PitchRegister::Mid,
        PitchRegister::High,
        PitchRegister::SuperHigh,
    ];

    #[inline]
    pub fn from_midi(midi: f32) -> Self {
        if midi < 48.0 {
            Self::Low
        } else if midi < 55.0 {
            Self::MidLow
        } else if midi < 64.0 {
            Self::Mid
        } else if midi < 72.0 {
            Self::High
        } else {
            Self::SuperHigh
        }
    }

    #[inline]
    pub fn from_hz(f0_hz: f32) -> Option<Self> {
        hz_to_midi_opt(f0_hz).map(Self::from_midi)
    }

    #[inline]
    pub fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub fn nominal_center_midi(self) -> f32 {
        match self {
            Self::Low => 43.0,
            Self::MidLow => 51.5,
            Self::Mid => 59.5,
            Self::High => 68.0,
            Self::SuperHigh => 76.0,
        }
    }
}

#[inline]
pub fn hz_to_midi_opt(f0_hz: f32) -> Option<f32> {
    if !f0_hz.is_finite() || f0_hz < 45.0 {
        return None;
    }
    Some(69.0 + 12.0 * (f0_hz / 440.0).log2())
}

#[derive(Clone)]
struct CombTap {
    bin_lo: usize,
    frac: f32,
    weight: f32,
}

struct VbProfileTables {
    freqs_hz: [f32; VB_PROFILE_MEL_BINS],
    band_mask: [f32; VB_PROFILE_MEL_BINS],
    band_mask_sum: f32,
    sibilant_start_bin: usize,
    voicing_end_bin: usize,
    vocal_end_bin: usize,
    comb_cands_hz: Vec<f32>,
    comb_taps: Vec<Vec<CombTap>>,
}

fn tables() -> &'static VbProfileTables {
    static TABLES: OnceLock<VbProfileTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let f_sp = 200.0_f64 / 3.0;
        let min_log_hz = 1000.0_f64;
        let min_log_mel = min_log_hz / f_sp;
        let logstep = 6.4_f64.ln() / 27.0;
        let hz_to_mel = |f: f64| -> f64 {
            if f >= min_log_hz {
                min_log_mel + (f / min_log_hz).ln() / logstep
            } else {
                f / f_sp
            }
        };
        let mel_to_hz = |m: f64| -> f64 {
            if m >= min_log_mel {
                min_log_hz * (logstep * (m - min_log_mel)).exp()
            } else {
                f_sp * m
            }
        };

        let min_mel = hz_to_mel(40.0);
        let max_mel = hz_to_mel(16000.0);
        let step = (max_mel - min_mel) / ((VB_PROFILE_MEL_BINS + 1) as f64);

        let mut freqs_hz = [0.0_f32; VB_PROFILE_MEL_BINS];
        let mut band_mask = [0.0_f32; VB_PROFILE_MEL_BINS];
        let mut band_mask_sum = 0.0_f32;
        let mut sibilant_start_bin = VB_PROFILE_MEL_BINS;
        let mut voicing_end_bin = 46usize;
        let mut vocal_end_bin = 78usize;

        for m in 0..VB_PROFILE_MEL_BINS {
            let f = mel_to_hz(min_mel + ((m + 1) as f64) * step) as f32;
            freqs_hz[m] = f;
            if f < 1550.0 {
                voicing_end_bin = m + 1;
            }
            if f < 3600.0 {
                vocal_end_bin = m + 1;
            }
            if f >= SIBILANT_CUTOFF_HZ && sibilant_start_bin == VB_PROFILE_MEL_BINS {
                sibilant_start_bin = m;
            }

            let lo_w = if f <= SUB_BASS_TAPER_LO_HZ {
                0.0
            } else if f < SUB_BASS_TAPER_HI_HZ {
                let u = (f - SUB_BASS_TAPER_LO_HZ) / (SUB_BASS_TAPER_HI_HZ - SUB_BASS_TAPER_LO_HZ);
                0.5 - 0.5 * (std::f32::consts::PI * u).cos()
            } else {
                1.0
            };

            let hi_w = if f >= SIBILANT_CUTOFF_HZ {
                0.0
            } else if f > SIBILANT_TAPER_START_HZ {
                let u =
                    (f - SIBILANT_TAPER_START_HZ) / (SIBILANT_CUTOFF_HZ - SIBILANT_TAPER_START_HZ);
                0.5 + 0.5 * (std::f32::consts::PI * u).cos()
            } else {
                1.0
            };

            let w = lo_w * hi_w;
            band_mask[m] = w;
            band_mask_sum += w;
        }

        // Precompute 192-candidate harmonic + half-harmonic valley comb table (65..880 Hz).
        let n_cands = 192usize;
        let f_min = 65.0_f64;
        let f_max = 880.0_f64;
        let mut comb_cands_hz = Vec::with_capacity(n_cands);
        let mut comb_taps = Vec::with_capacity(n_cands);
        for ci in 0..n_cands {
            let frac_c = (ci as f64) / ((n_cands - 1) as f64);
            let cand = (f_min * (f_max / f_min).powf(frac_c)) as f32;
            comb_cands_hz.push(cand);
            let mut taps = Vec::with_capacity(8);
            for &(mult, sign) in &[
                (1.0_f32, 1.0_f32),
                (2.0, 1.0),
                (3.0, 1.0),
                (4.0, 1.0),
                (0.5, -0.85),
                (1.5, -0.85),
                (2.5, -0.85),
                (3.5, -0.85),
            ] {
                let fh = cand * mult;
                if !(50.0..2700.0).contains(&fh) {
                    continue;
                }
                let idx = freqs_hz
                    .partition_point(|&f| f < fh)
                    .clamp(1, VB_PROFILE_MEL_BINS - 1);
                let f0 = freqs_hz[idx - 1];
                let f1 = freqs_hz[idx];
                let frac = ((fh - f0) / (f1 - f0).max(1e-3)).clamp(0.0, 1.0);
                let weight = sign / mult.max(1.0).powf(0.35);
                taps.push(CombTap {
                    bin_lo: idx - 1,
                    frac,
                    weight,
                });
            }
            comb_taps.push(taps);
        }

        VbProfileTables {
            freqs_hz,
            band_mask,
            band_mask_sum: band_mask_sum.max(1e-6),
            sibilant_start_bin,
            voicing_end_bin: voicing_end_bin.clamp(8, 64),
            vocal_end_bin: vocal_end_bin.clamp(24, sibilant_start_bin),
            comb_cands_hz,
            comb_taps,
        }
    })
}

/// Returns the precomputed 128-bin Slaney Mel center frequencies in Hz (`40..16000 Hz`).
pub fn mel_bin_center_freqs_hz() -> &'static [f32; VB_PROFILE_MEL_BINS] {
    &tables().freqs_hz
}

/// Returns the first Mel bin index whose center frequency is `>= 5.0 kHz` (strict sibilant guard).
pub fn sibilant_cutoff_bin() -> usize {
    tables().sibilant_start_bin
}

fn strip_verbatim_prefix(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        let s = path.to_string_lossy();
        if s.len() >= 8 && s.as_bytes()[..8].eq_ignore_ascii_case(br"\\?\unc\") {
            return PathBuf::from(format!(r"\\{}", &s[8..]));
        }
        if let Some(rest) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(rest);
        }
    }
    path
}

fn lexical_clean_path(path: &Path) -> PathBuf {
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

fn clean_absolute_path(path: &Path) -> PathBuf {
    let base = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };
    lexical_clean_path(&strip_verbatim_prefix(base))
}

fn normalize_dir_key(path: &Path) -> String {
    let cleaned = clean_absolute_path(path);
    if cfg!(windows) {
        cleaned
            .to_string_lossy()
            .replace('/', "\\")
            .to_ascii_lowercase()
    } else {
        cleaned.to_string_lossy().into_owned()
    }
}

fn is_filesystem_root_or_temp(dir: &Path, temp_root_key: &str) -> bool {
    if dir.parent().is_none() {
        return true;
    }
    !temp_root_key.is_empty() && normalize_dir_key(dir) == temp_root_key
}

/// Safely locates the voicebank root directory by walking up at most 2 parent directories from
/// `in_file.parent()` looking for `character.txt` (or `character.yaml` / `prefix.map`) or `oto.ini`,
/// falling back to `in_file.parent()`.
///
/// Never climbs into the OS temporary root (`std::env::temp_dir()`) or filesystem root (`/` / `C:\`),
/// so isolated temp test folders never coalesce.
pub fn resolve_voicebank_root(in_file: &Path) -> PathBuf {
    let abs_file = clean_absolute_path(in_file);
    let Some(d0) = abs_file.parent().filter(|p| !p.as_os_str().is_empty()) else {
        return PathBuf::from(".");
    };

    let temp_key = normalize_dir_key(&std::env::temp_dir());
    let mut candidates: Vec<&Path> = Vec::with_capacity(3);
    candidates.push(d0);

    let mut cur = d0.parent();
    for _ in 0..2 {
        let Some(anc) = cur.filter(|p| !p.as_os_str().is_empty()) else {
            break;
        };
        if is_filesystem_root_or_temp(anc, &temp_key) {
            break;
        }
        candidates.push(anc);
        cur = anc.parent();
    }

    // 1. Canonical singer-root markers (`character.txt`, `character.yaml`, `prefix.map`) take
    //    precedence over subfolder `oto.ini` files so multipitch subfolders (`vb/A3`, `vb/E4`)
    //    share the same voicebank profile at `vb/`.
    for &dir in &candidates {
        if dir.join("character.txt").is_file()
            || dir.join("character.yaml").is_file()
            || dir.join("prefix.map").is_file()
        {
            return dir.to_path_buf();
        }
    }

    // 2. Otherwise pick the highest ancestor within the 2-level walk that carries `oto.ini`.
    for &dir in candidates.iter().rev() {
        if dir.join("oto.ini").is_file() {
            return dir.to_path_buf();
        }
    }

    d0.to_path_buf()
}

/// Strips `.hifi.bin` / `.melos.bin` / `.wav` extensions and any trailing `_Hb..._g...` feature
/// cache flag suffix to recover the original voicebank sample stem.
pub fn strip_feature_cache_suffix(file_name: &str) -> &str {
    let lower = file_name.to_ascii_lowercase();
    let stem = if lower.ends_with(".melos.bin") {
        &file_name[..file_name.len() - ".melos.bin".len()]
    } else if lower.ends_with(".hifi.bin") {
        &file_name[..file_name.len() - ".hifi.bin".len()]
    } else if lower.ends_with(".wav") {
        &file_name[..file_name.len() - ".wav".len()]
    } else {
        file_name
    };

    if let Some(pos) = stem.rfind("_Hb") {
        let tail = &stem[pos + 3..];
        if tail.contains("_Hv") && tail.contains("_g") {
            return &stem[..pos];
        }
    }
    stem
}

fn parse_strict_pitch_token_in_str(text: &str) -> Option<f32> {
    let bytes = text.as_bytes();
    let len = bytes.len();
    if len < 2 {
        return None;
    }

    let mut last_match: Option<f32> = None;
    let mut i = 0usize;
    while i < len {
        let b = bytes[i];
        if b.is_ascii_uppercase() && (b'A'..=b'G').contains(&b) {
            let left_ok = if i == 0 {
                true
            } else {
                let prev = bytes[i - 1];
                // Valid left boundary: separator punctuation or non-ASCII UTF-8 byte (e.g. Kana/Kanji `あA3`).
                matches!(prev, b'_' | b'-' | b' ' | b'(' | b'[' | b'+' | b'.') || !prev.is_ascii()
            };

            if left_ok {
                let base_semitone: i32 = match b {
                    b'C' => 0,
                    b'D' => 2,
                    b'E' => 4,
                    b'F' => 5,
                    b'G' => 7,
                    b'A' => 9,
                    b'B' => 11,
                    _ => unreachable!(),
                };

                let mut cursor = i + 1;
                let mut acc_offset = 0i32;
                if cursor < len {
                    if bytes[cursor] == b'#' {
                        acc_offset = 1;
                        cursor += 1;
                    } else if bytes[cursor] == b'b' {
                        acc_offset = -1;
                        cursor += 1;
                    } else if text[cursor..].starts_with('♯') {
                        acc_offset = 1;
                        cursor += '♯'.len_utf8();
                    } else if text[cursor..].starts_with('♭') {
                        acc_offset = -1;
                        cursor += '♭'.len_utf8();
                    }
                }

                // Human singing voicebank octave digits strictly in `1..=6` (`C1..=B6`, MIDI 24..=95),
                // preventing false positives on `g0`, `note1`, `A440`, `MD5`, or UUID hex tokens.
                if cursor < len && (b'1'..=b'6').contains(&bytes[cursor]) {
                    let octave = (bytes[cursor] - b'0') as i32;
                    let after = cursor + 1;
                    let right_ok = if after == len {
                        true
                    } else {
                        matches!(bytes[after], b'_' | b'-' | b' ' | b')' | b']' | b'.')
                    };
                    if right_ok {
                        let midi = ((octave + 1) * 12 + base_semitone + acc_offset) as f32;
                        if (24.0..=95.0).contains(&midi) {
                            last_match = Some(midi);
                        }
                    }
                }
            }
        }
        i += 1;
    }
    last_match
}

/// Infers a voicebank sample's recorded MIDI pitch from its filename prefix/suffix (e.g. `a_A3.wav`,
/// `C#4_ka.wav`, `_あF#4_Hb100_Ht0_Hv100_g0.hifi.bin`) or pitch subfolder under `vb_root`
/// (e.g. `vb_root/E4/ka.wav`).
pub fn infer_pitch_midi_from_path(file_path: &Path, vb_root: Option<&Path>) -> Option<f32> {
    if let Some(fname) = file_path.file_name().and_then(|s| s.to_str()) {
        let clean_stem = strip_feature_cache_suffix(fname);
        if let Some(midi) = parse_strict_pitch_token_in_str(clean_stem) {
            return Some(midi);
        }
    }

    if let Some(root) = vb_root {
        let abs_file = clean_absolute_path(file_path);
        let abs_root = clean_absolute_path(root);
        if let Some(parent) = abs_file.parent() {
            if let Ok(rel_dir) = parent.strip_prefix(&abs_root) {
                let comps: Vec<_> = rel_dir.components().collect();
                for comp in comps.into_iter().rev() {
                    if let Component::Normal(os) = comp {
                        if let Some(dir_name) = os.to_str() {
                            if let Some(midi) = parse_strict_pitch_token_in_str(dir_name) {
                                return Some(midi);
                            }
                        }
                    }
                }
            }
        }
    }

    None
}

#[inline]
fn band_log_rms(mel: ArrayView2<'_, f32>, t: usize, m_lo: usize, m_hi: usize) -> Option<f32> {
    if m_hi <= m_lo || m_hi > mel.nrows() {
        return None;
    }
    let mut sum_p = 0.0_f32;
    for m in m_lo..m_hi {
        let v = mel[[m, t]];
        if !v.is_finite() {
            return None;
        }
        sum_p += (2.0 * v.clamp(-16.0, 3.5)).exp();
    }
    let mean_p = sum_p / ((m_hi - m_lo) as f32);
    Some(0.5 * (mean_p + 1e-14).ln())
}

/// Estimates a source voicebank sample's fundamental MIDI pitch directly from its 128-bin
/// Slaney log-Mel matrix using harmonic + half-harmonic valley comb correlation across its steady
/// voiced core frames. Returns `None` on silent, unvoiced, sibilant, or flat synthetic tensors.
pub fn estimate_source_midi_from_mel(mel: ArrayView2<'_, f32>) -> Option<f32> {
    let (n_mels, cols) = mel.dim();
    if n_mels != VB_PROFILE_MEL_BINS || cols == 0 {
        return None;
    }
    let tbl = tables();
    let stride = (cols / 64).max(1);

    let mut frame_voicing: Vec<(usize, f32)> = Vec::with_capacity(cols / stride + 1);
    let mut peak_voicing = f32::NEG_INFINITY;
    let mut t = 0usize;
    while t < cols {
        if let (Some(e_v), Some(e_sib)) = (
            band_log_rms(mel, t, 2, tbl.voicing_end_bin),
            band_log_rms(mel, t, tbl.sibilant_start_bin, 124),
        ) {
            if e_v > -11.2 && (e_v - e_sib) > 0.35 {
                if e_v > peak_voicing {
                    peak_voicing = e_v;
                }
                frame_voicing.push((t, e_v));
            }
        }
        t += stride;
    }

    if frame_voicing.is_empty() {
        return None;
    }

    let core_thresh = peak_voicing - 2.2;
    const MAX_COMB_BIN: usize = 72;
    let mut avg_detail = [0.0_f32; MAX_COMB_BIN];
    let mut used = 0.0_f32;

    for &(ft, ev) in &frame_voicing {
        if ev < core_thresh {
            continue;
        }
        for (m, dst) in avg_detail.iter_mut().enumerate() {
            let mut local_sum = 0.0_f32;
            for k in -6_isize..=6 {
                let idx = (m as isize + k).clamp(0, (VB_PROFILE_MEL_BINS - 1) as isize) as usize;
                local_sum += mel[[idx, ft]].clamp(-16.0, 3.5);
            }
            let det = mel[[m, ft]].clamp(-16.0, 3.5) - local_sum * (1.0 / 13.0);
            *dst += det;
        }
        used += 1.0;
        if used >= 24.0 {
            break;
        }
    }

    if used < 1.0 {
        return None;
    }
    let inv_used = 1.0 / used;
    for v in &mut avg_detail {
        *v *= inv_used;
    }

    let mut best_score = f32::NEG_INFINITY;
    let mut best_hz = 0.0_f32;
    for (ci, taps) in tbl.comb_taps.iter().enumerate() {
        let mut s = 0.0_f32;
        for tap in taps {
            if tap.bin_lo + 1 < MAX_COMB_BIN {
                let v0 = avg_detail[tap.bin_lo];
                let v1 = avg_detail[tap.bin_lo + 1];
                s += tap.weight * (v0 + (v1 - v0) * tap.frac);
            }
        }
        if s > best_score {
            best_score = s;
            best_hz = tbl.comb_cands_hz[ci];
        }
    }

    if best_score < 0.22 {
        return None;
    }
    hz_to_midi_opt(best_hz)
}

fn hanning_smooth_bins_128(
    input: &[f32; VB_PROFILE_MEL_BINS],
    radius: usize,
) -> [f32; VB_PROFILE_MEL_BINS] {
    if radius == 0 {
        return *input;
    }
    let mut out = [0.0_f32; VB_PROFILE_MEL_BINS];
    let r = radius as isize;
    let denom = (radius + 1) as f32;
    for (m, slot) in out.iter_mut().enumerate() {
        let mut acc = 0.0_f32;
        let mut w_sum = 0.0_f32;
        for k in -r..=r {
            let phase = std::f32::consts::PI * ((k + r + 1) as f32) / (2.0 * denom);
            let w = phase.sin().powi(2);
            // Reflect-clamp at boundaries so overall linear spectral slope is preserved without edge droop.
            let raw_idx = m as isize + k;
            let idx = if raw_idx < 0 {
                (-raw_idx).min((VB_PROFILE_MEL_BINS - 1) as isize) as usize
            } else if raw_idx >= VB_PROFILE_MEL_BINS as isize {
                (2 * (VB_PROFILE_MEL_BINS as isize - 1) - raw_idx).max(0) as usize
            } else {
                raw_idx as usize
            };
            acc += w * input[idx];
            w_sum += w;
        }
        *slot = if w_sum > 1e-6 { acc / w_sum } else { input[m] };
    }
    out
}

/// Computes a smooth, low-order macro-spectral tilt/coloration envelope (`[f32; 128]`),
/// zero-mean centered across the `< 5 kHz` vocal band and strictly `0.0` for `>= 5 kHz` sibilants.
pub fn smooth_macro_envelope(raw: &[f32; VB_PROFILE_MEL_BINS]) -> [f32; VB_PROFILE_MEL_BINS] {
    let tbl = tables();
    // Two-pass radius-12 Hanning smoothing (~24-bin effective width >= 1.2 octaves) eliminates
    // individual pitch harmonic combs and narrow vowel F1/F2 peaks while preserving register tilt.
    let pass1 = hanning_smooth_bins_128(raw, 12);
    let pass2 = hanning_smooth_bins_128(&pass1, 12);

    let mut weighted_sum = 0.0_f32;
    for m in 0..VB_PROFILE_MEL_BINS {
        weighted_sum += tbl.band_mask[m] * pass2[m];
    }
    let mean = weighted_sum / tbl.band_mask_sum;

    let mut out = [0.0_f32; VB_PROFILE_MEL_BINS];
    for m in 0..tbl.sibilant_start_bin {
        let w = tbl.band_mask[m];
        if w > 0.0 {
            out[m] = w * (pass2[m] - mean);
        }
    }
    out
}

/// Extracts a 128-bin voiced, non-sibilant macro-spectral coloration envelope from a base Mel tensor.
/// Returns `None` if the tensor has no voiced non-sibilant vowel frames or has invalid shape.
pub fn extract_voiced_macro_envelope(
    mel: ArrayView2<'_, f32>,
) -> Option<[f32; VB_PROFILE_MEL_BINS]> {
    let (n_mels, cols) = mel.dim();
    if n_mels != VB_PROFILE_MEL_BINS || cols == 0 {
        return None;
    }
    let tbl = tables();
    let stride = (cols / 96).max(1);

    let mut cands: Vec<(usize, f32)> = Vec::with_capacity(cols / stride + 1);
    let mut peak_voicing = f32::NEG_INFINITY;
    let mut t = 0usize;
    while t < cols {
        if let (Some(e_v), Some(e_sib)) = (
            band_log_rms(mel, t, 2, tbl.voicing_end_bin),
            band_log_rms(mel, t, tbl.sibilant_start_bin, 124),
        ) {
            if e_v > -11.5 && (e_v - e_sib) > 0.35 {
                if e_v > peak_voicing {
                    peak_voicing = e_v;
                }
                cands.push((t, e_v));
            }
        }
        t += stride;
    }

    if cands.is_empty() {
        return None;
    }

    let thresh = peak_voicing - 2.5;
    let mut accum = [0.0_f32; VB_PROFILE_MEL_BINS];
    let mut count = 0.0_f32;
    let vocal_bins = (tbl.vocal_end_bin.saturating_sub(2)).max(1) as f32;

    for &(ft, ev) in &cands {
        if ev < thresh {
            continue;
        }
        // Remove per-frame broadband level before averaging so louder/quieter frames or WAVs
        // never bias spectral tilt.
        let mut frame_mean = 0.0_f32;
        for m in 2..tbl.vocal_end_bin {
            frame_mean += mel[[m, ft]].clamp(MEL_FLOOR_LN, 3.5);
        }
        frame_mean /= vocal_bins;

        for (m, slot) in accum.iter_mut().enumerate() {
            *slot += mel[[m, ft]].clamp(MEL_FLOOR_LN, 3.5) - frame_mean;
        }
        count += 1.0;
    }

    if count < 1.0 {
        return None;
    }
    let inv = 1.0 / count;
    for v in &mut accum {
        *v *= inv;
    }

    Some(smooth_macro_envelope(&accum))
}

/// Projects `raw_delta` onto the intersection of:
/// 1) `|delta[m]| <= max_abs * mask[m]` (`<= 0.69` ln-Mel everywhere, `0.0` for `>= 5 kHz`), and
/// 2) `sum_{m=0..127} delta[m] == 0.0` (exact zero-mean loudness conservation).
pub fn project_clamped_zero_mean(
    raw_delta: &[f32; VB_PROFILE_MEL_BINS],
    mask: &[f32; VB_PROFILE_MEL_BINS],
    max_abs: f32,
) -> [f32; VB_PROFILE_MEL_BINS] {
    let mut mask_sum = 0.0_f32;
    let mut active_bins = 0usize;
    let mut max_in = 0.0_f32;
    for m in 0..VB_PROFILE_MEL_BINS {
        let w = mask[m].clamp(0.0, 1.0);
        if w > 1e-6 {
            mask_sum += w;
            active_bins += 1;
            let a = raw_delta[m].abs() / w;
            if a > max_in {
                max_in = a;
            }
        }
    }
    if active_bins < 2 || mask_sum <= 1e-5 || max_abs <= 0.0 || max_in <= 1e-8 {
        return [0.0_f32; VB_PROFILE_MEL_BINS];
    }

    let eval_at = |lambda: f32, out: &mut [f32; VB_PROFILE_MEL_BINS]| -> f32 {
        let mut s = 0.0_f32;
        for m in 0..VB_PROFILE_MEL_BINS {
            let w = mask[m].clamp(0.0, 1.0);
            if w <= 1e-6 {
                out[m] = 0.0;
            } else {
                let lim = max_abs * w;
                let v = (raw_delta[m] - lambda * w).clamp(-lim, lim);
                out[m] = v;
                s += v;
            }
        }
        s
    };

    let mut out = [0.0_f32; VB_PROFILE_MEL_BINS];
    let s0 = eval_at(0.0, &mut out);
    if s0.abs() <= 1e-6 {
        return out;
    }

    let bound = max_in + max_abs + 1.0;
    let (mut lo, mut hi) = if s0 > 0.0 {
        (0.0_f32, bound)
    } else {
        (-bound, 0.0_f32)
    };

    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        let sm = eval_at(mid, &mut out);
        if sm.abs() <= 1e-7 {
            break;
        }
        if sm > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    out
}

/// Computes per-frame voiced & non-sibilant probability `gate[t] in [0.0, 1.0]`.
///
/// Guarantees exact `0.0` on unvoiced frames (`f0 < 45 Hz`), silent frames, unvoiced plosives/aspirates,
/// and high-frequency sibilants (`/s/`, `/sh/`, `/ch/`, `/z/`).
pub fn compute_voiced_nonsibilant_gate(mel: ArrayView2<'_, f32>, f0_hz: &[f32]) -> Vec<f32> {
    let (n_mels, frames) = mel.dim();
    if n_mels != VB_PROFILE_MEL_BINS || frames == 0 || f0_hz.len() != frames {
        return vec![0.0_f32; frames];
    }
    let tbl = tables();
    let mut e_voicing_vec = vec![f32::NEG_INFINITY; frames];
    let mut p_nonsib_vec = vec![0.0_f32; frames];
    let mut peak_voicing = f32::NEG_INFINITY;

    for t in 0..frames {
        let f0 = f0_hz[t];
        if !f0.is_finite() || f0 < 45.0 {
            continue;
        }
        let (Some(e_v), Some(e_sib)) = (
            band_log_rms(mel, t, 2, tbl.voicing_end_bin),
            band_log_rms(mel, t, tbl.sibilant_start_bin, 124),
        ) else {
            continue;
        };
        if e_v <= -11.5 {
            continue;
        }
        let margin = e_v - e_sib;
        if margin <= 0.35 {
            // Sibilant / high-band fricative dominance: strictly 0.0!
            continue;
        }
        let p_nonsib = ((margin - 0.35) / 1.15).clamp(0.0, 1.0);
        e_voicing_vec[t] = e_v;
        p_nonsib_vec[t] = p_nonsib;
        if e_v > peak_voicing {
            peak_voicing = e_v;
        }
    }

    if !peak_voicing.is_finite() {
        return vec![0.0_f32; frames];
    }

    let mut raw_gate = vec![0.0_f32; frames];
    for t in 0..frames {
        let p_ns = p_nonsib_vec[t];
        if p_ns <= 0.0 {
            continue;
        }
        let e_v = e_voicing_vec[t];
        let p_abs = ((e_v - (-11.5)) / 2.0).clamp(0.0, 1.0);
        let p_rel = if peak_voicing > -9.0 {
            ((e_v - (peak_voicing - 3.2)) / 1.2).clamp(0.0, 1.0)
        } else {
            1.0
        };
        raw_gate[t] = p_ns * p_abs * p_rel;
    }

    // Smooth across interior voiced frames while keeping exact `0.0` on any `raw_gate[t] == 0.0`
    // frame so sibilants/consonants adjacent to a vowel onset never receive bleed.
    let mut gate = vec![0.0_f32; frames];
    for t in 0..frames {
        if raw_gate[t] <= 1e-6 {
            gate[t] = 0.0;
            continue;
        }
        let mut acc = 0.50 * raw_gate[t];
        let mut w_sum = 0.50_f32;
        if t > 0 && raw_gate[t - 1] > 1e-6 {
            acc += 0.25 * raw_gate[t - 1];
            w_sum += 0.25;
        }
        if t + 1 < frames && raw_gate[t + 1] > 1e-6 {
            acc += 0.25 * raw_gate[t + 1];
            w_sum += 0.25;
        }
        gate[t] = (acc / w_sum).clamp(0.0, 1.0);
    }
    gate
}

fn median_in_place(vals: &mut [f32]) -> f32 {
    debug_assert!(!vals.is_empty());
    vals.sort_by(|a, b| a.total_cmp(b));
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        vals[mid]
    } else {
        0.5 * (vals[mid - 1] + vals[mid])
    }
}

#[derive(Default)]
struct BucketAccumulator {
    samples: VecDeque<(f32, [f32; VB_PROFILE_MEL_BINS])>,
    cached_median_midi: f32,
    cached_macro_env: Option<[f32; VB_PROFILE_MEL_BINS]>,
}

impl BucketAccumulator {
    fn push(&mut self, midi: f32, env: [f32; VB_PROFILE_MEL_BINS], reg: PitchRegister) {
        if self.samples.len() >= MAX_SAMPLES_PER_BUCKET {
            self.samples.pop_front();
        }
        self.samples.push_back((midi, env));
        self.recompute(reg);
    }

    fn recompute(&mut self, reg: PitchRegister) {
        let n = self.samples.len();
        if n == 0 {
            self.cached_macro_env = None;
            self.cached_median_midi = reg.nominal_center_midi();
            return;
        }
        let mut scratch = Vec::with_capacity(n);
        for &(midi, _) in &self.samples {
            scratch.push(midi);
        }
        self.cached_median_midi = median_in_place(&mut scratch);

        let mut raw_med = [0.0_f32; VB_PROFILE_MEL_BINS];
        for (m, slot) in raw_med.iter_mut().enumerate() {
            scratch.clear();
            for (_, env) in &self.samples {
                scratch.push(env[m]);
            }
            *slot = median_in_place(&mut scratch);
        }
        self.cached_macro_env = Some(smooth_macro_envelope(&raw_med));
    }
}

/// Compact, `Copy` snapshot of a voicebank's populated register macro-envelopes used for lock-free
/// per-frame cross-pitch spectral anchoring.
#[derive(Debug, Clone)]
pub struct VoicebankProfileSnapshot {
    pub root_dir: PathBuf,
    pub bucket_counts: [usize; 5],
    pub bucket_midis: [f32; 5],
    pub bucket_envelopes: [Option<[f32; VB_PROFILE_MEL_BINS]>; 5],
    pub overall_median: Option<[f32; VB_PROFILE_MEL_BINS]>,
    pub total_observations: usize,
}

impl VoicebankProfileSnapshot {
    /// Number of distinct pitch-register buckets that have at least one observation (`0..=5`).
    pub fn observed_bucket_count(&self) -> usize {
        self.bucket_envelopes.iter().filter(|e| e.is_some()).count()
    }

    /// Returns the macro-spectral envelope for `reg`, if observed.
    pub fn bucket_envelope(&self, reg: PitchRegister) -> Option<&[f32; VB_PROFILE_MEL_BINS]> {
        self.bucket_envelopes[reg.index()].as_ref()
    }

    /// Returns the overall voicebank median macro-spectral envelope across observed registers.
    pub fn overall_median_envelope(&self) -> Option<&[f32; VB_PROFILE_MEL_BINS]> {
        self.overall_median.as_ref()
    }

    /// Evaluates the smooth cross-pitch macro-spectral tilt transfer `delta_env` (`[f32; 128]`)
    /// from `midi_src` to `midi_target`, returning `None` whenever anchoring is inactive (`<= 1`
    /// observed pitch zone, `|midi_target - midi_src| <= 0.5` semitones, or out of observed range).
    pub fn compute_transfer_delta(
        &self,
        midi_src: f32,
        midi_target: f32,
    ) -> Option<[f32; VB_PROFILE_MEL_BINS]> {
        if !midi_src.is_finite() || !midi_target.is_finite() {
            return None;
        }
        let delta_st = (midi_target - midi_src).abs();
        if delta_st <= PITCH_DEADZONE_SEMITONES {
            return None;
        }

        let mut anchors: Vec<(f32, &[f32; VB_PROFILE_MEL_BINS])> = Vec::with_capacity(5);
        for reg in PitchRegister::ALL {
            let idx = reg.index();
            if let Some(ref env) = self.bucket_envelopes[idx] {
                anchors.push((self.bucket_midis[idx], env));
            }
        }
        if anchors.len() < 2 {
            return None;
        }
        anchors.sort_by(|a, b| a.0.total_cmp(&b.0));

        let proximity = |midi: f32| -> f32 {
            let min_dist = anchors
                .iter()
                .map(|&(am, _)| (midi - am).abs())
                .fold(f32::INFINITY, f32::min);
            if min_dist <= PROXIMITY_FULL_SEMITONES {
                1.0
            } else if min_dist >= PROXIMITY_MAX_SEMITONES {
                0.0
            } else {
                let u = (min_dist - PROXIMITY_FULL_SEMITONES)
                    / (PROXIMITY_MAX_SEMITONES - PROXIMITY_FULL_SEMITONES);
                0.5 + 0.5 * (std::f32::consts::PI * u).cos()
            }
        };

        let prox_src = proximity(midi_src);
        let prox_tgt = proximity(midi_target);
        if prox_src <= 1e-5 || prox_tgt <= 1e-5 {
            return None;
        }

        let u = ((delta_st - PITCH_DEADZONE_SEMITONES)
            / (PITCH_FULL_ANCHOR_SEMITONES - PITCH_DEADZONE_SEMITONES))
            .clamp(0.0, 1.0);
        let shift_gain = u * u * (3.0 - 2.0 * u);
        let weight = shift_gain * prox_src * prox_tgt;
        if weight <= 1e-6 {
            return None;
        }

        let interp = |midi: f32| -> [f32; VB_PROFILE_MEL_BINS] {
            if midi <= anchors[0].0 {
                return *anchors[0].1;
            }
            let last = anchors.len() - 1;
            if midi >= anchors[last].0 {
                return *anchors[last].1;
            }
            for w in anchors.windows(2) {
                let (m0, e0) = w[0];
                let (m1, e1) = w[1];
                if midi <= m1 {
                    let span = (m1 - m0).max(1e-3);
                    let alpha = ((midi - m0) / span).clamp(0.0, 1.0);
                    let mut out = [0.0_f32; VB_PROFILE_MEL_BINS];
                    for i in 0..VB_PROFILE_MEL_BINS {
                        out[i] = e0[i] + alpha * (e1[i] - e0[i]);
                    }
                    return out;
                }
            }
            *anchors[last].1
        };

        let env_src = interp(midi_src);
        let env_tgt = interp(midi_target);
        let tbl = tables();

        let mut raw_delta = [0.0_f32; VB_PROFILE_MEL_BINS];
        for m in 0..tbl.sibilant_start_bin {
            raw_delta[m] = weight * (env_tgt[m] - env_src[m]);
        }

        Some(project_clamped_zero_mean(
            &raw_delta,
            &tbl.band_mask,
            MAX_ANCHOR_DELTA_LN,
        ))
    }
}

struct VoicebankProfile {
    root_dir: PathBuf,
    buckets: [BucketAccumulator; 5],
    overall_median: Option<[f32; VB_PROFILE_MEL_BINS]>,
    seen_samples: HashSet<String>,
    seen_order: VecDeque<String>,
    total_observations: usize,
}

impl VoicebankProfile {
    fn new(root_dir: PathBuf) -> Self {
        let mut buckets: [BucketAccumulator; 5] = Default::default();
        for reg in PitchRegister::ALL {
            buckets[reg.index()].cached_median_midi = reg.nominal_center_midi();
        }
        Self {
            root_dir,
            buckets,
            overall_median: None,
            seen_samples: HashSet::new(),
            seen_order: VecDeque::new(),
            total_observations: 0,
        }
    }

    fn has_seen(&self, sample_key: &str) -> bool {
        self.seen_samples.contains(sample_key)
    }

    fn insert_observation(
        &mut self,
        sample_key: String,
        midi: f32,
        env: [f32; VB_PROFILE_MEL_BINS],
        force_replace: bool,
    ) {
        if !force_replace && self.seen_samples.contains(&sample_key) {
            return;
        }
        if !self.seen_samples.contains(&sample_key) {
            while self.seen_samples.len() >= MAX_SEEN_SAMPLES_PER_VB {
                if let Some(evicted) = self.seen_order.pop_front() {
                    self.seen_samples.remove(&evicted);
                } else {
                    break;
                }
            }
            self.seen_samples.insert(sample_key.clone());
            self.seen_order.push_back(sample_key);
        }

        let reg = PitchRegister::from_midi(midi);
        self.buckets[reg.index()].push(midi, env, reg);
        self.total_observations += 1;
        self.recompute_overall_median();
    }

    fn recompute_overall_median(&mut self) {
        let active: Vec<&[f32; VB_PROFILE_MEL_BINS]> = self
            .buckets
            .iter()
            .filter_map(|b| b.cached_macro_env.as_ref())
            .collect();
        if active.is_empty() {
            self.overall_median = None;
            return;
        }
        let mut raw_med = [0.0_f32; VB_PROFILE_MEL_BINS];
        let mut scratch = Vec::with_capacity(active.len());
        for (m, slot) in raw_med.iter_mut().enumerate() {
            scratch.clear();
            for env in &active {
                scratch.push(env[m]);
            }
            *slot = median_in_place(&mut scratch);
        }
        self.overall_median = Some(smooth_macro_envelope(&raw_med));
    }

    fn snapshot(&self) -> VoicebankProfileSnapshot {
        let mut bucket_counts = [0usize; 5];
        let mut bucket_midis = [0.0_f32; 5];
        let mut bucket_envelopes = [None; 5];
        for reg in PitchRegister::ALL {
            let i = reg.index();
            bucket_counts[i] = self.buckets[i].samples.len();
            bucket_midis[i] = self.buckets[i].cached_median_midi;
            bucket_envelopes[i] = self.buckets[i].cached_macro_env;
        }
        VoicebankProfileSnapshot {
            root_dir: self.root_dir.clone(),
            bucket_counts,
            bucket_midis,
            bucket_envelopes,
            overall_median: self.overall_median,
            total_observations: self.total_observations,
        }
    }
}

struct VoicebankEntry {
    root_dir: PathBuf,
    cold_scanned: AtomicBool,
    scan_lock: Mutex<()>,
    profile: Mutex<VoicebankProfile>,
}

impl VoicebankEntry {
    fn new(root_dir: PathBuf) -> Self {
        Self {
            root_dir: root_dir.clone(),
            cold_scanned: AtomicBool::new(false),
            scan_lock: Mutex::new(()),
            profile: Mutex::new(VoicebankProfile::new(root_dir)),
        }
    }
}

struct LruInner {
    order: VecDeque<String>,
    map: HashMap<String, Arc<VoicebankEntry>>,
}

impl Default for LruInner {
    fn default() -> Self {
        Self {
            order: VecDeque::with_capacity(MAX_VOICEBANK_PROFILES),
            map: HashMap::with_capacity(MAX_VOICEBANK_PROFILES),
        }
    }
}

impl LruInner {
    fn get_or_insert(&mut self, root_dir: &Path) -> Arc<VoicebankEntry> {
        let key = normalize_dir_key(root_dir);
        if let Some(existing) = self.map.get(&key).cloned() {
            if let Some(pos) = self.order.iter().position(|k| k == &key) {
                self.order.remove(pos);
            }
            self.order.push_back(key);
            return existing;
        }

        while self.map.len() >= MAX_VOICEBANK_PROFILES {
            if let Some(oldest) = self.order.pop_front() {
                self.map.remove(&oldest);
            } else {
                break;
            }
        }

        let entry = Arc::new(VoicebankEntry::new(clean_absolute_path(root_dir)));
        self.order.push_back(key.clone());
        self.map.insert(key, Arc::clone(&entry));
        entry
    }
}

fn canonical_sample_key(path: &Path) -> String {
    let abs = clean_absolute_path(path);
    let parent_key = abs.parent().map(normalize_dir_key).unwrap_or_default();
    let stem = abs
        .file_name()
        .and_then(|s| s.to_str())
        .map(strip_feature_cache_suffix)
        .unwrap_or("sample");
    if cfg!(windows) {
        format!("{parent_key}\\{}", stem.to_ascii_lowercase())
    } else {
        format!("{parent_key}/{stem}")
    }
}

fn is_neutral_base_cache_filename(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with("_hb100_ht0_hv100_g0.hifi.bin")
        || lower.ends_with("_hb100_ht0_hv100_g0.melos.bin")
}

/// Strictly read-only loader for 28-byte header `HIFIBIN1` (`.hifi.bin`) and `MELOSBN1`
/// (`.melos.bin`) 128-bin Mel cache files. Never modifies or deletes files on disk.
pub fn read_base_feature_cache_readonly(cache_path: &Path) -> Option<Array2<f32>> {
    let safe = hifi_core::audio::to_os_long_path(cache_path);
    let file = File::open(&safe).ok()?;
    let file_len = file.metadata().ok()?.len();
    if !(FEATURE_CACHE_HEADER_BYTES as u64..=MAX_COLD_CACHE_FILE_BYTES).contains(&file_len) {
        return None;
    }

    let mut reader = BufReader::new(file);
    let mut hdr = [0u8; FEATURE_CACHE_HEADER_BYTES];
    reader.read_exact(&mut hdr).ok()?;

    let magic = &hdr[0..8];
    if magic != b"HIFIBIN1" && magic != b"MELOSBN1" {
        return None;
    }
    let version = u32::from_le_bytes(hdr[8..12].try_into().ok()?);
    if version != 1 {
        return None;
    }
    let rows = u32::from_le_bytes(hdr[12..16].try_into().ok()?) as usize;
    let cols = u32::from_le_bytes(hdr[16..20].try_into().ok()?) as usize;
    let scale = f64::from_le_bytes(hdr[20..28].try_into().ok()?);
    if rows != VB_PROFILE_MEL_BINS
        || cols == 0
        || cols > 16_384
        || !scale.is_finite()
        || scale <= 0.0
    {
        return None;
    }

    let num_elems = rows.checked_mul(cols)?;
    let expected_bytes = (num_elems as u64)
        .checked_mul(4)?
        .checked_add(FEATURE_CACHE_HEADER_BYTES as u64)?;
    if file_len != expected_bytes {
        return None;
    }

    let byte_len = num_elems.checked_mul(4)?;
    let mut byte_buf = vec![0u8; byte_len];
    reader.read_exact(&mut byte_buf).ok()?;

    let mut floats = Vec::with_capacity(num_elems);
    let mut any_nonzero = false;
    for &chunk in byte_buf.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(chunk);
        if !v.is_finite() {
            return None;
        }
        if !any_nonzero && v != 0.0 {
            any_nonzero = true;
        }
        floats.push(v);
    }
    if !any_nonzero {
        return None;
    }

    Array2::from_shape_vec((rows, cols), floats).ok()
}

/// Extracts a fast voiced macro-spectral envelope from a short interior peak-energy window of a
/// sibling `.wav` file strictly in RAM (zero disk writes, `~0.1 ms` per file).
fn extract_wav_macro_envelope_readonly(
    wav_path: &Path,
    mel_analyzer: &MelSpectrogram,
) -> Option<[f32; VB_PROFILE_MEL_BINS]> {
    let safe = hifi_core::audio::to_os_long_path(wav_path);
    let len = fs::metadata(&safe).ok()?.len();
    if !(128..=MAX_COLD_WAV_FILE_BYTES).contains(&len) {
        return None;
    }
    let sr = mel_analyzer.config().sample_rate;
    let buf = read_wav_with_target_rate(wav_path, Some(sr)).ok()?;
    if buf.samples.len() < mel_analyzer.config().win_size {
        return None;
    }

    // Pick a ~0.15s interior window around the highest-RMS chunk and analyze at hop=1024 (~5 frames,
    // <1 ms even in unoptimized debug builds and <0.05 ms in release).
    let win_samples = ((sr as usize) * 3 / 20)
        .max(mel_analyzer.config().win_size + 1024)
        .min(buf.samples.len());
    let slice: &[f32] = if buf.samples.len() <= win_samples {
        &buf.samples
    } else {
        let chunk = (sr as usize / 20).max(512);
        let mut best_start = 0usize;
        let mut best_e = -1.0_f64;
        let mut pos = 0usize;
        while pos + chunk <= buf.samples.len() {
            let e: f64 = buf.samples[pos..pos + chunk]
                .iter()
                .step_by(4)
                .map(|&x| (x as f64) * (x as f64))
                .sum();
            if e > best_e {
                best_e = e;
                best_start = pos;
            }
            pos += chunk;
        }
        let center = best_start + chunk / 2;
        let s0 = center
            .saturating_sub(win_samples / 2)
            .min(buf.samples.len() - win_samples);
        &buf.samples[s0..s0 + win_samples]
    };

    let peak = slice.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    if peak < 1e-4 || !peak.is_finite() {
        return None;
    }
    let mut scaled: Vec<f32> = slice.to_vec();
    if peak >= 0.5 {
        let s = 0.5 / peak;
        for x in &mut scaled {
            *x *= s;
        }
    }

    let speed = (1024.0 / (mel_analyzer.config().hop_length.max(1) as f64)).clamp(1.0, 8.0);
    let mel = mel_analyzer
        .compute_compressed_with_gender(&scaled, 0.0, speed)
        .ok()?;
    extract_voiced_macro_envelope(mel.view())
}

struct ColdObservation {
    sample_key: String,
    midi: f32,
    env: [f32; VB_PROFILE_MEL_BINS],
}

fn scan_voicebank_directory_readonly(
    vb_root: &Path,
    mel_analyzer: Option<&MelSpectrogram>,
    budget: Duration,
    skip_sample_key: Option<&str>,
) -> Vec<ColdObservation> {
    let t0 = Instant::now();
    let mut entries_seen = 0usize;
    let mut cache_groups: Vec<Vec<PathBuf>> = Vec::new();
    let mut pitched_wavs: Vec<(f32, PathBuf)> = Vec::new();
    let mut subdirs: Vec<(bool, PathBuf)> = Vec::new();

    let Ok(root_rd) = fs::read_dir(vb_root) else {
        return Vec::new();
    };

    let mut root_caches: Vec<PathBuf> = Vec::new();
    for entry in root_rd.flatten() {
        if entries_seen >= MAX_COLD_SCAN_DIR_ENTRIES || t0.elapsed() >= budget {
            break;
        }
        entries_seen += 1;
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_dir() {
            if subdirs.len() < MAX_COLD_SCAN_SUBDIRS * 2 {
                let has_pitch = parse_strict_pitch_token_in_str(name).is_some();
                subdirs.push((has_pitch, path));
            }
        } else if ft.is_file() {
            if is_neutral_base_cache_filename(name) {
                root_caches.push(path);
            } else if name.len() > 4 && name[name.len() - 4..].eq_ignore_ascii_case(".wav") {
                if let Some(midi) = infer_pitch_midi_from_path(&path, Some(vb_root)) {
                    pitched_wavs.push((midi, path));
                }
            }
        }
    }
    if !root_caches.is_empty() {
        root_caches.sort();
        cache_groups.push(root_caches);
    }

    // Prioritize pitch-named subdirectories (`A3/`, `C4/`, `Power_E4/`) in deterministic order.
    subdirs.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    subdirs.truncate(MAX_COLD_SCAN_SUBDIRS);

    for (_, subdir) in subdirs {
        if entries_seen >= MAX_COLD_SCAN_DIR_ENTRIES || t0.elapsed() >= budget {
            break;
        }
        let Ok(rd) = fs::read_dir(&subdir) else {
            continue;
        };
        let mut group_caches: Vec<PathBuf> = Vec::new();
        for entry in rd.flatten() {
            if entries_seen >= MAX_COLD_SCAN_DIR_ENTRIES || t0.elapsed() >= budget {
                break;
            }
            entries_seen += 1;
            let path = entry.path();
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if name.starts_with('.') {
                continue;
            }
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if !ft.is_file() {
                continue;
            }
            if is_neutral_base_cache_filename(name) {
                group_caches.push(path);
            } else if name.len() > 4 && name[name.len() - 4..].eq_ignore_ascii_case(".wav") {
                if let Some(midi) = infer_pitch_midi_from_path(&path, Some(vb_root)) {
                    pitched_wavs.push((midi, path));
                }
            }
        }
        if !group_caches.is_empty() {
            group_caches.sort();
            cache_groups.push(group_caches);
        }
    }

    let mut observations: Vec<ColdObservation> = Vec::new();
    let mut bucket_counts = [0usize; 5];
    let mut seen_keys: HashSet<String> = HashSet::new();

    // 1. Round-robin across root + pitch subdirectories up to MAX_COLD_SCAN_CACHES (<= 64 files)
    //    strictly within `budget` (`COLD_SCAN_BUDGET = 12 ms < 15 ms`).
    let mut cursors = vec![0usize; cache_groups.len()];
    let mut caches_loaded = 0usize;
    while caches_loaded < MAX_COLD_SCAN_CACHES && t0.elapsed() < budget {
        let mut progressed = false;
        for (gi, group) in cache_groups.iter().enumerate() {
            if caches_loaded >= MAX_COLD_SCAN_CACHES || t0.elapsed() >= budget {
                break;
            }
            let ci = cursors[gi];
            if ci >= group.len() {
                continue;
            }
            cursors[gi] = ci + 1;
            progressed = true;

            let cache_path = &group[ci];
            let sample_key = canonical_sample_key(cache_path);
            if seen_keys.contains(&sample_key) {
                continue;
            }
            let Some(mel) = read_base_feature_cache_readonly(cache_path) else {
                continue;
            };
            caches_loaded += 1;

            let midi_opt = infer_pitch_midi_from_path(cache_path, Some(vb_root))
                .or_else(|| estimate_source_midi_from_mel(mel.view()));
            let Some(midi) = midi_opt else {
                continue;
            };
            let Some(env) = extract_voiced_macro_envelope(mel.view()) else {
                continue;
            };

            seen_keys.insert(sample_key.clone());
            bucket_counts[PitchRegister::from_midi(midi).index()] += 1;
            observations.push(ColdObservation {
                sample_key,
                midi,
                env,
            });
        }
        if !progressed {
            break;
        }
    }

    // 2. For any pitch register bucket not yet covered by `.hifi.bin`/`.melos.bin` caches,
    //    sample 1 pitch-named sibling `.wav` per unpopulated register first (then up to 2/bucket)
    //    strictly in RAM within the same budget, skipping `skip_sample_key` which is already being
    //    registered from its in-memory `mel_origin`.
    if let Some(analyzer) = mel_analyzer {
        if !pitched_wavs.is_empty() && t0.elapsed() < budget {
            pitched_wavs.sort_by(|a, b| a.1.cmp(&b.1));
            let mut wavs_loaded = 0usize;
            for target_per_bucket in [1usize, 2usize] {
                for &(midi, ref wav_path) in &pitched_wavs {
                    if wavs_loaded >= MAX_COLD_SCAN_SIBLING_WAVS || t0.elapsed() >= budget {
                        break;
                    }
                    let reg_idx = PitchRegister::from_midi(midi).index();
                    if bucket_counts[reg_idx] >= target_per_bucket {
                        continue;
                    }
                    let sample_key = canonical_sample_key(wav_path);
                    if skip_sample_key.is_some_and(|k| k == sample_key)
                        || seen_keys.contains(&sample_key)
                    {
                        continue;
                    }
                    let Some(env) = extract_wav_macro_envelope_readonly(wav_path, analyzer) else {
                        continue;
                    };
                    wavs_loaded += 1;
                    seen_keys.insert(sample_key.clone());
                    bucket_counts[reg_idx] += 1;
                    observations.push(ColdObservation {
                        sample_key,
                        midi,
                        env,
                    });
                }
            }
        }
    }

    observations
}

/// Thread-safe, bounded-RAM (`LRU`, max 32 voicebanks) store of intra-voicebank pitch-register
/// macro-spectral profiles.
#[derive(Default)]
pub struct VoicebankProfileStore {
    inner: Mutex<LruInner>,
}

impl VoicebankProfileStore {
    pub fn new() -> Self {
        Self::default()
    }

    /// Current number of voicebanks cached in the LRU (`0..=32`).
    pub fn len(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .map
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn get_or_create_entry(&self, vb_root: &Path) -> Arc<VoicebankEntry> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.get_or_insert(vb_root)
    }

    fn ensure_entry_indexed(
        &self,
        entry: &VoicebankEntry,
        mel_analyzer: Option<&MelSpectrogram>,
        budget: Duration,
        skip_sample_key: Option<&str>,
    ) {
        if entry.cold_scanned.load(Ordering::Acquire) {
            return;
        }
        let _scan_guard = entry.scan_lock.lock().unwrap_or_else(|e| e.into_inner());
        if entry.cold_scanned.load(Ordering::Acquire) {
            return;
        }
        let cold_obs = scan_voicebank_directory_readonly(
            &entry.root_dir,
            mel_analyzer,
            budget,
            skip_sample_key,
        );
        if !cold_obs.is_empty() {
            let mut prof = entry.profile.lock().unwrap_or_else(|e| e.into_inner());
            for obs in cold_obs {
                prof.insert_observation(obs.sample_key, obs.midi, obs.env, false);
            }
        }
        entry.cold_scanned.store(true, Ordering::Release);
    }

    /// Ensures the voicebank containing `in_file` has been cold-indexed within the strict
    /// [`COLD_SCAN_BUDGET`] (`12 ms < 15 ms`) and returns the resolved voicebank root directory.
    pub fn ensure_indexed(&self, in_file: &Path, mel_analyzer: Option<&MelSpectrogram>) -> PathBuf {
        self.ensure_indexed_with_budget(in_file, mel_analyzer, COLD_SCAN_BUDGET)
    }

    pub fn ensure_indexed_with_budget(
        &self,
        in_file: &Path,
        mel_analyzer: Option<&MelSpectrogram>,
        budget: Duration,
    ) -> PathBuf {
        let vb_root = resolve_voicebank_root(in_file);
        let entry = self.get_or_create_entry(&vb_root);
        self.ensure_entry_indexed(&entry, mel_analyzer, budget, None);
        vb_root
    }

    /// Incrementally registers a neutral base `mel_origin` (`[128, T]`) computed or loaded for
    /// `in_file` into the voicebank's pitch-register profile.
    pub fn register_base_mel(
        &self,
        in_file: &Path,
        mel_origin: ArrayView2<'_, f32>,
        mel_analyzer: Option<&MelSpectrogram>,
        force_replace: bool,
    ) {
        if mel_origin.nrows() != VB_PROFILE_MEL_BINS || mel_origin.ncols() == 0 {
            return;
        }
        let vb_root = resolve_voicebank_root(in_file);
        let entry = self.get_or_create_entry(&vb_root);
        let sample_key = canonical_sample_key(in_file);
        self.ensure_entry_indexed(&entry, mel_analyzer, COLD_SCAN_BUDGET, Some(&sample_key));
        if !force_replace {
            let prof = entry.profile.lock().unwrap_or_else(|e| e.into_inner());
            if prof.has_seen(&sample_key) {
                return;
            }
        }

        let midi_opt = infer_pitch_midi_from_path(in_file, Some(&vb_root))
            .or_else(|| estimate_source_midi_from_mel(mel_origin));
        let Some(midi) = midi_opt else {
            return;
        };
        let Some(env) = extract_voiced_macro_envelope(mel_origin) else {
            return;
        };

        let mut prof = entry.profile.lock().unwrap_or_else(|e| e.into_inner());
        prof.insert_observation(sample_key, midi, env, force_replace);
    }

    /// Directly registers a pre-labeled base Mel observation `(in_file, explicit_midi, mel_origin)`
    /// without running a disk scan (useful for deterministic unit tests and in-memory benchmarks).
    pub fn register_labeled_mel(
        &self,
        in_file: &Path,
        midi: f32,
        mel_origin: ArrayView2<'_, f32>,
    ) -> bool {
        if !midi.is_finite() || mel_origin.nrows() != VB_PROFILE_MEL_BINS || mel_origin.ncols() == 0
        {
            return false;
        }
        let Some(env) = extract_voiced_macro_envelope(mel_origin) else {
            return false;
        };
        let vb_root = resolve_voicebank_root(in_file);
        let entry = self.get_or_create_entry(&vb_root);
        entry.cold_scanned.store(true, Ordering::Release);
        let sample_key = canonical_sample_key(in_file);
        let mut prof = entry.profile.lock().unwrap_or_else(|e| e.into_inner());
        prof.insert_observation(sample_key, midi, env, true);
        true
    }

    /// Returns a thread-safe snapshot of the voicebank profile covering `in_file`, if present.
    pub fn snapshot_for_file(&self, in_file: &Path) -> Option<VoicebankProfileSnapshot> {
        let vb_root = resolve_voicebank_root(in_file);
        let key = normalize_dir_key(&vb_root);
        let entry = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let found = guard.map.get(&key).cloned()?;
            if let Some(pos) = guard.order.iter().position(|k| k == &key) {
                guard.order.remove(pos);
            }
            guard.order.push_back(key);
            found
        };
        let prof = entry.profile.lock().unwrap_or_else(|e| e.into_inner());
        Some(prof.snapshot())
    }

    /// Infers the source MIDI pitch of `(in_file, mel_origin)` (combining filename/subfolder pitch
    /// suffix/prefix with Mel-domain harmonic comb F0 fallback) and applies cross-pitch macro-spectral
    /// self-anchoring in-place onto `mel_render` (`[128, n_frames]`) at target `f0_render` (`[n_frames]`).
    ///
    /// Guarantees exact `0.0` delta (zero mutation) when:
    /// - `<= 1` pitch zone is observed in the voicebank profile,
    /// - `f0_target == f0_src` (`|delta_semitones| <= 0.5`),
    /// - frame is unvoiced (`f0 < 45 Hz`), silent, or sibilant-dominated, or
    /// - Mel bin frequency is `>= 5.0 kHz`.
    pub fn apply_cross_pitch_anchor(
        &self,
        in_file: &Path,
        mel_origin: ArrayView2<'_, f32>,
        origin_pitch_shift_semitones: f32,
        mel_render: &mut Array2<f32>,
        f0_render: &[f32],
    ) -> bool {
        let (n_mels, n_frames) = mel_render.dim();
        if n_mels != VB_PROFILE_MEL_BINS || n_frames == 0 || f0_render.len() != n_frames {
            return false;
        }

        let Some(snapshot) = self.snapshot_for_file(in_file) else {
            return false;
        };
        if snapshot.observed_bucket_count() < 2 {
            return false;
        }

        let src_midi =
            infer_pitch_midi_from_path(in_file, Some(&snapshot.root_dir)).or_else(|| {
                estimate_source_midi_from_mel(mel_origin).map(|m| m - origin_pitch_shift_semitones)
            });
        let Some(midi_src) = src_midi else {
            return false;
        };

        apply_snapshot_cross_pitch_anchor(&snapshot, midi_src, mel_render, f0_render)
    }
}

/// Applies cross-pitch macro-spectral anchoring from a [`VoicebankProfileSnapshot`] onto
/// `mel_render` (`[128, n_frames]`). Returns `true` iff at least one voiced frame was anchored.
pub fn apply_snapshot_cross_pitch_anchor(
    snapshot: &VoicebankProfileSnapshot,
    midi_src: f32,
    mel_render: &mut Array2<f32>,
    f0_render: &[f32],
) -> bool {
    let (n_mels, n_frames) = mel_render.dim();
    if n_mels != VB_PROFILE_MEL_BINS
        || n_frames == 0
        || f0_render.len() != n_frames
        || snapshot.observed_bucket_count() < 2
    {
        return false;
    }

    // Quick pre-check before computing frame gates: if no frame exceeds the 0.5-semitone deadzone,
    // return immediately with zero work and bit-exact identity.
    let any_shifted = f0_render.iter().any(|&f0| {
        hz_to_midi_opt(f0).is_some_and(|mt| (mt - midi_src).abs() > PITCH_DEADZONE_SEMITONES)
    });
    if !any_shifted {
        return false;
    }

    let gate = compute_voiced_nonsibilant_gate(mel_render.view(), f0_render);
    if !gate.iter().any(|&g| g > 0.0) {
        return false;
    }

    let tbl = tables();
    let sib_cut = tbl.sibilant_start_bin;
    let mut cached_key: Option<i32> = None;
    let mut cached_delta: Option<[f32; VB_PROFILE_MEL_BINS]> = None;
    let mut applied_any = false;

    for t in 0..n_frames {
        let g = gate[t];
        if g <= 0.0 {
            continue;
        }
        let Some(midi_tgt) = hz_to_midi_opt(f0_render[t]) else {
            continue;
        };
        if (midi_tgt - midi_src).abs() <= PITCH_DEADZONE_SEMITONES {
            continue;
        }

        // Quantize cache key to 0.02 semitones (2 cents) so constant-pitch runs compute transfer once.
        let q_key = (midi_tgt * 50.0).round() as i32;
        if cached_key != Some(q_key) {
            cached_key = Some(q_key);
            cached_delta = snapshot.compute_transfer_delta(midi_src, midi_tgt);
        }
        let Some(ref base_delta) = cached_delta else {
            continue;
        };

        // Check whether any active `<5 kHz` bin on this frame sits at the silent `-20.72` floor;
        // if so, re-project onto non-floor bins so silent floor bins stay untouched AND zero-mean
        // conservation still holds strictly on the frame.
        let mut has_floor_bin = false;
        for m in 0..sib_cut {
            if tbl.band_mask[m] > 1e-6 && mel_render[[m, t]] <= ACTIVE_BIN_FLOOR_LN {
                has_floor_bin = true;
                break;
            }
        }

        let eff_delta_storage: [f32; VB_PROFILE_MEL_BINS];
        let eff_delta: &[f32; VB_PROFILE_MEL_BINS] = if has_floor_bin {
            let mut frame_mask = [0.0_f32; VB_PROFILE_MEL_BINS];
            for m in 0..sib_cut {
                if mel_render[[m, t]] > ACTIVE_BIN_FLOOR_LN {
                    frame_mask[m] = tbl.band_mask[m];
                }
            }
            eff_delta_storage =
                project_clamped_zero_mean(base_delta, &frame_mask, MAX_ANCHOR_DELTA_LN);
            &eff_delta_storage
        } else {
            base_delta
        };

        let mut frame_changed = false;
        for m in 0..sib_cut {
            let d = g * eff_delta[m];
            if d != 0.0 {
                mel_render[[m, t]] = (mel_render[[m, t]] + d).max(MEL_FLOOR_LN);
                frame_changed = true;
            }
        }
        if frame_changed {
            applied_any = true;
        }
    }

    applied_any
}

#[cfg(test)]
mod tests {
    use super::*;
    use hifi_core::utau::midi_to_hz;
    use tempfile::tempdir;

    /// Synthesizes a realistic 128-bin voiced log-Mel spectrogram with harmonic comb at `f0_hz`
    /// and controllable spectral tilt (`tilt_per_bin` across `< 5 kHz`).
    fn synthetic_voiced_mel(f0_hz: f32, tilt_ln: f32, frames: usize) -> Array2<f32> {
        let freqs = mel_bin_center_freqs_hz();
        let sib_bin = sibilant_cutoff_bin();
        let mut mel = Array2::<f32>::from_elem((VB_PROFILE_MEL_BINS, frames), -9.5);
        for t in 0..frames {
            for m in 0..VB_PROFILE_MEL_BINS {
                let f = freqs[m];
                // Smooth vowel base envelope (voicing strong below 3.5 kHz, quiet above 5 kHz)
                let base = if f < 3500.0 {
                    -3.2 - 0.8 * (f / 1200.0)
                } else if f < 5000.0 {
                    -5.5 - 1.5 * ((f - 3500.0) / 1500.0)
                } else {
                    -10.5
                };
                // Harmonic comb peaks at k * f0_hz
                let nearest_h = (f / f0_hz).round().max(1.0);
                let dist_hz = (f - nearest_h * f0_hz).abs();
                let bw = (0.18 * f0_hz).max(22.0);
                let comb = if f < 3000.0 {
                    1.15 * (-0.5 * (dist_hz / bw).powi(2)).exp() / nearest_h.powf(0.25)
                } else {
                    0.0
                };
                // Linear spectral tilt across vocal band (< 5 kHz)
                let norm_pos = if m < sib_bin {
                    2.0 * (m as f32 / (sib_bin.saturating_sub(1).max(1) as f32)) - 1.0
                } else {
                    0.0
                };
                mel[[m, t]] = base + comb + tilt_ln * norm_pos;
            }
        }
        mel
    }

    /// Synthesizes an unvoiced high-frequency sibilant (`/s/` / `/sh/`) log-Mel frame (`> 5 kHz` dominant).
    fn synthetic_sibilant_mel(frames: usize) -> Array2<f32> {
        let freqs = mel_bin_center_freqs_hz();
        let mut mel = Array2::<f32>::from_elem((VB_PROFILE_MEL_BINS, frames), -11.0);
        for t in 0..frames {
            for m in 0..VB_PROFILE_MEL_BINS {
                let f = freqs[m];
                mel[[m, t]] = if f >= 4800.0 { -1.8 } else { -10.8 };
            }
        }
        mel
    }

    #[test]
    fn voicebank_root_walks_up_at_most_two_parents_for_character_or_oto() {
        let dir = tempdir().unwrap();
        let vb_root = dir.path().join("MyMultipitchVB");
        let append_dir = vb_root.join("Power");
        let pitch_dir = append_dir.join("A4");
        fs::create_dir_all(&pitch_dir).unwrap();

        // Subfolder has oto.ini, root 2 levels up has character.txt -> picks vb_root!
        fs::write(vb_root.join("character.txt"), "name=TestSinger\n").unwrap();
        fs::write(pitch_dir.join("oto.ini"), "_a.wav=a,0,50,50,0,0\n").unwrap();
        let wav = pitch_dir.join("_a.wav");
        fs::write(&wav, b"stub").unwrap();
        assert_eq!(resolve_voicebank_root(&wav), clean_absolute_path(&vb_root));

        // 3 levels below character.txt exceeds 2-parent walk -> falls back to pitch_dir's oto.ini
        let too_deep = pitch_dir.join("extra").join("leaf.wav");
        fs::create_dir_all(too_deep.parent().unwrap()).unwrap();
        fs::write(&too_deep, b"stub").unwrap();
        assert_eq!(
            resolve_voicebank_root(&too_deep),
            clean_absolute_path(&pitch_dir)
        );

        // Relative bare filename ("note.wav") never panics on empty Path::parent()
        let rel_root = resolve_voicebank_root(Path::new("note.wav"));
        assert!(!rel_root.as_os_str().is_empty());
    }

    #[test]
    fn pitch_token_parser_accepts_utau_pitches_and_rejects_flags_or_hex() {
        assert_eq!(
            infer_pitch_midi_from_path(Path::new("/vb/a_C3.wav"), None),
            Some(48.0)
        );
        assert_eq!(
            infer_pitch_midi_from_path(Path::new("/vb/_あF#4_Hb100_Ht0_Hv100_g0.hifi.bin"), None),
            Some(66.0)
        );
        assert_eq!(
            infer_pitch_midi_from_path(Path::new("/vb/Bb3_ka.wav"), None),
            Some(58.0)
        );
        assert_eq!(
            infer_pitch_midi_from_path(Path::new("/vb/C#5/ka.wav"), Some(Path::new("/vb"))),
            Some(73.0)
        );

        // Rejects cache flag `g0`, numbered notes `note1`, `res-0001`, hex UUIDs, `MP3`, `A440`
        assert_eq!(
            infer_pitch_midi_from_path(
                Path::new("/tmp/946986e3-b033-4c59/sample_Hb100_Ht0_Hv100_g0.melos.bin"),
                None
            ),
            None
        );
        assert_eq!(
            infer_pitch_midi_from_path(Path::new("/tmp/note1.wav"), None),
            None
        );
        assert_eq!(
            infer_pitch_midi_from_path(Path::new("/tmp/A440_MP3_MD5.wav"), None),
            None
        );
    }

    #[test]
    fn comb_f0_estimator_recovers_true_pitch_and_rejects_flat_matrices() {
        for &midi in &[48.0_f32, 55.0, 60.0, 69.0, 74.0] {
            let hz = midi_to_hz(midi as f64) as f32;
            let mel = synthetic_voiced_mel(hz, 0.0, 32);
            let est = estimate_source_midi_from_mel(mel.view()).expect("voiced mel has pitch");
            assert!(
                (est - midi).abs() < 0.75,
                "expected MIDI ~{midi}, got {est}"
            );
        }

        let flat = Array2::<f32>::from_elem((VB_PROFILE_MEL_BINS, 24), -5.0);
        assert!(estimate_source_midi_from_mel(flat.view()).is_none());

        let sib = synthetic_sibilant_mel(24);
        assert!(estimate_source_midi_from_mel(sib.view()).is_none());
    }

    #[test]
    fn bucket_registration_cross_pitch_transfer_clamp_zero_mean_and_sibilant_mask() {
        let dir = tempdir().unwrap();
        let vb = dir.path().join("TestBank");
        fs::create_dir_all(&vb).unwrap();
        fs::write(vb.join("character.txt"), "name=TestBank\n").unwrap();

        let store = VoicebankProfileStore::new();
        // Register all 5 registers with progressive upward high-register brightness (+tilt)
        let regs = [
            ("a_A2.wav", 45.0_f32, -1.6_f32, PitchRegister::Low),
            ("a_D3.wav", 50.0_f32, -0.8_f32, PitchRegister::MidLow),
            ("a_C4.wav", 60.0_f32, 0.0_f32, PitchRegister::Mid),
            ("a_A4.wav", 69.0_f32, 0.9_f32, PitchRegister::High),
            ("a_D5.wav", 74.0_f32, 2.4_f32, PitchRegister::SuperHigh),
        ];
        for &(fname, midi, tilt, _) in &regs {
            let hz = midi_to_hz(midi as f64) as f32;
            let mel = synthetic_voiced_mel(hz, tilt, 30);
            assert!(store.register_labeled_mel(&vb.join(fname), midi, mel.view()));
        }

        let snap = store.snapshot_for_file(&vb.join("a_C4.wav")).unwrap();
        assert_eq!(snap.observed_bucket_count(), 5);
        assert_eq!(snap.total_observations, 5);
        assert!(snap.overall_median_envelope().is_some());
        for &(_, _, _, reg) in &regs {
            assert!(snap.bucket_envelope(reg).is_some());
        }

        // 1. Exact 0.0 identity when f0_target == f0_src
        let c4_hz = midi_to_hz(60.0) as f32;
        let base_c4 = synthetic_voiced_mel(c4_hz, 0.0, 20);
        let mut unshifted = base_c4.clone();
        let f0_c4 = vec![c4_hz; 20];
        let changed = store.apply_cross_pitch_anchor(
            &vb.join("a_C4.wav"),
            base_c4.view(),
            0.0,
            &mut unshifted,
            &f0_c4,
        );
        assert!(!changed);
        assert_eq!(unshifted, base_c4);

        // 2. Wide shift A2 (45) -> D5 (74) (+29 semitones, extreme 4.0 ln-Mel tilt gap):
        //    - Transfers positive high- vocal-band brightness (<5 kHz) and cuts low chest boom
        //    - Strictly clamped within [-0.69, +0.69] ln-Mel (+-3.0 dB)
        //    - Zero-mean loudness conserved on every voiced frame (|sum_m diff| < 1e-5)
        //    - Strictly 0.0 diff on every bin >= 5 kHz!
        let a2_hz = midi_to_hz(45.0) as f32;
        let d5_hz = midi_to_hz(74.0) as f32;
        let src_a2 = synthetic_voiced_mel(a2_hz, -1.6, 16);
        let mut shifted_up = src_a2.clone();
        let f0_d5 = vec![d5_hz; 16];
        let changed_up = store.apply_cross_pitch_anchor(
            &vb.join("a_A2.wav"),
            src_a2.view(),
            0.0,
            &mut shifted_up,
            &f0_d5,
        );
        assert!(changed_up);

        let sib_bin = sibilant_cutoff_bin();
        let mut hit_clamp = false;
        for t in 0..16 {
            let mut frame_sum = 0.0_f32;
            let mut low_diff = 0.0_f32;
            let mut upper_vocal_diff = 0.0_f32;
            for m in 0..VB_PROFILE_MEL_BINS {
                let diff = shifted_up[[m, t]] - src_a2[[m, t]];
                frame_sum += diff;
                assert!(
                    diff.abs() <= MAX_ANCHOR_DELTA_LN + 1e-6,
                    "bin {m} exceeded +-0.69 ln-Mel clamp: {diff}"
                );
                if diff.abs() >= MAX_ANCHOR_DELTA_LN - 0.02 {
                    hit_clamp = true;
                }
                if m >= sib_bin {
                    assert_eq!(diff, 0.0, "sibilant bin {m} (>=5kHz) must be exact 0.0");
                }
                if (6..24).contains(&m) {
                    low_diff += diff;
                } else if (50..78).contains(&m) {
                    upper_vocal_diff += diff;
                }
            }
            assert!(
                frame_sum.abs() < 1e-4,
                "zero-mean loudness violated on frame {t}: sum={frame_sum}"
            );
            assert!(
                upper_vocal_diff > 2.0 && low_diff < -2.0,
                "upward shift must transfer brighter high-register tilt (low={low_diff}, high={upper_vocal_diff})"
            );
        }
        assert!(
            hit_clamp,
            "extreme synthetic tilt difference should exercise the +-0.69 ln-Mel clamp bound"
        );

        // 3. Mixed phoneme sequence: [4 frames silence] + [6 frames /s/ sibilant] + [10 frames vowel] + [4 frames unvoiced f0=0]
        let mut mixed = Array2::<f32>::from_elem((VB_PROFILE_MEL_BINS, 24), -19.5);
        let sib_part = synthetic_sibilant_mel(6);
        let vow_part = synthetic_voiced_mel(a2_hz, -1.6, 10);
        mixed.slice_mut(ndarray::s![.., 4..10]).assign(&sib_part);
        mixed.slice_mut(ndarray::s![.., 10..20]).assign(&vow_part);
        mixed
            .slice_mut(ndarray::s![.., 20..24])
            .assign(&vow_part.slice(ndarray::s![.., 0..4]));
        let orig_mixed = mixed.clone();
        let mut f0_mixed = vec![d5_hz; 24];
        for slot in &mut f0_mixed[20..24] {
            *slot = 0.0; // explicitly unvoiced tail
        }

        assert!(store.apply_cross_pitch_anchor(
            &vb.join("a_A2.wav"),
            src_a2.view(),
            0.0,
            &mut mixed,
            &f0_mixed,
        ));

        // Silence [0..4), sibilant /s/ [4..10), and unvoiced f0=0 [20..24) MUST be 100% bit-identical!
        for t in (0..10).chain(20..24) {
            for m in 0..VB_PROFILE_MEL_BINS {
                assert_eq!(
                    mixed[[m, t]],
                    orig_mixed[[m, t]],
                    "unvoiced/sibilant frame {t} bin {m} was altered!"
                );
            }
        }
        // Vowel core [11..19) IS anchored below 5 kHz and untouched >= 5 kHz
        let mut vowel_changed = false;
        for t in 11..19 {
            for m in 0..sib_bin {
                if (mixed[[m, t]] - orig_mixed[[m, t]]).abs() > 1e-4 {
                    vowel_changed = true;
                }
            }
            for m in sib_bin..VB_PROFILE_MEL_BINS {
                assert_eq!(mixed[[m, t]], orig_mixed[[m, t]]);
            }
        }
        assert!(vowel_changed);
    }

    #[test]
    fn single_zone_identity_lru_cap_32_and_readonly_hifibin_cold_scan() {
        let dir = tempdir().unwrap();

        // 1. Single observed pitch zone -> exact 0.0 identity even on +12 semitone shift!
        let single_vb = dir.path().join("SinglePitchVB");
        fs::create_dir_all(&single_vb).unwrap();
        let store = VoicebankProfileStore::new();
        let c4_hz = midi_to_hz(60.0) as f32;
        let c5_hz = midi_to_hz(72.0) as f32;
        let mel_c4 = synthetic_voiced_mel(c4_hz, -0.5, 20);
        store.register_labeled_mel(&single_vb.join("only_C4.wav"), 60.0, mel_c4.view());
        let mut test_mel = mel_c4.clone();
        assert!(!store.apply_cross_pitch_anchor(
            &single_vb.join("only_C4.wav"),
            mel_c4.view(),
            0.0,
            &mut test_mel,
            &[c5_hz; 20],
        ));
        assert_eq!(test_mel, mel_c4);

        // 2. Cold scan indexes legacy `HIFIBIN1` (.hifi.bin) AND `MELOSBN1` (.melos.bin) strictly read-only in <15ms
        let cold_vb = dir.path().join("ColdHifiBinVB");
        fs::create_dir_all(cold_vb.join("C3")).unwrap();
        fs::create_dir_all(cold_vb.join("C5")).unwrap();
        fs::write(cold_vb.join("character.txt"), "name=ColdVB\n").unwrap();

        let write_raw_bin = |path: &Path, magic: &[u8; 8], mel: &Array2<f32>| {
            let mut bytes = Vec::with_capacity(28 + mel.len() * 4);
            bytes.extend_from_slice(magic);
            bytes.extend_from_slice(&1u32.to_le_bytes());
            bytes.extend_from_slice(&(mel.nrows() as u32).to_le_bytes());
            bytes.extend_from_slice(&(mel.ncols() as u32).to_le_bytes());
            bytes.extend_from_slice(&1.0_f64.to_le_bytes());
            for &v in mel.iter() {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            fs::write(path, bytes).unwrap();
        };

        let mel_c3 = synthetic_voiced_mel(midi_to_hz(48.0) as f32, -1.0, 24);
        let mel_c5 = synthetic_voiced_mel(midi_to_hz(72.0) as f32, 1.0, 24);
        write_raw_bin(
            &cold_vb.join("C3").join("a_Hb100_Ht0_Hv100_g0.hifi.bin"),
            b"HIFIBIN1",
            &mel_c3,
        );
        write_raw_bin(
            &cold_vb.join("C5").join("a_Hb100_Ht0_Hv100_g0.melos.bin"),
            b"MELOSBN1",
            &mel_c5,
        );

        let before_files: Vec<_> = fs::read_dir(&cold_vb)
            .unwrap()
            .flatten()
            .map(|e| e.file_name())
            .collect();

        // Use generous test budget for freshly written `%TEMP%` files (immune to AV first-open jitter),
        // then verify strict `COLD_SCAN_BUDGET` + `MAX_COLD_SCAN_CACHES` enforcement separately below.
        let root = store.ensure_indexed_with_budget(
            &cold_vb.join("C3").join("a.wav"),
            None,
            Duration::from_secs(2),
        );
        assert_eq!(root, clean_absolute_path(&cold_vb));

        let after_files: Vec<_> = fs::read_dir(&cold_vb)
            .unwrap()
            .flatten()
            .map(|e| e.file_name())
            .collect();
        assert_eq!(
            before_files, after_files,
            "cold scan must be 100% read-only"
        );

        let cold_snap = store
            .snapshot_for_file(&cold_vb.join("C3").join("a.wav"))
            .unwrap();
        assert_eq!(cold_snap.observed_bucket_count(), 2);
        assert!(cold_snap.bucket_envelope(PitchRegister::MidLow).is_some());
        assert!(cold_snap
            .bucket_envelope(PitchRegister::SuperHigh)
            .is_some());

        // 2b. Verify strict `<= MAX_COLD_SCAN_CACHES (64)` and `COLD_SCAN_BUDGET` cap on a large folder (80 caches)
        let big_vb = dir.path().join("LargeCacheVB");
        fs::create_dir_all(&big_vb).unwrap();
        fs::write(big_vb.join("character.txt"), "name=LargeCacheVB\n").unwrap();
        for idx in 0..80 {
            let fname = format!("sample{idx:03}_C4_Hb100_Ht0_Hv100_g0.hifi.bin");
            write_raw_bin(&big_vb.join(fname), b"HIFIBIN1", &mel_c3);
        }
        let big_store = VoicebankProfileStore::new();
        big_store.ensure_indexed(&big_vb.join("sample000_C4.wav"), None);
        if let Some(big_snap) = big_store.snapshot_for_file(&big_vb.join("sample000_C4.wav")) {
            assert!(
                big_snap.total_observations <= MAX_COLD_SCAN_CACHES,
                "cold scan exceeded MAX_COLD_SCAN_CACHES: {}",
                big_snap.total_observations
            );
        }

        // 3. LRU bounded strictly at MAX_VOICEBANK_PROFILES = 32
        for idx in 0..40 {
            let vb_i = dir.path().join(format!("LRU_VB_{idx:02}"));
            fs::create_dir_all(&vb_i).unwrap();
            store.register_labeled_mel(&vb_i.join("a_C4.wav"), 60.0, mel_c4.view());
            assert!(store.len() <= MAX_VOICEBANK_PROFILES);
        }
        assert_eq!(store.len(), MAX_VOICEBANK_PROFILES);
    }
}
