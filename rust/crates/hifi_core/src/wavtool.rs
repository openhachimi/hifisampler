//! UTAU Wavtool CLI argument, duration (`ticks@tempo+corr`), 5-point envelope parsing,
//! and standalone zero-daemon $O(N)$ incremental WAV crossfade/append execution with:
//! - Voicing-gated zero-drift Smart Phase Lock (`MELOS_WAVTOOL_PHASE`)
//! - Correlation-Adaptive Dip-Free Crossfade (`MELOS_WAVTOOL_XFD`)
//! - Threshold-transparent Soft-Clip & Sub-millisecond Edge De-Click (`MELOS_WAVTOOL_SOFTCLIP`, `MELOS_WAVTOOL_DECLICK`)
//! - `MWCURS03` 32-bit float overlap tail window cache + in-place RIFF `Seek` patching
//! - 16-bit PCM / 24-bit PCM / 32-bit IEEE Float output + optional TPDF dither (`MELOS_WAVTOOL_FORMAT`, `MELOS_WAVTOOL_DITHER`)

use crate::audio::{
    is_null_device, read_wav_raw, read_wav_with_target_rate, to_os_long_path, AudioBuffer,
    AudioError, DEFAULT_SAMPLE_RATE,
};
use crate::brand;
use crate::cache::{rename_with_retry, stat_sig, StatSig};
use std::f64::consts::PI;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};
use uuid::Uuid;

const STANDALONE_CURSOR_MAGIC: &[u8; 8] = b"MWCURS03";
const STANDALONE_CURSOR_HEADER_LEN: usize = 80;
const CANONICAL_WAV_HEADER_LEN: usize = 44;
const MAX_TAIL_CACHE_SAMPLES: usize = 65_536;
const CURSOR_LOCK_TIMEOUT: Duration = Duration::from_secs(10);

const MAX_STANDALONE_STEP_DUR_MS: f64 = 600_000.0;
const MAX_STANDALONE_TOTAL_DUR_MS: f64 = 1_800_000.0;
const MIN_STANDALONE_STP_MS: f64 = -60_000.0;

/// Threshold (`0.95`, ~`-0.45 dBFS`) below which [`transparent_soft_clip`] is a bit-exact identity.
pub const SOFT_CLIP_THRESHOLD: f32 = 0.95;
/// Asymptotic ceiling (`32767 / 32768`, `-0.00026 dBFS`) ensuring soft-clipped `f32` never rounds to `1.0` or brickwalls 16-bit PCM.
const SOFT_CLIP_CEILING: f64 = 32767.0 / 32768.0;

/// Output WAV sample encoding format for standalone `melos-wavtool`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WavOutputFormat {
    /// Standard 16-bit signed integer PCM (`utau.exe` WinMM `PlaySound` & OpenUtau default).
    #[default]
    Pcm16,
    /// High-definition 24-bit signed integer PCM (`MELOS_WAVTOOL_FORMAT=pcm24`).
    Pcm24,
    /// Mastering 32-bit IEEE 754 floating-point (`MELOS_WAVTOOL_FORMAT=float32`).
    Float32,
}

impl WavOutputFormat {
    #[inline]
    pub fn parse_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "pcm24" | "24" | "int24" | "s24" | "24bit" => Self::Pcm24,
            "float32" | "f32" | "32f" | "float" | "ieee_float" => Self::Float32,
            _ => Self::Pcm16,
        }
    }

    #[inline]
    pub const fn bytes_per_sample(self) -> usize {
        match self {
            Self::Pcm16 => 2,
            Self::Pcm24 => 3,
            Self::Float32 => 4,
        }
    }

    #[inline]
    pub const fn bits_per_sample(self) -> u16 {
        match self {
            Self::Pcm16 => 16,
            Self::Pcm24 => 24,
            Self::Float32 => 32,
        }
    }

    #[inline]
    pub const fn format_tag(self) -> u16 {
        match self {
            Self::Pcm16 | Self::Pcm24 => 1, // WAVE_FORMAT_PCM
            Self::Float32 => 3,             // WAVE_FORMAT_IEEE_FLOAT
        }
    }

    #[inline]
    const fn code(self) -> u8 {
        match self {
            Self::Pcm16 => 1,
            Self::Pcm24 => 2,
            Self::Float32 => 3,
        }
    }

    #[inline]
    const fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::Pcm16),
            2 => Some(Self::Pcm24),
            3 => Some(Self::Float32),
            _ => None,
        }
    }
}

/// Crossfade energy law in overlap regions (`ovr > 0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CrossfadeMode {
    /// Smoothly interpolates between linear (`g1 + g2 = 1` when coherent, $\rho_+ \to 1$)
    /// and constant-power (`0 dB` dip compensation when uncorrelated, $\rho_+ \to 0$).
    #[default]
    Adaptive,
    /// Classic UTAU linear gain sum (`g1 + g2 = 1`).
    Linear,
    /// Amplitude-balance-gated constant-power crossfade.
    EqualPower,
}

impl CrossfadeMode {
    #[inline]
    pub fn parse_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" | "linear" | "lin" => Self::Linear,
            "equal_power" | "equal-power" | "eqp" | "power" => Self::EqualPower,
            _ => Self::Adaptive,
        }
    }
}

/// Runtime DSP and mastering configuration for standalone `melos-wavtool`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StandaloneWavtoolConfig {
    pub phase_lock: bool,
    pub crossfade_mode: CrossfadeMode,
    pub soft_clip: bool,
    pub edge_declick: bool,
    pub output_format: WavOutputFormat,
    pub tpdf_dither: bool,
}

impl Default for StandaloneWavtoolConfig {
    fn default() -> Self {
        Self {
            phase_lock: true,
            crossfade_mode: CrossfadeMode::Adaptive,
            soft_clip: true,
            edge_declick: true,
            output_format: WavOutputFormat::Pcm16,
            tpdf_dither: false,
        }
    }
}

#[inline]
fn parse_bool_flag(raw: &str, default_val: bool) -> bool {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" | "auto" => true,
        "0" | "false" | "no" | "off" | "none" => false,
        _ => default_val,
    }
}

impl StandaloneWavtoolConfig {
    /// Builds configuration from a key-lookup closure (Facilitates thread-safe unit testing).
    pub fn from_lookup<F>(mut lookup: F) -> Self
    where
        F: FnMut(&str) -> Option<String>,
    {
        let mut cfg = Self::default();
        if let Some(v) = lookup("MELOS_WAVTOOL_PHASE") {
            cfg.phase_lock = parse_bool_flag(&v, true);
        }
        if let Some(v) = lookup("MELOS_WAVTOOL_XFD").or_else(|| lookup("MELOS_WAVTOOL_CROSSFADE")) {
            cfg.crossfade_mode = CrossfadeMode::parse_str(&v);
        }
        if let Some(v) = lookup("MELOS_WAVTOOL_SOFTCLIP") {
            cfg.soft_clip = parse_bool_flag(&v, true);
        }
        if let Some(v) = lookup("MELOS_WAVTOOL_DECLICK") {
            cfg.edge_declick = parse_bool_flag(&v, true);
        }
        if let Some(v) = lookup("MELOS_WAVTOOL_FORMAT") {
            cfg.output_format = WavOutputFormat::parse_str(&v);
        }
        if let Some(v) = lookup("MELOS_WAVTOOL_DITHER") {
            let lower = v.trim().to_ascii_lowercase();
            cfg.tpdf_dither = lower == "tpdf" || parse_bool_flag(&lower, false);
        }
        cfg
    }

    /// Reads `MELOS_WAVTOOL_*` environment variables with zero disk I/O.
    pub fn from_env() -> Self {
        Self::from_lookup(|k| std::env::var(k).ok())
    }
}

/// Threshold-transparent $C^1$-continuous `tanh` soft-knee limiter.
///
/// Guarantees bit-exact identity (`transparent_soft_clip(x) == x`) for all finite `|x| <= SOFT_CLIP_THRESHOLD`
/// (`0.95`), while smoothly bounding hot transient sums strictly inside `(-1.0, 1.0)`.
#[inline]
pub fn transparent_soft_clip(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    let ax = x.abs();
    if ax <= SOFT_CLIP_THRESHOLD {
        return x;
    }
    let knee = SOFT_CLIP_CEILING - (SOFT_CLIP_THRESHOLD as f64);
    let excess = ((ax as f64) - (SOFT_CLIP_THRESHOLD as f64)) / knee;
    let shaped = (SOFT_CLIP_THRESHOLD as f64) + knee * excess.tanh();
    (shaped as f32).copysign(x)
}

/// Parsed UTAU wavtool amplitude envelope (`p1 p2 p3 v1 v2 v3 v4 [ovr] [p4] [p5 v5]`).
#[derive(Debug, Clone, PartialEq)]
pub struct WavtoolEnvelope {
    pub p1_ms: f64,
    pub p2_ms: f64,
    pub p3_ms: f64,
    pub v1: f64,
    pub v2: f64,
    pub v3: f64,
    pub v4: f64,
    pub ovr_ms: f64,
    pub p4_ms: f64,
    pub p5_v5: Option<(f64, f64)>,
}

impl Default for WavtoolEnvelope {
    fn default() -> Self {
        Self {
            p1_ms: 0.0,
            p2_ms: 0.0,
            p3_ms: 0.0,
            v1: 100.0,
            v2: 100.0,
            v3: 100.0,
            v4: 100.0,
            ovr_ms: 0.0,
            p4_ms: 0.0,
            p5_v5: None,
        }
    }
}

/// Locale-safe `f64` parser accepting both `.` and European `,` decimal separators.
#[inline]
pub fn parse_f64_locale_safe(raw: &str) -> Result<f64, std::num::ParseFloatError> {
    let s = raw.trim();
    if s.contains(',') && !s.contains('.') {
        s.replace(',', ".").parse::<f64>()
    } else {
        s.parse::<f64>()
    }
}

impl WavtoolEnvelope {
    /// Parses UTAU wavtool envelope tokens (`0`, `2`, or `7..` tokens).
    pub fn parse(tokens: &[String]) -> Result<Self, String> {
        let parse_f = |s: &str, name: &str| -> Result<f64, String> {
            let v: f64 = parse_f64_locale_safe(s)
                .map_err(|_| format!("Invalid wavtool envelope {name}: '{s}'"))?;
            if !v.is_finite() {
                return Err(format!("Non-finite wavtool envelope {name}: '{s}'"));
            }
            Ok(v)
        };

        match tokens.len() {
            0 => Ok(Self::default()),
            // Standard UTAU / OpenUtau 2-token rest shorthand (`"%tool%" "%output%" "%oto%\R.wav" 0 <dur> 0 0`):
            // `v1..v4` are 0% (silent rest), even when `%oto%\R.wav` exists in the voicebank.
            2 => Ok(Self {
                p1_ms: parse_f(&tokens[0], "p1")?,
                p2_ms: parse_f(&tokens[1], "p2")?,
                v1: 0.0,
                v2: 0.0,
                v3: 0.0,
                v4: 0.0,
                ..Self::default()
            }),
            n if n >= 7 => {
                let p1_ms = parse_f(&tokens[0], "p1")?;
                let p2_ms = parse_f(&tokens[1], "p2")?;
                let p3_ms = parse_f(&tokens[2], "p3")?;
                let v1 = parse_f(&tokens[3], "v1")?;
                let v2 = parse_f(&tokens[4], "v2")?;
                let v3 = parse_f(&tokens[5], "v3")?;
                let v4 = parse_f(&tokens[6], "v4")?;
                let ovr_ms = if n >= 8 {
                    parse_f(&tokens[7], "ovr")?
                } else {
                    0.0
                };
                let p4_ms = if n >= 9 {
                    parse_f(&tokens[8], "p4")?
                } else {
                    0.0
                };
                if n == 10 {
                    let _ = parse_f(&tokens[9], "p5")?;
                }
                let p5_v5 = if n >= 11 {
                    Some((parse_f(&tokens[9], "p5")?, parse_f(&tokens[10], "v5")?))
                } else {
                    None
                };
                for extra in tokens.iter().skip(11) {
                    let _ = parse_f(extra, "extra")?;
                }
                Ok(Self {
                    p1_ms,
                    p2_ms,
                    p3_ms,
                    v1,
                    v2,
                    v3,
                    v4,
                    ovr_ms,
                    p4_ms,
                    p5_v5,
                })
            }
            other => Err(format!(
                "Invalid wavtool envelope token count: expected 0, 2, or >=7, got {other}"
            )),
        }
    }

    /// Computes `(x, y)` gain breakpoints over `[0, dur_ms]`, matching OpenUtau `EnvelopeMsToSamples`.
    fn resolved_points(&self, dur_ms: f64) -> ([f64; 5], [f64; 5], usize) {
        if !dur_ms.is_finite() || dur_ms <= 0.0 {
            return ([0.0; 5], [0.0; 5], 0);
        }
        let x0 = self.p1_ms.clamp(0.0, dur_ms);
        let x4 = (dur_ms - self.p4_ms).clamp(x0, dur_ms);
        let span = (x4 - x0).max(0.0);

        let attack = self.p2_ms.max(0.0);
        let release = self.p3_ms.max(0.0);
        let (x1, x3) = if attack + release > span && (attack + release) > 0.0 {
            let scale = span / (attack + release);
            (x0 + attack * scale, x4 - release * scale)
        } else {
            (x0 + attack, x4 - release)
        };

        let y0 = (self.v1 / 100.0).max(0.0);
        let y1 = (self.v2 / 100.0).max(0.0);
        let y3 = (self.v3 / 100.0).max(0.0);
        let y4 = (self.v4 / 100.0).max(0.0);

        if let Some((p5_ms, v5)) = self.p5_v5 {
            let x2 = (x1 + p5_ms.max(0.0)).clamp(x1, x3.max(x1));
            let y2 = (v5 / 100.0).max(0.0);
            ([x0, x1, x2, x3, x4], [y0, y1, y2, y3, y4], 5)
        } else {
            ([x0, x1, x3, x4, x4], [y0, y1, y3, y4, y4], 4)
        }
    }

    /// Evaluates the linear UTAU amplitude envelope at `pos_ms` within `[0, dur_ms]`.
    pub fn evaluate_gain(&self, pos_ms: f64, dur_ms: f64) -> f64 {
        if !dur_ms.is_finite()
            || dur_ms <= 0.0
            || !pos_ms.is_finite()
            || pos_ms < 0.0
            || pos_ms > dur_ms
        {
            return 0.0;
        }
        let (xs, ys, count) = self.resolved_points(dur_ms);
        interp_breakpoints(&xs[..count], &ys[..count], pos_ms).max(0.0)
    }

    /// Evaluates Mel/F0 blending weight at `pos_ms` within `[0, dur_ms]`.
    ///
    /// On phrase outer edges (`is_head` attack `[0, x1]` and `is_tail` release `[x3, x4]`),
    /// sustains the plateau level (`v2/100` and `v3/100`) so HiFi-GAN does not receive
    /// starved near-zero Mel frames while outer sample fades are applied post-vocoder.
    pub fn evaluate_mel_blend_weight(
        &self,
        pos_ms: f64,
        dur_ms: f64,
        is_head: bool,
        is_tail: bool,
    ) -> f64 {
        if !dur_ms.is_finite()
            || dur_ms <= 0.0
            || !pos_ms.is_finite()
            || pos_ms < 0.0
            || pos_ms > dur_ms
        {
            return 0.0;
        }
        let (xs, mut ys, count) = self.resolved_points(dur_ms);
        if count == 0 {
            return 0.0;
        }
        let tail_idx = count - 1;
        if is_head {
            ys[0] = ys[1];
        }
        if is_tail && tail_idx >= 1 {
            ys[tail_idx] = ys[tail_idx - 1];
        }
        interp_breakpoints(&xs[..count], &ys[..count], pos_ms).max(0.0)
    }
}

#[inline]
fn interp_breakpoints(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    let n = xs.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 || x <= xs[0] {
        return ys[0];
    }
    if x >= xs[n - 1] {
        return ys[n - 1];
    }
    for i in 0..(n - 1) {
        if x <= xs[i + 1] {
            let span = xs[i + 1] - xs[i];
            if span <= 1e-12 {
                return ys[i + 1];
            }
            let frac = (x - xs[i]) / span;
            return ys[i] + frac * (ys[i + 1] - ys[i]);
        }
    }
    ys[n - 1]
}

/// Parses an UTAU wavtool duration argument in milliseconds:
/// - `<ticks>@<tempo>[+|-<corr_ms>]` (with optional `!` before tempo)
/// - plain `<ms>` float (`$direct` notes and `stp` arguments)
pub fn parse_wavtool_duration_ms(raw: &str) -> Result<f64, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err("Empty wavtool duration argument".to_string());
    }

    if let Some((ticks_raw, rest_raw)) = s.split_once('@') {
        let ticks: f64 = parse_f64_locale_safe(ticks_raw)
            .map_err(|_| format!("Invalid wavtool tick count in '{s}'"))?;
        if !ticks.is_finite() {
            return Err(format!("Non-finite wavtool tick count in '{s}'"));
        }

        let rest = rest_raw.trim().strip_prefix('!').unwrap_or(rest_raw.trim());
        if rest.is_empty() {
            return Err(format!("Missing tempo after '@' in '{s}'"));
        }

        let bytes = rest.as_bytes();
        let mut sep_idx = None;
        for i in 1..bytes.len() {
            if (bytes[i] == b'+' || bytes[i] == b'-')
                && bytes[i - 1] != b'e'
                && bytes[i - 1] != b'E'
            {
                sep_idx = Some(i);
                break;
            }
        }

        let (tempo_raw, corr) = match sep_idx {
            Some(idx) => {
                let (t_part, c_part) = rest.split_at(idx);
                let c_val: f64 = parse_f64_locale_safe(c_part)
                    .map_err(|_| format!("Invalid wavtool duration correction in '{s}'"))?;
                if !c_val.is_finite() {
                    return Err(format!("Non-finite wavtool correction in '{s}'"));
                }
                (t_part, c_val)
            }
            None => (rest, 0.0),
        };

        let tempo: f64 = parse_f64_locale_safe(tempo_raw)
            .map_err(|_| format!("Invalid wavtool tempo in '{s}'"))?;
        if !tempo.is_finite() {
            return Err(format!("Non-finite wavtool tempo in '{s}'"));
        }

        let ms = ticks * 125.0 / tempo.max(1.0) + corr;
        if !ms.is_finite() {
            return Err(format!("Non-finite wavtool duration in '{s}'"));
        }
        return Ok(ms);
    }

    let ms: f64 =
        parse_f64_locale_safe(s).map_err(|_| format!("Invalid wavtool duration '{s}'"))?;
    if !ms.is_finite() {
        return Err(format!("Non-finite wavtool duration '{s}'"));
    }
    Ok(ms)
}

/// Parsed CLI invocation for `melos-wavtool`.
#[derive(Debug, Clone, PartialEq)]
pub struct WavtoolCliArgs {
    pub output_file: String,
    pub input_file: String,
    pub stp_ms: f64,
    pub dur_ms: f64,
    pub envelope: WavtoolEnvelope,
    pub env_tokens: Vec<String>,
    pub commit: bool,
    pub batch_id: Option<u64>,
    pub expected_steps: Option<usize>,
}

/// Parses `melos-wavtool` CLI arguments (`<output> <input> <stp> <dur> [env...]`, plus optional
/// `--commit`, `--batch-id <u64>`, `--expected-steps <usize>` flags).
pub fn parse_wavtool_cli_args(raw_args: &[String]) -> Result<WavtoolCliArgs, String> {
    let mut positional: Vec<String> = Vec::with_capacity(raw_args.len());
    let mut commit = false;
    let mut batch_id: Option<u64> = None;
    let mut expected_steps: Option<usize> = None;

    let mut i = 0;
    while i < raw_args.len() {
        let arg = raw_args[i].as_str();
        if arg == "--commit" {
            commit = true;
            i += 1;
        } else if let Some(val) = arg.strip_prefix("--batch-id=") {
            let parsed = val
                .trim()
                .parse::<u64>()
                .map_err(|_| format!("Invalid --batch-id value: '{val}'"))?;
            batch_id = Some(parsed);
            i += 1;
        } else if arg == "--batch-id" {
            let next = raw_args
                .get(i + 1)
                .ok_or_else(|| "Missing value for --batch-id".to_string())?;
            let parsed = next
                .trim()
                .parse::<u64>()
                .map_err(|_| format!("Invalid --batch-id value: '{next}'"))?;
            batch_id = Some(parsed);
            i += 2;
        } else if let Some(val) = arg.strip_prefix("--expected-steps=") {
            let parsed = val
                .trim()
                .parse::<usize>()
                .map_err(|_| format!("Invalid --expected-steps value: '{val}'"))?;
            expected_steps = Some(parsed);
            i += 1;
        } else if arg == "--expected-steps" {
            let next = raw_args
                .get(i + 1)
                .ok_or_else(|| "Missing value for --expected-steps".to_string())?;
            let parsed = next
                .trim()
                .parse::<usize>()
                .map_err(|_| format!("Invalid --expected-steps value: '{next}'"))?;
            expected_steps = Some(parsed);
            i += 2;
        } else {
            positional.push(raw_args[i].clone());
            i += 1;
        }
    }

    if positional.len() < 4 {
        return Err(format!(
            "Expected at least 4 positional wavtool arguments (output, input, stp, dur), got {}",
            positional.len()
        ));
    }

    let stp_ms = parse_wavtool_duration_ms(&positional[2])?;
    let dur_ms = parse_wavtool_duration_ms(&positional[3])?;
    let raw_env = &positional[4..];
    let envelope = WavtoolEnvelope::parse(raw_env)?;
    let mut env_tokens = Vec::with_capacity(raw_env.len());
    for tok in raw_env {
        if tok.contains(',') && !tok.contains('.') {
            env_tokens.push(tok.trim().replace(',', "."));
        } else {
            env_tokens.push(tok.clone());
        }
    }

    Ok(WavtoolCliArgs {
        output_file: positional[0].clone(),
        input_file: positional[1].clone(),
        stp_ms,
        dur_ms,
        envelope,
        env_tokens,
        commit,
        batch_id,
        expected_steps,
    })
}

/// Parses an optional `%samples%` environment variable value into a bounded audio sample rate.
pub fn parse_sample_rate_override(raw: &str) -> Option<u32> {
    let sr = raw.trim().trim_matches('"').parse::<u32>().ok()?;
    (8_000..=192_000).contains(&sr).then_some(sr)
}

/// Removes legacy `<output>.whd` / `<output>.dat` files left by classic wavtools so `temp.bat`
/// teardown does not overwrite the rendered WAV.
pub fn cleanup_legacy_whd_dat_files(output_file: &Path) {
    for ext in [".whd", ".dat"] {
        let mut os = output_file.as_os_str().to_os_string();
        os.push(ext);
        let p = PathBuf::from(os);
        if p.exists() {
            let _ = fs::remove_file(p);
        }
    }
}

#[derive(Debug, Clone)]
struct StandaloneCursorRecord {
    sig: StatSig,
    batch_id: Option<u64>,
    steps_done: u32,
    committed: bool,
    format: WavOutputFormat,
    sample_rate: u32,
    total_samples: usize,
    cursor_ms: f64,
    tail_f32: Vec<f32>,
}

fn lexical_clean_cursor_path(path: &Path) -> PathBuf {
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

fn normalize_output_cursor_key(path: &Path) -> String {
    let abs = lexical_clean_cursor_path(
        &std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf()),
    );
    let resolved = match (abs.parent(), abs.file_name()) {
        (Some(parent), Some(fname)) if !parent.as_os_str().is_empty() => fs::canonicalize(parent)
            .map(|cp| cp.join(fname))
            .unwrap_or_else(|_| abs.clone()),
        _ => abs,
    };
    let raw = resolved.to_string_lossy();
    let trimmed = raw.trim().trim_matches('"');
    if cfg!(windows) {
        let mut s = trimmed.replace('/', "\\");
        if s.len() >= 8 && s.as_bytes()[..8].eq_ignore_ascii_case(br"\\?\unc\") {
            s = format!(r"\\{}", &s[8..]);
        } else if let Some(rest) = s.strip_prefix(r"\\?\") {
            s = rest.to_string();
        }
        s.to_ascii_lowercase()
    } else {
        trimmed.to_string()
    }
}

fn cursor_key_hashes(key: &str) -> (u64, u64) {
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x84222325cbf29ce4;
    for &b in key.as_bytes() {
        h1 ^= b as u64;
        h1 = h1.wrapping_mul(0x100000001b3);
        h2 = h2.wrapping_mul(0x100000001b3) ^ (b as u64);
    }
    h2 ^= key.len() as u64;
    (h1, h2)
}

#[cfg(unix)]
#[inline]
fn current_euid() -> u32 {
    unsafe extern "C" {
        fn geteuid() -> u32;
    }
    unsafe { geteuid() }
}

fn standalone_cursor_dir() -> PathBuf {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let uid = current_euid();
        if let Some(xdg) = std::env::var_os("XDG_RUNTIME_DIR").filter(|s| !s.is_empty()) {
            let xdg_path = PathBuf::from(xdg);
            if xdg_path.is_absolute() {
                if let Ok(meta) = fs::symlink_metadata(&xdg_path) {
                    if !meta.file_type().is_symlink()
                        && meta.is_dir()
                        && meta.uid() == uid
                        && (meta.mode() & 0o077) == 0
                    {
                        return xdg_path.join(format!("{}-cursors-{uid}", brand::WAVTOOL_NAME));
                    }
                }
            }
        }
        std::env::temp_dir().join(format!("{}-cursors-{uid}", brand::WAVTOOL_NAME))
    }
    #[cfg(not(unix))]
    {
        let raw_user = std::env::var("USERNAME")
            .or_else(|_| std::env::var("USER"))
            .unwrap_or_else(|_| "default".to_string());
        let safe_user: String = raw_user
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        std::env::temp_dir().join(format!("{}-cursors-{safe_user}", brand::WAVTOOL_NAME))
    }
}

/// Ensures `dir` exists, is not a symlink, and on Unix is owned by the current effective UID with `0700` permissions.
fn ensure_secure_cursor_dir(dir: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
        let uid = current_euid();
        let meta = match fs::symlink_metadata(dir) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let mut builder = fs::DirBuilder::new();
                builder.recursive(true).mode(0o700);
                builder.create(dir).map_err(|ce| {
                    format!(
                        "Failed to create cursor directory '{}': {ce}",
                        dir.display()
                    )
                })?;
                fs::symlink_metadata(dir).map_err(|se| {
                    format!("Failed to stat cursor directory '{}': {se}", dir.display())
                })?
            }
            Err(e) => {
                return Err(format!(
                    "Failed to stat cursor directory '{}': {e}",
                    dir.display()
                ));
            }
        };
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(format!(
                "Refusing insecure non-directory or symlink cursor path '{}'",
                dir.display()
            ));
        }
        if meta.uid() != uid {
            return Err(format!(
                "Refusing cursor directory '{}' owned by UID {} (expected {})",
                dir.display(),
                meta.uid(),
                uid
            ));
        }
        if (meta.permissions().mode() & 0o077) != 0 {
            fs::set_permissions(dir, fs::Permissions::from_mode(0o700)).map_err(|e| {
                format!(
                    "Failed to enforce 0700 permissions on cursor directory '{}': {e}",
                    dir.display()
                )
            })?;
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        fs::create_dir_all(dir)
            .map_err(|e| format!("Failed to create cursor directory '{}': {e}", dir.display()))?;
        let meta = fs::symlink_metadata(dir)
            .map_err(|e| format!("Failed to stat cursor directory '{}': {e}", dir.display()))?;
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(format!(
                "Refusing insecure non-directory or symlink cursor path '{}'",
                dir.display()
            ));
        }
        Ok(())
    }
}

fn standalone_cursor_paths_in(dir: &Path, output_file: &Path) -> (PathBuf, PathBuf, (u64, u64)) {
    let key = normalize_output_cursor_key(output_file);
    let (h1, h2) = cursor_key_hashes(&key);
    let cur = dir.join(format!("{h1:016x}{h2:016x}.cur"));
    let lock = dir.join(format!("{h1:016x}{h2:016x}.lock"));
    (cur, lock, (h1, h2))
}

fn acquire_cursor_output_lock(lock_path: &Path) -> Result<File, String> {
    let deadline = Instant::now() + CURSOR_LOCK_TIMEOUT;
    let mut sleep_ms = 5u64;
    loop {
        let mut opts = OpenOptions::new();
        opts.read(true).write(true).create(true).truncate(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let file = opts
            .open(lock_path)
            .map_err(|e| format!("Failed to open wavtool lock '{}': {e}", lock_path.display()))?;
        match file.try_lock() {
            Ok(()) => return Ok(file),
            Err(std::fs::TryLockError::WouldBlock) => {
                if Instant::now() >= deadline {
                    return Err(format!(
                        "Timed out acquiring wavtool output lock '{}'",
                        lock_path.display()
                    ));
                }
                std::thread::sleep(Duration::from_millis(sleep_ms));
                sleep_ms = (sleep_ms * 2).min(40);
            }
            Err(std::fs::TryLockError::Error(e)) => {
                return Err(format!(
                    "Failed to lock wavtool output '{}': {e}",
                    lock_path.display()
                ));
            }
        }
    }
}

#[inline]
fn compute_cursor_checksum(
    header_prefix_72: &[u8],
    key_hashes: (u64, u64),
    tail_bytes: &[u8],
) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for slice in [
        header_prefix_72,
        &key_hashes.0.to_le_bytes()[..],
        &key_hashes.1.to_le_bytes()[..],
        tail_bytes,
    ] {
        for &b in slice {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn load_standalone_cursor(path: &Path, key_hashes: (u64, u64)) -> Option<StandaloneCursorRecord> {
    let meta = fs::symlink_metadata(path).ok()?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return None;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if meta.uid() != current_euid() {
            return None;
        }
    }
    let max_valid_bytes = STANDALONE_CURSOR_HEADER_LEN + MAX_TAIL_CACHE_SAMPLES * 4;
    if (meta.len() as usize) < STANDALONE_CURSOR_HEADER_LEN
        || (meta.len() as usize) > max_valid_bytes
    {
        return None;
    }

    let bytes = fs::read(path).ok()?;
    if bytes.len() < STANDALONE_CURSOR_HEADER_LEN || &bytes[0..8] != STANDALONE_CURSOR_MAGIC {
        return None;
    }

    let mtime_ns = i128::from_le_bytes(bytes[8..24].try_into().ok()?);
    let size = u64::from_le_bytes(bytes[24..32].try_into().ok()?);
    let has_batch_id = bytes[32] != 0;
    let committed = bytes[33] != 0;
    let format = WavOutputFormat::from_code(bytes[34])?;
    let steps_done = u32::from_le_bytes(bytes[36..40].try_into().ok()?);
    let raw_batch_id = u64::from_le_bytes(bytes[40..48].try_into().ok()?);
    let cursor_ms = f64::from_le_bytes(bytes[48..56].try_into().ok()?);
    let sample_rate = u32::from_le_bytes(bytes[56..60].try_into().ok()?);
    let total_samples_u64 = u64::from_le_bytes(bytes[60..68].try_into().ok()?);
    let tail_count = u32::from_le_bytes(bytes[68..72].try_into().ok()?) as usize;
    let stored_checksum = u64::from_le_bytes(bytes[72..80].try_into().ok()?);

    if !cursor_ms.is_finite()
        || cursor_ms < 0.0
        || cursor_ms > MAX_STANDALONE_TOTAL_DUR_MS
        || !(8_000..=192_000).contains(&sample_rate)
        || tail_count > MAX_TAIL_CACHE_SAMPLES
        || (tail_count as u64) > total_samples_u64
    {
        return None;
    }
    let total_samples = usize::try_from(total_samples_u64).ok()?;
    let expected_len = STANDALONE_CURSOR_HEADER_LEN + tail_count * 4;
    if bytes.len() != expected_len {
        return None;
    }

    let tail_bytes = &bytes[STANDALONE_CURSOR_HEADER_LEN..];
    if compute_cursor_checksum(&bytes[0..72], key_hashes, tail_bytes) != stored_checksum {
        return None;
    }

    let mut tail_f32 = Vec::with_capacity(tail_count);
    for &chunk in tail_bytes.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(chunk);
        tail_f32.push(if v.is_finite() { v } else { 0.0 });
    }

    Some(StandaloneCursorRecord {
        sig: StatSig { mtime_ns, size },
        batch_id: has_batch_id.then_some(raw_batch_id),
        steps_done,
        committed,
        format,
        sample_rate,
        total_samples,
        cursor_ms,
        tail_f32,
    })
}

fn save_standalone_cursor(
    dir: &Path,
    path: &Path,
    key_hashes: (u64, u64),
    rec: &StandaloneCursorRecord,
) -> Result<(), String> {
    let tail_slice: &[f32] = if rec.committed { &[] } else { &rec.tail_f32 };
    let tail_byte_len = tail_slice.len() * 4;
    let mut buf = Vec::with_capacity(STANDALONE_CURSOR_HEADER_LEN + tail_byte_len);
    buf.resize(STANDALONE_CURSOR_HEADER_LEN, 0u8);

    buf[0..8].copy_from_slice(STANDALONE_CURSOR_MAGIC);
    buf[8..24].copy_from_slice(&rec.sig.mtime_ns.to_le_bytes());
    buf[24..32].copy_from_slice(&rec.sig.size.to_le_bytes());
    if let Some(bid) = rec.batch_id {
        buf[32] = 1;
        buf[40..48].copy_from_slice(&bid.to_le_bytes());
    }
    buf[33] = u8::from(rec.committed);
    buf[34] = rec.format.code();
    buf[36..40].copy_from_slice(&rec.steps_done.to_le_bytes());
    buf[48..56].copy_from_slice(&rec.cursor_ms.to_le_bytes());
    buf[56..60].copy_from_slice(&rec.sample_rate.to_le_bytes());
    buf[60..68].copy_from_slice(&(rec.total_samples as u64).to_le_bytes());
    buf[68..72].copy_from_slice(&(tail_slice.len() as u32).to_le_bytes());

    for &v in tail_slice {
        let clean = if v.is_finite() { v } else { 0.0 };
        buf.extend_from_slice(&clean.to_le_bytes());
    }

    let checksum = compute_cursor_checksum(
        &buf[0..72],
        key_hashes,
        &buf[STANDALONE_CURSOR_HEADER_LEN..],
    );
    buf[72..80].copy_from_slice(&checksum.to_le_bytes());

    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("cursor");
    let tmp = dir.join(format!(".{stem}.{}.tmp", Uuid::new_v4().simple()));
    {
        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts
            .open(&tmp)
            .map_err(|e| format!("Failed to create cursor tmp '{}': {e}", tmp.display()))?;
        if let Err(e) = f.write_all(&buf).and_then(|()| f.flush()) {
            let _ = fs::remove_file(&tmp);
            return Err(format!(
                "Failed to write cursor tmp '{}': {e}",
                tmp.display()
            ));
        }
    }

    if let Err(e) = rename_with_retry(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(format!(
            "Failed to commit cursor '{}' -> '{}': {e}",
            tmp.display(),
            path.display()
        ));
    }
    Ok(())
}

/// Metadata for an active uncommitted standalone `MWCURS03` prefix handed over to `melos-server`,
/// including its unquantized 32-bit float overlap tail so cross-mode handover preserves full precision.
#[derive(Debug, Clone, PartialEq)]
pub struct ActiveStandalonePrefix {
    pub cursor_ms: f64,
    pub steps_done: u32,
    pub sample_rate: u32,
    pub total_samples: usize,
    pub tail_f32: Vec<f32>,
}

/// Returns `true` when `output_file` currently exists on disk and has an active, uncommitted
/// standalone `MWCURS03` cursor matching its exact `(mtime_ns, size)` signature.
///
/// Allows `melos-wavtool` CLI in `UnixWavtool` mode to skip TCP server probing completely (`0.00 ms`)
/// on Steps 2..N of an ongoing standalone phrase.
pub fn has_active_standalone_cursor(output_file: &Path) -> bool {
    let Some(sig) = stat_sig(output_file) else {
        return false;
    };
    let dir = standalone_cursor_dir();
    let (cursor_path, _, key_hashes) = standalone_cursor_paths_in(&dir, output_file);
    load_standalone_cursor(&cursor_path, key_hashes)
        .is_some_and(|rec| !rec.committed && rec.sig == sig)
}

/// Atomically claims and removes an active uncommitted `UnixWavtool` standalone `MWCURS03` cursor
/// matching `output_file`, allowing `hifiserver` to adopt any earlier serverless standalone prefix
/// steps seamlessly when a subsequent `melos` note promotes the phrase to `hifiserver`.
pub fn take_active_standalone_cursor(output_file: &Path) -> Option<ActiveStandalonePrefix> {
    take_active_standalone_cursor_in(&standalone_cursor_dir(), output_file)
}

fn take_active_standalone_cursor_in(
    dir: &Path,
    output_file: &Path,
) -> Option<ActiveStandalonePrefix> {
    let pre_sig = stat_sig(output_file)?;
    let (cursor_path, lock_path, key_hashes) = standalone_cursor_paths_in(dir, output_file);
    let cur_meta = fs::symlink_metadata(&cursor_path).ok()?;
    if cur_meta.file_type().is_symlink() || !cur_meta.is_file() {
        return None;
    }
    if let Ok(modified) = cur_meta.modified() {
        if SystemTime::now()
            .duration_since(modified)
            .is_ok_and(|age| age > Duration::from_secs(3600))
        {
            return None;
        }
    }
    let _lock = acquire_cursor_output_lock(&lock_path).ok()?;
    let sig = stat_sig(output_file)?;
    if sig != pre_sig {
        return None;
    }
    let rec = load_standalone_cursor(&cursor_path, key_hashes)?;
    if rec.batch_id.is_some() || rec.committed || rec.sig != sig || rec.cursor_ms <= 0.0 {
        return None;
    }
    let _ = fs::remove_file(&cursor_path);
    Some(ActiveStandalonePrefix {
        cursor_ms: rec.cursor_ms,
        steps_done: rec.steps_done,
        sample_rate: rec.sample_rate,
        total_samples: rec.total_samples,
        tail_f32: rec.tail_f32,
    })
}

fn maybe_prune_stale_cursors(dir: &Path, hash_hint: u64, active_lock_path: &Path) {
    if (hash_hint & 0x3F) != 0 {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let now = SystemTime::now();
    let max_age = Duration::from_secs(24 * 3600);
    for entry in entries.flatten() {
        let p = entry.path();
        if p == active_lock_path {
            continue;
        }
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
        let is_cur_or_tmp = ext.eq_ignore_ascii_case("cur") || ext.eq_ignore_ascii_case("tmp");
        let is_lock = ext.eq_ignore_ascii_case("lock");
        if !is_cur_or_tmp && !is_lock {
            continue;
        }
        let Ok(modified) = entry.metadata().and_then(|m| m.modified()) else {
            continue;
        };
        if !now.duration_since(modified).is_ok_and(|age| age > max_age) {
            continue;
        }
        if is_lock {
            if let Ok(f) = OpenOptions::new().read(true).write(true).open(&p) {
                if f.try_lock().is_ok() {
                    drop(f);
                    let _ = fs::remove_file(p);
                }
            }
        } else {
            let _ = fs::remove_file(p);
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct CanonicalWavHeader {
    sample_rate: u32,
    format: WavOutputFormat,
    total_samples: usize,
}

fn build_canonical_wav_header(
    total_samples: usize,
    sample_rate: u32,
    format: WavOutputFormat,
) -> Result<([u8; CANONICAL_WAV_HEADER_LEN], u64), String> {
    let bps = format.bytes_per_sample() as u64;
    let data_bytes_u64 = (total_samples as u64)
        .checked_mul(bps)
        .ok_or_else(|| "WAV data byte count overflow".to_string())?;
    let pad = data_bytes_u64 & 1;
    let riff_size_u64 = 36u64
        .checked_add(data_bytes_u64)
        .and_then(|v| v.checked_add(pad))
        .ok_or_else(|| "RIFF chunk size overflow".to_string())?;
    let riff_size = u32::try_from(riff_size_u64)
        .map_err(|_| format!("WAV output size {riff_size_u64} exceeds 4 GiB RIFF limit"))?;
    let data_bytes = u32::try_from(data_bytes_u64)
        .map_err(|_| format!("WAV data chunk {data_bytes_u64} exceeds 4 GiB RIFF limit"))?;
    let byte_rate = sample_rate
        .checked_mul(format.bytes_per_sample() as u32)
        .ok_or_else(|| "WAV byte rate overflow".to_string())?;

    let mut hdr = [0u8; CANONICAL_WAV_HEADER_LEN];
    hdr[0..4].copy_from_slice(b"RIFF");
    hdr[4..8].copy_from_slice(&riff_size.to_le_bytes());
    hdr[8..12].copy_from_slice(b"WAVE");
    hdr[12..16].copy_from_slice(b"fmt ");
    hdr[16..20].copy_from_slice(&16u32.to_le_bytes());
    hdr[20..22].copy_from_slice(&format.format_tag().to_le_bytes());
    hdr[22..24].copy_from_slice(&1u16.to_le_bytes()); // mono
    hdr[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    hdr[28..32].copy_from_slice(&byte_rate.to_le_bytes());
    hdr[32..34].copy_from_slice(&(format.bytes_per_sample() as u16).to_le_bytes());
    hdr[34..36].copy_from_slice(&format.bits_per_sample().to_le_bytes());
    hdr[36..40].copy_from_slice(b"data");
    hdr[40..44].copy_from_slice(&data_bytes.to_le_bytes());

    Ok((hdr, data_bytes_u64))
}

fn inspect_canonical_wav_header(path: &Path) -> Option<CanonicalWavHeader> {
    let safe = to_os_long_path(path);
    let mut f = File::open(&safe).ok()?;
    let file_len = f.metadata().ok()?.len();
    if file_len < CANONICAL_WAV_HEADER_LEN as u64 {
        return None;
    }
    let mut hdr = [0u8; CANONICAL_WAV_HEADER_LEN];
    f.read_exact(&mut hdr).ok()?;
    if &hdr[0..4] != b"RIFF"
        || &hdr[8..12] != b"WAVE"
        || &hdr[12..16] != b"fmt "
        || &hdr[36..40] != b"data"
    {
        return None;
    }
    let fmt_size = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]);
    let tag = u16::from_le_bytes([hdr[20], hdr[21]]);
    let channels = u16::from_le_bytes([hdr[22], hdr[23]]);
    let sample_rate = u32::from_le_bytes([hdr[24], hdr[25], hdr[26], hdr[27]]);
    let block_align = u16::from_le_bytes([hdr[32], hdr[33]]);
    let bits = u16::from_le_bytes([hdr[34], hdr[35]]);
    let data_bytes = u32::from_le_bytes([hdr[40], hdr[41], hdr[42], hdr[43]]) as u64;

    if fmt_size != 16 || channels != 1 || !(8_000..=192_000).contains(&sample_rate) {
        return None;
    }
    let format = match (tag, bits, block_align) {
        (1, 16, 2) => WavOutputFormat::Pcm16,
        (1, 24, 3) => WavOutputFormat::Pcm24,
        (3, 32, 4) => WavOutputFormat::Float32,
        _ => return None,
    };
    let bps = format.bytes_per_sample() as u64;
    if !data_bytes.is_multiple_of(bps) {
        return None;
    }
    let min_expected = (CANONICAL_WAV_HEADER_LEN as u64).checked_add(data_bytes)?;
    let max_expected = min_expected.checked_add(data_bytes & 1)?;
    if file_len < min_expected || file_len > max_expected {
        return None;
    }
    let total_samples = usize::try_from(data_bytes / bps).ok()?;
    Some(CanonicalWavHeader {
        sample_rate,
        format,
        total_samples,
    })
}

fn read_canonical_wav_slice(
    file: &mut File,
    format: WavOutputFormat,
    start_sample: usize,
    count: usize,
    dst: &mut [f32],
) -> Result<(), String> {
    debug_assert_eq!(dst.len(), count);
    if count == 0 {
        return Ok(());
    }
    let bps = format.bytes_per_sample();
    let byte_offset = (CANONICAL_WAV_HEADER_LEN as u64)
        .checked_add((start_sample as u64).saturating_mul(bps as u64))
        .ok_or_else(|| "WAV seek offset overflow".to_string())?;
    file.seek(SeekFrom::Start(byte_offset))
        .map_err(|e| format!("WAV seek failed: {e}"))?;
    let mut raw = vec![0u8; count * bps];
    file.read_exact(&mut raw)
        .map_err(|e| format!("WAV slice read failed: {e}"))?;

    match format {
        WavOutputFormat::Pcm16 => {
            for (d, &c) in dst.iter_mut().zip(raw.as_chunks::<2>().0) {
                *d = i16::from_le_bytes(c) as f32 / 32768.0;
            }
        }
        WavOutputFormat::Pcm24 => {
            for (d, &c) in dst.iter_mut().zip(raw.as_chunks::<3>().0) {
                let packed = (c[0] as i32) | ((c[1] as i32) << 8) | ((c[2] as i32) << 16);
                let signed = (packed << 8) >> 8;
                *d = signed as f32 / 8_388_608.0;
            }
        }
        WavOutputFormat::Float32 => {
            for (d, &c) in dst.iter_mut().zip(raw.as_chunks::<4>().0) {
                let v = f32::from_le_bytes(c);
                *d = if v.is_finite() { v } else { 0.0 };
            }
        }
    }
    Ok(())
}

struct Xorshift64Star {
    state: u64,
}

impl Xorshift64Star {
    #[inline]
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    fn next_u01(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Zero-mean Triangular Probability Density Function (TPDF) noise in `(-1.0, 1.0)` LSB.
    #[inline]
    fn next_tpdf(&mut self) -> f64 {
        self.next_u01() + self.next_u01() - 1.0
    }
}

fn encode_delivery_samples(
    samples: &[f32],
    config: &StandaloneWavtoolConfig,
    dither_seed: u64,
) -> Vec<u8> {
    let bps = config.output_format.bytes_per_sample();
    let mut out = Vec::with_capacity(samples.len() * bps);
    let mut rng = Xorshift64Star::new(dither_seed);

    match config.output_format {
        WavOutputFormat::Pcm16 => {
            for &raw_s in samples {
                let s = if config.soft_clip {
                    transparent_soft_clip(raw_s)
                } else if raw_s.is_finite() {
                    raw_s
                } else {
                    0.0
                };
                let q = if config.tpdf_dither && s.abs() > 1.0e-9 {
                    // Mid-tread (+0.5 + zero-mean TPDF(-1, 1)) gives exact E[Q(x)] == x unbiased quantization
                    // with zero -0.5 LSB DC offset and zero step across the digital-silence gate.
                    ((s as f64) * 32768.0 + 0.5 + rng.next_tpdf())
                        .floor()
                        .clamp(-32768.0, 32767.0) as i16
                } else {
                    ((s as f64) * 32768.0).floor().clamp(-32768.0, 32767.0) as i16
                };
                out.extend_from_slice(&q.to_le_bytes());
            }
        }
        WavOutputFormat::Pcm24 => {
            for &raw_s in samples {
                let s = if config.soft_clip {
                    transparent_soft_clip(raw_s)
                } else if raw_s.is_finite() {
                    raw_s
                } else {
                    0.0
                };
                let q = if config.tpdf_dither && s.abs() > 1.0e-9 {
                    ((s as f64) * 8_388_608.0 + 0.5 + rng.next_tpdf())
                        .floor()
                        .clamp(-8_388_608.0, 8_388_607.0) as i32
                } else {
                    ((s as f64) * 8_388_608.0)
                        .floor()
                        .clamp(-8_388_608.0, 8_388_607.0) as i32
                };
                let le = q.to_le_bytes();
                out.extend_from_slice(&le[0..3]);
            }
        }
        WavOutputFormat::Float32 => {
            for &raw_s in samples {
                let s = if config.soft_clip {
                    transparent_soft_clip(raw_s)
                } else if raw_s.is_finite() {
                    raw_s
                } else {
                    0.0
                };
                out.extend_from_slice(&s.to_le_bytes());
            }
        }
    }
    out
}

fn write_canonical_wav_full(
    output_file: &Path,
    samples: &[f32],
    sample_rate: u32,
    config: &StandaloneWavtoolConfig,
    dither_seed: u64,
) -> Result<(), String> {
    let safe_dest = to_os_long_path(output_file);
    if let Some(parent) = safe_dest.parent() {
        if !parent.as_os_str().is_empty() {
            let safe_parent = to_os_long_path(parent);
            fs::create_dir_all(&safe_parent).map_err(|e| {
                format!(
                    "Failed to create wavtool output directory '{}': {e}",
                    parent.display()
                )
            })?;
        }
    }
    let (hdr, data_bytes) =
        build_canonical_wav_header(samples.len(), sample_rate, config.output_format)?;
    let encoded = encode_delivery_samples(samples, config, dither_seed);
    let mut f = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(&safe_dest)
        .map_err(|e| {
            format!(
                "Failed to open wavtool output '{}' for writing: {e}",
                output_file.display()
            )
        })?;
    f.write_all(&hdr).map_err(|e| {
        format!(
            "Failed to write WAV header '{}': {e}",
            output_file.display()
        )
    })?;
    f.write_all(&encoded).map_err(|e| {
        format!(
            "Failed to write WAV samples '{}': {e}",
            output_file.display()
        )
    })?;
    if (data_bytes & 1) == 1 {
        f.write_all(&[0u8])
            .map_err(|e| format!("Failed to write RIFF pad '{}': {e}", output_file.display()))?;
    }
    f.flush()
        .map_err(|e| format!("Failed to flush WAV '{}': {e}", output_file.display()))?;
    Ok(())
}

/// Estimates fundamental pitch period $T_0$ (in samples) and normalized centered autocorrelation
/// voicing confidence $R(T_0) \in [0, 1]$ using a 2-stage coarse/fine NACF search with ZCR sibilant gating.
fn estimate_fundamental_period_and_voicing(
    x: &[f32],
    sample_rate: u32,
    min_voicing: f64,
) -> Option<(usize, f64)> {
    let sr_f = sample_rate as f64;
    let min_period = ((sr_f / 1100.0).round() as usize).max(4);
    let max_period = ((sr_f / 50.0).round() as usize).min(x.len() / 2);
    if x.len() < min_period * 2 || max_period < min_period {
        return None;
    }

    let n = x.len();
    let mean = x.iter().map(|&v| v as f64).sum::<f64>() / (n as f64);
    let mut xc = Vec::with_capacity(n);
    let mut e_total = 0.0_f64;
    for &v in x {
        let c = (v as f64) - mean;
        e_total += c * c;
        xc.push(c);
    }
    let ac_rms = (e_total / (n as f64)).sqrt();
    if ac_rms < 1.0e-3 {
        return None;
    }

    // Reject unvoiced fricatives/sibilants (`s`, `sh`, `f`, `ch`) via zero-crossing rate.
    let mut crossings = 0usize;
    for i in 0..(n - 1) {
        if (xc[i] >= 0.0) != (xc[i + 1] >= 0.0) {
            crossings += 1;
        }
    }
    let zcr = (crossings as f64) / ((n - 1) as f64);
    let max_voiced_zcr = (0.25 * 44_100.0 / sr_f).clamp(0.12, 0.35);
    if zcr > max_voiced_zcr {
        return None;
    }

    let max_corr_span = ((0.025 * sr_f).round() as usize).max(1024);
    let corr_span = (n - max_period).min(max_corr_span).max(min_period);
    let mut e0 = 0.0_f64;
    for &v in &xc[..corr_span] {
        e0 += v * v;
    }
    if e0 <= 1.0e-12 {
        return None;
    }

    let eval_nacf = |tau: usize| -> f64 {
        let span = corr_span.min(n - tau);
        if span == 0 {
            return 0.0;
        }
        let mut dot = 0.0_f64;
        let mut ea = 0.0_f64;
        let mut eb = 0.0_f64;
        for i in 0..span {
            let a = xc[i];
            let b = xc[i + tau];
            dot += a * b;
            ea += a * a;
            eb += b * b;
        }
        let denom = (ea * eb).sqrt();
        if denom <= 1.0e-12 {
            0.0
        } else {
            dot / denom
        }
    };

    let stride = ((sample_rate / 22_050).max(1) as usize) * 2;
    let mut coarse: Vec<(usize, f64)> = Vec::with_capacity((max_period - min_period) / stride + 2);
    let mut global_max = -1.0_f64;
    let mut global_argmax = min_period;

    let mut tau = min_period;
    while tau <= max_period {
        let r = eval_nacf(tau);
        if r > global_max {
            global_max = r;
            global_argmax = tau;
        }
        coarse.push((tau, r));
        tau += stride;
    }

    if global_max < min_voicing * 0.92 {
        return None;
    }

    // McLeod/YIN-style first strong peak picker so we lock onto T0 rather than 2*T0 subharmonics.
    let peak_thresh = (global_max * 0.85).max(min_voicing * 0.92);
    let mut chosen_coarse = global_argmax;
    let mut passed_dip = coarse.first().is_none_or(|&(_, r0)| r0 < peak_thresh);
    for idx in 0..coarse.len() {
        let (t_cur, r_cur) = coarse[idx];
        if r_cur < 0.40 {
            passed_dip = true;
        }
        if !passed_dip && idx > 0 && r_cur > coarse[idx - 1].1 {
            passed_dip = true;
        }
        if passed_dip && r_cur >= peak_thresh {
            let ge_prev = idx == 0 || r_cur >= coarse[idx - 1].1;
            let ge_next = idx + 1 == coarse.len() || r_cur >= coarse[idx + 1].1;
            if ge_prev && ge_next {
                chosen_coarse = t_cur;
                break;
            }
        }
    }

    let fine_lo = chosen_coarse.saturating_sub(stride).max(min_period);
    let fine_hi = (chosen_coarse + stride).min(max_period);
    let mut best_t0 = chosen_coarse;
    let mut best_r = -1.0_f64;
    for t in fine_lo..=fine_hi {
        let r = eval_nacf(t);
        if r > best_r {
            best_r = r;
            best_t0 = t;
        }
    }

    (best_r >= min_voicing).then_some((best_t0, best_r))
}

/// Computes voicing-gated zero-drift read-pointer phase offset `lag` (in samples).
///
/// Crucially modifies ONLY the source read index (`stp_samples + lag`), NEVER `s0`, `s1`, or `cursor_ms`,
/// preserving 100% sample-exact timeline invariants and consonant Preutterance/OTR placement.
pub fn compute_voicing_gated_phase_lag(
    prev_ovr: &[f32],
    in_samples: &[f32],
    stp_samples: isize,
    ovr_ms: f64,
    sample_rate: u32,
) -> isize {
    if stp_samples < 0 || ovr_ms < 4.0 || prev_ovr.is_empty() || in_samples.is_empty() {
        return 0;
    }
    let sr_f = sample_rate as f64;
    let min_period = ((sr_f / 1100.0).round() as usize).max(4);
    let analysis_cap = ((0.080 * sr_f).round() as usize).max(min_period * 2);
    let ovr_samples = ((ovr_ms * sr_f / 1000.0).round() as isize).max(0) as usize;
    let stp_u = stp_samples as usize;
    if stp_u >= in_samples.len() {
        return 0;
    }

    let analysis_len = ovr_samples
        .min(prev_ovr.len())
        .min(in_samples.len() - stp_u)
        .min(analysis_cap);
    if analysis_len < min_period * 2 {
        return 0;
    }

    let next_ovr = &in_samples[stp_u..stp_u + analysis_len];

    // 4-quarter envelope stationarity gate: plosives / stop closures / glottal attacks (`k`, `t`, `p`, `ʔ`)
    // have a low-energy closure followed by a >13 dB burst anywhere inside `next_ovr` — never shift transient onsets.
    let q_len = analysis_len / 4;
    if q_len >= 8 {
        let mut q_min = f64::INFINITY;
        let mut q_max = 0.0_f64;
        for q in 0..4 {
            let sub = &next_ovr[q * q_len..(q + 1) * q_len];
            let eq: f64 = sub.iter().map(|&v| (v as f64) * (v as f64)).sum();
            q_min = q_min.min(eq);
            q_max = q_max.max(eq);
        }
        if q_max > 1.0e-8 && q_min < 0.05 * q_max {
            return 0;
        }
    }

    // Use front 75% of `prev_ovr` for voicing check before Note 1's `p3` release tapers to zero.
    let prev_voicing_len = ((analysis_len * 3) / 4)
        .max(min_period * 2)
        .min(analysis_len);
    let Some((_t0_prev, _r_prev)) =
        estimate_fundamental_period_and_voicing(&prev_ovr[..prev_voicing_len], sample_rate, 0.55)
    else {
        return 0;
    };
    let Some((t0_next, _r_next)) =
        estimate_fundamental_period_and_voicing(next_ovr, sample_rate, 0.65)
    else {
        return 0;
    };

    let half_t0 = (t0_next / 2) as isize;
    if half_t0 <= 0 {
        return 0;
    }
    // `half_t0` already bounds high pitches tightly (e.g. ±2.5 ms @ 200 Hz, ±1.1 ms @ 440 Hz);
    // ±10.0 ms / +15.0 ms outer ceilings allow male baritone/bass voices down to 50..100 Hz (`T0` = 10..20 ms)
    // to achieve full 360° phase alignment instead of stalling short of anti-phase recovery.
    let max_sym_cap = ((0.010 * sr_f).round() as isize).max(1);
    let max_pos_cap = ((0.015 * sr_f).round() as isize).max(max_sym_cap);
    let half_bound = half_t0.min(max_sym_cap);

    // Guarantee `stp_samples + lag >= 0` (never inserting leading silence holes); when `stp_samples < half_bound`
    // (e.g. `stp == 0`), shift the search window smoothly into `[0, min(T0, 15ms)]` so full 360° phase lock remains reachable.
    let lag_min = (-half_bound).max(-stp_samples);
    let neg_deficit = (half_bound + lag_min).max(0);
    let avail_pos = (in_samples.len() as isize) - stp_samples - (analysis_len as isize);
    let lag_max = (half_bound + neg_deficit)
        .min(max_pos_cap)
        .min(avail_pos.max(0));
    if lag_min > lag_max {
        return 0;
    }

    // Center cross-correlation window right around the true crossfade midpoint (`analysis_len / 2`, where `g1 ≈ g2 ≈ 0.5`).
    let max_w_len = ((0.035 * sr_f).round() as usize).max(1536);
    let w_len = ((analysis_len * 5) / 7)
        .clamp(min_period * 2, max_w_len)
        .min(analysis_len);
    let w_start = (analysis_len / 2).saturating_sub(w_len / 2);
    let w_end = (w_start + w_len).min(analysis_len);
    let w_len = w_end - w_start;

    let a_slice = &prev_ovr[w_start..w_end];
    let a_mean = a_slice.iter().map(|&v| v as f64).sum::<f64>() / (w_len as f64);
    let mut a_centered = Vec::with_capacity(w_len);
    let mut ea = 0.0_f64;
    for &v in a_slice {
        let c = (v as f64) - a_mean;
        ea += c * c;
        a_centered.push(c);
    }
    if ea <= 1.0e-12 {
        return 0;
    }

    let eval_lag_ncc = |lag: isize| -> f64 {
        let base = ((stp_samples + lag) as usize) + w_start;
        let b_slice = &in_samples[base..base + w_len];
        let b_mean = b_slice.iter().map(|&v| v as f64).sum::<f64>() / (w_len as f64);
        let mut dot = 0.0_f64;
        let mut eb = 0.0_f64;
        for i in 0..w_len {
            let bc = (b_slice[i] as f64) - b_mean;
            dot += a_centered[i] * bc;
            eb += bc * bc;
        }
        let denom = (ea * eb).sqrt();
        if denom <= 1.0e-12 {
            0.0
        } else {
            dot / denom
        }
    };

    let corr_zero = if (lag_min..=lag_max).contains(&0) {
        eval_lag_ncc(0)
    } else {
        -1.0
    };

    let t0_f = (t0_next.max(1)) as f64;
    let score_of = |lag: isize, r: f64| -> f64 { r - 0.015 * ((lag.abs() as f64) / t0_f) };

    let lag_stride = (((sample_rate / 22_050).max(1)) as isize).max(2);
    let mut best_coarse_lag = 0isize.clamp(lag_min, lag_max);
    let mut best_coarse_score = f64::NEG_INFINITY;
    let mut lag = lag_min;
    while lag <= lag_max {
        let r = eval_lag_ncc(lag);
        let sc = score_of(lag, r);
        if sc > best_coarse_score {
            best_coarse_score = sc;
            best_coarse_lag = lag;
        }
        lag += lag_stride;
    }

    let fine_lo = (best_coarse_lag - lag_stride).max(lag_min);
    let fine_hi = (best_coarse_lag + lag_stride).min(lag_max);
    let mut best_lag = best_coarse_lag;
    let mut best_corr = -1.0_f64;
    let mut best_score = f64::NEG_INFINITY;
    for l in fine_lo..=fine_hi {
        let r = eval_lag_ncc(l);
        let sc = score_of(l, r);
        if sc > best_score {
            best_score = sc;
            best_corr = r;
            best_lag = l;
        }
    }

    if best_corr > 0.35 && (best_corr - corr_zero) > 0.05 {
        best_lag
    } else {
        0
    }
}

/// Renders incoming `in_samples` over `[0..step_len]` using segmented `f64` linear envelope recurrence
/// (zero inner-loop breakpoint recomputation or bounds branches) plus optional `0.5 ms` Edge De-Click.
pub fn render_note_with_segmented_envelope(
    in_samples: &[f32],
    effective_stp: isize,
    step_len: usize,
    dur_ms: f64,
    sample_rate: u32,
    envelope: &WavtoolEnvelope,
    edge_declick: bool,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; step_len];
    if step_len == 0 || in_samples.is_empty() || !dur_ms.is_finite() || dur_ms <= 0.0 {
        return out;
    }

    let active_start = ((-effective_stp).max(0) as usize).min(step_len);
    let active_end = ((in_samples.len() as isize - effective_stp).max(0) as usize).min(step_len);
    if active_start >= active_end {
        return out;
    }

    let sr_f = sample_rate as f64;
    let dt_ms = 1000.0 / sr_f;
    let (xs, ys, count) = envelope.resolved_points(dur_ms);
    if count == 0 {
        return out;
    }

    // Build up to 6 monotonic sample-index segments `[seg_lo..seg_hi]` with exact linear recurrence `(g0, dg)`.
    let sample_for_ms = |ms: f64| -> usize {
        if ms <= 0.0 {
            active_start
        } else {
            let idx = (ms / dt_ms).ceil() as usize;
            idx.clamp(active_start, active_end)
        }
    };

    let mut cursor = active_start;

    // Leading flat region `pos_ms <= xs[0]`
    let s_x0 = sample_for_ms(xs[0]);
    if cursor < s_x0 {
        let g = ys[0].max(0.0) as f32;
        if g > 0.0 {
            let src_base = (cursor as isize + effective_stp) as usize;
            for k in 0..(s_x0 - cursor) {
                out[cursor + k] = in_samples[src_base + k] * g;
            }
        }
        cursor = s_x0;
    }

    // Interior linear ramp segments `[xs[seg] .. xs[seg + 1]]`
    for seg in 0..(count - 1) {
        if cursor >= active_end {
            break;
        }
        let x_lo = xs[seg];
        let x_hi = xs[seg + 1];
        let seg_end = sample_for_ms(x_hi).max(cursor);
        if seg_end <= cursor {
            continue;
        }
        let span_ms = x_hi - x_lo;
        let src_base = (cursor as isize + effective_stp) as usize;
        if span_ms <= 1.0e-12 {
            let g = ys[seg + 1].max(0.0) as f32;
            if g > 0.0 {
                for k in 0..(seg_end - cursor) {
                    out[cursor + k] = in_samples[src_base + k] * g;
                }
            }
        } else {
            let slope_ms = (ys[seg + 1] - ys[seg]) / span_ms;
            let start_pos_ms = (cursor as f64) * dt_ms;
            let mut g_acc = ys[seg] + (start_pos_ms - x_lo) * slope_ms;
            let dg = slope_ms * dt_ms;
            for k in 0..(seg_end - cursor) {
                let g = g_acc.max(0.0) as f32;
                out[cursor + k] = in_samples[src_base + k] * g;
                g_acc += dg;
            }
        }
        cursor = seg_end;
    }

    // Trailing flat region `pos_ms >= xs[count - 1]`
    if cursor < active_end {
        let g = ys[count - 1].max(0.0) as f32;
        if g > 0.0 {
            let src_base = (cursor as isize + effective_stp) as usize;
            for k in 0..(active_end - cursor) {
                out[cursor + k] = in_samples[src_base + k] * g;
            }
        }
    }

    // Sub-millisecond (`0.5 ms`) raised-cosine Edge De-Click when `p2 == 0` or `p3 == 0` leaves an un-ramped step edge.
    // Anchor strictly to the true outer non-zero sample boundaries (`active_start` when `ys[0] > 0` else `s_x0`,
    // and `active_end` when `ys[last] > 0` else `s_x_last` using the exact same `sample_for_ms` `.ceil()` boundary)
    // so `p1 > 0` / `p4 > 0` plateaus never get mid-note notches and fractional breakpoints never leave a 1-sample spike.
    if edge_declick {
        let s_x_last = sample_for_ms(xs[count - 1]);
        let atk_edge = if envelope.p2_ms <= 0.0 {
            if ys[0] > 1.0e-6 {
                Some(active_start)
            } else if count >= 2 && ys[1] > 1.0e-6 {
                Some(s_x0)
            } else {
                None
            }
        } else {
            None
        };
        let truncated_mid_envelope = active_end < step_len
            && envelope.evaluate_gain((active_end as f64) * dt_ms, dur_ms) > 1.0e-4;
        let rel_edge = if truncated_mid_envelope {
            Some(active_end)
        } else if envelope.p3_ms <= 0.0 {
            if ys[count - 1] > 1.0e-6 {
                Some(active_end)
            } else if count >= 2 && ys[count - 2] > 1.0e-6 {
                Some(s_x_last)
            } else {
                None
            }
        } else {
            None
        };

        let eff_start = atk_edge.unwrap_or(if ys[0] > 1.0e-6 { active_start } else { s_x0 });
        let eff_end = rel_edge.unwrap_or(if ys[count - 1] > 1.0e-6 {
            active_end
        } else {
            s_x_last
        });
        let active_span = eff_end.saturating_sub(eff_start);
        let declick_len = ((0.0005 * sr_f).round() as usize)
            .clamp(4, 128)
            .min(active_span / 2);

        if declick_len > 0 {
            let inv_m = 1.0 / (declick_len as f64);
            if let Some(atk_idx) = atk_edge.filter(|&idx| idx + declick_len <= eff_end) {
                for m in 0..declick_len {
                    let w = (0.5 * (1.0 - (PI * ((m as f64) + 0.5) * inv_m).cos())) as f32;
                    out[atk_idx + m] *= w;
                }
            }
            if let Some(rel_idx) = rel_edge.filter(|&idx| idx >= eff_start + declick_len) {
                for m in 0..declick_len {
                    let w = (0.5 * (1.0 - (PI * ((m as f64) + 0.5) * inv_m).cos())) as f32;
                    out[rel_idx - 1 - m] *= w;
                }
            }
        }
    }

    out
}

/// Mixes `note_buf` into `dst_slice` (`[s0..s1]`), applying Correlation-Adaptive Crossfade
/// across the resolved attack ramp `[xf_start..xf_end]` (`[p1 .. p1 + p2]` inside `[0..ovr]`)
/// so coherent/DC waveforms preserve `g1 + g2 = 1` while uncorrelated cross-engine / breath
/// transitions eliminate the `-3 dB` midpoint energy dip without boosting non-crossfade overlays.
#[allow(clippy::too_many_arguments)]
pub fn mix_note_with_adaptive_crossfade(
    dst_slice: &mut [f32],
    note_buf: &[f32],
    exist_ovr_len: usize,
    ovr_ms: f64,
    dur_ms: f64,
    sample_rate: u32,
    envelope: &WavtoolEnvelope,
    mode: CrossfadeMode,
) {
    debug_assert_eq!(dst_slice.len(), note_buf.len());
    let step_len = dst_slice.len();
    if step_len == 0 {
        return;
    }

    let sr_f = sample_rate as f64;
    let ovr_samples = ((ovr_ms * sr_f / 1000.0).round() as isize).max(0) as usize;
    let ovr_bound = ovr_samples.min(exist_ovr_len).min(step_len);
    let (xs, ys, count) = envelope.resolved_points(dur_ms);
    let (xf_start, xf_end, ramp_ms) = if count >= 2 {
        let s_lo = ((xs[0] * sr_f / 1000.0).round() as isize)
            .max(0)
            .min(ovr_bound as isize) as usize;
        let s_hi = ((xs[1] * sr_f / 1000.0).round() as isize)
            .max(s_lo as isize)
            .min(ovr_bound as isize) as usize;
        (s_lo, s_hi, (xs[1] - xs[0]).max(0.0))
    } else {
        (0, 0, 0.0)
    };
    let xfade_len = xf_end.saturating_sub(xf_start);

    let is_true_crossfade = mode != CrossfadeMode::Linear
        && xfade_len >= 16
        && ramp_ms >= 0.25 * ovr_ms
        && count >= 2
        && ys[0] < 0.6 * ys[1].max(1.0e-6);

    if is_true_crossfade {
        let half = xfade_len / 2;
        let mut e_a_first = 0.0_f64;
        let mut e_a_second = 0.0_f64;
        let mut e_b_first = 0.0_f64;
        let mut e_b_second = 0.0_f64;
        let mut w_dot = 0.0_f64;
        let mut w_ea = 0.0_f64;
        let mut w_eb = 0.0_f64;
        let inv_n = 1.0 / (xfade_len as f64);

        for k in 0..xfade_len {
            let idx = xf_start + k;
            let a = dst_slice[idx] as f64;
            let b = note_buf[idx] as f64;
            let a2 = a * a;
            let b2 = b * b;
            if k < half {
                e_a_first += a2;
                e_b_first += b2;
            } else {
                e_a_second += a2;
                e_b_second += b2;
            }

            // Envelope-matched midpoint weighting: `a` already carries `~(1 - alpha)`, `b` carries `~alpha`,
            // so `A = alpha * a` and `B = (1 - alpha) * b` share identical `alpha * (1 - alpha)` envelope weights!
            let alpha = ((k as f64) + 0.5) * inv_n;
            let wa = alpha * a;
            let wb = (1.0 - alpha) * b;
            w_dot += wa * wb;
            w_ea += wa * wa;
            w_eb += wb * wb;
        }

        let e_a = e_a_first + e_a_second;
        let e_b = e_b_first + e_b_second;
        // True fade-out/fade-in ramps have theoretical second/first energy ratio 1/7 (~0.143);
        // requiring <= 0.45 (0.55 on ultra-short <128-sample windows) passes genuine crossfades
        // while rejecting sustaining additive overlays (`ratio ~ 1.0`) or mismatched short `p2` ramps.
        let max_decay_ratio = if xfade_len < 128 { 0.55 } else { 0.45 };
        let has_opposing_fades =
            e_a_second <= max_decay_ratio * e_a_first && e_b_first <= max_decay_ratio * e_b_second;

        if has_opposing_fades && e_a > 1.0e-10 && e_b > 1.0e-10 {
            let r_a = (e_a * inv_n).sqrt();
            let r_b = (e_b * inv_n).sqrt();
            let balance = (2.0 * r_a * r_b) / (r_a * r_a + r_b * r_b);

            let rho_plus = match mode {
                CrossfadeMode::EqualPower => 0.0,
                CrossfadeMode::Adaptive => {
                    let denom = (w_ea * w_eb).sqrt();
                    if denom <= 1.0e-14 {
                        1.0
                    } else {
                        (w_dot / denom).clamp(0.0, 1.0)
                    }
                }
                CrossfadeMode::Linear => 1.0,
            };

            let uncorr_strength = (balance * (1.0 - rho_plus)).clamp(0.0, 1.0);
            if uncorr_strength > 1.0e-4 {
                for i in 0..xf_start {
                    dst_slice[i] += note_buf[i];
                }
                for k in 0..xfade_len {
                    let idx = xf_start + k;
                    let alpha = (k as f64) * inv_n;
                    let denom = (1.0 - 2.0 * alpha * (1.0 - alpha) * uncorr_strength).max(0.5);
                    let comp = (1.0 / denom.sqrt()) as f32;
                    dst_slice[idx] = (dst_slice[idx] + note_buf[idx]) * comp;
                }
                for i in xf_end..step_len {
                    dst_slice[i] += note_buf[i];
                }
                return;
            }
        }
    }

    for i in 0..step_len {
        dst_slice[i] += note_buf[i];
    }
}

/// Executes a single UTAU / OpenUtau wavtool step completely standalone in-process (`< 1 ms`),
/// requiring no running `hifiserver` or ONNX models.
///
/// Tracks exact `f64` sub-sample millisecond cursors and 32-bit float overlap tails in a per-UID
/// `0700` OS temp directory (validated against `<output_file>` `(mtime_ns, size)` + optional `batch_id`)
/// so multi-note phrases have $O(N)$ total I/O, zero cumulative rounding drift, and zero sidecar
/// files inside the output folder.
pub fn execute_standalone_wavtool_step(
    output_file: &Path,
    input_file: &str,
    stp_ms: f64,
    dur_ms: f64,
    envelope: &WavtoolEnvelope,
    sample_rate_override: Option<u32>,
    batch_id: Option<u64>,
) -> Result<(), String> {
    execute_standalone_wavtool_step_ext(
        output_file,
        input_file,
        stp_ms,
        dur_ms,
        envelope,
        sample_rate_override,
        batch_id,
        None,
        false,
    )
}

/// Extended standalone wavtool execution supporting `expected_steps` and `--commit` batch lifecycle
/// tracking (handles classic `utau.exe` reusing an undeleted `temp.wav` across renders).
#[allow(clippy::too_many_arguments)]
pub fn execute_standalone_wavtool_step_ext(
    output_file: &Path,
    input_file: &str,
    stp_ms: f64,
    dur_ms: f64,
    envelope: &WavtoolEnvelope,
    sample_rate_override: Option<u32>,
    batch_id: Option<u64>,
    expected_steps: Option<usize>,
    commit: bool,
) -> Result<(), String> {
    let config = StandaloneWavtoolConfig::from_env();
    execute_standalone_wavtool_step_with_config(
        output_file,
        input_file,
        stp_ms,
        dur_ms,
        envelope,
        sample_rate_override,
        batch_id,
        expected_steps,
        commit,
        &config,
    )
}

/// Executes a standalone wavtool step with an explicit [`StandaloneWavtoolConfig`].
#[allow(clippy::too_many_arguments)]
pub fn execute_standalone_wavtool_step_with_config(
    output_file: &Path,
    input_file: &str,
    stp_ms: f64,
    dur_ms: f64,
    envelope: &WavtoolEnvelope,
    sample_rate_override: Option<u32>,
    batch_id: Option<u64>,
    expected_steps: Option<usize>,
    commit: bool,
    config: &StandaloneWavtoolConfig,
) -> Result<(), String> {
    execute_standalone_wavtool_step_with_cursor_dir_and_config(
        output_file,
        input_file,
        stp_ms,
        dur_ms,
        envelope,
        sample_rate_override,
        batch_id,
        expected_steps,
        commit,
        &standalone_cursor_dir(),
        config,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn execute_standalone_wavtool_step_with_cursor_dir(
    output_file: &Path,
    input_file: &str,
    stp_ms: f64,
    dur_ms: f64,
    envelope: &WavtoolEnvelope,
    sample_rate_override: Option<u32>,
    batch_id: Option<u64>,
    expected_steps: Option<usize>,
    commit: bool,
    cursor_dir: &Path,
) -> Result<(), String> {
    execute_standalone_wavtool_step_with_cursor_dir_and_config(
        output_file,
        input_file,
        stp_ms,
        dur_ms,
        envelope,
        sample_rate_override,
        batch_id,
        expected_steps,
        commit,
        cursor_dir,
        &StandaloneWavtoolConfig::default(),
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_standalone_wavtool_step_with_cursor_dir_and_config(
    output_file: &Path,
    input_file: &str,
    stp_ms: f64,
    dur_ms: f64,
    envelope: &WavtoolEnvelope,
    sample_rate_override: Option<u32>,
    batch_id: Option<u64>,
    expected_steps: Option<usize>,
    commit: bool,
    cursor_dir: &Path,
    config: &StandaloneWavtoolConfig,
) -> Result<(), String> {
    let out_raw = output_file.to_string_lossy();
    let out_trimmed = out_raw.trim();
    if out_trimmed.is_empty() {
        return Err("Empty wavtool output_file path".to_string());
    }
    if !stp_ms.is_finite() || !dur_ms.is_finite() {
        return Err("stp_ms and dur_ms must be finite numbers".to_string());
    }
    if !(0.0..=MAX_STANDALONE_STEP_DUR_MS).contains(&dur_ms) {
        return Err(format!(
            "dur_ms out of bounds [0, {MAX_STANDALONE_STEP_DUR_MS}]: {dur_ms}"
        ));
    }
    if !(MIN_STANDALONE_STP_MS..=MAX_STANDALONE_STEP_DUR_MS).contains(&stp_ms) {
        return Err(format!(
            "stp_ms out of bounds [{MIN_STANDALONE_STP_MS}, {MAX_STANDALONE_STEP_DUR_MS}]: {stp_ms}"
        ));
    }

    if is_null_device(output_file) {
        return Ok(());
    }

    let is_wav = output_file
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("wav"));
    if !is_wav {
        return Err(format!(
            "Wavtool output_file must have a .wav extension or be a null device, got '{out_trimmed}'"
        ));
    }

    if let Some(sr) = sample_rate_override {
        if !(8_000..=192_000).contains(&sr) {
            return Err(format!("Invalid target sample_rate {sr}"));
        }
    }

    ensure_secure_cursor_dir(cursor_dir)?;
    let (cursor_path, lock_path, key_hashes) = standalone_cursor_paths_in(cursor_dir, output_file);
    let _output_lock = acquire_cursor_output_lock(&lock_path)?;

    let saved_cursor = load_standalone_cursor(&cursor_path, key_hashes);
    let pre_sig = stat_sig(output_file);

    enum ExistingState {
        FirstStep,
        CanonicalSeek {
            hdr: CanonicalWavHeader,
            matched_cursor: Option<StandaloneCursorRecord>,
            cursor_ms: f64,
            prev_steps: u32,
        },
        ForeignFallback {
            samples: Vec<f32>,
            sample_rate: u32,
            cursor_ms: f64,
            prev_steps: u32,
        },
    }

    let existing_state = if !output_file.is_file() {
        maybe_prune_stale_cursors(cursor_dir, key_hashes.0, &lock_path);
        ExistingState::FirstStep
    } else if let Some(cur_bid) = batch_id {
        if let Some(saved) = saved_cursor
            .filter(|s| s.batch_id == Some(cur_bid) && !s.committed && pre_sig == Some(s.sig))
        {
            let desired_sr = sample_rate_override.unwrap_or(saved.sample_rate);
            if let Some(hdr) = inspect_canonical_wav_header(output_file).filter(|h| {
                h.sample_rate == desired_sr
                    && h.format == config.output_format
                    && h.total_samples == saved.total_samples
            }) {
                let cursor_ms = saved.cursor_ms;
                let prev_steps = saved.steps_done;
                ExistingState::CanonicalSeek {
                    hdr,
                    matched_cursor: Some(saved),
                    cursor_ms,
                    prev_steps,
                }
            } else {
                let existing = match sample_rate_override {
                    Some(sr) => read_wav_with_target_rate(output_file, Some(sr)),
                    None => read_wav_raw(output_file),
                }
                .map_err(|e| {
                    format!(
                        "Failed to read existing wavtool output '{}': {e}",
                        output_file.display()
                    )
                })?;
                ExistingState::ForeignFallback {
                    sample_rate: existing.sample_rate,
                    samples: existing.samples,
                    cursor_ms: saved.cursor_ms,
                    prev_steps: saved.steps_done,
                }
            }
        } else {
            maybe_prune_stale_cursors(cursor_dir, key_hashes.0, &lock_path);
            ExistingState::FirstStep
        }
    } else {
        let matched =
            saved_cursor.filter(|s| s.batch_id.is_none() && !s.committed && pre_sig == Some(s.sig));
        if let Some(hdr) = inspect_canonical_wav_header(output_file).filter(|h| {
            h.format == config.output_format
                && sample_rate_override.is_none_or(|sr| h.sample_rate == sr)
                && matched
                    .as_ref()
                    .is_none_or(|m| m.total_samples == h.total_samples)
        }) {
            let (cursor_ms, prev_steps) = match matched {
                Some(ref m) => (m.cursor_ms, m.steps_done),
                None => (
                    (hdr.total_samples as f64) * 1000.0 / (hdr.sample_rate as f64),
                    1,
                ),
            };
            ExistingState::CanonicalSeek {
                hdr,
                matched_cursor: matched,
                cursor_ms,
                prev_steps,
            }
        } else {
            let existing = match sample_rate_override {
                Some(sr) => read_wav_with_target_rate(output_file, Some(sr)),
                None => read_wav_raw(output_file),
            }
            .map_err(|e| {
                format!(
                    "Failed to read existing wavtool output '{}': {e}",
                    output_file.display()
                )
            })?;
            let sr = existing.sample_rate;
            let (cursor_ms, prev_steps) = match matched {
                Some(m) => (m.cursor_ms, m.steps_done),
                None => ((existing.samples.len() as f64) * 1000.0 / (sr as f64), 1),
            };
            ExistingState::ForeignFallback {
                samples: existing.samples,
                sample_rate: sr,
                cursor_ms,
                prev_steps,
            }
        }
    };

    let is_first_step = matches!(existing_state, ExistingState::FirstStep);
    let (mut target_sr, cursor_ms, prev_steps) = match &existing_state {
        ExistingState::FirstStep => (
            sample_rate_override.unwrap_or(DEFAULT_SAMPLE_RATE),
            0.0_f64,
            0u32,
        ),
        ExistingState::CanonicalSeek {
            hdr,
            cursor_ms,
            prev_steps,
            ..
        } => (hdr.sample_rate, *cursor_ms, *prev_steps),
        ExistingState::ForeignFallback {
            sample_rate,
            cursor_ms,
            prev_steps,
            ..
        } => (*sample_rate, *cursor_ms, *prev_steps),
    };

    let trimmed_in = input_file.trim().trim_matches('"');
    let in_path = Path::new(trimmed_in);
    let mut preloaded_input: Option<AudioBuffer> = None;

    if is_first_step
        && sample_rate_override.is_none()
        && !trimmed_in.is_empty()
        && !is_null_device(in_path)
        && !fs::metadata(in_path).is_ok_and(|m| m.len() == 0)
    {
        if let Ok(raw_in) = read_wav_raw(in_path) {
            if (8_000..=192_000).contains(&raw_in.sample_rate) {
                target_sr = raw_in.sample_rate;
                preloaded_input = Some(raw_in);
            }
        }
    }

    let sr_f = target_sr as f64;
    let ovr_ms = if envelope.ovr_ms.is_finite() {
        envelope.ovr_ms
    } else {
        0.0
    };
    let start_ms = if is_first_step {
        0.0
    } else {
        (cursor_ms - ovr_ms).max(0.0)
    };
    let end_ms = start_ms + dur_ms;
    if end_ms > MAX_STANDALONE_TOTAL_DUR_MS {
        return Err(format!(
            "Total wavtool output duration {:.1} ms exceeds safety limit ({:.1} ms)",
            end_ms, MAX_STANDALONE_TOTAL_DUR_MS
        ));
    }

    let s0 = ((start_ms * sr_f / 1000.0).round() as isize).max(0) as usize;
    let s1_raw = ((end_ms * sr_f / 1000.0).round() as isize).max(0) as usize;
    let s1 = s1_raw.max(s0);
    let step_len = s1 - s0;

    // Decode incoming note WAV (if non-empty and `s1 > s0`).
    let loaded_in_buf: Option<AudioBuffer> = if !trimmed_in.is_empty()
        && !is_null_device(in_path)
        && step_len > 0
    {
        let is_zero_byte = fs::metadata(in_path).is_ok_and(|m| m.len() == 0);
        if is_zero_byte {
            eprintln!(
                "[Wavtool] Warning: input WAV '{}' is empty (0 bytes); inserting {:.1}ms silence.",
                in_path.display(),
                dur_ms
            );
            None
        } else {
            let input_res = match preloaded_input {
                Some(buf) => Ok(buf),
                None => read_wav_with_target_rate(in_path, Some(target_sr)),
            };
            match input_res {
                Ok(buf) => Some(buf),
                Err(AudioError::FileNotFound(_)) => {
                    eprintln!(
                        "[Wavtool] Warning: input WAV '{}' not found; inserting {:.1}ms silence.",
                        in_path.display(),
                        dur_ms
                    );
                    None
                }
                Err(err) if batch_id.is_some() => {
                    eprintln!(
                            "[Wavtool] Warning: input WAV '{}' unreadable in batch ({err}); inserting {:.1}ms silence.",
                            in_path.display(),
                            dur_ms
                        );
                    None
                }
                Err(err) => {
                    return Err(format!(
                        "Failed to read wavtool input WAV '{}': {err}",
                        in_path.display()
                    ));
                }
            }
        }
    } else {
        None
    };

    let steps_done = prev_steps.saturating_add(1);
    let is_committed = commit || expected_steps.is_some_and(|exp| (steps_done as usize) >= exp);
    let dither_seed =
        key_hashes.0 ^ ((s0 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ (steps_done as u64);

    cleanup_legacy_whd_dat_files(output_file);

    let (final_total_samples, next_tail_f32) = match existing_state {
        ExistingState::FirstStep => {
            let mut work_buf = vec![0.0_f32; s1];
            if let Some(ref in_buf) = loaded_in_buf {
                let stp_samples = (stp_ms * sr_f / 1000.0).round() as isize;
                let note_buf = render_note_with_segmented_envelope(
                    &in_buf.samples,
                    stp_samples,
                    step_len,
                    dur_ms,
                    target_sr,
                    envelope,
                    config.edge_declick,
                );
                work_buf[s0..s1].copy_from_slice(&note_buf);
            }
            write_canonical_wav_full(output_file, &work_buf, target_sr, config, dither_seed)?;
            let tail = if is_committed {
                Vec::new()
            } else {
                let keep = work_buf.len().min(MAX_TAIL_CACHE_SAMPLES);
                work_buf[work_buf.len() - keep..].to_vec()
            };
            (s1, tail)
        }
        ExistingState::ForeignFallback { mut samples, .. } => {
            let old_len = samples.len();
            let new_total = old_len.max(s1);
            if samples.len() < new_total {
                samples.resize(new_total, 0.0);
            }
            let exist_ovr_len = old_len.saturating_sub(s0).min(step_len);
            if let Some(ref in_buf) = loaded_in_buf {
                let stp_samples = (stp_ms * sr_f / 1000.0).round() as isize;
                let lag = if config.phase_lock && exist_ovr_len > 0 {
                    compute_voicing_gated_phase_lag(
                        &samples[s0..s0 + exist_ovr_len],
                        &in_buf.samples,
                        stp_samples,
                        ovr_ms,
                        target_sr,
                    )
                } else {
                    0
                };
                let note_buf = render_note_with_segmented_envelope(
                    &in_buf.samples,
                    stp_samples + lag,
                    step_len,
                    dur_ms,
                    target_sr,
                    envelope,
                    config.edge_declick,
                );
                mix_note_with_adaptive_crossfade(
                    &mut samples[s0..s1],
                    &note_buf,
                    exist_ovr_len,
                    ovr_ms,
                    dur_ms,
                    target_sr,
                    envelope,
                    config.crossfade_mode,
                );
            }
            write_canonical_wav_full(output_file, &samples, target_sr, config, dither_seed)?;
            let tail = if is_committed {
                Vec::new()
            } else {
                let keep = samples.len().min(MAX_TAIL_CACHE_SAMPLES);
                samples[samples.len() - keep..].to_vec()
            };
            (new_total, tail)
        }
        ExistingState::CanonicalSeek {
            hdr,
            matched_cursor,
            ..
        } => {
            let old_len = hdr.total_samples;
            let write_start = s0.min(old_len);
            let new_total = old_len.max(s1);
            let work_len = new_total - write_start;
            let mut work_buf = vec![0.0_f32; work_len];
            let prior_tail: &[f32] = matched_cursor
                .as_ref()
                .map_or(&[], |c| c.tail_f32.as_slice());
            let prior_tail_start = old_len.saturating_sub(prior_tail.len());

            let safe_dest = to_os_long_path(output_file);
            let next_tail = {
                let mut file = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(&safe_dest)
                    .map_err(|e| {
                        format!(
                            "Failed to open wavtool output '{}' for incremental seek: {e}",
                            output_file.display()
                        )
                    })?;

                // Populate `[write_start .. old_len]` from `MWCURS03` 32-bit float tail cache (and seek-read
                // any prefix `[write_start .. prior_tail_start]` only if `ovr` exceeded 65,536 samples or no cursor).
                if write_start < old_len {
                    let disk_end = prior_tail_start.min(old_len);
                    if write_start < disk_end {
                        let disk_cnt = disk_end - write_start;
                        read_canonical_wav_slice(
                            &mut file,
                            hdr.format,
                            write_start,
                            disk_cnt,
                            &mut work_buf[..disk_cnt],
                        )?;
                    }
                    let cache_from = write_start.max(prior_tail_start);
                    if cache_from < old_len {
                        let wb_off = cache_from - write_start;
                        let pt_off = cache_from - prior_tail_start;
                        let cnt = old_len - cache_from;
                        work_buf[wb_off..wb_off + cnt]
                            .copy_from_slice(&prior_tail[pt_off..pt_off + cnt]);
                    }
                }

                let dst_off = s0 - write_start;
                let exist_ovr_len = old_len.saturating_sub(s0).min(step_len);
                if let Some(ref in_buf) = loaded_in_buf {
                    let stp_samples = (stp_ms * sr_f / 1000.0).round() as isize;
                    let lag = if config.phase_lock && exist_ovr_len > 0 {
                        compute_voicing_gated_phase_lag(
                            &work_buf[dst_off..dst_off + exist_ovr_len],
                            &in_buf.samples,
                            stp_samples,
                            ovr_ms,
                            target_sr,
                        )
                    } else {
                        0
                    };
                    let note_buf = render_note_with_segmented_envelope(
                        &in_buf.samples,
                        stp_samples + lag,
                        step_len,
                        dur_ms,
                        target_sr,
                        envelope,
                        config.edge_declick,
                    );
                    mix_note_with_adaptive_crossfade(
                        &mut work_buf[dst_off..dst_off + step_len],
                        &note_buf,
                        exist_ovr_len,
                        ovr_ms,
                        dur_ms,
                        target_sr,
                        envelope,
                        config.crossfade_mode,
                    );
                }

                // Build next step's unquantized `f32` tail cache BEFORE soft-clipping/quantizing to disk.
                let computed_tail = if is_committed {
                    Vec::new()
                } else {
                    let keep = new_total.min(MAX_TAIL_CACHE_SAMPLES);
                    let new_tail_start = new_total - keep;
                    let mut t = Vec::with_capacity(keep);
                    if new_tail_start >= write_start {
                        let off = new_tail_start - write_start;
                        t.extend_from_slice(&work_buf[off..off + keep]);
                    } else {
                        if new_tail_start < prior_tail_start {
                            let disk_end = prior_tail_start.min(write_start);
                            let disk_cnt = disk_end - new_tail_start;
                            let mut prefix = vec![0.0_f32; disk_cnt];
                            read_canonical_wav_slice(
                                &mut file,
                                hdr.format,
                                new_tail_start,
                                disk_cnt,
                                &mut prefix,
                            )?;
                            t.extend_from_slice(&prefix);
                        }
                        let cache_from = new_tail_start.max(prior_tail_start);
                        if cache_from < write_start {
                            let pt_lo = cache_from - prior_tail_start;
                            let pt_hi = write_start - prior_tail_start;
                            t.extend_from_slice(&prior_tail[pt_lo..pt_hi]);
                        }
                        t.extend_from_slice(&work_buf);
                    }
                    debug_assert_eq!(t.len(), keep);
                    t
                };

                // Crash-ordered in-place seek write: write `[write_start..s1]` payload FIRST, flush, then patch 44-byte RIFF header.
                let patch_samples_end = (s1 - write_start).min(work_buf.len());
                let (new_hdr, new_data_bytes) =
                    build_canonical_wav_header(new_total, target_sr, config.output_format)?;
                let bps = config.output_format.bytes_per_sample() as u64;
                if patch_samples_end > 0 {
                    let encoded_patch = encode_delivery_samples(
                        &work_buf[..patch_samples_end],
                        config,
                        dither_seed,
                    );
                    let seek_pos = (CANONICAL_WAV_HEADER_LEN as u64) + (write_start as u64) * bps;
                    file.seek(SeekFrom::Start(seek_pos))
                        .map_err(|e| format!("Failed to seek wavtool output: {e}"))?;
                    file.write_all(&encoded_patch)
                        .map_err(|e| format!("Failed to write wavtool patch: {e}"))?;
                }
                let pad = new_data_bytes & 1;
                let exact_file_len = (CANONICAL_WAV_HEADER_LEN as u64) + new_data_bytes + pad;
                if pad == 1 && s1 >= old_len {
                    let pad_pos = (CANONICAL_WAV_HEADER_LEN as u64) + new_data_bytes;
                    file.seek(SeekFrom::Start(pad_pos))
                        .map_err(|e| format!("Failed to seek RIFF pad: {e}"))?;
                    file.write_all(&[0u8])
                        .map_err(|e| format!("Failed to write RIFF pad: {e}"))?;
                }
                if new_total != old_len {
                    file.set_len(exact_file_len)
                        .map_err(|e| format!("Failed to resize wavtool output: {e}"))?;
                    file.flush()
                        .map_err(|e| format!("Failed to flush wavtool payload: {e}"))?;
                    file.seek(SeekFrom::Start(0))
                        .map_err(|e| format!("Failed to seek WAV header: {e}"))?;
                    file.write_all(&new_hdr)
                        .map_err(|e| format!("Failed to update WAV header: {e}"))?;
                }
                file.flush()
                    .map_err(|e| format!("Failed to flush wavtool output: {e}"))?;
                // `file` is dropped at the end of this block BEFORE `stat_sig(output_file)` runs,
                // guaranteeing Windows NTFS / POSIX `mtime_ns` is finalized before saving `.cur`.
                computed_tail
            };
            (new_total, next_tail)
        }
    };

    if let Some(post_sig) = stat_sig(output_file) {
        let _ = save_standalone_cursor(
            cursor_dir,
            &cursor_path,
            key_hashes,
            &StandaloneCursorRecord {
                sig: post_sig,
                batch_id,
                steps_done,
                committed: is_committed,
                format: config.output_format,
                sample_rate: target_sr,
                total_samples: final_total_samples,
                cursor_ms: end_ms,
                tail_f32: next_tail_f32,
            },
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::write_wav;
    use approx::assert_abs_diff_eq;

    #[test]
    fn duration_parsing_handles_ticks_tempo_corr_and_direct_ms() {
        // 480 ticks @ 120 BPM = 500 ms
        assert_abs_diff_eq!(
            parse_wavtool_duration_ms("480@120").unwrap(),
            500.0,
            epsilon = 1e-9
        );
        assert_abs_diff_eq!(
            parse_wavtool_duration_ms("480@!120+25.5").unwrap(),
            525.5,
            epsilon = 1e-9
        );
        assert_abs_diff_eq!(
            parse_wavtool_duration_ms("480@120-15.25").unwrap(),
            484.75,
            epsilon = 1e-9
        );
        assert_abs_diff_eq!(
            parse_wavtool_duration_ms("240@120+1.5e-2").unwrap(),
            250.015,
            epsilon = 1e-9
        );
        assert_abs_diff_eq!(
            parse_wavtool_duration_ms("350.5").unwrap(),
            350.5,
            epsilon = 1e-9
        );
        assert_abs_diff_eq!(parse_wavtool_duration_ms("0").unwrap(), 0.0, epsilon = 1e-9);

        assert!(parse_wavtool_duration_ms("").is_err());
        assert!(parse_wavtool_duration_ms("NaN").is_err());
        assert!(parse_wavtool_duration_ms("480@inf").is_err());
    }

    #[test]
    fn envelope_parses_zero_two_seven_and_eleven_tokens() {
        let e0 = WavtoolEnvelope::parse(&[]).unwrap();
        assert_abs_diff_eq!(e0.evaluate_gain(120.0, 400.0), 1.0, epsilon = 1e-9);

        // 2-token UTAU rest shorthand (`0 10` / `0 0`) MUST silence `R.wav` (`v1..v4 = 0.0`)
        let e2 = WavtoolEnvelope::parse(&["0".into(), "10".into()]).unwrap();
        assert_abs_diff_eq!(e2.p2_ms, 10.0, epsilon = 1e-9);
        assert_abs_diff_eq!(e2.evaluate_gain(50.0, 400.0), 0.0, epsilon = 1e-9);

        let e4: Vec<String> = ["0", "5", "35", "0", "100", "100", "0"]
            .into_iter()
            .map(String::from)
            .collect();
        let env4 = WavtoolEnvelope::parse(&e4).unwrap();
        assert_abs_diff_eq!(env4.evaluate_gain(0.0, 500.0), 0.0, epsilon = 1e-9);
        assert_abs_diff_eq!(env4.evaluate_gain(2.5, 500.0), 0.5, epsilon = 1e-9);
        assert_abs_diff_eq!(env4.evaluate_gain(250.0, 500.0), 1.0, epsilon = 1e-9);
        assert_abs_diff_eq!(env4.evaluate_gain(482.5, 500.0), 0.5, epsilon = 1e-9);
        assert_abs_diff_eq!(env4.evaluate_gain(500.0, 500.0), 0.0, epsilon = 1e-9);

        let e5: Vec<String> = [
            "0", "10", "40", "0", "100", "80", "0", "30", "0", "90", "50",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let env5 = WavtoolEnvelope::parse(&e5).unwrap();
        assert_abs_diff_eq!(env5.ovr_ms, 30.0, epsilon = 1e-9);
        assert_abs_diff_eq!(env5.evaluate_gain(100.0, 500.0), 0.5, epsilon = 1e-9);
        assert_abs_diff_eq!(env5.evaluate_gain(480.0, 500.0), 0.4, epsilon = 1e-9);

        assert!(WavtoolEnvelope::parse(&["0".into(), "5".into(), "10".into()]).is_err());
    }

    #[test]
    fn crossfade_midpoint_unity_and_outer_edge_mel_blend_weights() {
        let e1 = WavtoolEnvelope {
            p1_ms: 0.0,
            p2_ms: 5.0,
            p3_ms: 50.0,
            v1: 0.0,
            v2: 100.0,
            v3: 100.0,
            v4: 0.0,
            ovr_ms: 0.0,
            p4_ms: 0.0,
            p5_v5: None,
        };
        let e2 = WavtoolEnvelope {
            p1_ms: 0.0,
            p2_ms: 50.0,
            p3_ms: 35.0,
            v1: 0.0,
            v2: 100.0,
            v3: 100.0,
            v4: 0.0,
            ovr_ms: 50.0,
            p4_ms: 0.0,
            p5_v5: None,
        };

        // At midpoint of 50 ms overlap: note 1 at 475/500, note 2 at 25/500
        let g1 = e1.evaluate_gain(475.0, 500.0);
        let g2 = e2.evaluate_gain(25.0, 500.0);
        assert_abs_diff_eq!(g1 + g2, 1.0, epsilon = 1e-9);

        // Phrase head attack holds v2=1.0 for Mel blend while sample gain ramps 0 -> 1
        assert_abs_diff_eq!(
            e2.evaluate_mel_blend_weight(0.0, 500.0, true, false),
            1.0,
            epsilon = 1e-9
        );
        // Phrase tail release holds v3=1.0 for Mel blend while sample gain fades 1 -> 0
        assert_abs_diff_eq!(
            e1.evaluate_mel_blend_weight(500.0, 500.0, false, true),
            1.0,
            epsilon = 1e-9
        );
        // Internal boundary follows envelope ramp
        assert_abs_diff_eq!(
            e2.evaluate_mel_blend_weight(25.0, 500.0, false, false),
            0.5,
            epsilon = 1e-9
        );
    }

    #[test]
    fn cli_args_parse_flags_and_positionals() {
        let raw: Vec<String> = [
            "out.wav",
            "in.wav",
            "12.5",
            "480@120-5",
            "0",
            "5",
            "35",
            "0",
            "100",
            "100",
            "0",
            "20",
            "0",
            "100",
            "100",
            "--batch-id",
            "42",
            "--expected-steps=3",
            "--commit",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let parsed = parse_wavtool_cli_args(&raw).unwrap();
        assert_eq!(parsed.output_file, "out.wav");
        assert_eq!(parsed.input_file, "in.wav");
        assert_abs_diff_eq!(parsed.stp_ms, 12.5, epsilon = 1e-9);
        assert_abs_diff_eq!(parsed.dur_ms, 495.0, epsilon = 1e-9);
        assert_eq!(parsed.batch_id, Some(42));
        assert_eq!(parsed.expected_steps, Some(3));
        assert!(parsed.commit);
        assert_abs_diff_eq!(parsed.envelope.ovr_ms, 20.0, epsilon = 1e-9);
    }

    #[test]
    fn non_finite_dur_and_pos_return_zero_without_panic() {
        let env = WavtoolEnvelope::default();
        for bad_dur in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -5.0] {
            assert_eq!(env.evaluate_gain(10.0, bad_dur), 0.0);
            assert_eq!(
                env.evaluate_mel_blend_weight(10.0, bad_dur, true, false),
                0.0
            );
        }
        for bad_pos in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, 600.0] {
            assert_eq!(env.evaluate_gain(bad_pos, 500.0), 0.0);
            assert_eq!(
                env.evaluate_mel_blend_weight(bad_pos, 500.0, false, true),
                0.0
            );
        }
    }

    #[test]
    fn standalone_wavtool_eliminates_subsample_drift_and_leaves_zero_output_sidecars() {
        let dir = tempfile::tempdir().unwrap();
        let out_dir = dir.path().join("render");
        let cur_dir = dir.path().join("cursors");
        fs::create_dir_all(&out_dir).unwrap();

        let src_wav = dir.path().join("const.wav");
        // Constant 0.5 amplitude DC signal for 1 second @ 44100 Hz
        let dc = AudioBuffer::new(vec![0.5_f32; 44_100], 44_100, 1);
        write_wav(&src_wav, &dc).unwrap();

        let out_wav = out_dir.join("phrase.wav");
        // Choose fractional millisecond duration (137.33 ms = 6056.253 samples @ 44.1 kHz)
        // with 23.17 ms overlap across 20 notes so naive sample-length cursor rounding would drift
        // by multiple samples, whereas exact f64 cursor tracking stays sample-exact!
        let dur_ms = 137.33_f64;
        let ovr_ms = 23.17_f64;
        let steps = 20usize;

        for idx in 0..steps {
            let env = if idx == 0 {
                WavtoolEnvelope {
                    p1_ms: 0.0,
                    p2_ms: 0.0,
                    p3_ms: ovr_ms,
                    v1: 100.0,
                    v2: 100.0,
                    v3: 100.0,
                    v4: 0.0,
                    ovr_ms: 0.0,
                    p4_ms: 0.0,
                    p5_v5: None,
                }
            } else if idx + 1 == steps {
                WavtoolEnvelope {
                    p1_ms: 0.0,
                    p2_ms: ovr_ms,
                    p3_ms: 0.0,
                    v1: 0.0,
                    v2: 100.0,
                    v3: 100.0,
                    v4: 100.0,
                    ovr_ms,
                    p4_ms: 0.0,
                    p5_v5: None,
                }
            } else {
                WavtoolEnvelope {
                    p1_ms: 0.0,
                    p2_ms: ovr_ms,
                    p3_ms: ovr_ms,
                    v1: 0.0,
                    v2: 100.0,
                    v3: 100.0,
                    v4: 0.0,
                    ovr_ms,
                    p4_ms: 0.0,
                    p5_v5: None,
                }
            };
            execute_standalone_wavtool_step_with_cursor_dir(
                &out_wav,
                &src_wav.to_string_lossy(),
                0.0,
                dur_ms,
                &env,
                None,
                Some(9001),
                Some(steps),
                false,
                &cur_dir,
            )
            .unwrap();
        }

        // Exact analytical total duration: dur_ms + (steps - 1) * (dur_ms - ovr_ms)
        let expected_total_ms = dur_ms + ((steps - 1) as f64) * (dur_ms - ovr_ms);
        let expected_samples = (expected_total_ms * 44_100.0 / 1000.0).round() as usize;

        let rendered = read_wav_raw(&out_wav).unwrap();
        assert_eq!(rendered.sample_rate, 44_100);
        assert_eq!(rendered.samples.len(), expected_samples);

        // Partition-of-unity crossfade on constant 0.5 DC should hold ~0.5 throughout interior
        for &s in &rendered.samples[100..(expected_samples - 100)] {
            assert!(
                (s - 0.5).abs() < 2e-3,
                "crossfade ripple detected in standalone wavtool: sample={s}"
            );
        }

        // Output folder must contain ONLY `phrase.wav` (zero extra sidecars in user directory)
        let files: Vec<String> = fs::read_dir(&out_dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(files, vec!["phrase.wav".to_string()]);
    }

    #[test]
    fn standalone_wavtool_handles_missing_wav_negative_stp_negative_ovr_and_batch_reset() {
        let dir = tempfile::tempdir().unwrap();
        let cur_dir = dir.path().join("cursors");
        let src_wav = dir.path().join("tone.wav");
        let pulse = AudioBuffer::new(vec![0.4_f32; 4410], 44_100, 1); // 100 ms
        write_wav(&src_wav, &pulse).unwrap();

        let out_wav = dir.path().join("out.wav");
        let flat_env = WavtoolEnvelope::default();

        // Pre-populate `out.wav` with an unrelated 1-second foreign WAV (no `.cur` file!)
        // simulating classic `utau.exe` reusing an undeleted `temp.wav`: Step 1 of batch 100 MUST reset it!
        write_wav(
            &out_wav,
            &AudioBuffer::new(vec![0.9_f32; 44_100], 44_100, 1),
        )
        .unwrap();

        // Step 1 (batch 100): negative stp (-10 ms = 441 samples pre-delay) over 100 ms
        execute_standalone_wavtool_step_with_cursor_dir(
            &out_wav,
            &src_wav.to_string_lossy(),
            -10.0,
            100.0,
            &flat_env,
            None,
            Some(100),
            Some(2),
            false,
            &cur_dir,
        )
        .unwrap();

        // Step 2 (batch 100): missing input WAV with negative ovr (-20 ms gap) + 50 ms silence
        let gap_env = WavtoolEnvelope {
            ovr_ms: -20.0,
            ..WavtoolEnvelope::default()
        };
        execute_standalone_wavtool_step_with_cursor_dir(
            &out_wav,
            &dir.path().join("missing_oto_note.wav").to_string_lossy(),
            0.0,
            50.0,
            &gap_env,
            None,
            Some(100),
            Some(2),
            false,
            &cur_dir,
        )
        .unwrap();

        let after_b100 = read_wav_raw(&out_wav).unwrap();
        // Total = 100 ms - (-20 ms) + 50 ms = 170 ms = 7497 samples
        assert_eq!(after_b100.samples.len(), 7497);
        // First ~440 samples must be 0.0 due to -10 ms stp pre-delay
        assert!(after_b100.samples[..435].iter().all(|&v| v == 0.0));
        // Samples inside [445..4400] must be ~0.4
        assert!((after_b100.samples[1000] - 0.4).abs() < 1e-3);
        // Gap + missing note tail [4415..] must be 0.0
        assert!(after_b100.samples[4415..].iter().all(|&v| v == 0.0));

        // Re-running the EXACT SAME batch_id (100) after it committed (step 2/2) without deleting `out.wav`
        // must ALSO auto-reset on Step 1 instead of appending onto the tail!
        execute_standalone_wavtool_step_with_cursor_dir(
            &out_wav,
            &src_wav.to_string_lossy(),
            0.0,
            100.0,
            &flat_env,
            None,
            Some(100),
            Some(2),
            false,
            &cur_dir,
        )
        .unwrap();
        assert_eq!(read_wav_raw(&out_wav).unwrap().samples.len(), 4410);

        // Starting a NEW batch_id (200) with a 48 kHz input WAV and no `%samples%` override
        // must auto-reset AND inherit 48 kHz!
        let src_48k = dir.path().join("tone48k.wav");
        write_wav(&src_48k, &AudioBuffer::new(vec![0.3_f32; 4800], 48_000, 1)).unwrap();
        execute_standalone_wavtool_step_with_cursor_dir(
            &out_wav,
            &src_48k.to_string_lossy(),
            0.0,
            100.0,
            &flat_env,
            None,
            Some(200),
            Some(1),
            false,
            &cur_dir,
        )
        .unwrap();
        let after_b200 = read_wav_raw(&out_wav).unwrap();
        assert_eq!(after_b200.sample_rate, 48_000);
        assert_eq!(after_b200.samples.len(), 4800);
    }

    #[test]
    fn audio_reader_supports_float64_and_sanitizes_non_finite_samples_before_resample() {
        let dir = tempfile::tempdir().unwrap();
        let f32_nan_path = dir.path().join("nan48k.wav");
        {
            let spec = hound::WavSpec {
                channels: 1,
                sample_rate: 48_000,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            };
            let mut writer = hound::WavWriter::create(&f32_nan_path, spec).unwrap();
            for i in 0..480 {
                let s = if i == 120 {
                    f32::NAN
                } else if i == 240 {
                    f32::INFINITY
                } else {
                    0.25_f32
                };
                writer.write_sample(s).unwrap();
            }
            writer.finalize().unwrap();
        }
        let resampled = read_wav_with_target_rate(&f32_nan_path, Some(44_100)).unwrap();
        assert_eq!(resampled.sample_rate, 44_100);
        assert!(
            resampled.samples.iter().all(|v| v.is_finite()),
            "NaN/Inf in 3rd-party float WAV must never poison resampled FIR output"
        );

        // Manually construct a minimal IEEE Float64 (64-bit float, format tag 3) WAV file
        let f64_path = dir.path().join("float64.wav");
        {
            let samples_f64 = [0.25_f64, -0.5_f64, f64::NAN, 1e250_f64];
            let data_bytes = (samples_f64.len() * 8) as u32;
            let mut wav = Vec::with_capacity(44 + data_bytes as usize);
            wav.extend_from_slice(b"RIFF");
            wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
            wav.extend_from_slice(b"WAVEfmt ");
            wav.extend_from_slice(&16u32.to_le_bytes());
            wav.extend_from_slice(&3u16.to_le_bytes()); // IEEE Float
            wav.extend_from_slice(&1u16.to_le_bytes()); // 1 channel
            wav.extend_from_slice(&44_100u32.to_le_bytes());
            wav.extend_from_slice(&(44_100u32 * 8).to_le_bytes());
            wav.extend_from_slice(&8u16.to_le_bytes()); // block align
            wav.extend_from_slice(&64u16.to_le_bytes()); // 64 bits
            wav.extend_from_slice(b"data");
            wav.extend_from_slice(&data_bytes.to_le_bytes());
            for v in samples_f64 {
                wav.extend_from_slice(&v.to_le_bytes());
            }
            fs::write(&f64_path, wav).unwrap();
        }
        let f64_buf = read_wav_raw(&f64_path).unwrap();
        assert_eq!(f64_buf.samples.len(), 4);
        assert_abs_diff_eq!(f64_buf.samples[0], 0.25_f32, epsilon = 1e-6);
        assert_abs_diff_eq!(f64_buf.samples[1], -0.5_f32, epsilon = 1e-6);
        assert_eq!(f64_buf.samples[2], 0.0_f32);
        assert_eq!(f64_buf.samples[3], 0.0_f32);
    }

    #[test]
    fn p01_voicing_gated_phase_lock_eliminates_antiphase_cancellation_without_shifting_timeline_or_consonants(
    ) {
        let dir = tempfile::tempdir().unwrap();
        let cur_dir = dir.path().join("cursors");
        let sr = 44_100u32;
        let n_samples = 13_230usize; // 300 ms
                                     // 200 Hz * 0.170 s (start of Note 2) = 34.000 exact integer cycles -> Note 1 is at 0° at s0=7497,
                                     // while Note 2 (`-sin`) starts at 180° exact anti-phase!
        let f0 = 200.0_f64;

        // Note 1: 220 Hz vowel; Note 2: exact 180-degree inverted anti-phase 220 Hz vowel!
        let note1: Vec<f32> = (0..n_samples)
            .map(|i| 0.5 * (2.0 * PI * f0 * (i as f64) / (sr as f64)).sin() as f32)
            .collect();
        let note2_antiphase: Vec<f32> = (0..n_samples)
            .map(|i| -0.5 * (2.0 * PI * f0 * (i as f64) / (sr as f64)).sin() as f32)
            .collect();

        let w1 = dir.path().join("v1.wav");
        let w2 = dir.path().join("v2_inv.wav");
        write_wav(&w1, &AudioBuffer::new(note1, sr, 1)).unwrap();
        write_wav(&w2, &AudioBuffer::new(note2_antiphase, sr, 1)).unwrap();

        let e1 = WavtoolEnvelope {
            p1_ms: 0.0,
            p2_ms: 5.0,
            p3_ms: 60.0,
            v1: 0.0,
            v2: 100.0,
            v3: 100.0,
            v4: 0.0,
            ovr_ms: 0.0,
            p4_ms: 0.0,
            p5_v5: None,
        };
        let e2 = WavtoolEnvelope {
            p1_ms: 0.0,
            p2_ms: 60.0,
            p3_ms: 5.0,
            v1: 0.0,
            v2: 100.0,
            v3: 100.0,
            v4: 0.0,
            ovr_ms: 60.0,
            p4_ms: 0.0,
            p5_v5: None,
        };

        // 1) With phase_lock = false & linear xfd: midpoint [190ms..210ms] cancels to ~0.0!
        let out_off = dir.path().join("phase_off.wav");
        let cfg_off = StandaloneWavtoolConfig {
            phase_lock: false,
            crossfade_mode: CrossfadeMode::Linear,
            ..StandaloneWavtoolConfig::default()
        };
        execute_standalone_wavtool_step_with_cursor_dir_and_config(
            &out_off,
            &w1.to_string_lossy(),
            0.0,
            230.0,
            &e1,
            None,
            Some(1),
            Some(2),
            false,
            &cur_dir,
            &cfg_off,
        )
        .unwrap();
        execute_standalone_wavtool_step_with_cursor_dir_and_config(
            &out_off,
            &w2.to_string_lossy(),
            0.0, // Even with stp_ms == 0.0, phase lock must align full 360° without leading gap!
            230.0,
            &e2,
            None,
            Some(1),
            Some(2),
            false,
            &cur_dir,
            &cfg_off,
        )
        .unwrap();

        // 2) With phase_lock = true (default): midpoint preserves full ~0.353 RMS and exact sample count!
        let out_on = dir.path().join("phase_on.wav");
        let cfg_on = StandaloneWavtoolConfig::default();
        execute_standalone_wavtool_step_with_cursor_dir_and_config(
            &out_on,
            &w1.to_string_lossy(),
            0.0,
            230.0,
            &e1,
            None,
            Some(2),
            Some(2),
            false,
            &cur_dir,
            &cfg_on,
        )
        .unwrap();
        execute_standalone_wavtool_step_with_cursor_dir_and_config(
            &out_on,
            &w2.to_string_lossy(),
            0.0,
            230.0,
            &e2,
            None,
            Some(2),
            Some(2),
            false,
            &cur_dir,
            &cfg_on,
        )
        .unwrap();

        let buf_off = read_wav_raw(&out_off).unwrap();
        let buf_on = read_wav_raw(&out_on).unwrap();
        // Zero timeline drift: sample count MUST match analytical 400.0 ms = 17,640 samples identically!
        assert_eq!(buf_off.samples.len(), 17_640);
        assert_eq!(buf_on.samples.len(), 17_640);

        // Overlap is [170ms..230ms], midpoint window [192ms..208ms] = samples [8467..9172]
        let mid_rms = |s: &[f32]| -> f64 {
            let sub = &s[8467..9172];
            (sub.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / (sub.len() as f64)).sqrt()
        };
        let rms_off = mid_rms(&buf_off.samples);
        let rms_on = mid_rms(&buf_on.samples);
        assert!(
            rms_off < 0.06,
            "expected destructive cancellation without phase lock, got rms_off={rms_off}"
        );
        assert!(
            rms_on > 0.32 && rms_on < 0.39,
            "phase lock should restore ~0.3535 sine RMS without +3dB bulge, got rms_on={rms_on}"
        );

        // 3) Unvoiced consonant / sibilant burst MUST be rejected by Voicing Gate (`lag == 0`)
        let mut rng = Xorshift64Star::new(12345);
        let fricative: Vec<f32> = (0..n_samples)
            .map(|_| (rng.next_u01() as f32 - 0.5) * 0.4)
            .collect();
        let lag_sibilant = compute_voicing_gated_phase_lag(
            &buf_on.samples[7497..10143],
            &fricative,
            500,
            60.0,
            sr,
        );
        assert_eq!(
            lag_sibilant, 0,
            "unvoiced sibilant must never be phase-shifted"
        );

        // Plosive burst (silent closure in first half, voiced burst in second half) MUST return lag == 0
        let mut plosive = vec![0.0_f32; n_samples];
        for (i, slot) in plosive.iter_mut().enumerate().skip(1500) {
            *slot = 0.5 * (2.0 * PI * f0 * (i as f64) / (sr as f64)).sin() as f32;
        }
        let lag_plosive =
            compute_voicing_gated_phase_lag(&buf_on.samples[7497..10143], &plosive, 200, 60.0, sr);
        assert_eq!(lag_plosive, 0, "plosive onset burst must never be shifted");
    }

    #[test]
    fn p02_correlation_adaptive_crossfade_eliminates_3db_dip_on_uncorrelated_signals_while_coherent_stays_unity(
    ) {
        let dir = tempfile::tempdir().unwrap();
        let cur_dir = dir.path().join("cursors");
        let sr = 44_100u32;
        let n = 13_230usize; // 300 ms

        let mut rng1 = Xorshift64Star::new(0xA11CE);
        let mut rng2 = Xorshift64Star::new(0xB0B55);
        // Two independent uncorrelated breath/noise streams with identical target RMS (~0.2887)
        let noise1: Vec<f32> = (0..n).map(|_| rng1.next_u01() as f32 - 0.5).collect();
        let noise2: Vec<f32> = (0..n).map(|_| rng2.next_u01() as f32 - 0.5).collect();

        let p1 = dir.path().join("n1.wav");
        let p2 = dir.path().join("n2.wav");
        write_wav(&p1, &AudioBuffer::new(noise1, sr, 1)).unwrap();
        write_wav(&p2, &AudioBuffer::new(noise2, sr, 1)).unwrap();

        let e1 = WavtoolEnvelope {
            p1_ms: 0.0,
            p2_ms: 5.0,
            p3_ms: 80.0,
            v1: 0.0,
            v2: 100.0,
            v3: 100.0,
            v4: 0.0,
            ovr_ms: 0.0,
            p4_ms: 0.0,
            p5_v5: None,
        };
        let e2 = WavtoolEnvelope {
            p1_ms: 0.0,
            p2_ms: 80.0,
            p3_ms: 5.0,
            v1: 0.0,
            v2: 100.0,
            v3: 100.0,
            v4: 0.0,
            ovr_ms: 80.0,
            p4_ms: 0.0,
            p5_v5: None,
        };

        let run_mode = |mode: CrossfadeMode, bid: u64, name: &str| -> Vec<f32> {
            let out = dir.path().join(name);
            let cfg = StandaloneWavtoolConfig {
                crossfade_mode: mode,
                ..StandaloneWavtoolConfig::default()
            };
            execute_standalone_wavtool_step_with_cursor_dir_and_config(
                &out,
                &p1.to_string_lossy(),
                0.0,
                240.0,
                &e1,
                None,
                Some(bid),
                Some(2),
                false,
                &cur_dir,
                &cfg,
            )
            .unwrap();
            execute_standalone_wavtool_step_with_cursor_dir_and_config(
                &out,
                &p2.to_string_lossy(),
                0.0,
                240.0,
                &e2,
                None,
                Some(bid),
                Some(2),
                false,
                &cur_dir,
                &cfg,
            )
            .unwrap();
            read_wav_raw(&out).unwrap().samples
        };

        let lin = run_mode(CrossfadeMode::Linear, 10, "xfd_lin.wav");
        let adp = run_mode(CrossfadeMode::Adaptive, 20, "xfd_adp.wav");

        let rms = |s: &[f32]| -> f64 {
            (s.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / (s.len() as f64)).sqrt()
        };
        // Steady body [40ms..140ms] = [1764..6174]; overlap midpoint [190ms..210ms] = [8379..9261]
        let body_rms = rms(&adp[1764..6174]);
        let lin_mid_rms = rms(&lin[8379..9261]);
        let adp_mid_rms = rms(&adp[8379..9261]);

        let lin_db = 20.0 * (lin_mid_rms / body_rms).log10();
        let adp_db = 20.0 * (adp_mid_rms / body_rms).log10();
        assert!(
            lin_db < -2.2,
            "linear crossfade on uncorrelated audio should dip ~-3 dB, got {lin_db:.2} dB"
        );
        assert!(
            adp_db.abs() < 0.45,
            "adaptive crossfade should hold ~0 dB across uncorrelated junction, got {adp_db:.2} dB"
        );
    }

    #[test]
    fn p03_p04_p15_softclip_bit_exact_below_threshold_f32_headroom_and_24bit_float32_dither_exports(
    ) {
        // 1) Bit-exact identity below threshold
        for bits_sample in [-0.95_f32, -0.5, -1.0e-6, 0.0, 0.1234567, 0.9499999, 0.95] {
            assert_eq!(
                transparent_soft_clip(bits_sample).to_bits(),
                bits_sample.to_bits(),
                "soft-clip modified sample at or below threshold: {bits_sample}"
            );
        }
        // Smooth C1 saturation above threshold, strictly < 1.0
        let clipped_hot = transparent_soft_clip(1.65_f32);
        assert!(clipped_hot > 0.95 && clipped_hot < 1.0);
        assert_eq!(transparent_soft_clip(f32::NAN), 0.0);

        // 2) MWCURS03 32-bit float tail headroom preservation + Float32 & Pcm24 (odd sample count!) exports
        let dir = tempfile::tempdir().unwrap();
        let cur_dir = dir.path().join("cursors");

        // Note 1 peaks at 1.35 in Float32 input WAV! Under legacy 16-bit intermediate read-back,
        // Step 1 would have hard-clipped Note 1's overlap tail to 1.0 permanently before Step 2 mixed!
        let hot_in = dir.path().join("hot_f32.wav");
        let cfg_f32_raw = StandaloneWavtoolConfig {
            soft_clip: false,
            edge_declick: false,
            output_format: WavOutputFormat::Float32,
            ..StandaloneWavtoolConfig::default()
        };
        write_canonical_wav_full(&hot_in, &[1.35_f32; 4410], 44_100, &cfg_f32_raw, 1).unwrap();

        let out_f32 = dir.path().join("master_f32.wav");
        let e1 = WavtoolEnvelope {
            p3_ms: 50.0,
            v4: 0.0,
            ..WavtoolEnvelope::default()
        };
        let e2 = WavtoolEnvelope {
            p2_ms: 50.0,
            v1: 0.0,
            ovr_ms: 50.0,
            ..WavtoolEnvelope::default()
        };
        // UnixWavtool mode (`batch_id = None`, `expected_steps = None`) across 2 steps
        execute_standalone_wavtool_step_with_cursor_dir_and_config(
            &out_f32,
            &hot_in.to_string_lossy(),
            0.0,
            100.0,
            &e1,
            None,
            None,
            None,
            false,
            &cur_dir,
            &cfg_f32_raw,
        )
        .unwrap();
        execute_standalone_wavtool_step_with_cursor_dir_and_config(
            &out_f32,
            &hot_in.to_string_lossy(),
            0.0,
            100.0,
            &e2,
            None,
            None,
            None,
            false,
            &cur_dir,
            &cfg_f32_raw,
        )
        .unwrap();

        let f32_reader = hound::WavReader::open(&out_f32).unwrap();
        assert_eq!(f32_reader.spec().bits_per_sample, 32);
        assert_eq!(f32_reader.spec().sample_format, hound::SampleFormat::Float);
        let f32_loaded = read_wav_raw(&out_f32).unwrap();
        assert_eq!(f32_loaded.samples.len(), 6615);
        assert_abs_diff_eq!(f32_loaded.samples[3307], 1.35_f32, epsilon = 1e-4);

        // 3) 24-bit PCM with ODD sample count (150.0 ms = 6615 samples -> 19,845 data bytes + 1 RIFF pad byte) + TPDF dither
        let out_24 = dir.path().join("master_24.wav");
        let quiet_in = dir.path().join("quiet.wav");
        let quiet_val = 0.1234567_f32;
        write_canonical_wav_full(&quiet_in, &[quiet_val; 8820], 44_100, &cfg_f32_raw, 1).unwrap();

        let cfg_24 = StandaloneWavtoolConfig {
            output_format: WavOutputFormat::Pcm24,
            tpdf_dither: false,
            edge_declick: false,
            ..StandaloneWavtoolConfig::default()
        };
        execute_standalone_wavtool_step_with_cursor_dir_and_config(
            &out_24,
            &quiet_in.to_string_lossy(),
            0.0,
            100.0,
            &e1,
            None,
            None,
            None,
            false,
            &cur_dir,
            &cfg_24,
        )
        .unwrap();
        execute_standalone_wavtool_step_with_cursor_dir_and_config(
            &out_24,
            &quiet_in.to_string_lossy(),
            0.0,
            100.0,
            &e2,
            None,
            None,
            None,
            false,
            &cur_dir,
            &cfg_24,
        )
        .unwrap();

        let r24 = hound::WavReader::open(&out_24).unwrap();
        assert_eq!(r24.spec().bits_per_sample, 24);
        assert_eq!(r24.spec().sample_format, hound::SampleFormat::Int);
        let loaded_24 = read_wav_raw(&out_24).unwrap();
        assert_eq!(loaded_24.samples.len(), 6615);
        // 24-bit precision must preserve 0.1234567 within 2^-23 (~1.2e-7), way tighter than 16-bit (3.05e-5)!
        assert!(
            (loaded_24.samples[3307] - quiet_val).abs() < 5.0e-7,
            "24-bit PCM lost precision: got {}, expected {quiet_val}",
            loaded_24.samples[3307]
        );

        // 4) Edge De-Click (`p2=0, p3=0`) smoothly tapers sample 0 and sample N-1 without altering sample count
        let out_dc = dir.path().join("declick.wav");
        let step_in = dir.path().join("step_dc.wav");
        write_wav(&step_in, &AudioBuffer::new(vec![0.6_f32; 4410], 44_100, 1)).unwrap();
        execute_standalone_wavtool_step_with_cursor_dir(
            &out_dc,
            &step_in.to_string_lossy(),
            0.0,
            100.0,
            &WavtoolEnvelope::default(),
            None,
            Some(77),
            Some(1),
            true,
            &cur_dir,
        )
        .unwrap();
        let dc_buf = read_wav_raw(&out_dc).unwrap();
        assert_eq!(dc_buf.samples.len(), 4410);
        assert!(
            dc_buf.samples[0].abs() < 0.02,
            "onset edge was not de-clicked: {}",
            dc_buf.samples[0]
        );
        assert!(
            (dc_buf.samples[100] - 0.6).abs() < 1e-3,
            "de-click bled past 0.5ms into note body"
        );
        assert!(
            dc_buf.samples[4409].abs() < 0.02,
            "release edge was not de-clicked: {}",
            dc_buf.samples[4409]
        );
    }

    #[test]
    fn p16_segmented_envelope_recurrence_matches_pointwise_evaluation_and_env_config_parses() {
        let sr = 44_100u32;
        let dur_ms = 317.4_f64;
        let step_len = ((dur_ms * (sr as f64) / 1000.0).round()) as usize;
        let ones = vec![1.0_f32; step_len + 200];

        let env5 = WavtoolEnvelope {
            p1_ms: 7.3,
            p2_ms: 28.6,
            p3_ms: 41.2,
            v1: 15.0,
            v2: 125.0,
            v3: 82.0,
            v4: 5.0,
            ovr_ms: 25.0,
            p4_ms: 11.1,
            p5_v5: Some((53.7, 64.0)),
        };
        let seg_out =
            render_note_with_segmented_envelope(&ones, 25, step_len, dur_ms, sr, &env5, false);
        for (i, &actual) in seg_out.iter().enumerate() {
            let pos_ms = (i as f64) * 1000.0 / (sr as f64);
            let expected = env5.evaluate_gain(pos_ms, dur_ms) as f32;
            assert!(
                (actual - expected).abs() <= 1.0e-6,
                "segmented recurrence diverged at sample {i}: actual={actual}, expected={expected}"
            );
        }

        let cfg = StandaloneWavtoolConfig::from_lookup(|k| match k {
            "MELOS_WAVTOOL_PHASE" => Some("0".into()),
            "MELOS_WAVTOOL_XFD" => Some("linear".into()),
            "MELOS_WAVTOOL_SOFTCLIP" => Some("off".into()),
            "MELOS_WAVTOOL_DECLICK" => Some("false".into()),
            "MELOS_WAVTOOL_FORMAT" => Some("pcm24".into()),
            "MELOS_WAVTOOL_DITHER" => Some("tpdf".into()),
            _ => None,
        });
        assert!(!cfg.phase_lock);
        assert_eq!(cfg.crossfade_mode, CrossfadeMode::Linear);
        assert!(!cfg.soft_clip);
        assert!(!cfg.edge_declick);
        assert_eq!(cfg.output_format, WavOutputFormat::Pcm24);
        assert!(cfg.tpdf_dither);
    }

    #[test]
    fn edge_cases_zero_dur_short_overlay_tpdf_silence_and_concurrent_file_lock_serialization() {
        let dir = tempfile::tempdir().unwrap();
        let cur_dir = dir.path().join("cursors");
        let sr = 44_100u32;

        let tone_wav = dir.path().join("tone.wav");
        write_wav(&tone_wav, &AudioBuffer::new(vec![0.25_f32; 8820], sr, 1)).unwrap();

        // 1) Zero-duration step (`dur_ms == 0.0`) on Step 1 followed by normal 100ms Step 2 + TPDF dither on digital silence
        let zero_out = dir.path().join("zero_then_note.wav");
        let dither_cfg = StandaloneWavtoolConfig {
            output_format: WavOutputFormat::Pcm16,
            tpdf_dither: true,
            ..StandaloneWavtoolConfig::default()
        };
        execute_standalone_wavtool_step_with_cursor_dir_and_config(
            &zero_out,
            &tone_wav.to_string_lossy(),
            0.0,
            0.0,
            &WavtoolEnvelope::default(),
            None,
            None,
            None,
            false,
            &cur_dir,
            &dither_cfg,
        )
        .unwrap();
        assert_eq!(read_wav_raw(&zero_out).unwrap().samples.len(), 0);

        // Step 2: 50ms silent rest (2-token `0 0` shorthand) with TPDF dither enabled -> digital zero must stay exact 0.0!
        let rest_env = WavtoolEnvelope::parse(&["0".into(), "0".into()]).unwrap();
        execute_standalone_wavtool_step_with_cursor_dir_and_config(
            &zero_out,
            &tone_wav.to_string_lossy(),
            0.0,
            50.0,
            &rest_env,
            None,
            None,
            None,
            false,
            &cur_dir,
            &dither_cfg,
        )
        .unwrap();
        let rest_buf = read_wav_raw(&zero_out).unwrap();
        assert_eq!(rest_buf.samples.len(), 2205);
        assert!(
            rest_buf.samples.iter().all(|&s| s == 0.0),
            "TPDF dither must remain gated off on pure 0.0 digital silence"
        );

        // Step 3: 150ms note appended, then Step 4 with `s1 < old_len` (ovr=120ms, dur=40ms -> end_ms < old_len)
        execute_standalone_wavtool_step_with_cursor_dir_and_config(
            &zero_out,
            &tone_wav.to_string_lossy(),
            0.0,
            150.0,
            &WavtoolEnvelope::default(),
            None,
            None,
            None,
            false,
            &cur_dir,
            &dither_cfg,
        )
        .unwrap();
        assert_eq!(read_wav_raw(&zero_out).unwrap().samples.len(), 8820);

        let short_overlay_env = WavtoolEnvelope {
            ovr_ms: 120.0,
            ..WavtoolEnvelope::default()
        };
        execute_standalone_wavtool_step_with_cursor_dir_and_config(
            &zero_out,
            &tone_wav.to_string_lossy(),
            0.0,
            40.0,
            &short_overlay_env,
            None,
            None,
            None,
            false,
            &cur_dir,
            &dither_cfg,
        )
        .unwrap();
        // Total file length must never truncate pre-existing tail beyond `s1` when `s1 < old_len`
        assert_eq!(read_wav_raw(&zero_out).unwrap().samples.len(), 8820);

        // 2) Multi-threaded concurrent contention on a single output WAV: 8 threads each appending 50ms (2205 samples)
        let conc_out = std::sync::Arc::new(dir.path().join("concurrent.wav"));
        let conc_cur = std::sync::Arc::new(cur_dir);
        let conc_in = std::sync::Arc::new(tone_wav.to_string_lossy().into_owned());
        let mut handles = Vec::with_capacity(8);
        for _ in 0..8 {
            let out_c = std::sync::Arc::clone(&conc_out);
            let cur_c = std::sync::Arc::clone(&conc_cur);
            let in_c = std::sync::Arc::clone(&conc_in);
            handles.push(std::thread::spawn(move || {
                execute_standalone_wavtool_step_with_cursor_dir(
                    &out_c,
                    &in_c,
                    0.0,
                    50.0,
                    &WavtoolEnvelope::default(),
                    None,
                    None,
                    None,
                    false,
                    &cur_c,
                )
                .unwrap();
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        // All 8 concurrent steps serialized cleanly via per-output `.lock`: 8 * 50ms = 400ms = 17,640 samples
        let conc_loaded = read_wav_raw(&conc_out).unwrap();
        assert_eq!(conc_loaded.samples.len(), 17_640);
    }

    #[test]
    fn regression_bass_73hz_and_192khz_phase_lock_recover_antiphase() {
        let dir = tempfile::tempdir().unwrap();
        let cur_dir = dir.path().join("cursors");

        // 1) Male bass/baritone D2 (73.42 Hz, T0 ~ 601 samples = 13.62 ms @ 44.1 kHz) in 180° anti-phase!
        // Prior 80 Hz floor and ±4 ms / +6 ms cap failed completely on male voices < 125 Hz.
        let sr_44k = 44_100u32;
        let f0_bass = 75.0_f64; // 75 Hz * 0.200 s = 15.000 exact cycles at s0 = 200 ms!
        let n_44k = (0.350 * (sr_44k as f64)) as usize;
        let bass1: Vec<f32> = (0..n_44k)
            .map(|i| 0.5 * (2.0 * PI * f0_bass * (i as f64) / (sr_44k as f64)).sin() as f32)
            .collect();
        let bass2_inv: Vec<f32> = (0..n_44k)
            .map(|i| -0.5 * (2.0 * PI * f0_bass * (i as f64) / (sr_44k as f64)).sin() as f32)
            .collect();
        let b1 = dir.path().join("bass1.wav");
        let b2 = dir.path().join("bass2_inv.wav");
        write_wav(&b1, &AudioBuffer::new(bass1, sr_44k, 1)).unwrap();
        write_wav(&b2, &AudioBuffer::new(bass2_inv, sr_44k, 1)).unwrap();

        let e1 = WavtoolEnvelope {
            p2_ms: 5.0,
            p3_ms: 65.0,
            v1: 0.0,
            v2: 100.0,
            v3: 100.0,
            v4: 0.0,
            ..WavtoolEnvelope::default()
        };
        let e2 = WavtoolEnvelope {
            p2_ms: 65.0,
            p3_ms: 5.0,
            v1: 0.0,
            v2: 100.0,
            v3: 100.0,
            v4: 0.0,
            ovr_ms: 65.0,
            ..WavtoolEnvelope::default()
        };

        for (stp2, bid) in [(0.0_f64, 501u64), (26.666_667_f64, 502u64)] {
            let out_bass = dir.path().join(format!("bass_lock_{bid}.wav"));
            execute_standalone_wavtool_step_with_cursor_dir(
                &out_bass,
                &b1.to_string_lossy(),
                0.0,
                265.0,
                &e1,
                None,
                Some(bid),
                Some(2),
                false,
                &cur_dir,
            )
            .unwrap();
            execute_standalone_wavtool_step_with_cursor_dir(
                &out_bass,
                &b2.to_string_lossy(),
                stp2,
                265.0,
                &e2,
                None,
                Some(bid),
                Some(2),
                false,
                &cur_dir,
            )
            .unwrap();
            let rendered = read_wav_raw(&out_bass).unwrap();
            assert_eq!(rendered.samples.len(), 20_507); // 465.0 ms exact
                                                        // Overlap is [200ms..265ms], check midpoint [220ms..245ms] = [9702..10804]
            let mid = &rendered.samples[9702..10804];
            let rms = (mid.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>()
                / (mid.len() as f64))
                .sqrt();
            assert!(
                rms > 0.31 && rms < 0.39,
                "75 Hz bass anti-phase cancellation not recovered (stp={stp2}): rms={rms}"
            );
        }

        // 2) 192,000 Hz sample-rate 100 Hz (A2/G2, T0 = 1920 samples) anti-phase recovery!
        // Prior hardcoded 1024/1536 sample windows were < 1 pitch cycle at 192 kHz.
        let sr_192k = 192_000u32;
        let f0_192 = 100.0_f64; // 100 Hz * 0.180 s = 18.000 exact cycles
        let n_192k = (0.300 * (sr_192k as f64)) as usize;
        let cfg_192 = StandaloneWavtoolConfig::default();
        let hi1: Vec<f32> = (0..n_192k)
            .map(|i| 0.5 * (2.0 * PI * f0_192 * (i as f64) / (sr_192k as f64)).sin() as f32)
            .collect();
        let hi2_inv: Vec<f32> = (0..n_192k)
            .map(|i| -0.5 * (2.0 * PI * f0_192 * (i as f64) / (sr_192k as f64)).sin() as f32)
            .collect();
        let p_hi1 = dir.path().join("hi192_1.wav");
        let p_hi2 = dir.path().join("hi192_2.wav");
        write_wav(&p_hi1, &AudioBuffer::new(hi1, sr_192k, 1)).unwrap();
        write_wav(&p_hi2, &AudioBuffer::new(hi2_inv, sr_192k, 1)).unwrap();

        let out_192 = dir.path().join("out_192k.wav");
        execute_standalone_wavtool_step_with_cursor_dir_and_config(
            &out_192,
            &p_hi1.to_string_lossy(),
            0.0,
            245.0,
            &e1,
            None,
            Some(503),
            Some(2),
            false,
            &cur_dir,
            &cfg_192,
        )
        .unwrap();
        execute_standalone_wavtool_step_with_cursor_dir_and_config(
            &out_192,
            &p_hi2.to_string_lossy(),
            0.0,
            245.0,
            &e2,
            None,
            Some(503),
            Some(2),
            false,
            &cur_dir,
            &cfg_192,
        )
        .unwrap();
        let buf_192 = read_wav_raw(&out_192).unwrap();
        assert_eq!(buf_192.sample_rate, 192_000);
        assert_eq!(buf_192.samples.len(), 81_600); // 425.0 ms @ 192 kHz
                                                   // Overlap [180ms..245ms], midpoint [200ms..225ms] = [38_400..43_200]
        let mid_192 = &buf_192.samples[38_400..43_200];
        let rms_192 = (mid_192
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            / (mid_192.len() as f64))
            .sqrt();
        assert!(
            rms_192 > 0.31 && rms_192 < 0.39,
            "192 kHz 100 Hz anti-phase cancellation not recovered: rms={rms_192}"
        );
    }

    #[test]
    fn regression_adaptive_crossfade_respects_p1_offset_and_rejects_sustaining_overlay() {
        let sr = 44_100u32;
        let n = 8820usize; // 200 ms
        let mut rng1 = Xorshift64Star::new(0x1111_2222);
        let mut rng2 = Xorshift64Star::new(0x3333_4444);
        let noise1: Vec<f32> = (0..n)
            .map(|_| (rng1.next_u01() as f32 - 0.5) * 0.8)
            .collect();
        let noise2: Vec<f32> = (0..n)
            .map(|_| (rng2.next_u01() as f32 - 0.5) * 0.8)
            .collect();

        let rms = |s: &[f32]| -> f64 {
            (s.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / (s.len() as f64)).sqrt()
        };
        let ref_rms = rms(&noise1);

        // Case A: Delayed crossfade with `p1 = 30 ms, p2 = 50 ms, ovr = 80 ms` (`3528` ovr samples):
        // Note 1 holds 1.0 on `[0..30ms]` (`0..1323`) and fades `1 -> 0` on `[30..80ms]` (`1323..3528`);
        // Note 2 holds 0.0 on `[0..30ms]` and fades `0 -> 1` on `[30..80ms]`.
        let ovr_samples = 3528usize;
        let p1_samples = 1323usize;
        let xfade_samples = ovr_samples - p1_samples;
        let mut dst_delayed = vec![0.0_f32; n];
        for i in 0..ovr_samples {
            let g1 = if i < p1_samples {
                1.0
            } else {
                1.0 - ((i - p1_samples) as f32 / (xfade_samples as f32))
            };
            dst_delayed[i] = noise1[i] * g1;
        }
        let env_delayed = WavtoolEnvelope {
            p1_ms: 30.0,
            p2_ms: 50.0,
            p3_ms: 5.0,
            v1: 0.0,
            v2: 100.0,
            v3: 100.0,
            v4: 0.0,
            ovr_ms: 80.0,
            ..WavtoolEnvelope::default()
        };
        let note2_delayed =
            render_note_with_segmented_envelope(&noise2, 0, n, 200.0, sr, &env_delayed, false);
        mix_note_with_adaptive_crossfade(
            &mut dst_delayed,
            &note2_delayed,
            ovr_samples,
            80.0,
            200.0,
            sr,
            &env_delayed,
            CrossfadeMode::Adaptive,
        );

        // Pre-ramp `[5ms..25ms]` (`220..1102`) MUST stay at `0 dB` (prior code spiked +2.8 dB here!)
        let pre_db = 20.0 * (rms(&dst_delayed[220..1102]) / ref_rms).log10();
        // True midpoint `[45ms..65ms]` (`1984..2866`) MUST hold `~0 dB` (prior code left -3 dB dip here!)
        let mid_db = 20.0 * (rms(&dst_delayed[1984..2866]) / ref_rms).log10();
        assert!(
            pre_db.abs() < 0.45,
            "delayed p1 pre-ramp spiked unexpectedly: {pre_db:.2} dB"
        );
        assert!(
            mid_db.abs() < 0.55,
            "delayed [p1..p1+p2] midpoint lost dip compensation: {mid_db:.2} dB"
        );

        // Case B: Sustaining non-crossfade overlay (Note 1 stays at flat 1.0 across all 80 ms!)
        let mut dst_sustain_adp = noise1[..n].to_vec();
        let mut dst_sustain_lin = noise1[..n].to_vec();
        let env_std = WavtoolEnvelope {
            p1_ms: 0.0,
            p2_ms: 80.0,
            p3_ms: 5.0,
            v1: 0.0,
            v2: 100.0,
            v3: 100.0,
            v4: 0.0,
            ovr_ms: 80.0,
            ..WavtoolEnvelope::default()
        };
        let note2_std =
            render_note_with_segmented_envelope(&noise2, 0, n, 200.0, sr, &env_std, false);
        mix_note_with_adaptive_crossfade(
            &mut dst_sustain_adp,
            &note2_std,
            ovr_samples,
            80.0,
            200.0,
            sr,
            &env_std,
            CrossfadeMode::Adaptive,
        );
        mix_note_with_adaptive_crossfade(
            &mut dst_sustain_lin,
            &note2_std,
            ovr_samples,
            80.0,
            200.0,
            sr,
            &env_std,
            CrossfadeMode::Linear,
        );
        assert_eq!(
            dst_sustain_adp, dst_sustain_lin,
            "sustaining non-decaying dst_slice must NOT be boosted as a crossfade"
        );
    }

    #[test]
    fn regression_edge_declick_respects_p1_p4_plateaus_and_fractional_ceil_boundary() {
        let sr = 44_100u32;
        let step_len = 4410usize; // 100.0 ms
        let dc = vec![0.6_f32; step_len + 100];

        // Case A: `p1 = 20 ms, p2 = 0, p3 = 0, p4 = 20 ms, v1..v4 = 100`
        let env_plateau = WavtoolEnvelope {
            p1_ms: 20.0,
            p2_ms: 0.0,
            p3_ms: 0.0,
            v1: 100.0,
            v2: 100.0,
            v3: 100.0,
            v4: 100.0,
            ovr_ms: 0.0,
            p4_ms: 20.0,
            p5_v5: None,
        };
        let out_a =
            render_note_with_segmented_envelope(&dc, 0, step_len, 100.0, sr, &env_plateau, true);
        assert!(
            out_a[0].abs() < 0.02,
            "true onset sample 0 was not de-clicked"
        );
        assert!(
            out_a[step_len - 1].abs() < 0.02,
            "true release sample N-1 was not de-clicked"
        );
        // Interior around `20 ms` (`882`) and `80 ms` (`3528`) MUST stay flat `0.6` (zero mid-note notch!)
        for &s in &out_a[100..(step_len - 100)] {
            assert!(
                (s - 0.6).abs() < 1.0e-6,
                "edge de-click punched an artificial mid-note notch inside plateau: {s}"
            );
        }

        // Case B: Fractional release `p4 = 19.99 ms` -> `x_last = 80.01 ms = 3528.441` samples (`.ceil() = 3529`, `.round() = 3528`)
        let env_frac = WavtoolEnvelope {
            p1_ms: 0.0,
            p2_ms: 5.0,
            p3_ms: 0.0,
            v1: 0.0,
            v2: 100.0,
            v3: 100.0,
            v4: 0.0,
            ovr_ms: 0.0,
            p4_ms: 19.99,
            p5_v5: None,
        };
        let out_b =
            render_note_with_segmented_envelope(&dc, 0, step_len, 100.0, sr, &env_frac, true);
        // Samples `3507..3529` must taper monotonically down to `< 0.02` at `3528` and `0.0` at `3529..` (zero 1-sample Dirac spike!)
        assert!(
            out_b[3528].abs() < 0.02,
            "1-sample full-scale Dirac spike left at sample 3528: {}",
            out_b[3528]
        );
        assert_eq!(out_b[3529], 0.0);
        for idx in 3508..=3528 {
            assert!(
                out_b[idx] <= out_b[idx - 1] + 1.0e-6,
                "non-monotonic release spike at {idx}: {} > {}",
                out_b[idx],
                out_b[idx - 1]
            );
        }
    }

    #[test]
    fn regression_tpdf_dither_is_unbiased_zero_dc_and_dotdot_cursor_key_matches() {
        // 1) Verify TPDF dither has zero `-0.5 LSB` DC bias on sub-LSB `+0.25 LSB` signal in Pcm16 & Pcm24
        let n = 40_000usize;
        let sub_lsb_16 = vec![(0.25 / 32768.0) as f32; n];
        let cfg_16 = StandaloneWavtoolConfig {
            output_format: WavOutputFormat::Pcm16,
            tpdf_dither: true,
            ..StandaloneWavtoolConfig::default()
        };
        let enc_16 = encode_delivery_samples(&sub_lsb_16, &cfg_16, 0xCAFE_BABE);
        let mean_lsb_16: f64 = enc_16
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| i16::from_le_bytes(c) as f64)
            .sum::<f64>()
            / (n as f64);
        assert!(
            (mean_lsb_16 - 0.25).abs() < 0.03,
            "Pcm16 TPDF dither is DC-biased: expected +0.25 LSB, got {mean_lsb_16:.4} LSB"
        );

        let sub_lsb_24 = vec![(0.25 / 8_388_608.0) as f32; n];
        let cfg_24 = StandaloneWavtoolConfig {
            output_format: WavOutputFormat::Pcm24,
            tpdf_dither: true,
            ..StandaloneWavtoolConfig::default()
        };
        let enc_24 = encode_delivery_samples(&sub_lsb_24, &cfg_24, 0xDEAD_BEEF);
        let mean_lsb_24: f64 = enc_24
            .as_chunks::<3>()
            .0
            .iter()
            .map(|&c| {
                let packed = (c[0] as i32) | ((c[1] as i32) << 8) | ((c[2] as i32) << 16);
                ((packed << 8) >> 8) as f64
            })
            .sum::<f64>()
            / (n as f64);
        assert!(
            (mean_lsb_24 - 0.25).abs() < 0.03,
            "Pcm24 TPDF dither is DC-biased: expected +0.25 LSB, got {mean_lsb_24:.4} LSB"
        );

        // 2) Verify `dir/sub/../out.wav` and `dir/out.wav` resolve to the exact same cursor/lock key
        let dir = tempfile::tempdir().unwrap();
        let cur_dir = dir.path().join("cursors");
        let sub_dir = dir.path().join("sub");
        fs::create_dir_all(&sub_dir).unwrap();
        let src = dir.path().join("src.wav");
        write_wav(&src, &AudioBuffer::new(vec![0.3_f32; 4410], 44_100, 1)).unwrap();

        let out_dotdot = sub_dir.join("..").join("same_target.wav");
        let out_clean = dir.path().join("same_target.wav");
        execute_standalone_wavtool_step_with_cursor_dir(
            &out_dotdot,
            &src.to_string_lossy(),
            0.0,
            100.0,
            &WavtoolEnvelope::default(),
            Some(44_100),
            Some(999),
            Some(2),
            false,
            &cur_dir,
        )
        .unwrap();
        execute_standalone_wavtool_step_with_cursor_dir(
            &out_clean,
            &src.to_string_lossy(),
            0.0,
            100.0,
            &WavtoolEnvelope::default(),
            Some(44_100),
            Some(999),
            Some(2),
            false,
            &cur_dir,
        )
        .unwrap();
        // Both steps in batch 999 must share the exact same cursor (100ms + 100ms = 8820 samples, NOT reset to 4410!)
        assert_eq!(read_wav_raw(&out_clean).unwrap().samples.len(), 8820);
    }
}
