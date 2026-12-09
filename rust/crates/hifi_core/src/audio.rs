//! Audio I/O implementation for reading and writing WAV files with bit-exact
//! parity to soundfile/libsndfile.

use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use thiserror::Error;
use uuid::Uuid;

/// Default audio sample rate required by UTAU and hifisampler (44.1 kHz).
pub const DEFAULT_SAMPLE_RATE: u32 = 44100;

/// In-memory audio buffer containing normalized float32 samples.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioBuffer {
    /// Normalized audio samples in range `[-1.0, 1.0]`.
    pub samples: Vec<f32>,
    /// Sample rate in Hertz (e.g. 44100).
    pub sample_rate: u32,
    /// Number of audio channels (typically 1 for mono).
    pub channels: u16,
}

impl AudioBuffer {
    /// Creates a new `AudioBuffer`.
    pub fn new(samples: Vec<f32>, sample_rate: u32, channels: u16) -> Self {
        Self {
            samples,
            sample_rate,
            channels,
        }
    }

    /// Returns audio duration in seconds.
    pub fn duration_seconds(&self) -> f32 {
        if self.sample_rate == 0 || self.channels == 0 {
            0.0
        } else {
            (self.samples.len() / self.channels as usize) as f32 / self.sample_rate as f32
        }
    }
}

/// Errors occurring during audio file operations.
#[derive(Debug, Error)]
pub enum AudioError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Hound WAV error: {0}")]
    Hound(#[from] hound::Error),

    #[error("Audio file not found: {0}")]
    FileNotFound(PathBuf),

    #[error("Unsupported audio format: {format:?} with {bits} bits per sample")]
    UnsupportedFormat { format: SampleFormat, bits: u16 },

    #[error("Invalid channel count: {0}")]
    InvalidChannelCount(u16),

    #[error("Invalid sample rate: {0}")]
    InvalidSampleRate(u32),

    #[error("Sample count {0} exceeds WAV 32-bit sample counter limit")]
    SampleCountOverflow(usize),

    #[error("Resampling error: {0}")]
    Resample(#[from] hifi_lufs::LufsError),

    #[error("Atomic rename failed for '{tmp}' -> '{dest}': {source}")]
    AtomicRenameFailed {
        tmp: PathBuf,
        dest: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

/// Helper to determine if a destination path points to a platform null device.
pub fn is_null_device(path: &Path) -> bool {
    let s = path.to_string_lossy();
    matches!(
        s.trim().to_ascii_lowercase().as_str(),
        "nul" | r"\\.\nul" | "//./nul" | "/dev/null"
    )
}

/// Converts paths approaching Windows `MAX_PATH (260)` to `\\?\` extended-length verbatim paths
/// so temporary suffixes (`.{uuid}.tmp`, `_{flags}.hifi.bin`, `.melos`) never fail with `os error 3/206`.
pub fn to_os_long_path(path: &Path) -> std::borrow::Cow<'_, Path> {
    #[cfg(windows)]
    {
        if path.as_os_str().len() >= 220 && !is_null_device(path) {
            let s = path.to_string_lossy();
            if !s.starts_with(r"\\?\") && !s.starts_with(r"\\.\") {
                let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
                let norm = abs.to_string_lossy().replace('/', "\\");
                if norm.starts_with(r"\\?\") {
                    return std::borrow::Cow::Owned(PathBuf::from(norm));
                }
                if let Some(unc_tail) = norm.strip_prefix(r"\\") {
                    return std::borrow::Cow::Owned(PathBuf::from(format!(r"\\?\UNC\{unc_tail}")));
                }
                return std::borrow::Cow::Owned(PathBuf::from(format!(r"\\?\{norm}")));
            }
        }
    }
    std::borrow::Cow::Borrowed(path)
}

/// Resolves an audio file path, supporting case-insensitive file matching and
/// extension fallbacks (e.g. `.wav`, `.WAV`).
pub fn resolve_audio_path(path: &Path) -> Result<PathBuf, AudioError> {
    let safe_path = to_os_long_path(path);
    if safe_path.exists() {
        return Ok(safe_path.into_owned());
    }

    // Try uppercase and lowercase extension variants
    for ext in &["wav", "WAV", "Wav"] {
        let candidate = safe_path.with_extension(ext);
        if candidate.exists() {
            return Ok(candidate);
        }
    }

    // Search parent directory for case-insensitive stem and extension match
    if let Some(parent) = path.parent() {
        if parent.exists() {
            if let Some(target_stem) = path.file_stem().and_then(|s| s.to_str()) {
                let target_stem_lower = target_stem.to_lowercase();
                if let Ok(entries) = fs::read_dir(parent) {
                    for entry in entries.flatten() {
                        let candidate_path = entry.path();
                        if let Some(cand_stem) = candidate_path.file_stem().and_then(|s| s.to_str())
                        {
                            if cand_stem.to_lowercase() == target_stem_lower {
                                if let Some(cand_ext) =
                                    candidate_path.extension().and_then(|e| e.to_str())
                                {
                                    if cand_ext.eq_ignore_ascii_case("wav") {
                                        return Ok(candidate_path);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Err(AudioError::FileNotFound(path.to_path_buf()))
}

/// Reads a WAV audio file into an `AudioBuffer`, normalizing samples to `[-1.0, 1.0]`,
/// downmixing multi-channel audio to mono via arithmetic mean, and resampling to
/// `DEFAULT_SAMPLE_RATE` (44,100 Hz) via rational polyphase FIR filtering when needed.
///
/// Mirrors `util/audio.py::read_wav`.
pub fn read_wav(path: &Path) -> Result<AudioBuffer, AudioError> {
    read_wav_with_target_rate(path, Some(DEFAULT_SAMPLE_RATE))
}

/// Reads a WAV audio file without resampling, preserving the file's native sample rate.
pub fn read_wav_raw(path: &Path) -> Result<AudioBuffer, AudioError> {
    read_wav_with_target_rate(path, None)
}

struct DecodedRawWav {
    channels: u16,
    sample_rate: u32,
    samples: Vec<f32>,
}

/// Attempts to decode a 64-bit IEEE Float WAV (`wFormatTag = 3` or `WAVE_FORMAT_EXTENSIBLE`
/// IEEE Float subtype) that `hound` rejects as `hound::Error::Unsupported`.
fn try_read_ieee_float64_wav(path: &Path) -> Option<Result<DecodedRawWav, AudioError>> {
    use std::io::{BufReader, Read, Seek, SeekFrom};

    const IEEE_FLOAT_GUID_TAIL: &[u8; 14] =
        b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xAA\x00\x38\x9B\x71";
    const MAX_FLOAT64_DATA_BYTES: u64 = 512 * 1024 * 1024;

    let file = File::open(path).ok()?;
    let file_len = file.metadata().ok()?.len();
    let mut r = BufReader::new(file);
    let mut riff = [0u8; 12];
    r.read_exact(&mut riff).ok()?;
    if &riff[0..4] != b"RIFF" || &riff[8..12] != b"WAVE" {
        return None;
    }

    let mut fmt_info: Option<(u16, u32)> = None;
    loop {
        let mut chdr = [0u8; 8];
        if r.read_exact(&mut chdr).is_err() {
            break;
        }
        let cid = &chdr[0..4];
        let csize = u32::from_le_bytes([chdr[4], chdr[5], chdr[6], chdr[7]]) as u64;

        if cid == b"fmt " {
            if !(16..=4096).contains(&csize) {
                return None;
            }
            let mut fbuf = vec![0u8; csize as usize];
            r.read_exact(&mut fbuf).ok()?;
            if (csize & 1) == 1 {
                let _ = r.seek(SeekFrom::Current(1));
            }
            let tag = u16::from_le_bytes([fbuf[0], fbuf[1]]);
            let channels = u16::from_le_bytes([fbuf[2], fbuf[3]]);
            let sample_rate = u32::from_le_bytes([fbuf[4], fbuf[5], fbuf[6], fbuf[7]]);
            let bits = u16::from_le_bytes([fbuf[14], fbuf[15]]);
            let is_f64 = bits == 64
                && (tag == 3
                    || (tag == 0xFFFE
                        && fbuf.len() >= 40
                        && u16::from_le_bytes([fbuf[24], fbuf[25]]) == 3
                        && &fbuf[26..40] == IEEE_FLOAT_GUID_TAIL));
            if !is_f64 {
                return None;
            }
            if channels == 0 {
                return Some(Err(AudioError::InvalidChannelCount(0)));
            }
            if sample_rate == 0 {
                return Some(Err(AudioError::InvalidSampleRate(0)));
            }
            fmt_info = Some((channels, sample_rate));
        } else if cid == b"data" {
            let (channels, sample_rate) = fmt_info?;
            let avail = file_len.min(MAX_FLOAT64_DATA_BYTES);
            let byte_len = csize.min(avail);
            let n_samples = (byte_len / 8) as usize;
            let mut out = Vec::with_capacity(n_samples);
            let mut b8 = [0u8; 8];
            for _ in 0..n_samples {
                if let Err(e) = r.read_exact(&mut b8) {
                    if e.kind() == std::io::ErrorKind::UnexpectedEof && !out.is_empty() {
                        break;
                    }
                    return Some(Err(AudioError::Io(e)));
                }
                let f = f64::from_le_bytes(b8) as f32;
                out.push(if f.is_finite() { f } else { 0.0 });
            }
            return Some(Ok(DecodedRawWav {
                channels,
                sample_rate,
                samples: out,
            }));
        } else {
            let skip = csize.saturating_add(csize & 1);
            if i64::try_from(skip)
                .ok()
                .and_then(|s| r.seek(SeekFrom::Current(s)).ok())
                .is_none()
            {
                break;
            }
        }
    }
    None
}

fn collect_hound_samples<S, F>(
    iter: hound::WavSamples<'_, std::io::BufReader<File>, S>,
    mut to_f32: F,
) -> Result<Vec<f32>, hound::Error>
where
    S: hound::Sample,
    F: FnMut(S) -> f32,
{
    let mut out = Vec::with_capacity(iter.len());
    for item in iter {
        match item {
            Ok(v) => out.push(to_f32(v)),
            Err(hound::Error::IoError(ref io_err))
                if io_err.kind() == std::io::ErrorKind::UnexpectedEof && !out.is_empty() =>
            {
                break;
            }
            Err(e) => return Err(e),
        }
    }
    Ok(out)
}

/// Reads a WAV audio file into an `AudioBuffer`, optionally resampling to `target_sample_rate`.
pub fn read_wav_with_target_rate(
    path: &Path,
    target_sample_rate: Option<u32>,
) -> Result<AudioBuffer, AudioError> {
    let resolved = resolve_audio_path(path)?;
    let (channels, src_sample_rate, raw_samples): (usize, u32, Vec<f32>) =
        match WavReader::open(&resolved) {
            Ok(mut reader) => {
                let spec = reader.spec();
                if spec.channels == 0 {
                    return Err(AudioError::InvalidChannelCount(0));
                }
                if spec.sample_rate == 0 {
                    return Err(AudioError::InvalidSampleRate(0));
                }
                let samples: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
                    (SampleFormat::Float, 32) => {
                        collect_hound_samples(reader.samples::<f32>(), |v| {
                            if v.is_finite() {
                                v
                            } else {
                                0.0
                            }
                        })?
                    }
                    (SampleFormat::Int, 16) => {
                        collect_hound_samples(reader.samples::<i16>(), |v| v as f32 / 32768.0)?
                    }
                    (SampleFormat::Int, 24) => {
                        collect_hound_samples(reader.samples::<i32>(), |v| v as f32 / 8388608.0)?
                    }
                    (SampleFormat::Int, 32) => {
                        collect_hound_samples(reader.samples::<i32>(), |v| {
                            (v as f64 / 2147483648.0) as f32
                        })?
                    }
                    (SampleFormat::Int, 8) => {
                        collect_hound_samples(reader.samples::<i8>(), |v| v as f32 / 128.0)?
                    }
                    (format, bits) => {
                        return Err(AudioError::UnsupportedFormat { format, bits });
                    }
                };
                (spec.channels as usize, spec.sample_rate, samples)
            }
            Err(e @ (hound::Error::Unsupported | hound::Error::FormatError(_))) => {
                match try_read_ieee_float64_wav(&resolved) {
                    Some(Ok(decoded)) => (
                        decoded.channels as usize,
                        decoded.sample_rate,
                        decoded.samples,
                    ),
                    Some(Err(err)) => return Err(err),
                    None => return Err(AudioError::Hound(e)),
                }
            }
            Err(e) => return Err(AudioError::Hound(e)),
        };

    // Arithmetic mean downmixing across channels
    let mono_samples = if channels == 1 {
        raw_samples
    } else {
        let frame_count = raw_samples.len() / channels;
        let mut mono = Vec::with_capacity(frame_count);
        for chunk in raw_samples.chunks_exact(channels) {
            let sum: f32 = chunk.iter().sum();
            mono.push(sum / channels as f32);
        }
        mono
    };

    if let Some(target_sr) = target_sample_rate {
        if target_sr == 0 {
            return Err(AudioError::InvalidSampleRate(0));
        }
        if src_sample_rate != target_sr {
            let resampled =
                hifi_lufs::resample_poly_fast(&mono_samples, src_sample_rate, target_sr)?;
            return Ok(AudioBuffer {
                samples: resampled,
                sample_rate: target_sr,
                channels: 1,
            });
        }
    }

    Ok(AudioBuffer {
        samples: mono_samples,
        sample_rate: src_sample_rate,
        channels: 1,
    })
}

/// Atomically writes an `AudioBuffer` as a 16-bit PCM WAV file.
/// If `path` is a null device ("nul" or "/dev/null"), the operation succeeds as a no-op.
pub fn write_wav(path: &Path, audio: &AudioBuffer) -> Result<(), AudioError> {
    if is_null_device(path) {
        return Ok(());
    }

    let safe_dest = to_os_long_path(path);
    if let Some(parent) = safe_dest.parent() {
        if !parent.as_os_str().is_empty() {
            let safe_parent = to_os_long_path(parent);
            fs::create_dir_all(&safe_parent)?;
        }
    }

    let file_stem = safe_dest
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("audio");
    let tmp_file_name = format!(".{}.{}.tmp", file_stem, Uuid::new_v4().simple());
    let raw_tmp = match safe_dest.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.join(&tmp_file_name),
        _ => PathBuf::from(&tmp_file_name),
    };
    let tmp_path = to_os_long_path(&raw_tmp).into_owned();

    // RAII temporary file cleanup on unexpected errors
    struct TmpCleanup<'a>(&'a Path);
    impl<'a> Drop for TmpCleanup<'a> {
        fn drop(&mut self) {
            if self.0.exists() {
                let _ = fs::remove_file(self.0);
            }
        }
    }
    let cleanup = TmpCleanup(&tmp_path);

    let spec = WavSpec {
        channels: 1,
        sample_rate: audio.sample_rate,
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };

    {
        let n_samples = u32::try_from(audio.samples.len())
            .map_err(|_| AudioError::SampleCountOverflow(audio.samples.len()))?;
        let file = File::create(&tmp_path)?;
        let buf_writer = BufWriter::new(file);
        let mut writer = WavWriter::new(buf_writer, spec)?;

        {
            let mut sample_writer = writer.get_i16_writer(n_samples);
            for &sample in &audio.samples {
                let sample_f64 = if sample.is_nan() { 0.0 } else { sample as f64 };
                // Exact libsndfile 1.2.2 PCM_16 quantization formula:
                // floor(sample * 32768.0).clamp(-32768.0, 32767.0)
                let scaled = sample_f64 * 32768.0;
                let floored = scaled.floor();
                let clamped = floored.clamp(-32768.0, 32767.0);
                sample_writer.write_sample(clamped as i16);
            }
            sample_writer.flush()?;
        }

        writer.finalize()?;
    }

    crate::cache::rename_with_retry(&tmp_path, path).map_err(|e| {
        AudioError::AtomicRenameFailed {
            tmp: tmp_path.clone(),
            dest: path.to_path_buf(),
            source: e,
        }
    })?;

    // Disarm cleanup guard on successful rename
    std::mem::forget(cleanup);

    Ok(())
}
