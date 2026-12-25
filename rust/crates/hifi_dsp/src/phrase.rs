//! Continuous phrase-level Mel & F0 splicing with partition-of-unity overlap morphing,
//! silence pitch bridging, and context padding for zero-boundary-artifact vocoding.

use crate::coart::{morph_mel_power_into, CoartConfig, DEFAULT_SIBILANT_CUTOFF_HZ};
use crate::dynamic_expr::apply_phrase_dynamic_expressions;
use crate::pitch::midi_to_hz;
use hifi_core::wavtool::WavtoolEnvelope;
use ndarray::Array2;
use std::sync::Arc;

/// Number of context frames prepended and appended around the phrase before vocoding.
pub const PHRASE_PAD_FRAMES: usize = 8;

/// Log-Mel floor corresponding to linear amplitude `1e-5`.
const MIN_LINEAR_AMP: f32 = 1.0e-5;
const LOG_SILENCE_FLOOR: f32 = -11.512925_f32; // ln(1e-5)

/// Prepared per-note acoustic slice entering phrase Mel/F0 assembly.
#[derive(Debug, Clone)]
pub struct PhraseNoteMelSlice {
    pub mel_render: Arc<Array2<f32>>,
    pub pitch_render: Arc<Vec<f64>>,
    pub new_start_sec: f64,
    pub new_end_sec: f64,
    pub stp_ms: f64,
    pub dur_ms: f64,
    pub envelope: WavtoolEnvelope,
    pub scale: f64,
    pub p_gain: f64,
    pub volume: f64,
    /// Normalized 5D vocal style controls `[ht, ho, hr, hb_delta, hg]` in `[-1..1]` (`hg` in `[0..1]`).
    pub style_ctrl: [f32; 5],
    /// Normalized UTAU gender control `g / 100.0` in `[-1..1]` for `PitchFormantSession`.
    pub gender_ctrl: f32,
    pub anchor_start_sec: f64,
    pub anchor_end_sec: f64,
    pub sustain_edit_start_sec: Option<f64>,
    /// Normalized dynamic expression coupling `Hd / 100.0` in `[-1..1]` (`0.0` = disabled / bit-exact static).
    pub dynamic_expr: f32,
    /// Optional 64-bit source voicebank sample identifier enabling same-source slur PCHIP coalescing.
    pub source_id: Option<u64>,
}

/// Timeline item supplied in wavtool execution order.
#[derive(Debug, Clone)]
pub enum PhraseTimelineItem {
    MelNote(PhraseNoteMelSlice),
    DirectAudio {
        dur_ms: f64,
        envelope: WavtoolEnvelope,
    },
    Silence {
        dur_ms: f64,
        ovr_ms: f64,
    },
}

/// Placed timeline span with exact millisecond and sample boundaries.
#[derive(Debug, Clone)]
pub struct PhraseSpan {
    pub item_index: usize,
    pub start_ms: f64,
    pub end_ms: f64,
    pub dur_ms: f64,
    pub start_sample: usize,
    pub end_sample: usize,
    pub envelope: WavtoolEnvelope,
    pub is_mel_note: bool,
    pub is_direct_audio: bool,
}

/// Complete timeline layout for a phrase.
#[derive(Debug, Clone)]
pub struct PhraseLayout {
    pub items: Vec<PhraseTimelineItem>,
    pub spans: Vec<PhraseSpan>,
    pub total_duration_ms: f64,
    pub total_samples: usize,
}

/// Assembled continuous phrase Mel + F0 excitation ready for a single Vocoder call.
#[derive(Debug, Clone)]
pub struct SplicedPhraseExcitation {
    /// Padded Mel spectrogram `[n_mels, total_frames]`.
    pub mel: Array2<f32>,
    /// Padded F0 curve in Hz `[total_frames]`.
    pub f0: Vec<f32>,
    /// Global pre-Vocoder scaling factor (`<= 1.0`) preventing HiFi-GAN ceiling overload.
    /// Multiply post-vocoder waveform by `1.0 / phrase_scale` before note envelopes.
    pub phrase_scale: f64,
    /// Number of active phrase frames (excluding `PHRASE_PAD_FRAMES` front and tail pads).
    pub active_frames: usize,
    /// Sample start index to crop after Vocoder (`PHRASE_PAD_FRAMES * hop_size`).
    pub crop_start: usize,
    /// Sample end index to crop after Vocoder (`crop_start + total_samples`).
    pub crop_end: usize,
    /// Smoothly blended 5D vocal style controls `[5, total_frames]` for `StyleAdapterSession`.
    pub style_ctrl: Array2<f32>,
    /// Smoothly blended UTAU gender control `[total_frames]` in `[-1..1]` for `PitchFormantSession`.
    pub gender_ctrl: Vec<f32>,
    /// Smooth `[0, 1]` mask `[total_frames]` marking long-note sustain tails & cross-note overlaps for `SustainCoartSession`.
    pub edit_mask: Vec<f32>,
    /// Voicebank timbre anchor mask `[total_frames]` (`1.0` on clean unstretched voiced frames).
    pub anchor_mask: Vec<f32>,
}

/// Computes exact OpenUtau/classic UTAU wavtool placement for a sequence of timeline items.
pub fn layout_phrase_timeline(items: &[PhraseTimelineItem], sample_rate: u32) -> PhraseLayout {
    let sr = sample_rate.max(1) as f64;
    let mut spans = Vec::with_capacity(items.len());
    let mut cursor_ms = 0.0_f64;
    let mut max_end_ms = 0.0_f64;

    for (idx, item) in items.iter().enumerate() {
        let (dur_raw, envelope, is_mel_note, is_direct_audio) = match item {
            PhraseTimelineItem::MelNote(s) => (s.dur_ms, s.envelope.clone(), true, false),
            PhraseTimelineItem::DirectAudio { dur_ms, envelope } => {
                (*dur_ms, envelope.clone(), false, true)
            }
            PhraseTimelineItem::Silence { dur_ms, ovr_ms } => (
                *dur_ms,
                WavtoolEnvelope {
                    ovr_ms: *ovr_ms,
                    ..WavtoolEnvelope::default()
                },
                false,
                false,
            ),
        };

        let dur_ms = if dur_raw.is_finite() {
            dur_raw.max(0.0)
        } else {
            0.0
        };
        let ovr_ms = if envelope.ovr_ms.is_finite() {
            envelope.ovr_ms
        } else {
            0.0
        };

        let start_ms = if idx == 0 {
            0.0
        } else {
            (cursor_ms - ovr_ms).max(0.0)
        };
        let end_ms = start_ms + dur_ms;
        cursor_ms = end_ms;
        if end_ms > max_end_ms {
            max_end_ms = end_ms;
        }

        let start_sample = ((start_ms * sr / 1000.0).round() as isize).max(0) as usize;
        let end_sample_raw = ((end_ms * sr / 1000.0).round() as isize).max(0) as usize;
        let end_sample = end_sample_raw.max(start_sample);

        spans.push(PhraseSpan {
            item_index: idx,
            start_ms,
            end_ms,
            dur_ms,
            start_sample,
            end_sample,
            envelope,
            is_mel_note,
            is_direct_audio,
        });
    }

    let max_span_samples = spans.iter().map(|s| s.end_sample).max().unwrap_or(0);
    let total_samples = ((max_end_ms * sr / 1000.0).round() as isize)
        .max(0)
        .max(max_span_samples as isize) as usize;

    PhraseLayout {
        items: items.to_vec(),
        spans,
        total_duration_ms: max_end_ms,
        total_samples,
    }
}

/// Stack-First small buffer for per-frame overlapping pitch hits (typically 1..=2 notes).
struct SmallPitchBuf {
    inline: [(f64, f64); 4],
    len: usize,
    spill: Vec<(f64, f64)>,
}

impl SmallPitchBuf {
    #[inline]
    fn new() -> Self {
        Self {
            inline: [(0.0, 0.0); 4],
            len: 0,
            spill: Vec::new(),
        }
    }

    #[inline]
    fn push(&mut self, item: (f64, f64)) {
        if self.len < 4 {
            self.inline[self.len] = item;
            self.len += 1;
        } else {
            if self.spill.is_empty() {
                self.spill.extend_from_slice(&self.inline);
            }
            self.spill.push(item);
            self.len += 1;
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn as_slice(&self) -> &[(f64, f64)] {
        if self.len <= 4 {
            &self.inline[..self.len]
        } else {
            &self.spill
        }
    }
}

/// Interpolates a single column vector from `[n_mels, n_cols]` Mel spectrogram at fractional frame `pos`.
#[inline]
fn sample_mel_column(mel: &Array2<f32>, pos: f64, out_lin: &mut [f32]) {
    let ncols = mel.ncols();
    if ncols == 0 {
        out_lin.fill(MIN_LINEAR_AMP);
        return;
    }
    if ncols == 1 {
        for (m, dst) in out_lin.iter_mut().enumerate() {
            *dst = mel[[m, 0]].exp();
        }
        return;
    }
    let clamped = pos.clamp(0.0, (ncols - 1) as f64);
    let i0 = (clamped.floor() as usize).min(ncols - 1);
    let i1 = (i0 + 1).min(ncols - 1);
    let frac = (clamped - i0 as f64) as f32;
    let w0 = 1.0 - frac;
    for (m, dst) in out_lin.iter_mut().enumerate() {
        let log_v = mel[[m, i0]] * w0 + mel[[m, i1]] * frac;
        *dst = log_v.exp();
    }
}

/// Interpolates a single natural-log Mel column vector from `[n_mels, n_cols]` at fractional frame `pos`.
#[inline]
fn sample_log_mel_column(mel: &Array2<f32>, pos: f64, out_log: &mut [f32]) {
    let ncols = mel.ncols();
    if ncols == 0 {
        out_log.fill(LOG_SILENCE_FLOOR);
        return;
    }
    if ncols == 1 {
        for (m, dst) in out_log.iter_mut().enumerate() {
            *dst = mel[[m, 0]];
        }
        return;
    }
    let clamped = pos.clamp(0.0, (ncols - 1) as f64);
    let i0 = (clamped.floor() as usize).min(ncols - 1);
    let i1 = (i0 + 1).min(ncols - 1);
    let frac = (clamped - i0 as f64) as f32;
    let w0 = 1.0 - frac;
    for (m, dst) in out_log.iter_mut().enumerate() {
        *dst = mel[[m, i0]] * w0 + mel[[m, i1]] * frac;
    }
}

/// Interpolates a 1-D MIDI pitch curve at fractional frame `pos`.
#[inline]
fn sample_pitch_at(pitch: &[f64], pos: f64) -> f64 {
    let n = pitch.len();
    if n == 0 {
        return 69.0;
    }
    if n == 1 {
        return pitch[0];
    }
    let clamped = pos.clamp(0.0, (n - 1) as f64);
    let i0 = (clamped.floor() as usize).min(n - 1);
    let i1 = (i0 + 1).min(n - 1);
    let frac = clamped - i0 as f64;
    pitch[i0] * (1.0 - frac) + pitch[i1] * frac
}

/// Bridges unvoiced gap entries in `pitch` linearly between nearest voiced frames.
fn bridge_silence_pitches(pitch: &mut [f64], voiced: &[bool]) {
    let n = pitch.len();
    if n == 0 {
        return;
    }
    let Some(first_v) = voiced.iter().position(|&v| v) else {
        pitch.fill(69.0);
        return;
    };
    let last_v = voiced.iter().rposition(|&v| v).unwrap_or(first_v);

    let head_val = pitch[first_v];
    for p in pitch[..first_v].iter_mut() {
        *p = head_val;
    }
    let tail_val = pitch[last_v];
    for p in pitch[(last_v + 1)..].iter_mut() {
        *p = tail_val;
    }

    let mut i = first_v;
    while i < last_v {
        if voiced[i] {
            i += 1;
            continue;
        }
        let gap_start = i;
        let prev_pitch = pitch[gap_start - 1];
        let mut gap_end = gap_start;
        while gap_end <= last_v && !voiced[gap_end] {
            gap_end += 1;
        }
        let next_pitch = pitch[gap_end];
        let span = (gap_end - gap_start + 1) as f64;
        for (k, slot) in pitch[gap_start..gap_end].iter_mut().enumerate() {
            let alpha = (k + 1) as f64 / span;
            *slot = prev_pitch + (next_pitch - prev_pitch) * alpha;
        }
        i = gap_end;
    }
}

/// Computes `u_k = (1 / scale_k) * p_gain_k * (volume_k / 100)` safely for a `MelNote`.
#[inline]
pub fn mel_note_unscaled_gain(slice: &PhraseNoteMelSlice) -> f64 {
    let inv_scale = if slice.scale > 1e-6 && slice.scale.is_finite() {
        1.0 / slice.scale
    } else {
        1.0
    };
    let p_gain = if slice.p_gain.is_finite() && slice.p_gain > 0.0 {
        slice.p_gain
    } else {
        1.0
    };
    let vol = if slice.volume.is_finite() {
        (slice.volume / 100.0).max(0.0)
    } else {
        1.0
    };
    inv_scale * p_gain * vol
}

/// Determines `(is_head, is_tail)` Mel-island boundary flags for `span_idx`.
///
/// A `MelNote` is an island head (resp. tail) whenever no earlier (resp. later) `MelNote`
/// overlaps its `[start_ms, end_ms]` span (for instance, at phrase outer boundaries or when
/// separated by an external `DirectAudio` or `Silence` step).
#[inline]
pub fn mel_island_head_tail(
    layout: &PhraseLayout,
    mel_span_indices: &[usize],
    span_idx: usize,
) -> (bool, bool) {
    let sp = &layout.spans[span_idx];
    let has_prev_mel_overlap = mel_span_indices
        .iter()
        .copied()
        .filter(|&other| other < span_idx)
        .any(|other| layout.spans[other].end_ms > sp.start_ms + 1e-6);
    let has_next_mel_overlap = mel_span_indices
        .iter()
        .copied()
        .filter(|&other| other > span_idx)
        .any(|other| layout.spans[other].start_ms < sp.end_ms - 1e-6);
    (!has_prev_mel_overlap, !has_next_mel_overlap)
}

/// Options controlling phrase-level Mel & F0 overlap splicing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhraseSpliceOptions {
    /// Enable 1D Optimal-Transport formant-trajectory coarticulation morphing across voiced
    /// cross-note overlaps (`true` by default; `false` preserves exact legacy bin-wise crossfade).
    pub coart_morph: bool,
    /// Lowest Mel filterbank frequency in Hz (default `40.0`).
    pub mel_fmin: f64,
    /// Highest Mel filterbank frequency in Hz (default `16_000.0`).
    pub mel_fmax: f64,
    /// Upper frequency cutoff in Hz above which sibilants bypass frequency warping (`4500.0`).
    pub sibilant_cutoff_hz: f64,
}

impl Default for PhraseSpliceOptions {
    fn default() -> Self {
        Self {
            coart_morph: true,
            mel_fmin: 40.0,
            mel_fmax: 16_000.0,
            sibilant_cutoff_hz: DEFAULT_SIBILANT_CUTOFF_HZ,
        }
    }
}

impl PhraseSpliceOptions {
    /// Builds `PhraseSpliceOptions` with `coart_morph` toggled and default Mel bounds.
    #[inline]
    pub fn with_coart_morph(coart_morph: bool) -> Self {
        Self {
            coart_morph,
            ..Self::default()
        }
    }
}

/// Builds continuous spliced Mel spectrogram `[n_mels, total_frames]` and F0 curve `[total_frames]`
/// across the phrase timeline, with `PHRASE_PAD_FRAMES` context padding on both ends.
///
/// Returns `None` when the phrase contains zero `MelNote` entries or zero samples.
pub fn build_spliced_phrase_mel_and_f0(
    layout: &PhraseLayout,
    n_mels: usize,
    hop_size: usize,
    sample_rate: u32,
) -> Option<SplicedPhraseExcitation> {
    build_spliced_phrase_mel_and_f0_with_options(
        layout,
        n_mels,
        hop_size,
        sample_rate,
        PhraseSpliceOptions::default(),
    )
}

/// Builds continuous spliced Mel spectrogram `[n_mels, total_frames]` and F0 curve `[total_frames]`
/// across the phrase timeline with explicit [`PhraseSpliceOptions`].
pub fn build_spliced_phrase_mel_and_f0_with_options(
    layout: &PhraseLayout,
    n_mels: usize,
    hop_size: usize,
    sample_rate: u32,
    options: PhraseSpliceOptions,
) -> Option<SplicedPhraseExcitation> {
    if n_mels == 0 || hop_size == 0 || sample_rate == 0 || layout.total_samples == 0 {
        return None;
    }

    struct ActiveMelEntry<'a> {
        span_idx: usize,
        slice: &'a PhraseNoteMelSlice,
        is_head: bool,
        is_tail: bool,
    }

    let mel_indices: Vec<usize> = layout
        .spans
        .iter()
        .enumerate()
        .filter(|(_, sp)| {
            sp.is_mel_note && sp.dur_ms > 0.0 && matches!(&layout.items[sp.item_index], PhraseTimelineItem::MelNote(s) if s.mel_render.ncols() > 0 && s.mel_render.nrows() == n_mels)
        })
        .map(|(idx, _)| idx)
        .collect();

    if mel_indices.is_empty() {
        return None;
    }

    let mut entries: Vec<ActiveMelEntry<'_>> = Vec::with_capacity(mel_indices.len());
    for &idx in &mel_indices {
        let sp = &layout.spans[idx];
        if let PhraseTimelineItem::MelNote(ref s) = layout.items[sp.item_index] {
            let (is_head, is_tail) = mel_island_head_tail(layout, &mel_indices, idx);
            entries.push(ActiveMelEntry {
                span_idx: idx,
                slice: s,
                is_head,
                is_tail,
            });
        }
    }

    // Canonical Mel excitation: Mel domain carries pure timbre at each note's normalized analysis
    // level (100% decoupled from sibling notes' volume/P/scale). All linear amplitude factors
    // (`1/scale`, post-vocoder `P` LUFS gain, `volume`) are applied in the post-vocoder waveform domain.
    let phrase_scale = 1.0_f64;

    let sr = sample_rate as f64;
    let thop_sec = hop_size as f64 / sr;
    let thop_ms = thop_sec * 1000.0;
    let active_frames = layout.total_samples.div_ceil(hop_size).max(1);
    let pad = PHRASE_PAD_FRAMES;
    let total_frames = pad + active_frames + pad;

    let mut mel_out = Array2::<f32>::from_elem((n_mels, total_frames), LOG_SILENCE_FLOOR);
    let mut style_ctrl_out = Array2::<f32>::zeros((5, total_frames));
    let mut gender_ctrl_out = vec![0.0_f32; total_frames];
    let mut raw_edit_active = vec![0.0_f32; active_frames];
    let mut overlap_boundary_active = vec![false; active_frames];
    let mut consonant_guard_active = vec![false; active_frames];
    let mut valid_anchor_core_active = vec![false; active_frames];
    let mut pitch_active = vec![69.0_f64; active_frames];
    let mut voiced_active = vec![false; active_frames];

    let mut note_lin_buf = vec![0.0_f32; n_mels];
    let mut coart_log_acc = vec![0.0_f32; n_mels];
    let mut coart_log_next = vec![0.0_f32; n_mels];
    let mut coart_power_buf = vec![0.0_f64; n_mels];
    let mut power_acc = vec![0.0_f64; n_mels];
    let coart_cfg = CoartConfig {
        n_mels,
        mel_fmin: options.mel_fmin,
        mel_fmax: options.mel_fmax,
        sibilant_cutoff_hz: options.sibilant_cutoff_hz,
        enabled: options.coart_morph,
    };

    // Temporary collection per frame: (entry_idx, src_pos_mel, src_pos_pit, raw_weight)
    let mut frame_hits: Vec<(usize, f64, f64, f64)> = Vec::with_capacity(4);
    let mut overlap_contributors: Vec<(usize, f64, f64)> = Vec::with_capacity(4);

    for f in 0..active_frames {
        let f_start_ms = f as f64 * thop_ms;
        let f_end_ms = (f + 1) as f64 * thop_ms;
        let t_ms = (f as f64 + 0.5) * thop_ms;
        frame_hits.clear();
        let mut raw_sum = 0.0_f64;

        for (ei, entry) in entries.iter().enumerate() {
            let sp = &layout.spans[entry.span_idx];
            if t_ms >= sp.start_ms && t_ms <= sp.end_ms {
                let pos_ms = (t_ms - sp.start_ms).clamp(0.0, sp.dur_ms);
                let w_raw = entry.slice.envelope.evaluate_mel_blend_weight(
                    pos_ms,
                    sp.dur_ms,
                    entry.is_head,
                    entry.is_tail,
                );
                let note_render_sec =
                    entry.slice.new_start_sec + (entry.slice.stp_ms + pos_ms) / 1000.0;
                // `mel_render[j]` is centered at `(j + 0.5) * thop_sec`, whereas `pitch_render[j]`
                // is sampled at `t_mel[j] = j * thop_sec`. Subtracting 0.5 aligns Mel frame centers
                // with single-note mode, eliminating the systematic hop/2 (~5.8 ms) timing advance.
                let src_pos_pit = note_render_sec / thop_sec;
                let src_pos_mel = src_pos_pit - 0.5;
                frame_hits.push((ei, src_pos_mel, src_pos_pit, w_raw));
                raw_sum += w_raw;
            } else if sp.dur_ms < thop_ms && sp.end_ms > f_start_ms && sp.start_ms < f_end_ms {
                let sample_t_ms = t_ms.clamp(sp.start_ms, sp.end_ms);
                let pos_ms = (sample_t_ms - sp.start_ms).clamp(0.0, sp.dur_ms);
                let overlap_frac = ((sp.end_ms.min(f_end_ms) - sp.start_ms.max(f_start_ms))
                    / thop_ms)
                    .clamp(0.05, 1.0);
                let w_raw = entry.slice.envelope.evaluate_mel_blend_weight(
                    pos_ms,
                    sp.dur_ms,
                    entry.is_head,
                    entry.is_tail,
                ) * overlap_frac;
                let note_render_sec =
                    entry.slice.new_start_sec + (entry.slice.stp_ms + pos_ms) / 1000.0;
                let src_pos_pit = note_render_sec / thop_sec;
                let src_pos_mel = src_pos_pit - 0.5;
                frame_hits.push((ei, src_pos_mel, src_pos_pit, w_raw));
                raw_sum += w_raw;
            }
        }

        if frame_hits.is_empty() {
            continue;
        }

        voiced_active[f] = true;
        power_acc.fill(0.0);

        // When all raw weights vanish simultaneously (e.g. dual-zero envelope boundary), pick the
        // nearest span center as a deterministic one-hot prior rather than jumping to 1/N uniform.
        let zero_prior_ei = if raw_sum <= 1e-9 {
            frame_hits
                .iter()
                .map(|&(ei, _, _, _)| {
                    let sp = &layout.spans[entries[ei].span_idx];
                    let mid = 0.5 * (sp.start_ms + sp.end_ms);
                    (ei, (t_ms - mid).abs())
                })
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(ei, _)| ei)
        } else {
            None
        };
        let inv_denom = if zero_prior_ei.is_some() {
            1.0
        } else {
            1.0 / raw_sum
        };

        let mut min_p = f64::INFINITY;
        let mut max_p = f64::NEG_INFINITY;
        let mut hit_pitches: SmallPitchBuf = SmallPitchBuf::new();
        let mut style_acc = [0.0_f64; 5];
        let mut gender_acc = 0.0_f64;
        let mut active_contributors = 0usize;
        let mut sustain_weight_acc = 0.0_f64;
        let mut has_consonant_attack = false;
        let mut coart_consonant_guard = 1.0_f64;
        let mut in_clean_anchor_core = false;
        overlap_contributors.clear();

        for &(ei, src_pos_mel, src_pos_pit, w_raw) in &frame_hits {
            let w = match zero_prior_ei {
                Some(winner) => {
                    if ei == winner {
                        1.0
                    } else {
                        0.0
                    }
                }
                None => w_raw * inv_denom,
            };
            if w <= 1e-12 {
                continue;
            }
            active_contributors += 1;
            if options.coart_morph {
                overlap_contributors.push((ei, src_pos_mel, w));
            }
            let entry = &entries[ei];
            let note_t_sec = src_pos_pit * thop_sec;
            // Protect voicebank fixed-consonant onset region (`t < anchor_start_sec - 10 ms`) from neural vowel smoothing!
            if w > 0.08 && note_t_sec + 0.010 < entry.slice.anchor_start_sec {
                has_consonant_attack = true;
            }
            // Smoothly gate out 1D OT formant morphing across fixed consonant/nasal attacks
            // (`[anchor_start_sec - 10 ms .. anchor_start_sec + 10 ms]`) while keeping pure
            // vowel-to-vowel overlaps (`anchor_start_sec == new_start_sec`) at full strength.
            if w > 0.02
                && entry.slice.anchor_start_sec > entry.slice.new_start_sec + 1.0e-4
                && note_t_sec < entry.slice.anchor_start_sec + 0.010
            {
                let t_fade =
                    ((note_t_sec - (entry.slice.anchor_start_sec - 0.010)) / 0.020).clamp(0.0, 1.0);
                let local_allow = t_fade * t_fade * (3.0 - 2.0 * t_fade);
                coart_consonant_guard = coart_consonant_guard.min(local_allow);
            }
            if w > 0.85
                && note_t_sec >= entry.slice.anchor_start_sec
                && note_t_sec <= entry.slice.anchor_end_sec + 0.5 * thop_sec
            {
                in_clean_anchor_core = true;
            }
            for (c_idx, acc_slot) in style_acc.iter_mut().enumerate() {
                *acc_slot += w * (entry.slice.style_ctrl[c_idx] as f64);
            }
            gender_acc += w * (entry.slice.gender_ctrl as f64);
            if let Some(edit_s) = entry.slice.sustain_edit_start_sec {
                if note_t_sec >= edit_s {
                    sustain_weight_acc += w;
                }
            }
            sample_mel_column(&entry.slice.mel_render, src_pos_mel, &mut note_lin_buf);
            for m in 0..n_mels {
                let lin = note_lin_buf[m] as f64;
                power_acc[m] += w * lin * lin;
            }
            let p_k = sample_pitch_at(&entry.slice.pitch_render, src_pos_pit);
            if p_k < min_p {
                min_p = p_k;
            }
            if p_k > max_p {
                max_p = p_k;
            }
            hit_pitches.push((w, p_k));
        }

        if options.coart_morph
            && !has_consonant_attack
            && coart_consonant_guard > 1.0e-6
            && overlap_contributors.len() >= 2
        {
            let (ei0, pos0, mut w_sum) = overlap_contributors[0];
            sample_log_mel_column(&entries[ei0].slice.mel_render, pos0, &mut coart_log_acc);
            for &(ei_k, pos_k, w_k) in &overlap_contributors[1..] {
                sample_log_mel_column(&entries[ei_k].slice.mel_render, pos_k, &mut coart_log_next);
                let pair_total = (w_sum + w_k).max(1.0e-18);
                let tau = (w_k / pair_total).clamp(0.0, 1.0);
                morph_mel_power_into(
                    &coart_log_acc,
                    &coart_log_next,
                    tau,
                    &coart_cfg,
                    &mut coart_power_buf,
                );
                for (dst, &p) in coart_log_acc.iter_mut().zip(coart_power_buf.iter()) {
                    *dst = (0.5 * p.max(1.0e-60).ln()) as f32;
                }
                w_sum = pair_total;
            }
            // Scale by `w_sum` (typically `1.0` after partition-of-unity normalization).
            if (w_sum - 1.0).abs() > 1.0e-12 {
                for p in &mut coart_power_buf {
                    *p *= w_sum;
                }
            }
            if coart_consonant_guard >= 1.0 - 1.0e-6 {
                power_acc.copy_from_slice(&coart_power_buf);
            } else {
                for (dst, &p_ot) in power_acc.iter_mut().zip(coart_power_buf.iter()) {
                    *dst = (1.0 - coart_consonant_guard) * (*dst) + coart_consonant_guard * p_ot;
                }
            }
        }

        // Sharpen overlap F0 handover (`w^4`) whenever overlapping notes diverge by > 50 cents
        // (e.g. flat/per-note pitch jumps or vocal-fry jitter vs straight pitch), preventing slow
        // unintended 60 ms glissandos while keeping global OpenUtau pitch curves (`<= 50 cents`) linear.
        let sharpen_f0 = hit_pitches.len() > 1 && (max_p - min_p) > 0.5;
        let pitch_val = if sharpen_f0 {
            let mut wp_num = 0.0_f64;
            let mut wp_den = 0.0_f64;
            for (w, p_k) in hit_pitches.as_slice() {
                let wp = w.powi(4);
                wp_num += wp * p_k;
                wp_den += wp;
            }
            if wp_den > 1e-18 {
                wp_num / wp_den
            } else {
                hit_pitches.as_slice()[0].1
            }
        } else {
            hit_pitches.as_slice().iter().map(|&(w, p)| w * p).sum()
        };

        let dst_col = pad + f;
        for m in 0..n_mels {
            let amp = power_acc[m].max(0.0).sqrt().max(MIN_LINEAR_AMP as f64) as f32;
            mel_out[[m, dst_col]] = amp.ln();
        }
        for (c_idx, &val) in style_acc.iter().enumerate() {
            style_ctrl_out[[c_idx, dst_col]] = val as f32;
        }
        gender_ctrl_out[dst_col] = gender_acc as f32;
        if has_consonant_attack {
            consonant_guard_active[f] = true;
        } else if in_clean_anchor_core && active_contributors == 1 {
            valid_anchor_core_active[f] = true;
        }
        if active_contributors > 1 && !has_consonant_attack {
            overlap_boundary_active[f] = true;
            raw_edit_active[f] = 1.0;
        } else if sustain_weight_acc > 0.5 && !has_consonant_attack {
            raw_edit_active[f] = 1.0;
        }
        pitch_active[f] = pitch_val;
    }

    // Also mark butt-joined vowel-to-vowel legato transitions (ovr_ms == 0 where adjacent MelNote spans touch without intervening Silence/DirectAudio)
    for pair in mel_indices.windows(2) {
        if pair[1] != pair[0] + 1 {
            continue;
        }
        let sp_a = &layout.spans[pair[0]];
        let sp_b = &layout.spans[pair[1]];
        if (sp_b.start_ms - sp_a.end_ms).abs() <= thop_ms * 1.1 {
            let jb = ((sp_b.start_ms / thop_ms).round() as isize)
                .clamp(0, active_frames as isize - 1) as usize;
            if !consonant_guard_active[jb] {
                overlap_boundary_active[jb] = true;
            }
        }
    }
    // Dilate vowel-to-vowel coarticulation transition regions by +/- 2 frames (~23 ms) while respecting consonant guard
    for (f, &is_ov) in overlap_boundary_active.iter().enumerate() {
        if is_ov {
            let lo = f.saturating_sub(2);
            let hi = (f + 2).min(active_frames - 1);
            for idx in lo..=hi {
                if voiced_active[idx] && !consonant_guard_active[idx] {
                    raw_edit_active[idx] = 1.0;
                }
            }
        }
    }

    // Smooth edit_mask edges with 3-frame Hann ramp (matching V100 `_smooth_mask_1d(ramp=3)`)
    let mut edit_mask = vec![0.0_f32; total_frames];
    const HANN_7: [f32; 7] = [0.0, 0.0732233, 0.25, 0.3535534, 0.25, 0.0732233, 0.0];
    for f in 0..active_frames {
        if !voiced_active[f] {
            continue;
        }
        let mut sm = 0.0_f32;
        for (k, &hk) in HANN_7.iter().enumerate() {
            let idx = (f as isize + k as isize - 3).clamp(0, active_frames as isize - 1) as usize;
            sm += raw_edit_active[idx] * hk;
        }
        edit_mask[pad + f] = (raw_edit_active[f] * 0.85).max(sm).clamp(0.0, 1.0);
    }

    let mut anchor_mask = vec![0.0_f32; total_frames];
    for (f, &is_voiced) in voiced_active.iter().enumerate() {
        let col = pad + f;
        if is_voiced && valid_anchor_core_active[f] && edit_mask[col] < 0.03 {
            anchor_mask[col] = 1.0;
        }
    }
    // Fallback if all notes had zero-length anchor spans: use non-consonant unedited voiced frames
    if !anchor_mask.iter().any(|&a| a > 0.5) {
        for (f, &is_voiced) in voiced_active.iter().enumerate() {
            let col = pad + f;
            if is_voiced && !consonant_guard_active[f] && edit_mask[col] < 0.03 {
                anchor_mask[col] = 1.0;
            }
        }
    }

    // Apply same-source/voiced-legato slur PCHIP expression spline coalescing and `Hd` dynamic
    // expression coupling (strictly zero-op / bit-identical when Hd == 0 and no slur steps vary).
    let island_ht: Vec<(bool, bool)> = entries.iter().map(|e| (e.is_head, e.is_tail)).collect();
    apply_phrase_dynamic_expressions(
        layout,
        &mel_indices,
        &island_ht,
        &pitch_active,
        &voiced_active,
        &mut style_ctrl_out,
        &mut gender_ctrl_out,
        pad,
        active_frames,
        hop_size,
        sample_rate,
    );

    // Replicate edge style & gender controls across front and tail context pad frames
    for p in 0..pad {
        for c_idx in 0..5 {
            style_ctrl_out[[c_idx, p]] = style_ctrl_out[[c_idx, pad]];
        }
        gender_ctrl_out[p] = gender_ctrl_out[pad];
    }
    for q in 0..pad {
        let dst_col = pad + active_frames + q;
        let last_col = pad + active_frames - 1;
        for c_idx in 0..5 {
            style_ctrl_out[[c_idx, dst_col]] = style_ctrl_out[[c_idx, last_col]];
        }
        gender_ctrl_out[dst_col] = gender_ctrl_out[last_col];
    }

    // 2-frame spectral taper into true silent Rest gaps around voiced islands.
    for f in 0..active_frames {
        if !voiced_active[f] {
            continue;
        }
        let col = pad + f;
        if f > 0 && !voiced_active[f - 1] {
            let gap_left_1 = col - 1;
            for m in 0..n_mels {
                let edge_lin = mel_out[[m, col]].exp() as f64;
                let tapered_1 = (edge_lin * 0.33).max(MIN_LINEAR_AMP as f64) as f32;
                mel_out[[m, gap_left_1]] = mel_out[[m, gap_left_1]].max(tapered_1.ln());
            }
            if f > 1 && !voiced_active[f - 2] {
                let gap_left_2 = col - 2;
                for m in 0..n_mels {
                    let edge_lin = mel_out[[m, col]].exp() as f64;
                    let tapered_2 = (edge_lin * 0.10).max(MIN_LINEAR_AMP as f64) as f32;
                    mel_out[[m, gap_left_2]] = mel_out[[m, gap_left_2]].max(tapered_2.ln());
                }
            }
        }
        if f + 1 < active_frames && !voiced_active[f + 1] {
            let gap_right_1 = col + 1;
            for m in 0..n_mels {
                let edge_lin = mel_out[[m, col]].exp() as f64;
                let tapered_1 = (edge_lin * 0.33).max(MIN_LINEAR_AMP as f64) as f32;
                mel_out[[m, gap_right_1]] = mel_out[[m, gap_right_1]].max(tapered_1.ln());
            }
            if f + 2 < active_frames && !voiced_active[f + 2] {
                let gap_right_2 = col + 2;
                for m in 0..n_mels {
                    let edge_lin = mel_out[[m, col]].exp() as f64;
                    let tapered_2 = (edge_lin * 0.10).max(MIN_LINEAR_AMP as f64) as f32;
                    mel_out[[m, gap_right_2]] = mel_out[[m, gap_right_2]].max(tapered_2.ln());
                }
            }
        }
    }

    bridge_silence_pitches(&mut pitch_active, &voiced_active);

    // Front PHRASE_PAD_FRAMES: pull real pre-onset Mel from first MelNote when available, else edge repeat.
    let head_entry = &entries[0];
    let head_span = &layout.spans[head_entry.span_idx];
    for p in 0..pad {
        let t_ms = 0.5 * thop_ms - ((pad - p) as f64) * thop_ms;
        if head_span.start_ms <= thop_ms {
            let pos_ms = t_ms - head_span.start_ms;
            let src_pos_mel = (head_entry.slice.new_start_sec
                + (head_entry.slice.stp_ms + pos_ms) / 1000.0)
                / thop_sec
                - 0.5;
            sample_mel_column(&head_entry.slice.mel_render, src_pos_mel, &mut note_lin_buf);
            for m in 0..n_mels {
                let amp = (note_lin_buf[m] as f64).max(MIN_LINEAR_AMP as f64) as f32;
                mel_out[[m, p]] = amp.ln();
            }
        } else {
            // Leading gap before first MelNote: repeat frame 0 floor
            for m in 0..n_mels {
                mel_out[[m, p]] = mel_out[[m, pad]];
            }
        }
    }

    // Tail PHRASE_PAD_FRAMES: pull real post-offset Mel from the MelNote reaching latest `end_ms`.
    let tail_entry = entries
        .iter()
        .max_by(|a, b| {
            layout.spans[a.span_idx]
                .end_ms
                .total_cmp(&layout.spans[b.span_idx].end_ms)
        })
        .unwrap();
    let tail_span = &layout.spans[tail_entry.span_idx];
    for q in 0..pad {
        let f = active_frames + q;
        let dst_col = pad + f;
        let t_ms = (f as f64 + 0.5) * thop_ms;
        if tail_span.end_ms + thop_ms >= layout.total_duration_ms {
            let pos_ms = t_ms - tail_span.start_ms;
            let src_pos_mel = (tail_entry.slice.new_start_sec
                + (tail_entry.slice.stp_ms + pos_ms) / 1000.0)
                / thop_sec
                - 0.5;
            sample_mel_column(&tail_entry.slice.mel_render, src_pos_mel, &mut note_lin_buf);
            for m in 0..n_mels {
                let amp = (note_lin_buf[m] as f64).max(MIN_LINEAR_AMP as f64) as f32;
                mel_out[[m, dst_col]] = amp.ln();
            }
        } else {
            let last_col = pad + active_frames - 1;
            for m in 0..n_mels {
                mel_out[[m, dst_col]] = mel_out[[m, last_col]];
            }
        }
    }

    // Build full F0 curve with damped tangent extrapolation across PHRASE_PAD_FRAMES.
    let mut f0_out = Vec::with_capacity(total_frames);
    let slope_front = if active_frames >= 2 {
        pitch_active[1] - pitch_active[0]
    } else {
        0.0
    };
    let slope_tail = if active_frames >= 2 {
        pitch_active[active_frames - 1] - pitch_active[active_frames - 2]
    } else {
        0.0
    };

    for p in 0..pad {
        let d = (pad - p) as f64;
        let midi = pitch_active[0] - (0.5 * slope_front * d).clamp(-2.0, 2.0);
        f0_out.push(midi_to_hz(midi) as f32);
    }
    for &midi in &pitch_active {
        f0_out.push(midi_to_hz(midi) as f32);
    }
    let last_pitch = pitch_active[active_frames - 1];
    for q in 0..pad {
        let d = (q + 1) as f64;
        let midi = last_pitch + (0.5 * slope_tail * d).clamp(-2.0, 2.0);
        f0_out.push(midi_to_hz(midi) as f32);
    }

    let crop_start = pad * hop_size;
    let crop_end = crop_start + layout.total_samples;

    Some(SplicedPhraseExcitation {
        mel: mel_out,
        f0: f0_out,
        phrase_scale,
        active_frames,
        crop_start,
        crop_end,
        style_ctrl: style_ctrl_out,
        gender_ctrl: gender_ctrl_out,
        edit_mask,
        anchor_mask,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_abs_diff_eq;

    fn make_constant_slice(
        n_mels: usize,
        n_frames: usize,
        log_val: f32,
        pitch_midi: f64,
        dur_ms: f64,
        envelope: WavtoolEnvelope,
    ) -> PhraseNoteMelSlice {
        PhraseNoteMelSlice {
            mel_render: Arc::new(Array2::from_elem((n_mels, n_frames), log_val)),
            pitch_render: Arc::new(vec![pitch_midi; n_frames]),
            new_start_sec: 0.0,
            new_end_sec: dur_ms / 1000.0,
            stp_ms: 0.0,
            dur_ms,
            envelope,
            scale: 1.0,
            p_gain: 1.0,
            volume: 100.0,
            style_ctrl: [0.0; 5],
            gender_ctrl: 0.0,
            anchor_start_sec: 0.0,
            anchor_end_sec: (dur_ms / 1000.0).min(0.25),
            sustain_edit_start_sec: None,
            dynamic_expr: 0.0,
            source_id: None,
        }
    }

    #[test]
    fn timeline_layout_tracks_overlap_and_silence_cursor() {
        let sr = 44100;
        let e1 = WavtoolEnvelope::default();
        let e2 = WavtoolEnvelope {
            ovr_ms: 50.0,
            ..WavtoolEnvelope::default()
        };
        let e3 = WavtoolEnvelope {
            ovr_ms: -20.0,
            ..WavtoolEnvelope::default()
        };

        let items = vec![
            PhraseTimelineItem::MelNote(make_constant_slice(4, 50, -1.0, 60.0, 500.0, e1)),
            PhraseTimelineItem::MelNote(make_constant_slice(4, 50, -1.0, 64.0, 400.0, e2)),
            PhraseTimelineItem::Silence {
                dur_ms: 100.0,
                ovr_ms: 0.0,
            },
            PhraseTimelineItem::MelNote(make_constant_slice(4, 50, -1.0, 67.0, 300.0, e3)),
        ];

        let layout = layout_phrase_timeline(&items, sr);
        assert_abs_diff_eq!(layout.spans[0].start_ms, 0.0, epsilon = 1e-9);
        assert_abs_diff_eq!(layout.spans[0].end_ms, 500.0, epsilon = 1e-9);
        assert_abs_diff_eq!(layout.spans[1].start_ms, 450.0, epsilon = 1e-9);
        assert_abs_diff_eq!(layout.spans[1].end_ms, 850.0, epsilon = 1e-9);
        assert_abs_diff_eq!(layout.spans[2].start_ms, 850.0, epsilon = 1e-9);
        assert_abs_diff_eq!(layout.spans[2].end_ms, 950.0, epsilon = 1e-9);
        // Negative overlap creates a gap: cursor 950 - (-20) = 970
        assert_abs_diff_eq!(layout.spans[3].start_ms, 970.0, epsilon = 1e-9);
        assert_abs_diff_eq!(layout.total_duration_ms, 1270.0, epsilon = 1e-9);
        assert_eq!(layout.total_samples, (1.270 * sr as f64).round() as usize);
    }

    #[test]
    fn equal_level_crossfade_preserves_constant_mel_without_dip_and_pads_context() {
        let sr = 44100u32;
        let hop = 512usize;
        let n_mels = 4usize;
        let log_v = -2.0_f32;

        let e1 = WavtoolEnvelope {
            p1_ms: 0.0,
            p2_ms: 10.0,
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
            p3_ms: 10.0,
            v1: 0.0,
            v2: 100.0,
            v3: 100.0,
            v4: 0.0,
            ovr_ms: 60.0,
            p4_ms: 0.0,
            p5_v5: None,
        };

        let items = vec![
            PhraseTimelineItem::MelNote(make_constant_slice(n_mels, 60, log_v, 60.0, 300.0, e1)),
            PhraseTimelineItem::MelNote(make_constant_slice(n_mels, 60, log_v, 72.0, 300.0, e2)),
        ];

        let layout = layout_phrase_timeline(&items, sr);
        let spliced = build_spliced_phrase_mel_and_f0(&layout, n_mels, hop, sr).unwrap();

        assert_eq!(spliced.crop_start, PHRASE_PAD_FRAMES * hop);
        assert_eq!(
            spliced.crop_end,
            PHRASE_PAD_FRAMES * hop + layout.total_samples
        );
        assert_eq!(spliced.mel.nrows(), n_mels);
        assert_eq!(
            spliced.mel.ncols(),
            PHRASE_PAD_FRAMES * 2 + spliced.active_frames
        );
        assert_eq!(spliced.f0.len(), spliced.mel.ncols());
        assert!(spliced.mel.iter().all(|v| v.is_finite()));
        assert!(spliced.f0.iter().all(|v| v.is_finite() && *v > 0.0));

        // Overlap is [240ms, 300ms], midpoint 270ms (frame index around 23)
        // Equal-amplitude note crossfade must stay exact at log_v (0.0 dB dip)
        for f in 0..spliced.active_frames {
            let val = spliced.mel[[0, PHRASE_PAD_FRAMES + f]];
            assert_abs_diff_eq!(val, log_v, epsilon = 1e-4);
        }

        // At frame center t_ms within [240ms, 300ms], large 12-semitone jump uses sharpened w^4 handover
        let mid_frame = ((270.0 / 1000.0) * (sr as f64) / (hop as f64)).floor() as usize;
        let t_mid_ms = (mid_frame as f64 + 0.5) * (hop as f64) * 1000.0 / (sr as f64);
        let alpha = (t_mid_ms - 240.0) / 60.0;
        let w1p = (1.0 - alpha).powi(4);
        let w2p = alpha.powi(4);
        let sharp_alpha = w2p / (w1p + w2p);
        let mid_hz = spliced.f0[PHRASE_PAD_FRAMES + mid_frame] as f64;
        let expected_mid_hz = midi_to_hz(60.0 + 12.0 * sharp_alpha);
        assert!(
            (mid_hz - expected_mid_hz).abs() < 1e-3,
            "mid_hz={mid_hz}, expected={expected_mid_hz}"
        );
    }

    #[test]
    fn real_front_and_tail_context_and_damped_f0_extrapolation_work() {
        let sr = 44100u32;
        let hop = 512usize;
        let n_mels = 4usize;
        let n_frames = 80usize;

        // Distinct Mel markers in front pre-onset (< frame 6) and post-end frames so we can verify real context reuse
        let mut mel = Array2::<f32>::from_elem((n_mels, n_frames), -1.0_f32);
        for j in 0..6 {
            mel.column_mut(j).fill(-0.5_f32);
        }
        let mut pitch = vec![60.0_f64; n_frames];
        // Rising pitch inside active region so front extrapolation dips gently below C4
        for (k, slot) in pitch[6..40].iter_mut().enumerate() {
            *slot = 60.0 + (k as f64) * 0.5;
        }
        pitch[40..].fill(77.0);

        let new_start_sec = 6.0 * (hop as f64) / (sr as f64);
        let dur_ms = 250.0;
        let slice = PhraseNoteMelSlice {
            mel_render: Arc::new(mel),
            pitch_render: Arc::new(pitch),
            new_start_sec,
            new_end_sec: new_start_sec + dur_ms / 1000.0,
            stp_ms: 0.0,
            dur_ms,
            envelope: WavtoolEnvelope::default(),
            scale: 0.5,
            p_gain: 1.0,
            volume: 100.0,
            style_ctrl: [0.0; 5],
            gender_ctrl: 0.0,
            anchor_start_sec: new_start_sec,
            anchor_end_sec: new_start_sec + 0.15,
            sustain_edit_start_sec: None,
            dynamic_expr: 0.0,
            source_id: None,
        };

        let layout = layout_phrase_timeline(&[PhraseTimelineItem::MelNote(slice)], sr);
        let spliced = build_spliced_phrase_mel_and_f0(&layout, n_mels, hop, sr).unwrap();

        // Canonical Mel excitation: phrase_scale is strictly 1.0 (no cross-note Mel darkening)
        assert_abs_diff_eq!(spliced.phrase_scale, 1.0, epsilon = 1e-9);
        assert_abs_diff_eq!(
            spliced.mel[[0, PHRASE_PAD_FRAMES - 2]],
            -0.5,
            epsilon = 1e-4
        );

        // Front padded F0 slopes downward into C4 without crashing or diverging
        assert!(spliced.f0[0] < spliced.f0[PHRASE_PAD_FRAMES]);
        assert!(spliced.f0[0] as f64 >= midi_to_hz(58.0) - 1.0);
    }

    #[test]
    fn sub_hop_short_grace_note_is_voiced_not_silenced() {
        let sr = 44100u32;
        let hop = 512usize;
        let n_mels = 4usize;
        let log_v = -1.5_f32;
        // 4.0 ms sub-hop note sits completely inside [0, 11.61 ms] before frame 0 center (5.805 ms)
        let slice = make_constant_slice(n_mels, 20, log_v, 64.0, 4.0, WavtoolEnvelope::default());
        let layout = layout_phrase_timeline(&[PhraseTimelineItem::MelNote(slice)], sr);
        let spliced = build_spliced_phrase_mel_and_f0(&layout, n_mels, hop, sr).unwrap();

        let frame0_mel = spliced.mel[[0, PHRASE_PAD_FRAMES]];
        assert!(
            frame0_mel > LOG_SILENCE_FLOOR + 1.0,
            "sub-hop 4ms note was silenced: mel={frame0_mel}"
        );
        assert_abs_diff_eq!(frame0_mel, log_v, epsilon = 1e-4);
        assert_abs_diff_eq!(
            spliced.f0[PHRASE_PAD_FRAMES] as f64,
            midi_to_hz(64.0),
            epsilon = 1e-2
        );
    }

    #[test]
    fn mel_islands_separated_by_direct_audio_detect_per_island_head_and_tail() {
        let sr = 44100u32;
        let n_mels = 4usize;
        let env0 = WavtoolEnvelope {
            p3_ms: 40.0,
            v4: 0.0,
            ..WavtoolEnvelope::default()
        };
        let env1 = WavtoolEnvelope {
            p2_ms: 40.0,
            p3_ms: 40.0,
            v1: 0.0,
            v4: 0.0,
            ovr_ms: 40.0,
            ..WavtoolEnvelope::default()
        };
        let env2 = WavtoolEnvelope {
            p2_ms: 40.0,
            v1: 0.0,
            ovr_ms: 40.0,
            ..WavtoolEnvelope::default()
        };
        let s0 = make_constant_slice(n_mels, 60, -1.0, 60.0, 200.0, env0);
        let s2 = make_constant_slice(n_mels, 60, -1.0, 64.0, 200.0, env2);
        let layout = layout_phrase_timeline(
            &[
                PhraseTimelineItem::MelNote(s0),
                PhraseTimelineItem::DirectAudio {
                    dur_ms: 200.0,
                    envelope: env1,
                },
                PhraseTimelineItem::MelNote(s2),
            ],
            sr,
        );
        let mel_indices = vec![0usize, 2usize];
        assert_eq!(mel_island_head_tail(&layout, &mel_indices, 0), (true, true));
        assert_eq!(mel_island_head_tail(&layout, &mel_indices, 2), (true, true));
    }

    #[test]
    fn cross_note_coart_morph_glides_formant_in_phrase_overlap_and_preserves_legacy_when_disabled()
    {
        let sr = 44_100u32;
        let hop = 512usize;
        let n_mels = 128usize;
        let n_frames = 60usize;

        let mut mel_a = Array2::<f32>::from_elem((n_mels, n_frames), -8.0_f32);
        let mut mel_b = Array2::<f32>::from_elem((n_mels, n_frames), -8.0_f32);
        for m in 0..85 {
            let da = (m as f64 - 22.0) / 3.0;
            let db = (m as f64 - 58.0) / 3.0;
            let va = -8.0 + 7.5 * ((-0.5 * da * da).exp() as f32);
            let vb = -8.0 + 7.5 * ((-0.5 * db * db).exp() as f32);
            mel_a.row_mut(m).fill(va);
            mel_b.row_mut(m).fill(vb);
        }
        // Distinct sibilant content above 4.5 kHz (bin >= 85)
        mel_a.row_mut(96).fill(-1.0);
        mel_b.row_mut(112).fill(-1.0);

        let e1 = WavtoolEnvelope {
            p2_ms: 10.0,
            p3_ms: 80.0,
            v1: 0.0,
            v2: 100.0,
            v3: 100.0,
            v4: 0.0,
            ovr_ms: 0.0,
            ..WavtoolEnvelope::default()
        };
        let e2 = WavtoolEnvelope {
            p2_ms: 80.0,
            p3_ms: 10.0,
            v1: 0.0,
            v2: 100.0,
            v3: 100.0,
            v4: 0.0,
            ovr_ms: 80.0,
            ..WavtoolEnvelope::default()
        };

        let mut s1 = make_constant_slice(n_mels, n_frames, -8.0, 60.0, 300.0, e1);
        s1.mel_render = Arc::new(mel_a);
        let mut s2 = make_constant_slice(n_mels, n_frames, -8.0, 60.0, 300.0, e2);
        s2.mel_render = Arc::new(mel_b);

        let layout = layout_phrase_timeline(
            &[
                PhraseTimelineItem::MelNote(s1),
                PhraseTimelineItem::MelNote(s2),
            ],
            sr,
        );

        let morphed = build_spliced_phrase_mel_and_f0_with_options(
            &layout,
            n_mels,
            hop,
            sr,
            PhraseSpliceOptions::with_coart_morph(true),
        )
        .unwrap();
        let legacy = build_spliced_phrase_mel_and_f0_with_options(
            &layout,
            n_mels,
            hop,
            sr,
            PhraseSpliceOptions::with_coart_morph(false),
        )
        .unwrap();

        // Overlap is [220ms, 300ms], midpoint 260ms -> frame index ~22
        let mid_col = PHRASE_PAD_FRAMES + (((0.260 * sr as f64) / hop as f64).floor() as usize);

        let morphed_peak = (0..85)
            .max_by(|&a, &b| morphed.mel[[a, mid_col]].total_cmp(&morphed.mel[[b, mid_col]]))
            .unwrap();
        assert!(
            morphed_peak.abs_diff(40) <= 2,
            "expected overlap midpoint formant peak near bin 40, got {morphed_peak}"
        );
        assert!(
            morphed.mel[[40, mid_col]] > legacy.mel[[40, mid_col]] + 4.0,
            "coart morph should fill midpoint formant trajectory instead of bimodal dip"
        );

        // Sibilant bins (>= 85) match legacy constant-power crossfade identically
        for m in 85..n_mels {
            assert_abs_diff_eq!(
                morphed.mel[[m, mid_col]],
                legacy.mel[[m, mid_col]],
                epsilon = 1e-6
            );
        }

        // Non-overlap steady-state frames match legacy bit-for-bit
        let steady_col = PHRASE_PAD_FRAMES + 5;
        for m in 0..n_mels {
            assert_eq!(
                morphed.mel[[m, steady_col]].to_bits(),
                legacy.mel[[m, steady_col]].to_bits()
            );
        }

        // Fixed consonant attack (`anchor_start_sec = 0.12s > 0.08s` overlap) must bypass OT warping
        // and match standard constant-power crossfade identically inside the consonant onset.
        let mut s2_cons = match &layout.items[1] {
            PhraseTimelineItem::MelNote(s) => s.clone(),
            _ => unreachable!(),
        };
        s2_cons.anchor_start_sec = 0.12;
        s2_cons.anchor_end_sec = 0.25;
        let cons_layout = layout_phrase_timeline(
            &[
                layout.items[0].clone(),
                PhraseTimelineItem::MelNote(s2_cons),
            ],
            sr,
        );
        let morphed_cons = build_spliced_phrase_mel_and_f0_with_options(
            &cons_layout,
            n_mels,
            hop,
            sr,
            PhraseSpliceOptions::with_coart_morph(true),
        )
        .unwrap();
        let legacy_cons = build_spliced_phrase_mel_and_f0_with_options(
            &cons_layout,
            n_mels,
            hop,
            sr,
            PhraseSpliceOptions::with_coart_morph(false),
        )
        .unwrap();
        for m in 0..n_mels {
            assert_eq!(
                morphed_cons.mel[[m, mid_col]].to_bits(),
                legacy_cons.mel[[m, mid_col]].to_bits(),
                "consonant onset frame should match legacy crossfade bit-for-bit at bin {m}"
            );
        }
    }

    #[test]
    fn same_source_slur_pchip_coalescing_eliminates_steps_without_overshoot() {
        let sr = 44_100u32;
        let hop = 512usize;
        let n_mels = 4usize;

        let make_slur_note =
            |ht: f32, hg: f32, g: f32, ovr_ms: f64, src_id: Option<u64>| -> PhraseTimelineItem {
                let mut s = make_constant_slice(
                    n_mels,
                    60,
                    -1.5,
                    64.0,
                    300.0,
                    WavtoolEnvelope {
                        p2_ms: ovr_ms.max(10.0),
                        p3_ms: 50.0,
                        v1: 0.0,
                        v2: 100.0,
                        v3: 100.0,
                        v4: 0.0,
                        ovr_ms,
                        ..WavtoolEnvelope::default()
                    },
                );
                s.style_ctrl = [ht, 0.0, 0.0, 0.0, hg];
                s.gender_ctrl = g;
                s.source_id = src_id;
                PhraseTimelineItem::MelNote(s)
            };

        // 3-note stepped slur: Ht 0.0 -> 0.4 -> 0.8, HG 0.0 -> 0.2 -> 0.6, gender 0.0 -> -0.3 -> -0.7
        let items = vec![
            make_slur_note(0.0, 0.0, 0.0, 0.0, Some(0xCAFE_1234)),
            make_slur_note(0.4, 0.2, -0.3, 50.0, Some(0xCAFE_1234)),
            make_slur_note(0.8, 0.6, -0.7, 50.0, Some(0xCAFE_1234)),
        ];
        let layout = layout_phrase_timeline(&items, sr);
        let spliced = build_spliced_phrase_mel_and_f0(&layout, n_mels, hop, sr).unwrap();

        let pad = PHRASE_PAD_FRAMES;
        let act = spliced.active_frames;
        let mut prev_ht = spliced.style_ctrl[[0, pad]];
        let mut prev_hg = spliced.style_ctrl[[4, pad]];
        let mut prev_g = spliced.gender_ctrl[pad];

        for f in 0..act {
            let col = pad + f;
            let ht = spliced.style_ctrl[[0, col]];
            let hg = spliced.style_ctrl[[4, col]];
            let g = spliced.gender_ctrl[col];
            assert!((0.0..=0.8).contains(&ht), "Ht overshot [0, 0.8]: {ht}");
            assert!((0.0..=0.6).contains(&hg), "HG overshot [0, 0.6]: {hg}");
            assert!((-0.7..=0.0).contains(&g), "gender overshot [-0.7, 0]: {g}");
            assert!(
                ht + 1e-6 >= prev_ht,
                "Ht non-monotonic at f={f}: {ht} < {prev_ht}"
            );
            assert!(
                hg + 1e-6 >= prev_hg,
                "HG non-monotonic at f={f}: {hg} < {prev_hg}"
            );
            assert!(
                g - 1e-6 <= prev_g,
                "gender non-monotonic at f={f}: {g} > {prev_g}"
            );
            // Unvaried channels must remain exact 0.0
            assert_eq!(spliced.style_ctrl[[1, col]].to_bits(), 0.0_f32.to_bits());
            assert_eq!(spliced.style_ctrl[[2, col]].to_bits(), 0.0_f32.to_bits());
            assert_eq!(spliced.style_ctrl[[3, col]].to_bits(), 0.0_f32.to_bits());
            prev_ht = ht;
            prev_hg = hg;
            prev_g = g;
        }

        // Across Note 2's non-overlapped interior [310ms..490ms], PCHIP must glide continuously
        // rather than stalling on a flat 0.4 boxcar shelf!
        let thop_ms = (hop as f64) * 1000.0 / (sr as f64);
        let f_n2_early = ((320.0 / thop_ms).floor() as usize).min(act - 1);
        let f_n2_late = ((470.0 / thop_ms).floor() as usize).min(act - 1);
        let ht_early = spliced.style_ctrl[[0, pad + f_n2_early]];
        let ht_late = spliced.style_ctrl[[0, pad + f_n2_late]];
        assert!(
            ht_late - ht_early > 0.12,
            "Expected continuous PCHIP progression across Note 2 interior, got early={ht_early} late={ht_late}"
        );
    }

    #[test]
    fn phrase_hd_modulates_envelope_and_pitch_without_seam_dip_and_clamps_bounds() {
        let sr = 44_100u32;
        let hop = 512usize;
        let n_mels = 4usize;

        let mut s1 = make_constant_slice(
            n_mels,
            60,
            -1.5,
            60.0,
            320.0,
            WavtoolEnvelope {
                p1_ms: 0.0,
                p2_ms: 45.0,
                p3_ms: 60.0,
                v1: 0.0,
                v2: 100.0,
                v3: 100.0,
                v4: 0.0,
                ovr_ms: 0.0,
                p4_ms: 0.0,
                p5_v5: None,
            },
        );
        s1.dynamic_expr = 0.85;

        let mut s2 = make_constant_slice(
            n_mels,
            60,
            -1.5,
            72.0,
            320.0,
            WavtoolEnvelope {
                p1_ms: 0.0,
                p2_ms: 60.0,
                p3_ms: 55.0,
                v1: 0.0,
                v2: 135.0,
                v3: 135.0,
                v4: 0.0,
                ovr_ms: 60.0,
                p4_ms: 0.0,
                p5_v5: None,
            },
        );
        s2.dynamic_expr = 0.85;

        let layout = layout_phrase_timeline(
            &[
                PhraseTimelineItem::MelNote(s1),
                PhraseTimelineItem::MelNote(s2),
            ],
            sr,
        );
        let spliced = build_spliced_phrase_mel_and_f0(&layout, n_mels, hop, sr).unwrap();
        let pad = PHRASE_PAD_FRAMES;
        let act = spliced.active_frames;

        // Soft outer attack (frame 0) vs loud high Note 2 core vs soft outer release (last frame)
        let f_high_core =
            ((420.0 * sr as f64 / (1000.0 * hop as f64)).floor() as usize).min(act - 1);
        let ht_atk = spliced.style_ctrl[[0, pad]];
        let hb_atk = spliced.style_ctrl[[3, pad]];
        let ht_peak = spliced.style_ctrl[[0, pad + f_high_core]];
        let hr_peak = spliced.style_ctrl[[2, pad + f_high_core]];
        let hb_peak = spliced.style_ctrl[[3, pad + f_high_core]];
        let hb_rel = spliced.style_ctrl[[3, pad + act - 1]];

        assert!(
            ht_atk < 0.0 && hb_atk > 0.08,
            "Soft attack should be breathy & lax: ht={ht_atk}, hb={hb_atk}"
        );
        assert!(
            ht_peak > 0.20 && hr_peak > 0.15 && hb_peak < -0.15,
            "Loud high peak should tighten & brighten: ht={ht_peak}, hr={hr_peak}, hb={hb_peak}"
        );
        assert!(
            hb_rel > 0.05,
            "Soft release should increase breathiness: hb={hb_rel}"
        );

        // Extreme base + Hd=1.0 must stay strictly clamped within [-1, 1] and [0, 1]
        let mut hot =
            make_constant_slice(n_mels, 40, -1.0, 84.0, 200.0, WavtoolEnvelope::default());
        hot.style_ctrl = [0.95, -0.98, 0.95, -0.95, 1.0];
        hot.dynamic_expr = 1.0;
        let hot_layout = layout_phrase_timeline(&[PhraseTimelineItem::MelNote(hot)], sr);
        let hot_spliced = build_spliced_phrase_mel_and_f0(&hot_layout, n_mels, hop, sr).unwrap();
        for col in 0..hot_spliced.style_ctrl.ncols() {
            for r in 0..4 {
                let v = hot_spliced.style_ctrl[[r, col]];
                assert!((-1.0..=1.0).contains(&v), "row {r} out of [-1, 1]: {v}");
            }
            let hg = hot_spliced.style_ctrl[[4, col]];
            assert!((0.0..=1.0).contains(&hg), "hg out of [0, 1]: {hg}");
        }
    }
}
