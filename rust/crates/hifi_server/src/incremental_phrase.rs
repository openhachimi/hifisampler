//! Sub-phrase dirty-frame incremental patch vocoding (`PhraseWaveformPatchCache`) and
//! phase-seamless NSF harmonic waveform stitching.
//!
//! `PC-NSF-HiFiGAN` has a bounded convolutional receptive field (`< 16` Mel frames at `hop_size = 512`),
//! while its internal `SineGen` integrates F0 phase starting from frame `0` of whatever sub-slice is
//! synthesized. When a user edits 1-2 notes of a multi-note phrase:
//! 1. **0 dirty frames**: skips `VocoderSession` completely (`0 ms` GPU inference) and reuses the cached
//!    raw vocoder waveform.
//! 2. **Localized dirty span(s)** (`< 65%` of total phrase frames including halo): expands coalesced dirty
//!    spans by `HALO_FRAMES = 28` (`RF_GUARD_FRAMES = 16` convolutional warm-up + `BLEND_FRAMES = 12`
//!    clean overlap), synthesizes only those 1-2 sub-slices, phase-aligns the NSF carrier inside the clean
//!    overlap zones via pitch-period-bounded normalized cross-correlation with parabolic sub-sample
//!    refinement (falling back to correlation-adaptive zero-lag raised-cosine crossfade when unvoiced),
//!    and splices seamlessly into a cloned waveform buffer without holding the cache mutex during ONNX runs.
//! 3. **Fallback**: runs full-phrase vocoding cleanly whenever frame count changes, dirty + halo ratio
//!    `>= 65%`, acoustic metadata changes, or `incremental_vocoder == false`.

use crate::phrase_mgr::normalize_path_key;
use ndarray::ArrayView2;
use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::{Arc, Mutex};

/// Convolutional receptive-field warm-up frames discarded at the outer edges of a sub-phrase patch.
pub const RF_GUARD_FRAMES: usize = 16;

/// Clean overlap frames (`12 * 512 = 6144` samples at 44.1 kHz) used for phase-locked raised-cosine blending.
pub const BLEND_FRAMES: usize = 12;

/// Total clean context halo frames prepended and appended around each dirty span (`16 + 12 = 28`).
pub const HALO_FRAMES: usize = RF_GUARD_FRAMES + BLEND_FRAMES;

/// Extra dirty-span expansion margin (in frames) applied when comparing pre-neural frame hashes
/// under `SustainCoart`, covering local convolutional receptive fields of `PitchFormant` /
/// `StyleAdapter` / `SustainCoart` around edited notes.
pub const NEURAL_RF_MARGIN_FRAMES: usize = 8;

/// Maximum number of coalesced sub-phrase patch windows synthesized per incremental render.
pub const MAX_PATCH_WINDOWS: usize = 2;

/// Maximum fraction of total phrase frames (`dirty + halo`) eligible for incremental patching (`< 0.65`).
pub const MAX_PATCH_COVERAGE_RATIO: f64 = 0.65;

/// Default maximum number of recent phrases retained in `PhraseWaveformPatchCache`.
pub const DEFAULT_MAX_CACHED_PHRASES: usize = 16;

/// Default maximum total RAM budget (`64 MiB`) across all cached raw phrase waveforms and frame hashes.
pub const DEFAULT_MAX_CACHE_BYTES: usize = 64 * 1024 * 1024;

/// Preferred minimum interior dirty width (in frames) when budget allows so any left-to-right phase lag
/// transition across pitch edits distributes imperceptibly (`< 1-2 cents`).
const PREFERRED_MIN_INTERIOR_FRAMES: usize = 16;

/// Minimum normalized cross-correlation required to apply sub-period voiced phase lag alignment.
const MIN_VOICED_PHASE_CORR: f64 = 0.55;

/// Minimum RMS amplitude required in both cached and patch blend windows before attempting voiced lag search.
const MIN_VOICED_RMS: f64 = 1.0e-4;

/// Outcome of a phrase vocoder execution pass for telemetry and testing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhraseVocodeOutcome {
    /// Full-phrase vocoder inference executed (`100%` of frames).
    FullVocode { total_frames: usize },
    /// Sub-phrase incremental patch vocoding executed on `1..=2` windows (`< 65%` of frames).
    IncrementalPatch {
        windows: usize,
        patched_frames: usize,
        total_frames: usize,
    },
    /// Exact 0-dirty-frame match; GPU vocoder bypassed completely (`0` frames synthesized).
    ExactCacheHit { total_frames: usize },
}

/// Planned sub-slice window `[patch_start..patch_end)` covering coalesced dirty frames `[dirty_start..dirty_end)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PatchWindow {
    pub dirty_start: usize,
    pub dirty_end: usize,
    pub patch_start: usize,
    pub patch_end: usize,
}

impl PatchWindow {
    #[inline]
    pub fn patch_frames(&self) -> usize {
        self.patch_end.saturating_sub(self.patch_start)
    }
}

/// Result of comparing previous and current per-frame 64-bit `(mel_col, f0)` hashes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PatchPlan {
    ExactHit,
    Incremental {
        windows: Vec<PatchWindow>,
        patched_frames: usize,
    },
    FullVocode,
}

#[inline]
fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0
    } else if v.is_nan() {
        0x7fc0_0000
    } else {
        v.to_bits()
    }
}

#[inline]
fn canonical_f64_bits(v: f64) -> u64 {
    if v == 0.0 {
        0
    } else if v.is_nan() {
        0x7ff8_0000_0000_0000
    } else {
        v.to_bits()
    }
}

#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Computes deterministic 64-bit hashes for each frame `(mel[:, t], f0[t])` across `0..total_frames`.
///
/// Traverses `mel` row-by-row for sequential cache-line locality on `[n_mels, total_frames]` matrices
/// and canonicalizes `-0.0` / `+0.0` so bit-equivalent excitations never trigger false dirty frames.
pub fn compute_frame_hashes(mel: ArrayView2<'_, f32>, f0: &[f32]) -> Vec<u64> {
    let (n_mels, total_frames) = mel.dim();
    let len = total_frames.min(f0.len());
    if len == 0 {
        return Vec::new();
    }

    let mut hashes = Vec::with_capacity(len);
    let seed = 0x9e37_79b9_7f4a_7c15_u64 ^ ((n_mels as u64) << 32);
    for &f0_val in &f0[..len] {
        let h0 = splitmix64(seed ^ (canonical_f32_bits(f0_val) as u64));
        hashes.push(h0);
    }

    for m in 0..n_mels {
        let row = mel.row(m);
        let bin_salt = ((m as u64).wrapping_add(1)).wrapping_mul(0x517c_c1b7_2722_0a95);
        for (h, &val) in hashes.iter_mut().zip(row.iter().take(len)) {
            let bits = (canonical_f32_bits(val) as u64) ^ bin_salt;
            *h = (h.rotate_left(11) ^ bits).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }

    for h in &mut hashes {
        *h = splitmix64(*h);
    }
    hashes
}

/// Computes deterministic 64-bit pre-neural frame hashes over `(mel, f0, style_ctrl, gender_ctrl,
/// edit_mask, anchor_mask, neural_mode_bits)` before `SustainCoart` runs.
///
/// `MelosSustainCoartNet` derives its flow seed from the global phrase Mel mean (`mel_coarse.mean()`),
/// which slightly perturbs every `edit_mask > 0` frame across the phrase when even a single note
/// changes. Hashing pre-neural conditioned frames cleanly isolates the edited note(s) so incremental
/// patch vocoding still hits on single-note edits instead of falling back to full-phrase vocoding.
pub fn compute_pre_neural_frame_hashes(
    mel: ArrayView2<'_, f32>,
    f0: &[f32],
    style_ctrl: ArrayView2<'_, f32>,
    gender_ctrl: &[f32],
    edit_mask: &[f32],
    anchor_mask: &[f32],
    neural_mode_bits: u8,
) -> Vec<u64> {
    let mut hashes = compute_frame_hashes(mel, f0);
    let len = hashes.len();
    if len == 0 {
        return hashes;
    }

    let mode_salt = splitmix64(0xd1b5_4a32_d192_ed03_u64 ^ (neural_mode_bits as u64));
    let (style_rows, style_cols) = style_ctrl.dim();
    for (t, h) in hashes.iter_mut().enumerate() {
        let mut acc = (*h) ^ mode_salt;
        let g_bits = gender_ctrl.get(t).copied().map_or(0, canonical_f32_bits) as u64;
        let e_bits = edit_mask.get(t).copied().map_or(0, canonical_f32_bits) as u64;
        let a_bits = anchor_mask.get(t).copied().map_or(0, canonical_f32_bits) as u64;
        acc = (acc.rotate_left(13) ^ (g_bits ^ 0x9e37_79b9_7f4a_7c15))
            .wrapping_mul(0x517c_c1b7_2722_0a95);
        acc = (acc.rotate_left(17) ^ (e_bits ^ 0xbf58_476d_1ce4_e5b9))
            .wrapping_mul(0x94d0_49bb_1331_11eb);
        acc = (acc.rotate_left(19) ^ (a_bits ^ 0x94d0_49bb_1331_11eb))
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
        if t < style_cols {
            for r in 0..style_rows {
                let s_bits = canonical_f32_bits(style_ctrl[[r, t]]) as u64;
                let row_salt = ((r as u64) + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                acc =
                    (acc.rotate_left(11) ^ (s_bits ^ row_salt)).wrapping_mul(0x517c_c1b7_2722_0a95);
            }
        }
        *h = splitmix64(acc);
    }
    hashes
}

fn build_windows_from_islands(
    raw_islands: &[(usize, usize)],
    total_frames: usize,
    min_interior: usize,
) -> Option<(Vec<PatchWindow>, usize)> {
    if raw_islands.is_empty() || total_frames == 0 {
        return None;
    }

    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(raw_islands.len());
    for &(d0, d1) in raw_islands {
        let width = d1.saturating_sub(d0);
        let (e0, e1) = if width < min_interior && total_frames > min_interior {
            let deficit = min_interior - width;
            let pad_l = deficit / 2;
            let pad_r = deficit - pad_l;
            let mut s0 = d0.saturating_sub(pad_l);
            let mut s1 = (d1 + pad_r).min(total_frames);
            if s1 - s0 < min_interior {
                if s0 == 0 {
                    s1 = min_interior.min(total_frames);
                } else if s1 == total_frames {
                    s0 = total_frames.saturating_sub(min_interior);
                }
            }
            (s0, s1)
        } else {
            (d0, d1)
        };
        spans.push((e0, e1));
    }

    // 1. Coalesce adjacent dirty islands separated by `<= 2 * HALO_FRAMES` so expanded `[patch_start..patch_end)`
    //    windows are strictly disjoint (`next.patch_start > prev.patch_end` or `==` if < 2*HALO).
    let mut coalesced: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    for (s0, s1) in spans {
        if let Some(last) = coalesced.last_mut() {
            if s0 <= last.1.saturating_add(2 * HALO_FRAMES) {
                last.1 = last.1.max(s1);
                continue;
            }
        }
        coalesced.push((s0, s1));
    }

    // 2. If more than `MAX_PATCH_WINDOWS` (2) islands remain, iteratively merge the closest adjacent pair.
    while coalesced.len() > MAX_PATCH_WINDOWS {
        let mut best_idx = 0usize;
        let mut best_gap = usize::MAX;
        for i in 0..(coalesced.len() - 1) {
            let gap = coalesced[i + 1].0.saturating_sub(coalesced[i].1);
            if gap < best_gap {
                best_gap = gap;
                best_idx = i;
            }
        }
        let merged_end = coalesced[best_idx + 1].1;
        coalesced[best_idx].1 = coalesced[best_idx].1.max(merged_end);
        coalesced.remove(best_idx + 1);
    }

    let mut windows = Vec::with_capacity(coalesced.len());
    let mut patched_frames = 0usize;
    for (dirty_start, dirty_end) in coalesced {
        let patch_start = dirty_start.saturating_sub(HALO_FRAMES);
        let patch_end = (dirty_end + HALO_FRAMES).min(total_frames);
        patched_frames += patch_end.saturating_sub(patch_start);
        windows.push(PatchWindow {
            dirty_start,
            dirty_end,
            patch_start,
            patch_end,
        });
    }

    let ratio = (patched_frames as f64) / (total_frames as f64);
    (ratio < MAX_PATCH_COVERAGE_RATIO).then_some((windows, patched_frames))
}

/// Plans exact cache reuse, `1..=2` coalesced sub-phrase patch windows, or full-phrase fallback.
pub fn plan_incremental_patches(prev_hashes: &[u64], new_hashes: &[u64]) -> PatchPlan {
    plan_incremental_patches_with_margin(prev_hashes, new_hashes, 0)
}

/// Plans incremental patch windows while optionally expanding each raw dirty island by
/// `dirty_margin_frames` on both sides (used when hashing pre-neural conditioned frames so
/// local neural convolutional receptive fields around edited notes are fully re-vocoded).
pub fn plan_incremental_patches_with_margin(
    prev_hashes: &[u64],
    new_hashes: &[u64],
    dirty_margin_frames: usize,
) -> PatchPlan {
    let total_frames = new_hashes.len();
    if total_frames == 0 || prev_hashes.len() != total_frames {
        return PatchPlan::FullVocode;
    }

    let mut raw_islands: Vec<(usize, usize)> = Vec::new();
    let mut t = 0usize;
    while t < total_frames {
        if prev_hashes[t] != new_hashes[t] {
            let start = t;
            t += 1;
            while t < total_frames && prev_hashes[t] != new_hashes[t] {
                t += 1;
            }
            let exp_start = start.saturating_sub(dirty_margin_frames);
            let exp_end = t.saturating_add(dirty_margin_frames).min(total_frames);
            if let Some(last) = raw_islands.last_mut() {
                if exp_start <= last.1 {
                    last.1 = last.1.max(exp_end);
                    continue;
                }
            }
            raw_islands.push((exp_start, exp_end));
        } else {
            t += 1;
        }
    }

    if raw_islands.is_empty() {
        return PatchPlan::ExactHit;
    }

    if let Some((windows, patched_frames)) =
        build_windows_from_islands(&raw_islands, total_frames, PREFERRED_MIN_INTERIOR_FRAMES)
    {
        return PatchPlan::Incremental {
            windows,
            patched_frames,
        };
    }

    if let Some((windows, patched_frames)) =
        build_windows_from_islands(&raw_islands, total_frames, 1)
    {
        return PatchPlan::Incremental {
            windows,
            patched_frames,
        };
    }

    PatchPlan::FullVocode
}

/// Extracts an optional OpenUtau hashed phrase lineage key `(normalized_parent, prefix)` for
/// `cat-<hex_hash>.wav` phrase outputs so OpenUtau edits that roll the cache filename hash in the
/// same `Cache/` folder still benefit from incremental patching without colliding distinct tracks.
fn extract_openutau_lineage_group(path: &Path) -> Option<(String, String)> {
    let stem = path.file_stem()?.to_str()?.trim();
    let stem_lower = stem.to_ascii_lowercase();
    let (prefix, hash_tail) = stem_lower.rsplit_once('-')?;
    if !prefix.starts_with("cat") {
        return None;
    }
    let is_hex_hash = hash_tail.len() >= 6 && hash_tail.bytes().all(|b| b.is_ascii_hexdigit());
    if !is_hex_hash {
        return None;
    }
    let parent_norm = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(normalize_path_key)
        .unwrap_or_default();
    Some((parent_norm, prefix.to_string()))
}

#[derive(Clone)]
struct PhraseCacheEntry {
    lineage_group: Option<(String, String)>,
    n_mels: usize,
    total_frames: usize,
    hop_size: usize,
    sample_rate: u32,
    phrase_scale_bits: u64,
    frame_hashes: Arc<Vec<u64>>,
    raw_waveform: Arc<Vec<f32>>,
    approx_bytes: usize,
}

impl PhraseCacheEntry {
    fn compute_bytes(key: &str, hashes_len: usize, wav_len: usize) -> usize {
        std::mem::size_of::<Self>()
            .saturating_add(key.len())
            .saturating_add(hashes_len.saturating_mul(std::mem::size_of::<u64>()))
            .saturating_add(wav_len.saturating_mul(std::mem::size_of::<f32>()))
    }

    #[inline]
    fn matches_meta(
        &self,
        n_mels: usize,
        total_frames: usize,
        hop_size: usize,
        sample_rate: u32,
        phrase_scale_bits: u64,
    ) -> bool {
        self.n_mels == n_mels
            && self.total_frames == total_frames
            && self.hop_size == hop_size
            && self.sample_rate == sample_rate
            && self.phrase_scale_bits == phrase_scale_bits
            && self.frame_hashes.len() == total_frames
            && self.raw_waveform.len() == total_frames.saturating_mul(hop_size)
    }
}

struct CacheInner {
    order: VecDeque<String>,
    map: HashMap<String, PhraseCacheEntry>,
    total_bytes: usize,
}

/// Thread-safe, bounded-RAM LRU cache (`<= 16` phrases, `<= 64 MiB`) storing conditioned per-frame
/// hashes and raw post-vocoder phrase waveforms for incremental sub-phrase patching.
pub struct PhraseWaveformPatchCache {
    max_entries: usize,
    max_bytes: usize,
    inner: Mutex<CacheInner>,
}

impl Default for PhraseWaveformPatchCache {
    fn default() -> Self {
        Self::with_limits(DEFAULT_MAX_CACHED_PHRASES, DEFAULT_MAX_CACHE_BYTES)
    }
}

impl PhraseWaveformPatchCache {
    pub fn with_limits(max_entries: usize, max_bytes: usize) -> Self {
        let cap = max_entries.max(1);
        Self {
            max_entries: cap,
            max_bytes,
            inner: Mutex::new(CacheInner {
                order: VecDeque::with_capacity(cap),
                map: HashMap::with_capacity(cap),
                total_bytes: 0,
            }),
        }
    }

    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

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

    pub fn total_bytes(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .total_bytes
    }

    pub fn clear(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.order.clear();
        guard.map.clear();
        guard.total_bytes = 0;
    }

    /// Snapshot a matching previous entry (`O(1)` `Arc` clone) without holding the mutex during DSP/GPU work.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn lookup_candidate(
        &self,
        output_path: &Path,
        n_mels: usize,
        total_frames: usize,
        hop_size: usize,
        sample_rate: u32,
        phrase_scale_bits: u64,
        new_hashes: &[u64],
    ) -> Option<(Arc<Vec<u64>>, Arc<Vec<f32>>)> {
        let exact_key = normalize_path_key(output_path);
        let lineage = extract_openutau_lineage_group(output_path);

        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = guard.map.get(&exact_key).cloned() {
            Self::touch_order(&mut guard.order, &exact_key);
            if existing.matches_meta(
                n_mels,
                total_frames,
                hop_size,
                sample_rate,
                phrase_scale_bits,
            ) {
                return Some((existing.frame_hashes, existing.raw_waveform));
            }
            // Exact track key matched, but length or config changed -> force clean full-phrase fallback!
            return None;
        }

        let target_lineage = lineage?;
        let mut best_key: Option<String> = None;
        let mut best_dirty_count = usize::MAX;

        // Iterate newest-first so ties prefer the most recently rendered phrase in the lineage.
        for k in guard.order.iter().rev() {
            let Some(cand) = guard.map.get(k) else {
                continue;
            };
            if cand.lineage_group.as_ref() != Some(&target_lineage) {
                continue;
            }
            if !cand.matches_meta(
                n_mels,
                total_frames,
                hop_size,
                sample_rate,
                phrase_scale_bits,
            ) {
                continue;
            }
            let dirty_count = cand
                .frame_hashes
                .iter()
                .zip(new_hashes.iter())
                .filter(|(a, b)| a != b)
                .count();
            if dirty_count < best_dirty_count {
                best_dirty_count = dirty_count;
                best_key = Some(k.clone());
                if dirty_count == 0 {
                    break;
                }
            }
        }

        if let Some(chosen_key) = best_key {
            if let Some(cand) = guard.map.get(&chosen_key).cloned() {
                Self::touch_order(&mut guard.order, &chosen_key);
                return Some((cand.frame_hashes, cand.raw_waveform));
            }
        }
        None
    }

    /// Attempts an instant `0`-dirty-frame exact cache hit against `new_hashes`, allowing callers
    /// to bypass upstream phrase neural hooks (`PitchFormant` / `SustainCoart` / `StyleAdapter`)
    /// as well as the vocoder when the entire conditioned phrase input is unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn try_exact_hit(
        &self,
        output_path: &Path,
        n_mels: usize,
        total_frames: usize,
        hop_size: usize,
        sample_rate: u32,
        phrase_scale: f64,
        new_hashes: &Arc<Vec<u64>>,
    ) -> Option<Vec<f32>> {
        if total_frames == 0 || hop_size == 0 || new_hashes.len() != total_frames {
            return None;
        }
        let phrase_scale_bits = canonical_f64_bits(phrase_scale);
        let (prev_hashes, prev_wav) = self.lookup_candidate(
            output_path,
            n_mels,
            total_frames,
            hop_size,
            sample_rate,
            phrase_scale_bits,
            new_hashes,
        )?;
        if matches!(
            plan_incremental_patches(&prev_hashes, new_hashes),
            PatchPlan::ExactHit
        ) {
            self.store_entry(
                output_path,
                n_mels,
                total_frames,
                hop_size,
                sample_rate,
                phrase_scale_bits,
                Arc::clone(new_hashes),
                Arc::clone(&prev_wav),
            );
            return Some((*prev_wav).clone());
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn store_entry(
        &self,
        output_path: &Path,
        n_mels: usize,
        total_frames: usize,
        hop_size: usize,
        sample_rate: u32,
        phrase_scale_bits: u64,
        frame_hashes: Arc<Vec<u64>>,
        raw_waveform: Arc<Vec<f32>>,
    ) {
        if self.max_bytes == 0 || total_frames == 0 || hop_size == 0 {
            return;
        }
        if raw_waveform.len() != total_frames.saturating_mul(hop_size)
            || frame_hashes.len() != total_frames
        {
            return;
        }

        let key = normalize_path_key(output_path);
        let approx_bytes =
            PhraseCacheEntry::compute_bytes(&key, frame_hashes.len(), raw_waveform.len());
        let lineage_group = extract_openutau_lineage_group(output_path);

        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(prev) = guard.map.remove(&key) {
            guard.total_bytes = guard.total_bytes.saturating_sub(prev.approx_bytes);
            if let Some(pos) = guard.order.iter().position(|k| k == &key) {
                guard.order.remove(pos);
            }
        }

        // Single phrase exceeding total cache RAM cap is skipped safely without thrashing existing entries.
        if approx_bytes > self.max_bytes {
            return;
        }

        while (!guard.map.is_empty())
            && (guard.map.len() >= self.max_entries
                || guard.total_bytes.saturating_add(approx_bytes) > self.max_bytes)
        {
            let Some(evicted_key) = guard.order.pop_front() else {
                break;
            };
            if let Some(evicted) = guard.map.remove(&evicted_key) {
                guard.total_bytes = guard.total_bytes.saturating_sub(evicted.approx_bytes);
            }
        }

        guard.total_bytes = guard.total_bytes.saturating_add(approx_bytes);
        guard.order.push_back(key.clone());
        guard.map.insert(
            key,
            PhraseCacheEntry {
                lineage_group,
                n_mels,
                total_frames,
                hop_size,
                sample_rate,
                phrase_scale_bits,
                frame_hashes,
                raw_waveform,
                approx_bytes,
            },
        );
    }

    fn touch_order(order: &mut VecDeque<String>, key: &str) {
        if let Some(pos) = order.iter().position(|k| k == key) {
            order.remove(pos);
        }
        order.push_back(key.to_string());
    }
}

/// Catmull-Rom 4-point $C^1$-continuous cubic Hermite interpolation at fractional sample index `pos`.
#[inline]
fn sample_cubic_hermite_clamped(buf: &[f32], pos: f64) -> f32 {
    if buf.is_empty() {
        return 0.0;
    }
    let max_idx = (buf.len() - 1) as isize;
    let rounded = pos.round();
    if (pos - rounded).abs() <= 1.0e-6 {
        let idx = (rounded as isize).clamp(0, max_idx) as usize;
        return buf[idx];
    }

    let i1 = pos.floor() as isize;
    let frac = pos - (i1 as f64);
    let at = |k: isize| -> f64 { buf[k.clamp(0, max_idx) as usize] as f64 };

    let y0 = at(i1 - 1);
    let y1 = at(i1);
    let y2 = at(i1 + 1);
    let y3 = at(i1 + 2);

    let c0 = y1;
    let c1 = 0.5 * (y2 - y0);
    let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
    (((c3 * frac + c2) * frac + c1) * frac + c0) as f32
}

#[derive(Debug, Clone, Copy)]
struct HaloPhaseAlignment {
    lag_samples: f64,
    period_samples: Option<f64>,
    effective_corr: f64,
}

/// Estimates local sub-period NSF carrier phase lag `lag_samples` (in `[-half_period, +half_period]`)
/// between `cached_wav` and `patch_wav` inside a clean halo sub-window `[corr_frame_start..corr_frame_end)`.
///
/// Sign convention: `patch_wav` is read at `local_sample + lag_samples` to align with `cached_wav[global_sample]`.
#[allow(clippy::too_many_arguments)]
fn estimate_clean_halo_phase_alignment(
    cached_wav: &[f32],
    patch_wav: &[f32],
    f0: &[f32],
    patch_start_frame: usize,
    corr_frame_start: usize,
    corr_frame_end: usize,
    hop_size: usize,
    sample_rate: u32,
) -> HaloPhaseAlignment {
    let neutral = HaloPhaseAlignment {
        lag_samples: 0.0,
        period_samples: None,
        effective_corr: 1.0,
    };
    if corr_frame_end <= corr_frame_start || corr_frame_start < patch_start_frame || hop_size == 0 {
        return neutral;
    }

    let global_s0 = corr_frame_start.saturating_mul(hop_size);
    let global_s1 = corr_frame_end.saturating_mul(hop_size);
    let local_s0 = (corr_frame_start - patch_start_frame).saturating_mul(hop_size);
    let win_len = global_s1.saturating_sub(global_s0);
    if win_len < 32
        || global_s1 > cached_wav.len()
        || local_s0.saturating_add(win_len) > patch_wav.len()
    {
        return neutral;
    }

    let c_slice = &cached_wav[global_s0..global_s1];
    let p_zero_slice = &patch_wav[local_s0..local_s0 + win_len];

    let rms = |s: &[f32]| -> f64 {
        let e: f64 = s.iter().map(|&v| (v as f64) * (v as f64)).sum();
        (e / (s.len() as f64)).sqrt()
    };
    let rms_c = rms(c_slice);
    let rms_p0 = rms(p_zero_slice);
    if rms_c < MIN_VOICED_RMS || rms_p0 < MIN_VOICED_RMS {
        return neutral;
    }

    // Balance factor in `[0, 1]`: approaches 1 when cached and patch have comparable non-silent energy,
    // preventing constant-power boost when one side is decaying to silence.
    let amp_balance =
        (2.0 * rms_c * rms_p0 / (rms_c * rms_c + rms_p0 * rms_p0 + 1.0e-18)).clamp(0.0, 1.0);

    let c_mean = c_slice.iter().map(|&v| v as f64).sum::<f64>() / (win_len as f64);
    let mut c_centered = Vec::with_capacity(win_len);
    let mut ec = 0.0_f64;
    for &v in c_slice {
        let d = (v as f64) - c_mean;
        ec += d * d;
        c_centered.push(d);
    }
    if ec <= 1.0e-12 {
        return neutral;
    }

    let eval_ncc_int = |lag: isize| -> Option<f64> {
        let base_isize = (local_s0 as isize) + lag;
        if base_isize < 2 {
            return None;
        }
        let base = base_isize as usize;
        if base.saturating_add(win_len).saturating_add(2) > patch_wav.len() {
            return None;
        }
        let p_slice = &patch_wav[base..base + win_len];
        let p_mean = p_slice.iter().map(|&v| v as f64).sum::<f64>() / (win_len as f64);
        let mut dot = 0.0_f64;
        let mut ep = 0.0_f64;
        for i in 0..win_len {
            let dp = (p_slice[i] as f64) - p_mean;
            dot += c_centered[i] * dp;
            ep += dp * dp;
        }
        let denom = (ec * ep).sqrt();
        if denom <= 1.0e-12 {
            Some(0.0)
        } else {
            Some((dot / denom).clamp(-1.0, 1.0))
        }
    };

    let corr_zero = eval_ncc_int(0).unwrap_or(0.0);

    // Measure local voiced pitch period from `f0[corr_frame_start..corr_frame_end]`.
    let f0_end = corr_frame_end.min(f0.len());
    let mut voiced_f0_sum = 0.0_f64;
    let mut voiced_f0_cnt = 0usize;
    for &hz in &f0[corr_frame_start.min(f0_end)..f0_end] {
        if hz.is_finite() && (35.0..=1600.0).contains(&hz) {
            voiced_f0_sum += hz as f64;
            voiced_f0_cnt += 1;
        }
    }

    if voiced_f0_cnt == 0 {
        let rho_zero = corr_zero.clamp(0.0, 1.0);
        return HaloPhaseAlignment {
            lag_samples: 0.0,
            period_samples: None,
            effective_corr: 1.0 - amp_balance * (1.0 - rho_zero),
        };
    }

    let mean_f0 = voiced_f0_sum / (voiced_f0_cnt as f64);
    let max_period_cap = (hop_size.saturating_mul(3)).max(64) as f64;
    let period = ((sample_rate.max(8000) as f64) / mean_f0).clamp(8.0, max_period_cap);
    let half_period = 0.5 * period;

    let max_search_lag = ((half_period.ceil() as isize) + 2)
        .min((local_s0 as isize).saturating_sub(4))
        .min(
            (patch_wav.len() as isize)
                .saturating_sub((local_s0 + win_len) as isize)
                .saturating_sub(4),
        );
    if max_search_lag < 1 {
        let rho_zero = corr_zero.clamp(0.0, 1.0);
        return HaloPhaseAlignment {
            lag_samples: 0.0,
            period_samples: Some(period),
            effective_corr: 1.0 - amp_balance * (1.0 - rho_zero),
        };
    }

    // Coarse search at stride 2, then fine search at stride 1 around the best integer lag.
    // Small tie-breaker (`1e-4 * |lag| / period`) prefers the shorter lag on exact periodic ties.
    let score_of = |lag: isize, r: f64| -> f64 { r - 1.0e-4 * ((lag.abs() as f64) / period) };

    let stride = 2isize;
    let mut best_coarse_lag = 0isize;
    let mut best_coarse_score = score_of(0, corr_zero);
    let mut lag = -max_search_lag;
    while lag <= max_search_lag {
        if let Some(r) = eval_ncc_int(lag) {
            let sc = score_of(lag, r);
            if sc > best_coarse_score {
                best_coarse_score = sc;
                best_coarse_lag = lag;
            }
        }
        lag += stride;
    }
    // Ensure outer endpoints are also checked when `max_search_lag` has odd parity.
    for edge_lag in [-max_search_lag, max_search_lag] {
        if let Some(r) = eval_ncc_int(edge_lag) {
            let sc = score_of(edge_lag, r);
            if sc > best_coarse_score {
                best_coarse_score = sc;
                best_coarse_lag = edge_lag;
            }
        }
    }

    let fine_lo = (best_coarse_lag - stride - 1).max(-max_search_lag);
    let fine_hi = (best_coarse_lag + stride + 1).min(max_search_lag);
    let mut best_int_lag = 0isize;
    let mut best_corr = corr_zero;
    let mut best_score = score_of(0, corr_zero);
    for l in fine_lo..=fine_hi {
        if let Some(r) = eval_ncc_int(l) {
            let sc = score_of(l, r);
            if sc > best_score {
                best_score = sc;
                best_corr = r;
                best_int_lag = l;
            }
        }
    }

    if best_corr < MIN_VOICED_PHASE_CORR {
        // Unvoiced / broadband stochastic noise (sibilants, breath): do NOT shift phase; use zero-lag
        // correlation-adaptive raised-cosine crossfade so noise energy has zero -3 dB dip!
        let rho_zero = corr_zero.clamp(0.0, 1.0);
        return HaloPhaseAlignment {
            lag_samples: 0.0,
            period_samples: None,
            effective_corr: 1.0 - amp_balance * (1.0 - rho_zero),
        };
    }

    // 3-point parabolic sub-sample peak refinement around `best_int_lag`, clamped strictly to `[-half_period, +half_period]`.
    let mut sub_delta = 0.0_f64;
    let mut refined_corr = best_corr;
    if let (Some(r_prev), Some(r_next)) = (
        eval_ncc_int(best_int_lag - 1),
        eval_ncc_int(best_int_lag + 1),
    ) {
        let denom = 2.0 * (r_prev - 2.0 * best_corr + r_next);
        if denom < -1.0e-9 {
            let d = ((r_prev - r_next) / denom).clamp(-0.5, 0.5);
            sub_delta = d;
            refined_corr = (best_corr - 0.125 * (r_prev - r_next) * d).clamp(-1.0, 1.0);
        }
    }

    let lag_clamped = ((best_int_lag as f64) + sub_delta).clamp(-half_period, half_period);
    let rho = refined_corr.clamp(0.0, 1.0);
    HaloPhaseAlignment {
        lag_samples: lag_clamped,
        period_samples: Some(period),
        effective_corr: 1.0 - amp_balance * (1.0 - rho),
    }
}

/// Checks whether shifting `right_lag` by `+-period_right` avoids a `+-half_period` branch-cut jump
/// relative to `left_lag` while preserving equivalent high cross-correlation inside the right clean halo.
#[allow(clippy::too_many_arguments)]
fn unwrap_right_lag_branch_cut(
    cached_wav: &[f32],
    patch_wav: &[f32],
    patch_start_frame: usize,
    corr_frame_start: usize,
    corr_frame_end: usize,
    hop_size: usize,
    left_align: HaloPhaseAlignment,
    right_align: HaloPhaseAlignment,
) -> HaloPhaseAlignment {
    let (Some(_period_l), Some(period_r)) = (left_align.period_samples, right_align.period_samples)
    else {
        return right_align;
    };
    let diff = right_align.lag_samples - left_align.lag_samples;
    if diff.abs() <= 0.5 * period_r {
        return right_align;
    }

    let candidate_lag = if diff > 0.0 {
        right_align.lag_samples - period_r
    } else {
        right_align.lag_samples + period_r
    };
    if (candidate_lag - left_align.lag_samples).abs() >= diff.abs() {
        return right_align;
    }

    // Ensure `candidate_lag` remains safely inside the right 16-frame RF_GUARD margin.
    let global_s0 = corr_frame_start.saturating_mul(hop_size);
    let global_s1 = corr_frame_end.saturating_mul(hop_size);
    let local_s0 = (corr_frame_start - patch_start_frame).saturating_mul(hop_size);
    let win_len = global_s1.saturating_sub(global_s0);
    let max_guard_samples = ((RF_GUARD_FRAMES.saturating_sub(2)) * hop_size) as f64;
    if candidate_lag.abs() > max_guard_samples || win_len < 32 {
        return right_align;
    }

    let cand_int = candidate_lag.round() as isize;
    let orig_int = right_align.lag_samples.round() as isize;
    let base_cand = (local_s0 as isize) + cand_int;
    let base_orig = (local_s0 as isize) + orig_int;
    if base_cand < 4
        || base_orig < 4
        || (base_cand as usize) + win_len + 4 > patch_wav.len()
        || (base_orig as usize) + win_len + 4 > patch_wav.len()
        || global_s1 > cached_wav.len()
    {
        return right_align;
    }

    let c_slice = &cached_wav[global_s0..global_s1];
    let ncc_at = |lag_i: isize| -> f64 {
        let b = ((local_s0 as isize) + lag_i) as usize;
        let p_slice = &patch_wav[b..b + win_len];
        let cm = c_slice.iter().map(|&v| v as f64).sum::<f64>() / (win_len as f64);
        let pm = p_slice.iter().map(|&v| v as f64).sum::<f64>() / (win_len as f64);
        let (mut dot, mut ec, mut ep) = (0.0_f64, 0.0_f64, 0.0_f64);
        for i in 0..win_len {
            let dc = (c_slice[i] as f64) - cm;
            let dp = (p_slice[i] as f64) - pm;
            dot += dc * dp;
            ec += dc * dc;
            ep += dp * dp;
        }
        let den = (ec * ep).sqrt();
        if den <= 1.0e-12 {
            0.0
        } else {
            dot / den
        }
    };

    let r_orig = ncc_at(orig_int);
    let r_cand = ncc_at(cand_int);
    if r_cand >= MIN_VOICED_PHASE_CORR && r_cand + 0.025 >= r_orig {
        HaloPhaseAlignment {
            lag_samples: candidate_lag,
            period_samples: right_align.period_samples,
            effective_corr: right_align.effective_corr,
        }
    } else {
        right_align
    }
}

/// Splices a synthesized sub-phrase `patch_wav` (`[patch_start..patch_end)`) into `dst_wav`
/// (`[0..total_frames * hop_size)`) with phase-locked raised-cosine blending inside the clean
/// `BLEND_FRAMES = 12` zones while discarding outer `RF_GUARD_FRAMES = 16` warm-up edges.
pub fn splice_patch_into_waveform(
    dst_wav: &mut [f32],
    patch_wav: &[f32],
    f0: &[f32],
    window: PatchWindow,
    total_frames: usize,
    hop_size: usize,
    sample_rate: u32,
) -> Result<(), String> {
    let patch_frames = window.patch_frames();
    let expected_total_samples = total_frames
        .checked_mul(hop_size)
        .ok_or_else(|| "Phrase sample count overflow".to_string())?;
    let expected_patch_samples = patch_frames
        .checked_mul(hop_size)
        .ok_or_else(|| "Patch sample count overflow".to_string())?;

    if dst_wav.len() != expected_total_samples {
        return Err(format!(
            "Destination waveform length {} does not match total_frames * hop_size ({})",
            dst_wav.len(),
            expected_total_samples
        ));
    }
    if patch_wav.len() != expected_patch_samples {
        return Err(format!(
            "Patch waveform length {} does not match patch_frames * hop_size ({})",
            patch_wav.len(),
            expected_patch_samples
        ));
    }
    if patch_frames == 0 {
        return Ok(());
    }

    let patch_global_s0 = window.patch_start * hop_size;
    let has_left_splice = window.patch_start > 0;
    let has_right_splice = window.patch_end < total_frames;

    // When `patch_start == 0`, the sub-patch starts at frame 0 with exact initial NSF phase 0,
    // so no left warm-up trim or crossfade is needed. Otherwise `dirty_start - patch_start == 28`
    // (`16` RF_GUARD + `12` BLEND).
    let (left_blend_f0, left_blend_f1, left_align) = if has_left_splice {
        let bf1 = window
            .dirty_start
            .max(window.patch_start + RF_GUARD_FRAMES + 1);
        let bf0 = bf1
            .saturating_sub(BLEND_FRAMES)
            .max(window.patch_start + RF_GUARD_FRAMES);
        // Analyze clean sub-window `[bf0 + 2 .. bf1 - 4)` (`6` frames = `3072` samples) centered
        // near the crossfade midpoint while `>= 4` frames clear of `dirty_start` and `>= 18` frames
        // past `patch_start`.
        let corr_f0 = (bf0 + 2).min(bf1.saturating_sub(1));
        let corr_f1 = bf1.saturating_sub(4).max(corr_f0 + 1).min(bf1);
        let align = estimate_clean_halo_phase_alignment(
            dst_wav,
            patch_wav,
            f0,
            window.patch_start,
            corr_f0,
            corr_f1,
            hop_size,
            sample_rate,
        );
        (bf0, bf1, align)
    } else {
        (
            0,
            0,
            HaloPhaseAlignment {
                lag_samples: 0.0,
                period_samples: None,
                effective_corr: 1.0,
            },
        )
    };

    let (right_blend_f0, right_blend_f1, right_align) = if has_right_splice {
        let max_rf_end = window.patch_end.saturating_sub(RF_GUARD_FRAMES);
        let bf0 = window
            .dirty_end
            .min(max_rf_end.saturating_sub(1))
            .max(left_blend_f1);
        let bf1 = (bf0 + BLEND_FRAMES).min(max_rf_end).max(bf0);
        let corr_f0 = (bf0 + 4).min(bf1.saturating_sub(1));
        let corr_f1 = (bf0 + 10).min(bf1).max(corr_f0 + 1);
        let raw_right = estimate_clean_halo_phase_alignment(
            dst_wav,
            patch_wav,
            f0,
            window.patch_start,
            corr_f0,
            corr_f1,
            hop_size,
            sample_rate,
        );
        let unwrapped_right = if has_left_splice {
            unwrap_right_lag_branch_cut(
                dst_wav,
                patch_wav,
                window.patch_start,
                corr_f0,
                corr_f1,
                hop_size,
                left_align,
                raw_right,
            )
        } else {
            raw_right
        };
        (bf0, bf1, unwrapped_right)
    } else {
        (
            total_frames,
            total_frames,
            HaloPhaseAlignment {
                lag_samples: 0.0,
                period_samples: None,
                effective_corr: 1.0,
            },
        )
    };

    let left_s0 = left_blend_f0 * hop_size;
    let left_s1 = left_blend_f1 * hop_size;
    let right_s0 = right_blend_f0 * hop_size;
    let right_s1 = right_blend_f1 * hop_size;

    let lag_l = left_align.lag_samples;
    let lag_r = right_align.lag_samples;

    // 1. Left clean blend zone `[left_s0 .. left_s1)`: constant phase lag `lag_l`, raised-cosine crossfade
    //    with correlation-adaptive constant-power compensation on unvoiced noise.
    if left_s1 > left_s0 {
        let blend_len = (left_s1 - left_s0) as f64;
        let rho = left_align.effective_corr.clamp(0.0, 1.0);
        for (offset, dst_slot) in dst_wav[left_s0..left_s1].iter_mut().enumerate() {
            let g = left_s0 + offset;
            let u = (offset as f64 + 0.5) / blend_len;
            let theta = std::f64::consts::FRAC_PI_2 * u;
            let w_patch_lin = theta.sin().powi(2);
            let w_cache_lin = 1.0 - w_patch_lin;
            let norm = 1.0
                / (w_cache_lin * w_cache_lin
                    + w_patch_lin * w_patch_lin
                    + 2.0 * rho * w_cache_lin * w_patch_lin)
                    .max(1.0e-12)
                    .sqrt();

            let local_pos = ((g - patch_global_s0) as f64) + lag_l;
            let p_val = sample_cubic_hermite_clamped(patch_wav, local_pos) as f64;
            let c_val = *dst_slot as f64;
            *dst_slot = ((c_val * w_cache_lin + p_val * w_patch_lin) * norm) as f32;
        }
    }

    // 2. Interior dirty zone `[left_s1 .. right_s0)`: weight = 1.0 on `patch_wav`, with $C^1$-smooth
    //    cubic Hermite (`3u^2 - 2u^3`, zero endpoint slope) lag transition from `lag_l` to `lag_r`.
    if right_s0 > left_s1 {
        let inner_len = (right_s0 - left_s1) as f64;
        let delta_lag = lag_r - lag_l;
        if delta_lag.abs() <= 1.0e-6 {
            for (offset, dst_slot) in dst_wav[left_s1..right_s0].iter_mut().enumerate() {
                let g = left_s1 + offset;
                let local_pos = ((g - patch_global_s0) as f64) + lag_l;
                *dst_slot = sample_cubic_hermite_clamped(patch_wav, local_pos);
            }
        } else {
            for (offset, dst_slot) in dst_wav[left_s1..right_s0].iter_mut().enumerate() {
                let g = left_s1 + offset;
                let u = (offset as f64 + 0.5) / inner_len;
                let s = u * u * (3.0 - 2.0 * u);
                let lag = lag_l + delta_lag * s;
                let local_pos = ((g - patch_global_s0) as f64) + lag;
                *dst_slot = sample_cubic_hermite_clamped(patch_wav, local_pos);
            }
        }
    }

    // 3. Right clean blend zone `[right_s0 .. right_s1)`: constant phase lag `lag_r`, raised-cosine fade-out.
    if right_s1 > right_s0 {
        let blend_len = (right_s1 - right_s0) as f64;
        let rho = right_align.effective_corr.clamp(0.0, 1.0);
        for (offset, dst_slot) in dst_wav[right_s0..right_s1].iter_mut().enumerate() {
            let g = right_s0 + offset;
            let u = (offset as f64 + 0.5) / blend_len;
            let theta = std::f64::consts::FRAC_PI_2 * u;
            let w_patch_lin = theta.cos().powi(2);
            let w_cache_lin = 1.0 - w_patch_lin;
            let norm = 1.0
                / (w_cache_lin * w_cache_lin
                    + w_patch_lin * w_patch_lin
                    + 2.0 * rho * w_cache_lin * w_patch_lin)
                    .max(1.0e-12)
                    .sqrt();

            let local_pos = ((g - patch_global_s0) as f64) + lag_r;
            let p_val = sample_cubic_hermite_clamped(patch_wav, local_pos) as f64;
            let c_val = *dst_slot as f64;
            *dst_slot = ((c_val * w_cache_lin + p_val * w_patch_lin) * norm) as f32;
        }
    }

    Ok(())
}

/// Per-call incremental vocoder context passed into phrase synthesis.
pub struct PhraseIncrementalContext<'a> {
    pub cache: &'a PhraseWaveformPatchCache,
    pub output_path: &'a Path,
    pub enabled: bool,
    pub outcome: &'a mut Option<PhraseVocodeOutcome>,
}

/// Executes full-phrase vocoding, 0-dirty-frame instant cache reuse, or sub-phrase incremental
/// patch vocoding + phase-seamless stitching on the final conditioned `(mel_vocode, f0_vocode)`.
///
/// Never holds the `PhraseWaveformPatchCache` mutex while invoking `run_vocoder`.
#[allow(clippy::too_many_arguments)]
pub fn synthesize_phrase_waveform_incremental<F>(
    cache: &PhraseWaveformPatchCache,
    output_path: &Path,
    enabled: bool,
    mel: ArrayView2<'_, f32>,
    f0: &[f32],
    hop_size: usize,
    sample_rate: u32,
    phrase_scale: f64,
    run_vocoder: F,
) -> Result<(Vec<f32>, PhraseVocodeOutcome), String>
where
    F: FnMut(ArrayView2<'_, f32>, &[f32]) -> Result<Vec<f32>, String>,
{
    synthesize_phrase_waveform_incremental_with_hashes(
        cache,
        output_path,
        enabled,
        mel,
        f0,
        None,
        0,
        hop_size,
        sample_rate,
        phrase_scale,
        run_vocoder,
    )
}

/// Variant of [`synthesize_phrase_waveform_incremental`] allowing callers to supply pre-neural
/// frame key hashes and a local receptive-field dirty expansion margin (`dirty_margin_frames`)
/// when a global-seed neural processor (`SustainCoart`) runs ahead of the vocoder.
#[allow(clippy::too_many_arguments)]
pub fn synthesize_phrase_waveform_incremental_with_hashes<F>(
    cache: &PhraseWaveformPatchCache,
    output_path: &Path,
    enabled: bool,
    mel: ArrayView2<'_, f32>,
    f0: &[f32],
    override_hashes: Option<Arc<Vec<u64>>>,
    dirty_margin_frames: usize,
    hop_size: usize,
    sample_rate: u32,
    phrase_scale: f64,
    mut run_vocoder: F,
) -> Result<(Vec<f32>, PhraseVocodeOutcome), String>
where
    F: FnMut(ArrayView2<'_, f32>, &[f32]) -> Result<Vec<f32>, String>,
{
    let (n_mels, total_frames) = mel.dim();
    if !enabled || total_frames == 0 || f0.len() != total_frames || hop_size == 0 {
        let wav = run_vocoder(mel, f0)?;
        return Ok((wav, PhraseVocodeOutcome::FullVocode { total_frames }));
    }

    let phrase_scale_bits = canonical_f64_bits(phrase_scale);
    let new_hashes = match override_hashes {
        Some(h) if h.len() == total_frames => h,
        _ => Arc::new(compute_frame_hashes(mel, f0)),
    };

    if let Some((prev_hashes, prev_wav)) = cache.lookup_candidate(
        output_path,
        n_mels,
        total_frames,
        hop_size,
        sample_rate,
        phrase_scale_bits,
        &new_hashes,
    ) {
        match plan_incremental_patches_with_margin(&prev_hashes, &new_hashes, dirty_margin_frames) {
            PatchPlan::ExactHit => {
                // Keep exact path key hot in LRU even when matched via OpenUtau `cat-<hash>` lineage.
                cache.store_entry(
                    output_path,
                    n_mels,
                    total_frames,
                    hop_size,
                    sample_rate,
                    phrase_scale_bits,
                    Arc::clone(&new_hashes),
                    Arc::clone(&prev_wav),
                );
                return Ok((
                    (*prev_wav).clone(),
                    PhraseVocodeOutcome::ExactCacheHit { total_frames },
                ));
            }
            PatchPlan::Incremental {
                windows,
                patched_frames,
            } => {
                let mut patched_buf = (*prev_wav).clone();
                let mut shape_ok = true;
                for win in &windows {
                    let sub_mel = mel.slice(ndarray::s![.., win.patch_start..win.patch_end]);
                    let sub_f0 = &f0[win.patch_start..win.patch_end];
                    let patch_wav = run_vocoder(sub_mel, sub_f0)?;
                    if splice_patch_into_waveform(
                        &mut patched_buf,
                        &patch_wav,
                        f0,
                        *win,
                        total_frames,
                        hop_size,
                        sample_rate,
                    )
                    .is_err()
                    {
                        shape_ok = false;
                        break;
                    }
                }

                if shape_ok {
                    let arc_wav = Arc::new(patched_buf.clone());
                    cache.store_entry(
                        output_path,
                        n_mels,
                        total_frames,
                        hop_size,
                        sample_rate,
                        phrase_scale_bits,
                        new_hashes,
                        arc_wav,
                    );
                    return Ok((
                        patched_buf,
                        PhraseVocodeOutcome::IncrementalPatch {
                            windows: windows.len(),
                            patched_frames,
                            total_frames,
                        },
                    ));
                }
            }
            PatchPlan::FullVocode => {}
        }
    }

    let full_wav = run_vocoder(mel, f0)?;
    if full_wav.len() == total_frames.saturating_mul(hop_size) {
        cache.store_entry(
            output_path,
            n_mels,
            total_frames,
            hop_size,
            sample_rate,
            phrase_scale_bits,
            new_hashes,
            Arc::new(full_wav.clone()),
        );
    }
    Ok((full_wav, PhraseVocodeOutcome::FullVocode { total_frames }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;
    use std::f64::consts::PI;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Deterministic PC-NSF-HiFiGAN emulator replicating:
    /// 1. Cumulative F0 phase integration starting at `phase = 0.0` at frame `0` of whatever slice is
    ///    passed (so any sub-patch starting at `patch_start > 0` exhibits real NSF carrier phase mismatch,
    ///    including worst-case 180° anti-phase!),
    /// 2. Multi-harmonic asymmetric vocal glottal waveform (`k = 1..=4` harmonics with non-zero harmonic
    ///    phases modulated by Mel formant bins), and
    /// 3. Bounded `+-8`-frame non-causal convolutional receptive field over Mel frames (so truncating Mel
    ///    without `RF_GUARD_FRAMES = 16` causes real convolutional edge distortion).
    struct SyntheticNsfConvVocoder {
        hop_size: usize,
        sample_rate: u32,
        calls: AtomicUsize,
        frames_synthesized: AtomicUsize,
    }

    impl SyntheticNsfConvVocoder {
        fn new(hop_size: usize, sample_rate: u32) -> Self {
            Self {
                hop_size,
                sample_rate,
                calls: AtomicUsize::new(0),
                frames_synthesized: AtomicUsize::new(0),
            }
        }

        fn reset_counters(&self) {
            self.calls.store(0, Ordering::SeqCst);
            self.frames_synthesized.store(0, Ordering::SeqCst);
        }

        fn synthesize(&self, mel: ArrayView2<'_, f32>, f0: &[f32]) -> Result<Vec<f32>, String> {
            let (n_mels, frames) = mel.dim();
            if frames != f0.len() {
                return Err("mel/f0 frame mismatch".into());
            }
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.frames_synthesized.fetch_add(frames, Ordering::SeqCst);

            // Non-causal 17-tap (`+-8` frames) Hann-weighted convolutional receptive field over 4 Mel bands
            const CONV_RADIUS: isize = 8;
            let mut band_envs = vec![[0.0_f64; 4]; frames];
            for (t, slot) in band_envs.iter_mut().enumerate() {
                let mut w_sum = 0.0_f64;
                let mut acc = [0.0_f64; 4];
                for dt in -CONV_RADIUS..=CONV_RADIUS {
                    let idx = (t as isize + dt).clamp(0, frames as isize - 1) as usize;
                    let w = 0.5 * (1.0 + (PI * (dt as f64) / ((CONV_RADIUS + 1) as f64)).cos());
                    w_sum += w;
                    for (b, b_acc) in acc.iter_mut().enumerate() {
                        let bin = ((b * 23 + 7) % n_mels.max(1)).min(n_mels.saturating_sub(1));
                        let amp = (mel[[bin, idx]].clamp(-12.0, 2.0) as f64).exp();
                        *b_acc += w * amp;
                    }
                }
                for (b_slot, &b_acc) in slot.iter_mut().zip(acc.iter()) {
                    *b_slot = b_acc / w_sum.max(1.0e-12);
                }
            }

            // NSF SineGen cumulative phase integration starting strictly from `0.0` at sub-slice frame 0!
            let sr = self.sample_rate as f64;
            let hop = self.hop_size;
            let total_samples = frames * hop;
            let mut out = Vec::with_capacity(total_samples);
            let mut phase_cycles = 0.0_f64;

            for i in 0..total_samples {
                let f_idx = i / hop;
                let frac = (i % hop) as f64 / (hop as f64);
                let next_idx = (f_idx + 1).min(frames - 1);
                let hz = (f0[f_idx] as f64) * (1.0 - frac) + (f0[next_idx] as f64) * frac;

                let mut env = [0.0_f64; 4];
                for (b, e_slot) in env.iter_mut().enumerate() {
                    *e_slot = band_envs[f_idx][b] * (1.0 - frac) + band_envs[next_idx][b] * frac;
                }

                if hz > 35.0 {
                    phase_cycles = (phase_cycles + hz / sr).rem_euclid(1.0);
                    let w0 = 2.0 * PI * phase_cycles;
                    let sample = 0.24 * env[0] * w0.sin()
                        + 0.11 * env[1] * (2.0 * w0 + 0.35).sin()
                        + 0.06 * env[2] * (3.0 * w0 - 0.50).sin()
                        + 0.03 * env[3] * (4.0 * w0 + 0.20).sin();
                    out.push(sample as f32);
                } else {
                    // Deterministic pseudo-noise keyed on local Mel value for unvoiced frames
                    let seed = (i as u64)
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        .wrapping_add(mel[[0, f_idx]].to_bits() as u64);
                    let rnd = ((splitmix64(seed) >> 40) as f64 / ((1u64 << 24) as f64)) * 2.0 - 1.0;
                    out.push((0.08 * env[0] * rnd) as f32);
                }
            }
            Ok(out)
        }
    }

    fn build_25_note_test_phrase(n_mels: usize, frames_per_note: usize) -> (Array2<f32>, Vec<f32>) {
        let total_frames = 25 * frames_per_note;
        let mut mel = Array2::<f32>::from_elem((n_mels, total_frames), -1.2_f32);
        let mut f0 = vec![0.0_f32; total_frames];
        let scale_hz = [
            220.0_f32, 246.94, 261.63, 293.66, 329.63, 349.23, 392.00, 440.00,
        ];

        for note_idx in 0..25 {
            let base_hz = scale_hz[note_idx % scale_hz.len()];
            let f_start = note_idx * frames_per_note;
            let f_end = f_start + frames_per_note;
            for (t, f0_slot) in f0.iter_mut().enumerate().take(f_end).skip(f_start) {
                let vibrato = 1.0 + 0.004 * (2.0 * std::f32::consts::PI * (t as f32) / 14.0).sin();
                *f0_slot = base_hz * vibrato;
                for m in 0..n_mels {
                    let formant = -0.6
                        - 0.015 * ((m as f32 - 18.0 - (note_idx % 5) as f32 * 3.0).abs())
                        + 0.05 * ((t as f32 * 0.17 + m as f32 * 0.11).sin());
                    mel[[m, t]] = formant;
                }
            }
        }
        (mel, f0)
    }

    fn compute_snr_db(reference: &[f32], test: &[f32]) -> f64 {
        assert_eq!(reference.len(), test.len());
        let mut sig_e = 0.0_f64;
        let mut err_e = 0.0_f64;
        for (&r, &x) in reference.iter().zip(test.iter()) {
            let rf = r as f64;
            let df = rf - (x as f64);
            sig_e += rf * rf;
            err_e += df * df;
        }
        if err_e <= 1.0e-18 {
            return 120.0;
        }
        10.0 * (sig_e.max(1.0e-18) / err_e).log10()
    }

    fn max_step_in_range(wav: &[f32], start: usize, end: usize) -> f32 {
        let s0 = start.max(1);
        let s1 = end.min(wav.len());
        let mut max_d = 0.0_f32;
        for i in s0..s1 {
            let d = (wav[i] - wav[i - 1]).abs();
            if d > max_d {
                max_d = d;
            }
        }
        max_d
    }

    fn rms_in_range(wav: &[f32], start: usize, end: usize) -> f64 {
        let s0 = start.min(wav.len());
        let s1 = end.min(wav.len()).max(s0);
        if s1 == s0 {
            return 0.0;
        }
        let sum_sq: f64 = wav[s0..s1].iter().map(|&v| (v as f64) * (v as f64)).sum();
        (sum_sq / ((s1 - s0) as f64)).sqrt()
    }

    #[test]
    fn zero_dirty_frames_skips_vocoder_completely_and_canonicalizes_signed_zero() {
        let cache = PhraseWaveformPatchCache::default();
        let vocoder = SyntheticNsfConvVocoder::new(512, 44_100);
        let out_path = Path::new("C:/Temp/OpenUtau/Cache/phrase_track.wav");

        let (mut mel, mut f0) = build_25_note_test_phrase(128, 24); // 600 frames
        mel[[0, 10]] = 0.0_f32;
        f0[0] = 0.0_f32;

        let (wav1, out1) = synthesize_phrase_waveform_incremental(
            &cache,
            out_path,
            true,
            mel.view(),
            &f0,
            512,
            44_100,
            1.0,
            |m, f| vocoder.synthesize(m, f),
        )
        .unwrap();
        assert_eq!(out1, PhraseVocodeOutcome::FullVocode { total_frames: 600 });
        assert_eq!(vocoder.calls.load(Ordering::SeqCst), 1);
        assert_eq!(vocoder.frames_synthesized.load(Ordering::SeqCst), 600);

        // Flip +0.0 -> -0.0 and re-render: must recognize 0 dirty frames and run 0 vocoder calls!
        mel[[0, 10]] = -0.0_f32;
        f0[0] = -0.0_f32;
        vocoder.reset_counters();

        let (wav2, out2) = synthesize_phrase_waveform_incremental(
            &cache,
            out_path,
            true,
            mel.view(),
            &f0,
            512,
            44_100,
            1.0,
            |m, f| vocoder.synthesize(m, f),
        )
        .unwrap();
        assert_eq!(
            out2,
            PhraseVocodeOutcome::ExactCacheHit { total_frames: 600 }
        );
        assert_eq!(vocoder.calls.load(Ordering::SeqCst), 0);
        assert_eq!(vocoder.frames_synthesized.load(Ordering::SeqCst), 0);
        assert_eq!(wav1, wav2);
    }

    #[test]
    fn single_note_timbre_edit_with_antiphase_nsf_carrier_stitches_click_free_with_high_snr() {
        let cache = PhraseWaveformPatchCache::default();
        let vocoder = SyntheticNsfConvVocoder::new(512, 44_100);
        let out_path = Path::new("C:/Temp/OpenUtau/Cache/antiphase_test.wav");

        let total_frames = 600usize;
        let mut mel = Array2::<f32>::from_elem((128, total_frames), -0.8_f32);
        // Choose constant F0 so at `patch_start = 288 - 28 = 260`, accumulated full-run NSF phase is
        // `260 * 512 * f0 / 44100 = 260 * 512 * 220.20396 / 44100 = 665.50 cycles` -> exact 180° ANTI-PHASE!
        let f0_antiphase = (665.5_f64 * 44_100.0 / (260.0 * 512.0)) as f32;
        let f0 = vec![f0_antiphase; total_frames];

        // Initial full vocode
        let (wav_initial, out1) = synthesize_phrase_waveform_incremental(
            &cache,
            out_path,
            true,
            mel.view(),
            &f0,
            512,
            44_100,
            1.0,
            |m, f| vocoder.synthesize(m, f),
        )
        .unwrap();
        assert_eq!(out1, PhraseVocodeOutcome::FullVocode { total_frames });
        assert_eq!(wav_initial.len(), total_frames * 512);

        // Edit Note 12 timbre (`Ht` formant boost across frames 288..312, 24 frames = 1 note of 25),
        // keeping `f0` unchanged before `dirty_start` (and across the phrase).
        for t in 288..312 {
            for m in 0..128 {
                mel[[m, t]] += 0.35;
            }
        }
        vocoder.reset_counters();

        let (wav_patched, out2) = synthesize_phrase_waveform_incremental(
            &cache,
            out_path,
            true,
            mel.view(),
            &f0,
            512,
            44_100,
            1.0,
            |m, f| vocoder.synthesize(m, f),
        )
        .unwrap();

        assert_eq!(
            out2,
            PhraseVocodeOutcome::IncrementalPatch {
                windows: 1,
                patched_frames: 24 + 2 * HALO_FRAMES, // 80 frames (13.3% of 600!)
                total_frames,
            }
        );
        assert_eq!(vocoder.calls.load(Ordering::SeqCst), 1);
        assert_eq!(vocoder.frames_synthesized.load(Ordering::SeqCst), 80);
        assert_eq!(wav_patched.len(), total_frames * 512);

        // Reference full-phrase re-vocode on the edited `(mel, f0)`
        let wav_full_ref = vocoder.synthesize(mel.view(), &f0).unwrap();
        assert_eq!(wav_patched.len(), wav_full_ref.len());

        // 1. Zero phase-cancellation dip inside BOTH left `[276..288)` and right `[312..324)` blend zones!
        //    (A naive zero-lag crossfade on this exact 180° anti-phase carrier would drop RMS near 0.0!)
        let left_blend_s0 = (288 - BLEND_FRAMES) * 512;
        let left_blend_s1 = 288 * 512;
        let right_blend_s0 = 312 * 512;
        let right_blend_s1 = (312 + BLEND_FRAMES) * 512;

        let rms_left_patch = rms_in_range(&wav_patched, left_blend_s0, left_blend_s1);
        let rms_left_ref = rms_in_range(&wav_full_ref, left_blend_s0, left_blend_s1);
        assert!(
            (rms_left_patch / rms_left_ref - 1.0).abs() < 0.03,
            "left blend zone suffered phase cancellation dip: patched_rms={rms_left_patch}, ref_rms={rms_left_ref}"
        );

        let rms_right_patch = rms_in_range(&wav_patched, right_blend_s0, right_blend_s1);
        let rms_right_ref = rms_in_range(&wav_full_ref, right_blend_s0, right_blend_s1);
        assert!(
            (rms_right_patch / rms_right_ref - 1.0).abs() < 0.03,
            "right blend zone suffered phase cancellation dip: patched_rms={rms_right_patch}, ref_rms={rms_right_ref}"
        );

        // 2. Click-free continuity across all 4 splice junctions
        let natural_max_step =
            max_step_in_range(&wav_full_ref, left_blend_s0 - 2048, right_blend_s1 + 2048);
        for junction in [left_blend_s0, left_blend_s1, right_blend_s0, right_blend_s1] {
            let step_around = max_step_in_range(&wav_patched, junction - 64, junction + 64);
            assert!(
                step_around <= natural_max_step * 1.08,
                "boundary click detected near sample {junction}: step={step_around} vs natural={natural_max_step}"
            );
        }

        // 3. High-SNR match against full re-vocode outside dirty region (and across the whole phrase!)
        let snr_left_clean = compute_snr_db(
            &wav_full_ref[..left_blend_s1],
            &wav_patched[..left_blend_s1],
        );
        let snr_right_clean = compute_snr_db(
            &wav_full_ref[right_blend_s0..],
            &wav_patched[right_blend_s0..],
        );
        let snr_whole = compute_snr_db(&wav_full_ref, &wav_patched);
        assert!(
            snr_left_clean > 45.0 && snr_right_clean > 45.0 && snr_whole > 40.0,
            "expected high SNR vs full re-vocode, got left={snr_left_clean:.1}dB right={snr_right_clean:.1}dB whole={snr_whole:.1}dB"
        );
    }

    #[test]
    fn single_note_pitchbend_tweak_handles_asymmetric_left_right_phase_lags_seamlessly() {
        let cache = PhraseWaveformPatchCache::default();
        let vocoder = SyntheticNsfConvVocoder::new(512, 44_100);
        let out_path = Path::new("C:/Temp/OpenUtau/Cache/pitchbend_note12.wav");

        let (mel, mut f0) = build_25_note_test_phrase(128, 24); // 600 frames = 25 notes
        let _ = synthesize_phrase_waveform_incremental(
            &cache,
            out_path,
            true,
            mel.view(),
            &f0,
            512,
            44_100,
            1.0,
            |m, f| vocoder.synthesize(m, f),
        )
        .unwrap();

        // Tweak pitchbend on Note 12 (frames 288..312) by +25 cents (`2^(25/1200)`), altering integrated
        // NSF phase across Note 12 so `lag_left` and `lag_right` diverge markedly!
        let cent_ratio = 2.0_f32.powf(25.0 / 1200.0);
        for f0_slot in f0.iter_mut().take(312).skip(288) {
            *f0_slot *= cent_ratio;
        }
        vocoder.reset_counters();

        let (wav_patched, outcome) = synthesize_phrase_waveform_incremental(
            &cache,
            out_path,
            true,
            mel.view(),
            &f0,
            512,
            44_100,
            1.0,
            |m, f| vocoder.synthesize(m, f),
        )
        .unwrap();
        assert!(matches!(
            outcome,
            PhraseVocodeOutcome::IncrementalPatch {
                windows: 1,
                patched_frames: 80,
                total_frames: 600
            }
        ));
        assert_eq!(wav_patched.len(), 600 * 512);

        let wav_full_ref = vocoder.synthesize(mel.view(), &f0).unwrap();
        let left_blend_s0 = (288 - BLEND_FRAMES) * 512;
        let left_blend_s1 = 288 * 512;
        let right_blend_s0 = 312 * 512;
        let right_blend_s1 = (312 + BLEND_FRAMES) * 512;

        // Left clean prefix (`0..left_blend_s0`) is 100% bit-exact with full re-vocode; left blend is >40 dB SNR
        let snr_prefix = compute_snr_db(
            &wav_full_ref[..left_blend_s0],
            &wav_patched[..left_blend_s0],
        );
        assert!(
            snr_prefix > 90.0,
            "expected exact prefix match, got {snr_prefix:.1} dB"
        );

        // Verify zero amplitude dip and zero boundary click on BOTH left and right blend zones
        let left_rms_ratio = rms_in_range(&wav_patched, left_blend_s0, left_blend_s1)
            / rms_in_range(&wav_full_ref, left_blend_s0, left_blend_s1);
        let right_rms_ratio = rms_in_range(&wav_patched, right_blend_s0, right_blend_s1)
            / rms_in_range(&wav_full_ref, right_blend_s0, right_blend_s1);
        assert!(
            (0.93..=1.07).contains(&left_rms_ratio) && (0.93..=1.07).contains(&right_rms_ratio),
            "amplitude dip in blend zone: left_ratio={left_rms_ratio:.3}, right_ratio={right_rms_ratio:.3}"
        );

        for (junction, ref_win) in [
            (left_blend_s0, (left_blend_s0 - 1024, left_blend_s0 + 1024)),
            (left_blend_s1, (left_blend_s1 - 1024, left_blend_s1 + 1024)),
            (
                right_blend_s0,
                (right_blend_s0 - 1024, right_blend_s0 + 1024),
            ),
            (
                right_blend_s1,
                (right_blend_s1 - 1024, right_blend_s1 + 1024),
            ),
        ] {
            let nat = max_step_in_range(&wav_full_ref, ref_win.0, ref_win.1);
            let actual = max_step_in_range(&wav_patched, junction - 64, junction + 64);
            assert!(
                actual <= nat * 1.15,
                "click at pitchbend splice junction {junction}: actual={actual} vs nat={nat}"
            );
        }
    }

    #[test]
    fn coalesces_islands_handles_edge_notes_and_falls_back_on_length_or_ratio_or_flag() {
        let h0: Vec<u64> = (0..600).collect();

        // 1. Two dirty islands separated by `<= 2 * HALO_FRAMES` (`40 <= 56`) coalesce into 1 window
        let mut h_near = h0.clone();
        h_near[200] ^= 1;
        h_near[240] ^= 1;
        match plan_incremental_patches(&h0, &h_near) {
            PatchPlan::Incremental { windows, .. } => assert_eq!(windows.len(), 1),
            other => panic!("expected 1 coalesced window, got {other:?}"),
        }

        // 2. Three dirty islands (`80`, `110`, `480`) coalesce into at most 2 disjoint windows
        let mut h_three = h0.clone();
        h_three[80] ^= 1;
        h_three[160] ^= 1;
        h_three[490] ^= 1;
        match plan_incremental_patches(&h0, &h_three) {
            PatchPlan::Incremental { windows, .. } => {
                assert_eq!(windows.len(), 2);
                assert!(windows[0].patch_end <= windows[1].patch_start);
            }
            other => panic!("expected 2 disjoint windows, got {other:?}"),
        }

        // 3. Wide edit covering `>= 65%` falls back to FullVocode
        let mut h_wide = h0.clone();
        for slot in h_wide.iter_mut().take(450).skip(80) {
            *slot ^= 99;
        }
        assert_eq!(
            plan_incremental_patches(&h0, &h_wide),
            PatchPlan::FullVocode
        );

        // 4. Edge edits at Note 0 (`patch_start == 0`) and Note 24 (`patch_end == total_frames`),
        //    plus fallback on length change and `enabled == false`.
        let cache = PhraseWaveformPatchCache::default();
        let vocoder = SyntheticNsfConvVocoder::new(512, 44_100);
        let out_path = Path::new("C:/Temp/OpenUtau/Cache/edge_and_fallback.wav");
        let (mut mel, mut f0) = build_25_note_test_phrase(128, 24);

        let _ = synthesize_phrase_waveform_incremental(
            &cache,
            out_path,
            true,
            mel.view(),
            &f0,
            512,
            44_100,
            1.0,
            |m, f| vocoder.synthesize(m, f),
        )
        .unwrap();

        // Edit Note 0 (frame 0..10) and Note 24 (frame 590..600) simultaneously -> 2 edge windows!
        for t in (0..10).chain(590..600) {
            mel[[3, t]] += 0.4;
        }
        let (wav_edges, out_edges) = synthesize_phrase_waveform_incremental(
            &cache,
            out_path,
            true,
            mel.view(),
            &f0,
            512,
            44_100,
            1.0,
            |m, f| vocoder.synthesize(m, f),
        )
        .unwrap();
        assert!(matches!(
            out_edges,
            PhraseVocodeOutcome::IncrementalPatch {
                windows: 2,
                total_frames: 600,
                ..
            }
        ));
        assert_eq!(wav_edges.len(), 600 * 512);

        // `enabled == false` -> forces FullVocode
        let (_, out_disabled) = synthesize_phrase_waveform_incremental(
            &cache,
            out_path,
            false,
            mel.view(),
            &f0,
            512,
            44_100,
            1.0,
            |m, f| vocoder.synthesize(m, f),
        )
        .unwrap();
        assert_eq!(
            out_disabled,
            PhraseVocodeOutcome::FullVocode { total_frames: 600 }
        );

        // Length change (`600 -> 612` frames) -> forces FullVocode and updates cache to 612 frames
        let mel_longer = Array2::<f32>::from_elem((128, 612), -1.0);
        f0.resize(612, 261.63);
        let (wav_longer, out_longer) = synthesize_phrase_waveform_incremental(
            &cache,
            out_path,
            true,
            mel_longer.view(),
            &f0,
            512,
            44_100,
            1.0,
            |m, f| vocoder.synthesize(m, f),
        )
        .unwrap();
        assert_eq!(
            out_longer,
            PhraseVocodeOutcome::FullVocode { total_frames: 612 }
        );
        assert_eq!(wav_longer.len(), 612 * 512);
    }

    #[test]
    fn unvoiced_noise_halo_uses_zero_lag_constant_power_crossfade_without_energy_dip() {
        let cache = PhraseWaveformPatchCache::default();
        let vocoder = SyntheticNsfConvVocoder::new(512, 44_100);
        let out_path = Path::new("C:/Temp/OpenUtau/Cache/unvoiced_halo.wav");

        let total_frames = 300usize;
        let mut mel = Array2::<f32>::from_elem((128, total_frames), -0.5_f32);
        // Unvoiced `f0 = 0.0` across the entire phrase so halo windows contain pure stochastic noise
        let f0 = vec![0.0_f32; total_frames];

        let (wav1, _) = synthesize_phrase_waveform_incremental(
            &cache,
            out_path,
            true,
            mel.view(),
            &f0,
            512,
            44_100,
            1.0,
            |m, f| vocoder.synthesize(m, f),
        )
        .unwrap();

        for t in 140..160 {
            mel[[0, t]] += 0.25;
        }
        let (wav2, outcome) = synthesize_phrase_waveform_incremental(
            &cache,
            out_path,
            true,
            mel.view(),
            &f0,
            512,
            44_100,
            1.0,
            |m, f| vocoder.synthesize(m, f),
        )
        .unwrap();
        assert!(matches!(
            outcome,
            PhraseVocodeOutcome::IncrementalPatch { windows: 1, .. }
        ));
        assert_eq!(wav1.len(), wav2.len());

        // Left unvoiced blend zone `[128..140)`: verify noise RMS stays within 10% (no -3 dB dip!)
        let blend_s0 = (140 - BLEND_FRAMES) * 512;
        let blend_s1 = 140 * 512;
        let rms_before = rms_in_range(&wav1, blend_s0, blend_s1);
        let rms_after = rms_in_range(&wav2, blend_s0, blend_s1);
        assert!(
            (rms_after / rms_before - 1.0).abs() < 0.10,
            "unvoiced noise blend suffered energy dip/bump: before={rms_before}, after={rms_after}"
        );
    }

    #[test]
    fn lru_enforces_max_entries_ram_cap_openutau_lineage_and_lock_free_vocoder_execution() {
        assert_eq!(DEFAULT_MAX_CACHED_PHRASES, 16);
        assert_eq!(DEFAULT_MAX_CACHE_BYTES, 64 * 1024 * 1024);

        let vocoder = Arc::new(SyntheticNsfConvVocoder::new(512, 44_100));

        // 1. Verify max 16 entries eviction & LRU touch promotion
        let cache16 = PhraseWaveformPatchCache::default();
        let mel_small = Array2::<f32>::from_elem((16, 40), -1.0);
        let f0_small = vec![220.0_f32; 40];
        for idx in 0..18 {
            let p = PathBuf::from(format!("C:/Temp/track_{idx:02}.wav"));
            let _ = synthesize_phrase_waveform_incremental(
                &cache16,
                &p,
                true,
                mel_small.view(),
                &f0_small,
                512,
                44_100,
                1.0,
                |m, f| vocoder.synthesize(m, f),
            )
            .unwrap();
            assert!(cache16.len() <= 16);
            assert!(cache16.total_bytes() <= DEFAULT_MAX_CACHE_BYTES);
        }
        assert_eq!(cache16.len(), 16);

        // 2. Verify strict byte-budget eviction (`max_bytes = 250_000`) & oversized entry safety
        let tight_cache = PhraseWaveformPatchCache::with_limits(16, 250_000);
        let mel_100 = Array2::<f32>::from_elem((16, 100), -1.0); // 100 * 512 * 4 = 204,800 bytes waveform
        let f0_100 = vec![220.0_f32; 100];
        for idx in 0..3 {
            let p = PathBuf::from(format!("C:/Temp/tight_{idx}.wav"));
            let _ = synthesize_phrase_waveform_incremental(
                &tight_cache,
                &p,
                true,
                mel_100.view(),
                &f0_100,
                512,
                44_100,
                1.0,
                |m, f| vocoder.synthesize(m, f),
            )
            .unwrap();
            assert!(tight_cache.total_bytes() <= 250_000);
        }
        assert_eq!(tight_cache.len(), 1);

        // Oversized entry (> 250_000 bytes on its own) must NOT panic or exceed `max_bytes`
        let mel_huge = Array2::<f32>::from_elem((16, 200), -1.0); // > 409 KB
        let f0_huge = vec![220.0_f32; 200];
        let _ = synthesize_phrase_waveform_incremental(
            &tight_cache,
            Path::new("C:/Temp/huge.wav"),
            true,
            mel_huge.view(),
            &f0_huge,
            512,
            44_100,
            1.0,
            |m, f| vocoder.synthesize(m, f),
        )
        .unwrap();
        assert!(tight_cache.total_bytes() <= 250_000);

        // 3. OpenUtau `cat-<hex_hash>.wav` lineage matching in same Cache directory vs distinct track isolation
        let lineage_cache = PhraseWaveformPatchCache::default();
        let (mut mel_ou, f0_ou) = build_25_note_test_phrase(32, 16); // 400 frames
        let _ = synthesize_phrase_waveform_incremental(
            &lineage_cache,
            Path::new("C:/Users/Test/OpenUtau/Cache/cat-1a2b3c4d.wav"),
            true,
            mel_ou.view(),
            &f0_ou,
            512,
            44_100,
            1.0,
            |m, f| vocoder.synthesize(m, f),
        )
        .unwrap();

        for t in 192..208 {
            mel_ou[[2, t]] += 0.3;
        }
        let (_, lineage_outcome) = synthesize_phrase_waveform_incremental(
            &lineage_cache,
            Path::new("C:/Users/Test/OpenUtau/Cache/cat-9f8e7d6c.wav"),
            true,
            mel_ou.view(),
            &f0_ou,
            512,
            44_100,
            1.0,
            |m, f| vocoder.synthesize(m, f),
        )
        .unwrap();
        assert!(
            matches!(
                lineage_outcome,
                PhraseVocodeOutcome::IncrementalPatch { .. }
            ),
            "OpenUtau cat-<hash> lineage should trigger incremental patch, got {lineage_outcome:?}"
        );

        // Distinct named file `reference_full.wav` in same folder MUST NOT collide with `cat-*`!
        let (_, distinct_outcome) = synthesize_phrase_waveform_incremental(
            &lineage_cache,
            Path::new("C:/Users/Test/OpenUtau/Cache/reference_full.wav"),
            true,
            mel_ou.view(),
            &f0_ou,
            512,
            44_100,
            1.0,
            |m, f| vocoder.synthesize(m, f),
        )
        .unwrap();
        assert_eq!(
            distinct_outcome,
            PhraseVocodeOutcome::FullVocode { total_frames: 400 }
        );

        // 4. Concurrency barrier test: cache mutex MUST NOT be held while `run_vocoder` runs!
        let shared_cache = Arc::new(PhraseWaveformPatchCache::default());
        let barrier = Arc::new(std::sync::Barrier::new(2));
        let mut handles = Vec::new();
        for tid in 0..2 {
            let c = Arc::clone(&shared_cache);
            let b = Arc::clone(&barrier);
            let v = Arc::clone(&vocoder);
            handles.push(std::thread::spawn(move || {
                let mel_t = Array2::<f32>::from_elem((16, 60), -1.0);
                let f0_t = vec![240.0_f32; 60];
                let path = PathBuf::from(format!("C:/Temp/concurrent_{tid}.wav"));
                synthesize_phrase_waveform_incremental(
                    &c,
                    &path,
                    true,
                    mel_t.view(),
                    &f0_t,
                    512,
                    44_100,
                    1.0,
                    |m, f| {
                        // Both threads MUST reach this barrier simultaneously inside `run_vocoder`;
                        // if `PhraseWaveformPatchCache` held its Mutex across `run_vocoder`, this would deadlock!
                        b.wait();
                        v.synthesize(m, f)
                    },
                )
                .unwrap()
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn pre_neural_hashes_enable_incremental_patch_under_global_sustain_seed_drift() {
        let hop_size = 512usize;
        let sample_rate = 44_100u32;
        let total_frames = 360usize;
        let n_mels = 16usize;
        let vocoder = SyntheticNsfConvVocoder::new(hop_size, sample_rate);
        let cache = PhraseWaveformPatchCache::default();
        let path = PathBuf::from("C:/Temp/sustain_seed_drift.wav");

        let pre_mel_base = Array2::<f32>::from_elem((n_mels, total_frames), -1.5);
        let mut f0_base = vec![261.63_f32; total_frames];
        let style_ctrl = Array2::<f32>::zeros((5, total_frames));
        let gender_ctrl = vec![0.0_f32; total_frames];
        let edit_mask = vec![1.0_f32; total_frames];
        let anchor_mask = vec![0.0_f32; total_frames];

        // Emulate `SustainCoart` global `note_seed = mel_coarse.mean()` adding a tiny uniform drift
        // across every `edit_mask > 0` frame whenever any note changes.
        let run_sustain_sim = |mel: &Array2<f32>| -> Array2<f32> {
            let mean = mel.mean().unwrap_or(0.0);
            mel.mapv(|v| v + 0.03 * (mean * 17.0).sin())
        };

        let hashes_1 = Arc::new(compute_pre_neural_frame_hashes(
            pre_mel_base.view(),
            &f0_base,
            style_ctrl.view(),
            &gender_ctrl,
            &edit_mask,
            &anchor_mask,
            0b010,
        ));
        let post_mel_1 = run_sustain_sim(&pre_mel_base);
        let (_, out_1) = synthesize_phrase_waveform_incremental_with_hashes(
            &cache,
            &path,
            true,
            post_mel_1.view(),
            &f0_base,
            Some(hashes_1),
            NEURAL_RF_MARGIN_FRAMES,
            hop_size,
            sample_rate,
            1.0,
            |m, f| vocoder.synthesize(m, f),
        )
        .unwrap();
        assert_eq!(out_1, PhraseVocodeOutcome::FullVocode { total_frames });

        // Edit a single note (frames 160..195): shifts global mean -> shifts ALL post-SustainCoart frames
        let mut pre_mel_edit = pre_mel_base.clone();
        for t in 160..195 {
            f0_base[t] = 329.63;
            pre_mel_edit[[4, t]] = -0.2;
        }
        let post_mel_2 = run_sustain_sim(&pre_mel_edit);
        // Sanity check: post-neural Mel changed globally across untouched frame 20!
        assert!((post_mel_2[[0, 20]] - post_mel_1[[0, 20]]).abs() > 1e-5);

        let hashes_2 = Arc::new(compute_pre_neural_frame_hashes(
            pre_mel_edit.view(),
            &f0_base,
            style_ctrl.view(),
            &gender_ctrl,
            &edit_mask,
            &anchor_mask,
            0b010,
        ));
        let (_, out_2) = synthesize_phrase_waveform_incremental_with_hashes(
            &cache,
            &path,
            true,
            post_mel_2.view(),
            &f0_base,
            Some(hashes_2),
            NEURAL_RF_MARGIN_FRAMES,
            hop_size,
            sample_rate,
            1.0,
            |m, f| vocoder.synthesize(m, f),
        )
        .unwrap();
        match out_2 {
            PhraseVocodeOutcome::IncrementalPatch {
                windows,
                patched_frames,
                total_frames: tf,
            } => {
                assert_eq!(tf, total_frames);
                assert_eq!(windows, 1);
                // 35 dirty + 2*8 neural RF margin + 2*28 halo = 107 frames (< 30% of 360)
                assert!(
                    patched_frames < total_frames / 2,
                    "expected localized patch, got {patched_frames}/{total_frames}"
                );
            }
            other => panic!("expected IncrementalPatch under SustainCoart drift, got {other:?}"),
        }
    }
}
