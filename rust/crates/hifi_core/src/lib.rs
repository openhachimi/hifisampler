//! `hifi_core`: Core audio I/O, MELOSBN1 feature cache, standalone/hybrid wavtool,
//! and UTAU argument/pitch/flag parsing for Melos.

pub mod audio;
pub mod brand;
pub mod cache;
pub mod utau;
pub mod wavtool;

pub use audio::{
    is_null_device, read_wav, read_wav_raw, read_wav_with_target_rate, resolve_audio_path,
    write_wav, AudioBuffer, AudioError, DEFAULT_SAMPLE_RATE,
};
pub use cache::{
    cleanup_orphan_tmp_files, cleanup_stale_melos_tmp_files, cleanup_stale_tmp_files, load_cache,
    load_cache_with_options, melos_fallback_cache_path, melos_user_cache_dir, rename_with_retry,
    resolve_feature_cache_paths, save_cache, save_cache_with_options, stat_sig, CacheError,
    CacheManager, CachedFeatures, HifiBinHeader, StatSig, HEADER_SIZE, HIFIBIN_MAGIC,
    HIFIBIN_VERSION, MAX_FEATURES_RAM_ITEMS, MAX_WAV_RAM_ITEMS, MELOSBIN_MAGIC,
};
pub use utau::{
    find_flags, midi_slice_to_hz, midi_to_hz, note_to_midi, parse_flags, parse_flags_map,
    parse_tempo, pitch_string_to_cents, to_int12, to_int12_stream, to_uint6, UtauError, UtauFlags,
    ALL_FLAGS, MAX_PITCH_RLE_COUNT,
};
pub use wavtool::{
    cleanup_legacy_whd_dat_files, compute_voicing_gated_phase_lag, execute_standalone_wavtool_step,
    execute_standalone_wavtool_step_ext, execute_standalone_wavtool_step_with_config,
    has_active_standalone_cursor, mix_note_with_adaptive_crossfade, parse_f64_locale_safe,
    parse_sample_rate_override, parse_wavtool_cli_args, parse_wavtool_duration_ms,
    render_note_with_segmented_envelope, take_active_standalone_cursor, transparent_soft_clip,
    ActiveStandalonePrefix, CrossfadeMode, StandaloneWavtoolConfig, WavOutputFormat,
    WavtoolCliArgs, WavtoolEnvelope, SOFT_CLIP_THRESHOLD,
};
