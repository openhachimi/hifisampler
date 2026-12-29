//! Wavtool CLI client dispatch for `melos-wavtool` / dual-role `melos`.
//!
//! Reuses `hifi_core::wavtool` exclusively for CLI flag, `ticks@tempo+corr` duration, and 5-point
//! envelope parsing (single source of truth), and enforces strict connection-refused-only local
//! fallback to prevent server/client split-brain double writes.

use crate::args::resolve_client_path;
use crate::bat_inspector::{is_melos_resampler_path, locate_and_inspect_temp_bat, BatInspection};
use crate::config::{resolve_server_location, resolve_target_port};
use crate::launcher::{
    communicate_with_server_path, ensure_server_running_with_mode, is_port_in_use,
    try_optimistic_post_detail, OptimisticPostDetail,
};
use hifi_core::audio::is_null_device;
use hifi_core::brand;
use hifi_core::wavtool::{
    execute_standalone_wavtool_step_ext, has_active_standalone_cursor, parse_f64_locale_safe,
    parse_sample_rate_override, parse_wavtool_cli_args, WavtoolCliArgs,
};
use serde::Serialize;
use std::fs;
use std::path::Path;
use std::time::Duration;

/// Type alias preserving compatibility with callers referencing `ParsedWavtoolCli` while unifying
/// parsing onto [`hifi_core::wavtool::WavtoolCliArgs`].
pub type ParsedWavtoolCli = WavtoolCliArgs;

#[derive(Debug, Serialize)]
struct WavtoolPayload {
    output_file: String,
    input_file: String,
    stp_ms: f64,
    dur_ms: f64,
    envelope: Vec<String>,
    commit: bool,
    batch_id: Option<u64>,
    expected_steps: Option<usize>,
    fallback_resampler_args: Option<Vec<String>>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    force_direct_audio: bool,
    request_id: Option<u64>,
}

fn generate_invocation_request_id() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};
    static SEQ: AtomicU64 = AtomicU64::new(1);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let pid = std::process::id() as u64;
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let stack_salt = (&nanos as *const u64 as usize) as u64;
    let mut h: u64 = 0xcbf29ce484222325;
    for chunk in [nanos, pid, seq, stack_salt] {
        for b in chunk.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    if h == 0 {
        1
    } else {
        h
    }
}

/// Parses `melos-wavtool` CLI arguments by delegating to [`hifi_core::wavtool::parse_wavtool_cli_args`]
/// and resolving client-relative / Wine paths for `<output>` and `<input>`.
pub fn parse_wavtool_cli(raw_args: &[String]) -> Result<WavtoolCliArgs, String> {
    let mut parsed = parse_wavtool_cli_args(raw_args)?;
    parsed.output_file = resolve_client_path(&parsed.output_file);
    parsed.input_file = resolve_client_path(&parsed.input_file);
    Ok(parsed)
}

fn has_fresh_melos_sidecar(input_file: &str, matched_bat: Option<&BatInspection>) -> bool {
    if matched_bat.is_some_and(|b| b.is_external_resampler_output(input_file)) {
        return false;
    }
    let wav_path = Path::new(input_file);
    let mut os = wav_path.as_os_str().to_os_string();
    os.push(brand::SIDECAR_SUFFIX);
    let sidecar_path = Path::new(&os);
    let Ok(sc_meta) = fs::metadata(sidecar_path) else {
        return false;
    };
    if !sc_meta.is_file() {
        return false;
    }
    if let Ok(wav_meta) = fs::metadata(wav_path) {
        if wav_meta.len() > 256 {
            if let (Ok(w_mt), Ok(s_mt)) = (wav_meta.modified(), sc_meta.modified()) {
                if w_mt > s_mt + Duration::from_millis(50) {
                    return false;
                }
            }
        }
    }
    true
}

fn lookup_env_case_insensitive(target_key: &str) -> Option<String> {
    std::env::vars_os().find_map(|(k, v)| {
        k.to_str()
            .filter(|ks| ks.eq_ignore_ascii_case(target_key))
            .and_then(|_| v.into_string().ok())
    })
}

fn env_declares_external_resampler() -> bool {
    lookup_env_case_insensitive("resamp")
        .map(|v| {
            let trimmed = v.trim().trim_matches('"');
            !trimmed.is_empty() && !is_melos_resampler_path(trimmed)
        })
        .unwrap_or(false)
}

fn env_declares_melos_resampler() -> bool {
    lookup_env_case_insensitive("resamp")
        .is_some_and(|v| is_melos_resampler_path(v.trim().trim_matches('"')))
}

pub fn build_wavtool_payload_with_inspection(
    parsed: &WavtoolCliArgs,
    bat: Option<&BatInspection>,
) -> String {
    let (batch_id, expected_steps, fallback_resampler_args, force_direct_audio) =
        if let Some(info) = bat.filter(|b| b.matches_phrase_output(&parsed.output_file)) {
            let b_id = parsed.batch_id.or(Some(info.batch_id));
            let exp = parsed.expected_steps.or(if info.expected_steps > 0 {
                Some(info.expected_steps)
            } else {
                None
            });
            let is_ext = info.is_external_resampler_output(&parsed.input_file);
            let fallback = if !is_ext && !has_fresh_melos_sidecar(&parsed.input_file, Some(info)) {
                info.find_fallback_resampler_args(&parsed.input_file)
                    .cloned()
                    .map(|mut args| {
                        if args.len() >= 2 {
                            args[0] = resolve_client_path(&args[0]);
                            args[1] = resolve_client_path(&args[1]);
                        }
                        args
                    })
            } else {
                None
            };
            (b_id, exp, fallback, is_ext)
        } else {
            let is_ext = !has_fresh_melos_sidecar(&parsed.input_file, None)
                && env_declares_external_resampler();
            (parsed.batch_id, parsed.expected_steps, None, is_ext)
        };

    let payload = WavtoolPayload {
        output_file: parsed.output_file.clone(),
        input_file: parsed.input_file.clone(),
        stp_ms: parsed.stp_ms,
        dur_ms: parsed.dur_ms,
        envelope: parsed.env_tokens.clone(),
        commit: parsed.commit,
        batch_id,
        expected_steps,
        fallback_resampler_args,
        force_direct_audio,
        request_id: Some(generate_invocation_request_id()),
    };
    serde_json::to_string(&payload).expect("serializing WavtoolPayload is infallible")
}

fn should_bypass_server_immediately(
    parsed: &WavtoolCliArgs,
    matched_bat: Option<&BatInspection>,
) -> bool {
    if std::env::var("MELOS_WAVTOOL_STANDALONE")
        .ok()
        .is_some_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
    {
        return true;
    }
    if has_fresh_melos_sidecar(&parsed.input_file, matched_bat)
        || parsed.commit
        || parsed.batch_id.is_some()
    {
        return false;
    }
    if let Some(info) = matched_bat {
        return info.is_pure_non_melos_batch();
    }
    // Without a matched whole-phrase `temp.bat`, `%resamp%` only describes THIS single note.
    // Only bypass `hifiserver` immediately when `output_file` already belongs to an active local
    // standalone `MWCURS03` cursor; otherwise probe `hifiserver` first so mixed Melos + external
    // phrases without a matched `temp.bat` forward `force_direct_audio: true` without split-brain.
    env_declares_external_resampler()
        && has_active_standalone_cursor(Path::new(&parsed.output_file))
}

fn run_standalone_local(parsed: &WavtoolCliArgs, matched_bat: Option<&BatInspection>) -> i32 {
    let sample_rate_override = lookup_env_case_insensitive("samples")
        .and_then(|v| parse_sample_rate_override(&v))
        .or_else(|| matched_bat.and_then(|b| b.sample_rate));
    let batch_id = parsed.batch_id.or_else(|| matched_bat.map(|b| b.batch_id));
    let expected_steps = parsed
        .expected_steps
        .or_else(|| matched_bat.and_then(|b| (b.expected_steps > 0).then_some(b.expected_steps)));

    match execute_standalone_wavtool_step_ext(
        Path::new(&parsed.output_file),
        &parsed.input_file,
        parsed.stp_ms,
        parsed.dur_ms,
        &parsed.envelope,
        sample_rate_override,
        batch_id,
        expected_steps,
        parsed.commit,
    ) {
        Ok(()) => 0,
        Err(err) => {
            eprintln!("[Wavtool] {err}");
            1
        }
    }
}

/// Runs `melos-wavtool` CLI workflow: executes standalone in-process (`< 1 ms`) for pure external
/// resampler / server-less WAV stitching, or coordinates continuous Mel+DirectAudio phrase splicing
/// through `hifiserver` `/phrase/wavtool` when `melos` notes are involved.
pub fn run_wavtool(raw_args: &[String]) -> i32 {
    run_wavtool_with_read_timeout(raw_args, Duration::from_secs(180))
}

fn run_wavtool_with_read_timeout(raw_args: &[String], server_read_timeout: Duration) -> i32 {
    if raw_args.len() == 1 && (raw_args[0] == "-V" || raw_args[0] == "--version") {
        println!("{} {}", brand::WAVTOOL_NAME, env!("CARGO_PKG_VERSION"));
        return 0;
    }
    if raw_args.is_empty() {
        eprintln!("[Wavtool] No arguments provided.");
        return 1;
    }
    let parsed = match parse_wavtool_cli(raw_args) {
        Ok(p) => p,
        Err(msg) => {
            eprintln!("[Wavtool] {msg}");
            return 1;
        }
    };

    let bat = locate_and_inspect_temp_bat(
        Some(Path::new(&parsed.output_file)),
        Some(Path::new(&parsed.input_file)),
    );
    let matched_bat = bat
        .as_ref()
        .filter(|b| b.matches_phrase_output(&parsed.output_file));

    if should_bypass_server_immediately(&parsed, matched_bat) {
        return run_standalone_local(&parsed, matched_bat);
    }

    let has_sidecar = has_fresh_melos_sidecar(&parsed.input_file, matched_bat);
    let requires_server = has_sidecar
        || parsed.commit
        || parsed.batch_id.is_some()
        || env_declares_melos_resampler()
        || matched_bat
            .is_some_and(|b| b.has_any_melos_resampler || !b.resampler_args_by_out.is_empty());

    if !requires_server {
        // Steps 2..N of an active standalone UnixWavtool phrase already carry a matching local
        // `MWCURS03` cursor -> bypass TCP probe completely (0.00 ms)!
        if has_active_standalone_cursor(Path::new(&parsed.output_file)) {
            return run_standalone_local(&parsed, matched_bat);
        }
        let loc = resolve_server_location();
        if loc.server_root.is_none()
            && loc.server_exe.is_none()
            && std::env::var_os(brand::ENV_PORT).is_none()
        {
            return run_standalone_local(&parsed, matched_bat);
        }

        let payload = build_wavtool_payload_with_inspection(&parsed, bat.as_ref());
        let port = resolve_target_port();
        match try_optimistic_post_detail(
            port,
            "/phrase/wavtool",
            &payload,
            "application/json",
            Duration::from_millis(150),
            server_read_timeout,
        ) {
            OptimisticPostDetail::Succeeded => return 0,
            // ONLY fall back to local standalone when no server is listening on `port` (zero bytes sent).
            // Post-connect read timeouts or errors MUST NOT double-write `output_file`.
            OptimisticPostDetail::NotListening => {
                return run_standalone_local(&parsed, matched_bat);
            }
            OptimisticPostDetail::ServerWarmingUp503 => {
                // Server is listening and warming up: wait for readiness and forward cleanly.
                if let Err(err) = ensure_server_running_with_mode(port, &loc, true) {
                    eprintln!("[Wavtool] Exiting due to critical error: {err}");
                    return 1;
                }
                return match communicate_with_server_path(
                    port,
                    "/phrase/wavtool",
                    &payload,
                    "application/json",
                ) {
                    Ok(()) => 0,
                    Err(err) => {
                        eprintln!("{err}");
                        1
                    }
                };
            }
            OptimisticPostDetail::PostSentFailed => {
                return 1;
            }
        }
    }

    let payload = build_wavtool_payload_with_inspection(&parsed, bat.as_ref());
    let port = resolve_target_port();
    let initial = try_optimistic_post_detail(
        port,
        "/phrase/wavtool",
        &payload,
        "application/json",
        Duration::from_millis(250),
        server_read_timeout,
    );
    match initial {
        OptimisticPostDetail::Succeeded => return 0,
        OptimisticPostDetail::PostSentFailed => return 1,
        OptimisticPostDetail::NotListening | OptimisticPostDetail::ServerWarmingUp503 => {}
    }

    let loc = resolve_server_location();
    let port = resolve_target_port();
    if let Err(err) = ensure_server_running_with_mode(port, &loc, true) {
        // Strict anti-split-brain guard: fall back to standalone ONLY if no server was listening,
        // port is still completely unused (no background server warming up), no `.melos` sidecar or
        // explicit `melos` resampler is present, and input is valid non-stub audio or silence.
        let can_fallback_standalone = initial == OptimisticPostDetail::NotListening
            && !is_port_in_use(port)
            && !has_sidecar
            && !matched_bat.is_some_and(|b| b.has_any_melos_resampler)
            && (parsed.input_file.trim().is_empty()
                || is_null_device(Path::new(&parsed.input_file))
                || fs::metadata(&parsed.input_file).is_ok_and(|m| m.len() > 256));
        if can_fallback_standalone {
            eprintln!(
                "[Wavtool] Warning: {} server unavailable ({err}); falling back to standalone wavtool.",
                brand::NAME
            );
            return run_standalone_local(&parsed, matched_bat);
        }
        eprintln!("[Wavtool] Exiting due to critical error: {err}");
        return 1;
    }

    if let Err(err) =
        communicate_with_server_path(port, "/phrase/wavtool", &payload, "application/json")
    {
        eprintln!("{err}");
        return 1;
    }

    0
}

fn is_valid_midi_note_token(tok: &str) -> bool {
    let s = tok.trim();
    if s.is_empty() {
        return false;
    }
    // Plain numeric MIDI note tokens in UTAU are unsigned integers in `[12..=127]` (`C0..G9`),
    // never negative offsets and never `"0"` (which is standard wavtool `stp = 0`).
    if s.bytes().all(|b| b.is_ascii_digit()) {
        return s
            .parse::<u16>()
            .is_ok_and(|midi| (12..=127).contains(&midi));
    }
    let bytes = s.as_bytes();
    if !bytes[0].is_ascii_alphabetic() || !('A'..='G').contains(&(bytes[0] as char)) {
        return false;
    }
    let mut idx = 1;
    if idx < bytes.len() && (bytes[idx] == b'#' || bytes[idx] == b'b') {
        idx += 1;
    }
    if idx >= bytes.len() {
        return false;
    }
    let oct = &s[idx..];
    let oct_digits = oct.strip_prefix('-').unwrap_or(oct);
    !oct_digits.is_empty() && oct_digits.bytes().all(|b| b.is_ascii_digit())
}

fn normalized_exe_key(p: &Path) -> String {
    let abs = std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
    let raw = abs.to_string_lossy();
    if cfg!(windows) {
        raw.replace('/', "\\").to_ascii_lowercase()
    } else {
        raw.into_owned()
    }
}

/// Detects whether `melos` CLI invocation is acting as Wavtool vs Resampler
/// (supports copying `melos.exe` directly into `OpenUtau/Wavtools/` Moresampler-style).
pub fn looks_like_wavtool_invocation(raw_args: &[String]) -> bool {
    if let Ok(role) = std::env::var(brand::ENV_ROLE) {
        let lower = role.trim().to_ascii_lowercase();
        if lower == "wavtool" {
            return true;
        }
        if lower == "resampler" {
            return false;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let stem = exe
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if stem.contains("wavtool") || brand::has_wavtool_name(&stem) {
            return true;
        }
        if let Some(parent_name) = exe
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
        {
            let pl = parent_name.to_ascii_lowercase();
            if pl == "wavtools" || pl == "wavtool" {
                return true;
            }
            if pl == "resamplers" || pl == "resampler" {
                return false;
            }
        }
        let exe_key = normalized_exe_key(&exe);
        let matches_tool = lookup_env_case_insensitive("tool")
            .map(|v| v.trim().trim_matches('"').to_string())
            .filter(|v| !v.is_empty())
            .is_some_and(|v| normalized_exe_key(Path::new(&v)) == exe_key);
        let matches_resamp = lookup_env_case_insensitive("resamp")
            .map(|v| v.trim().trim_matches('"').to_string())
            .filter(|v| !v.is_empty())
            .is_some_and(|v| normalized_exe_key(Path::new(&v)) == exe_key);
        if matches_tool && !matches_resamp {
            return true;
        }
        if matches_resamp && !matches_tool {
            return false;
        }
    }
    if raw_args.iter().any(|a| {
        a == "--commit" || a.starts_with("--batch-id") || a.starts_with("--expected-steps")
    }) {
        return true;
    }
    if raw_args.len() >= 4 {
        if raw_args[3].contains('@') {
            return true;
        }
        if !is_valid_midi_note_token(&raw_args[2]) && parse_f64_locale_safe(&raw_args[2]).is_ok() {
            return true;
        }
        // Disambiguate when `stp` is an integer in `12..=127` (e.g. `melos out.wav in.wav 100 500`):
        // UTAU resampler passes scientific pitch names (`C4`, `F#3`), whereas bare digits at arg[2]
        // with numeric envelope p1 at arg[4] (without `!tempo`) or existing cursor/input arg[1] is wavtool.
        if raw_args[2].trim().bytes().all(|b| b.is_ascii_digit())
            && parse_f64_locale_safe(&raw_args[3]).is_ok()
        {
            if raw_args.len() >= 5
                && !raw_args[4].trim().is_empty()
                && parse_f64_locale_safe(&raw_args[4]).is_ok()
                && !raw_args.get(11).is_some_and(|s| s.trim().starts_with('!'))
                && !raw_args.get(10).is_some_and(|s| s.trim().starts_with('!'))
            {
                return true;
            }
            if raw_args.len() == 4 {
                let p0 = Path::new(raw_args[0].trim());
                let p1 = Path::new(raw_args[1].trim());
                if has_active_standalone_cursor(p0) || (!p0.is_file() && p1.is_file()) {
                    return true;
                }
            }
        }
        // $direct wavtool args have numeric stp + decimal duration (`{dur:F1}`) or 2-token env (`len == 6`)
        if parse_f64_locale_safe(&raw_args[2]).is_ok() {
            let dur_tok = raw_args[3].trim();
            if (dur_tok.contains('.') || dur_tok.contains(','))
                && parse_f64_locale_safe(dur_tok).is_ok()
            {
                return true;
            }
            if raw_args.len() == 6
                && parse_f64_locale_safe(dur_tok).is_ok()
                && !raw_args[4].trim().is_empty()
                && parse_f64_locale_safe(&raw_args[4]).is_ok()
                && parse_f64_locale_safe(&raw_args[5]).is_ok()
            {
                return true;
            }
        }
        // $direct wavtool args have numeric dur + >=7 numeric env tokens without `!tempo` at index 11
        if raw_args.len() >= 11
            && raw_args[4..11]
                .iter()
                .all(|t| parse_f64_locale_safe(t).is_ok())
            && !raw_args.get(11).is_some_and(|s| s.trim().starts_with('!'))
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use hifi_core::wavtool::parse_wavtool_duration_ms as parse_duration_ms_lightweight;

    #[test]
    fn dual_role_detection_distinguishes_resampler_vs_wavtool() {
        // Resampler call (4 args and 13 args)
        let res_min: Vec<String> = ["in.wav", "out.wav", "A4", "100"]
            .into_iter()
            .map(String::from)
            .collect();
        assert!(!looks_like_wavtool_invocation(&res_min));

        let res_full: Vec<String> = [
            "in.wav", "out.wav", "C#4", "100", "g-5", "0", "300", "50", "-200", "100", "0", "!120",
            "AA",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        assert!(!looks_like_wavtool_invocation(&res_full));

        // Classic wavtool call (`480@120+0`)
        let wt_classic: Vec<String> = [
            "cat.wav",
            "res-1.wav",
            "0",
            "480@120+0",
            "0",
            "5",
            "35",
            "0",
            "100",
            "100",
            "0",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        assert!(looks_like_wavtool_invocation(&wt_classic));

        // $direct wavtool call (float stp / numeric env tokens without !tempo at idx 11)
        let wt_direct: Vec<String> = [
            "cat.wav", "src.wav", "10.5", "250.0", "0", "5", "35", "0", "100", "100", "0", "0",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        assert!(looks_like_wavtool_invocation(&wt_direct));

        // Integer MIDI pitch "60" with stp=0? Wait: check 13-arg resampler starting with MIDI integer "60":
        let res_midi_num: Vec<String> = [
            "in.wav", "out.wav", "60", "100", "", "0", "500", "0", "0", "100", "0", "!120", "AA",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        assert!(!looks_like_wavtool_invocation(&res_midi_num));

        // $direct wavtool call with stp="0" and decimal dur="250.0" (4 args and 6 args)
        let wt_direct_4: Vec<String> = ["cat.wav", "src.wav", "0", "250.0"]
            .into_iter()
            .map(String::from)
            .collect();
        assert!(looks_like_wavtool_invocation(&wt_direct_4));

        let wt_direct_2tok: Vec<String> = ["cat.wav", "src.wav", "0", "250", "0", "10"]
            .into_iter()
            .map(String::from)
            .collect();
        assert!(looks_like_wavtool_invocation(&wt_direct_2tok));

        // 4-arg integer-ms wavtool calls (`stp = 0`, `stp = -20`, `stp = 150`) must NEVER misroute to Resampler!
        for stp_tok in ["0", "-20", "150"] {
            let wt_int_4: Vec<String> = ["cat.wav", "src.wav", stp_tok, "500"]
                .into_iter()
                .map(String::from)
                .collect();
            assert!(
                looks_like_wavtool_invocation(&wt_int_4),
                "4-arg integer wavtool call with stp='{stp_tok}' was misclassified as resampler"
            );
        }

        assert!(parse_duration_ms_lightweight("480@inf").is_err());
        assert!(parse_duration_ms_lightweight("NaN").is_err());
        assert!(parse_duration_ms_lightweight("480@120+inf").is_err());
    }

    #[test]
    fn mixed_bat_payload_marks_external_resampler_force_direct_audio_without_hijack() {
        let dir = tempfile::tempdir().unwrap();
        let out_wav = dir.path().join("cat-mix.wav");
        let mel_note = dir.path().join("mel-0.wav");
        let ext_note = dir.path().join("ext-1.wav");
        let bat_text = format!(
            "@set oto={dir}\r\n\
             @set tool=C:\\Wavtools\\melos-wavtool.exe\r\n\
             @set output={out}\r\n\
             @set helper=temp_helper.bat\r\n\
             @set cachedir={dir}\r\n\
             @set resamp=C:\\Resamplers\\melos.exe\r\n\
             @set params=100 0 !120 AA\r\n\
             @set flag=\"g-5\"\r\n\
             @set vel=100\r\n\
             @set temp=\"{mel}\"\r\n\
             @call %helper% \"%oto%\\a.wav\" C4 480@120 0 0 300 0 0 0\r\n\
             @set resamp=C:\\Resamplers\\moresampler.exe\r\n\
             @set flag=\"Mt60\"\r\n\
             @set temp=\"{ext}\"\r\n\
             @call %helper% \"%oto%\\i.wav\" D4 480@120 0 0 300 0 0 1\r\n",
            dir = dir.path().display(),
            out = out_wav.display(),
            mel = mel_note.display(),
            ext = ext_note.display()
        );
        let bat_info = crate::bat_inspector::parse_temp_bat_bytes(
            dir.path().join("temp.bat"),
            bat_text.as_bytes(),
            999,
            0,
        );

        let parsed_mel = parse_wavtool_cli(&[
            out_wav.to_string_lossy().into_owned(),
            mel_note.to_string_lossy().into_owned(),
            "0".into(),
            "480@120".into(),
        ])
        .unwrap();
        let json_mel: serde_json::Value = serde_json::from_str(
            &build_wavtool_payload_with_inspection(&parsed_mel, Some(&bat_info)),
        )
        .unwrap();
        assert!(json_mel.get("fallback_resampler_args").unwrap().is_array());
        assert!(json_mel.get("force_direct_audio").is_none());

        let parsed_ext = parse_wavtool_cli(&[
            out_wav.to_string_lossy().into_owned(),
            ext_note.to_string_lossy().into_owned(),
            "0".into(),
            "480@120".into(),
        ])
        .unwrap();
        let json_ext: serde_json::Value = serde_json::from_str(
            &build_wavtool_payload_with_inspection(&parsed_ext, Some(&bat_info)),
        )
        .unwrap();
        assert!(json_ext.get("fallback_resampler_args").unwrap().is_null());
        assert_eq!(json_ext.get("force_direct_audio").unwrap(), true);
    }

    #[test]
    fn run_wavtool_operates_standalone_without_server_for_external_bat_and_direct_cli() {
        use hifi_core::audio::{read_wav_raw, write_wav, AudioBuffer, DEFAULT_SAMPLE_RATE};

        let dir = tempfile::tempdir().unwrap();
        let n0 = dir.path().join("ext-0.wav");
        let n1 = dir.path().join("ext-1.wav");
        write_wav(
            &n0,
            &AudioBuffer::new(vec![0.5_f32; 8820], DEFAULT_SAMPLE_RATE, 1),
        )
        .unwrap();
        write_wav(
            &n1,
            &AudioBuffer::new(vec![0.5_f32; 8820], DEFAULT_SAMPLE_RATE, 1),
        )
        .unwrap();

        // Case 1: Pure external engine temp.bat -> bypasses server completely
        let bat_out = dir.path().join("cat-pure-ext.wav");
        let bat_body = format!(
            "@set oto={d}\r\n\
             @set tool=C:\\Wavtools\\melos-wavtool.exe\r\n\
             @set output={out}\r\n\
             @set helper=temp_helper.bat\r\n\
             @set cachedir={d}\r\n\
             @set resamp=C:\\Resamplers\\moresampler.exe\r\n\
             @set temp=\"{n0}\"\r\n\
             @call %helper% \"%oto%\\a.wav\" C4 240@120 0 0 200 0 0 0\r\n\
             @set temp=\"{n1}\"\r\n\
             @call %helper% \"%oto%\\i.wav\" D4 240@120 0 0 200 0 0 1\r\n",
            d = dir.path().display(),
            out = bat_out.display(),
            n0 = n0.display(),
            n1 = n1.display(),
        );
        fs::write(dir.path().join("temp.bat"), bat_body).unwrap();

        let code0 = run_wavtool(&[
            bat_out.to_string_lossy().into_owned(),
            n0.to_string_lossy().into_owned(),
            "0".into(),
            "200.0".into(),
            "0".into(),
            "5".into(),
            "50".into(),
            "0".into(),
            "100".into(),
            "100".into(),
            "0".into(),
            "0".into(),
        ]);
        assert_eq!(code0, 0);

        let code1 = run_wavtool(&[
            bat_out.to_string_lossy().into_owned(),
            n1.to_string_lossy().into_owned(),
            "0".into(),
            "200.0".into(),
            "0".into(),
            "50".into(),
            "5".into(),
            "0".into(),
            "100".into(),
            "100".into(),
            "0".into(),
            "50".into(),
        ]);
        assert_eq!(code1, 0);

        // 200 ms + 200 ms - 50 ms overlap = 350 ms = 15,435 samples
        let rendered = read_wav_raw(&bat_out).unwrap();
        assert_eq!(rendered.samples.len(), 15_435);
        assert!((rendered.samples[7700] - 0.5).abs() < 2e-3);

        // Case 2: Direct CLI without temp.bat against an unused port -> falls through to standalone cleanly
        let sub = dir.path().join("no_bat");
        fs::create_dir_all(&sub).unwrap();
        let cli_out = sub.join("direct-cli.wav");
        // Bind an ephemeral listener and immediately drop it to obtain a closed local port
        let closed_port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        std::env::set_var(brand::ENV_PORT, closed_port.to_string());
        let cli_code = run_wavtool(&[
            cli_out.to_string_lossy().into_owned(),
            n0.to_string_lossy().into_owned(),
            "0".into(),
            "150.0".into(),
        ]);
        assert_eq!(cli_code, 0);
        assert_eq!(read_wav_raw(&cli_out).unwrap().samples.len(), 6615);

        // Case 3: Step 2 on `cli_out` (with active local `MWCURS03` cursor) bypasses network completely,
        // succeeding even if the port variable now points to a stalling/hanging TCP listener!
        let stall_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let stall_port = stall_listener.local_addr().unwrap().port();
        std::env::set_var(brand::ENV_PORT, stall_port.to_string());
        let step2_code = run_wavtool_with_read_timeout(
            &[
                cli_out.to_string_lossy().into_owned(),
                n1.to_string_lossy().into_owned(),
                "0".into(),
                "150.0".into(),
                "0".into(),
                "50".into(),
                "5".into(),
                "0".into(),
                "100".into(),
                "100".into(),
                "0".into(),
                "50".into(),
            ],
            Duration::from_millis(120),
        );
        assert_eq!(step2_code, 0);
        // 150 + 150 - 50 = 250 ms = 11,025 samples
        assert_eq!(read_wav_raw(&cli_out).unwrap().samples.len(), 11_025);

        // Case 4: Anti-split-brain guard! Fresh output file (no local cursor) against a listening server
        // that accepts TCP + POST and then times out MUST return exit code 1 and MUST NOT write `split_out` locally!
        let split_out = sub.join("split-brain-guard.wav");
        let accept_thread = std::thread::spawn(move || {
            use std::io::Read;
            if let Ok((mut s, _)) = stall_listener.accept() {
                let mut buf = [0u8; 512];
                let _ = s.read(&mut buf);
                std::thread::sleep(Duration::from_millis(250));
            }
        });
        let timeout_code = run_wavtool_with_read_timeout(
            &[
                split_out.to_string_lossy().into_owned(),
                n0.to_string_lossy().into_owned(),
                "0".into(),
                "150.0".into(),
            ],
            Duration::from_millis(100),
        );
        std::env::remove_var(brand::ENV_PORT);
        let _ = accept_thread.join();

        assert_eq!(
            timeout_code, 1,
            "post-send HTTP read timeout must fail with code 1 instead of split-brain local fallback"
        );
        assert!(
            !split_out.exists(),
            "split-brain guard violated: local standalone wrote output_file while server held request!"
        );

        // Case 5: Mixed-engine `%resamp%` WITHOUT matched `temp.bat` when `hifiserver` IS listening
        // and no local standalone cursor owns `mixed_no_bat_out`: MUST forward to server with
        // `"force_direct_audio": true` instead of bypassing server and causing split-brain!
        let live_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let live_port = live_listener.local_addr().unwrap().port();
        let mixed_no_bat_out = sub.join("mixed-no-bat.wav");
        let recv_thread = std::thread::spawn(move || {
            use std::io::{Read, Write};
            let (mut s, _) = live_listener.accept().unwrap();
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            loop {
                let n = s.read(&mut buf).unwrap();
                if n == 0 {
                    break;
                }
                raw.extend_from_slice(&buf[..n]);
                if let Some(hdr_end) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                    let hdr_str = String::from_utf8_lossy(&raw[..hdr_end]);
                    let clen: usize = hdr_str
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            k.trim()
                                .eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse::<usize>().ok())?
                        })
                        .unwrap_or(0);
                    if raw.len() >= hdr_end + 4 + clen {
                        let body = String::from_utf8_lossy(&raw[hdr_end + 4..hdr_end + 4 + clen])
                            .into_owned();
                        let resp =
                            "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nOK";
                        s.write_all(resp.as_bytes()).unwrap();
                        return body;
                    }
                }
            }
            String::new()
        });
        std::env::set_var(brand::ENV_PORT, live_port.to_string());
        std::env::set_var("resamp", r"C:\Resamplers\moresampler.exe");
        let fwd_code = run_wavtool(&[
            mixed_no_bat_out.to_string_lossy().into_owned(),
            n0.to_string_lossy().into_owned(),
            "0".into(),
            "150.0".into(),
        ]);
        std::env::remove_var("resamp");
        std::env::remove_var(brand::ENV_PORT);
        assert_eq!(fwd_code, 0);
        let fwd_json: serde_json::Value =
            serde_json::from_str(&recv_thread.join().unwrap()).unwrap();
        assert_eq!(
            fwd_json.get("force_direct_audio").and_then(|v| v.as_bool()),
            Some(true)
        );
        assert!(
            !mixed_no_bat_out.exists(),
            "server handled request; local fallback must not write disk"
        );
    }
}
