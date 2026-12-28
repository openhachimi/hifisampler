//! `hifi_client`: Fast-path UTAU resampler & phrase wavtool CLI clients (`melos`, `melos-wavtool`).

pub mod args;
pub mod bat_inspector;
pub mod config;
pub mod http;
pub mod launcher;
pub mod wavtool_cli;

use args::{is_null_output, normalize_utau_raw_args, parse_utau_args, resolve_client_path};
use bat_inspector::locate_and_inspect_temp_bat;
use config::{resolve_server_location, resolve_target_port};
use hifi_core::brand;
use http::build_request_payload;
use launcher::{
    communicate_with_server_path, ensure_server_running_with_mode, try_optimistic_post_path,
    FastPathOutcome,
};
use serde::Serialize;
use std::path::Path;
use wavtool_cli::{looks_like_wavtool_invocation, run_wavtool};

#[derive(Serialize)]
struct ClientPrefetchPayload {
    current_args: Vec<String>,
    upcoming_args: Vec<Vec<String>>,
}

/// Execute single-note CLI client workflow (`POST /`) and return exit code.
pub fn run(raw_args: &[String]) -> i32 {
    if raw_args.len() == 1 && (raw_args[0] == "-V" || raw_args[0] == "--version") {
        println!("{} {}", brand::ID, env!("CARGO_PKG_VERSION"));
        return 0;
    }
    run_resampler_with_endpoint(raw_args, "/", true)
}

/// Execute `melos` CLI: routes to wavtool when invoked in wavtool role/signature, or checks
/// `temp.bat` to route `melos` -> `/phrase/prepare` when paired with `melos-wavtool`, falling back
/// cleanly to single-note `POST /`.
pub fn run_melos(raw_args: &[String]) -> i32 {
    if raw_args.len() == 1 && (raw_args[0] == "-V" || raw_args[0] == "--version") {
        if looks_like_wavtool_invocation(raw_args) {
            println!("{} {}", brand::WAVTOOL_NAME, env!("CARGO_PKG_VERSION"));
        } else {
            println!("{} {}", brand::ID, env!("CARGO_PKG_VERSION"));
        }
        return 0;
    }
    if raw_args.is_empty() {
        eprintln!("[Main] No arguments provided.");
        return 1;
    }
    if looks_like_wavtool_invocation(raw_args) {
        return run_wavtool(raw_args);
    }

    let mut prefetch_upcoming: Option<Vec<Vec<String>>> = None;
    let endpoint = match parse_utau_args(raw_args) {
        Ok(parsed) => {
            if !is_null_output(&parsed.out_file) {
                let forced = std::env::var(brand::ENV_PHRASE_PREPARE)
                    .ok()
                    .is_some_and(|v| v.trim() == "1");
                if forced {
                    "/phrase/prepare"
                } else if let Some(info) =
                    locate_and_inspect_temp_bat(Some(Path::new(&parsed.out_file)), None)
                {
                    if info.is_active_melos_phrase_for_note(&parsed.out_file)
                        && info.matches_inherited_batch_env()
                    {
                        prefetch_upcoming =
                            info.upcoming_prefetch_jobs_if_first_active(&parsed.out_file);
                        "/phrase/prepare"
                    } else {
                        "/"
                    }
                } else {
                    "/"
                }
            } else {
                "/"
            }
        }
        Err(_) => "/",
    };

    if endpoint == "/phrase/prepare" {
        if let Some(upcoming_raw) = prefetch_upcoming.filter(|u| !u.is_empty()) {
            return run_resampler_with_prefetch(raw_args, upcoming_raw);
        }
    }

    run_resampler_with_endpoint(raw_args, endpoint, true)
}

fn run_resampler_with_prefetch(raw_args: &[String], upcoming_raw: Vec<Vec<String>>) -> i32 {
    if let Err(msg) = parse_utau_args(raw_args) {
        eprintln!("[Main] {msg}");
        return 1;
    }

    let mut wire_args = normalize_utau_raw_args(raw_args);
    if wire_args.len() >= 2 {
        wire_args[0] = resolve_client_path(&wire_args[0]);
        wire_args[1] = resolve_client_path(&wire_args[1]);
    }
    let upcoming_args: Vec<Vec<String>> = upcoming_raw
        .into_iter()
        .map(|mut job| {
            if job.len() >= 2 {
                job[0] = resolve_client_path(&job[0]);
                job[1] = resolve_client_path(&job[1]);
            }
            job
        })
        .collect();

    let Ok(prefetch_json) = serde_json::to_string(&ClientPrefetchPayload {
        current_args: wire_args.clone(),
        upcoming_args,
    }) else {
        return run_resampler_with_endpoint(raw_args, "/phrase/prepare", true);
    };

    let port = resolve_target_port();
    match try_optimistic_post_path(port, "/phrase/prefetch", &prefetch_json, "application/json") {
        FastPathOutcome::Succeeded => return 0,
        FastPathOutcome::NotFound404 => {
            return run_resampler_with_endpoint(raw_args, "/phrase/prepare", true);
        }
        FastPathOutcome::FatalError => return 1,
        FastPathOutcome::NeedsEnsureServer => {}
    }

    let loc = resolve_server_location();
    let port = resolve_target_port();
    if let Err(err) = ensure_server_running_with_mode(port, &loc, true) {
        eprintln!("[Main] Exiting due to critical error: {err}");
        return 1;
    }

    match try_optimistic_post_path(port, "/phrase/prefetch", &prefetch_json, "application/json") {
        FastPathOutcome::Succeeded => return 0,
        FastPathOutcome::NotFound404 => {
            return run_resampler_with_endpoint(raw_args, "/phrase/prepare", true);
        }
        FastPathOutcome::NeedsEnsureServer | FastPathOutcome::FatalError => {}
    }

    let (fallback_payload, fallback_media) = build_request_payload(&wire_args);
    if let Err(err) =
        communicate_with_server_path(port, "/phrase/prepare", &fallback_payload, fallback_media)
    {
        eprintln!("{err}");
        return 1;
    }
    0
}

pub fn run_resampler_with_endpoint(
    raw_args: &[String],
    endpoint: &str,
    require_native_server: bool,
) -> i32 {
    if raw_args.is_empty() {
        eprintln!("[Main] No arguments provided.");
        return 1;
    }

    if let Err(msg) = parse_utau_args(raw_args) {
        eprintln!("[Main] {msg}");
        return 1;
    }

    let mut wire_args = normalize_utau_raw_args(raw_args);
    if wire_args.len() >= 2 {
        wire_args[0] = resolve_client_path(&wire_args[0]);
        wire_args[1] = resolve_client_path(&wire_args[1]);
    }

    let port = resolve_target_port();
    let (payload, media_type) = build_request_payload(&wire_args);

    match try_optimistic_post_path(port, endpoint, &payload, media_type) {
        FastPathOutcome::Succeeded => return 0,
        FastPathOutcome::FatalError | FastPathOutcome::NotFound404 => return 1,
        FastPathOutcome::NeedsEnsureServer => {}
    }

    let loc = resolve_server_location();
    let port = resolve_target_port();
    if let Err(err) = ensure_server_running_with_mode(port, &loc, require_native_server) {
        eprintln!("[Main] Exiting due to critical error: {err}");
        return 1;
    }

    if let Err(err) = communicate_with_server_path(port, endpoint, &payload, media_type) {
        eprintln!("{err}");
        return 1;
    }

    0
}
