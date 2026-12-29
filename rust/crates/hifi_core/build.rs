//! Resolves the compile-time client brand (see `src/brand.rs`). Defaults reproduce Melos exactly.

use std::env;

fn setting(key: &str, default: &str) -> String {
    println!("cargo:rerun-if-env-changed={key}");
    env::var(key)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| default.to_string())
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    let id = setting("MELOS_BRAND_ID", "melos");
    let name = setting("MELOS_BRAND_NAME", "Melos");
    let port = setting("MELOS_BRAND_PORT", "8574");
    let wavtool = setting("MELOS_BRAND_WAVTOOL_NAME", &format!("{id}-wavtool"));

    // The ID becomes part of file names, directory names and environment variable names.
    // `wavtool` is reserved: the client tells its resampler and wavtool roles apart by that word.
    assert!(
        id.starts_with(|c: char| c.is_ascii_lowercase())
            && id
                .chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
            && !id.contains("wavtool"),
        "MELOS_BRAND_ID must match [a-z][a-z0-9_]* and must not contain `wavtool`: {id:?}"
    );
    assert!(
        !name.contains(['\n', '\r']),
        "MELOS_BRAND_NAME must be a single line"
    );
    assert!(
        port.parse::<u16>().is_ok_and(|p| p > 0),
        "MELOS_BRAND_PORT must be in 1..=65535: {port:?}"
    );
    // Compared with lowercase executable stems, and also used as a directory name.
    assert!(
        wavtool.starts_with(|c: char| c.is_ascii_lowercase())
            && wavtool
                .chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '-'),
        "MELOS_BRAND_WAVTOOL_NAME must match [a-z][a-z0-9_-]*: {wavtool:?}"
    );
    assert!(
        wavtool != "wavtool",
        "MELOS_BRAND_WAVTOOL_NAME must differ from UTAU's own `wavtool`"
    );
    // Otherwise the resampler would be taken for the wavtool.
    assert!(
        id != wavtool && !id.starts_with(&format!("{wavtool}_")),
        "MELOS_BRAND_WAVTOOL_NAME must not match MELOS_BRAND_ID: {wavtool:?}"
    );
    assert!(
        wavtool != format!("{id}-server"),
        "MELOS_BRAND_WAVTOOL_NAME must differ from the server name: {wavtool:?}"
    );

    println!("cargo:rustc-env=BRAND_ID={id}");
    println!(
        "cargo:rustc-env=BRAND_ENV_PREFIX={}",
        id.to_ascii_uppercase()
    );
    println!("cargo:rustc-env=BRAND_NAME={name}");
    println!("cargo:rustc-env=BRAND_PORT={port}");
    println!("cargo:rustc-env=BRAND_WAVTOOL_NAME={wavtool}");
}
