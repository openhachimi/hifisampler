//! Compile-time product identity of the `melos` / `melos-wavtool` clients.
//!
//! Every name the clients use to recognize themselves in `temp.bat`, to find their server and to
//! keep their files apart from other engines is defined here. Engines that reuse the clients with
//! their own server can override it at build time:
//!
//! | Variable | Default |
//! | :--- | :--- |
//! | `MELOS_BRAND_ID` | `melos` |
//! | `MELOS_BRAND_NAME` | `Melos` |
//! | `MELOS_BRAND_PORT` | `8574` |
//!
//! `hifi_server` is not covered: it always identifies itself as Melos.

/// Executable name prefix, and the stem of every other name below.
pub const ID: &str = env!("BRAND_ID");
/// Name shown in messages.
pub const NAME: &str = env!("BRAND_NAME");
/// Default server port.
pub const DEFAULT_PORT: u16 = parse_port(env!("BRAND_PORT"));

pub const WAVTOOL_NAME: &str = concat!(env!("BRAND_ID"), "-wavtool");
/// Server executable stem, also the name expected in its `/health` response.
pub const SERVER_NAME: &str = concat!(env!("BRAND_ID"), "-server");
pub const SERVER_EXE: &str = concat!(env!("BRAND_ID"), "-server.exe");
pub const START_BAT: &str = concat!(env!("BRAND_ID"), "-start.bat");
pub const START_SH: &str = concat!(env!("BRAND_ID"), "-start.sh");
pub const SERVER_CONFIG_FILE: &str = concat!(env!("BRAND_ID"), "-server.yaml");
pub const SERVER_DEFAULT_CONFIG_FILE: &str = concat!(env!("BRAND_ID"), "-server.default.yaml");
pub const SERVER_LOG_FILE: &str = concat!(env!("BRAND_ID"), "-server.log");
/// Directory under the user's home holding the server locator beacon.
pub const HOME_DIR: &str = concat!(".", env!("BRAND_ID"));
/// Appended to a note WAV path to name its phrase sidecar.
pub const SIDECAR_SUFFIX: &str = concat!(".", env!("BRAND_ID"));

pub const ENV_PORT: &str = concat!(env!("BRAND_ENV_PREFIX"), "_PORT");
pub const ENV_HOME: &str = concat!(env!("BRAND_ENV_PREFIX"), "_HOME");
pub const ENV_SERVER_EXE: &str = concat!(env!("BRAND_ENV_PREFIX"), "_SERVER_EXE");
pub const ENV_ROLE: &str = concat!(env!("BRAND_ENV_PREFIX"), "_ROLE");
pub const ENV_PHRASE_PREPARE: &str = concat!(env!("BRAND_ENV_PREFIX"), "_PHRASE_PREPARE");

const fn parse_port(s: &str) -> u16 {
    match u16::from_str_radix(s, 10) {
        Ok(port) => port,
        Err(_) => panic!("invalid BRAND_PORT"),
    }
}

/// Returns true if a lowercase executable stem is the resampler: `melos`, `melos-*` or `melos_*`,
/// but not the wavtool.
pub fn is_resampler_stem(stem: &str) -> bool {
    !stem.contains("wavtool")
        && stem
            .strip_prefix(ID)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with(['-', '_']))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Installed copies depend on these names, so the defaults must not drift.
    #[test]
    fn default_brand_is_melos() {
        if ID != "melos" {
            return;
        }
        assert_eq!(WAVTOOL_NAME, "melos-wavtool");
        assert_eq!(SERVER_NAME, "melos-server");
        assert_eq!(SERVER_EXE, "melos-server.exe");
        assert_eq!(START_BAT, "melos-start.bat");
        assert_eq!(START_SH, "melos-start.sh");
        assert_eq!(SERVER_CONFIG_FILE, "melos-server.yaml");
        assert_eq!(SERVER_DEFAULT_CONFIG_FILE, "melos-server.default.yaml");
        assert_eq!(SERVER_LOG_FILE, "melos-server.log");
        assert_eq!(HOME_DIR, ".melos");
        assert_eq!(SIDECAR_SUFFIX, ".melos");
        assert_eq!(ENV_PORT, "MELOS_PORT");
        assert_eq!(ENV_HOME, "MELOS_HOME");
        assert_eq!(ENV_SERVER_EXE, "MELOS_SERVER_EXE");
        assert_eq!(ENV_ROLE, "MELOS_ROLE");
        assert_eq!(ENV_PHRASE_PREPARE, "MELOS_PHRASE_PREPARE");
    }

    #[test]
    fn resampler_stem_requires_a_separator_and_excludes_the_wavtool() {
        assert!(is_resampler_stem(ID));
        assert!(is_resampler_stem(&format!("{ID}-0.2.1")));
        assert!(is_resampler_stem(&format!("{ID}_dev")));
        assert!(!is_resampler_stem(WAVTOOL_NAME));
        assert!(!is_resampler_stem(&format!("{ID}x")));
        assert!(!is_resampler_stem("moresampler"));
        assert!(!is_resampler_stem(""));
    }
}
