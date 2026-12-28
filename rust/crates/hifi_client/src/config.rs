use hifi_core::brand;
use serde::Deserialize;
use std::fs;
use std::path::{Path, PathBuf};

pub const DEFAULT_PORT: u16 = brand::DEFAULT_PORT;
pub const MELOS_SERVER_CONFIG_FILE: &str = brand::SERVER_CONFIG_FILE;
pub const MELOS_SERVER_DEFAULT_CONFIG_FILE: &str = brand::SERVER_DEFAULT_CONFIG_FILE;

#[derive(Debug, Clone, Default)]
pub struct ServerLocation {
    pub server_root: Option<PathBuf>,
    pub server_exe: Option<PathBuf>,
    pub launcher_script: Option<PathBuf>,
}

#[derive(Debug, Deserialize)]
pub struct ServerBeacon {
    pub product: Option<String>,
    pub schema: Option<u32>,
    pub version: Option<String>,
    pub server_root: Option<String>,
    pub server_exe: Option<String>,
    pub port: Option<u16>,
    pub managed: Option<bool>,
}

impl ServerBeacon {
    /// Rejects legacy v1 beacons (e.g. pointing to `hifiserver.exe` or missing `schema >= 2`)
    /// so upgrading Melos never launches an older or Hifisampler daemon.
    pub fn is_valid_melos_v2(&self) -> bool {
        if self.schema.unwrap_or(0) < 2 {
            return false;
        }
        if let Some(ref prod) = self.product {
            if !prod.eq_ignore_ascii_case(brand::ID) {
                return false;
            }
        } else {
            return false;
        }
        if let Some(ref s_exe) = self.server_exe {
            let fname = Path::new(s_exe)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("");
            if !fname.eq_ignore_ascii_case(server_bin_name()) {
                return false;
            }
        }
        true
    }
}

/// Resolve the current user's home directory across Windows and POSIX.
pub fn home_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        if let Ok(profile) = std::env::var("USERPROFILE") {
            if !profile.trim().is_empty() {
                return Some(PathBuf::from(profile));
            }
        }
        if let (Ok(drive), Ok(path)) = (std::env::var("HOMEDRIVE"), std::env::var("HOMEPATH")) {
            let combined = format!("{drive}{path}");
            if !combined.trim().is_empty() {
                return Some(PathBuf::from(combined));
            }
        }
        std::env::var("HOME")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
    }
    #[cfg(not(windows))]
    {
        std::env::var("HOME")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
    }
}

pub fn beacon_file_path() -> Option<PathBuf> {
    home_dir().map(|h| h.join(brand::HOME_DIR).join("server.json"))
}

pub fn read_beacon() -> Option<ServerBeacon> {
    let path = beacon_file_path()?;
    read_beacon_from_path(&path)
}

pub fn read_beacon_from_path(path: &Path) -> Option<ServerBeacon> {
    let content = fs::read_to_string(path).ok()?;
    let parsed = serde_json::from_str::<ServerBeacon>(&content).ok()?;
    parsed.is_valid_melos_v2().then_some(parsed)
}

/// Resolve target HTTP port with priority:
/// 1. `MELOS_PORT` environment variable (never `HIFISAMPLER_PORT`)
/// 2. `~/.melos/server.json` (schema v2) `"port"`
/// 3. Optional `"port"` in `melos-server.yaml` (never `config.yaml`)
/// 4. Default `8574`
pub fn resolve_target_port() -> u16 {
    let beacon = read_beacon();
    let config_port = find_port_in_nearby_config();
    let env_port = std::env::var(brand::ENV_PORT)
        .ok()
        .filter(|v| !v.trim().is_empty());
    resolve_target_port_with(
        env_port.as_deref(),
        beacon.as_ref().and_then(|b| b.port),
        config_port,
    )
}

pub fn resolve_target_port_with(
    env_port: Option<&str>,
    beacon_port: Option<u16>,
    config_port: Option<u16>,
) -> u16 {
    if let Some(raw) = env_port {
        if let Ok(port) = raw.trim().parse::<u16>() {
            if port > 0 {
                return port;
            }
        }
    }
    if let Some(port) = beacon_port {
        if port > 0 {
            return port;
        }
    }
    if let Some(port) = config_port {
        if port > 0 {
            return port;
        }
    }
    DEFAULT_PORT
}

fn find_port_in_nearby_config() -> Option<u16> {
    let mut dirs = Vec::new();
    if let Ok(home) = std::env::var(brand::ENV_HOME) {
        if !home.trim().is_empty() {
            dirs.push(PathBuf::from(home.trim()));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            dirs.push(parent.to_path_buf());
        }
    }
    if let Some(b) = read_beacon() {
        if let Some(sr) = b.server_root {
            if !sr.trim().is_empty() {
                dirs.push(PathBuf::from(sr));
            }
        }
    }

    for dir in dirs {
        for fname in [MELOS_SERVER_CONFIG_FILE, MELOS_SERVER_DEFAULT_CONFIG_FILE] {
            let cfg = dir.join(fname);
            if cfg.is_file() {
                if let Some(port) = parse_yaml_port_line(&cfg) {
                    return Some(port);
                }
            }
        }
    }
    None
}

fn parse_yaml_port_line(path: &Path) -> Option<u16> {
    let text = fs::read_to_string(path).ok()?;
    for line in text.lines() {
        let trimmed = line.split('#').next().unwrap_or("").trim();
        if let Some(rest) = trimmed.strip_prefix("port:") {
            if let Ok(p) = rest
                .trim()
                .trim_matches('"')
                .trim_matches('\'')
                .parse::<u16>()
            {
                if p > 0 {
                    return Some(p);
                }
            }
        }
    }
    None
}

pub fn server_bin_name() -> &'static str {
    if cfg!(windows) {
        brand::SERVER_EXE
    } else {
        brand::SERVER_NAME
    }
}

pub fn launcher_script_name() -> &'static str {
    if cfg!(windows) {
        brand::START_BAT
    } else {
        brand::START_SH
    }
}

fn is_server_root_dir(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let bin = server_bin_name();
    dir.join(MELOS_SERVER_CONFIG_FILE).is_file()
        || dir.join(MELOS_SERVER_DEFAULT_CONFIG_FILE).is_file()
        || dir.join(launcher_script_name()).is_file()
        || dir.join(bin).is_file()
        || dir
            .join("rust")
            .join("target")
            .join("release")
            .join(bin)
            .is_file()
        || dir
            .join("rust")
            .join("target")
            .join("debug")
            .join(bin)
            .is_file()
}

fn find_server_exe_in_candidates(
    exe_dir: Option<&Path>,
    server_root: Option<&Path>,
    beacon: Option<&ServerBeacon>,
) -> Option<PathBuf> {
    let bin = server_bin_name();

    if let Ok(env_bin) = std::env::var(brand::ENV_SERVER_EXE) {
        let p = PathBuf::from(env_bin.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    if let Some(dir) = exe_dir {
        let cand = dir.join(bin);
        if cand.is_file() {
            return Some(cand);
        }
    }
    if let Some(root) = server_root {
        let direct = root.join(bin);
        if direct.is_file() {
            return Some(direct);
        }
        let release = root.join("rust").join("target").join("release").join(bin);
        if release.is_file() {
            return Some(release);
        }
        let debug = root.join("rust").join("target").join("debug").join(bin);
        if debug.is_file() {
            return Some(debug);
        }
    }
    if let Some(b) = beacon {
        if let Some(ref s_exe) = b.server_exe {
            let p = PathBuf::from(s_exe);
            if p.is_file()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.eq_ignore_ascii_case(bin))
            {
                return Some(p);
            }
        }
    }
    None
}

fn strip_verbatim_prefix(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        let s = path.to_string_lossy();
        if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{rest}"));
        }
        if let Some(rest) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(rest);
        }
    }
    path
}

fn canonicalize_clean(path: &Path) -> PathBuf {
    let p = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    strip_verbatim_prefix(p)
}

fn probe_server_dir(
    dir: &Path,
    exe_dir: Option<&Path>,
    beacon: Option<&ServerBeacon>,
) -> Option<ServerLocation> {
    if !is_server_root_dir(dir) {
        return None;
    }
    let full_dir = canonicalize_clean(dir);
    let launcher_path = full_dir.join(launcher_script_name());
    let server_exe = find_server_exe_in_candidates(exe_dir, Some(&full_dir), beacon);
    if server_exe.is_none() && !launcher_path.is_file() {
        return None;
    }

    Some(ServerLocation {
        server_root: Some(full_dir),
        server_exe,
        launcher_script: launcher_path.is_file().then_some(launcher_path),
    })
}

/// Resolve the Melos server root directory and `melos-server` executable using:
/// 1. `MELOS_HOME` (never `HIFISAMPLER_HOME`)
/// 2. Symlink target directory of current executable
/// 3. Executable's own directory (or ancestors if inside `rust/target/release`)
/// 4. Global locator beacon `~/.melos/server.json` (schema v2)
/// 5. Sibling OpenUtau `Resamplers/melos*` / `Wavtools/melos*` directories (never `hifi*`)
pub fn resolve_server_location() -> ServerLocation {
    let beacon = read_beacon();
    let current_exe = std::env::current_exe().ok();
    let exe_dir = current_exe
        .as_ref()
        .and_then(|p| p.parent().map(Path::to_path_buf));

    if let Ok(env_home) = std::env::var(brand::ENV_HOME) {
        let p = PathBuf::from(env_home.trim());
        if !env_home.trim().is_empty() {
            if let Some(loc) = probe_server_dir(&p, exe_dir.as_deref(), beacon.as_ref()) {
                return loc;
            }
        }
    }

    if let Some(ref exe) = current_exe {
        if let Ok(target) = fs::canonicalize(exe) {
            if let Some(link_dir) = target.parent() {
                if let Some(loc) = probe_server_dir(link_dir, exe_dir.as_deref(), beacon.as_ref()) {
                    return loc;
                }
            }
        }
    }

    if let Some(ref dir) = exe_dir {
        if let Some(loc) = probe_server_dir(dir, exe_dir.as_deref(), beacon.as_ref()) {
            return loc;
        }
    }

    if let Some(ref b) = beacon {
        if let Some(ref sr) = b.server_root {
            if !sr.trim().is_empty() {
                if let Some(loc) =
                    probe_server_dir(Path::new(sr), exe_dir.as_deref(), beacon.as_ref())
                {
                    return loc;
                }
            }
        }
    }

    // Walk up ancestors from exe_dir (handles rust/target/release/melos.exe during development)
    if let Some(ref dir) = exe_dir {
        let mut cursor = dir.parent();
        for _ in 0..4 {
            if let Some(anc) = cursor {
                if let Some(loc) = probe_server_dir(anc, exe_dir.as_deref(), beacon.as_ref()) {
                    return loc;
                }
                cursor = anc.parent();
            } else {
                break;
            }
        }
    }

    // Sibling OpenUtau plugin layout fallback: strictly `melos` / `melos*` only (never `hifi*`).
    if let Some(openutau_root) = exe_dir.as_deref().and_then(Path::parent) {
        for rel in [
            Path::new("Resamplers").join(brand::ID),
            Path::new("Wavtools").join(brand::ID),
            PathBuf::from("Resamplers"),
            PathBuf::from("Wavtools"),
        ] {
            let cand = openutau_root.join(rel);
            if let Some(loc) = probe_server_dir(&cand, exe_dir.as_deref(), beacon.as_ref()) {
                return loc;
            }
        }
        for container in ["Resamplers", "Wavtools"] {
            let dir_path = openutau_root.join(container);
            if let Ok(entries) = std::fs::read_dir(&dir_path) {
                let mut subdirs: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.is_dir())
                    .filter(|p| {
                        let lower = p
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or("")
                            .to_ascii_lowercase();
                        lower != brand::ID && lower.starts_with(brand::ID)
                    })
                    .collect();
                // Deterministic descending sort prefers newest versioned folder (e.g. melos-v0.2.2 > melos-v0.2.1).
                subdirs.sort();
                subdirs.reverse();
                for sub in subdirs {
                    if let Some(loc) = probe_server_dir(&sub, exe_dir.as_deref(), beacon.as_ref()) {
                        return loc;
                    }
                }
            }
        }
    }

    if let Some(server_exe) =
        find_server_exe_in_candidates(exe_dir.as_deref(), None, beacon.as_ref())
    {
        let fallback_root = server_exe
            .parent()
            .map(Path::to_path_buf)
            .or(exe_dir)
            .or_else(|| std::env::current_dir().ok());
        return ServerLocation {
            server_root: fallback_root,
            server_exe: Some(server_exe),
            launcher_script: None,
        };
    }

    ServerLocation::default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn port_resolution_precedence() {
        assert_eq!(
            resolve_target_port_with(Some("9001"), Some(8888), Some(7777)),
            9001
        );
        assert_eq!(resolve_target_port_with(None, Some(8888), Some(7777)), 8888);
        assert_eq!(resolve_target_port_with(None, None, Some(7777)), 7777);
        assert_eq!(resolve_target_port_with(None, None, None), DEFAULT_PORT);
        assert_eq!(
            resolve_target_port_with(Some("invalid"), None, None),
            DEFAULT_PORT
        );
    }

    #[test]
    fn legacy_v1_or_hifiserver_beacon_is_rejected() {
        let v1 = ServerBeacon {
            product: None,
            schema: None,
            version: None,
            server_root: Some("/tmp/melos".into()),
            server_exe: Some("/tmp/melos/hifiserver".into()),
            port: Some(8574),
            managed: Some(true),
        };
        assert!(!v1.is_valid_melos_v2());

        let v2 = ServerBeacon {
            product: Some("melos".into()),
            schema: Some(2),
            version: Some("0.2.2".into()),
            server_root: Some("/tmp/melos".into()),
            server_exe: Some(format!("/tmp/melos/{}", server_bin_name())),
            port: Some(8574),
            managed: Some(true),
        };
        assert!(v2.is_valid_melos_v2());
    }
}
