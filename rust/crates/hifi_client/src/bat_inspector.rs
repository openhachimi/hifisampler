//! Raw-byte inspector for OpenUtau `ExeWavtool.cs` / classic UTAU `temp.bat` scripts.
//!
//! Handles Windows ANSI codepages (Shift-JIS CP932, GBK CP936, etc.) safely without assuming UTF-8.

use hifi_core::wavtool::parse_sample_rate_override;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Returns true if `resamp_path` refers to a `melos` phrase-capable resampler executable
/// (excluding `melos-wavtool` and external engines like `moresampler`, `doppeltler`, `hifisampler`).
pub fn is_melos_resampler_path(resamp_path: &str) -> bool {
    let fname = file_name_cmp(resamp_path);
    if fname.is_empty() {
        return false;
    }
    let stem = fname.rsplit_once('.').map_or(fname.as_str(), |(s, _)| s);
    !stem.contains("wavtool")
        && (stem == "melos" || stem.starts_with("melos-") || stem.starts_with("melos_"))
}

#[derive(Debug, Clone)]
pub struct BatInspection {
    pub bat_path: PathBuf,
    pub batch_id: u64,
    pub bat_mtime_ns: i128,
    pub mtime_age_secs: Option<u64>,
    pub tool_path: Option<String>,
    pub output_path: Option<String>,
    pub sample_rate: Option<u32>,
    pub expected_steps: usize,
    pub has_any_melos_resampler: bool,
    pub has_any_external_resampler: bool,
    pub resampler_args_by_out: HashMap<String, Vec<String>>,
    pub resampler_args_by_name: HashMap<String, Vec<String>>,
    pub ordered_melos_jobs: Vec<Vec<String>>,
    pub external_resampler_outs: HashSet<String>,
    pub external_resampler_names: HashMap<String, bool>,
}

impl BatInspection {
    /// Returns true if `@set tool=` points to a Melos wavtool (`melos*`).
    pub fn is_melos_wavtool(&self) -> bool {
        let Some(ref tool) = self.tool_path else {
            return false;
        };
        let fname = file_name_cmp(tool);
        let stem = fname.rsplit_once('.').map_or(fname.as_str(), |(s, _)| s);
        stem.starts_with("melos")
    }

    /// Returns true when `temp.bat` contains zero `melos` resampler steps (e.g. pure external
    /// engines such as `moresampler`/`doppeltler`/`worldline`, or pure `$direct=True` audio steps)
    /// and can therefore run 100% standalone without `hifiserver`.
    pub fn is_pure_non_melos_batch(&self) -> bool {
        !self.has_any_melos_resampler
            && (self.has_any_external_resampler
                || (self.expected_steps > 0 && self.resampler_args_by_out.is_empty()))
    }

    /// Returns true if `note_out_file` was explicitly produced by a non-Melos `@set resamp=` step.
    pub fn is_external_resampler_output(&self, note_out_file: &str) -> bool {
        let norm_key = normalize_cmp_path(note_out_file);
        if self.external_resampler_outs.contains(&norm_key) {
            return true;
        }
        let name_key = file_name_cmp(note_out_file);
        if !name_key.is_empty() {
            if let Some(&stored_bare) = self.external_resampler_names.get(&name_key) {
                let req_bare = !note_out_file.contains(['\\', '/']);
                if req_bare || stored_bare {
                    return true;
                }
            }
        }
        false
    }

    /// Returns true if `out_file` matches `@set output=` (resolved path or filename) inside `temp.bat`.
    pub fn matches_phrase_output(&self, out_file: &str) -> bool {
        if let Some(resolved) = self.resolved_phrase_output_path() {
            let res_str = resolved.to_string_lossy();
            if normalize_cmp_path(&res_str) == normalize_cmp_path(out_file) {
                return true;
            }
            // When `bat_path` has a concrete parent directory and `out_file` also carries a parent directory,
            // require full path match so two folders with identical basenames cannot collide.
            let bat_has_dir = self
                .bat_path
                .parent()
                .is_some_and(|d| !d.as_os_str().is_empty());
            let out_has_dir = out_file.contains(['\\', '/']);
            if bat_has_dir && out_has_dir {
                return false;
            }
        }
        let Some(ref bat_out) = self.output_path else {
            return false;
        };
        paths_match_or_same_filename(bat_out, out_file)
    }

    /// Resolves `@set output=` relative to `temp.bat`'s parent directory when relative.
    pub fn resolved_phrase_output_path(&self) -> Option<PathBuf> {
        let raw = self.output_path.as_deref()?.trim();
        if raw.is_empty() {
            return None;
        }
        let p = Path::new(raw);
        if p.is_absolute() || looks_like_windows_drive_path(raw) {
            Some(p.to_path_buf())
        } else {
            Some(match self.bat_path.parent() {
                Some(dir) if !dir.as_os_str().is_empty() => dir.join(p),
                _ => p.to_path_buf(),
            })
        }
    }

    /// Returns true if the phrase output WAV declared in `temp.bat` already exists on disk AND
    /// was modified at or after `temp.bat`'s own timestamp (indicating this `temp.bat` already
    /// finished rendering, while ignoring older `temp.wav` leftovers from classic `utau.exe`).
    pub fn phrase_output_exists_on_disk(&self) -> bool {
        let Some(p) = self.resolved_phrase_output_path() else {
            return false;
        };
        let Ok(meta) = fs::metadata(&p) else {
            return false;
        };
        if !meta.is_file() {
            return false;
        }
        if self.bat_mtime_ns <= 0 {
            return true;
        }
        match meta.modified() {
            Ok(mt) => {
                let out_ns = match mt.duration_since(UNIX_EPOCH) {
                    Ok(d) => d.as_nanos() as i128,
                    Err(e) => -(e.duration().as_nanos() as i128),
                };
                out_ns >= self.bat_mtime_ns
            }
            Err(_) => true,
        }
    }

    /// Returns true only when `temp.bat` belongs to an active, in-flight `melos-wavtool` batch
    /// referencing `note_out_file`.
    pub fn is_active_melos_phrase_for_note(&self, note_out_file: &str) -> bool {
        self.is_melos_wavtool()
            && self.references_resampler_output(note_out_file)
            && self.mtime_age_secs.is_none_or(|age| age <= 900)
            && !self.phrase_output_exists_on_disk()
    }

    /// Verifies against explicit `tool` and `output` environment variables (`@set tool=...`,
    /// `@set output=...`) inherited when `melos` is spawned by `cmd.exe` / Wine `cmd.exe` inside
    /// `temp.bat`. Direct C# `ExeResampler` invocations (`convergence`, `simple`) lack these
    /// batch-local environment variables, preventing stale `temp.bat` files from causing stub WAVs.
    pub fn matches_inherited_batch_env_with(
        &self,
        env_tool: Option<&str>,
        env_output: Option<&str>,
    ) -> bool {
        let Some(t) = env_tool
            .map(|s| s.trim().trim_matches('"'))
            .filter(|s| !s.is_empty())
        else {
            return false;
        };
        let Some(o) = env_output
            .map(|s| s.trim().trim_matches('"'))
            .filter(|s| !s.is_empty())
        else {
            return false;
        };
        let fname = file_name_cmp(t);
        let stem = fname.rsplit_once('.').map_or(fname.as_str(), |(s, _)| s);
        if !stem.starts_with("melos") {
            return false;
        }
        let o_resolved = resolve_against_bat_dir(
            o,
            self.bat_path.parent().filter(|d| !d.as_os_str().is_empty()),
        );
        self.matches_phrase_output(&o_resolved) || self.matches_phrase_output(o)
    }

    /// Checks current process environment for `temp.bat`-injected `tool` and `output` variables.
    pub fn matches_inherited_batch_env(&self) -> bool {
        let env_tool = lookup_env_ci("tool");
        let env_output = lookup_env_ci("output");
        self.matches_inherited_batch_env_with(env_tool.as_deref(), env_output.as_deref())
    }

    /// Returns true if `note_out_file` is referenced as a resampler `%temp%` target inside `temp.bat`.
    pub fn references_resampler_output(&self, note_out_file: &str) -> bool {
        self.find_fallback_resampler_args(note_out_file).is_some()
    }

    /// Finds the 13-element UTAU resampler argument list for `note_out_file`, if present in `temp.bat`.
    pub fn find_fallback_resampler_args(&self, note_out_file: &str) -> Option<&Vec<String>> {
        let norm_key = normalize_cmp_path(note_out_file);
        if let Some(found) = self.resampler_args_by_out.get(&norm_key) {
            return Some(found);
        }
        let name_key = file_name_cmp(note_out_file);
        if !name_key.is_empty() {
            if let Some(found) = self.resampler_args_by_name.get(&name_key) {
                let req_bare = !note_out_file.contains(['\\', '/']);
                let stored_bare = found.get(1).is_some_and(|p| !p.contains(['\\', '/']));
                if req_bare || stored_bare {
                    return Some(found);
                }
            }
        }
        None
    }

    /// When `current_out_file` is the FIRST unrendered Melos note in `temp.bat`, returns the
    /// remaining unrendered Melos jobs (`1..N-1`, capped at `128`) so `melos.exe` on Step 0 can
    /// trigger concurrent server-side L1 prefetching (`POST /phrase/prefetch`).
    pub fn upcoming_prefetch_jobs_if_first_active(
        &self,
        current_out_file: &str,
    ) -> Option<Vec<Vec<String>>> {
        if self.ordered_melos_jobs.len() < 2 {
            return None;
        }
        let unrendered: Vec<&Vec<String>> = self
            .ordered_melos_jobs
            .iter()
            .filter(|job| {
                job.get(1).is_some_and(|out| {
                    let p = Path::new(out);
                    !p.is_file() || fs::metadata(p).is_ok_and(|m| m.len() <= 256)
                })
            })
            .collect();
        if unrendered.len() < 2 {
            return None;
        }
        let first_out = unrendered[0].get(1)?;
        if !paths_match_or_same_filename(first_out, current_out_file) {
            return None;
        }
        Some(
            unrendered[1..]
                .iter()
                .take(128)
                .map(|&j| j.clone())
                .collect(),
        )
    }
}

#[inline]
fn looks_like_windows_drive_path(s: &str) -> bool {
    let b = s.trim().as_bytes();
    b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && (b[2] == b'\\' || b[2] == b'/')
}

fn resolve_against_bat_dir(raw: &str, bat_dir: Option<&Path>) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() || crate::args::is_null_output(trimmed) {
        return trimmed.to_string();
    }
    let p = Path::new(trimmed);
    if p.is_absolute() || looks_like_windows_drive_path(trimmed) {
        return trimmed.to_string();
    }
    if let Some(dir) = bat_dir.filter(|d| !d.as_os_str().is_empty()) {
        return dir.join(p).to_string_lossy().into_owned();
    }
    trimmed.to_string()
}

fn lookup_env_ci(key: &str) -> Option<String> {
    if let Ok(v) = std::env::var(key) {
        return Some(v);
    }
    #[cfg(not(windows))]
    {
        for (k, v) in std::env::vars() {
            if k.eq_ignore_ascii_case(key) {
                return Some(v);
            }
        }
    }
    None
}

fn lexical_clean_path(path: &Path) -> PathBuf {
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

#[inline]
fn normalize_cmp_path(s: &str) -> String {
    let trimmed = s.trim().trim_matches('"');
    if trimmed.is_empty() {
        return String::new();
    }
    if cfg!(windows) {
        let mut norm = trimmed.replace('/', "\\");
        if norm.len() >= 8 && norm.as_bytes()[..8].eq_ignore_ascii_case(br"\\?\unc\") {
            norm = format!(r"\\{}", &norm[8..]);
        } else if let Some(stripped) = norm.strip_prefix(r"\\?\") {
            norm = stripped.to_string();
        }
        lexical_clean_path(Path::new(&norm))
            .to_string_lossy()
            .to_ascii_lowercase()
    } else {
        let norm = trimmed.replace('\\', "/");
        lexical_clean_path(Path::new(&norm))
            .to_string_lossy()
            .into_owned()
    }
}

#[inline]
fn file_name_cmp(s: &str) -> String {
    let normalized = s.trim().trim_matches('"').replace('\\', "/");
    normalized
        .rsplit('/')
        .next()
        .unwrap_or("")
        .to_ascii_lowercase()
}

fn paths_match_or_same_filename(a: &str, b: &str) -> bool {
    let na = normalize_cmp_path(a);
    let nb = normalize_cmp_path(b);
    if !na.is_empty() && na == nb {
        return true;
    }
    let fa = file_name_cmp(a);
    let fb = file_name_cmp(b);
    !fa.is_empty() && fa == fb
}

fn fnv1a_64_bat(bytes: &[u8], len: u64, mtime_ns: i128) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    let mut feed = |slice: &[u8]| {
        for &b in slice {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
    };
    feed(&len.to_le_bytes());
    feed(&mtime_ns.to_le_bytes());
    feed(bytes);
    hash
}

#[cfg(windows)]
fn try_decode_mbcs_win32(bytes: &[u8], codepage: u32, strict: bool) -> Option<String> {
    use windows_sys::Win32::Globalization::{MultiByteToWideChar, MB_ERR_INVALID_CHARS};
    if bytes.is_empty() || bytes.len() > i32::MAX as usize {
        return None;
    }
    let flags = if strict { MB_ERR_INVALID_CHARS } else { 0 };
    unsafe {
        let wide_len = MultiByteToWideChar(
            codepage,
            flags,
            bytes.as_ptr(),
            bytes.len() as i32,
            std::ptr::null_mut(),
            0,
        );
        if wide_len <= 0 {
            return None;
        }
        let mut wide = vec![0u16; wide_len as usize];
        let written = MultiByteToWideChar(
            codepage,
            flags,
            bytes.as_ptr(),
            bytes.len() as i32,
            wide.as_mut_ptr(),
            wide_len,
        );
        if written <= 0 {
            return None;
        }
        wide.truncate(written as usize);
        Some(String::from_utf16_lossy(&wide))
    }
}

#[cfg(windows)]
fn score_decoded_bat_paths(text: &str, bat_dir: Option<&Path>) -> usize {
    let mut score = 0usize;
    for raw_line in text.lines() {
        let line = raw_line
            .trim_start_matches('\u{FEFF}')
            .trim_start_matches(|c: char| c.is_ascii_whitespace() || c == '@')
            .trim_end();
        let Some(after_set) = strip_prefix_ci(line, "set ") else {
            continue;
        };
        let Some((k, v)) = after_set.split_once('=') else {
            continue;
        };
        let key = k.trim().to_ascii_lowercase();
        if !matches!(key.as_str(), "cachedir" | "oto" | "tool" | "resamp") {
            continue;
        }
        let val = v.trim().trim_matches('"');
        if val.is_empty() || val.contains('%') {
            continue;
        }
        let p = Path::new(val);
        if p.exists() {
            score += 2;
        }
        if let Some(dir) = bat_dir {
            if normalize_cmp_path(val) == normalize_cmp_path(&dir.to_string_lossy()) {
                score += 3;
            }
        }
    }
    score
}

/// Decodes raw bytes from `temp.bat`, disambiguating Windows ANSI / CJK DBCS (`CP_ACP` such as
/// GBK `936` or Shift-JIS `932`, where pairs like `小` `0xD0 0xA1` accidentally pass UTF-8 validation)
/// against genuine UTF-8.
pub fn decode_bat_bytes_smart(bytes: &[u8], codepage: u32, bat_dir: Option<&Path>) -> String {
    if bytes.is_ascii() || bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        return String::from_utf8_lossy(bytes).into_owned();
    }

    #[cfg(windows)]
    {
        use windows_sys::Win32::Globalization::GetACP;
        let effective_cp = if codepage == 0 {
            unsafe { GetACP() }
        } else {
            codepage
        };

        if effective_cp != 65001 {
            match std::str::from_utf8(bytes) {
                Err(_) => {
                    if let Some(s) = try_decode_mbcs_win32(bytes, effective_cp, false) {
                        return s;
                    }
                }
                Ok(utf8_str) => {
                    if let Some(acp_str) = try_decode_mbcs_win32(bytes, effective_cp, true) {
                        if acp_str != utf8_str {
                            let acp_score = score_decoded_bat_paths(&acp_str, bat_dir);
                            let utf8_score = score_decoded_bat_paths(utf8_str, bat_dir);
                            if acp_score > utf8_score {
                                return acp_str;
                            }
                            if utf8_score > acp_score {
                                return utf8_str.to_string();
                            }
                            // Tie-breaker when paths don't exist on disk (e.g. unit tests):
                            // Explicit non-UTF8 `codepage` or CJK DBCS 2-byte mojibake (`U+0080..U+07FF`)
                            // strongly indicates native `Encoding.GetEncoding(0)` (`CP_ACP`) bytes.
                            if codepage != 0
                                || (matches!(effective_cp, 932 | 936 | 949 | 950)
                                    && utf8_str
                                        .chars()
                                        .any(|c| ('\u{0080}'..='\u{07FF}').contains(&c)))
                            {
                                return acp_str;
                            }
                        }
                    }
                    return utf8_str.to_string();
                }
            }
        }
    }

    let _ = (codepage, bat_dir);
    if let Ok(s) = std::str::from_utf8(bytes) {
        return s.to_string();
    }
    String::from_utf8_lossy(bytes).into_owned()
}

/// Decodes raw bytes using `decode_bat_bytes_smart` without a directory hint.
pub fn decode_bat_bytes_with_codepage(bytes: &[u8], codepage: u32) -> String {
    decode_bat_bytes_smart(bytes, codepage, None)
}

fn expand_batch_vars(input: &str, vars: &HashMap<String, String>) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(start) = rest.find('%') {
        out.push_str(&rest[..start]);
        let after = &rest[start + 1..];
        if let Some(end) = after.find('%') {
            if end == 0 {
                out.push('%');
            } else {
                let var_name = after[..end].to_ascii_lowercase();
                if let Some(val) = vars.get(&var_name) {
                    out.push_str(val.trim_matches('"'));
                } else {
                    out.push('%');
                    out.push_str(&after[..end]);
                    out.push('%');
                }
            }
            rest = &after[end + 1..];
        } else {
            out.push('%');
            out.push_str(after);
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    out
}

fn tokenize_batch_args(s: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut had_token = false;

    for ch in s.chars() {
        match ch {
            '"' => {
                in_quotes = !in_quotes;
                had_token = true;
            }
            c if c.is_ascii_whitespace() && !in_quotes => {
                if had_token {
                    tokens.push(std::mem::take(&mut cur));
                    had_token = false;
                }
            }
            c => {
                cur.push(c);
                had_token = true;
            }
        }
    }
    if had_token {
        tokens.push(cur);
    }
    tokens
}

fn strip_prefix_ci<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    debug_assert!(prefix.is_ascii());
    if s.len() >= prefix.len()
        && s.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
    {
        Some(&s[prefix.len()..])
    } else {
        None
    }
}

/// Parses raw bytes from `temp.bat` (supporting arbitrary ANSI encodings via `codepage`).
pub fn parse_temp_bat_bytes(
    bat_path: PathBuf,
    bytes: &[u8],
    mtime_ns: i128,
    codepage: u32,
) -> BatInspection {
    let batch_id = fnv1a_64_bat(bytes, bytes.len() as u64, mtime_ns);
    let bat_dir = bat_path.parent().filter(|d| !d.as_os_str().is_empty());
    let text = decode_bat_bytes_smart(bytes, codepage, bat_dir);
    let mut vars: HashMap<String, String> = HashMap::new();
    let mut expected_steps = 0usize;
    let mut has_any_melos_resampler = false;
    let mut has_any_external_resampler = false;
    let mut resampler_args_by_out: HashMap<String, Vec<String>> = HashMap::new();
    let mut resampler_args_by_name: HashMap<String, Vec<String>> = HashMap::new();
    let mut ordered_melos_jobs: Vec<Vec<String>> = Vec::new();
    let mut external_resampler_outs: HashSet<String> = HashSet::new();
    let mut external_resampler_names: HashMap<String, bool> = HashMap::new();

    for (line_idx, raw_line) in text.lines().enumerate() {
        let no_bom = if line_idx == 0 {
            raw_line.trim_start_matches('\u{FEFF}')
        } else {
            raw_line
        };
        let line = no_bom
            .trim_start_matches(|c: char| c.is_ascii_whitespace() || c == '@')
            .trim_end();
        if line.is_empty() || line.starts_with("::") || line.starts_with(':') {
            continue;
        }
        if let Some(after_rem) = strip_prefix_ci(line, "rem") {
            if after_rem.is_empty() || after_rem.starts_with(|c: char| c.is_ascii_whitespace()) {
                continue;
            }
        }

        if let Some(after_set) = strip_prefix_ci(line, "set ") {
            let trimmed_set = after_set.trim();
            let unquoted_set = trimmed_set
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .unwrap_or(trimmed_set);
            if let Some((k, v)) = unquoted_set.split_once('=') {
                let key = k.trim().trim_matches('"').to_ascii_lowercase();
                let expanded_val = expand_batch_vars(v.trim(), &vars);
                vars.insert(key, expanded_val);
            }
            continue;
        }

        // Ignore batch control statements such as `@if exist %temp% goto A`
        if strip_prefix_ci(line, "if ").is_some()
            || strip_prefix_ci(line, "del ").is_some()
            || strip_prefix_ci(line, "mkdir ").is_some()
            || strip_prefix_ci(line, "echo").is_some_and(|r| r.is_empty() || r.starts_with(' '))
            || strip_prefix_ci(line, "copy ").is_some()
        {
            continue;
        }

        // Check `@call %helper% ...` (OpenUtau ExeWavtool.cs / UTAU helper batch calls)
        if let Some(after_call) = strip_prefix_ci(line, "call ") {
            let tokens = tokenize_batch_args(after_call.trim());
            if tokens.is_empty() {
                continue;
            }
            let target_raw = &tokens[0];
            let target_exp = expand_batch_vars(target_raw, &vars);
            let is_helper = target_raw.eq_ignore_ascii_case("%helper%")
                || file_name_cmp(&target_exp).contains("helper");
            if is_helper {
                expected_steps += 1;
                let resamp_val = vars
                    .get("resamp")
                    .map(|v| v.trim().trim_matches('"'))
                    .unwrap_or("");
                let is_explicit_external =
                    !resamp_val.is_empty() && !is_melos_resampler_path(resamp_val);
                if is_explicit_external {
                    has_any_external_resampler = true;
                    let out_wav_raw = vars
                        .get("temp")
                        .map(|v| v.trim_matches('"').to_string())
                        .unwrap_or_default();
                    let out_wav = resolve_against_bat_dir(&out_wav_raw, bat_dir);
                    if !out_wav.is_empty() {
                        let norm_out = normalize_cmp_path(&out_wav);
                        resampler_args_by_out.remove(&norm_out);
                        ordered_melos_jobs
                            .retain(|j| j.get(1).is_none_or(|o| normalize_cmp_path(o) != norm_out));
                        external_resampler_outs.insert(norm_out);
                        let fname = file_name_cmp(&out_wav);
                        if !fname.is_empty() {
                            resampler_args_by_name.remove(&fname);
                            external_resampler_names
                                .insert(fname, !out_wav_raw.contains(['\\', '/']));
                        }
                    }
                } else {
                    if !resamp_val.is_empty() {
                        has_any_melos_resampler = true;
                    }
                    if tokens.len() >= 9 {
                        let in_wav_raw = expand_batch_vars(&tokens[1], &vars)
                            .trim_matches('"')
                            .to_string();
                        let in_wav = resolve_against_bat_dir(&in_wav_raw, bat_dir);
                        let tone = tokens[2].clone();
                        let offset = tokens[5].clone();
                        let dur_req = tokens[6].clone();
                        let consonant = tokens[7].clone();
                        let cutoff = tokens[8].clone();
                        let out_wav_raw = vars
                            .get("temp")
                            .map(|v| v.trim_matches('"').to_string())
                            .unwrap_or_default();
                        let out_wav = resolve_against_bat_dir(&out_wav_raw, bat_dir);
                        let vel = vars
                            .get("vel")
                            .map(|v| v.trim_matches('"').to_string())
                            .unwrap_or_else(|| "100".to_string());
                        let flag = vars
                            .get("flag")
                            .map(|v| v.trim_matches('"').to_string())
                            .unwrap_or_default();

                        let mut param_toks: Vec<String> = vars
                            .get("params")
                            .map(|p| p.split_ascii_whitespace().map(str::to_string).collect())
                            .unwrap_or_default();
                        let volume = param_toks.first().cloned().unwrap_or_else(|| "100".into());
                        let modulation = param_toks.get(1).cloned().unwrap_or_else(|| "0".into());
                        let tempo = param_toks.get(2).cloned().unwrap_or_else(|| "!100".into());
                        let pitch_string = if param_toks.len() >= 4 {
                            param_toks.drain(3..).collect::<Vec<_>>().join("")
                        } else {
                            "AA".to_string()
                        };

                        if !out_wav.is_empty() {
                            let args = vec![
                                in_wav,
                                out_wav.clone(),
                                tone,
                                vel,
                                flag,
                                offset,
                                dur_req,
                                consonant,
                                cutoff,
                                volume,
                                modulation,
                                tempo,
                                pitch_string,
                            ];
                            let norm_out = normalize_cmp_path(&out_wav);
                            external_resampler_outs.remove(&norm_out);
                            ordered_melos_jobs.retain(|j| {
                                j.get(1).is_none_or(|o| normalize_cmp_path(o) != norm_out)
                            });
                            ordered_melos_jobs.push(args.clone());
                            resampler_args_by_out.insert(norm_out, args.clone());
                            let fname = file_name_cmp(&out_wav);
                            if !fname.is_empty() {
                                external_resampler_names.remove(&fname);
                                resampler_args_by_name.insert(fname, args);
                            }
                        }
                    }
                }
            }
            continue;
        }

        // Direct `%tool%` invocation (`$direct=True` lines in ExeWavtool.cs)
        let tokens = tokenize_batch_args(line);
        if let Some(first) = tokens.first() {
            let expanded_cmd = expand_batch_vars(first, &vars);
            let tool_val = vars.get("tool").map(|s| s.trim_matches('"')).unwrap_or("");
            if first.eq_ignore_ascii_case("%tool%")
                || (!tool_val.is_empty() && paths_match_or_same_filename(&expanded_cmd, tool_val))
            {
                expected_steps += 1;
            }
        }
    }

    let tool_path = vars
        .get("tool")
        .map(|s| s.trim_matches('"').to_string())
        .filter(|s| !s.is_empty());
    let output_path = vars
        .get("output")
        .map(|s| s.trim_matches('"').to_string())
        .filter(|s| !s.is_empty());
    let sample_rate = vars
        .get("samples")
        .and_then(|s| parse_sample_rate_override(s));

    BatInspection {
        bat_path,
        batch_id,
        bat_mtime_ns: mtime_ns,
        mtime_age_secs: None,
        tool_path,
        output_path,
        sample_rate,
        expected_steps,
        has_any_melos_resampler,
        has_any_external_resampler,
        resampler_args_by_out,
        resampler_args_by_name,
        ordered_melos_jobs,
        external_resampler_outs,
        external_resampler_names,
    }
}

fn read_and_inspect_bat_file(path: PathBuf) -> Option<BatInspection> {
    let bytes = fs::read(&path).ok()?;
    let modified = fs::metadata(&path).and_then(|m| m.modified()).ok();
    let mtime_ns = modified
        .map(|t| match t.duration_since(UNIX_EPOCH) {
            Ok(d) => d.as_nanos() as i128,
            Err(e) => -(e.duration().as_nanos() as i128),
        })
        .unwrap_or(0);
    let mtime_age_secs = modified
        .and_then(|t| SystemTime::now().duration_since(t).ok())
        .map(|d| d.as_secs());
    let mut info = parse_temp_bat_bytes(path, &bytes, mtime_ns, 0);
    info.mtime_age_secs = mtime_age_secs;
    Some(info)
}

fn inspection_matches_targets(
    info: &BatInspection,
    primary_path: Option<&Path>,
    secondary_path: Option<&Path>,
) -> bool {
    if primary_path.is_none() && secondary_path.is_none() {
        return true;
    }
    for p in [primary_path, secondary_path].into_iter().flatten() {
        let s = p.to_string_lossy();
        if info.matches_phrase_output(&s)
            || info.references_resampler_output(&s)
            || info.is_external_resampler_output(&s)
        {
            return true;
        }
    }
    false
}

/// Locates `temp.bat` (or fork-style `temp*.bat`) adjacent to `primary_path`, `secondary_path`, or CWD.
pub fn locate_and_inspect_temp_bat(
    primary_path: Option<&Path>,
    secondary_path: Option<&Path>,
) -> Option<BatInspection> {
    let mut dirs: Vec<PathBuf> = Vec::with_capacity(3);
    for maybe_dir in [
        primary_path.and_then(Path::parent),
        secondary_path.and_then(Path::parent),
    ]
    .into_iter()
    .flatten()
    {
        if !maybe_dir.as_os_str().is_empty() && !dirs.iter().any(|d| d == maybe_dir) {
            dirs.push(maybe_dir.to_path_buf());
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        if !dirs.iter().any(|d| d == &cwd) {
            dirs.push(cwd);
        }
    }

    let mut first_fallback: Option<BatInspection> = None;

    for dir in dirs {
        // Fast path: standard OpenUtau / UTAU `temp.bat`
        let standard = dir.join("temp.bat");
        if let Some(info) = read_and_inspect_bat_file(standard) {
            if inspection_matches_targets(&info, primary_path, secondary_path) {
                return Some(info);
            }
            if first_fallback.is_none() {
                first_fallback = Some(info);
            }
        }

        // Fallback: check any fresh `.bat` script (excluding `temp.bat` and `*helper*`) in case an
        // OpenUtau fork (such as OpenUtau Lunai) uses custom or concurrent per-track batch filenames.
        if let Ok(entries) = fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                let lower = name.to_ascii_lowercase();
                if lower == "temp.bat" || !lower.ends_with(".bat") || lower.contains("helper") {
                    continue;
                }
                if let Some(info) = read_and_inspect_bat_file(path) {
                    if info.mtime_age_secs.is_none_or(|age| age <= 900)
                        && inspection_matches_targets(&info, primary_path, secondary_path)
                    {
                        return Some(info);
                    }
                }
            }
        }
    }

    first_fallback
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_exe_wavtool_bat(oto_dir: &str, tool_path: &str, step_count: usize) -> Vec<u8> {
        let mut s = format!(
            "@rem project=\r\n\
             @set loadmodule=\r\n\
             @set tempo=120\r\n\
             @set samples=44100\r\n\
             @set oto={oto_dir}\r\n\
             @set tool={tool_path}\r\n\
             @set output=cat-1122334455667788.wav\r\n\
             @set helper=temp_helper.bat\r\n\
             @set cachedir={oto_dir}\r\n\
             @set flag=\"\"\r\n\
             @set env=0 5 35 0 100 100 0\r\n\
             @set stp=0\r\n\r\n"
        );
        for i in 0..step_count {
            if i + 1 == step_count {
                // Simulate a $direct=True note as final item
                s.push_str(
                    "@\"%tool%\" \"%output%\" \"%oto%\\src-direct.wav\" 10 250.0 0 5 35 0 100 100 0 0 0 0 100\r\n",
                );
            } else {
                s.push_str(&format!(
                    "@set resamp=C:\\OpenUtau\\Resamplers\\melos.exe\r\n\
                     @set params=100 0 !120 AA#2#\r\n\
                     @set flag=\"g-5\"\r\n\
                     @set env=0 5 35 0 100 100 0 50 0 100 100\r\n\
                     @set stp=12.5\r\n\
                     @set vel=100\r\n\
                     @set temp=\"%cachedir%\\res-note{i}.wav\"\r\n\
                     @call %helper% \"%oto%\\src-{i}.wav\" C4 480@120+0 20 15 300 40 -200 {i}\r\n"
                ));
            }
        }
        s.into_bytes()
    }

    #[test]
    fn parses_openutau_bat_counts_direct_and_extracts_fallback_args() {
        let bytes =
            sample_exe_wavtool_bat(r"C:\Cache", r"C:\OpenUtau\Wavtools\melos-wavtool.exe", 4);
        let info = parse_temp_bat_bytes(PathBuf::from(r"C:\Cache\temp.bat"), &bytes, 12345, 0);
        assert!(info.is_melos_wavtool());
        assert_eq!(info.expected_steps, 4);
        assert!(info.matches_phrase_output(r"C:\Cache\cat-1122334455667788.wav"));
        assert!(!info.matches_phrase_output(r"C:\Cache\cat-other.wav"));

        let fallback = info
            .find_fallback_resampler_args(r"C:\Cache\res-note1.wav")
            .expect("should recover 13 resampler args");
        assert_eq!(fallback.len(), 13);
        assert_eq!(fallback[0], r"C:\Cache\src-1.wav");
        assert_eq!(fallback[1], r"C:\Cache\res-note1.wav");
        assert_eq!(fallback[2], "C4");
        assert_eq!(fallback[3], "100");
        assert_eq!(fallback[4], "g-5");
        assert_eq!(fallback[5], "15");
        assert_eq!(fallback[6], "300");
        assert_eq!(fallback[7], "40");
        assert_eq!(fallback[8], "-200");
        assert_eq!(fallback[9], "100");
        assert_eq!(fallback[10], "0");
        assert_eq!(fallback[11], "!120");
        assert_eq!(fallback[12], "AA#2#");
    }

    #[test]
    fn raw_byte_parser_handles_shift_jis_and_gbk_paths_without_panicking() {
        // Shift-JIS `表` = [0x95, 0x5C] (trail byte 0x5C is ASCII `\`, notorious Shift-JIS trap!)
        let mut sjis_bat = Vec::new();
        sjis_bat.extend_from_slice(b"@set oto=C:\\");
        sjis_bat.extend_from_slice(&[0x95, 0x5C]); // `表`
        sjis_bat.extend_from_slice(b"\\Cache\r\n@set tool=C:\\Wavtools\\melos-wavtool.exe\r\n");
        sjis_bat.extend_from_slice(b"@set output=cat-sjis.wav\r\n");
        sjis_bat.extend_from_slice(b"@set helper=temp_helper.bat\r\n");
        sjis_bat.extend_from_slice(b"@set cachedir=%oto%\r\n");
        sjis_bat.extend_from_slice(b"@set params=100 0 !120 AA\r\n");
        sjis_bat.extend_from_slice(b"@set flag=\"\"\r\n@set vel=100\r\n");
        sjis_bat.extend_from_slice(b"@set temp=\"%cachedir%\\res-sjis.wav\"\r\n");
        sjis_bat
            .extend_from_slice(b"@call %helper% \"%oto%\\in.wav\" A4 480@120 0 0 300 0 0 0\r\n");

        let info_sjis = parse_temp_bat_bytes(PathBuf::from("temp.bat"), &sjis_bat, 1, 932);
        assert!(info_sjis.is_melos_wavtool());
        assert_eq!(info_sjis.expected_steps, 1);
        assert!(info_sjis.references_resampler_output("res-sjis.wav"));

        // GBK (CP936) raw Chinese bytes: `测试` = [0xB2, 0xE2, 0xCA, 0xD4]
        let mut gbk_bat = Vec::new();
        gbk_bat.extend_from_slice(b"@set oto=D:\\");
        gbk_bat.extend_from_slice(&[0xB2, 0xE2, 0xCA, 0xD4]);
        gbk_bat.extend_from_slice(b"\\Cache\r\n@set tool=D:\\Wavtools\\melos-wavtool.exe\r\n");
        gbk_bat.extend_from_slice(b"@set output=cat-gbk.wav\r\n");
        gbk_bat.extend_from_slice(b"@set helper=temp_helper.bat\r\n");
        gbk_bat.extend_from_slice(b"@set cachedir=%oto%\r\n");
        gbk_bat.extend_from_slice(b"@set params=100 0 !120 AA\r\n");
        gbk_bat.extend_from_slice(b"@set flag=\"\"\r\n@set vel=100\r\n");
        gbk_bat.extend_from_slice(b"@set temp=\"%cachedir%\\res-gbk.wav\"\r\n");
        gbk_bat.extend_from_slice(b"@call %helper% \"%oto%\\in.wav\" C4 480@120 0 0 300 0 0 0\r\n");

        let info_gbk = parse_temp_bat_bytes(PathBuf::from("temp.bat"), &gbk_bat, 2, 936);
        assert!(info_gbk.is_melos_wavtool());
        assert_eq!(info_gbk.expected_steps, 1);
        let args = info_gbk
            .find_fallback_resampler_args("res-gbk.wav")
            .unwrap();
        #[cfg(windows)]
        assert!(args[0].contains("测试"), "decoded={}", args[0]);
        let _ = args;

        // GBK bytes that ALSO happen to be valid 2-byte UTF-8 (`小雪` = [0xD0, 0xA1, 0xD1, 0xA9])
        // plus RAMDisk root double-backslash `R:\\res-ambig.wav` and `\\?\UNC\` normalization!
        let mut gbk_ambig = Vec::new();
        gbk_ambig.extend_from_slice(b"@set oto=R:\\");
        gbk_ambig.extend_from_slice(&[0xD0, 0xA1, 0xD1, 0xA9]); // `小雪` in CP936 (valid UTF-8 `Сѩ`!)
        gbk_ambig.extend_from_slice(b"\r\n@set tool=R:\\Wavtools\\melos-wavtool.exe\r\n");
        gbk_ambig.extend_from_slice(b"@set output=cat-ambig.wav\r\n");
        gbk_ambig.extend_from_slice(b"@set helper=temp_helper.bat\r\n");
        gbk_ambig.extend_from_slice(b"@set cachedir=R:\\\r\n");
        gbk_ambig.extend_from_slice(b"@set params=100 0 !120 AA\r\n");
        gbk_ambig.extend_from_slice(b"@set flag=\"\"\r\n@set vel=100\r\n");
        gbk_ambig.extend_from_slice(b"@set temp=\"%cachedir%\\res-ambig.wav\"\r\n");
        gbk_ambig
            .extend_from_slice(b"@call %helper% \"%oto%\\in.wav\" C4 480@120 0 0 300 0 0 0\r\n");

        let info_ambig = parse_temp_bat_bytes(PathBuf::from("R:\\temp.bat"), &gbk_ambig, 3, 936);
        let ambig_args = info_ambig
            .find_fallback_resampler_args(r"R:\res-ambig.wav")
            .expect("R:\\\\res-ambig.wav must normalize to match R:\\res-ambig.wav");
        #[cfg(windows)]
        {
            assert!(
                ambig_args[0].contains("小雪"),
                "GBK 2-byte UTF-8 collision misdecoded: {}",
                ambig_args[0]
            );
            assert_eq!(
                normalize_cmp_path(r"\\?\UNC\Server\Share\Cache\..\Cache\res-1.wav"),
                r"\\server\share\cache\res-1.wav"
            );
        }
        let _ = ambig_args;
    }

    #[test]
    fn stale_bat_or_existing_output_disables_active_melos_phrase_routing() {
        let dir = std::env::temp_dir().join(format!("hifi_bat_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let dir_str = dir.to_string_lossy().into_owned();
        let bat_path = dir.join("temp.bat");
        let bytes = sample_exe_wavtool_bat(&dir_str, r"C:\Wavtools\melos-wavtool.exe", 2);
        let note0 = dir.join("res-note0.wav");
        let note0_s = note0.to_string_lossy().into_owned();

        let mut info = parse_temp_bat_bytes(bat_path, &bytes, 100, 0);
        assert!(info.is_active_melos_phrase_for_note(&note0_s));

        // Aged > 900s -> inactive
        info.mtime_age_secs = Some(901);
        assert!(!info.is_active_melos_phrase_for_note(&note0_s));
        info.mtime_age_secs = Some(5);
        assert!(info.is_active_melos_phrase_for_note(&note0_s));

        // Existing cat-*.wav output on disk -> inactive (switched back to convergence or completed)
        let phrase_out = dir.join("cat-1122334455667788.wav");
        fs::write(&phrase_out, b"RIFF").unwrap();
        assert!(!info.is_active_melos_phrase_for_note(&note0_s));

        // Basename mismatch across different parent dir -> not matched
        assert!(info
            .find_fallback_resampler_args(r"C:\OtherCache\res-note0.wav")
            .is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn distinguishes_melos_vs_external_resamplers_in_pure_and_mixed_batches() {
        assert!(is_melos_resampler_path(r"C:\Resamplers\melos.exe"));
        assert!(is_melos_resampler_path("/usr/local/bin/melos"));
        assert!(is_melos_resampler_path(r"C:\Resamplers\melos-0.2.1.exe"));
        assert!(!is_melos_resampler_path(r"C:\Wavtools\melos-wavtool.exe"));
        assert!(!is_melos_resampler_path(r"C:\Resamplers\moresampler.exe"));
        assert!(!is_melos_resampler_path(r"C:\Resamplers\doppeltler.exe"));
        assert!(!is_melos_resampler_path(r"C:\Resamplers\hifisampler.exe"));

        // 1. Pure external resampler batch (moresampler + doppeltler)
        let pure_ext = b"@set samples=48000\r\n\
            @set oto=C:\\Voice\r\n\
            @set tool=C:\\Wavtools\\melos-wavtool.exe\r\n\
            @set output=cat-ext.wav\r\n\
            @set helper=temp_helper.bat\r\n\
            @set cachedir=C:\\Cache\r\n\
            @set resamp=C:\\Resamplers\\moresampler.exe\r\n\
            @set params=100 0 !120 AA\r\n\
            @set flag=\"Mt50\"\r\n\
            @set vel=100\r\n\
            @set temp=\"%cachedir%\\ext-0.wav\"\r\n\
            @call %helper% \"%oto%\\a.wav\" C4 480@120 0 0 300 0 0 0\r\n\
            @set resamp=C:\\Resamplers\\doppeltler.exe\r\n\
            @set temp=\"%cachedir%\\ext-1.wav\"\r\n\
            @call %helper% \"%oto%\\i.wav\" D4 480@120 0 0 300 0 0 1\r\n";
        let ext_info = parse_temp_bat_bytes(PathBuf::from(r"C:\Cache\temp.bat"), pure_ext, 555, 0);
        assert!(ext_info.is_pure_non_melos_batch());
        assert_eq!(ext_info.sample_rate, Some(48_000));
        assert_eq!(ext_info.expected_steps, 2);
        assert!(ext_info.is_external_resampler_output(r"C:\Cache\ext-0.wav"));
        assert!(ext_info.is_external_resampler_output(r"C:\Cache\ext-1.wav"));
        assert!(ext_info
            .find_fallback_resampler_args(r"C:\Cache\ext-0.wav")
            .is_none());

        // 2. Mixed batch (melos.exe + moresampler.exe in same temp.bat)
        let mixed = b"@set oto=C:\\Voice\r\n\
            @set tool=C:\\Wavtools\\melos-wavtool.exe\r\n\
            @set output=cat-mixed.wav\r\n\
            @set helper=temp_helper.bat\r\n\
            @set cachedir=C:\\Cache\r\n\
            @set resamp=C:\\Resamplers\\melos.exe\r\n\
            @set params=100 0 !120 AA\r\n\
            @set flag=\"Ht25\"\r\n\
            @set vel=100\r\n\
            @set temp=\"%cachedir%\\mel-0.wav\"\r\n\
            @call %helper% \"%oto%\\a.wav\" C4 480@120 0 0 300 0 0 0\r\n\
            @set resamp=C:\\Resamplers\\moresampler.exe\r\n\
            @set flag=\"Mt80\"\r\n\
            @set temp=\"%cachedir%\\ext-1.wav\"\r\n\
            @call %helper% \"%oto%\\i.wav\" D4 480@120 0 0 300 0 0 1\r\n";
        let mix_info = parse_temp_bat_bytes(PathBuf::from(r"C:\Cache\temp.bat"), mixed, 777, 0);
        assert!(!mix_info.is_pure_non_melos_batch());
        assert!(mix_info.has_any_melos_resampler);
        assert!(mix_info.has_any_external_resampler);
        assert!(mix_info
            .find_fallback_resampler_args(r"C:\Cache\mel-0.wav")
            .is_some());
        assert!(!mix_info.is_external_resampler_output(r"C:\Cache\mel-0.wav"));
        assert!(mix_info
            .find_fallback_resampler_args(r"C:\Cache\ext-1.wav")
            .is_none());
        assert!(mix_info.is_external_resampler_output(r"C:\Cache\ext-1.wav"));
    }
}
