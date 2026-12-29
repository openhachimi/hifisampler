use crate::config::ServerLocation;
use crate::http::{http_request_loopback, HttpError};
use hifi_core::brand;
use std::fs::{File, OpenOptions};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::time::{Duration, Instant};

const MANAGED_IDLE_TIMEOUT_SECS: u64 = 600;
const STARTUP_LOCK_TIMEOUT: Duration = Duration::from_secs(5);
const SERVER_WAIT_TIMEOUT: Duration = Duration::from_secs(90);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FastPathOutcome {
    Succeeded,
    NeedsEnsureServer,
    NotFound404,
    FatalError,
}

/// Fine-grained outcome for optimistic loopback `POST` calls so `melos-wavtool` never falls back
/// to local standalone disk writes after a request has already reached a listening `hifiserver`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptimisticPostDetail {
    /// Server responded with 2xx OK.
    Succeeded,
    /// Loopback TCP handshake failed before any socket opened (`ECONNREFUSED` / `WSAECONNREFUSED`,
    /// or Windows loopback pre-handshake SYN timeout on a closed port); zero HTTP bytes were sent.
    NotListening,
    /// Server is listening and returned HTTP 503 Service Unavailable (still warming up; step not executed).
    ServerWarmingUp503,
    /// TCP connected to a listening server and HTTP request bytes were (or may have been) sent, then
    /// response timed out (`ReadTimeout`), failed I/O, or returned a non-2xx/non-503 error.
    /// Local fallback MUST NOT run (prevents double-write split-brain).
    PostSentFailed,
}

pub fn try_optimistic_post_detail(
    port: u16,
    path: &str,
    payload: &str,
    media_type: &str,
    connect_timeout: Duration,
    read_timeout: Duration,
) -> OptimisticPostDetail {
    let t0 = Instant::now();
    match http_request_loopback(
        port,
        "POST",
        path,
        Some((payload, media_type)),
        connect_timeout,
        read_timeout,
    ) {
        Ok(resp) => {
            if (200..300).contains(&resp.status) {
                OptimisticPostDetail::Succeeded
            } else if resp.status == 503 {
                OptimisticPostDetail::ServerWarmingUp503
            } else {
                eprintln!(
                    "[Communicate] Error: Status {} {} - {}",
                    resp.status, resp.reason, resp.body
                );
                OptimisticPostDetail::PostSentFailed
            }
        }
        Err(HttpError::ConnectRefusedOrUnreachable(_)) => OptimisticPostDetail::NotListening,
        Err(HttpError::ConnectTimeout) => {
            if !is_port_in_use(port) {
                OptimisticPostDetail::NotListening
            } else {
                eprintln!(
                    "[Communicate] Connect timeout on busy port {port} after {}ms",
                    t0.elapsed().as_millis()
                );
                OptimisticPostDetail::PostSentFailed
            }
        }
        Err(err) => {
            eprintln!(
                "[Communicate] Request failed after {}ms: {err}",
                t0.elapsed().as_millis()
            );
            OptimisticPostDetail::PostSentFailed
        }
    }
}

pub fn try_optimistic_post(port: u16, payload: &str, media_type: &str) -> FastPathOutcome {
    try_optimistic_post_path(port, "/", payload, media_type)
}

pub fn try_optimistic_post_path(
    port: u16,
    path: &str,
    payload: &str,
    media_type: &str,
) -> FastPathOutcome {
    try_optimistic_post_path_with_timeout(
        port,
        path,
        payload,
        media_type,
        Duration::from_millis(300),
    )
}

pub fn try_optimistic_post_path_with_timeout(
    port: u16,
    path: &str,
    payload: &str,
    media_type: &str,
    connect_timeout: Duration,
) -> FastPathOutcome {
    let t0 = Instant::now();
    match http_request_loopback(
        port,
        "POST",
        path,
        Some((payload, media_type)),
        connect_timeout,
        Duration::from_secs(180),
    ) {
        Ok(resp) => {
            if (200..300).contains(&resp.status) {
                FastPathOutcome::Succeeded
            } else if resp.status == 503 {
                FastPathOutcome::NeedsEnsureServer
            } else if resp.status == 404 {
                FastPathOutcome::NotFound404
            } else {
                eprintln!(
                    "[Communicate] Error: Status {} {} - {}",
                    resp.status, resp.reason, resp.body
                );
                FastPathOutcome::FatalError
            }
        }
        Err(HttpError::ConnectRefusedOrUnreachable(_)) | Err(HttpError::ConnectTimeout) => {
            FastPathOutcome::NeedsEnsureServer
        }
        Err(err) => {
            eprintln!(
                "[Communicate] Request failed after {}ms: {err}",
                t0.elapsed().as_millis()
            );
            FastPathOutcome::FatalError
        }
    }
}

/// Returns `true` only when `127.0.0.1:{port}` responds with HTTP 200 and explicitly identifies
/// itself as a genuine `melos-server` (preventing port-collision hijacking by `hifiserver`).
pub fn is_server_ready(port: u16) -> bool {
    matches!(
        http_request_loopback(
            port,
            "GET",
            "/health",
            None,
            Duration::from_millis(500),
            Duration::from_secs(2),
        ),
        Ok(resp) if resp.status == 200 && resp.body.contains(&format!("\"{}\"", brand::SERVER_NAME))
    )
}

pub fn is_port_in_use(port: u16) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    TcpStream::connect_timeout(&addr, Duration::from_millis(150)).is_ok()
}

/// Returns a startup lock path inside `~/.melos/` (or `%LOCALAPPDATA%\melos`) rather than `%TEMP%`,
/// because OpenUtau/UTAU `temp.bat` scripts execute `@set temp=...\res-xxxx.wav`, which poisons
/// `std::env::temp_dir()` when `TMP` is unset.
pub fn startup_lock_path(port: u16) -> PathBuf {
    if let Some(home) = std::env::var_os("USERPROFILE")
        .filter(|v| !v.is_empty())
        .or_else(|| std::env::var_os("HOME").filter(|v| !v.is_empty()))
    {
        let dir = PathBuf::from(home).join(brand::HOME_DIR);
        if std::fs::create_dir_all(&dir).is_ok() {
            return dir.join(format!("{}-client-startup-{port}.lock", brand::ID));
        }
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
        let dir = PathBuf::from(local).join(brand::ID);
        if std::fs::create_dir_all(&dir).is_ok() {
            return dir.join(format!("{}-client-startup-{port}.lock", brand::ID));
        }
    }
    let raw_user = std::env::var("USERNAME")
        .or_else(|_| std::env::var("USER"))
        .unwrap_or_else(|_| "user".to_string());
    let safe_user: String = raw_user
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    std::env::temp_dir().join(format!(
        "{}-client-startup-{port}-{safe_user}.lock",
        brand::ID
    ))
}

const SCRUBBED_BATCH_ENV_KEYS: &[&str] = &[
    "tool", "output", "resamp", "samples", "cachedir", "flag", "env", "stp", "vel", "params",
    "helper",
];

/// Returns true if a variable set by `temp.bat` or for a single client call must not reach the server.
fn is_scrubbed_env_key(key: &str) -> bool {
    SCRUBBED_BATCH_ENV_KEYS
        .iter()
        .chain(&[brand::ENV_PHRASE_PREPARE, brand::ENV_ROLE])
        .any(|k| k.eq_ignore_ascii_case(key))
}

fn clean_temp_dir_for_daemon() -> Option<String> {
    if let Ok(tmp) = std::env::var("TMP") {
        let p = std::path::Path::new(tmp.trim());
        if p.is_dir() {
            return Some(tmp);
        }
    }
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        let cand = PathBuf::from(local.trim()).join("Temp");
        if cand.is_dir() {
            return Some(cand.to_string_lossy().into_owned());
        }
    }
    None
}

#[cfg(windows)]
fn build_scrubbed_win32_env_block() -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;

    let mut pairs: Vec<(String, std::ffi::OsString, std::ffi::OsString)> = Vec::new();
    let fallback_temp = clean_temp_dir_for_daemon();

    for (k, v) in std::env::vars_os() {
        let k_lossy = k.to_string_lossy();
        if k_lossy.is_empty() {
            continue;
        }
        let lower = k_lossy.to_ascii_lowercase();
        if is_scrubbed_env_key(&k_lossy) {
            continue;
        }
        if lower == "temp" {
            let v_str = v.to_string_lossy();
            let p = std::path::Path::new(v_str.trim().trim_matches('"'));
            if !p.is_dir() {
                if let Some(ref clean) = fallback_temp {
                    pairs.push((lower, k, std::ffi::OsString::from(clean)));
                }
                continue;
            }
        }
        pairs.push((lower, k, v));
    }

    // Win32 Unicode environment blocks must be sorted case-insensitively and double-NUL terminated.
    pairs.sort_by(|a, b| a.0.cmp(&b.0));
    let mut block: Vec<u16> = Vec::new();
    for (_, k, v) in pairs {
        block.extend(k.encode_wide());
        block.push(b'=' as u16);
        block.extend(v.encode_wide());
        block.push(0);
    }
    block.push(0);
    block
}

pub fn try_acquire_startup_lock(port: u16, timeout: Duration) -> Option<File> {
    let path = startup_lock_path(port);
    let deadline = Instant::now() + timeout;
    loop {
        if let Ok(file) = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
        {
            if file.try_lock().is_ok() {
                return Some(file);
            }
        }
        if Instant::now() >= deadline {
            return None;
        }
        std::thread::sleep(Duration::from_millis(150));
    }
}

struct SpawnedServerProcess {
    #[cfg(windows)]
    process_handle: windows_sys::Win32::Foundation::HANDLE,
    working_dir: PathBuf,
}

impl SpawnedServerProcess {
    fn poll_exit_code(&self) -> Option<u32> {
        #[cfg(windows)]
        unsafe {
            use windows_sys::Win32::Foundation::WAIT_OBJECT_0;
            use windows_sys::Win32::System::Threading::{GetExitCodeProcess, WaitForSingleObject};

            if !self.process_handle.is_null()
                && WaitForSingleObject(self.process_handle, 0) == WAIT_OBJECT_0
            {
                let mut code: u32 = 0;
                if GetExitCodeProcess(self.process_handle, &mut code) != 0 {
                    return Some(code);
                }
                return Some(1);
            }
            None
        }
        #[cfg(not(windows))]
        {
            None
        }
    }
}

#[cfg(windows)]
impl Drop for SpawnedServerProcess {
    fn drop(&mut self) {
        if !self.process_handle.is_null() {
            unsafe {
                windows_sys::Win32::Foundation::CloseHandle(self.process_handle);
            }
            self.process_handle = std::ptr::null_mut();
        }
    }
}

fn wait_for_server_with_child(
    port: u16,
    timeout: Duration,
    log_prefix: &str,
    child: Option<&SpawnedServerProcess>,
) -> Result<(), String> {
    println!(
        "{log_prefix} Waiting up to {}s for server at port {port}...",
        timeout.as_secs()
    );
    let t0 = Instant::now();
    let deadline = t0 + timeout;
    while Instant::now() < deadline {
        if is_server_ready(port) {
            println!(
                "{log_prefix} Server became ready after {:.1}s.",
                t0.elapsed().as_secs_f64()
            );
            return Ok(());
        }
        if let Some(proc_guard) = child {
            if let Some(code) = proc_guard.poll_exit_code() {
                if code != 0 {
                    return Err(format!(
                        "{} exited prematurely with code {code} (check logs/{} in '{}').",
                        brand::SERVER_NAME,
                        brand::SERVER_LOG_FILE,
                        proc_guard.working_dir.display()
                    ));
                }
            }
        }
        std::thread::sleep(Duration::from_millis(400));
    }
    println!(
        "{log_prefix} Server did not become ready within {}s.",
        timeout.as_secs()
    );
    Err(format!(
        "Server launched (warming up in background), but did not become ready within {}s.",
        timeout.as_secs()
    ))
}

pub fn wait_for_server_to_start(port: u16, timeout: Duration, log_prefix: &str) -> bool {
    wait_for_server_with_child(port, timeout, log_prefix, None).is_ok()
}

pub fn ensure_server_running(port: u16, loc: &ServerLocation) -> Result<(), String> {
    ensure_server_running_with_mode(port, loc, false)
}

pub fn ensure_server_running_with_mode(
    port: u16,
    loc: &ServerLocation,
    require_native_server: bool,
) -> Result<(), String> {
    if is_server_ready(port) {
        return Ok(());
    }

    println!("[Main] Server not ready. Acquiring startup lock...");
    let _lock = try_acquire_startup_lock(port, STARTUP_LOCK_TIMEOUT);

    let mut proceed_to_communication = false;
    if _lock.is_some() {
        if is_server_ready(port) {
            proceed_to_communication = true;
        } else if !is_port_in_use(port) {
            println!(
                "[Main] Port {port} is free. Launching {} server...",
                brand::NAME
            );
            if loc.server_root.is_none() && loc.server_exe.is_none() {
                return Err(format!(
                    "Could not locate {name} server directory. Please run {bat} (or '{server} --register-only') once in the {name} installation folder to register ~/{home}/server.json, or set {env_home}.",
                    name = brand::NAME,
                    bat = brand::START_BAT,
                    server = brand::SERVER_NAME,
                    home = brand::HOME_DIR,
                    env_home = brand::ENV_HOME,
                ));
            }
            let child = launch_server_process_with_mode(loc, port, require_native_server)?;
            wait_for_server_with_child(port, SERVER_WAIT_TIMEOUT, "[InitialWait]", Some(&child))?;
            proceed_to_communication = true;
        } else {
            println!("[Main] Port {port} is in use; waiting for server initialization...");
        }
    } else {
        println!("[Main] Another client instance holds the startup lock; waiting for server...");
    }

    if !proceed_to_communication
        && wait_for_server_with_child(port, SERVER_WAIT_TIMEOUT, "[FinalWait]", None).is_err()
    {
        return Err("Error: Server failed readiness check within timeout.".to_string());
    }
    Ok(())
}

pub fn communicate_with_server(port: u16, payload: &str, media_type: &str) -> Result<(), String> {
    communicate_with_server_path(port, "/", payload, media_type)
}

pub fn communicate_with_server_path(
    port: u16,
    path: &str,
    payload: &str,
    media_type: &str,
) -> Result<(), String> {
    let max_retries = 2usize;
    let retry_delay = Duration::from_millis(800);

    for attempt in 1..=(max_retries + 1) {
        println!(
            "[Communicate] Sending POST {path} (Attempt {attempt}/{})...",
            max_retries + 1
        );
        match http_request_loopback(
            port,
            "POST",
            path,
            Some((payload, media_type)),
            Duration::from_secs(2),
            Duration::from_secs(180),
        ) {
            Ok(resp) if (200..300).contains(&resp.status) => {
                println!(
                    "[Communicate] Success (Attempt {attempt}, Status: {})",
                    resp.status
                );
                return Ok(());
            }
            Ok(resp) => {
                eprintln!(
                    "[Communicate] Error (Attempt {attempt}): Status {} {} - {}",
                    resp.status, resp.reason, resp.body
                );
                if resp.status == 503 && attempt <= max_retries {
                    println!("[Communicate] Server still initializing (503), retrying...");
                } else {
                    break;
                }
            }
            Err(HttpError::ReadTimeout) => {
                eprintln!("[Communicate] Request Timed Out (Attempt {attempt}).");
                break;
            }
            Err(HttpError::ConnectRefusedOrUnreachable(_)) | Err(HttpError::ConnectTimeout) => {
                eprintln!("[Communicate] Connect Error (Attempt {attempt}).");
            }
            Err(err) => {
                eprintln!("[Communicate] Post-Connect Error (Attempt {attempt}): {err}");
                break;
            }
        }

        if attempt <= max_retries {
            std::thread::sleep(retry_delay);
        }
    }

    Err("[Communicate] Failed after all attempts.".to_string())
}

pub fn launch_server_process(loc: &ServerLocation, port: u16) -> Result<(), String> {
    launch_server_process_with_mode(loc, port, false).map(|_| ())
}

#[cfg(windows)]
fn launch_server_process_with_mode(
    loc: &ServerLocation,
    port: u16,
    require_native: bool,
) -> Result<SpawnedServerProcess, String> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{
        CreateProcessW, CREATE_NEW_PROCESS_GROUP, CREATE_NO_WINDOW, CREATE_UNICODE_ENVIRONMENT,
        PROCESS_INFORMATION, STARTUPINFOW,
    };

    let managed_args =
        format!("--managed --idle-timeout {MANAGED_IDLE_TIMEOUT_SECS} --port {port}");
    let working_dir = loc
        .server_root
        .clone()
        .or_else(|| {
            loc.server_exe
                .as_ref()
                .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        })
        .ok_or_else(|| "Missing server working directory".to_string())?;

    let _ = require_native;
    let cmd_line = if let Some(ref server_exe) = loc.server_exe {
        format!("\"{}\" {managed_args}", server_exe.display())
    } else if let Some(ref launcher) = loc.launcher_script {
        format!("cmd.exe /C \"\"{}\" {managed_args}\"", launcher.display())
    } else {
        return Err(format!(
            "Native {exe} binary was not found. Please run {bat} or '{exe} --register-only' in your {name} installation folder to register ~/{home}/server.json (or set {env_home}).",
            exe = brand::SERVER_EXE,
            bat = brand::START_BAT,
            name = brand::NAME,
            home = brand::HOME_DIR,
            env_home = brand::ENV_HOME,
        ));
    };

    let mut cmd_utf16: Vec<u16> = std::ffi::OsStr::new(&cmd_line)
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let work_utf16: Vec<u16> = working_dir
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let title_utf16: Vec<u16> = std::ffi::OsStr::new(&format!("{} Server", brand::NAME))
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();

    let mut si: STARTUPINFOW = unsafe { std::mem::zeroed() };
    si.cb = std::mem::size_of::<STARTUPINFOW>() as u32;
    si.lpTitle = title_utf16.as_ptr() as *mut u16;

    let mut pi: PROCESS_INFORMATION = unsafe { std::mem::zeroed() };
    let env_block = build_scrubbed_win32_env_block();

    // CRITICAL: bInheritHandles = 0 (FALSE) prevents inheriting OpenUtau's redirected pipe handles,
    // and `env_block` scrubs `temp.bat` batch variables (`@set temp=...\res-xxxx.wav`, `tool`, `output`).
    let created = unsafe {
        CreateProcessW(
            std::ptr::null(),
            cmd_utf16.as_mut_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            0,
            CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP | CREATE_UNICODE_ENVIRONMENT,
            env_block.as_ptr() as *const std::ffi::c_void,
            work_utf16.as_ptr(),
            &si,
            &mut pi,
        )
    };

    if created == 0 {
        let err = std::io::Error::last_os_error();
        return Err(format!(
            "CreateProcessW failed ({err}) when launching '{cmd_line}'."
        ));
    }

    let pid = pi.dwProcessId;
    unsafe {
        if !pi.hThread.is_null() {
            CloseHandle(pi.hThread);
        }
    }

    println!(
        "[LaunchServer] Started detached Windows server (PID {pid}) in '{}'.",
        working_dir.display()
    );
    Ok(SpawnedServerProcess {
        process_handle: pi.hProcess,
        working_dir,
    })
}

#[cfg(not(windows))]
fn launch_server_process_with_mode(
    loc: &ServerLocation,
    port: u16,
    require_native: bool,
) -> Result<SpawnedServerProcess, String> {
    use std::os::unix::process::CommandExt;
    use std::process::{Command, Stdio};

    let working_dir = loc
        .server_root
        .clone()
        .or_else(|| {
            loc.server_exe
                .as_ref()
                .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        })
        .ok_or_else(|| "Missing server working directory".to_string())?;

    let _ = require_native;
    let log_dir = working_dir.join("logs");
    let log_file_path = if std::fs::create_dir_all(&log_dir).is_ok() {
        log_dir.join(brand::SERVER_LOG_FILE)
    } else {
        std::env::temp_dir().join(brand::SERVER_LOG_FILE)
    };
    let log_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_file_path)
        .map_err(|e| format!("Failed to open server log {}: {e}", log_file_path.display()))?;
    let log_err = log_file
        .try_clone()
        .map_err(|e| format!("Failed to clone log fd: {e}"))?;

    let mut cmd = if let Some(ref server_exe) = loc.server_exe {
        let mut c = Command::new(server_exe);
        c.args([
            "--managed",
            "--idle-timeout",
            &MANAGED_IDLE_TIMEOUT_SECS.to_string(),
            "--port",
            &port.to_string(),
        ]);
        c
    } else if let Some(ref launcher) = loc.launcher_script {
        let mut c = Command::new("bash");
        c.arg(launcher).args([
            "--managed",
            "--idle-timeout",
            &MANAGED_IDLE_TIMEOUT_SECS.to_string(),
            "--port",
            &port.to_string(),
        ]);
        c
    } else {
        return Err(format!(
            "Native {server} binary was not found. Please run '{server} --register-only' in your {name} installation folder to register ~/{home}/server.json (or set {env_home}).",
            server = brand::SERVER_NAME,
            name = brand::NAME,
            home = brand::HOME_DIR,
            env_home = brand::ENV_HOME,
        ));
    };

    for (k, _) in std::env::vars() {
        if is_scrubbed_env_key(&k) {
            cmd.env_remove(&k);
        }
    }
    cmd.current_dir(&working_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(log_err));

    unsafe {
        unsafe extern "C" {
            fn setsid() -> i32;
        }
        cmd.pre_exec(|| {
            setsid();
            Ok(())
        });
    }

    let child = cmd
        .spawn()
        .map_err(|e| format!("Failed to spawn server process: {e}"))?;
    println!(
        "[LaunchServer] Launched detached background server (PID {}, log: {}).",
        child.id(),
        log_file_path.display()
    );
    Ok(SpawnedServerProcess { working_dir })
}
