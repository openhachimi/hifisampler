use std::process::Command;
use uuid::Uuid;

fn client_bin() -> &'static str {
    env!("CARGO_BIN_EXE_hifisampler")
}

fn melos_bin() -> &'static str {
    env!("CARGO_BIN_EXE_melos")
}

fn melos_wavtool_bin() -> &'static str {
    env!("CARGO_BIN_EXE_melos-wavtool")
}

#[test]
fn cli_exits_1_with_no_args_or_fewer_than_4_args() {
    let out0 = Command::new(client_bin()).output().unwrap();
    assert_eq!(out0.status.code(), Some(1));
    let stderr0 = String::from_utf8_lossy(&out0.stderr);
    assert!(stderr0.contains("No arguments provided"));

    let out2 = Command::new(client_bin())
        .args(["arg1.wav", "arg2.wav"])
        .output()
        .unwrap();
    assert_eq!(out2.status.code(), Some(1));
}

#[test]
fn cli_rejects_invalid_output_extension_with_exit_1() {
    let out = Command::new(client_bin())
        .args(["in.wav", "bad_out.mp3", "C4", "100"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
}

#[test]
fn cli_succeeds_against_ephemeral_loopback_http_server() {
    use std::io::{Read, Write};
    use std::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();

    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut raw = Vec::new();
        let mut tmp_buf = [0u8; 4096];
        loop {
            let n = stream.read(&mut tmp_buf).unwrap();
            if n == 0 {
                break;
            }
            raw.extend_from_slice(&tmp_buf[..n]);
            if let Some(hdr_end) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                let hdr_str = String::from_utf8_lossy(&raw[..hdr_end]);
                let content_len: usize = hdr_str
                    .lines()
                    .find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.trim()
                            .eq_ignore_ascii_case("content-length")
                            .then(|| v.trim().parse::<usize>().ok())?
                    })
                    .unwrap_or(0);
                if raw.len() >= hdr_end + 4 + content_len {
                    break;
                }
            }
        }
        let req = String::from_utf8_lossy(&raw).into_owned();
        assert!(req.starts_with("POST / HTTP/1.1"));
        assert!(req.contains("special (voice-1) [take2].wav"));

        let body = "Success: 'special' -> 'out'";
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        stream.write_all(resp.as_bytes()).unwrap();
        stream.flush().unwrap();
    });

    let tmp = std::env::temp_dir().join(format!("hifi_cli_bin_{}", Uuid::new_v4().simple()));
    std::fs::create_dir_all(&tmp).unwrap();
    let in_path = tmp.join("special (voice-1) [take2].wav");
    let out_path = tmp.join("out (rendered) [final].wav");

    let out = Command::new(client_bin())
        .args([
            in_path.to_str().unwrap(),
            out_path.to_str().unwrap(),
            "A4",
            "100",
        ])
        .env("HIFISAMPLER_PORT", port.to_string())
        .output()
        .unwrap();

    assert_eq!(out.status.code(), Some(0));
    assert!(out.stdout.is_empty(), "fast-path should emit zero stdout");
    assert!(out.stderr.is_empty(), "fast-path should emit zero stderr");

    server_thread.join().unwrap();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn melos_and_wavtool_absolutize_relative_openutau_paths_against_client_cwd() {
    use std::io::{Read, Write};
    use std::net::TcpListener;

    let tmp_raw =
        std::env::temp_dir().join(format!("melos_issue45_46_{}", Uuid::new_v4().simple()));
    std::fs::create_dir_all(&tmp_raw).unwrap();
    #[cfg(not(windows))]
    let tmp = std::fs::canonicalize(&tmp_raw).unwrap_or(tmp_raw);
    #[cfg(windows)]
    let tmp = tmp_raw;
    let cache_dir = tmp.join("OpenUtau").join("Cache");
    let server_dir = tmp.join("OpenUtau").join("Resamplers").join("melos");
    std::fs::create_dir_all(&cache_dir).unwrap();
    std::fs::create_dir_all(&server_dir).unwrap();

    // Real OpenUtau ExeWavtool.cs writes `@set output=cat-<hash>.wav` (relative to Cache!)
    let bat_content = format!(
        "@set oto={cache}\r\n\
         @set tool={wt}\r\n\
         @set output=cat-0a64f33c8dc05542.wav\r\n\
         @set helper=temp_helper.bat\r\n\
         @set cachedir={cache}\r\n\
         @set params=100 0 !120 AA\r\n\
         @set flag=\"\"\r\n\
         @set vel=100\r\n\
         @set temp=\"%cachedir%\\res-0001.wav\"\r\n\
         @call %helper% \"%oto%\\wav-src.wav\" C4 480@120+0 0 0 300 0 0 0\r\n",
        cache = cache_dir.display(),
        wt = melos_wavtool_bin(),
    );
    std::fs::write(cache_dir.join("temp.bat"), bat_content.as_bytes()).unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();

    let server_thread = std::thread::spawn(move || {
        let mut requests = Vec::with_capacity(5);
        for _ in 0..5 {
            let (mut stream, _) = listener.accept().unwrap();
            let mut raw = Vec::new();
            let mut tmp_buf = [0u8; 4096];
            loop {
                let n = stream.read(&mut tmp_buf).unwrap();
                if n == 0 {
                    break;
                }
                raw.extend_from_slice(&tmp_buf[..n]);
                if let Some(hdr_end) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                    let hdr_str = String::from_utf8_lossy(&raw[..hdr_end]);
                    let content_len: usize = hdr_str
                        .lines()
                        .find_map(|l| {
                            let (k, v) = l.split_once(':')?;
                            k.trim()
                                .eq_ignore_ascii_case("content-length")
                                .then(|| v.trim().parse::<usize>().ok())?
                        })
                        .unwrap_or(0);
                    if raw.len() >= hdr_end + 4 + content_len {
                        let body =
                            String::from_utf8_lossy(&raw[hdr_end + 4..hdr_end + 4 + content_len])
                                .into_owned();
                        let req_line = hdr_str.lines().next().unwrap_or("").to_string();
                        requests.push((req_line, body));
                        break;
                    }
                }
            }
            let body = "Success";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(resp.as_bytes()).unwrap();
            stream.flush().unwrap();
        }
        requests
    });

    // 1) `melos` invoked inside `temp.bat` (inherits `tool` + `output` env vars) -> routes to `/phrase/prepare`
    let out1 = Command::new(melos_bin())
        .current_dir(&cache_dir)
        .env("MELOS_PORT", port.to_string())
        .env("tool", melos_wavtool_bin())
        .env("output", "cat-0a64f33c8dc05542.wav")
        .args(["wav-src.wav", "res-0001.wav", "C4", "100"])
        .output()
        .unwrap();
    assert_eq!(
        out1.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out1.stderr)
    );

    // 2) `melos-wavtool` invoked in Cache dir with relative `cat-0a64f33c8dc05542.wav` AND comma-decimal tokens
    let out2 = Command::new(melos_wavtool_bin())
        .current_dir(&cache_dir)
        .env("MELOS_PORT", port.to_string())
        .args([
            "cat-0a64f33c8dc05542.wav",
            "res-0001.wav",
            "12,5",
            "480@120,0+0,5",
            "0",
            "5,0",
            "35",
            "0",
            "100",
            "100",
            "0",
        ])
        .output()
        .unwrap();
    assert_eq!(
        out2.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out2.stderr)
    );

    // 3) `melos` invoked with `NUL` sink -> preserves null sink (`/` endpoint, never `<cwd>\NUL`)
    let out3 = Command::new(melos_bin())
        .current_dir(&cache_dir)
        .env("MELOS_PORT", port.to_string())
        .args(["wav-src.wav", "NUL", "C4", "100"])
        .output()
        .unwrap();
    assert_eq!(
        out3.status.code(),
        Some(0),
        "stderr={}",
        String::from_utf8_lossy(&out3.stderr)
    );

    // 4) User switches OpenUtau Wavtool back to `convergence` (`ExeResampler` spawns `melos` directly
    //    WITHOUT `tool`/`output` env vars while stale `temp.bat` still sits in Cache without `cat-*.wav`)
    //    -> MUST route to `POST /` (full WAV), NEVER `/phrase/prepare` (64-sample silent stub)!
    let out4 = Command::new(melos_bin())
        .current_dir(&cache_dir)
        .env("MELOS_PORT", port.to_string())
        .env_remove("tool")
        .env_remove("TOOL")
        .env_remove("output")
        .env_remove("OUTPUT")
        .args([
            "wav-src.wav",
            "res-0001.wav",
            "C4",
            "100",
            "0",
            "300",
            "0",
            "0",
            "100",
            "0",
            "!120",
            "AA",
        ])
        .output()
        .unwrap();
    assert_eq!(out4.status.code(), Some(0));

    // 5) Classic UTAU 12-arg unquoted empty `%flag%` inside `temp.bat` -> normalized to 13 args
    let out5 = Command::new(melos_bin())
        .current_dir(&cache_dir)
        .env("MELOS_PORT", port.to_string())
        .env("tool", melos_wavtool_bin())
        .env("output", "cat-0a64f33c8dc05542.wav")
        .args([
            "wav-src.wav",
            "res-0001.wav",
            "C4",
            "100",
            "15",
            "300",
            "40",
            "-100",
            "100",
            "0",
            "!120",
            "AA",
        ])
        .output()
        .unwrap();
    assert_eq!(out5.status.code(), Some(0));

    let captured = server_thread.join().unwrap();
    assert_eq!(captured[0].0, "POST /phrase/prepare HTTP/1.1");
    let expected_res = cache_dir.join("res-0001.wav");
    assert!(
        captured[0].1.contains(&*expected_res.to_string_lossy())
            || serde_json::from_str::<serde_json::Value>(&captured[0].1)
                .ok()
                .and_then(|v| v["args"][1].as_str().map(String::from))
                .as_deref()
                == expected_res.to_str(),
        "resampler payload did not absolutize out_file: {}",
        captured[0].1
    );

    assert_eq!(captured[1].0, "POST /phrase/wavtool HTTP/1.1");
    let wt_json: serde_json::Value = serde_json::from_str(&captured[1].1).unwrap();
    let expected_cat = cache_dir.join("cat-0a64f33c8dc05542.wav");
    assert_eq!(
        std::path::Path::new(wt_json["output_file"].as_str().unwrap()),
        expected_cat.as_path(),
        "wavtool output_file must resolve to Cache dir, got: {wt_json}"
    );
    assert_eq!(
        std::path::Path::new(wt_json["input_file"].as_str().unwrap()),
        expected_res.as_path(),
        "wavtool input_file must resolve to Cache dir, got: {wt_json}"
    );
    assert_eq!(wt_json["expected_steps"].as_u64(), Some(1));
    assert!((wt_json["stp_ms"].as_f64().unwrap() - 12.5).abs() < 1e-9);
    assert!((wt_json["dur_ms"].as_f64().unwrap() - 500.5).abs() < 1e-9);

    assert_eq!(captured[2].0, "POST / HTTP/1.1");
    let expected_null = if cfg!(windows) { "nul" } else { "/dev/null" };
    assert!(
        captured[2].1.to_ascii_lowercase().contains(expected_null),
        "null sink altered unexpectedly: {}",
        captured[2].1
    );
    assert!(!captured[2].1.contains(r"\\.\"));

    // 4) Direct `ExeResampler` (`convergence`) call without `tool`/`output` env vars -> `POST /`
    assert_eq!(captured[3].0, "POST / HTTP/1.1");

    // 5) Classic UTAU 12-arg unquoted empty `%flag%` -> re-inserted `""` at slot 4 (`len == 13`)
    assert_eq!(captured[4].0, "POST /phrase/prepare HTTP/1.1");
    let norm_json: serde_json::Value = serde_json::from_str(&captured[4].1).unwrap();
    let norm_arr = norm_json["args"].as_array().unwrap();
    assert_eq!(norm_arr.len(), 13);
    assert_eq!(norm_arr[4].as_str(), Some(""));
    assert_eq!(norm_arr[5].as_str(), Some("15"));
    assert_eq!(norm_arr[11].as_str(), Some("!120"));

    let _ = std::fs::remove_dir_all(&tmp);
}
