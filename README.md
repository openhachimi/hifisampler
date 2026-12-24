# Melos

[中文文档](README_zh_cn.md) | [English Document](README.md) | [Python Branch (hifisampler / `main`)](https://github.com/openhachimi/hifisampler/tree/main)

A pure-Rust neural UTAU / OpenUtau singing synthesis engine (`melos` branch) built on [pc-nsf-hifigan](https://github.com/openvpi/vocoders), HN-SEP, and **Melos's own custom-trained lightweight neural models**, supporting **full-phrase continuous synthesis directly in the native OpenUtau client**. Runs across Windows, Linux, and macOS with NVIDIA, AMD, Intel GPU and CPU support.

**For Jinriki VOCALOID / OtoMAD use, please check out our [Hachimisampler](https://github.com/openhachimi/hachimisampler).**

---

## Why Melos?

Traditional UTAU / OpenUtau resamplers render every note one by one and then overlap-fade isolated `.wav` files. That makes phrase rendering slow and often leaves seam dips, phase hollowing, or a robotic "looped/organ-like" sound on long holds.

**Melos** rebuilds the full engine in native Rust and introduces three practical AI acoustic upgrades in **`v0.4.0`** — working right inside the **native OpenUtau client (`CLASSIC` renderer) and classic UTAU**:

| Singing Experience | Traditional Single-Note Engines | Melos (`melos` + `melos-wavtool`) |
| :--- | :--- | :--- |
| **Note Transitions (Legato / VCV)** | Per-note renders faded together; prone to seam dips | **Full-phrase continuous synthesis** for smooth, connected phrasing |
| **Long Holds (8–15s Sustains)** | Audible loop pumping or flat synthetic buzz | **Natural breath evolution** and steady volume on sustained notes |
| **Wide Pitch Shifts & `g` (Gender)** | High notes sound thin/chipmunky; low `g` slurs `s/sh` | **Fuller high notes & clear `s/sh` consonants** when shifting `g` |
| **Vocal Style & Growl** | High tension clips easily; soft falsetto drops in volume | **More human-like tone shaping & growl** with balanced loudness |
| **Render Speed & Fallback** | 20 notes = 20 separate GPU runs | **1 run per phrase (~1.5x–2.3x faster)** with seamless single-note fallback |

### Key Highlights (In Plain Terms)

1. **What Does Melos `v0.4.0` Do Under the Hood? (Custom-Trained Models Instead of Rigid Math Tricks)**:
   Classic resamplers rely on fixed mathematical rules for time-stretching, pitch-shifting, and EQ, which quickly expose a synthetic or robotic sound on extreme edits. Starting in `v0.4.0`, Melos runs **three compact, self-trained neural networks** (trained by us on real singing recordings and bundled under Apache-2.0) right before the vocoder:
   - **Natural Long Notes Instead of Mechanical Loops**: Predicts realistic subtle breath evolution and vocal life during 8–15s holds with rock-steady volume, eliminating loop pumping and organ-like buzz.
   - **Cleaner High Pitches & Clear Consonants with `g`**: Re-shapes pitched harmonics and vocal-tract formants naturally while protecting crisp consonants (`s/sh/ch/t/f`) from getting slurred. Normal notes skip this automatically at zero cost.
   - **More Expressive Singing Styles & Growl**: Shapes `Ht` (tension), `Ho` (openness), `Hr` (bright ring), and `HG` (growl) the way real singers shift resonance and effort, with balanced loudness to prevent clipping or sudden drops.
   - All three models work out of the box and can be toggled individually in `melos-server.yaml`.
2. **Fast Native Engine & Zero Conflict with `hifisampler` ([`rust/`](rust/))**:
   - No Python or PyTorch installation required. Hardware acceleration works out of the box (DirectML for AMD / Intel / NVIDIA GPUs on Windows, CoreML on macOS, CUDA / CPU on Linux).
   - Every binary, config, cache, and port uses isolated `melos` naming so it sits safely beside `hifisampler`.
3. **`melos-wavtool` Also Works Standalone with Any Resampler**:
   - Even when mixing in other resamplers (`fresamp`, `moresampler`, `TIPS`, `straycat`, `hifisampler`, etc.), `melos-wavtool` stitches transitions quickly with fewer clicks, better overlap alignment, and zero project clutter.

> For architecture internals and detailed benchmarks, see [`rust/BENCHMARK_REPORT.md`](rust/BENCHMARK_REPORT.md).

---

## How to Use?

### Method 1: All-in-One (AIO) Package (Recommended — Windows / macOS / Linux)

No Rust toolchain, Python installation, or manual dependency/model setup required:

1. Download the Melos All-in-One archive for your platform from [Releases](https://github.com/openhachimi/hifisampler/releases) (under `v0.4.0-melos`):
   - **Windows x64**: `melos-v0.4.0-win64-dml.zip` (DirectML GPU + CPU ONNX Runtime for AMD / Intel / NVIDIA GPUs + pre-packaged ONNX models)
   - **macOS Apple Silicon (M-series)**: `melos-v0.4.0-macos-arm64-coreml.tar.gz` (arm64 CoreML / CPU ONNX Runtime + ONNX models)
   - **macOS Intel**: `melos-v0.4.0-macos-x64-coreml.tar.gz` (x86_64 CoreML / CPU ONNX Runtime + ONNX models)
   - **Linux x64 / ARM64**: `melos-v0.4.0-linux-x64-aio.tar.gz` / `melos-v0.4.0-linux-arm64-aio.tar.gz` (CPU ONNX Runtime + ONNX models; pure Apache-2.0 `*-bins-only.*` archives without weights/runtime libraries are also provided per platform)
   - **Versioning Convention**: To clearly distinguish releases in the shared repository, **Melos (`melos` branch) starts at `0.2.0` and uses even minor versions (`0.2.0`, `0.4.0`, `0.6.0`, ...)**, whereas **hifisampler (`main` branch) uses odd minor versions (`0.1.0`, `0.3.0`, `0.5.0`, ...)**. Melos also defaults to isolated port `8574` and beacon `~/.melos/server.json`, allowing safe side-by-side coexistence.
2. **Initialize registration once on first use**:
   - **Windows**: Double-click `melos-start.bat` once (creates `melos-server.yaml`, registers `~/.melos/server.json`, and warms up `melos-server.exe`).
   - **macOS / Linux**: Extract the tarball; on macOS clear quarantine once (`xattr -cr ./melos`), then run `bash ./melos/melos-start.sh --register-only` (or `bash ./melos/melos-start.sh` to start in the foreground).
   - Once registered, you **do not need to open the launcher manually** in daily OpenUtau use — `melos` / `melos.exe` automatically starts `melos-server` in the background on demand whenever rendering starts.
3. **Connect to the native OpenUtau client (using the default `CLASSIC` renderer)**:
   - **Full-Phrase Continuous Mel Mode (Recommended)**:
     1. Copy `melos.exe` (or `melos` on macOS / Linux) and `melos.yaml` into OpenUtau's `Resamplers` folder.
     2. Copy `melos-wavtool.exe` (or `melos-wavtool` on macOS / Linux) into OpenUtau's `Wavtools` folder *(Tip: `melos` includes automatic Resampler/Wavtool dual-role detection, so copying `melos` into `Wavtools` works too).*
     3. In your OpenUtau track header, set **Resampler** = `melos.exe` (/`melos`) and **Wavtool** = `melos-wavtool.exe` (/`melos-wavtool`).
   - **Standalone Universal Wavtool Mode (No Server or Models Required)**: Even if you use other resamplers (`fresamp`, `moresampler`, `TIPS`, `doppeltler`, `hifisampler`, `straycat`, `worldline`, etc.), you can grab just `melos-wavtool.exe` (/`melos-wavtool`) from the `*-bins-only.*` or AIO archive, place it in OpenUtau's `Wavtools` folder, and use it standalone — or mix `melos` and third-party resamplers freely on the same track.
   - **Single-Note Compatibility Mode (Optional)**: If you prefer OpenUtau's built-in `convergence` or `simple` wavtools, copy only `melos.exe` (/`melos`) + `melos.yaml` into `Resamplers`; `melos` automatically detects non-Melos wavtools and falls back cleanly to single-note WAV synthesis.
4. In OpenUtau Piano Roll, click **`⚙` (Configure Expressions) -> "Add all expressions suggested by renderers" -> "Apply"** to import all supported flags.

---

## Standalone Universal Wavtool: `melos-wavtool`

`melos-wavtool` also works as a general-purpose wavtool for **any UTAU / OpenUtau resampler**:

- **Instant Startup & Clean Output Folders**: When rendering notes from other resamplers, it runs in-process without starting `melos-server` and leaves zero extra sidecar files behind.
- **Mix Multiple Resamplers on One Track**: Alternate freely between `melos` and external resamplers in the same phrase without interference.
- **Cleaner, More Solid Seams**: Aligns vowel phase across overlaps, balances fade curves to prevent volume dips, softens clipping peaks, and removes hard-cut clicks (`16-bit`, `24-bit`, or `32-bit Float` output).

<details>
<summary>Optional Environment Variables for Advanced Users (Sensible Defaults Built In)</summary>

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `MELOS_WAVTOOL_PHASE` | `1` | Vowel phase alignment across overlaps (`1` = on, `0` = off) |
| `MELOS_WAVTOOL_XFD` | `adaptive` | Crossfade mode: `adaptive`, `linear`, or `equal_power` |
| `MELOS_WAVTOOL_SOFTCLIP` | `1` | Transparent peak soft-limiter (`1` = on, `0` = off) |
| `MELOS_WAVTOOL_DECLICK` | `1` | Hard-edge de-click (`1` = on, `0` = off) |
| `MELOS_WAVTOOL_FORMAT` | `pcm16` | Standalone export format: `pcm16`, `pcm24`, or `float32` |
| `MELOS_WAVTOOL_DITHER` | `none` | Dither: `none` or `tpdf` |
| `MELOS_WAVTOOL_STANDALONE` | `0` | Set to `1` to always run standalone without contacting the server |

</details>

---

### Method 2: Building from Source (Windows / Linux / macOS)

1. Install a standard Rust toolchain (`rustup`, `edition = 2021`) and build the release binaries:
   ```bash
   cd rust
   cargo build --release --bins
   ```
   Binaries are emitted to `rust/target/release/`:
   - `melos-server` (`/ .exe`): HTTP + ONNX acoustic inference server
   - `melos` (`/ .exe`): Phrase-aware resampler CLI client with dual-role auto-detection
   - `melos-wavtool` (`/ .exe`): Continuous phrase Mel + F0 & standalone wavtool CLI client
   - `hifi_bench` (`/ .exe`): Latency, throughput, audio equivalence, and phrase continuity benchmark suite
2. Place the ONNX Runtime shared library (`onnxruntime.dll` with DirectML support on Windows, or configure `ORT_DYLIB_PATH`) and model weights in the engine root folder:
   - Vocoder: `pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/model.onnx` (upstream: [openvpi/vocoders Releases](https://github.com/openvpi/vocoders/releases))
   - Harmonic-Noise Separator (optional; required for `Hb` / `Hv` or mechanical `Ht` / `Ho` / `Hr` fallback): `hnsep/vr/model.onnx` (upstream weights: [yxlllc/vocal-remover `hnsep_240512`](https://github.com/yxlllc/vocal-remover/releases/tag/hnsep_240512), exportable via `hnsep/convert_hnsep_to_onnx.py`; setting `hnsep_model_path: ""` in `melos-server.yaml` runs the server without HN-SEP)
   - Melos `v0.4.0` Neural Models (optional; extract `neural/` from any AIO release archive or train/export with `melos_neural/`; degrades cleanly to analytical/mechanical DSP when omitted):
     - `neural/melos-sustain-coart.onnx`
     - `neural/melos-pitch-formant.onnx`
     - `neural/melos-style-adapter.onnx`
3. Copy `melos-server.default.yaml` to `melos-server.yaml` (`model_type: "onnx"`), register the server once, and place the client binaries in OpenUtau (`~/.local/share/OpenUtau/Resamplers/` and `Wavtools/` on Linux / macOS alongside [`rust/melos.yaml`](rust/melos.yaml)):
   ```powershell
   .\melos-server.exe --register-only
   ```

---

## Hardware Acceleration & `melos-server.yaml` Options

| Setting | Default | Description |
| :--- | :--- | :--- |
| `performance.device` | `"auto"` | Hardware device preference: `"auto"` (uses GPU acceleration automatically when available, falling back to CPU), `"dml"`, `"cuda"`, `"coreml"`, or `"cpu"` |
| `performance.hnsep_device` | `"auto"` | Optional override for breath/voice separator (`"auto"` follows `device`; set `"cpu"` on older integrated GPUs) |
| `performance.neural_device` | `"auto"` | Optional device override for the three `v0.4.0` AI enhancement models (`"auto"` follows `device`; set `"cpu"` if GPU memory is tight) |
| `performance.max_workers` | `2` | Parallel worker threads (`2`–`4` recommended) |
| `performance.idle_timeout` | `0` | Auto-shutdown timer in seconds (`0` = stay running; auto-started servers default to `600`s idle timeout) |
| `processing.wave_norm` | `true` | Balances note loudness automatically when using the `P` flag |
| `processing.auto_vocal_fry` | `true` | Adds subtle vocal fry on deep pitch scoops (steps aside when `HG` growl is active) |
| `processing.loop_mode` | `true` | Classic sustain loop fallback (automatically superseded by AI sustain when `neural_sustain_coart` is on, unless `He` flag is set on a note) |
| `processing.neural_sustain_coart` | `true` | Enables AI natural breathing sustain & smooth transitions |
| `processing.neural_pitch_formant` | `true` | Enables AI wide pitch-shift cleanup & consonant-safe `g` voice shaping |
| `processing.neural_style_adapter` | `true` | Enables AI vocal style (`Ht` / `Ho` / `Hr`) & growl (`HG`) shaping |
| `processing.peak_limit` | `1.0` | Maximum output waveform peak ceiling (`0.0`–`1.0`) |

### Telemetry & Health Endpoints

`melos-server` listens on `http://127.0.0.1:8574` by default (configurable via `--port`, `MELOS_PORT`, or `melos-server.yaml`; strictly isolated from `hifisampler`'s port `8572`, configs, caches, and `~/.hifisampler/server.json` via `~/.melos/server.json`):
- `GET /health`: Readiness state, active in-flight job count, and server uptime
- `GET /stats`: Request counts, feature & HN-SEP cache hit rates, P95 latency, and per-stage timing breakdown (feature / synthesis / postprocess)

---

## Implemented Flags

Import `melos.yaml` in the native OpenUtau client to enable all supported expression flags:

- **g (`gen`):** Adjust gender / formants (positive = deeper/masculine, negative = brighter/feminine).
  - Range: `-100` to `100` | Default: `0`
- **Hb:** Breathiness / aperiodic noise component percentage.
  - Range: `0` to `500` | Default: `100`
- **Hv:** Voicing / harmonic component percentage.
  - Range: `0` to `150` | Default: `100`
- **Ht:** Glottal vocal tension (spectral tilt & aperiodic coupling).
  - Range: `-100` to `100` | Default: `0`
- **Ho:** Vocal tract openness (positive = open/bright upper formants, negative = covered/warm tone).
  - Range: `-100` to `100` | Default: `0`
- **Hr:** Singer's formant resonance around 3.2 kHz (positive = added projection/ring, negative = softer 3 kHz glare).
  - Range: `-100` to `100` | Default: `0`
- **HG:** Growl / distortion effect.
  - Range: `0` to `100` | Default: `0`
- **Hd:** Frame-rate dynamic expression coupling (couples amplitude envelope & pitch dynamics into smooth per-frame `Ht` tension, `Hr` brightness, and inverse `Hb` breathiness).
  - Range: `-100` to `100` | Default: `0`
- **P (`norm`):** Note-level loudness normalization strength targeting -16 LUFS (requires `wave_norm: true`).
  - Range: `0` to `100` | OpenUtau expression default: `86` (CLI fallback default: `100`)
- **t:** Fine pitch shift in units of 10 cents (`t+10` = +1 semitone).
  - Range: `-120` to `120` | Default: `0`
- **A:** Pitch-slope amplitude modulation for natural vibrato & portamento dynamics.
  - Range: `-100` to `100` | Default: `0`
- **G:** Force regenerate feature cache for the current note.
  - Toggle flag (no value needed)
- **He:** Enable mirrored Mel loop mode for the current note (when `loop_mode: false` in `melos-server.yaml`).
  - Toggle flag (no value needed)

_Note: `B` and `V` were named `Hb` and `Hv` to avoid collisions with standard UTAU flags that carry different semantics._

---

## Distribution & Model License Terms

> **All-in-One (AIO) Package Distribution Policy (Non-Commercial Only):**
> While Melos's own source code and standalone binaries (without bundled weights) are open-source under Apache-2.0, **any All-in-One archive bundling pretrained model weights is strictly restricted to non-commercial use only**. Selling, charging redistribution fees, or bundling the AIO package into commercial software or services is prohibited, and redistributors must comply with all component licenses below:

1. **Melos Engine Source Code, Binaries & Self-Trained Neural Weights — [Apache License 2.0](LICENSE)**
   - All original source code under this repository (including the `rust/` workspace and `melos_neural/` training/export scripts) and Melos's own pretrained neural ONNX models (`neural/melos-sustain-coart.onnx`, `neural/melos-pitch-formant.onnx`, `neural/melos-style-adapter.onnx`) are licensed under Apache-2.0.
   - Network definition and ONNX export helper scripts under `hnsep/` (`nets.py`, `layers.py`, `convert_hnsep_to_onnx.py`) originate from [`tsurumeso/vocal-remover`](https://github.com/tsurumeso/vocal-remover) and [`yxlllc/vocal-remover`](https://github.com/yxlllc/vocal-remover) under the **[MIT License](hnsep/LICENSE)** (`Copyright (c) 2019 tsurumeso`).
2. **`pc-nsf-hifigan` Vocoder Weights — [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)**
   - Provided by the [OpenVPI Team](https://github.com/openvpi/vocoders) (DiffSinger Community Vocoder Project; AIO bundles the original official OpenVPI ONNX weights).
   - Any redistribution containing these weights **must**:
     1. Never be sold or distributed for any fee (`NonCommercial`);
     2. Include a copy of or link to the CC BY-NC-SA 4.0 license and share derivatives under the same terms (`ShareAlike`);
     3. Preserve `pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/NOTICE.txt`, `NOTICE.zh-CN.txt`, and `STATEMENTS.txt` intact with the complete voice-contributor and dataset acknowledgement list;
     4. Document any modifications if weights are ever altered (the AIO ships the original OpenVPI weights with no parameter changes).
3. **`hnsep` Separation Weights — Copyright [`yxlllc`](https://github.com/yxlllc) (No Explicit Weight License; Non-Commercial Bundle Only)**
   - Originate from [`yxlllc/vocal-remover` Release `hnsep_240512`](https://github.com/yxlllc/vocal-remover/releases/tag/hnsep_240512) (`hnsep/vr/model.onnx` is a direct graph export of `vr/model.pt` via `convert_hnsep_to_onnx.py` without altering trained parameters).
   - Note: While the upstream code repository is MIT-licensed, the `hnsep_240512.zip` archive does not carry an explicit separate license covering pretrained weights or training datasets. For strict redistribution or commercial-compliance builds, do **not** bundle `hnsep` weights — set `hnsep_model_path: ""` in `melos-server.yaml` to run cleanly under pure Apache-2.0 / CC terms without HN-SEP, or have end users fetch the weights directly from upstream.

---

## Acknowledgments

- [yjzxkxdn](https://github.com/yjzxkxdn)
- [openvpi](https://github.com/openvpi) for pc-nsf-hifigan
- [yxlllc](https://github.com/yxlllc) & [tsurumeso](https://github.com/tsurumeso) for vocal-remover / HN-SEP
- [MinaminoTenki](https://github.com/Lanhuace-Wan)
- [Linkzerosss](https://github.com/Linkzerosss)
- [MUTED64](https://github.com/MUTED64)
- [mili-tan](https://github.com/mili-tan)
