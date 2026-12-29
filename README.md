# Melos

[中文文档](README_zh_cn.md) | [English Document](README.md) | [Python Branch (hifisampler / `main`)](https://github.com/openhachimi/hifisampler/tree/main)

A pure-Rust neural UTAU / OpenUtau singing synthesis engine (`melos` branch) built on [pc-nsf-hifigan](https://github.com/openvpi/vocoders), HN-SEP, and **Melos's own custom-trained lightweight neural models**, supporting **full-phrase continuous synthesis directly in the native OpenUtau client**. Runs across Windows, Linux, and macOS with NVIDIA, AMD, Intel GPU and CPU support.

**For Jinriki VOCALOID / OtoMAD use, please check out our [Hachimisampler](https://github.com/openhachimi/hachimisampler).**

---

## Why Melos?

Traditional UTAU / OpenUtau resamplers render every note one by one and then overlap-fade isolated `.wav` files. That makes phrase rendering slow and often leaves seam dips, phase hollowing, or a robotic "looped/organ-like" sound on long holds.

**Melos** rebuilds the full engine in native Rust and ships four compact self-trained neural models plus phrase-level acoustic upgrades in **`v0.6.0`** — working right inside the **native OpenUtau client (`CLASSIC` renderer) and classic UTAU**:

| Singing Experience | Traditional Single-Note Engines | Melos (`melos` + `melos-wavtool`) |
| :--- | :--- | :--- |
| **Note Transitions (Legato / VCV)** | Per-note renders faded together; prone to seam dips | **Full-phrase continuous synthesis** + smooth vowel transition (`coart_morph`) |
| **Long Holds (8–15s Sustains)** | Audible loop pumping or flat synthetic buzz | **Natural breath evolution** and steady volume on sustained notes |
| **Breathiness & Plosives (`Hb`/`Hv`)** | Slow 59 MB separator; vocoder smears `p/t/k` bursts | **Retrained `v0.6.2` quality-tier `melos-hnsep.onnx`** (`8.68 MB`, `>4×` faster than legacy VR) + 3-tier selector + crisp plosives |
| **Wide Pitch Shifts & `g` (Gender)** | High notes sound thin/chipmunky; low `g` slurs `s/sh` | **Fuller high notes, smoother pitch leaps & clear `s/sh`** |
| **Vocal Style, Growl & Dynamics** | Per-note flat flags; high tension clips easily | **Natural `Ht`/`Ho`/`Hr`/`HG` shaping + `Hd` dynamic expression** & smooth legato |
| **Render & Re-edit Speed** | Every 1-note edit re-runs the whole phrase | **1 run per phrase + local re-render cache** (unchanged = instant, 1-note edit = local patch) |

### Key Highlights (In Plain Terms)

1. **Four Compact Self-Trained AI Models (Apache-2.0 Source; Non-Commercial Pretrained Weights)**:
   Starting from `v0.4.0` and expanded in **`v0.6.0`**, Melos bundles **four lightweight ONNX models** trained on real singing corpora — **every model can be toggled off independently to return to classic DSP**:
   - **`melos-hnsep.onnx` (Default, 8.68 MB, Retrained Quality-Tier in `v0.6.2`) & Selectable Breath Separators**: Ships the newly retrained 3-way `melos-hnsep.onnx` by default (preserving crisp `p/t/k` plosives via `processing.transient_restore` with seamless chunked OLA for >12 s voicebank clips), scoring `16.90 dB` on clean real-stem additive GT (vs `AeroSep` `15.62 dB`, legacy `VR` `16.47 dB`), `99.14%` median voiced/dark-vowel retention & `99.58%` high-fricative capture across 14 unseen UTAU recordings, and `18.18 dB` on an 80-clip non-DDSP synthetic validation set (`+8.51 dB` over `v0.6.0`), while running slightly faster end-to-end than `AeroSep` on both CPU and DirectML. Also bundles lightweight **`fchnsep`** and balanced 48 kHz **`aerosep`** (`aerosep_48k.onnx`; plus Pure-Rust `.aspm` support) in the Non-Commercial AIO archive — switch via `model.hnsep_model` in `melos-server.yaml` with automatic cache isolation (and full-file content fingerprinting for `melos-hnsep.onnx` weight upgrades).
   - **`melos-sustain-coart.onnx`**: Adds natural subtle breath evolution during 8–15s holds with steady pitch and volume, replacing mechanical loop pumping.
   - **`melos-pitch-formant.onnx`**: Keeps wide pitch shifts fuller and protects crisp `s/sh/ch/t/f` consonants when shifting `g`.
   - **`melos-style-adapter.onnx`**: Shapes `Ht` (tension), `Ho` (openness), `Hr` (brightness), and `HG` (growl) with balanced loudness, plus **`Hd` dynamic expression** (louder/higher notes automatically gain presence while quiet phrases soften smoothly).
2. **Practical Singing & Editing Upgrades in `v0.6.0`**:
   - **Smoother Vowel Transitions (`processing.coart_morph`)**: Blends vowels naturally across note overlaps while leaving consonant attacks and `s/sh` sibilants sharp.
   - **Natural Wide Pitch Leaps (`processing.intra_vb_anchor`)**: References sibling pitch recordings inside multi-pitch voicebanks automatically to keep tone consistent across big jumps.
   - **Instant Re-render Cache & Local Patching (`processing.incremental_vocoder`)**: Reuses cached phrase audio so unchanged re-renders finish in `0 ms`, and editing 1–2 notes only recalculates the edited neighborhood.
3. **Fast Native Engine & Zero Conflict with `hifisampler` ([`rust/`](rust/))**:
   - No Python or PyTorch installation required. Hardware acceleration works out of the box (DirectML for AMD / Intel / NVIDIA GPUs on Windows, CoreML on macOS, CUDA / CPU on Linux), with automatic CPU acceleration tailored to your processor.
   - Every binary, config, cache, and port uses isolated `melos` naming so it sits safely beside `hifisampler`.
4. **`melos-wavtool` Also Works Standalone with Any Resampler**:
   - Even when mixing in other resamplers (`fresamp`, `moresampler`, `TIPS`, `straycat`, `hifisampler`, etc.), `melos-wavtool` stitches transitions quickly with fewer clicks, better overlap alignment, and zero project clutter.

> For architecture internals and detailed benchmarks, see [`rust/BENCHMARK_REPORT.md`](rust/BENCHMARK_REPORT.md).

---

## How to Use?

### Method 1: All-in-One (AIO) Package (Recommended — Windows / macOS / Linux)

No Rust toolchain, Python installation, or manual dependency/model setup required:

1. Download the Melos All-in-One archive for your platform from [Releases](https://github.com/openhachimi/hifisampler/releases) (under `v0.6.2-melos`):
   - **Windows x64**: `melos-v0.6.2-win64-dml.zip` (DirectML GPU + CPU ONNX Runtime for AMD / Intel / NVIDIA GPUs + pre-packaged ONNX models)
   - **macOS Apple Silicon (M-series)**: `melos-v0.6.2-macos-arm64-coreml.tar.gz` (arm64 CoreML / CPU ONNX Runtime + ONNX models)
   - **macOS Intel**: `melos-v0.6.2-macos-x64-coreml.tar.gz` (x86_64 CoreML / CPU ONNX Runtime + ONNX models)
   - **Linux x64 / ARM64**: `melos-v0.6.2-linux-x64-aio.tar.gz` / `melos-v0.6.2-linux-arm64-aio.tar.gz` (CPU ONNX Runtime + ONNX models; pure Apache-2.0 `*-bins-only.*` archives without weights/runtime libraries are also provided per platform)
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
   - Melos & Bundled Neural Models (included under `neural/` in `v0.6.2` AIO archives; degrades cleanly when omitted):
     - `neural/melos-hnsep.onnx` (default `v0.6.2` 8.68 MB quality-tier 3-way harmonic / breath / plosive-transient separator)
     - `neural/fchnsep_lynx1d_d256.onnx` (ultra-fast lightweight 2-way breath separator, bundled with author permission; enable via `model.hnsep_model: "fchnsep"`)
     - `neural/aerosep_48k.onnx` (balanced 48 kHz 2-way breath separator, bundled in Non-Commercial AIO; enable via `model.hnsep_model: "aerosep"`, or drop in Pure-Rust `.aspm` weights from [KCKT0112/AeroSep Releases](https://github.com/KCKT0112/AeroSep/releases))
     - `neural/melos-sustain-coart.onnx`
     - `neural/melos-pitch-formant.onnx`
     - `neural/melos-style-adapter.onnx`
3. Copy `melos-server.default.yaml` to `melos-server.yaml` (`model_type: "onnx"`), register the server once, and place the client binaries in OpenUtau (`~/.local/share/OpenUtau/Resamplers/` and `Wavtools/` on Linux / macOS alongside [`rust/melos.yaml`](rust/melos.yaml)):
   ```powershell
   .\melos-server.exe --register-only
   ```

#### Reusing the clients in another engine

The `melos` and `melos-wavtool` clients can be built under another name for an engine that provides its own server. Set these variables at build time; when unset, the result is regular Melos:

| Variable | Default | Used for |
| :--- | :--- | :--- |
| `MELOS_BRAND_ID` | `melos` | Executable, server, config, beacon, sidecar and environment variable names |
| `MELOS_BRAND_NAME` | `Melos` | Messages |
| `MELOS_BRAND_PORT` | `8574` | Default server port |
| `MELOS_BRAND_WAVTOOL_NAME` | `<id>-wavtool` | Wavtool executable name, e.g. `mytool` for `mytool.exe` |

```bash
MELOS_BRAND_ID=myengine MELOS_BRAND_NAME=MyEngine MELOS_BRAND_PORT=8600 cargo build --release -p hifi_client
```

Cargo still names the outputs `melos` and `melos-wavtool`; rename them to `myengine` and `myengine-wavtool` (or your `MELOS_BRAND_WAVTOOL_NAME`). Set these variables only for `-p hifi_client` builds: `melos-server` always identifies itself as Melos, and building it or the whole workspace with them can make its cursor directory differ. See [`brand.rs`](rust/crates/hifi_core/src/brand.rs) for the full list of names.

---

## Hardware Acceleration & `melos-server.yaml` Options

| Setting | Default | Description |
| :--- | :--- | :--- |
| `model.hnsep_model` | `"melos"` | Breath/harmonic separator preset: `"melos"` (default `v0.6.2` quality-tier 3-way with plosive restore, long-clip chunked OLA, and full-file weight-fingerprint cache isolation), `"fchnsep"` (ultra-fast lightweight 2-way, ~10× faster than `melos`/`aerosep` on CPU), `"aerosep"` (balanced 48 kHz 2-way, auto-loads `.onnx` or `.aspm` from `neural/`), `"vr"` (legacy 59 MB model), `"off"` (disabled), or `"custom"` (uses `hnsep_model_path`). Disk and feature caches are automatically isolated per model |
| `performance.device` | `"auto"` | Hardware device preference: `"auto"` (uses GPU acceleration automatically when available, falling back to CPU), `"dml"`, `"cuda"`, `"coreml"`, or `"cpu"` |
| `performance.hnsep_device` | `"auto"` | Optional override for breath/voice separator (`"auto"` follows `device`; set `"cpu"` on older integrated GPUs) |
| `performance.neural_device` | `"auto"` | Optional device override for Melos neural Mel models (`"auto"` follows `device`; set `"cpu"` if GPU memory is tight) |
| `performance.max_workers` | `2` | Parallel worker threads (`2`–`4` recommended) |
| `performance.idle_timeout` | `0` | Auto-shutdown timer in seconds (`0` = stay running; auto-started servers default to `600`s idle timeout) |
| `processing.wave_norm` | `true` | Balances note loudness automatically when using the `P` flag |
| `processing.auto_vocal_fry` | `true` | Adds subtle vocal fry on deep pitch scoops (steps aside when `HG` growl is active) |
| `processing.loop_mode` | `true` | Classic sustain loop fallback (automatically superseded by AI sustain when `neural_sustain_coart` is on, unless `He` flag is set on a note) |
| `processing.neural_sustain_coart` | `true` | Enables AI natural breathing sustain & smooth transitions (`false` = classic loop/stretch) |
| `processing.neural_pitch_formant` | `true` | Enables consonant-safe `g` voice shaping & pitch cleanup (`false` = classic linear `g` shift) |
| `processing.neural_style_adapter` | `true` | Enables AI vocal style (`Ht`/`Ho`/`Hr`) & growl (`HG`) shaping (`false` = classic DSP tension/growl) |
| `processing.coart_morph` | `true` | Smooths vowel transitions across note overlaps while protecting consonant attacks & `s/sh` |
| `processing.intra_vb_anchor` | `true` | References sibling pitch samples in multi-pitch voicebanks for consistent tone across big pitch jumps |
| `processing.incremental_vocoder` | `true` | Reuses cached phrase audio (instant on unchanged re-render, local patch on 1-note edits) |
| `processing.transient_restore` | `true` | Preserves crisp `p/t/k` plosive consonant bursts with `melos-hnsep.onnx` |
| `processing.peak_limit` | `1.0` | Maximum output waveform peak ceiling (`0.0`–`1.0`) |

### Switching Breath-Separation Models & Legacy Parameters

#### 1. How to Switch Breath-Separation Models (All 3 Tiers Ready)

The `v0.6.2` All-in-One package bundles **`fchnsep`**, **`aerosep`**, and the newly retrained quality-tier **`melos`** (`8.68 MB`) out of the box. To switch models:

1. Open `melos-server.yaml` in your Melos folder (if it does not exist yet, run `melos-start.bat` / `melos-start.sh` once, or copy `melos-server.default.yaml` to `melos-server.yaml`).
2. Change `hnsep_model` under `model:` (no manual file paths needed):
   ```yaml
   model:
     hnsep_model: "melos" # Options: "melos" (default/quality) | "aerosep" (balanced) | "fchnsep" (lightweight) | "vr" | "off" | "custom"
   ```
3. Save and restart `melos-server`. Disk separation caches and feature caches are automatically isolated per model and weight fingerprint, so **you do not need to delete old caches when switching or upgrading**.

> **Other presets**: `"vr"` loads a user-supplied legacy `hnsep/vr/model.onnx`; `"off"` disables separation; `"custom"` loads a custom `.onnx` or `.aspm` file from `model.hnsep_model_path` (older configs setting only `hnsep_model_path` remain fully compatible).

**Three-Tier Breath-Separation Comparison (Same-Harness Independent Verification):**

| Tier | Config Value | Bundled Weights | Role & Characteristics | Clean Real-Stem Additive / Non-DDSP Synth(80) H-SDR | 6.56 s E2E Latency (CPU 4T / DirectML) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Lightweight / Fast** | `"fchnsep"` | `neural/fchnsep_lynx1d_d256.onnx` (by [yjzxkxdn](https://github.com/yjzxkxdn)) | Fastest option with crisp breath and fricative separation; slightly softer on deep male bass notes, no 3rd plosive track | `14.52 dB` / `15.02 dB` | `109 ms` / `98 ms` |
| **Balanced** | `"aerosep"` | `neural/aerosep_48k.onnx` (from [KCKT0112/AeroSep](https://github.com/KCKT0112/AeroSep); also supports `.aspm`) | Balanced 48 kHz model with steady accuracy across deep bass, high notes, and quiet passages (includes 44.1↔48 kHz resampling) | `15.62 dB` / `15.55–15.65 dB` | `1.28 s` / `0.53 s` |
| **Highest Quality (Default)** | `"melos"` | `neural/melos-hnsep.onnx` (`v0.6.2` retrained, `8.68 MB`) | Retrained 3-way model (with `p/t/k` plosive restore via `transient_restore` and seamless >12 s chunked OLA); `99.14%` median voiced/dark-vowel retention & `99.58%` high-fricative capture across 14 unseen UTAU recordings, `20.6–21.2 dB` on `50–95 Hz` deep bass & vocal fry | **`16.90 dB` / `18.18 dB`** (legacy `VR`: `16.47 / 16.22 dB`; `v0.6.0`: `9.67 dB`) | **`1.15 s` / `0.49–0.52 s`** (`2.0×` faster than `v0.6.0` on `0.51 s` notes) |

> Note: The 80-clip non-DDSP synthetic validation set (Praat-F0 + cepstral-envelope harmonic synthesis) is used for checkpoint selection during training; clean real-stem additive GT and 14 unseen real UTAU recordings are reported alongside it as independent real-recording verification.

#### 2. Prefer the Classic Sound? Switching Back to Legacy Parameters

If you prefer the classic `hifisampler` or `Melos v0.2` behavior for any specific effect, you don't need to downgrade — toggle the matching option to `false` under `processing:` in `melos-server.yaml` and restart `melos-server`:

| Classic Behavior You Want | Setting in `melos-server.yaml` | What Happens |
| :--- | :--- | :--- |
| **Classic linear `g` gender shift** | `neural_pitch_formant: false` | Reverts to classic linear `g` formant shifting (identical to `hifisampler`) |
| **Classic `Ht` / `Ho` / `Hr` / `HG`** | `neural_style_adapter: false` | Reverts to classic physical DSP tension, Klatt resonators, and square-LFO growl *(note: `Hd` relies on `StyleAdapter` and is disabled when off)* |
| **Classic sustain loop** | `neural_sustain_coart: false` | Reverts to classic `loop_mode` looping (or keep enabled and add `He` flag per note) |
| **Disable `v0.6` acoustic extras** | `coart_morph: false`<br>`intra_vb_anchor: false`<br>`transient_restore: false` | Disables vowel transition morphing, cross-pitch tone anchoring, and plosive restoration |
| **Classic single-note rendering** | Set OpenUtau Wavtool to `convergence` / `simple` | `melos` automatically falls back to standard per-note synthesis |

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
- **Hd:** Dynamic expression (automatically adds presence and brightness on louder/higher phrases and softens on quiet passages, reducing manual curve drawing).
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

1. **Melos Engine Source Code & Standalone Binaries — [Apache License 2.0](LICENSE) (Pretrained Weights Non-Commercial Only)**
   - All original source code under this repository (including the `rust/` workspace and `melos_neural/` training/export scripts) and weight-free `*-bins-only.*` archives are licensed under **Apache-2.0**.
   - While the model architectures and training scripts for Melos's four self-trained ONNX models (`neural/melos-hnsep.onnx`, `neural/melos-sustain-coart.onnx`, `neural/melos-pitch-formant.onnx`, `neural/melos-style-adapter.onnx`) are open-source, **the pretrained weight files themselves were trained on public research singing corpora (including GTSinger and OpenCPOP) and are therefore restricted to Non-Commercial use only**.
   - Optional legacy HN-SEP conversion scripts under `hnsep/` (`nets.py`, `layers.py`, `convert_hnsep_to_onnx.py`) originate from [`tsurumeso/vocal-remover`](https://github.com/tsurumeso/vocal-remover) and [`yxlllc/vocal-remover`](https://github.com/yxlllc/vocal-remover) under the **[MIT License](hnsep/LICENSE)** (`Copyright (c) 2019 tsurumeso`). Starting in `v0.6.0`, Melos AIO packages bundle `neural/melos-hnsep.onnx` instead of legacy `hnsep/vr/model.onnx`.
2. **`pc-nsf-hifigan` Vocoder Weights — [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)**
   - Provided by the [OpenVPI Team](https://github.com/openvpi/vocoders) (DiffSinger Community Vocoder Project; AIO bundles the original official OpenVPI ONNX weights).
   - Any redistribution containing these weights **must**:
     1. Never be sold or distributed for any fee (`NonCommercial`);
     2. Include a copy of or link to the CC BY-NC-SA 4.0 license and share derivatives under the same terms (`ShareAlike`);
     3. Preserve `pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/NOTICE.txt`, `NOTICE.zh-CN.txt`, and `STATEMENTS.txt` intact with the complete voice-contributor and dataset acknowledgement list;
     4. Document any modifications if weights are ever altered (the AIO ships the original OpenVPI weights with no parameter changes).
   - AeroSep 48 kHz inference adapter code under `rust/crates/hifi_onnx/src/aerosep/` is adapted from [`KCKT0112/AeroSep`](https://github.com/KCKT0112/AeroSep) under the **[MIT License](hnsep/LICENSE.aerosep)** (`Copyright (c) 2026 AeroSep Contributors`).
   - `neural/fchnsep_lynx1d_d256.onnx` lightweight breath separator by [yjzxkxdn](https://github.com/yjzxkxdn), bundled in `v0.6.1+` AIO releases with author permission under the **[MIT License](hnsep/LICENSE.fchnsep)**.
3. **Bundled & Optional Third-Party Breath Separator Weights**
   - **`AeroSep 48 kHz` Weights (`neural/aerosep_48k.onnx`, bundled in Non-Commercial AIO)**: From [`KCKT0112/AeroSep`](https://github.com/KCKT0112/AeroSep), subject to the **Non-Commercial research terms of the GTSinger corpus**. Pure Apache-2.0 `*-bins-only.*` archives contain no third-party weights.
   - **Legacy `hnsep` Weights (Not Bundled in AIO)**: Users who manually supply legacy `hnsep/vr/model.onnx` from [`yxlllc/vocal-remover` Release `hnsep_240512`](https://github.com/yxlllc/vocal-remover/releases/tag/hnsep_240512) remain responsible for complying with upstream non-commercial/redistribution constraints.

---

## Acknowledgments

- [yjzxkxdn](https://github.com/yjzxkxdn) — lightweight ultra-fast breath separator (`fchnsep_lynx1d_d256.onnx`) & project contributions
- [KCKT0112/AeroSep](https://github.com/KCKT0112/AeroSep) — balanced 48 kHz breath separator (`AeroSep`) & inference reference
- [openvpi](https://github.com/openvpi) for pc-nsf-hifigan
- [yxlllc](https://github.com/yxlllc) & [tsurumeso](https://github.com/tsurumeso) for vocal-remover / HN-SEP
- [MinaminoTenki](https://github.com/Lanhuace-Wan)
- [Linkzerosss](https://github.com/Linkzerosss)
- [MUTED64](https://github.com/MUTED64)
- [mili-tan](https://github.com/mili-tan)
