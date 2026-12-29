# Melos

[中文文档](README_zh_cn.md) | [English Document](README.md) | [Python 分支（hifisampler / `main`）](https://github.com/openhachimi/hifisampler/blob/main/README_zh_cn.md)

基于 [pc-nsf-hifigan](https://github.com/openvpi/vocoders)、HN-SEP 与 **Melos 自训练轻量化神经模型**构建的纯 Rust UTAU / OpenUtau 歌声合成引擎（`melos` 分支），支持在原生 OpenUtau 客户端实现**整句连续合成**，跨平台支持 Windows、Linux 与 macOS，兼容 NVIDIA、AMD、Intel 显卡及纯 CPU 运行。

**如果您用于人力 VOCALOID（音MAD），推荐使用我们的 [Hachimisampler](https://github.com/openhachimi/hachimisampler)。**

---

## 为什么选择 Melos？

传统 UTAU / OpenUtau 重采样器只能**一个音符接一个音符分开合成，再由拼接器在波形上强行淡入淡出**，不仅速度慢，字与字交界处也容易发虚、发凹或出现“双影声”。

**Melos** 用纯 Rust 重写了整套引擎，并在 **`v0.6.0`** 内置四项自训练轻量神经模型与多项整句声学/速度优化，直接在**原生 OpenUtau 客户端（`CLASSIC` 渲染器）与传统 UTAU** 上即可使用：

| 使用体验 | 传统单音引擎 | Melos（`melos` + `melos-wavtool`） |
| :--- | :--- | :--- |
| **连音过渡（VCV/CVVC）** | 单音各自生成再硬拼，交界容易音量凹陷 | **整句连续合成** + 字间元音平滑过渡（`coart_morph`） |
| **长音表现（8–15 秒拖音）** | 机械循环有“抽吸感”，或平直像电子风琴 | **AI 自动补全自然呼吸感**，音量平稳不发死 |
| **气声分离与爆破音（`Hb`/`Hv`）** | 59 MB 旧分离模型偏慢；声码器易糊 `p/t/k` 爆发音 | **`v0.6.2` 全新重训质量型 `melos-hnsep.onnx`**（`8.68 MB`，比旧 VR 快 4 倍以上）+ 三级模型可选 + 保住爆破音清晰度 |
| **大跨度升调与 `g`（性别）** | 升调尖刺像花栗鼠，`g` 调低容易糊齿音 | **高音更圆润、大跳变调更贴近原声库、改声线不糊齿音** |
| **唱法、怒音与动态起伏** | 逐音固定参数；高张力容易爆音 | **自然 `Ht`/`Ho`/`Hr`/`HG` 唱腔控制 + `Hd` 动态强弱联动**与连音平滑 |
| **渲染与改音速度** | 改一个音也要整句从头重算 | **整句一次合成 + 局部重算缓存**（没改直接秒出，改单音只重算附近） |

### 核心特点（一看就懂）

1. **四个自训练轻量化 AI 模型（源码 Apache-2.0，整合包内权重限非商用）**：
   从 `v0.4.0` 起步并在 **`v0.6.0`** 扩充至 **4 个自训练轻量化 ONNX 模型**（基于真人歌声语料训练，随整合包内置，**全部可以按需单独开关或切回旧版经典算法**）：
   - **`melos-hnsep.onnx`（默认，8.68 MB，`v0.6.2` 全新重训质量型）与可选气声分离模型**：默认内置三路质量型分离模型（兼顾 `p / t / k` 开头爆破音保护 `processing.transient_restore` 与 12 秒以上长句自动分段无缝拼接），在干净真实干声加性测试上达 `16.90 dB`（高于 `AeroSep` `15.62 dB` 与旧 `VR` `16.47 dB`）、14 条未见真实 UTAU 录音浊音/暗元音保留中位 `99.14%`、高音清擦音捕获 `99.58%`（在 80 条非 DDSP 独立合成验证集上为 `18.18 dB`，较 `v0.6.0` `+8.51 dB`），同时 CPU 与 DirectML 端到端耗时还略快于 `AeroSep`；整合包内一并内置轻量极速的 **`fchnsep`** 与 48 kHz 均衡模型 **`aerosep`**（`aerosep_48k.onnx`，亦兼容手动放入纯 Rust `.aspm` 权重），可在 `melos-server.yaml` 中通过 `model.hnsep_model` 一键切换，且 `melos-hnsep.onnx` 升级权重后磁盘缓存会自动按全文件内容指纹隔离更新。
   - **`melos-sustain-coart.onnx`**：为 8～15 秒长音补全自然气息起伏，音准稳、音量稳，告别老式机械循环的抽吸感。
   - **`melos-pitch-formant.onnx`**：大跨度变调和调整 `g` 声线时让高音更圆润自然，同时保住 `s / sh / ch / t / f` 齿音不发糊。
   - **`melos-style-adapter.onnx`**：按真人发声规律调节 `Ht`（力度张力）、`Ho`（开口度）、`Hr`（明亮度）与 `HG`（怒音），并支持 **`Hd` 动态强弱表情**（声音越大音越高越有力，轻声自动柔和）与连音平滑过渡。
2. **`v0.6.0` 实用听感与改音提速优化**：
   - **字间连唱更顺滑（`processing.coart_morph`）**：两个字连在一起唱时自动平滑元音过渡，消除交界处发空发断，同时避开字头辅音和齿音，不磨糊咬字。
   - **大跨度变调更贴合原声库（`processing.intra_vb_anchor`）**：遇到多音阶声库时自动参考同一声库不同音高的录音音色，减少大跳音程突然变尖或发闷的断层感。
   - **局部改音加速与缓存秒回（`processing.incremental_vocoder`）**：自动记住上次渲染结果，没改内容再次渲染直接 `0 秒` 秒出；一整句里只改一两个音符时，只重新计算改动附近，没动的部分直接复用。
3. **纯原生高速引擎、与旧版共存不冲突（[`rust/`](rust/)）**：
   - 无需安装 Python 或 PyTorch，下载解压就能用；自带显卡加速（支持 Windows 独显/核显、macOS CoreML、Linux CUDA 及纯 CPU 自动兼容），底层计算自动适配电脑处理器提速。
   - 所有程序、配置与缓存文件均使用 `melos` 专属命名，与旧版 `hifisampler` 同机共存互不干扰。
4. **`melos-wavtool` 也能单独配合任何引擎使用**：
   - 就算轨道里用的是其他重采样器，也可以单独选用 `melos-wavtool` 来负责拼接——启动极快、不额外拖慢渲染，还能自动消咔嗒声、对齐交界过渡，让衔接更干净饱满。

> 想了解底层技术细节与基准测试数据，请参阅 [`rust/BENCHMARK_REPORT.md`](rust/BENCHMARK_REPORT.md)。

---

## 如何使用？

### 方式一：使用 All-in-One 一键整合包（Windows / macOS / Linux 推荐，开箱即用）

无需安装 Rust、Python 或手动配置任何环境与模型依赖：

1. 前往 [Releases](https://github.com/openhachimi/hifisampler/releases) 下载对应系统的 Melos All-in-One 一键整合包（Release 标题 `v0.6.2-melos`）：
   - **Windows x64**：`melos-v0.6.2-win64-dml.zip`（内置 DirectML 加速与完整 ONNX 模型，支持 AMD / Intel / NVIDIA 独显、核显及纯 CPU）
   - **macOS（Apple Silicon M 系列）**：`melos-v0.6.2-macos-arm64-coreml.tar.gz`（内置 arm64 CoreML / CPU ONNX Runtime 与完整 ONNX 模型）
   - **macOS（Intel）**：`melos-v0.6.2-macos-x64-coreml.tar.gz`（内置 x86_64 CoreML / CPU ONNX Runtime 与完整 ONNX 模型）
   - **Linux x64 / ARM64**：`melos-v0.6.2-linux-x64-aio.tar.gz` / `melos-v0.6.2-linux-arm64-aio.tar.gz`（内置 ONNX Runtime 与完整 ONNX 模型；若需只含 Apache-2.0 纯程序的压缩包，也可按平台选择 `*-bins-only.*`）
   - **版本号约定（与 `main` 分支区分）**：为避免与同仓库的 `hifisampler`（`main` 分支，采用奇数次版本号 `0.1.0` / `0.3.0` / `0.5.0`……）混淆，**Melos（`melos` 分支）从 `0.2.0` 起步并采用偶数次版本号**（`0.2.0`、`0.4.0`、`0.6.0`……）。同时 Melos 默认使用独立端口 `8574` 与独立信标 `~/.melos/server.json`，可与旧版同机共存互不干扰。
2. **首次使用时初始化注册并预热服务**：
   - **Windows**：双击运行一次目录中的 `melos-start.bat`（会自动生成 `melos-server.yaml`、注册 `~/.melos/server.json` 并启动后台推理服务）。
   - **macOS / Linux**：解压后先清理一次 macOS 下载隔离属性（仅 macOS 需要：`xattr -cr ./melos`），然后运行 `bash ./melos/melos-start.sh --register-only`（或直接 `bash ./melos/melos-start.sh` 前台启动观察日志）。
   - 注册完成后，日常在 OpenUtau 中**无需手动提前运行启动脚本**——每次渲染时 `melos` / `melos.exe` 检测到服务端未运行，都会自动在后台按需拉起 `melos-server` 并在就绪后完成渲染。
3. **接入原生 OpenUtau 客户端（保持默认的 `CLASSIC` 渲染器）**：
   - **整句连续 Mel 合成（推荐）**：
     1. 将整合包中的 `melos.exe`（macOS / Linux 为 `melos`）与 `melos.yaml` 复制到 OpenUtau 的 `Resamplers` 文件夹（macOS / Linux 默认位于 `~/.local/share/OpenUtau/Resamplers/` 或 `~/Library/Application Support/OpenUtau/Resamplers/`）；
     2. 将 `melos-wavtool.exe`（macOS / Linux 为 `melos-wavtool`）复制到 OpenUtau 的 `Wavtools` 文件夹（注：`melos` 内置双角色自动识别，复制一份 `melos` / `melos.exe` 放入 `Wavtools` 文件夹同样可用）；
     3. 在 OpenUtau 轨道头将 **重采样器（Resampler）** 设为 `melos.exe`（/ `melos`），将 **拼接器（Wavtool）** 设为 `melos-wavtool.exe`（/ `melos-wavtool`）。
   - **独立通用 Wavtool 用法（无需启动服务端或下载模型）**：即使只使用 `fresamp`、`moresampler`、`TIPS`、`doppeltler`、`hifisampler`、`straycat`、`worldline` 等其他重采样器，也可以单独从 `*-bins-only.*` 或整合包中仅复制 `melos-wavtool.exe`（/ `melos-wavtool`）到 OpenUtau `Wavtools` 文件夹直接使用；同一轨道内混用 `melos` 与第三方采样器时也能自动平滑衔接。
   - **单音兼容用法（可选）**：若需搭配 OpenUtau 内置 `convergence` / `simple` 拼接器，仅将 `melos.exe`（/ `melos`）与 `melos.yaml` 放入 `Resamplers` 文件夹即可，`melos` 会自动回退为标准单音合成。
4. 在钢琴卷帘左下角点击 **`⚙`（表情设置） ->「添加渲染器建议的所有表情」->「应用」**，即可使用全部表情参数。

---

## 独立通用拼接器：`melos-wavtool`

`melos-wavtool` 也可以单独搭配任意 UTAU / OpenUtau 重采样器使用：

- **秒开即用、不留垃圾文件**：搭配其他采样器使用时无需启动后台服务，也不会在工程目录留下额外临时文件。
- **支持同轨混用多引擎**：同一条轨道里可以一边用 `melos`、一边用其他传统采样器，衔接会自动对齐过渡。
- **衔接更稳更干净**：在音符交界处自动对齐波形、平滑音量起伏并防止超限破音和硬切咔嗒声，同时支持导出 `16-bit`、`24-bit` 或 `32-bit Float` 音频。

<details>
<summary>高级用户可选环境变量（默认已配好，一般无需修改）</summary>

| 环境变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `MELOS_WAVTOOL_PHASE` | `1` | 交界处自动相位对齐（`1` 开启 / `0` 关闭） |
| `MELOS_WAVTOOL_XFD` | `adaptive` | 交叉淡化模式：`adaptive`（自动匹配）、`linear` 或 `equal_power` |
| `MELOS_WAVTOOL_SOFTCLIP` | `1` | 防破音平滑限幅开关（`1` 开启 / `0` 关闭） |
| `MELOS_WAVTOOL_DECLICK` | `1` | 边界自动消咔嗒声开关（`1` 开启 / `0` 关闭） |
| `MELOS_WAVTOOL_FORMAT` | `pcm16` | 独立导出格式：`pcm16`、`pcm24` 或 `float32` |
| `MELOS_WAVTOOL_DITHER` | `none` | 量化抖动：`none` 或 `tpdf` |
| `MELOS_WAVTOOL_STANDALONE` | `0` | 设为 `1` 可强制始终独立运行、不连接服务端 |

</details>

---

### 方式二：从源码编译（Windows / Linux / macOS）

1. 确保已安装 Rust 工具链（`rustup`，`edition = 2021`），编译发布版二进制：
   ```bash
   cd rust
   cargo build --release --bins
   ```
   编译产物位于 `rust/target/release/`：
   - `melos-server`（/ `melos-server.exe`）：HTTP + ONNX 声学推理服务端
   - `melos`（/ `melos.exe`）：整句特征准备与双角色自识别重采样客户端
   - `melos-wavtool`（/ `melos-wavtool.exe`）：整句连续 Mel + F0 拼接与独立通用 Wavtool 工具
   - `hifi_bench`（/ `hifi_bench.exe`）：延迟、吞吐、声学等价性与整句连续性基准套件
2. 在引擎根目录放置 ONNX Runtime 动态库（Windows 下为支持 DirectML 的 `onnxruntime.dll`，或通过 `ORT_DYLIB_PATH` 指定）以及模型权重：
   - 声码器模型：`pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/model.onnx`（上游获取：[openvpi/vocoders Releases](https://github.com/openvpi/vocoders/releases)）
   - Melos 自研与内置神经模型（均已随 `v0.6.2` AIO Release 的 `neural/` 目录内置，缺失时服务端会自动回退到基础路径）：
     - `neural/melos-hnsep.onnx`（默认 `v0.6.2` 8.68 MB 质量型三路谐波 / 气声 / 爆破音分离模型）
     - `neural/fchnsep_lynx1d_d256.onnx`（轻量极速双路气声分离模型，经作者许可内置，设 `model.hnsep_model: "fchnsep"` 启用）
     - `neural/aerosep_48k.onnx`（48 kHz 均衡双路气声分离模型，随非商用 AIO 内置，设 `model.hnsep_model: "aerosep"` 启用；亦可自行放入 [KCKT0112/AeroSep Releases](https://github.com/KCKT0112/AeroSep/releases) 的纯 Rust `.aspm` 权重）
     - `neural/melos-sustain-coart.onnx`
     - `neural/melos-pitch-formant.onnx`
     - `neural/melos-style-adapter.onnx`
3. 复制 `melos-server.default.yaml` 为 `melos-server.yaml` 并确认 `model_type: "onnx"` 与模型路径正确后，运行一次服务端注册并接入 OpenUtau（Linux / macOS 将 `melos` 与 [`rust/melos.yaml`](rust/melos.yaml) 放入 `~/.local/share/OpenUtau/Resamplers/`，`melos-wavtool` 放入 `~/.local/share/OpenUtau/Wavtools/`）：
   ```powershell
   .\melos-server.exe --register-only
   ```

#### 在其他引擎中复用客户端

自带服务端的引擎可以用其他名称编译 `melos` 与 `melos-wavtool` 客户端。在编译时设置以下环境变量即可；不设置时得到的就是普通的 Melos：

| 变量 | 默认值 | 用途 |
| :--- | :--- | :--- |
| `MELOS_BRAND_ID` | `melos` | 可执行文件、服务端、配置、信标、sidecar 与环境变量的名称 |
| `MELOS_BRAND_NAME` | `Melos` | 提示信息中的名称 |
| `MELOS_BRAND_PORT` | `8574` | 服务端默认端口 |
| `MELOS_BRAND_WAVTOOL_NAME` | `<id>-wavtool` | wavtool 可执行文件名，例如 `mytool.exe` 填 `mytool` |

```bash
MELOS_BRAND_ID=myengine MELOS_BRAND_NAME=MyEngine MELOS_BRAND_PORT=8600 cargo build --release -p hifi_client
```

Cargo 输出的文件名仍为 `melos` 与 `melos-wavtool`，请自行重命名为 `myengine` 与 `myengine-wavtool`（或所设的 `MELOS_BRAND_WAVTOOL_NAME`）。这些变量仅支持 `-p hifi_client` 构建：`melos-server` 始终以 Melos 标识自身，若带着这些变量构建它或整个 workspace，其 cursor 目录可能不一致。完整的名称列表见 [`brand.rs`](rust/crates/hifi_core/src/brand.rs)。

---

## 硬件加速与常用 `melos-server.yaml` 配置

| 选项 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `model.hnsep_model` | `"melos"` | 气声分离模型切换：`"melos"`（默认 `v0.6.2` 质量型三路模型，含爆破音保护、长句无缝分段与全文件指纹缓存隔离）、`"fchnsep"`（轻量极速，CPU 端到端比 `melos`/`aerosep` 快约 10×）、`"aerosep"`（48 kHz 均衡模型，自动识别 `neural/` 下的 `.onnx` 或 `.aspm`）、`"vr"`（旧版 59 MB 模型）、`"off"`（关闭）或 `"custom"`（使用 `hnsep_model_path` 自定义路径）。切换模型时磁盘缓存与特征缓存会自动隔离，无需手动清理 |
| `performance.device` | `"auto"` | 运算设备：`"auto"`（自动优先显卡加速，不可用时切回 CPU）、`"dml"`、`"cuda"`、`"coreml"` 或 `"cpu"` |
| `performance.hnsep_device` | `"auto"` | 气声分离模型运行设备（默认跟随主设备，老电脑核显可改为 `"cpu"`） |
| `performance.neural_device` | `"auto"` | Melos 神经声学模型运行设备（默认跟随主设备，显存紧张可改为 `"cpu"`） |
| `performance.max_workers` | `2` | 并行工作线程数（推荐 `2`–`4`） |
| `performance.idle_timeout` | `0` | 空闲自动退出时间（秒，`0` 为常驻；自动拉起模式默认空闲 10 分钟后自动释放内存与显存） |
| `processing.wave_norm` | `true` | 开启自动音量平衡，配合 `P` 参数防止不同音符忽大忽小 |
| `processing.auto_vocal_fry` | `true` | 深音高下潜时自动加入自然声门气泡音（开启 `HG` 怒音时自动避让） |
| `processing.loop_mode` | `true` | 经典长音循环开关（开启 `neural_sustain_coart` 时优先使用更自然的 AI 长音；需某音单独用老式循环可加 `He` 参数） |
| `processing.neural_sustain_coart` | `true` | 开启 AI 长音呼吸感与连音过渡优化（设为 `false` 切回老式循环/拉伸） |
| `processing.neural_pitch_formant` | `true` | 开启新版 `g` 声线调整与护齿音（设为 `false` 切回传统线性 `g` 变调） |
| `processing.neural_style_adapter` | `true` | 开启新版唱法（`Ht`/`Ho`/`Hr`）与怒音（`HG`）控制（设为 `false` 切回旧版经典物理算法） |
| `processing.coart_morph` | `true` | 开启字与字交界处元音平滑过渡（自动保护字头辅音与齿音） |
| `processing.intra_vb_anchor` | `true` | 多音阶声库跨音高变调时自动参考原声库音色，减少断层感 |
| `processing.incremental_vocoder` | `true` | 开启整句缓存与局部重算，没改内容秒出、改单个音符只算改动附近 |
| `processing.transient_restore` | `true` | 配合新版 `melos-hnsep.onnx` 保住 `p/t/k` 开头爆破音的清晰度 |
| `processing.peak_limit` | `1.0` | 防爆音最大电平上限（`0.0`–`1.0`） |

### 切换气声分离模型与新旧版参数

#### 1. 切换气声分离模型（三级模型全部就绪）

`v0.6.2` 整合包已默认内置 **`fchnsep`、`aerosep`、`melos`（`v0.6.2` 质量型新版权重）** 三个气声分离模型，按以下三步即可按需切换：

1. 打开 Melos 目录下的 `melos-server.yaml`（如果还没有该文件，先运行一次 `melos-start.bat` / `melos-start.sh`，或复制 `melos-server.default.yaml` 并改名为 `melos-server.yaml`）。
2. 在 `model:` 下修改 `hnsep_model` 字段（无需手写文件路径）：
   ```yaml
   model:
     hnsep_model: "melos" # 可选: "melos" (默认/最高质量) | "aerosep" (均衡) | "fchnsep" (轻量极速) | "vr" | "off" | "custom"
   ```
3. 保存后重启 `melos-server` 即可生效。各模型（以及升级后的 `melos-hnsep.onnx` 新权重）的磁盘分离缓存与特征缓存都会自动隔离，**切换或升级后无需手动删缓存**。

> **其他预设说明**：`"vr"` 可加载手动放入的旧版 `hnsep/vr/model.onnx`；`"off"` 关闭气声分离；`"custom"` 加载 `model.hnsep_model_path` 指定的自定义 `.onnx` 或 `.aspm` 文件（旧配置文件仅填写 `hnsep_model_path` 仍完全兼容）。

**气声分离模型三级对照（同口径量化复测结果）：**

| 分级定位 | 配置值 | 内置权重 | 特点说明 | 干净真实干声加性 H-SDR / 非 DDSP 合成(80) H-SDR | 6.56 s 端到端耗时（CPU 4T / DirectML） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **轻量极速** | `"fchnsep"` | `neural/fchnsep_lynx1d_d256.onnx`（作者：[yjzxkxdn](https://github.com/yjzxkxdn)） | 速度最快，擦音与气声分离干脆；极低男声段略弱，不含第 3 路爆破音轨 | `14.52 dB` / `15.02 dB` | `109 ms` / `98 ms` |
| **均衡模型** | `"aerosep"` | `neural/aerosep_48k.onnx`（来源：[KCKT0112/AeroSep](https://github.com/KCKT0112/AeroSep)，亦支持 `.aspm`） | 48 kHz 均衡模型，在低男声、高音及极轻音量下均有稳定精度（需经 44.1↔48 kHz 重采样） | `15.62 dB` / `15.55–15.65 dB` | `1.28 s` / `0.53 s` |
| **最高质量（默认）** | `"melos"` | `neural/melos-hnsep.onnx`（`v0.6.2` 重训，`8.68 MB`） | 全新重训三路模型（含 `p/t/k` 爆破音保护 `transient_restore` 与 >12s 自动分段无缝拼接）；14 条未见真实 UTAU 录音浊音/暗元音保留中位 `99.14%`、高音清擦音捕获 `99.58%`，`50–95 Hz` 极低男声与气泡音 `20.6–21.2 dB` | **`16.90 dB` / `18.18 dB`**（旧 `VR` 为 `16.47 / 16.22 dB`，旧 `v0.6.0` 为 `9.67 dB`） | **`1.15 s` / `0.49–0.52 s`**（短音 `0.51 s` 比 `v0.6.0` 快 `2.0×`） |

> 注：80 条非 DDSP 独立合成验证集（Praat-F0 + 倒谱包络谐波合成）在训练期用于模型选优参考，上表一并给出独立干净真实干声加性测试与 14 条未见 UTAU 真实录音复测结果作为跨源实测依据。

#### 2. 更喜欢旧版效果？按需切回经典参数

如果您更习惯旧版 `hifisampler` 或 `Melos v0.2` 的经典听感，无需降级版本——在 `melos-server.yaml` 的 `processing:` 下把对应选项改为 `false` 并重启服务端即可逐项切回：

| 想切回的旧版效果 | 在 `melos-server.yaml` 中设置 | 切回后的实际行为 |
| :--- | :--- | :--- |
| **传统 `g` 声线变调** | `neural_pitch_formant: false` | 切回传统线性 `g` 变调（与旧版 `hifisampler` 一致） |
| **传统 `Ht` / `Ho` / `Hr` / `HG`** | `neural_style_adapter: false` | 切回传统物理张力、共振峰与经典方波怒音（注：`Hd` 动态表情依赖该模型，关闭时同步停用） |
| **传统长音循环** | `neural_sustain_coart: false` | 切回传统 `loop_mode` 循环（也可保持开启，只对个别音符加 `He` 旗标切回） |
| **关闭 `v0.6` 新增听感微调** | `coart_morph: false`<br>`intra_vb_anchor: false`<br>`transient_restore: false` | 关闭字间元音过渡、跨音高音色参考与爆破音还原 |
| **传统单音合成（不用整句合成）** | OpenUtau 拼接器改选 `convergence` / `simple` | `melos.exe` 自动回退为逐音合成 |

### 服务端状态与诊断接口

`melos-server` 默认监听 `http://127.0.0.1:8574`（可通过 `--port` 参数、`MELOS_PORT` 或 `melos-server.yaml` 修改，默认与 `hifisampler` 完全隔离端口、配置、缓存与 `~/.melos/server.json` 信标，可同机共存互不干扰）：
- `GET /health`：返回服务就绪状态、在途任务数与运行时间
- `GET /stats`：返回总请求数、特征缓存/HN-SEP 缓存命中率、P95 延迟及各阶段耗时分布（特征提取 / 声码器推理 / 后处理）

---

## 已实现的 Flags 参数

导入 `melos.yaml` 后即可在原生 OpenUtau 客户端中使用以下全部表情参数：

- **g (`gen`):** 调整性别 / 共振峰（正值偏成熟/男声，负值偏明亮/女声）。
  - 范围: `-100` 到 `100` | 默认: `0`
- **Hb:** 控制气息 / 非周期噪波成分百分比。
  - 范围: `0` 到 `500` | 默认: `100`
- **Hv:** 控制发声 / 周期谐波成分百分比。
  - 范围: `0` 到 `150` | 默认: `100`
- **Ht:** 调整声门张力（Tension，物理频谱倾斜与非周期耦合）。
  - 范围: `-100` 到 `100` | 默认: `0`
- **Ho:** 调整声道开口度（Openness，正值敞亮通透、负值柔和拢音）。
  - 范围: `-100` 到 `100` | 默认: `0`
- **Hr:** 调整歌手共振峰（Singer's Formant，围绕 3.2 kHz 增强穿透金属芯或柔化高频毛刺）。
  - 范围: `-100` 到 `100` | 默认: `0`
- **HG:** 怒音 / 嘶吼效果（Growl）。
  - 范围: `0` 到 `100` | 默认: `0`
- **Hd:** 动态强弱表情（随音量和音高起伏自动联动：唱得响亮时更有力更亮，轻声时自动变柔和，减少手动逐字画曲线）。
  - 范围: `-100` 到 `100` | 默认: `0`
- **P (`norm`):** 音符响度标准化强度（目标 -16 LUFS，需 `wave_norm: true`）。
  - 范围: `0` 到 `100` | OpenUtau 表情默认: `86`（CLI 缺省默认 `100`）
- **t:** 音高微调，单位为 10 音分（`t+10` = 升高 1 个半音）。
  - 范围: `-120` 到 `120` | 默认: `0`
- **A:** 随音高斜率自动调制音量振幅，增强颤音与滑音动态自然度。
  - 范围: `-100` 到 `100` | 默认: `0`
- **G:** 强制重新生成当前音符的特征缓存（覆盖已有缓存）。
  - 开关型参数，无需数值
- **He:** 为当前长音启用 Mel 频谱镜像循环模式（当 `loop_mode: false` 时单独生效）。
  - 开关型参数，无需数值

_注：为避免与传统 UTAU 重采样器同名但定义不同的 `B`、`V` 参数冲突，Melos 中分别命名为 `Hb` 和 `Hv`。_

---

## 分发协议与模型许可证说明

> **All-in-One（AIO）整合包整体分发约束：**
> 仓库本体源码与纯可执行程序基于 Apache-2.0 开源；由于 All-in-One 一键整合包内部捆绑了第三方预训练神经网络模型权重，**任何包含预训练模型权重的 All-in-One 整合包仅限非商业用途（Non-Commercial Only），禁止售卖、收费分发或作为商业产品的一部分重新分发**，并须遵循下方各组件的许可要求：

1. **Melos 引擎源码与纯可执行程序 — [Apache License 2.0](LICENSE)（自训练预训练权重限非商用）**
   - `rust/` 下的全部 Rust 引擎代码、`melos_neural/` 训练与导出代码及不含权重的 `*-bins-only.*` 纯程序包均采用 **Apache-2.0** 协议开源分发。
   - Melos 自训练的 4 个 ONNX 预训练权重（`neural/melos-hnsep.onnx`、`neural/melos-sustain-coart.onnx`、`neural/melos-pitch-formant.onnx`、`neural/melos-style-adapter.onnx`）架构与训练脚本原创开源；因其训练语料包含 GTSinger、OpenCPOP 等科研/非商用歌声数据集，**预训练权重文件本身受上游语料条款约束，仅限非商业用途（Non-Commercial Only）**。
   - `hnsep/` 目录下的旧版网络结构与 ONNX 导出辅助脚本（`nets.py`、`layers.py`、`convert_hnsep_to_onnx.py`）源自 [`tsurumeso/vocal-remover`](https://github.com/tsurumeso/vocal-remover) 与 [`yxlllc/vocal-remover`](https://github.com/yxlllc/vocal-remover)，遵循 **[MIT License](hnsep/LICENSE)**（Copyright (c) 2019 tsurumeso）。自 `v0.6.0` 起，Melos AIO 整合包已改用自研 `neural/melos-hnsep.onnx`，不再打包旧版 `hnsep/vr/model.onnx`。
2. **`pc-nsf-hifigan` 声码器预训练权重 — [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)**
   - 由 [OpenVPI Team](https://github.com/openvpi/vocoders) 提供（DiffSinger 社区声码器企划，AIO 内置原版官方 ONNX 导出权重）。
   - 二次分发任何包含该声码器权重的整合包或镜像时，**必须**：
     1. 不得售卖或就二次分发收取任何费用（`NC` 非商业约束）；
     2. 附上 CC BY-NC-SA 4.0 许可证副本或链接，若涉及权重修改需以相同协议共享（`SA`）；
     3. 完整保留 `pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/` 目录下的 `NOTICE.txt`、`NOTICE.zh-CN.txt` 与 `STATEMENTS.txt`，不得删改其中的全体声库授权人及公开数据集致谢名单；
     4. 若对权重做过微调或修改，需附加修改说明（本整合包保持原版官方权重未作参数调整）。
   - `rust/crates/hifi_onnx/src/aerosep/` 中的 AeroSep 48 kHz 推理适配代码改编自 [`KCKT0112/AeroSep`](https://github.com/KCKT0112/AeroSep)，遵循 **[MIT License](hnsep/LICENSE.aerosep)**（Copyright (c) 2026 AeroSep Contributors）。
   - `neural/fchnsep_lynx1d_d256.onnx` 轻量气声分离模型由 [yjzxkxdn](https://github.com/yjzxkxdn) 制作，经原作者许可随 `v0.6.1+` AIO 分发，附带 **[MIT License](hnsep/LICENSE.fchnsep)**。
3. **内置与可选第三方气声分离权重协议说明**
   - **`AeroSep 48 kHz` 权重（`neural/aerosep_48k.onnx`，随非商用 AIO 内置）**：源自 [`KCKT0112/AeroSep`](https://github.com/KCKT0112/AeroSep)，其预训练权重受上游 **GTSinger 语料非商用研究协议（Non-Commercial Only）** 约束；纯 Apache-2.0 的 `*-bins-only.*` 程序包不含任何第三方权重。
   - **旧版 `hnsep` 权重（AIO 不再内置）**：若用户手动从 [`yxlllc/vocal-remover` Release `hnsep_240512`](https://github.com/yxlllc/vocal-remover/releases/tag/hnsep_240512) 获取并放置旧版 `hnsep/vr/model.onnx`，请自行遵守上游非商业与再分发约束。

---

## 感谢

- [yjzxkxdn](https://github.com/yjzxkxdn) — 提供轻量极速气声分离模型 `fchnsep`（`fchnsep_lynx1d_d256.onnx`）及早期贡献
- [KCKT0112/AeroSep](https://github.com/KCKT0112/AeroSep) — 提供 48 kHz 均衡气声分离模型 `AeroSep` 及推理实现参考
- [openvpi](https://github.com/openvpi) for the pc-nsf-hifigan
- [yxlllc](https://github.com/yxlllc) & [tsurumeso](https://github.com/tsurumeso) for vocal-remover / HN-SEP
- [MinaminoTenki](https://github.com/Lanhuace-Wan)
- [Linkzerosss](https://github.com/Linkzerosss)
- [MUTED64](https://github.com/MUTED64)
- [mili-tan](https://github.com/mili-tan)
