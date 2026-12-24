# Melos

[中文文档](README_zh_cn.md) | [English Document](README.md) | [Python 分支（hifisampler / `main`）](https://github.com/openhachimi/hifisampler/blob/main/README_zh_cn.md)

基于 [pc-nsf-hifigan](https://github.com/openvpi/vocoders)、HN-SEP 与 **Melos 专项自训练轻量化神经声学模型**构建的纯 Rust UTAU / OpenUtau 歌声合成引擎（`melos` 分支），支持在原生 OpenUtau 客户端实现**整句连续合成**，跨平台支持 Windows、Linux 与 macOS，兼容 NVIDIA、AMD、Intel 显卡及纯 CPU 运行。

**如果您用于人力 VOCALOID（音MAD），推荐使用我们的 [Hachimisampler](https://github.com/openhachimi/hachimisampler)。**

---

## 为什么选择 Melos？

传统 UTAU / OpenUtau 重采样器只能**一个音符接一个音符分开合成，再由拼接器在波形上强行淡入淡出**，不仅速度慢，字与字交界处也容易发虚、发凹或出现“双影声”。

**Melos** 用纯 Rust 重写了整套引擎，并从 **`v0.4.0`** 起加入三项针对唱歌痛点的 AI 声学增强，直接在**原生 OpenUtau 客户端（`CLASSIC` 渲染器）与传统 UTAU** 上即可体验：

| 使用体验 | 传统单音引擎 | Melos（`melos` + `melos-wavtool`） |
| :--- | :--- | :--- |
| **连音过渡（VCV/CVVC）** | 单音各自生成再硬拼，交界容易音量凹陷 | **整句连续合成**，过渡顺滑自然 |
| **长音表现（8–15 秒拖音）** | 机械循环有“抽吸感”，或平直像电子风琴 | **AI 自动补全自然呼吸感**，音量平稳不发死 |
| **大跨度升调与 `g`（性别）** | 升调尖刺像花栗鼠，`g` 调低容易大舌头糊音 | **高音更圆润、改声线不糊齿音**（`s/sh` 依旧清晰） |
| **唱法与怒音表情** | 高张力容易爆音、弱声容易音量塌陷 | **音色变化更像真人发声**，怒音更有咬字感且音量稳 |
| **渲染速度与兼容性** | 一句 20 个音要跑 20 次推理 | **整句一次跑完**（快约 1.5–2.3 倍），且兼容回切传统拼接器 |

### 核心特点（一看就懂）

1. **为什么 `v0.4.0` 更像真人在唱？（专项自训练模型取代固定数学算法）**：
   传统采样器主要依靠固定数学公式做循环拼接、变调或 EQ 滤波，因此一遇到超长音、大跨度升调或大调 `g` 就很容易出现“机械味”。从 `v0.4.0` 起，Melos 在送入声码器前加入了 **3 个由我们自己训练的轻量神经网络模型**（学习自真实真人歌声数据，已随包内置且 Apache-2.0 开源）：
   - **长音不再机械重复**：模型会自动生成类似真人换气前轻微的声带微颤与气息变化，哪怕拖 8～15 秒长音也音准稳、音量稳，告别“循环鬼畜”或“电子风琴音”。
   - **跨音高不变怪、改性别不糊字**：模型会在变调和修改声线时重新对齐发声质感，高音更圆润不刺耳，调 `g` 往男声或女声走时声线改变明显，且能保护 “s / sh / ch” 等齿音清晰不糊嘴。
   - **唱法与怒音更立体自然**：`Ht`（用力感）、`Ho`（开口度）、`Hr`（清亮共鸣）与 `HG`（怒音撕裂）不再只是粗暴推高频或加失真，而是由模型按真人发声规律调节音色，同时自动控制音量防止爆音。
   - 日常不需要处理时系统会**自动跳过以节省算力**，也可以随时在 `melos-server.yaml` 里单独开关每一项。
2. **原生高速引擎、开箱共存不冲突（[`rust/`](rust/)）**：
   - 无需安装 Python 或 PyTorch，安装即用；自带显卡加速（支持 Windows DirectML / NVIDIA / AMD / Intel 显卡、macOS CoreML、Linux CUDA 及纯 CPU 自动兼容）。
   - 所有程序、配置与缓存文件均使用 `melos` 专属命名，与旧版 `hifisampler` 同机共存互不干扰。
3. **`melos-wavtool` 也能单独配合任何引擎使用**：
   - 就算轨道里用的是其他重采样器，也可以单独选用 `melos-wavtool` 来负责拼接——启动极快、不额外拖慢渲染，还能自动消咔嗒声、对齐元音相位，让衔接更干净饱满。

> 想了解底层技术细节与基准测试数据，请参阅 [`rust/BENCHMARK_REPORT.md`](rust/BENCHMARK_REPORT.md)。

---

## 如何使用？

### 方式一：使用 All-in-One 一键整合包（Windows / macOS / Linux 推荐，开箱即用）

无需安装 Rust、Python 或手动配置任何环境与模型依赖：

1. 前往 [Releases](https://github.com/openhachimi/hifisampler/releases) 下载对应系统的 Melos All-in-One 一键整合包（Release 标题 `v0.4.0-melos`）：
   - **Windows x64**：`melos-v0.4.0-win64-dml.zip`（内置 DirectML 加速与完整 ONNX 模型，支持 AMD / Intel / NVIDIA 独显、核显及纯 CPU）
   - **macOS（Apple Silicon M 系列）**：`melos-v0.4.0-macos-arm64-coreml.tar.gz`（内置 arm64 CoreML / CPU ONNX Runtime 与完整 ONNX 模型）
   - **macOS（Intel）**：`melos-v0.4.0-macos-x64-coreml.tar.gz`（内置 x86_64 CoreML / CPU ONNX Runtime 与完整 ONNX 模型）
   - **Linux x64 / ARM64**：`melos-v0.4.0-linux-x64-aio.tar.gz` / `melos-v0.4.0-linux-arm64-aio.tar.gz`（内置 ONNX Runtime 与完整 ONNX 模型；若需只含 Apache-2.0 纯程序的压缩包，也可按平台选择 `*-bins-only.*`）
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
   - **独立通用 Wavtool 用法（无需启动服务端或下载模型）**：即使只使用 `fresamp`、`moresampler`、`TIPS`、`doppeltler`、`hifisampler`、`straycat`、`worldline` 等其他重采样器，也可以单独从 `*-bins-only.*` 或整合包中仅复制 `melos-wavtool.exe`（/ `melos-wavtool`）到 OpenUtau `Wavtools` 文件夹直接使用；同一轨道内混用 `melos` 与第三方采样器时亦会自动无缝协同。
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
   - 谐噪分离模型（可选，启用 `Hb` / `Hv` 或回退机械 `Ht` / `Ho` / `Hr` 时需要）：`hnsep/vr/model.onnx`（上游权重：[yxlllc/vocal-remover `hnsep_240512`](https://github.com/yxlllc/vocal-remover/releases/tag/hnsep_240512)，可用 `hnsep/convert_hnsep_to_onnx.py` 导出；在 `melos-server.yaml` 中将 `hnsep_model_path` 设为 `""` 时可在无 HN-SEP 情况下独立运行）
   - Melos `v0.4.0` 神经声学模型（可选，可从对应 AIO Release 的 `neural/` 目录提取或使用 `melos_neural/` 脚本自行训练导出；缺失时服务端自动优雅降级为传统机械/解析 DSP）：
     - `neural/melos-sustain-coart.onnx`
     - `neural/melos-pitch-formant.onnx`
     - `neural/melos-style-adapter.onnx`
3. 复制 `melos-server.default.yaml` 为 `melos-server.yaml` 并确认 `model_type: "onnx"` 与模型路径正确后，运行一次服务端注册并接入 OpenUtau（Linux / macOS 将 `melos` 与 [`rust/melos.yaml`](rust/melos.yaml) 放入 `~/.local/share/OpenUtau/Resamplers/`，`melos-wavtool` 放入 `~/.local/share/OpenUtau/Wavtools/`）：
   ```powershell
   .\melos-server.exe --register-only
   ```

---

## 硬件加速与常用 `melos-server.yaml` 配置

| 选项 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `performance.device` | `"auto"` | 运算设备：`"auto"`（自动优先显卡加速，不可用时切回 CPU）、`"dml"`、`"cuda"`、`"coreml"` 或 `"cpu"` |
| `performance.hnsep_device` | `"auto"` | 气声分离模型运行设备（默认跟随主设备，老电脑核显可改为 `"cpu"`） |
| `performance.neural_device` | `"auto"` | `v0.4.0` 三项 AI 增强模型运行设备（默认跟随主设备，显存紧张可改为 `"cpu"`） |
| `performance.max_workers` | `2` | 并行工作线程数（推荐 `2`–`4`） |
| `performance.idle_timeout` | `0` | 空闲自动退出时间（秒，`0` 为常驻；自动拉起模式默认空闲 10 分钟后自动释放内存与显存） |
| `processing.wave_norm` | `true` | 开启自动音量平衡，配合 `P` 参数防止不同音符忽大忽小 |
| `processing.auto_vocal_fry` | `true` | 深音高下潜时自动加入自然声门气泡音（开启 `HG` 怒音时自动避让） |
| `processing.loop_mode` | `true` | 经典长音循环开关（开启 `neural_sustain_coart` 时优先使用更自然的 AI 长音；需某音单独用老式循环可加 `He` 参数） |
| `processing.neural_sustain_coart` | `true` | 开启 AI 长音呼吸感与连音过渡优化 |
| `processing.neural_pitch_formant` | `true` | 开启 AI 跨音高自然对齐与“不糊齿音”的 `g` 声线调整 |
| `processing.neural_style_adapter` | `true` | 开启 AI 唱法（`Ht` / `Ho` / `Hr`）与怒音（`HG`）控制 |
| `processing.peak_limit` | `1.0` | 防爆音最大电平上限（`0.0`–`1.0`） |

### 服务端状态与诊断接口

`melos-server` 默认监听 `http://127.0.0.1:8574`（可通过 `--port` 参数、`MELOS_PORT` 或 `melos-server.yaml` 修改，默认与 `hifisampler` 完全隔离端口、配置、缓存与 `~/.melos/server.json` 信标以便无感并存）：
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
- **Hd:** 帧级动态表情耦合（随音量包络与音高动态平滑联动调制每帧的 `Ht` 声门张力、`Hr` 明亮度与反向 `Hb` 气声）。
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

1. **Melos 引擎源码、二进制程序与自研神经模型 — [Apache License 2.0](LICENSE)**
   - `rust/` 下的全部 Rust 引擎代码、`melos_neural/` 训练与导出代码及 Melos 原创自训练权重（`neural/melos-sustain-coart.onnx`、`neural/melos-pitch-formant.onnx`、`neural/melos-style-adapter.onnx`）均采用 **Apache-2.0** 协议开源分发。
   - `hnsep/` 目录下的网络结构与 ONNX 导出辅助脚本（`nets.py`、`layers.py`、`convert_hnsep_to_onnx.py`）源自 [`tsurumeso/vocal-remover`](https://github.com/tsurumeso/vocal-remover) 与 [`yxlllc/vocal-remover`](https://github.com/yxlllc/vocal-remover)，遵循 **[MIT License](hnsep/LICENSE)**（Copyright (c) 2019 tsurumeso）。
2. **`pc-nsf-hifigan` 声码器预训练权重 — [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)**
   - 由 [OpenVPI Team](https://github.com/openvpi/vocoders) 提供（DiffSinger 社区声码器企划，AIO 内置原版官方 ONNX 导出权重）。
   - 二次分发任何包含该声码器权重的整合包或镜像时，**必须**：
     1. 不得售卖或就二次分发收取任何费用（`NC` 非商业约束）；
     2. 附上 CC BY-NC-SA 4.0 许可证副本或链接，若涉及权重修改需以相同协议共享（`SA`）；
     3. 完整保留 `pc_nsf_hifigan_44.1k_hop512_128bin_2025.02/` 目录下的 `NOTICE.txt`、`NOTICE.zh-CN.txt` 与 `STATEMENTS.txt`，不得删改其中的全体声库授权人及公开数据集致谢名单；
     4. 若对权重做过微调或修改，需附加修改说明（本整合包保持原版官方权重未作参数调整）。
3. **`hnsep` 谐噪分离预训练权重 — 原作者 [`yxlllc`](https://github.com/yxlllc) 版权所有（无独立商业授权）**
   - 来自 [`yxlllc/vocal-remover` Release `hnsep_240512`](https://github.com/yxlllc/vocal-remover/releases/tag/hnsep_240512)（`hnsep/vr/model.onnx` 为原版 `vr/model.pt` 经 `convert_hnsep_to_onnx.py` 等价导出的 ONNX 推理图，未变更训练参数）。
   - 注意：上游源码仓库使用 MIT License，但 `hnsep_240512.zip` 权重压缩包本身未附带单独的权重或训练数据许可证声明。若您需要进行严格的二次分发或商业合规审计，请**勿**再分发 `hnsep` 权重文件——可在 `melos-server.yaml` 中将 `hnsep_model_path` 设为空字符串 `""` 以无 HN-SEP 方式纯 Apache-2.0/CC 合规运行，或引导终端用户从上游 Release 自行获取。

---

## 感谢

- [yjzxkxdn](https://github.com/yjzxkxdn)
- [openvpi](https://github.com/openvpi) for the pc-nsf-hifigan
- [yxlllc](https://github.com/yxlllc) & [tsurumeso](https://github.com/tsurumeso) for vocal-remover / HN-SEP
- [MinaminoTenki](https://github.com/Lanhuace-Wan)
- [Linkzerosss](https://github.com/Linkzerosss)
- [MUTED64](https://github.com/MUTED64)
- [mili-tan](https://github.com/mili-tan)
