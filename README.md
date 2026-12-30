# 多人会议纪要助手

智能语音信号处理课程设计。做两件事：

1. **离线批处理**：一段 2–3 人会议录音 → 带说话人的转录 → 决定/待办纪要 → 可点击回听 + 指标评价。
2. **实时模式**：麦克风边说边出字，滚动生成纪要，录完自动补说话人和全量终稿。

两条链路共用同一套字段约定与产物格式，实时结果可以直接拿到回听台上继续校订。

近期改动见 [更新说明](CHANGELOG.md)。

```text
离线：音频 ──> ASR ──> 说话人分段 ──> 纪要 ──> 回听与评价
实时：麦克风 ─> 端点检测 ─> ASR 出句 ─> 增量纪要 ─> 回听 / 会后补说话人
```

---

## 0. 快速开始

### 想看实时效果（最常见）

首次运行请先按 [环境与依赖](#1-环境与依赖) 创建 `.venv` 并安装依赖。选择规则纪要即可跳过大模型配置。

```powershell
# 1) 配置在线纪要（可选）
copy config\llm.example.json config\llm.local.json
# 编辑 config\llm.local.json，把 api_key 填上

# 2) 起界面
.\run_app.ps1

# 3) 浏览器打开 http://localhost:8501
#    直播台「新建录音」→ 点「开始录音」→ 说话 → 点「停止录音」
```

### 想复现实验指标

```powershell
powershell -ExecutionPolicy Bypass -File .\run_all.ps1
```

生成 `outputs/experiment_report.md`、`outputs/summary.csv` 和各会议的全部产物。

---

## 1. 环境与依赖

从项目根目录创建一个 Python 3.12 环境，供离线流程、实时采集和 Streamlit 界面共用。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

启动脚本会查找项目中的 `.venv`。可设置 `MEETING_PY` 指定共用解释器，或分别用 `APP_PY` 和 `LIVE_PY` 指定界面及采集解释器。

默认推理设备为 `auto`。CUDA 可用时按显卡能力选择精度，否则使用 `cpu + int8`。按需安装 `requirements.txt` 中列出的 CUDA 依赖和 ONNX 说话人嵌入依赖。实时回放压缩使用 PyAV。

---

## 2. 数据准备

音频和模型权重不进版本库，需要本地准备。

```powershell
.\.venv\Scripts\python.exe prepare_data.py
```

脚本会检查 `data/audio_manifest.csv` 里的音频、参考文件、`models/` 下的模型快照，并打印缺失项。

```text
data/
├── audio_manifest.csv          # audio_id / source_id / split / duration_s / speakers / consent / reference
├── raw/                        # 原始录音，不进版本库
│   ├── meeting_01.wav          # dev，60 秒
│   ├── meeting_02.wav          # test，60 秒
│   └── live/                   # 实时录制的会议（自动创建）
│       ├── <session_id>.wav    # 原始录音
│       └── <session_id>.m4a    # 压缩回放版，供界面内嵌播放与跳转
└── ref/                        # 人工参考，不进版本库
    ├── meeting_01.json
    └── meeting_02.json
```

推荐数据：[AliMeeting](http://www.openslr.org/119/)（CC BY-SA 4.0，中文 2–4 人会议）。远场 8 声道取均值降混为 16 kHz 单声道。

参考 JSON 格式：

```json
{
  "audio_id": "meeting_01",
  "clip": { "start": 0.0, "end": 60.0 },
  "segments": [
    { "start": 6.9, "end": 18.29, "speaker": "SPK1", "text": "人工核对后的正确文字" }
  ]
}
```

`clip.start` 是片段在原音频中的起点，评价时自动换算。**参考文字必须人工核对，不能复制 ASR 输出。**

本地已有模型快照：`tiny`、`small`、`medium`（1.5 GB）。选模型时优先用快照目录，脚本不会联网校验 revision。

---

## 3. 离线全流程（一步一步）

### 3.1 一键复现

```powershell
powershell -ExecutionPolicy Bypass -File .\run_all.ps1
```

一轮跑完：meeting_01/02 的基线 → 热词对照 → medium 对照 → 实验报告 → meeting_03 纪要案例 → 三场纪要 A/B 对照 → 7 张图。

**只复现报告数字、不重新调用大模型**（LLM 接口 `temperature=0` 也不保证逐次一致）：

```powershell
$env:MEETING_REUSE_MINUTES = "1"
powershell -ExecutionPolicy Bypass -File .\run_all.ps1
```

这样直接读已保存的 `minutes_*.json`。`outputs/minutes_eval.md` 末尾记录了每组快照的 SHA-256，两次运行该表哈希一致才算真正复现。

### 3.2 分步执行（以 meeting_01 为例）

在项目根目录执行以下命令。

```powershell
$py = ".\.venv\Scripts\python.exe"
$id = "meeting_01"
$out = "outputs\$id"
New-Item -ItemType Directory -Force -Path $out | Out-Null
```

**第 1 步：ASR 转录**

```powershell
& $py transcribe.py --audio "data\raw\$id.wav" --model small --language zh `
  --output "$out\transcript.json"
```

产物 `transcript.json`：

```json
{ "audio": {...}, "config": {...},
  "segments": [{"seg_id":"seg_001","start":6.83,"end":11.09,"text":"...","speaker":null}],
  "timing": {"processing_seconds":2.59,"rtf":0.0432} }
```

`seg_id` 一旦分配不复用，纪要的 `source_ids` 靠它回到来源片段。

**第 2 步：说话人分段**

```powershell
& $py speaker_attribution.py --transcript "$out\transcript.json" --num-speakers 3 `
  --output "$out\transcript_with_speaker.json" --turns-output "$out\diarization.json"
```

自实现方案（不依赖 pyannote）：25 ms 帧 / 10 ms 帧移 → 能量+ZCR 端点检测 → 13 维 MFCC 均值与标准差 + F0/能量 → 余弦距离层次聚类 → 按首次出现映射 `SPEAKER_00…` → 按时间交集写回 ASR 片段。`--num-speakers 0` 时用轮廓系数自动选。

**第 3 步：纪要整理**

```powershell
& $py minutes.py --transcript "$out\transcript_with_speaker.json" `
  --output "$out\minutes.json"
```

```powershell
# LLM 版（需要 Ollama 与本地 qwen2.5:7b）
& $py minutes.py --transcript "$out\transcript_with_speaker.json" --mode llm `
  --model qwen2.5:7b --output "$out\minutes_llm.json"
```

两条硬边界：LLM 只整理不改写转录文字；`owner` 只能是 `SPEAKER_xx` 或「待确认」，`due` 只能是原文明确出现的时间或「待确认」。三道校验（结构/来源/字段）任一不过就退回规则版并记录 `fallback_from`。

产物字段：

```json
{ "decisions": [{"text":"...","source_ids":["seg_003"]}],
  "action_items": [{"task":"...","owner":"SPEAKER_02","due":"周五","source_ids":["seg_002"]}],
  "open_questions": [{"text":"...","source_ids":["seg_004"]}] }
```

**第 4 步：评价**

```powershell
& $py evaluate.py --transcript "$out\transcript_with_speaker.json" `
  --reference "data\ref\$id.json" --turns "$out\diarization.json" `
  --output "$out\evaluation.json"
```

`--turns` 要用第 2 步的 `diarization.json`（更细的说话人时间线）；不传的话只能按 ASR 片段的 speaker 字段算，数字会偏低。

**第 5 步：热词 A/B 对照**

```powershell
# 读 config/hotwords.json 里的词表，run_all.ps1 自动做了这一步
& $py transcribe.py --audio "data\raw\$id.wav" --hotwords "研讨会,目标人群,客户群" `
  --output "$out\transcript_hotword.json"
& $py hotword_report.py --a "$out\transcript.json" --b "$out\transcript_hotword.json" `
  --reference "data\ref\$id.json" --terms "..." --confusions "..." `
  --output "$out\hotword_report.json"
```

必须同时报告三类：目标词命中、近音词误改、普通句 CER。只报收益不报副作用不算完整结论。

**第 6 步：模型对照**

```powershell
& $py transcribe.py --audio "data\raw\$id.wav" --model medium --language zh `
  --output "$out\transcript_medium.json"
& $py evaluate.py --transcript "$out\transcript_medium.json" `
  --reference "data\ref\$id.json" --output "$out\evaluation_medium.json"
```

**第 7 步：汇总实验记录**

```powershell
& $py build_report.py
```

---

## 4. 实时全流程（一步一步）

### 4.1 链路

```text
麦克风
  │ sounddevice 16 kHz 单声道，30 ms 块
  ▼
live_worker.py
  ├─ 流式端点检测（优先 Silero，失败时使用能量检测）
  ├─ faster-whisper 逐句识别（beam=1，不开启逐帧流式）
  ├─ 整句电平 / 对数概率 / 重复度 / 幻觉黑名单 四道过滤
  ├─ 输出 → outputs/live/<id>/transcript_live.json
  ├─ 录音 → data/raw/live/<id>.wav  +  <id>.m4a（回放用）
  └─ 每 6 条或 45 秒语音 → live_summary.py 增量纪要 → minutes_live.json
                                    ▲
                           live_app.py 每秒轮询显示
```

采集和识别由独立进程执行。Streamlit 界面读取会话 JSON 来更新状态与结果。

### 4.2 配置大模型 key

```powershell
copy config\llm.example.json config\llm.local.json
```

编辑 `config\llm.local.json`：

```json
{
  "base_url": "https://api.deepseek.com",
  "api_key": "sk-你的key",
  "model": "deepseek-flash"
}
```

也可用环境变量 `LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL`，优先级是命令行 > 环境变量 > 配置文件。`config/llm.local.json` 被 `.gitignore` 的 `*.local.json` 忽略，**不会进版本库**。

默认接 DeepSeek。注意 2026-12 起通用模型叫 `deepseek-flash`，旧名 `deepseek-chat` 已不可用。接口失败会自动降级规则版，并在 `generator.fallback_from` 记录原因。

自检：

```powershell
.\.venv\Scripts\python.exe live_summary.py --check
```

看到「接口可用 / 模型：deepseek-flash / 延迟 x 秒 / 返回 'ok'」即通。

### 4.3 起界面

```powershell
.\run_app.ps1
# 浏览器打开 http://localhost:8501
```

侧边栏顶部切换「直播台 / 回听台」。

### 4.4 录音

在直播台点击「新建录音」。推理设备和切句参数收在「高级设置」。

| 选项 | 说明 |
|---|---|
| 识别引擎 | `SenseVoice-Small`（本地中文专用 int8 ONNX，纯 CPU，无静音幻觉）或 `Whisper`（faster-whisper） |
| 模型（Whisper） | `tiny` / `small` / `medium` 本地已有；`base` 需联网下载。日常用 `small` |
| 推理设备 | `auto` 有 CUDA 用 GPU，否则 CPU int8（SenseVoice 固定 CPU int8） |
| 端点检测（VAD） | `auto` 优先 Silero ONNX，可选 `silero` / `energy` |
| 纪要方式 | 在线大模型 / 本地 Ollama / 关键词规则 / 不生成 |
| 输入设备 | 留空自动跳过「声音映射器」这类虚拟设备，选真实麦克风 |
| 领域热词 / 识别提示词 | 可选（仅 Whisper 生效），引导专名 |
| 每 N 条整理 / 或每 N 秒 | 增量纪要触发条件 |
| 单句最长秒数 | 默认 15 秒，逼近上限时寻找低能量谷底软切分 |

点「开始录音」后会拉起独立 worker。页面上的**输入电平条**是最有用的诊断：一直贴着 -60 dB 说明麦克风没收到声音。

### 4.5 停止与终稿

点「停止录音」只发指令就返回，不阻塞页面。worker 后台收尾：等识别队列清空 → 关闭 wav → 压缩回放音频 → 生成全量终稿纪要。页面此时显示「生成终稿」，一般十几秒。

「强制结束」直接杀进程，会额外修补 wav 头部（否则播放器读不到音频）。

### 4.6 会后补说话人

实时阶段 `speaker` 一律为 `null`。会话结束后点「补说话人」，会调用 `speaker_attribution.py`（本地存在 CAM++ ONNX 嵌入模型时自动启用 `--backend onnx`，否则退回 MFCC）对整场录音做一次聚类，输出 `transcript_final.json` 和 `diarization.json`。之后再点「生成全量纪要」会自动优先读取 `transcript_final.json`，让待办的负责人字段带上说话人编号。

### 4.7 不用界面直接跑

```powershell
$py = ".\.venv\Scripts\python.exe"

# 看输入设备序号
& $py live_worker.py --list-devices

# 使用 SenseVoice 中文专用引擎录制（纯 CPU）
& $py live_worker.py --engine sensevoice --summary-mode api

# 指定设备录制（faster-whisper）
& $py live_worker.py --input-device 1 --summary-mode api

# 没有麦克风时，用文件回放验证链路
& $py live_worker.py --input-wav data\raw\meeting_01.wav --no-throttle

# 调试识别置信度
& $py live_worker.py --input-device 1 --debug
```

### 4.8 实时产物

```text
outputs/live/<session_id>/
├── transcript_live.json   # 实时片段，seg_id 连续，speaker 为 null
├── minutes_live.json      # 增量纪要，coverage 记录已覆盖片段数
├── transcript_final.json  # 会后补说话人的结果（点「补说话人」后生成）
├── diarization.json       # 说话人轮次
├── minutes_final.json     # 手动重跑的全量纪要
├── state.json             # 状态、心跳、片段数、采集秒数、电平、最近错误
├── meta.json              # 会话参数
└── worker.log             # 采集与识别日志（用了 -u，实时写入）

data/raw/live/
├── <session_id>.wav       # 原始录音，16 kHz 单声道
└── <session_id>.m4a       # 32 kbps AAC，回听台内嵌播放用
```

**录音时长**：代码没有硬上限。实际建议 2 小时以内 —— 压缩后的 m4a 约 4 KB/s，超过 30 MB 内嵌上限后回听台会退回原生播放器，点纪要里的 `source_ids` 就无法跳转。

---

## 5. 界面使用

右上角「外观」菜单可切换跟随系统（System）、浅色（Light）和深色（Dark）。选择会保存在当前浏览器中，直播台、回听台与播放器同步切换。

### 5.1 直播台

- 会话卡每秒刷新录音时长、转录片段、字数和识别延迟，采集详情中可查看采集和语音时长
- 转录最新在上、最近 40 条，最新一条高亮
- 纪要按「决定 / 待办 / 待确认」分色卡片，每条附 `source_ids`
- 「会话文件」可下载 JSON、按需回放录音
- 已结束会话的历史错误收进折叠区，不会误报成当前故障

### 5.2 回听台

左侧三个下拉**以转录为锚自动联动**：

- 换转录 → 音频自动切到该转录记录的音频（优先 m4a），纪要自动切到同目录的纪要
- 手动改过会保持，直到再换转录
- 纪要候选顺序：`minutes_final.json` > `minutes_llm.json` > `minutes_live.json` > `minutes.json`

主区域：

- 可按说话人或关键词搜索转录，点击片段或拖动时间轴定位，播放时高亮当前片段
- 可调节倍速与跟随播放；未匹配到录音时仍可查看转录和纪要
- 「转录校订」：直接改文字与说话人，表格内部滚动，逐条记修订，可导出 JSON 和 CSV
- 「纪要校订」：改决定/待办/待确认，可导出修订版和修订记录
- 校订后的数据会同步给播放器，点 `source_ids` 能跳到对应片段
- 说话人改名映射可导出

### 5.3 单独启动某个页面

```powershell
.\.venv\Scripts\python.exe -m streamlit run live_app.py   # 只有直播台
.\.venv\Scripts\python.exe -m streamlit run app.py        # 只有回听台
```

---

## 6. 参数速查

### transcribe.py

| 参数 | 默认 | 说明 |
|---|---|---|
| `--audio` | 自动挑 data/raw 最大音频 | 输入音频 |
| `--model` | small | tiny / base / small / medium，优先用本地快照 |
| `--engine` | whisper | whisper 或 sensevoice；sensevoice 为中文专用、纯 CPU，不支持热词 |
| `--device` | auto | auto / cuda / cpu |
| `--compute-type` | auto | CUDA 按显卡能力选择，CPU 用 int8 |
| `--language` | zh | 识别语言 |
| `--min-silence-ms` | 500 | VAD 静音阈值 |
| `--hotwords` | 空 | 领域热词，逗号分隔 |
| `--initial-prompt` | 空 | 识别提示词 |
| `--simplify` / `--no-simplify` | 开启 | 繁体转简体 |

### speaker_attribution.py

| 参数 | 默认 | 说明 |
|---|---|---|
| `--num-speakers` | 0 | 已知人数；0 用轮廓系数自动选 |
| `--max-speakers` | 4 | 自动选择的上限 |
| `--merge-gap-ms` | 200 | 小于该间隔的区间合并 |
| `--prosody-weight` | 0.5 | F0/能量特征聚类权重 |
| `--vad-mode` | energy | 端点检测：`energy`（能量+ZCR）/ `silero`（Silero ONNX）/ `auto`（优先 Silero） |
| `--backend` / `--embedding-model` | mfcc / 空 | 切换到 ONNX 时指定嵌入模型路径 |
| `--min-region-ms` | 300 | 短于此值的语音区间丢弃 |

### live_worker.py

| 参数 | 默认 | 说明 |
|---|---|---|
| `--session-id` / `--session-dir` | 时间戳 | 会话编号 / 输出目录 |
| `--input-wav` / `--no-throttle` | 空 | 文件回放模式，后者按文件速度跑 |
| `--input-device` / `--list-devices` | 自动挑真实麦克风 | 输入设备 |
| `--engine` | whisper | 实时识别引擎：`whisper` 或 `sensevoice`（中文专用，纯 CPU） |
| `--summary-mode` | api | api / ollama / rule / off |
| `--vad-mode` | auto | 优先 Silero，可手动指定 silero / energy |
| `--summary-every-segments` | 6 | 每多少条片段整理一次 |
| `--summary-every-seconds` | 45 | 或每多少秒语音整理一次 |
| `--max-utterance-s` | 15 | 单句超时强制切分 |
| `--min-speech-db` | -60 | 整句电平低于该值（dBFS）视为静音 |
| `--normalize-loudness` / `--no-normalize-loudness` | 开启 | 送入 ASR 前对单句做限幅自适应电平归一化（-25 dBFS，最大 +20 dB） |
| `--audio-dir` | data/raw/live | 录音存放目录 |
| `--debug` | 关 | 打印识别置信度 |

### live_summary.py

| 参数 | 默认 | 说明 |
|---|---|---|
| `--mode` | api | api / ollama / rule |
| `--full` | 关 | 忽略 coverage，用整场转录重算 |
| `--max-new-segments` | 200 | 每批最多合并多少条，超出自动分批 |
| `--check` | 关 | 只测接口连通性与模型名 |

---

## 7. 指标口径与当前结果

- **CER** = (S + D + I) / 参考字符数；文本先 NFKC、转小写、去标点与空白
- **说话人正确率** 按人工参考轮次算，用重叠时长求最优一对一映射；另给按重叠时长加权值
- **RTF** = 处理耗时 / 音频时长，不含模型加载

最后一次完整重跑（`small` + CAM++ 说话人嵌入，CUDA/float16，`.venv` 统一环境，与 `outputs/experiment_report.md` 口径一致）：

| 数据 | CER | S/D/I | 说话人轮次 | 按时长加权 | DER | 轮廓系数 | RTF |
|---|---|---|---|---|---|---|---|
| meeting_01 dev | 29.47% | 16/72/1 | 63.64% (7/11) | 76.67% | 29.53% | 0.348 | 0.104 |
| meeting_02 test | 38.40% | 31/105/3 | 35.71% (5/14) | 79.18% | 21.39% | 0.386 | 0.102 |

热词 A/B：dev 整体 CER 29.47% → 32.12%（变差 +2.65 个点）；test 整体 CER 38.40% → 38.40%（持平）。两组**目标词段** CER 均反而上升（dev `18.02% → 21.51%`，test `23.60% → 35.40%`），普通句段 CER 分别变化为 `68.29% → 65.85%`（略降）与 `69.70% → 69.70%`（持平），近音词段在 dev 上由 `40.45%` 升至 `41.57%`（test 上由 `17.39%` 降至 `14.49%`）。说明在当前远场会议数据上，Whisper 热词并不稳定且可能引入负收益，不能只报单项收益。

模型对照（同一参考）：

| 数据 | small CER | medium CER | 差值 | small RTF | medium RTF |
|---|---|---|---|---|---|
| meeting_01 | 29.47% | 29.80% | +0.33 点 | 0.104 | 0.161 |
| meeting_02 | 38.40% | 34.53% | -3.87 点 | 0.102 | 0.176 |

medium 在干净样本上与 small 基本持平（差 1 个字符），在难样本上仍有 3.87 个点的收益，代价是 RTF 约 1.5～1.7 倍。

### 会议纪要评价（课程口径）

课程要求对纪要本身做一项可测对照：**固定同一转录与模型，A 按通用要求生成，B 增加来源编号要求**，逐条统计事实支持率、要点覆盖率和待办字段正确率。

用 `minutes.py --prompt-mode general|sourced` 生成两组，再由 `minutes_eval.py` 计算（对应仓库快照 `outputs/minutes_eval.md`，`meeting_01/02` 人工参考无待办项故待办字段记为 `—`）：

| 组 | 数据 | 决定/待办/待确认 | 可定位率 | 自动支持率 | 要点覆盖率 | 待办 task/owner/due |
|---|---|---|---|---|---|---|
| A 通用提示 | meeting_01 | 1 / 0 / 1 | 0/2 | 0/2 (0.0%) | 3/3 (100.0%) | — |
| B 强制来源 | meeting_01 | 1 / 0 / 1 | 2/2 | 1/2 (50.0%) | 3/3 (100.0%) | — |
| A 通用提示 | meeting_02 | 3 / 2 / 3 | 0/8 | 0/8 (0.0%) | 2/5 (40.0%) | — |
| B 强制来源 | meeting_02 | 2 / 2 / 2 | 6/6 | 4/6 (66.7%) | 1/5 (20.0%) | — |
| A 通用提示 | meeting_03 | 1 / 4 / 6 | 0/11 | 0/11 (0.0%) | 6/9 (66.7%) | 75.0% |
| B 强制来源 | meeting_03 | 3 / 2 / 4 | 9/9 | 7/9 (77.8%) | 5/9 (55.6%) | 50.0% |

结论：**B 组用“少抽”换“每条都能核实”**。三场的可定位率都从 0% 升到 100%，自动支持率最高 77.8%；但要点覆盖率在 meeting_02（40.0% → 20.0%）和 meeting_03（66.7% → 55.6%）上均有回落，待办字段正确率在 meeting_03 上也从 75.0% 降到 50.0%——模型变保守了。这是可以写进报告的取舍，不是单方面的改进。

LLM 输出即使 temperature=0 也有轻微波动，每次重跑数字会小变。报告时应保存当次的 `minutes_*.json`，以那次结果为准（复现请设 `MEETING_REUSE_MINUTES=1`）。

两个必须说明的口径问题：

1. **可定位率是客观的，自动支持率只是初筛**。例如 B-meeting_01 的自动支持率是 50.0%（1/2），另一条待确认内容其实是对的，只是被模型概括改写后与原文的字面重合只有 0.516，低于 0.60 阈值。真实判定以 `outputs/minutes_review.csv` 的人工复核为准。
2. **A 组 0% 不代表内容全错**，而是“全部没有来源、无法核验”。这恰好说明课程要求来源编号的意义。

还有一个可追溯的失败案例：meeting_03 最关键的决定「下周二之前把方案定下来」，ASR 听成了「下段之前把他放下来」，导致两组都没抽出来。这类漏抽要归因到 ASR 而不是 LLM——报告里应当分开统计。

### 说话人特征后端：MFCC 与神经嵌入

`speaker_attribution.py --backend onnx --embedding-model <path>` 会用 CAM++ / WeSpeaker 的说话人嵌入替代手工 MFCC 特征。同一份转录、同样 `k=3`：

| 数据 | MFCC 轮次 / 加权 / DER / 轮廓 | CAM++ 轮次 / 加权 / DER / 轮廓 |
|---|---|---|
| meeting_01 | 45.45% / 50.55% / 41.13% / 0.228 | **63.64% / 76.67% / 29.53% / 0.348** |
| meeting_02 | 57.14% / 67.79% / 33.37% / 0.147 | 35.71% / **79.18% / 21.39% / 0.386** |

神经嵌入在 DER 和按时间加权的正确率上全面更好，轮廓系数也进入 0.3～0.5 的合理区间。meeting_02 的轮次正确率反而下降，是因为 14 个参考轮次里有几个极短轮次被归到了相邻说话人——轮次正确率对小轮次极其敏感，而按时间加权的 79.18% 才反映实际可用性。

在此基础上，将说话人分段前端端点检测从能量+ZCR 切换为 `--vad-mode silero`（同一份转录、同一 CAM++ 模型与 `k`）：

| 数据 | 能量+ZCR DER / 加权 | Silero VAD DER / 加权 | 变化 |
|---|---|---|---|
| meeting_01 | 29.53% / 76.67% | **13.63% / 91.66%** | DER -15.90 点，混淆时长 9.72s → 1.11s |
| meeting_02 | 21.39% / 79.18% | **11.04% / 90.06%** | DER -10.35 点，混淆时长 6.70s → 1.21s |
| meeting_03（高重叠） | 54.89% / 41.78% | 60.08% / 36.96% | 漏检降 5.8s，但高重叠段簇边界混淆增加 |

结论：在正常/中低重叠会议上，Silero VAD 减少了句尾噪声混入嵌入向量，使 DER 直接进入 11%～14% 区间、按时长加权正确率突破 90%；高重叠场景仍受限于单标签聚类假设。直播台和回听台的会后「补说话人」现默认启用 `--vad-mode auto`（优先 Silero，不可用时退回能量+ZCR）。

### 说话人数目：自动选 k 是否可信

`--num-speakers 0` 会用轮廓系数自动选 k。两场都是三人会议：

| 特征后端 | meeting_01 | meeting_02 | 结论 |
|---|---|---|---|
| MFCC | 选出 **k=4**（错） | 选出 **k=2**（错） | 轮廓系数 0.15～0.26，特征不可分时选不对 |
| CAM++ | 选出 **k=3**（对） | 选出 **k=3**（对） | 轮廓系数 0.35～0.39，选得准 |

所以不是「轮廓系数这个准则不行」，而是**特征质量决定它行不行**：轮廓系数低于 0.3 时不要相信自动选出的 k，此时应显式给 `--num-speakers`。

另外注意「请求的 k」和「输出的说话人数」可能不一致：请求 `--num-speakers 3` 时，若第三簇的轮次过短，`merge_short_turns` 会把它并入相邻说话人，实际只输出 2 个标签。JSON 里 `num_speakers` 记实际簇数，`requested_speakers` 记请求值。

> 两个会显著影响数字的前处理，复现时不要漏：
> 1. **音量归一化**（`--normalize-loudness`，默认开）：把整段 RMS 拉到 -25 dBFS。AliMeeting 远场某场 RMS 只有 -48 dBFS，归一化后 test CER 从 41.99% 降到 38.40%。
> 2. **依赖版本**：numpy 1.x 与 2.x 的浮点差异会让 CER 变化约 2 个点，`requirements.txt` 已固定版本。

### 扩大评测集：12 段 60 秒片段

只有 2 段时结论很容易被单个样本带偏。用 `build_eval_clips.py` 从 AliMeeting Eval 的 8 声道原始音频 + TextGrid 标注里切出更多片段（`eval_clips.py` 批量评测），共 12 段：

```powershell
.\.venv\Scripts\python.exe build_eval_clips.py --source R8001_M8004 --windows 5
.\.venv\Scripts\python.exe build_eval_clips.py --source R8003_M8001 --windows 5
.\.venv\Scripts\python.exe eval_clips.py
```

| 指标 | 中位数 | 范围 | 均值 |
|---|---|---|---|
| CER | 38.98% | 28.05% ~ 67.18% | 44.52% |
| DER | 35.43% | 21.03% ~ 67.83% | 39.10% |

原来那两段（29.47% / 38.40%）**恰好是重叠最少的样本**，不能代表整体。

三个识别引擎在同一批 12 段上的逐段结果（明细见 `outputs/eval_clips.json`、`outputs/eval_medium.json`、`outputs/eval_sensevoice.json`）：

| 引擎 | CER 中位数 | CER 均值 | RTF | 胜出段数 |
|---|---|---|---|---|
| whisper small | 38.98% | 44.52% | 0.04 ~ 0.08（CUDA） | 0/12 |
| whisper medium | 36.43% | 42.07% | 0.07 ~ 0.13（CUDA） | 0/12 |
| **SenseVoice-Small** | **32.04%** | **35.12%** | **0.05 ~ 0.06（纯 CPU）** | **12/12 全胜** |

![12 段片段三个识别引擎逐段对照](outputs/figures/engine_compare_12.png)

medium 只比 small 好 2.45 个点（12 段里 9 段更好、3 段更差），SenseVoice 好 9.4 个点且**对 medium 也是 12 段全胜**。所以换模型这一层的结论是：换中文专用模型比单纯放大 whisper 有效得多。

### CER 的主导因素是重叠语音

统计每段里「同一时刻有两个以上说话人发声」的时长占比，与 CER 的相关系数 **r = 0.949**：

| 重叠占比 | 段数 | CER 均值 |
|---|---|---|
| < 15% | 6 | 33.60%（28.05% ~ 38.46%） |
| ≥ 15% | 6 | 55.43%（38.98% ~ 67.18%） |

最差的三段重叠率 31%～55%，CER 61%～67%，且**删除占比高达 43%～58%** —— 说明不是听错，是第二个说话人的话根本没被转出来。单声道输入下 ASR 无法分离重叠语音，这是方法上限，不是调参能解决的。要突破只能上说话人分离（目标说话人提取）或多通道波束形成。

另外这两场会议实际是 **4 个说话人**（`R8001` 是 SPK8013~8016，`R8003` 是 SPK8001~8004），我们最初截的 0–60 秒窗口恰好只有 3 人说话。新片段按窗口内真实人数给 `k`。

### 系统优化演进与实时引擎对照

![系统优化演进双联图](outputs/figures/optimization_progress.png)

#### 1. ASR 识别准确率五阶段演进

| 阶段 | 优化内容 | `meeting_01` CER | `meeting_02` CER | 关键结论 |
|---|---|---:|---:|---|
| Stage 0 · 原始基线 | Whisper small（无音量归一化，远场约 -45～-48 dBFS） | 28.48% | 41.99% | 远场电平过低导致大量删除错误 |
| Stage 1 · 信号前处理 | 加入 RMS 音量归一化（-25 dBFS）+ 繁简转换 + 四级幻觉过滤 | 29.47% | 38.40% | test 降 3.59 点；幻觉过滤对干净音频零副作用 |
| Stage 2 · 同家族扩参 | 升级至 Whisper medium | 29.80% | 34.53% | 12 段均值仅降 2.45 点，RTF 增至 1.5～1.7 倍 |
| Stage 3 · 中文专用模型 | 离线接入 SenseVoice-Small（int8 ONNX，纯 CPU） | 21.85% | 32.04% | 12 段对 small/medium 全胜，均值直降 9.40 点 |
| **Stage 4 · 实时链路闭环** | **实时 `live_worker.py` 接入 SenseVoice + Silero 流式 VAD + 单句电平归一化 + 状态保持重采样** | **20.86%** | **31.22%** | **实时端到端进一步优于离线，纯 CPU 约 25 倍实时** |

#### 2. 实时链路同口径对比（Whisper small vs SenseVoice-Small）

固定 `live_worker.py --vad-mode silero --no-throttle`（含单句自适应电平归一化），同一份音频和参考对比两种实时引擎（快照见 `outputs/live_engine_compare.json`）：

| 数据 | 引擎 | 设备 | 片段数 | CER | S / D / I | RTF | 总耗时 |
|---|---|---|---:|---:|---|---:|---:|
| `meeting_01` (dev) | Whisper small (`beam=1`) | CUDA | 22 | 37.42% | 33 / 78 / 2 | 0.074 | 6.1 s |
| `meeting_01` (dev) | **SenseVoice-Small** | **CPU int8** | **12** | **20.86%**（**-16.56 点**） | **13 / 47 / 3** | **0.043** | **3.7 s** |
| `meeting_02` (test) | Whisper small (`beam=1`) | CUDA | 32 | 39.50% | 36 / 97 / 10 | 0.052 | 5.7 s |
| `meeting_02` (test) | **SenseVoice-Small** | **CPU int8** | **13** | **31.22%**（**-8.28 点**） | **24 / 84 / 5** | **0.037** | **3.9 s** |

在实时流式短句切分场景下，Whisper small 使用 `beam=1` 且缺少跨句上下文时 CER 明显回退（dev 由 29.47% 升至 37.42%）；而 SenseVoice-Small 在流式短句上反而保持更高精度，且纯 CPU 速度超过 GPU 上的 Whisper small。

#### 3. 说话人分段三阶段演进

| 阶段 | 优化内容 | `meeting_01` DER / 加权 | `meeting_02` DER / 加权 | 自动选 `k`（真实 k=3） |
|---|---|---:|---:|---|
| Stage 1 · 传统声学基线 | 能量+ZCR VAD + CMVN MFCC/Δ + F0 + 层次聚类 | 41.13% / 50.55% | 33.37% / 67.79% | 错（选出 4 / 2，轮廓系数 0.15～0.23） |
| Stage 2 · 神经声纹嵌入 | 切换 CAM++ ONNX 80 维 log-Fbank 嵌入 | 29.53% / 76.67% | 21.39% / 79.18% | **全对（3 / 3，轮廓系数 0.35～0.39）** |
| **Stage 3 · 神经前端 VAD** | **前端端点检测升级为 Silero ONNX VAD** | **13.63% / 91.66%** | **11.04% / 90.06%** | **混淆时长由 9.72s/6.70s 降至 1.11s/1.21s** |

---

## 8. 文件清单

| 文件 | 作用 |
|---|---|
| `transcribe.py` | 音频转写，生成 `transcript.json`；含模型路径解析、繁简转换、幻觉过滤 |
| `speaker_attribution.py` | 说话人分段，补 `speaker` |
| `minutes.py` | 规则版 / LLM 版纪要，共用校验；`--prompt-mode` 支持 A/B 对照 |
| `minutes_eval.py` | 纪要三项指标：可定位率、自动支持率、要点覆盖率、待办字段正确率 |
| `evaluate.py` | CER 的 S/D/I 与说话人正确率 |
| `hotword_report.py` | 热词 A/B 三类测试 |
| `build_report.py` | 汇总实验记录（Markdown + 两份 CSV） |
| `live_worker.py` | 实时采集 + 流式端点检测 + 出句转写 + 回放压缩 |
| `live_summary.py` | 增量纪要（大模型 / 规则版，自动分批） |
| `zh_text.py` | 繁简转换共用入口 |
| `home.py` | 统一入口，侧边栏切换两个页面 |
| `live_app.py` | Streamlit 直播台 |
| `app.py` | Streamlit 回听台 |
| `prepare_data.py` | 数据与模型自检 |
| `build_eval_clips.py` | 从 AliMeeting 8 声道原始音频 + TextGrid 切额外评测片段 |
| `eval_clips.py` | 对 manifest 里的片段批量跑转录、分段与评价 |
| `run_all.ps1` | 一键复现（含基线、热词、medium、报告） |
| `run_app.ps1` | 一键起统一界面 |

---

## 9. 已知限制与常见问题

**识别质量**

- 远场、轻声导致漏字，CER 中删除占比偏高
- 短轮次、抢话、音色接近时说话人归属不稳定；两场 DER 在 21%～30%，属于及格但离好用还有距离
- 极短轮次会被并入相邻说话人，导致「轮次正确率」偏低，看按时间加权的数字更准
- 识别结果对依赖版本敏感（numpy 1.x 与 2.x 的浮点差异会让 CER 变化约 2 个点），复现实验请按 `requirements.txt` 固定版本
- 说话人嵌入模型（`models/speaker/*.onnx`）不进版本库，缺失时会退回 MFCC，指标会明显变差
- 外放录音会被麦克风二次采集，混响会让准确率大幅下降，**建议戴耳机**
- Whisper 在静音上会凭空编句子，已用整句电平、对数概率、重复度和黑名单四道过滤

**实时模式**

| 现象 | 原因 / 处理 |
|---|---|
| 一直是 0 片段 | 看输入电平条；-60 dB 说明没收到声音。确认没有多个 worker 抢麦克风 |
| 采集中断并提示 PermissionError | 杀毒软件或另一程序正在读会话文件；写文件已加重试，仍出现就排除杀软 |
| 点 source_ids 跳不动 | 音频超过 30 MB 内嵌上限；保持生成的 m4a 回放版即可 |
| 纪要为空 | 转录里没有明确决定/待办时返回空数组是正常行为 |
| 一直在「启动中」 | 模型首次加载要几秒；超过 25 秒没心跳会显示「已断开」 |

**工程约束**

- 精简版说话人分段不是说话人识别，没有注册名单，`SPEAKER_00` 只在当前录音内有效
- 规则版纪要依赖关键词，test 上抽到 0 条；需要更好的覆盖率就用 LLM 版
- 实时说话人不在线标注，必须会后补
- 参考文字必须人工核对，否则 CER 不可信

---

## 10. 许可

代码用于课程学习。AliMeeting 数据遵循 CC BY-SA 4.0，使用与再分发请遵守原数据集许可。
