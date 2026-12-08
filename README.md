# 多人会议纪要助手

智能语音信号处理课程设计。做两件事：

1. **离线批处理**：一段 2–3 人会议录音 → 带说话人的转录 → 决定/待办纪要 → 可点击回听 + 指标评价。
2. **实时模式**：麦克风边说边出字，滚动生成纪要，录完自动补说话人和全量终稿。

两条链路共用同一套字段约定与产物格式，实时结果可以直接拿到回听台上继续校订。

```text
离线：音频 ──> ASR ──> 说话人分段 ──> 纪要 ──> 回听与评价
实时：麦克风 ─> 端点检测 ─> ASR 出句 ─> 增量纪要 ─> 回听 / 会后补说话人
```

---

## 0. 快速开始

### 想看实时效果（最常见）

```powershell
# 1) 配好大模型 key（只需一次）
copy config\llm.example.json config\llm.local.json
# 编辑 config\llm.local.json，把 api_key 填上

# 2) 起界面
.\run_app.ps1

# 3) 浏览器打开 http://localhost:8501
#    侧边栏「开始新会话」→ 点「开始录音」→ 说话 → 点「停止录音」
```

### 想复现实验指标

```powershell
powershell -ExecutionPolicy Bypass -File .\run_all.ps1
```

生成 `outputs/experiment_report.md`、`outputs/summary.csv` 和各会议的全部产物。

---

## 1. 环境与依赖

两个环境的依赖互不兼容（torch/numpy 与 streamlit/pandas），**不要装到一起**。

| 用途 | 解释器 | 依赖 |
|---|---|---|
| 转录、分段、纪要、评价、实时采集 | `D:\miniconda3\envs\yolov8\python.exe`（Python 3.9） | `requirements.txt` |
| 两个 Streamlit 页面 | `D:\Python_\python\python.exe`（Python 3.13） | streamlit 1.58.0、pandas 3.0.3 |

```powershell
D:\miniconda3\envs\yolov8\python.exe -m pip install -r requirements.txt
D:\Python_\python\python.exe -m pip install streamlit==1.58.0 pandas==3.0.3
```

`requirements.txt` 里的关键版本：faster-whisper 1.2.1、ctranslate2 4.9.0、torch 2.5.1+cu121、numpy 1.26.4、sounddevice 0.5.1（自带 PortAudio）、zhconv 1.4.3。

有 NVIDIA GPU 时自动用 `cuda + float16`；没有则退回 `cpu + int8`。实时回放压缩用的是 PyAV（yolov8 环境已装）。

---

## 2. 数据准备

音频和模型权重不进版本库，需要本地准备。

```powershell
D:\miniconda3\envs\yolov8\python.exe prepare_data.py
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

对 `meeting_01`（dev）和 `meeting_02`（test）各跑：基线 → 热词对照 → medium 对照，最后汇总报告。

### 3.2 分步执行（以 meeting_01 为例）

以下所有命令都在项目根目录执行，解释器用 yolov8 环境：

```powershell
$py = "D:\miniconda3\envs\yolov8\python.exe"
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
  ├─ 流式双门限端点检测（8 秒滑窗 p10/p95 + 150 ms hangover）
  ├─ faster-whisper 逐句识别（beam=1，不开启逐帧流式）
  ├─ 整句电平 / 对数概率 / 重复度 / 幻觉黑名单 四道过滤
  ├─ 输出 → outputs/live/<id>/transcript_live.json
  ├─ 录音 → data/raw/live/<id>.wav  +  <id>.m4a（回放用）
  └─ 每 6 条或 45 秒语音 → live_summary.py 增量纪要 → minutes_live.json
                                    ▲
                           live_app.py 每秒轮询显示
```

采集与识别在 yolov8 环境，界面在 Python 3.13 环境，**两者只通过 JSON 通信**。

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
D:\miniconda3\envs\yolov8\python.exe live_summary.py --check
```

看到「接口可用 / 模型：deepseek-flash / 延迟 x 秒 / 返回 'ok'」即通。

### 4.3 起界面

```powershell
.\run_app.ps1
# 浏览器打开 http://localhost:8501
```

侧边栏顶部切换「直播台 / 回听台」。

### 4.4 录音

在直播台侧边栏「开始新会话」里设置：

| 选项 | 说明 |
|---|---|
| 模型 | `tiny` / `small` / `medium` 本地已有；`base` 需联网下载。日常用 `small` |
| 推理设备 | `auto` 有 CUDA 用 GPU，否则 CPU int8 |
| 纪要方式 | 在线大模型 / 关键词规则 / 不生成 |
| 输入设备 | 留空自动跳过「声音映射器」这类虚拟设备，选真实麦克风 |
| 识别提示词 | 可选，引导专名 |
| 每 N 条整理 / 或每 N 秒 | 增量纪要触发条件 |
| 单句最长秒数 | 默认 15 秒，超时强制切分 |

点「开始录音」后会拉起独立 worker。页面上的**输入电平条**是最有用的诊断：一直贴着 -60 dB 说明麦克风没收到声音。

### 4.5 停止与终稿

点「停止录音」只发指令就返回，不阻塞页面。worker 后台收尾：等识别队列清空 → 关闭 wav → 压缩回放音频 → 生成全量终稿纪要。页面此时显示「生成终稿」，一般十几秒。

「强制结束」直接杀进程，会额外修补 wav 头部（否则播放器读不到音频）。

### 4.6 会后补说话人

实时阶段 `speaker` 一律为 `null`。会话结束后点「补说话人」，会用现有 `speaker_attribution.py` 对整场录音做一次聚类，输出 `transcript_final.json` 和 `diarization.json`。

### 4.7 不用界面直接跑

```powershell
$py = "D:\miniconda3\envs\yolov8\python.exe"

# 看输入设备序号
& $py live_worker.py --list-devices

# 指定设备录制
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

### 5.1 直播台

- 指标区每秒刷新：已运行、片段、采集时长、语音时长、识别延迟、字数
- 转录最新在上、最近 40 条，最新一条高亮
- 纪要按「决定 / 待办 / 待确认」分色卡片，每条附 `source_ids`
- 文件页可下载全部 JSON、按需加载回放
- 已结束会话的历史错误收进折叠区，不会误报成当前故障

### 5.2 回听台

左侧三个下拉**以转录为锚自动联动**：

- 换转录 → 音频自动切到该转录记录的音频（优先 m4a），纪要自动切到同目录的纪要
- 手动改过会保持，直到再换转录
- 纪要候选顺序：`minutes_live.json` > `minutes.json` > `minutes_final.json` > `minutes_llm.json`

主区域：

- 播放器 + 时间轴在顶部，说话人分色；点击行或拖动时间轴定位播放
- 「转录校订与导出」：直接改文字与说话人，表格内部滚动，逐条记修订，可导出 JSON 和 CSV
- 「纪要校订与导出」：改决定/待办/待确认，可导出修订版和修订记录
- 校订后的数据会同步给播放器，点 `source_ids` 能跳到对应片段
- 说话人改名映射可导出

### 5.3 单独启动某个页面

```powershell
D:\Python_\python\python.exe -m streamlit run live_app.py   # 只有直播台
D:\Python_\python\python.exe -m streamlit run app.py        # 只有回听台
```

---

## 6. 参数速查

### transcribe.py

| 参数 | 默认 | 说明 |
|---|---|---|
| `--audio` | 自动挑 data/raw 最大音频 | 输入音频 |
| `--model` | small | tiny / base / small / medium，优先用本地快照 |
| `--device` | auto | auto / cuda / cpu |
| `--compute-type` | auto | cuda 用 float16，cpu 用 int8 |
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
| `--prosody-weight` | 6.0 | F0/能量特征聚类权重 |
| `--min-region-ms` | 300 | 短于此值的语音区间丢弃 |

### live_worker.py

| 参数 | 默认 | 说明 |
|---|---|---|
| `--session-id` / `--session-dir` | 时间戳 | 会话编号 / 输出目录 |
| `--input-wav` / `--no-throttle` | 空 | 文件回放模式，后者按文件速度跑 |
| `--input-device` / `--list-devices` | 自动挑真实麦克风 | 输入设备 |
| `--summary-mode` | api | api / rule / off |
| `--summary-every-segments` | 6 | 每多少条片段整理一次 |
| `--summary-every-seconds` | 45 | 或每多少秒语音整理一次 |
| `--max-utterance-s` | 15 | 单句超时强制切分 |
| `--min-speech-db` | -60 | 整句电平低于该值（dBFS）视为静音 |
| `--audio-dir` | data/raw/live | 录音存放目录 |
| `--debug` | 关 | 打印识别置信度 |

### live_summary.py

| 参数 | 默认 | 说明 |
|---|---|---|
| `--mode` | api | api / rule |
| `--full` | 关 | 忽略 coverage，用整场转录重算 |
| `--max-new-segments` | 200 | 每批最多合并多少条，超出自动分批 |
| `--check` | 关 | 只测接口连通性与模型名 |

---

## 7. 指标口径与当前结果

- **CER** = (S + D + I) / 参考字符数；文本先 NFKC、转小写、去标点与空白
- **说话人正确率** 按人工参考轮次算，用重叠时长求最优一对一映射；另给按重叠时长加权值
- **RTF** = 处理耗时 / 音频时长，不含模型加载

最后一次完整重跑（`small`，CUDA/float16）：

| 数据 | CER | S/D/I | 说话人轮次 | 按时长加权 | RTF |
|---|---|---|---|---|---|
| meeting_01 dev | 28.48% | 14/71/1 | 72.73% (8/11) | 79.66% | 0.048 |
| meeting_02 test | 41.99% | 27/109/16 | 28.57% (4/14) | 36.66% | 0.053 |

热词 A/B：dev 28.48% → 32.45%（变差）；test 41.99% → 35.91%（变好）。两组普通句 CER 都上升，说明热词有副作用，不能只报收益。

模型对照（同一参考）：

| 数据 | small CER | medium CER | 差值 | small RTF | medium RTF |
|---|---|---|---|---|---|
| meeting_01 | 28.48% | 29.47% | +0.99 点 | 0.048 | 0.072 |
| meeting_02 | 41.99% | 33.70% | -8.29 点 | 0.053 | 0.108 |

medium 对难样本收益大，对干净样本可能因删除变多而回退，不能无条件替换。

---

## 8. 文件清单

| 文件 | 作用 |
|---|---|
| `transcribe.py` | 音频转写，生成 `transcript.json`；含模型路径解析、繁简转换、幻觉过滤 |
| `speaker_attribution.py` | 说话人分段，补 `speaker` |
| `minutes.py` | 规则版 / LLM 版纪要，共用校验 |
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
| `run_all.ps1` | 一键复现（含基线、热词、medium、报告） |
| `run_app.ps1` | 一键起统一界面 |

---

## 9. 已知限制与常见问题

**识别质量**

- 远场、轻声导致漏字，CER 中删除占比偏高
- 短轮次、抢话、音色接近时说话人归属不稳定；换会议后正确率明显下降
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
