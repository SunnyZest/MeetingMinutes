# 多人会议纪要助手

智能语音信号处理课程设计。输入一段 2–3 人会议录音，输出带说话人的转录、决定与待办纪要，并支持点击来源片段回听。

## 功能

- ASR 转录：faster-whisper small，输出 `seg_id / start / end / text`
- 说话人分段：自实现端点检测 + MFCC/F0/能量特征 + 层次聚类
- 纪要生成：规则版抽取决定、待办、待确认，每条带 `source_ids`
- 回听界面：Streamlit 时间轴、点击定位、在线修订、导出 JSON
- 评价：CER 的 S/D/I、说话人归属正确率、混淆矩阵、RTF

## 处理链路

```text
音频 ──> ASR 转录 ──> 说话人分段 ──> 纪要整理 ──> 回听与评价
        transcript.json   + speaker      minutes.json   evaluation.json
```

ASR 与说话人分段是两条独立流水线，最后按时间重叠合并：

```text
        ┌── Whisper ──> 文字 + 时间 ──┐
音频 ───┤                              ├── 按时间合并 ──> 带说话人转录
        └── 聚类 ─────> 谁 + 时间 ────┘
```

## 环境

依赖互不兼容，建议分两个环境：

| 用途 | Python | 依赖 |
|---|---|---|
| 转录、说话人分段、纪要、评价 | 3.9+ | faster-whisper、ctranslate2、torch、numpy |
| Streamlit 回听界面 | 3.10+ | streamlit、pandas |

```bash
pip install -r requirements.txt
pip install streamlit pandas
```

Windows + NVIDIA GPU 推荐 CUDA 版 torch；无 GPU 时脚本自动退回 CPU int8。

## 数据准备

音频和模型权重不进版本库，需要本地准备。

```bash
python prepare_data.py
```

该脚本会检查 `data/audio_manifest.csv` 中的音频与参考文件、`models/` 下的模型缓存，并打印缺失项。

推荐数据：[AliMeeting](http://www.openslr.org/119/)（CC BY-SA 4.0，中文 2–4 人会议）。

```text
data/
├── audio_manifest.csv      # audio_id / source_id / split / duration_s / speakers / consent / reference
├── raw/                    # 本地音频，不进版本库
│   ├── meeting_01.wav      # dev
│   └── meeting_02.wav      # test
└── ref/                    # 人工参考
    ├── meeting_01.json
    └── meeting_02.json
```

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

`clip.start` 表示片段在原音频中的起点，评价时会自动换算。参考文字必须人工核对，不能直接复制 ASR 输出。

## 运行

一键跑 dev + test + 热词对照：

```bash
python run_all.ps1
```

或手动分步：

```bash
python transcribe.py --audio data/raw/meeting_01.wav --language zh \
  --output outputs/meeting_01/transcript.json

python speaker_attribution.py --transcript outputs/meeting_01/transcript.json \
  --num-speakers 3 \
  --output outputs/meeting_01/transcript_with_speaker.json \
  --turns-output outputs/meeting_01/diarization.json

python minutes.py --transcript outputs/meeting_01/transcript_with_speaker.json \
  --output outputs/meeting_01/minutes.json

python evaluate.py --transcript outputs/meeting_01/transcript_with_speaker.json \
  --reference data/ref/meeting_01.json \
  --turns outputs/meeting_01/diarization.json \
  --output outputs/meeting_01/evaluation.json
```

生成实验记录：

```bash
python build_report.py
```

## 回听界面

```bash
python -m streamlit run app.py
```

左侧选择 `outputs/<audio_id>/transcript_with_speaker.json`、对应音频和 `minutes.json`。界面只读取已有 JSON，不会自动调用 ASR。

## 主要参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--model` | small | faster-whisper 模型 |
| `--device` | auto | 自动选择 cuda / cpu |
| `--compute-type` | auto | cuda 用 float16，cpu 用 int8 |
| `--min-silence-ms` | 500 | VAD 静音阈值 |
| `--hotwords` | 空 | 领域热词，逗号分隔 |
| `--num-speakers` | 0 | 0 表示用轮廓系数自动选 |
| `--prosody-weight` | 6.0 | F0/能量特征聚类权重 |
| `--min-region-ms` | 300 | 短于此值的语音区间丢弃 |

## 目录

| 文件 | 作用 |
|---|---|
| `transcribe.py` | 音频转写，生成 `transcript.json` |
| `speaker_attribution.py` | 说话人分段，补 `speaker` |
| `minutes.py` | 规则版 / LLM 版纪要 |
| `evaluate.py` | CER 与说话人正确率 |
| `hotword_report.py` | 热词 A/B 三类测试 |
| `build_report.py` | 汇总实验记录 |
| `app.py` | Streamlit 回听台 |
| `prepare_data.py` | 数据与模型自检 |
| `run_all.ps1` | 一键复现脚本 |

## 指标口径

- CER = (S + D + I) / 参考字符数，文本先 NFKC、转小写、去标点与空白
- 说话人正确率按人工参考轮次计算，同时给出按重叠时长加权值
- 说话人标签用重叠时长求最优一对一映射后再比对
- RTF = 处理耗时 / 音频时长，不含模型加载

## 已知限制

- 远场、轻声会导致漏字，CER 中删除占比偏高
- 短轮次、抢话、音色接近时说话人归属不稳定
- 规则版纪要依赖关键词，覆盖有限
- 换会议后说话人正确率下降，参数需在 dev 上调

## 许可

代码用于课程学习。AliMeeting 数据遵循 CC BY-SA 4.0，使用与再分发请遵守原数据集许可。
