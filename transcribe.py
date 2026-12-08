"""读取音频 -> faster-whisper 转录 -> 保存 transcript.json -> 打印前 3 条片段。

用法（PowerShell）：
    D:\\miniconda3\\envs\\yolov8\\python.exe transcribe.py --audio 你的录音.wav

    # 不指定 --audio 时，优先从 data/raw 里挑体积最大的音频（wav/m4a/mp3 等）
    D:\\miniconda3\\envs\\yolov8\\python.exe transcribe.py

    # 加入领域热词（A/B 对照的 B 组）
    D:\\miniconda3\\envs\\yolov8\\python.exe transcribe.py --audio 会议.wav --hotwords "小岚,南侧风扇,预加重"

依赖：
    pip install faster-whisper

首次运行会把模型下载到 ./models 目录。GPU 可用时自动选 cuda + float16，
否则退回 cpu + int8；若显存或内存不足，用 --model base 或 --compute-type int8。
Windows 上会自动把 torch 的 CUDA 运行库目录加入 DLL 搜索路径，避免
cublas64_12.dll 找不到而误退回 CPU。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import wave
from pathlib import Path

from zh_text import available as zh_available
from zh_text import to_simplified

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = SCRIPT_DIR.parent
MODEL_DIR = SCRIPT_DIR / "models"
DEFAULT_OUTPUT = SCRIPT_DIR / "outputs" / "transcript" / "transcript.json"


def resolve_model_path(name: str) -> str:
    """优先直接用 models/ 下已下载的快照目录。

    faster-whisper 传模型名时，huggingface_hub 仍会联网校验 revision，断网或
    代理不通会直接抛 ProxyError。传本地目录可以完全跳过这一步。
    """
    local = Path(name)
    if local.is_dir():
        return str(local)
    snapshot_root = MODEL_DIR / f"models--Systran--faster-whisper-{name}" / "snapshots"
    if snapshot_root.is_dir():
        ready = [p for p in snapshot_root.iterdir() if (p / "model.bin").is_file()]
        if ready:
            return str(sorted(ready)[-1])
    return name


# Whisper 在静音或噪声上会凭空编出来的常见句子，多见于视频、字幕类语料
HALLUCINATION_PATTERNS = (
    "字幕by", "字幕由", "字幕提供", "字幕制作", "字幕组", "中文字幕", "amara.org",
    "请订阅", "订阅频道", "订阅", "点赞", "转发", "本视频", "视频来源",
    "感谢观看", "谢谢观看", "谢谢收看", "收看", "未完待续",
    "明镜与点点", "ming pao", "subscribe",
)


def is_hallucination(text: str) -> bool:
    """判断是不是典型的 whisper 幻觉输出。"""
    normalized = text.strip().lower()
    if not normalized:
        return True
    if any(pattern in normalized for pattern in HALLUCINATION_PATTERNS):
        return True
    # 同一两个字反复堆出来的，如"零零零零零零零零"
    if len(normalized) >= 8 and len(set(normalized)) <= 2:
        return True
    return False

INSTALL_HINT = """未安装 faster-whisper，无法进行识别。

安装命令：
    D:\\miniconda3\\envs\\yolov8\\python.exe -m pip install faster-whisper

如需 GPU 推理，请确认当前环境已装好 CUDA 版 PyTorch（yolov8 环境已满足）。
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="读 WAV -> ASR -> transcript.json")
    parser.add_argument("--audio", type=Path, help="输入 WAV 路径；省略时自动挑选工作区内最大的 WAV")
    parser.add_argument("--model", default="small", help="模型名或本地模型目录，默认 small")
    parser.add_argument("--language", default="zh", help="识别语言，默认 zh")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--compute-type", dest="compute_type", default="auto",
                        help="auto / float16 / int8 / int8_float16")
    parser.add_argument("--min-silence-ms", dest="min_silence_ms", type=int, default=500,
                        help="VAD 判定停顿的阈值，默认 500 毫秒")
    parser.add_argument("--hotwords", default="",
                        help="领域热词，用逗号分隔，例如：小岚,南侧风扇,预加重")
    parser.add_argument("--initial-prompt", dest="initial_prompt", default="",
                        help="识别提示词，可引导简体中文输出")
    parser.add_argument("--simplify", action="store_true", default=True,
                        help="把繁体输出转成简体，默认开启")
    parser.add_argument("--no-simplify", dest="simplify", action="store_false",
                        help="保留模型原始输出，不做繁简转换")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="transcript.json 输出路径")
    return parser.parse_args()


def parse_hotwords(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [item.strip() for item in re.split(r"[,，;；]", raw) if item.strip()]


AUDIO_SUFFIXES = (".wav", ".m4a", ".mp3", ".flac", ".ogg", ".webm")


def _audio_files(root: Path) -> list[Path]:
    return [
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in AUDIO_SUFFIXES
        and "outputs" not in p.parts and "models" not in p.parts
    ]


def find_default_audio() -> Path | None:
    """优先取 data/raw 下最大的音频；该目录为空时再回退到整个工作区。"""
    preferred = SCRIPT_DIR / "data" / "raw"
    if preferred.is_dir():
        found = _audio_files(preferred)
        if found:
            return max(found, key=lambda p: p.stat().st_size)
    found = _audio_files(WORKSPACE_DIR)
    return max(found, key=lambda p: p.stat().st_size) if found else None


def wav_duration_seconds(path: Path) -> float | None:
    try:
        with wave.open(str(path), "rb") as handle:
            rate = handle.getframerate()
            if not rate:
                return None
            return round(handle.getnframes() / float(rate), 3)
    except (wave.Error, OSError, EOFError):
        return None


def wav_sample_rate(path: Path) -> int | None:
    try:
        with wave.open(str(path), "rb") as handle:
            return handle.getframerate() or None
    except (wave.Error, OSError, EOFError):
        return None


def cuda_available() -> bool:
    register_torch_cuda_dlls()
    try:
        import torch
    except Exception:
        return False
    return bool(torch.cuda.is_available())


def register_torch_cuda_dlls() -> None:
    """Windows 下 CTranslate2 不会自动搜索 torch 的 CUDA 运行库目录。"""
    if sys.platform != "win32":
        return
    try:
        import torch
    except Exception:
        return
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    if not torch_lib.is_dir():
        return
    current = os.environ.get("PATH", "")
    if str(torch_lib) not in current.split(os.pathsep):
        os.environ["PATH"] = str(torch_lib) + os.pathsep + current
    try:
        os.add_dll_directory(str(torch_lib))
    except (AttributeError, OSError):
        pass


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    return "cuda" if cuda_available() else "cpu"


def resolve_compute_type(requested: str, device: str) -> str:
    if requested != "auto":
        return requested
    return "float16" if device == "cuda" else "int8"


def build_payload(audio: Path, records: list[dict], args: argparse.Namespace,
                  device: str, compute_type: str, duration: float | None,
                  sample_rate: int | None, elapsed: float, hotwords: list[str]) -> dict:
    rtf = round(elapsed / duration, 4) if duration else None
    return {
        "audio": {
            "audio_id": audio.stem,
            "path": str(audio),
            "duration_s": duration,
            "sample_rate_hz": sample_rate,
        },
        "config": {
            "model": args.model,
            "device": device,
            "compute_type": compute_type,
            "language": args.language,
            "vad_filter": True,
            "min_silence_duration_ms": args.min_silence_ms,
            "hotwords": hotwords,
        },
        "segments": records,
        "timing": {
            "processing_seconds": round(elapsed, 3),
            "rtf": rtf,
        },
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()

    if args.simplify and not zh_available():
        print("[warn] 未安装 zhconv，繁简转换不可用：pip install zhconv==1.4.3",
              file=sys.stderr)

    audio = (args.audio or find_default_audio())
    if audio is None:
        print("未找到可用的 WAV 文件，请用 --audio 指定录音。", file=sys.stderr)
        return 2
    audio = audio.resolve()
    if not audio.is_file():
        print(f"音频不存在：{audio}", file=sys.stderr)
        return 2

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print(INSTALL_HINT, file=sys.stderr)
        return 3

    device = resolve_device(args.device)
    compute_type = resolve_compute_type(args.compute_type, device)
    hotwords = parse_hotwords(args.hotwords)

    print(f"音频：{audio}")
    model_path = resolve_model_path(args.model)
    print(f"加载模型：{model_path} / device={device} / compute_type={compute_type}")
    if hotwords:
        print(f"热词：{'、'.join(hotwords)}")
    model = WhisperModel(model_path, device=device, compute_type=compute_type,
                         download_root=str(MODEL_DIR))

    transcribe_options = {
        "language": args.language,
        "vad_filter": True,
        "vad_parameters": {"min_silence_duration_ms": args.min_silence_ms},
    }
    if hotwords:
        # faster-whisper 的 hotwords 参数按字符串处理，列表需拼成空格分隔
        transcribe_options["hotwords"] = " ".join(hotwords)
    if args.initial_prompt:
        transcribe_options["initial_prompt"] = args.initial_prompt

    started = time.perf_counter()
    try:
        segments, info = model.transcribe(str(audio), **transcribe_options)
    except TypeError as error:
        if hotwords and "hotwords" in str(error):
            print("当前 faster-whisper 版本不支持 hotwords 参数。\n"
                  "请升级：D:\\miniconda3\\envs\\yolov8\\python.exe -m pip install -U faster-whisper",
                  file=sys.stderr)
            return 4
        raise

    records: list[dict] = []
    for index, segment in enumerate(segments, start=1):
        text = to_simplified(segment.text.strip(), args.simplify)
        if not text or is_hallucination(text):
            continue
        records.append({
            "seg_id": f"seg_{index:03d}",
            "start": round(float(segment.start), 3),
            "end": round(float(segment.end), 3),
            "text": text,
            "speaker": None,
            "audio_id": audio.stem,
        })
    elapsed = time.perf_counter() - started

    duration = getattr(info, "duration", None) or wav_duration_seconds(audio)
    payload = build_payload(audio, records, args, device, compute_type, duration,
                            wav_sample_rate(audio), elapsed, hotwords)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    rtf = payload["timing"]["rtf"]
    rtf_text = f"{rtf:.2f}" if rtf is not None else "N/A"
    print("-" * 68)
    print(f"片段数：{len(records)}    音频时长：{duration} 秒    "
          f"处理耗时：{elapsed:.2f} 秒    RTF：{rtf_text}")
    print(f"已保存：{args.output}")
    print("-" * 68)

    if not records:
        print("没有识别到语音片段：请检查音频是否含人声，或调低 --min-silence-ms。")
        return 0

    print("前 3 条片段（回听核对起点与文字）：")
    for record in records[:3]:
        print(f"{record['seg_id']}  {record['start']:7.2f}s -> {record['end']:7.2f}s  {record['text']}")
    if len(records) < 3:
        print(f"（本次只有 {len(records)} 条片段）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
