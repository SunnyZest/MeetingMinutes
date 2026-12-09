"""读取音频 -> faster-whisper 转录 -> 保存 transcript.json -> 打印前 3 条片段。

用法（PowerShell）：
    .\\.venv\\Scripts\\python.exe transcribe.py --audio 你的录音.wav

    # 不指定 --audio 时，优先从 data/raw 里挑体积最大的音频（wav/m4a/mp3 等）
    .\\.venv\\Scripts\\python.exe transcribe.py

    # 加入领域热词（A/B 对照的 B 组）
    .\\.venv\\Scripts\\python.exe transcribe.py --audio 会议.wav --hotwords "小岚,南侧风扇,预加重"

依赖：
    pip install faster-whisper
    # 可选 GPU 轻量运行库（无需 PyTorch）：
    pip install nvidia-cublas-cu12 nvidia-cudnn-cu12 nvidia-cuda-nvrtc-cu12

首次运行会把模型下载到 ./models 目录。GPU 可用时自动选 cuda + float16，
否则退回 cpu + int8；若显存或内存不足，用 --model base 或 --compute-type int8。
Windows 上会自动把 nvidia CUDA 运行库与 torch/lib（如存在）加入 DLL 搜索路径，
避免 cublas64_12.dll / cudnn 找不到而误退回 CPU 或运行时崩溃。
"""

from __future__ import annotations

import argparse
import ctypes
import importlib
import json
import os
import re
import site
import sys
import time
import wave
from pathlib import Path

from common import atomic_write_json
from zh_text import available as zh_available
from zh_text import to_simplified

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = SCRIPT_DIR.parent
MODEL_DIR = SCRIPT_DIR / "models"
DEFAULT_OUTPUT = SCRIPT_DIR / "outputs" / "transcript" / "transcript.json"

# 保持 Windows os.add_dll_directory 返回的句柄不被 GC 回收，否则搜索目录会被移除
_CUDA_DLL_HANDLES: list[object] = []
_REGISTERED_CUDA_DIRS: set[str] = set()


def normalize_loudness(samples, target_db: float = -25.0):
    """把整段音频的 RMS 拉到目标电平。

    不同录音的采集电平能差 20 dB（AliMeeting 远场某场 RMS -48 dBFS、另一场 -45 dBFS，
    而现场录音常在 -25 dBFS），电平过低时 VAD 与解码都更容易漏字。
    """
    import numpy as np

    if samples is None or len(samples) == 0:
        return samples
    rms = float(np.sqrt(np.mean(np.square(samples))))
    if rms <= 1e-8:
        return samples
    gain = (10 ** (target_db / 20.0)) / rms
    output = samples * gain
    peak = float(np.max(np.abs(output)))
    if peak > 0.99:
        output = output * (0.99 / peak)
    return output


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


# 强幻觉模式：几乎只出现在视频字幕/片尾的无歧义噪声串，任何置信度都过滤
STRONG_HALLUCINATION_PATTERNS = (
    "字幕by", "字幕由", "字幕提供", "字幕制作", "字幕组", "中文字幕", "amara.org",
    "感谢观看", "谢谢观看", "谢谢收看", "未完待续",
    "明镜与点点", "ming pao",
)

# 弱幻觉模式：正常会议也可能说到（如“订阅制”“转发邮件”），仅在短句且低置信/精确片尾短语时过滤
WEAK_HALLUCINATION_PATTERNS = (
    "订阅", "点赞", "转发", "收看", "subscribe", "本视频", "视频来源",
)

EXACT_WEAK_HALLUCINATIONS = frozenset({
    "请订阅", "订阅频道", "请订阅频道", "点赞转发", "请点赞", "点赞订阅",
    "请点赞订阅", "点赞评论转发", "感谢收看", "欢迎收看", "请转发",
    "订阅", "点赞", "转发", "收看", "subscribe",
})

# 兼容旧引用
HALLUCINATION_PATTERNS = STRONG_HALLUCINATION_PATTERNS + WEAK_HALLUCINATION_PATTERNS

_PUNCT_RE = re.compile(r"[\s，。！？、,.!?;；:：\"'“”‘’（）()\[\]【】\-—~～]+")


def is_hallucination(
    text: str,
    avg_logprob: float | None = None,
    no_speech_prob: float | None = None,
    compression_ratio: float | None = None,
) -> bool:
    """判断是不是典型的 Whisper 幻觉输出。

    将无歧义字幕/片尾模式（强模式）与日常会议可能出现的词（弱模式）分离，
    避免把“订阅制方案”“转发邮件”这类正常发言误杀。
    """
    normalized = str(text or "").strip().lower()
    if not normalized:
        return True
    if any(pattern in normalized for pattern in STRONG_HALLUCINATION_PATTERNS):
        return True
    # 同一两个字反复堆出来的，如"零零零零零零零零"
    compact = _PUNCT_RE.sub("", normalized)
    if not compact:
        return True
    if len(compact) >= 8 and len(set(compact)) <= 2:
        return True

    if any(pattern in normalized for pattern in WEAK_HALLUCINATION_PATTERNS):
        if len(compact) <= 12:
            if compact in EXACT_WEAK_HALLUCINATIONS:
                return True
            low_confidence = (
                (avg_logprob is not None and avg_logprob < -0.7)
                or (no_speech_prob is not None and no_speech_prob > 0.6)
                or (compression_ratio is not None and compression_ratio > 2.2)
            )
            if low_confidence:
                return True
    return False


INSTALL_HINT = """未安装 faster-whisper，无法进行识别。

安装命令：
    .\\.venv\\Scripts\\python.exe -m pip install faster-whisper

如需轻量 CUDA GPU 推理（无需安装 PyTorch）：
    uv pip install --python .venv\\Scripts\\python.exe nvidia-cublas-cu12 nvidia-cudnn-cu12 nvidia-cuda-nvrtc-cu12
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="读 WAV -> ASR -> transcript.json")
    parser.add_argument("--engine", choices=["whisper", "sensevoice"], default="whisper",
                        help="识别引擎：whisper（默认）或 sensevoice（中文专用，纯 CPU）")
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
    parser.add_argument("--normalize-loudness", dest="normalize_loudness",
                        action="store_true", default=True,
                        help="整段音量归一化到 -25 dBFS，默认开启")
    parser.add_argument("--no-normalize-loudness", dest="normalize_loudness",
                        action="store_false",
                        help="保持原始音量（对比实验用）")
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


def _candidate_cuda_dll_dirs() -> list[Path]:
    """收集 nvidia-*-cu12 与 torch/lib 下的 CUDA DLL 目录。"""
    candidates: list[Path] = []
    seen: set[str] = set()

    def add(path: Path) -> None:
        try:
            if not path.is_dir():
                return
            key = str(path.resolve()).lower()
        except OSError:
            return
        if key not in seen:
            seen.add(key)
            candidates.append(path.resolve())

    # 1. 显式探测 nvidia 子包（cublas / cudnn / cuda_runtime / cuda_nvrtc）
    for mod_name in ("nvidia.cublas", "nvidia.cudnn", "nvidia.cuda_runtime", "nvidia.cuda_nvrtc"):
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        for location in getattr(mod, "__path__", []) or []:
            base = Path(location)
            add(base / "bin")
            add(base / "lib")

    # 2. 扫描 site-packages/nvidia/*/bin（兜底命名空间包未命中场景）
    site_roots: list[Path] = []
    try:
        site_roots.extend(Path(p) for p in site.getsitepackages())
    except Exception:
        pass
    site_roots.append(Path(sys.prefix) / "Lib" / "site-packages")
    for root in site_roots:
        nvidia_root = root / "nvidia"
        if nvidia_root.is_dir():
            for child in sorted(nvidia_root.iterdir()):
                if child.is_dir():
                    add(child / "bin")
                    add(child / "lib")

    # 3. 如果环境同时安装了 PyTorch，也兼容 torch/lib
    try:
        import torch  # type: ignore

        add(Path(torch.__file__).resolve().parent / "lib")
    except Exception:
        pass

    return candidates


def register_cuda_dlls() -> list[Path]:
    """Windows 下将 nvidia/*/bin 与 torch/lib 加入 DLL 搜索路径并持久化句柄。"""
    if sys.platform != "win32":
        return []
    registered: list[Path] = []
    current_parts = os.environ.get("PATH", "").split(os.pathsep)
    current_lower = {p.lower() for p in current_parts if p}

    for dll_dir in _candidate_cuda_dll_dirs():
        key = str(dll_dir).lower()
        if key not in current_lower:
            os.environ["PATH"] = str(dll_dir) + os.pathsep + os.environ.get("PATH", "")
            current_lower.add(key)
        if key not in _REGISTERED_CUDA_DIRS:
            try:
                handle = os.add_dll_directory(str(dll_dir))
                _CUDA_DLL_HANDLES.append(handle)
            except (AttributeError, OSError):
                pass
            _REGISTERED_CUDA_DIRS.add(key)
        registered.append(dll_dir)
    return registered


# 向后兼容旧函数名
register_torch_cuda_dlls = register_cuda_dlls


def _can_load_dll(names: tuple[str, ...]) -> bool:
    """只要候选 DLL 列表中有一个能被 ctypes 加载即视为可用。"""
    if sys.platform != "win32":
        return True
    for name in names:
        try:
            ctypes.WinDLL(name)
            return True
        except OSError:
            continue
    return False


def cuda_available() -> bool:
    """检查 CTranslate2 CUDA 设备及必需的 cuBLAS/cuDNN DLL 是否都真实可用。"""
    register_cuda_dlls()
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() <= 0:
            return False
    except Exception:
        return False

    if sys.platform == "win32":
        if not _can_load_dll(("cublas64_12.dll",)):
            return False
        if not _can_load_dll(("cudnn_ops64_9.dll", "cudnn64_9.dll", "cudnn_ops_infer64_8.dll")):
            return False
    return True


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    return "cuda" if cuda_available() else "cpu"


def resolve_compute_type(requested: str, device: str) -> str:
    if requested != "auto":
        return requested
    if device != "cuda":
        return "int8"
    # 自适应各代 NVIDIA 显卡：RTX 20+ 优先 float16，老卡（如 GTX 10 系不支持高效 float16）自动降级
    try:
        import ctranslate2

        supported = set(ctranslate2.get_supported_compute_types("cuda"))
        for candidate in ("float16", "int8_float32", "int8", "float32"):
            if candidate in supported:
                return candidate
    except Exception:
        pass
    return "float16"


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

    if args.engine == "sensevoice":
        if args.hotwords:
            print("SenseVoice 不支持 --hotwords，已忽略（用 --engine whisper 做热词实验）",
                  file=sys.stderr)
        from asr_sensevoice import transcribe as sensevoice_transcribe

        return sensevoice_transcribe(audio, args.output, args.language)

    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print(INSTALL_HINT, file=sys.stderr)
        return 3

    register_cuda_dlls()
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
    audio_input = str(audio)
    if args.normalize_loudness:
        try:
            from faster_whisper import decode_audio

            audio_input = normalize_loudness(decode_audio(str(audio), sampling_rate=16000))
        except Exception:
            # 解码失败时把原始路径交给 whisper 自己处理：
            # 一是保持单测里 mock 掉 transcribe 的用法可用，二是让真正的格式错误由 whisper 报出
            audio_input = str(audio)
    try:
        segments, info = model.transcribe(audio_input, **transcribe_options)
    except TypeError as error:
        if hotwords and "hotwords" in str(error):
            print("当前 faster-whisper 版本不支持 hotwords 参数。\n"
                  "请升级：uv pip install --python .venv\\Scripts\\python.exe -U faster-whisper",
                  file=sys.stderr)
            return 4
        raise

    records: list[dict] = []
    for segment in segments:
        text = to_simplified(segment.text.strip(), args.simplify)
        avg_logprob = getattr(segment, "avg_logprob", None)
        no_speech_prob = getattr(segment, "no_speech_prob", None)
        compression_ratio = getattr(segment, "compression_ratio", None)
        if not text or is_hallucination(
            text,
            avg_logprob=avg_logprob,
            no_speech_prob=no_speech_prob,
            compression_ratio=compression_ratio,
        ):
            continue
        records.append({
            "seg_id": f"seg_{len(records) + 1:03d}",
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

    atomic_write_json(args.output, payload)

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
