"""用 SenseVoice（sherpa-onnx 运行时）做中文识别，产出与 transcribe.py 相同格式的 transcript.json。

用途：和 faster-whisper 做同数据对照，验证「换中文专用 ASR 能降多少 CER」。

用法：
    ./.venv/Scripts/python.exe asr_sensevoice.py --audio data/raw/meeting_01.wav --output /tmp/sv.json

不依赖 torch：模型走 ONNX Runtime，与主链路的 ctranslate2 并存。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import sherpa_onnx

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "sensevoice"
DEFAULT_MODEL = MODEL_DIR / "model.int8.onnx"
DEFAULT_TOKENS = MODEL_DIR / "tokens.txt"
DEFAULT_VAD = MODEL_DIR / "silero_vad.onnx"

SAMPLE_RATE = 16000


def load_audio(path: Path) -> np.ndarray:
    import wave

    with wave.open(str(path)) as handle:
        if handle.getnchannels() != 1 or handle.getframerate() != SAMPLE_RATE:
            raise ValueError(f"需要 16 kHz 单声道 wav：{path}")
        raw = handle.readframes(handle.getnframes())
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    # 与 transcribe.py 用同一套音量归一化，保证两边对比只差在模型上
    from transcribe import normalize_loudness

    return normalize_loudness(samples)


def build_vad() -> sherpa_onnx.VoiceActivityDetector:
    config = sherpa_onnx.VadModelConfig()
    config.silero_vad.model = str(DEFAULT_VAD)
    config.silero_vad.threshold = 0.5
    config.silero_vad.min_silence_duration = 0.5
    config.silero_vad.min_speech_duration = 0.25
    config.silero_vad.max_speech_duration = 15.0
    config.sample_rate = SAMPLE_RATE
    return sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=120)


def transcribe(audio: Path, output: Path, language: str = "zh",
               model: Path | None = None, tokens: Path | None = None) -> int:
    """SenseVoice 识别主入口，transcribe.py --engine sensevoice 与 CLI 共用。"""
    audio = Path(audio)
    output = Path(output)
    model = Path(model or DEFAULT_MODEL)
    tokens = Path(tokens or DEFAULT_TOKENS)
    if not model.is_file():
        print(f"模型不存在：{model}", file=sys.stderr)
        return 2

    recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(model),
        tokens=str(tokens),
        num_threads=2,
        language=language,
        use_itn=True,
    )
    vad = build_vad()
    samples = load_audio(audio)

    started = time.perf_counter()
    segments: list[dict] = []
    block = 512
    for offset in range(0, len(samples), block):
        vad.accept_waveform(samples[offset:offset + block])
        while not vad.empty():
            speech = vad.front
            begin = speech.start / SAMPLE_RATE
            wave_data = np.array(speech.samples, dtype=np.float32)
            vad.pop()
            if wave_data.size < SAMPLE_RATE * 0.2:
                continue
            stream = recognizer.create_stream()
            stream.accept_waveform(SAMPLE_RATE, wave_data)
            recognizer.decode_stream(stream)
            text = (stream.result.text or "").strip()
            if not text:
                continue
            segments.append({
                "seg_id": f"seg_{len(segments) + 1:04d}",
                "start": round(begin, 2),
                "end": round(begin + wave_data.size / SAMPLE_RATE, 2),
                "text": text,
                "speaker": None,
                "audio_id": audio.stem,
            })
    vad.flush()
    while not vad.empty():
        speech = vad.front
        begin = speech.start / SAMPLE_RATE
        wave_data = np.array(speech.samples, dtype=np.float32)
        vad.pop()
        if wave_data.size < SAMPLE_RATE * 0.2:
            continue
        stream = recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, wave_data)
        recognizer.decode_stream(stream)
        text = (stream.result.text or "").strip()
        if text:
            segments.append({
                "seg_id": f"seg_{len(segments) + 1:04d}",
                "start": round(begin, 2),
                "end": round(begin + wave_data.size / SAMPLE_RATE, 2),
                "text": text,
                "speaker": None,
                "audio_id": audio.stem,
            })

    elapsed = time.perf_counter() - started
    duration = len(samples) / SAMPLE_RATE
    payload = {
        "audio": {"audio_id": audio.stem, "path": str(audio),
                  "duration_s": round(duration, 3), "sample_rate_hz": SAMPLE_RATE},
        "config": {"model": "sensevoice-small-int8", "device": "cpu", "compute_type": "int8",
                   "language": language, "vad": "silero"},
        "segments": segments,
        "timing": {"processing_seconds": round(elapsed, 3),
                   "rtf": round(elapsed / duration, 4) if duration else None},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"片段数：{len(segments)}    音频时长：{duration:.1f} 秒    "
          f"处理耗时：{elapsed:.2f} 秒    RTF：{elapsed / duration:.3f}")
    print(f"已保存：{output}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="SenseVoice 识别")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--tokens", type=Path, default=DEFAULT_TOKENS)
    parser.add_argument("--language", default="zh")
    args = parser.parse_args()
    return transcribe(args.audio, args.output, args.language, args.model, args.tokens)


if __name__ == "__main__":
    raise SystemExit(main())
