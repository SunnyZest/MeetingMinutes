"""实时采集 + 流式端点检测（Silero VAD / 双门限能量）+ Whisper / SenseVoice 出句 + 增量纪要调度。

用法（PowerShell）：

    # 真实麦克风，自动选默认输入设备（默认 faster-whisper）
    .\\.venv\\Scripts\\python.exe live_worker.py --summary-mode api

    # 使用 SenseVoice 中文专用引擎（纯 CPU、无需 GPU）
    .\\.venv\\Scripts\\python.exe live_worker.py --engine sensevoice --summary-mode api

    # 先看有哪些输入设备
    .\\.venv\\Scripts\\python.exe live_worker.py --list-devices

    # 指定设备、热词与 VAD 模式
    .\\.venv\\Scripts\\python.exe live_worker.py --input-device 1 --session-id demo_01 --vad-mode auto --hotwords "研讨会,目标人群"

    # 不用麦克风，用已有音频回放验证整条链路
    .\\.venv\\Scripts\\python.exe live_worker.py --input-wav data\\raw\\meeting_01.wav --no-throttle

设计说明：
    1. 采集与识别都在本进程内，界面只读 JSON，沿用离线链路的产物约定。
    2. 支持 faster-whisper 与 SenseVoice（sherpa-onnx）两种实时识别引擎。
    3. 支持 Silero ONNX 流式 VAD（512 采样 / 32 ms 滑窗，保持 LSTM 状态）与传统双门限能量 VAD，
       默认 --vad-mode auto 优先启用 Silero，不可用时自动退回能量双门限。
    4. 麦克风设备不支持 16 kHz 时自动按设备原生采样率采集并实时重采样至 16 kHz。
    5. 长句接近 max_utterance_s 时在末尾 2.5 秒窗口内寻找低能量谷底软切分，避免截断词句。
    6. 停止录音时自动刷出未结束尾句；终稿全量纪要阻塞等待正在进行的增量纪要，不再被跳过。
    7. 所有 JSON 状态与产物通过 common.atomic_write_json（按路径加锁 + 唯一临时文件）并发安全落盘。
"""

from __future__ import annotations

import argparse
import os
import queue
import re
import subprocess
import sys
import threading
import time
import wave
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

from common import atomic_write_json, load_json_safe
from zh_text import available as zh_available
from zh_text import to_simplified

SCRIPT_DIR = Path(__file__).resolve().parent
LIVE_ROOT = SCRIPT_DIR / "outputs" / "live"
AUDIO_ROOT = SCRIPT_DIR / "data" / "raw" / "live"
SUMMARY_SCRIPT = SCRIPT_DIR / "live_summary.py"

SAMPLE_RATE = 16000
BLOCK_SAMPLES = 480              # 30 ms
FRAME_SAMPLES = 400              # 25 ms
HOP_SAMPLES = 160                # 10 ms
HOP_MS = HOP_SAMPLES / SAMPLE_RATE * 1000

SILERO_CHUNK_SAMPLES = 512       # 32 ms @ 16 kHz
SILERO_CONTEXT_SAMPLES = 64
SILERO_ENTER_THRESHOLD = 0.50
SILERO_EXIT_THRESHOLD = 0.35
SILERO_HANGOVER_CHUNKS = 6       # ~192 ms

SPEECH_ENTER_RATIO = 0.35        # 进入语音：噪声底 + 0.35 × 动态范围
SPEECH_EXIT_RATIO = 0.15         # 退出语音：噪声底 + 0.15 × 动态范围
HANGOVER_FRAMES = 15             # 退出后保持 150 ms
ZCR_MAX = 0.60                   # 高过零率且能量不高时视为噪声
MIN_SPREAD = 0.5                 # 动态范围小于此值视为静音
MIN_ABS_LOG_ENERGY = -7.5        # 帧能量绝对下限（log10 均方），约 -75 dBFS
MIN_ACTIVE_FRAMES = 8            # 至少 80 ms 的有效高能帧
MIN_SPEECH_MS = 300              # 短于此值不送去识别
NOISE_WINDOW_S = 8.0             # 噪声底与局部峰值的统计窗口
NOISE_REFRESH_FRAMES = 5         # 每 50 ms 重算一次阈值
PREROLL_S = 0.25                 # 语音起点前多留一点，避免吃掉字头
SOFT_SPLIT_WINDOW_S = 2.5        # 逼近 max_utterance_s 时在最后 2.5 秒寻找能量谷底切分
HISTORY_S = 25.0                 # 环形音频历史，需大于 max_utterance + preroll

INSTALL_HINT = """未安装 sounddevice，无法采集麦克风。

安装命令：
    .\\.venv\\Scripts\\python.exe -m pip install sounddevice
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="实时语音识别 + 增量纪要")
    parser.add_argument("--session-id", default=None, help="会话编号，默认按时间戳生成")
    parser.add_argument("--session-dir", type=Path, default=None, help="会话输出目录")
    parser.add_argument("--audio-dir", type=Path, default=None,
                        help="录音存放目录，默认 data/raw/live/")
    parser.add_argument("--input-wav", type=Path, default=None,
                        help="不用麦克风，改用音频文件回放验证链路")
    parser.add_argument("--no-throttle", action="store_true",
                        help="配合 --input-wav，按文件速度而不是实时速度送入")
    parser.add_argument("--input-device", default=None, help="输入设备序号或名称片段")
    parser.add_argument("--list-devices", action="store_true", help="列出输入设备后退出")
    parser.add_argument("--engine", choices=["whisper", "sensevoice"], default="whisper",
                        help="实时识别引擎：whisper（默认）或 sensevoice（中文专用，纯 CPU）")
    parser.add_argument("--model", default="small", help="faster-whisper 模型，默认 small（sensevoice 模式可省略）")
    parser.add_argument("--language", default="zh")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--compute-type", dest="compute_type", default="auto")
    parser.add_argument("--beam-size", dest="beam_size", type=int, default=1,
                        help="实时场景建议 1，牺牲少量精度换延迟")
    parser.add_argument("--hotwords", default="",
                        help="领域热词，用逗号分隔，例如：小岚,南侧风扇,预加重")
    parser.add_argument("--initial-prompt", dest="initial_prompt", default="",
                        help="识别提示词，可引导简体中文与专名")
    parser.add_argument("--vad-mode", dest="vad_mode", choices=["auto", "silero", "energy"],
                        default="auto", help="端点检测模式：auto（优先 Silero）/ silero / energy")
    parser.add_argument("--max-utterance-s", dest="max_utterance_s", type=float, default=15.0,
                        help="单句最长秒数，逼近上限时自动寻谷底软切分")
    parser.add_argument("--min-speech-db", dest="min_speech_db", type=float, default=-60.0,
                        help="整句电平低于此值（dBFS）视为静音丢弃，默认 -60")
    parser.add_argument("--debug", action="store_true", help="打印识别置信度等调试信息")
    parser.add_argument("--simplify", action="store_true", default=True,
                        help="把繁体输出转成简体，默认开启")
    parser.add_argument("--no-simplify", dest="simplify", action="store_false",
                        help="保留模型原始输出，不做繁简转换")
    parser.add_argument("--normalize-loudness", dest="normalize_loudness",
                        action="store_true", default=True,
                        help="送入 ASR 前对单句做自适应电平归一化（目标 -25 dBFS，最大增益 +20 dB），默认开启")
    parser.add_argument("--no-normalize-loudness", dest="normalize_loudness",
                        action="store_false",
                        help="关闭单句自适应电平归一化")
    parser.add_argument("--summary-mode", dest="summary_mode", choices=["api", "ollama", "rule", "off"],
                        default="api", help="增量纪要方式，默认 api")
    parser.add_argument("--summary-every-segments", dest="summary_every_segments", type=int,
                        default=6, help="每新增多少条片段触发一次纪要")
    parser.add_argument("--summary-every-seconds", dest="summary_every_seconds", type=float,
                        default=45.0, help="或每新增多少秒语音触发一次纪要")
    parser.add_argument("--final-summary", dest="final_summary", action="store_true",
                        help="结束时做一次全量终稿")
    parser.add_argument("--no-final-summary", dest="final_summary", action="store_false")
    parser.set_defaults(final_summary=True)
    return parser.parse_args()


def parse_hotwords_arg(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [item.strip() for item in re.split(r"[,，;；]", str(raw)) if item.strip()]


def normalize_utterance(
    audio: np.ndarray,
    *,
    target_db: float = -25.0,
    max_gain_db: float = 20.0,
    min_rms: float = 1e-6,
) -> np.ndarray:
    """对单句语音做限幅自适应电平归一化，提升远场/轻声麦克风识别率且避免放大纯底噪。"""
    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    if samples.size == 0:
        return samples
    rms = float(np.sqrt(np.mean(np.square(samples.astype(np.float64)))))
    if rms < min_rms:
        return samples
    target_rms = 10.0 ** (target_db / 20.0)
    max_gain = 10.0 ** (max_gain_db / 20.0)
    gain = min(max_gain, target_rms / rms)
    scaled = (samples.astype(np.float64) * gain)
    peak = float(np.max(np.abs(scaled)))
    if peak > 0.99:
        scaled *= 0.99 / peak
    return scaled.astype(np.float32)


class StreamingResampler:
    """带跨块滤波器状态与分数相位累加器的流式重采样器（纯 NumPy）。

    解决按 30 ms 块独立重采样带来的两个问题：
    1. 保留抗混叠 Sinc FIR 滤波器的跨块历史，消除块边界咔哒声/不连续。
    2. 维护连续分数采样相位，消除 44.1 kHz -> 16 kHz 等非整数倍采样率长录下的累计时间漂移。
    """

    def __init__(self, src_rate: int, dst_rate: int = SAMPLE_RATE) -> None:
        self.src_rate = int(src_rate)
        self.dst_rate = int(dst_rate)
        self._step = self.src_rate / float(self.dst_rate) if self.dst_rate > 0 else 1.0
        self._kernel: np.ndarray | None = None
        self._taps = 0
        self._fir_tail: np.ndarray | None = None
        self._interp_buf = np.zeros(0, dtype=np.float64)
        self._phase = 0.0

        if self.src_rate > self.dst_rate > 0:
            ratio = self.src_rate / float(self.dst_rate)
            taps = max(9, int(round(8.0 * ratio)) | 1)
            half = taps // 2
            n = np.arange(-half, half + 1, dtype=np.float64)
            cutoff = 0.45 * self.dst_rate / float(self.src_rate)
            kernel = np.sinc(2.0 * cutoff * n) * np.hanning(taps)
            kernel_sum = float(np.sum(kernel))
            if kernel_sum > 1e-12:
                self._kernel = kernel / kernel_sum
                self._taps = taps

    def process(self, block: np.ndarray) -> np.ndarray:
        arr = np.asarray(block, dtype=np.float32).reshape(-1)
        if arr.size == 0 or self.src_rate <= 0 or self.dst_rate <= 0 or self.src_rate == self.dst_rate:
            return arr

        data = arr.astype(np.float64, copy=False)
        if self._kernel is not None and self._taps > 1:
            if self._fir_tail is None:
                self._fir_tail = np.full(self._taps - 1, float(data[0]), dtype=np.float64)
            combined = np.concatenate([self._fir_tail, data])
            filtered = np.convolve(combined, self._kernel, mode="valid")
            self._fir_tail = combined[-(self._taps - 1):].copy()
        else:
            filtered = data

        buf = np.concatenate([self._interp_buf, filtered]) if self._interp_buf.size else filtered
        max_pos = buf.size - 1
        if max_pos < 0 or self._phase > max_pos:
            self._interp_buf = buf.copy()
            return np.zeros(0, dtype=np.float32)

        count = int(np.floor((max_pos - self._phase) / self._step)) + 1
        positions = np.minimum(self._phase + np.arange(count, dtype=np.float64) * self._step, float(max_pos))
        idx = np.floor(positions).astype(np.int64)
        frac = positions - idx
        idx1 = np.minimum(idx + 1, max_pos)
        out = (buf[idx] * (1.0 - frac) + buf[idx1] * frac).astype(np.float32)

        next_phase = self._phase + count * self._step
        drop = min(buf.size, int(np.floor(next_phase)))
        self._interp_buf = buf[drop:].copy()
        self._phase = next_phase - drop
        return out


def resample_audio(block: np.ndarray, src_rate: int, dst_rate: int = SAMPLE_RATE) -> np.ndarray:
    """将单块单声道音频从 src_rate 重采样至 dst_rate（兼容无状态调用）。"""
    arr = np.asarray(block, dtype=np.float32).reshape(-1)
    if arr.size == 0 or src_rate <= 0 or dst_rate <= 0 or src_rate == dst_rate:
        return arr
    if arr.size == 1:
        out_len = max(1, int(round(dst_rate / float(src_rate))))
        return np.full(out_len, arr[0], dtype=np.float32)
    return StreamingResampler(src_rate, dst_rate).process(arr)


def find_soft_split_sample(
    audio_window: np.ndarray,
    window_start_sample: int,
    *,
    sample_rate: int = SAMPLE_RATE,
    frame_samples: int = FRAME_SAMPLES,
    hop_samples: int = HOP_SAMPLES,
) -> int:
    """在末尾窗口内搜索能量最低的局部停顿谷底采样点，用于软切分长句。"""
    window = np.asarray(audio_window, dtype=np.float64).reshape(-1)
    end_sample = window_start_sample + int(window.size)
    if window.size < frame_samples + hop_samples:
        return end_sample

    total = 1 + (window.size - frame_samples) // hop_samples
    if total < 3:
        return end_sample

    offsets = np.arange(frame_samples)
    starts = np.arange(total) * hop_samples
    frames = window[starts[:, None] + offsets[None, :]]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)

    # 5 帧（~50ms）平滑，避免单个过零点被误判为停顿
    smooth_len = min(5, rms.size)
    kernel = np.ones(smooth_len, dtype=np.float64) / smooth_len
    smoothed = np.convolve(rms, kernel, mode="same")

    min_idx = int(np.argmin(smoothed))
    min_val = float(smoothed[min_idx])
    median_val = float(np.median(smoothed))

    # 若谷底能量显著低于窗口中位数（存在真实停顿/词间间隙），则在谷底处切分
    if median_val > 1e-9 and min_val < 0.75 * median_val:
        split = window_start_sample + min_idx * hop_samples + frame_samples // 2
        # 防止切点过贴近窗口起点或终点（保留至少 0.1s 余量）
        margin = int(0.1 * sample_rate)
        return max(window_start_sample + margin, min(end_sample - margin, split))
    return end_sample


def resolve_device_arg(raw: str | None):
    """把 --input-device 的数字或名称片段解析成 sounddevice 能用的值。"""
    import sounddevice as sd

    if raw is None or raw == "":
        return None
    text = str(raw).strip()
    if text.isdigit():
        return int(text)
    lowered = text.lower()
    for index, device in enumerate(sd.query_devices()):
        if device.get("max_input_channels", 0) < 1:
            continue
        if lowered in str(device.get("name", "")).lower():
            return index
    raise SystemExit(f"没有匹配到输入设备：{text}，用 --list-devices 查看可用序号。")


PSEUDO_DEVICES = ("声音映射器", "Sound Mapper", "主声音捕获", "Primary Sound", "主声音驱动程序")


def pick_default_device() -> int | None:
    """默认设备经常是"Microsoft 声音映射器"这类虚拟设备，采到的是静音。

    所以先看系统默认值，是虚拟设备就往后找一个真实输入设备。
    """
    import sounddevice as sd

    devices = sd.query_devices()

    def usable(index: int) -> bool:
        return 0 <= index < len(devices) and devices[index].get("max_input_channels", 0) > 0

    def pseudo(index: int) -> bool:
        name = str(devices[index].get("name", ""))
        return any(key in name for key in PSEUDO_DEVICES)

    default = sd.default.device[0]
    if usable(default) and not pseudo(default):
        return int(default)
    for index in range(len(devices)):
        if usable(index) and not pseudo(index):
            return index
    return int(default) if usable(default) else None


def print_devices() -> None:
    import sounddevice as sd

    for index, device in enumerate(sd.query_devices()):
        if device.get("max_input_channels", 0) < 1:
            continue
        default = " (默认)" if index == sd.default.device[0] else ""
        print(f"{index:>3}  {device['name']}{default}  in={device['max_input_channels']} "
              f"@{int(device['default_samplerate'])} Hz")


class StreamingVAD:
    """滑动窗口版双门限端点检测（能量 + 过零率）。"""

    def __init__(self) -> None:
        self.window = max(1, int(NOISE_WINDOW_S * 1000 / HOP_MS))
        self.energies: deque[float] = deque(maxlen=self.window)
        self.frame_index = -1
        self.active = False
        self.start_frame = 0
        self.hangover = 0
        self.enter = float("inf")
        self.exit = float("inf")
        self._refresh_countdown = 0

    def _refresh(self) -> None:
        if len(self.energies) < 30:
            self.enter = self.exit = float("inf")
            return
        values = np.fromiter(self.energies, dtype=np.float64, count=len(self.energies))
        noise = float(np.percentile(values, 10))
        peak = float(np.percentile(values, 95))
        spread = peak - noise
        if spread < MIN_SPREAD:
            self.enter = self.exit = float("inf")
            return
        self.enter = noise + SPEECH_ENTER_RATIO * spread
        self.exit = noise + SPEECH_EXIT_RATIO * spread

    def push(self, energy: float, zcr: float) -> tuple[str, int, int] | None:
        """喂一帧，返回 ('start', frame, frame) 或 ('end', start_frame, end_frame)。"""
        self.frame_index += 1
        self.energies.append(energy)
        self._refresh_countdown -= 1
        if self._refresh_countdown <= 0:
            self._refresh()
            self._refresh_countdown = NOISE_REFRESH_FRAMES

        noisy = zcr > ZCR_MAX
        if not self.active:
            if energy >= self.enter and energy >= MIN_ABS_LOG_ENERGY and not noisy:
                self.active = True
                self.start_frame = self.frame_index
                self.hangover = 0
                return ("start", self.start_frame, self.start_frame)
            return None

        if energy >= self.exit and not noisy:
            self.hangover = 0
            return None

        self.hangover += 1
        if self.hangover < HANGOVER_FRAMES:
            return None

        end_frame = self.frame_index - self.hangover + 1
        self.active = False
        self.hangover = 0
        return ("end", self.start_frame, end_frame)

    @property
    def active_start_sample(self) -> int:
        return self.start_frame * HOP_SAMPLES

    @property
    def current_sample(self) -> int:
        return max(0, self.frame_index + 1) * HOP_SAMPLES + FRAME_SAMPLES

    def reset_active_start_sample(self, sample_pos: int) -> None:
        self.active = True
        self.start_frame = max(0, int(round(sample_pos / HOP_SAMPLES)))
        self.hangover = 0


class SileroStreamingVAD:
    """流式 Silero VAD 封装（基于 faster-whisper 内置 ONNX 模型，每 512 采样 / 32 ms 推理一次）。"""

    def __init__(
        self,
        model=None,
        *,
        enter_threshold: float = SILERO_ENTER_THRESHOLD,
        exit_threshold: float = SILERO_EXIT_THRESHOLD,
        hangover_chunks: int = SILERO_HANGOVER_CHUNKS,
    ) -> None:
        if model is None:
            from faster_whisper.vad import get_vad_model

            model = get_vad_model()
        self._model = model
        self._session = getattr(model, "session", None)
        self.enter_threshold = enter_threshold
        self.exit_threshold = exit_threshold
        self.hangover_chunks = hangover_chunks

        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros((SILERO_CONTEXT_SAMPLES,), dtype=np.float32)

        self.chunk_index = -1
        self.active = False
        self.start_sample = 0
        self.hangover = 0
        self.last_prob = 0.0

    def _chunk_prob(self, chunk: np.ndarray) -> float:
        arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if arr.size < SILERO_CHUNK_SAMPLES:
            arr = np.pad(arr, (0, SILERO_CHUNK_SAMPLES - arr.size))
        elif arr.size > SILERO_CHUNK_SAMPLES:
            arr = arr[:SILERO_CHUNK_SAMPLES]

        if self._session is not None:
            inp = np.concatenate([self._context, arr]).reshape(1, -1).astype(np.float32, copy=False)
            out, self._h, self._c = self._session.run(
                None,
                {"input": inp, "h": self._h, "c": self._c},
            )
            self._context = arr[-SILERO_CONTEXT_SAMPLES:].copy()
            return float(np.asarray(out).reshape(-1)[0])

        # 兼容无 .session 属性的自定义/Mock 可调用模型
        out = self._model(arr)
        return float(np.asarray(out).reshape(-1)[0])

    def push_chunk(self, chunk: np.ndarray) -> tuple[str, int, int] | None:
        """喂入 512 采样（32 ms @ 16 kHz），返回采样点坐标事件。"""
        self.chunk_index += 1
        prob = self._chunk_prob(chunk)
        self.last_prob = prob

        if not self.active:
            if prob >= self.enter_threshold:
                self.active = True
                self.start_sample = self.chunk_index * SILERO_CHUNK_SAMPLES
                self.hangover = 0
                return ("start", self.start_sample, self.start_sample)
            return None

        if prob >= self.exit_threshold:
            self.hangover = 0
            return None

        self.hangover += 1
        if self.hangover < self.hangover_chunks:
            return None

        end_chunk = self.chunk_index - self.hangover + 1
        end_sample = max(self.start_sample + SILERO_CHUNK_SAMPLES, end_chunk * SILERO_CHUNK_SAMPLES)
        self.active = False
        self.hangover = 0
        return ("end", self.start_sample, end_sample)

    @property
    def active_start_sample(self) -> int:
        return self.start_sample

    @property
    def current_sample(self) -> int:
        return max(0, self.chunk_index + 1) * SILERO_CHUNK_SAMPLES

    def reset_active_start_sample(self, sample_pos: int) -> None:
        self.active = True
        self.start_sample = max(0, int(sample_pos))
        self.hangover = 0


def create_vad(requested_mode: str = "auto") -> tuple[StreamingVAD | SileroStreamingVAD, str]:
    """根据 --vad-mode 初始化 Silero 或能量双门限 VAD。"""
    mode = str(requested_mode or "auto").lower()
    if mode in ("auto", "silero"):
        try:
            vad = SileroStreamingVAD()
            return vad, "silero"
        except Exception as error:
            print(f"[warn] Silero VAD 加载失败，自动退回能量双门限 VAD：{error}", file=sys.stderr)
            return StreamingVAD(), "energy"
    return StreamingVAD(), "energy"


def open_microphone_stream(sd, device: int | None, info: dict, callback):
    """优先以 16 kHz 打开麦克风；失败时退回设备原生采样率并返回实际采样率。"""
    try:
        stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=BLOCK_SAMPLES,
            device=device,
            callback=callback,
        )
        return stream, SAMPLE_RATE
    except Exception as error:
        native_rate = int(round(float(info.get("default_samplerate") or 48000)))
        if native_rate <= 0 or native_rate == SAMPLE_RATE:
            raise
        native_block = max(1, int(round(BLOCK_SAMPLES * native_rate / float(SAMPLE_RATE))))
        print(
            f"[info] 设备不支持 {SAMPLE_RATE} Hz（{error}），改用 {native_rate} Hz 采集并实时重采样至 {SAMPLE_RATE} Hz"
        )
        stream = sd.InputStream(
            samplerate=native_rate,
            channels=1,
            dtype="float32",
            blocksize=native_block,
            device=device,
            callback=callback,
        )
        return stream, native_rate


class LiveSession:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.session_id = args.session_id or datetime.now().strftime("live_%Y%m%d_%H%M%S")
        self.session_dir = (args.session_dir or (LIVE_ROOT / self.session_id)).resolve()
        self.session_dir.mkdir(parents=True, exist_ok=True)

        # 录音是输入而不是产物，按项目约定放 data/raw/live/，
        # 这样回听台的音频下拉和 prepare_data.py 的自检都能直接扫到。
        audio_dir = Path(args.audio_dir).resolve() if args.audio_dir else AUDIO_ROOT
        audio_dir.mkdir(parents=True, exist_ok=True)
        self.audio_path = audio_dir / f"{self.session_id}.wav"
        self.playback_path: Path | None = None
        self.transcript_path = self.session_dir / "transcript_live.json"
        self.minutes_path = self.session_dir / "minutes_live.json"
        self.state_path = self.session_dir / "state.json"
        self.meta_path = self.session_dir / "meta.json"
        self.control_path = self.session_dir / "control.json"

        self.records: list[dict] = []
        self.total_speech_s = 0.0
        self.char_count = 0
        self.last_end = 0.0
        self.capture_blocks = 0
        self.level_rms = 0.0
        self.level_peak = 0.0
        self._last_state_write = 0.0
        self.asr_queue: queue.Queue = queue.Queue()
        self._enqueue_meta: deque[tuple[float, float]] = deque()
        self._enqueue_meta_lock = threading.Lock()
        self.audio_queue: queue.Queue = queue.Queue(maxsize=600)
        self.stop_event = threading.Event()
        self.finished_event = threading.Event()

        self.blocks: deque[tuple[int, np.ndarray]] = deque()
        self.total_samples = 0
        self.pcm_buffer = np.zeros(0, dtype=np.float32)

        requested_vad = getattr(args, "vad_mode", "auto")
        self.vad, self.vad_mode = create_vad(requested_vad)
        self.hotwords = parse_hotwords_arg(getattr(args, "hotwords", ""))
        self.engine = str(getattr(args, "engine", "whisper") or "whisper").lower()
        self.model_label = "sensevoice-small-int8" if self.engine == "sensevoice" else str(args.model)

        self.wav_handle: wave.Wave_write | None = None
        self.wav_lock = threading.Lock()

        self.model = None
        self.device = "cpu"
        self.compute_type = "int8"
        self.input_device_name = "file" if args.input_wav else ""
        self.capture_sample_rate = SAMPLE_RATE
        self.is_hallucination = lambda text, **kwargs: False  # 加载模型时替换成 transcribe 里的实现

        self.summary_lock = threading.Lock()
        self.summary_busy = False
        self.summary_count = 0
        self.last_summary_at: str | None = None
        self.segments_since_summary = 0
        self.speech_since_summary = 0.0
        self.started_at = datetime.now()
        self.started_perf = time.perf_counter()
        self.status = "starting"
        self.last_error: str | None = None
        self.rtf_samples: deque[float] = deque(maxlen=50)
        self.last_decode_s: float | None = None
        self.last_latency_s: float | None = None

    # ---------- 落盘 ----------

    def _atomic_write(self, path: Path, payload: dict) -> None:
        """线程安全的原子写盘：使用 common.atomic_write_json，写失败不中断采集。"""
        try:
            atomic_write_json(path, payload, retries=5, fallback_direct=True)
        except OSError as error:
            print(f"[warn] 写文件失败 {path.name}：{error}", file=sys.stderr)

    def _write_state(self) -> None:
        payload = {
            "status": self.status,
            "pid": os.getpid(),
            "session_id": self.session_id,
            "audio_path": str(self.audio_path),
            "playback_path": str(self.playback_path) if self.playback_path else None,
            "started_at": self.started_at.isoformat(timespec="seconds"),
            "elapsed_s": round(time.perf_counter() - self.started_perf, 1),
            "segment_count": len(self.records),
            "char_count": self.char_count,
            "last_end": round(self.last_end, 3),
            "speech_s": round(self.total_speech_s, 1),
            "capture_s": round(self.total_samples / SAMPLE_RATE, 1),
            "capture_blocks": self.capture_blocks,
            "level_db": round(20 * float(np.log10(max(self.level_rms, 1e-8))), 1),
            "level_peak": round(self.level_peak, 4),
            "vad_mode": self.vad_mode,
            "vad_active": bool(self.vad.active),
            "asr_backlog": self.asr_queue.qsize(),
            "last_decode_s": self.last_decode_s,
            "last_latency_s": self.last_latency_s,
            "engine": self.engine,
            "model": self.model_label,
            "device": self.device,
            "compute_type": self.compute_type,
            "input_device": self.input_device_name,
            "capture_sample_rate": self.capture_sample_rate,
            "hotwords": self.hotwords,
            "summary_mode": self.args.summary_mode,
            "summary_count": self.summary_count,
            "last_summary_at": self.last_summary_at,
            "last_error": self.last_error,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
        self._atomic_write(self.state_path, payload)

    def _heartbeat(self, force: bool = False) -> None:
        """每秒最多写一次状态，让界面能看出采集是否还在推进。"""
        now = time.perf_counter()
        if not force and now - self._last_state_write < 1.0:
            return
        self._last_state_write = now
        self._write_state()

    def _write_transcript(self) -> None:
        mean_rtf = round(float(np.mean(self.rtf_samples)), 4) if self.rtf_samples else None
        payload = {
            "audio": {
                "audio_id": self.session_id,
                "path": str(self.audio_path),
                "playback_path": str(self.playback_path) if self.playback_path else None,
                "duration_s": round(self.total_samples / SAMPLE_RATE, 3),
                "sample_rate_hz": SAMPLE_RATE,
            },
            "config": {
                "engine": self.engine,
                "model": self.model_label,
                "device": self.device,
                "compute_type": self.compute_type,
                "language": self.args.language,
                "beam_size": self.args.beam_size if self.engine == "whisper" else None,
                "vad_filter": False,
                "vad_mode": self.vad_mode,
                "min_silence_duration_ms": (
                    int(round(SILERO_HANGOVER_CHUNKS * SILERO_CHUNK_SAMPLES / SAMPLE_RATE * 1000))
                    if self.vad_mode == "silero"
                    else int(HANGOVER_FRAMES * HOP_MS)
                ),
                "max_utterance_s": self.args.max_utterance_s,
                "normalize_loudness": bool(getattr(self.args, "normalize_loudness", True)),
                "hotwords": self.hotwords if self.engine == "whisper" else [],
                "initial_prompt": self.args.initial_prompt if self.engine == "whisper" else "",
            },
            "segments": self.records,
            "timing": {
                "mean_rtf": mean_rtf,
                "rtf": mean_rtf,
            },
            "live": {
                "source": "microphone" if not self.args.input_wav else "file",
                "status": self.status,
                "updated_at": datetime.now().isoformat(timespec="seconds"),
            },
        }
        self._atomic_write(self.transcript_path, payload)

    def _write_meta(self) -> None:
        self._atomic_write(self.meta_path, {
            "session_id": self.session_id,
            "created_at": self.started_at.isoformat(timespec="seconds"),
            "source": "microphone" if not self.args.input_wav else "file",
            "input_wav": str(self.args.input_wav) if self.args.input_wav else None,
            "audio_path": str(self.audio_path),
            "engine": self.engine,
            "model": self.model_label,
            "vad_mode": self.vad_mode,
            "hotwords": self.hotwords if self.engine == "whisper" else [],
            "summary_mode": self.args.summary_mode,
            "summary_every_segments": self.args.summary_every_segments,
            "summary_every_seconds": self.args.summary_every_seconds,
        })

    # ---------- 音频 ----------

    def _open_wav(self) -> None:
        self.wav_handle = wave.open(str(self.audio_path), "wb")
        self.wav_handle.setnchannels(1)
        self.wav_handle.setsampwidth(2)
        self.wav_handle.setframerate(SAMPLE_RATE)

    def _close_wav(self) -> None:
        with self.wav_lock:
            if self.wav_handle is not None:
                try:
                    self.wav_handle.close()
                finally:
                    self.wav_handle = None

    def _encode_playback(self) -> None:
        """把整场录音压成 32 kbps AAC，供回听台内嵌播放。"""
        if not self.audio_path.is_file():
            return
        try:
            import av
        except ImportError:
            print("[warn] 未安装 PyAV，跳过回放音频压缩", file=sys.stderr)
            return
        target = self.audio_path.with_suffix(".m4a")
        try:
            with wave.open(str(self.audio_path), "rb") as source:
                rate = source.getframerate()
                with av.open(str(target), "w") as container:
                    stream = container.add_stream("aac", rate=rate)
                    stream.layout = "mono"
                    stream.bit_rate = 32000
                    while True:
                        data = source.readframes(rate * 10)
                        if not data:
                            break
                        pcm = np.frombuffer(data, dtype="<i2")
                        frame = av.AudioFrame.from_ndarray(
                            pcm.reshape(1, -1), format="s16", layout="mono")
                        frame.sample_rate = rate
                        for packet in stream.encode(frame):
                            container.mux(packet)
                    for packet in stream.encode(None):
                        container.mux(packet)
        except Exception as error:
            print(f"[warn] 回放音频压缩失败：{error}", file=sys.stderr)
            return
        self.playback_path = target
        size_kb = target.stat().st_size / 1024
        print(f"[mix] 回放音频：{target.name}（{size_kb:.0f} KB）")

    def _append_history(self, block: np.ndarray) -> None:
        start = self.total_samples
        self.blocks.append((start, block))
        self.total_samples += block.size
        limit = self.total_samples - int(HISTORY_S * SAMPLE_RATE)
        while self.blocks and self.blocks[0][0] + self.blocks[0][1].size < limit:
            self.blocks.popleft()

    def _extract(self, start_s: float, end_s: float) -> np.ndarray:
        first = max(0, int(round(start_s * SAMPLE_RATE)))
        last = max(first, int(round(end_s * SAMPLE_RATE)))
        pieces = []
        for offset, block in self.blocks:
            block_end = offset + block.size
            if block_end <= first or offset >= last:
                continue
            left = max(first, offset) - offset
            right = min(last, block_end) - offset
            pieces.append(block[left:right])
        if not pieces:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(pieces)

    def _finalize_samples(self, start_sample: int, end_sample: int, *, apply_preroll: bool = True) -> None:
        preroll = PREROLL_S if apply_preroll else 0.0
        start_s = max(0.0, start_sample / SAMPLE_RATE - preroll)
        end_s = min(self.total_samples / SAMPLE_RATE, end_sample / SAMPLE_RATE)
        if (end_s - start_s) * 1000 < MIN_SPEECH_MS:
            return
        audio = self._extract(start_s, end_s)
        if audio.size < int(0.2 * SAMPLE_RATE):
            return
        # 整句电平兜底：安静房间里的瞬时噪声能让端点检测误触发，这里再挡一道
        rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))) if audio.size else 0.0
        speech_db = 20 * float(np.log10(max(rms, 1e-12)))
        if speech_db < self.args.min_speech_db:
            return
        self.total_speech_s += end_s - start_s
        vad_tail_s = max(0.0, self.total_samples / SAMPLE_RATE - end_s)
        with self._enqueue_meta_lock:
            self._enqueue_meta.append((time.perf_counter(), vad_tail_s))
        self.asr_queue.put((round(start_s, 3), round(end_s, 3), audio))

    def _finalize(self, start_frame: int, end_frame: int) -> None:
        """兼容按帧索引提交片段的接口。"""
        start_sample = start_frame * HOP_SAMPLES
        end_sample = end_frame * HOP_SAMPLES + FRAME_SAMPLES
        self._finalize_samples(start_sample, end_sample, apply_preroll=True)

    def _maybe_soft_split(self) -> None:
        """长句达到 max_utterance_s 时，在末尾 2.5 秒窗口内寻找低能量谷底软切分。"""
        if not self.vad.active:
            return
        max_samples = int(round(self.args.max_utterance_s * SAMPLE_RATE))
        start_sample = self.vad.active_start_sample
        cur_sample = min(self.total_samples, self.vad.current_sample)
        if cur_sample - start_sample < max_samples:
            return

        search_span = int(round(min(SOFT_SPLIT_WINDOW_S, self.args.max_utterance_s * 0.5) * SAMPLE_RATE))
        window_start = max(start_sample + int(0.5 * SAMPLE_RATE), cur_sample - search_span)
        window_audio = self._extract(window_start / SAMPLE_RATE, cur_sample / SAMPLE_RATE)
        split_sample = find_soft_split_sample(window_audio, window_start, sample_rate=SAMPLE_RATE)
        split_sample = max(start_sample + int(0.5 * SAMPLE_RATE), min(cur_sample, split_sample))

        self._finalize_samples(start_sample, split_sample, apply_preroll=True)
        # 从软切点继续当前句，保留 [split_sample, cur_sample] 尾段不丢词
        self.vad.reset_active_start_sample(split_sample)

    def _flush_active_utterance(self) -> None:
        """结束采集时立刻刷出尚未等到静音停顿的尾句，防止最后一句话丢失。"""
        if not self.vad.active:
            return
        start_sample = self.vad.active_start_sample
        end_sample = max(self.total_samples, self.vad.current_sample)
        self._finalize_samples(start_sample, end_sample, apply_preroll=True)
        self.vad.active = False

    def _handle_block(self, block: np.ndarray) -> None:
        with self.wav_lock:
            if self.wav_handle is not None:
                pcm = np.clip(block, -1.0, 1.0)
                self.wav_handle.writeframes((pcm * 32767.0).astype("<i2").tobytes())
        self._append_history(block)

        self.capture_blocks += 1
        rms = float(np.sqrt(np.mean(block.astype(np.float64) ** 2))) if block.size else 0.0
        self.level_rms = 0.8 * self.level_rms + 0.2 * rms
        self.level_peak = max(self.level_peak * 0.98, float(np.max(np.abs(block))) if block.size else 0.0)
        self._heartbeat()

        self.pcm_buffer = np.concatenate([self.pcm_buffer, block]) if self.pcm_buffer.size else block

        if isinstance(self.vad, SileroStreamingVAD):
            while self.pcm_buffer.size >= SILERO_CHUNK_SAMPLES:
                chunk = self.pcm_buffer[:SILERO_CHUNK_SAMPLES]
                self.pcm_buffer = self.pcm_buffer[SILERO_CHUNK_SAMPLES:]
                event = self.vad.push_chunk(chunk)
                if event is not None and event[0] == "end":
                    self._finalize_samples(event[1], event[2], apply_preroll=True)
                self._maybe_soft_split()
        else:
            while self.pcm_buffer.size >= FRAME_SAMPLES:
                frame = self.pcm_buffer[:FRAME_SAMPLES]
                self.pcm_buffer = self.pcm_buffer[HOP_SAMPLES:]
                energy = float(np.log10(np.mean(frame.astype(np.float64) ** 2) + 1e-10))
                signs = np.signbit(frame)
                zcr = float(np.mean(signs[1:] != signs[:-1]))
                event = self.vad.push(energy, zcr)
                if event is not None and event[0] == "end":
                    self._finalize(event[1], event[2])
                self._maybe_soft_split()

    # ---------- 识别 ----------

    def _decode_utterance(self, start_s: float, end_s: float, audio: np.ndarray) -> list[dict]:
        """按当前引擎（whisper / sensevoice）对单句音频解码并返回片段列表。"""
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        if getattr(self.args, "normalize_loudness", True):
            samples = normalize_utterance(samples)

        if self.engine == "sensevoice":
            stream = self.model.create_stream()
            stream.accept_waveform(SAMPLE_RATE, samples)
            self.model.decode_stream(stream)
            raw_text = (getattr(stream.result, "text", "") or "").strip()
            text = to_simplified(raw_text, self.args.simplify)
            if self.args.debug:
                print(f"[dbg] sensevoice {text}")
            if not text or self.is_hallucination(text):
                return []
            return [{
                "start": round(start_s, 3),
                "end": round(end_s, 3),
                "text": text,
            }]

        options = {
            "language": self.args.language,
            "beam_size": max(1, self.args.beam_size),
            "vad_filter": False,
            "condition_on_previous_text": False,
        }
        if self.hotwords:
            options["hotwords"] = " ".join(self.hotwords)
        if self.args.initial_prompt:
            options["initial_prompt"] = self.args.initial_prompt
        segments, _info = self.model.transcribe(samples, **options)
        pieces: list[dict] = []
        for segment in segments:
            text = to_simplified(str(segment.text).strip(), self.args.simplify)
            nsp = float(getattr(segment, "no_speech_prob", 0.0))
            logp = float(getattr(segment, "avg_logprob", 0.0))
            ratio = float(getattr(segment, "compression_ratio", 1.0))
            if self.args.debug:
                print(f"[dbg] nsp={nsp:.2f} logp={logp:.2f} cr={ratio:.2f} {text}")
            if not text:
                continue
            # 用平均对数概率 + 重复度过滤明显解码崩溃，再用强/弱幻觉过滤器过滤片尾噪声
            if logp < -1.2 or ratio > 2.4:
                continue
            if self.is_hallucination(
                text,
                avg_logprob=logp,
                no_speech_prob=nsp,
                compression_ratio=ratio,
            ):
                continue
            pieces.append({
                "start": round(start_s + float(segment.start), 3),
                "end": round(min(end_s, start_s + float(segment.end)), 3),
                "text": text,
            })
        return pieces

    def _transcribe_loop(self) -> None:
        while True:
            try:
                start_s, end_s, audio = self.asr_queue.get(timeout=0.2)
            except queue.Empty:
                if self.stop_event.is_set():
                    return
                continue
            enqueued_at: float | None = None
            vad_tail_s = 0.0
            with self._enqueue_meta_lock:
                if self._enqueue_meta:
                    enqueued_at, vad_tail_s = self._enqueue_meta.popleft()
            if audio.size == 0:
                continue
            started = time.perf_counter()
            queue_wait_s = max(0.0, started - enqueued_at) if enqueued_at is not None else 0.0
            try:
                pieces = self._decode_utterance(start_s, end_s, audio)
            except Exception as error:  # 单句失败不影响整场
                self.last_error = f"识别失败：{error}"
                print(f"[warn] 识别失败：{error}", file=sys.stderr)
                continue

            elapsed = time.perf_counter() - started
            duration = max(end_s - start_s, 0.001)
            self.rtf_samples.append(elapsed / duration)

            if not pieces:
                continue
            self.last_decode_s = round(elapsed, 3)
            self.last_latency_s = round(vad_tail_s + queue_wait_s + elapsed, 3)
            for piece in pieces:
                self.records.append({
                    "seg_id": f"seg_{len(self.records) + 1:04d}",
                    "start": piece["start"],
                    "end": piece["end"],
                    "text": piece["text"],
                    "speaker": None,
                    "audio_id": self.session_id,
                    "live": True,
                })
                self.char_count += len(piece["text"])
                self.last_end = piece["end"]
            self.segments_since_summary += len(pieces)
            self.speech_since_summary += duration
            print(f"[asr] {pieces[0]['start']:7.2f}s  {''.join(p['text'] for p in pieces)}")
            self._write_transcript()
            self._write_state()
            self._maybe_summarize()

    # ---------- 纪要 ----------

    def _maybe_summarize(self) -> None:
        if self.args.summary_mode == "off":
            return
        if self.summary_busy:
            return
        if (self.segments_since_summary < self.args.summary_every_segments
                and self.speech_since_summary < self.args.summary_every_seconds):
            return
        self.segments_since_summary = 0
        self.speech_since_summary = 0.0
        threading.Thread(target=self._run_summary, kwargs={"full": False}, daemon=True).start()

    def _run_summary(self, full: bool) -> None:
        # 增量纪要采用非阻塞单飞，避免堆积；结束时的全量终稿必须阻塞等待，绝不跳过
        acquired = self.summary_lock.acquire(blocking=bool(full))
        if not acquired:
            return
        self.summary_busy = True
        try:
            command = [
                sys.executable, str(SUMMARY_SCRIPT),
                "--transcript", str(self.transcript_path),
                "--output", str(self.minutes_path),
                "--mode", self.args.summary_mode,
            ]
            if full:
                command.append("--full")
            result = subprocess.run(command, cwd=str(SCRIPT_DIR), capture_output=True,
                                    text=True, encoding="utf-8", errors="replace", timeout=300)
            if result.returncode != 0:
                self.last_error = f"纪要失败：{(result.stderr or '').strip()[:200]}"
                print(f"[warn] 纪要失败：{self.last_error}", file=sys.stderr)
            else:
                self.summary_count += 1
                self.last_summary_at = datetime.now().strftime("%H:%M:%S")
                tail = (result.stdout or "").strip().splitlines()
                if tail:
                    print(f"[sum] {tail[-1]}")
            self._write_state()
        except Exception as error:
            self.last_error = f"纪要异常：{error}"
            print(f"[warn] 纪要异常：{error}", file=sys.stderr)
        finally:
            self.summary_busy = False
            self.summary_lock.release()

    # ---------- 控制 ----------

    def _control_loop(self) -> None:
        while not self.stop_event.is_set():
            payload = load_json_safe(self.control_path)
            if isinstance(payload, dict):
                if str(payload.get("cmd", "")).lower() in ("stop", "quit"):
                    print("[ctl] 收到停止指令")
                    self.stop_event.set()
                    return
            time.sleep(0.3)

    def request_stop(self) -> None:
        self.stop_event.set()

    # ---------- 主流程 ----------

    def _load_model(self) -> None:
        from transcribe import (MODEL_DIR, is_hallucination, register_cuda_dlls,
                                resolve_compute_type, resolve_device, resolve_model_path)

        self.is_hallucination = is_hallucination

        if self.engine == "sensevoice":
            import sherpa_onnx
            from asr_sensevoice import DEFAULT_MODEL as SV_DEFAULT_MODEL
            from asr_sensevoice import DEFAULT_TOKENS as SV_DEFAULT_TOKENS

            model_file = SV_DEFAULT_MODEL
            tokens_file = SV_DEFAULT_TOKENS
            requested = Path(str(self.args.model)) if self.args.model else None
            if requested is not None and requested.is_file():
                model_file = requested
                candidate_tokens = requested.with_name("tokens.txt")
                if candidate_tokens.is_file():
                    tokens_file = candidate_tokens
            elif requested is not None and requested.is_dir():
                candidate_model = requested / "model.int8.onnx"
                candidate_tokens = requested / "tokens.txt"
                if candidate_model.is_file():
                    model_file = candidate_model
                if candidate_tokens.is_file():
                    tokens_file = candidate_tokens

            if not model_file.is_file():
                raise FileNotFoundError(f"SenseVoice 模型不存在：{model_file}")
            if not tokens_file.is_file():
                raise FileNotFoundError(f"SenseVoice 词表不存在：{tokens_file}")

            self.device = "cpu"
            self.compute_type = "int8"
            self.model_label = "sensevoice-small-int8"
            threads = max(2, min(4, os.cpu_count() or 2))
            if self.hotwords:
                print("[warn] SenseVoice 不支持 --hotwords，已忽略", file=sys.stderr)
            print(
                f"加载模型：SenseVoice ({model_file.name}) / device=cpu / "
                f"compute_type=int8 / threads={threads} / vad={self.vad_mode}"
            )
            self.model = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(model_file),
                tokens=str(tokens_file),
                num_threads=threads,
                language=self.args.language,
                use_itn=True,
            )
            return

        from faster_whisper import WhisperModel

        register_cuda_dlls()
        self.device = resolve_device(self.args.device)
        self.compute_type = resolve_compute_type(self.args.compute_type, self.device)
        self.model_label = str(self.args.model)
        model_path = resolve_model_path(self.args.model)
        print(f"加载模型：{model_path} / device={self.device} / compute_type={self.compute_type} / vad={self.vad_mode}")
        if self.hotwords:
            print(f"热词：{'、'.join(self.hotwords)}")
        self.model = WhisperModel(model_path, device=self.device,
                                  compute_type=self.compute_type,
                                  download_root=str(MODEL_DIR))

    def _run_microphone(self) -> None:
        try:
            import sounddevice as sd
        except ImportError:
            print(INSTALL_HINT, file=sys.stderr)
            raise SystemExit(3)

        device = resolve_device_arg(self.args.input_device)
        if device is None:
            device = pick_default_device()
        info = sd.query_devices(device, "input")
        self.input_device_name = f"{info['name']}"
        print(f"输入设备：{info['name']}（序号 {device}）  in={info['max_input_channels']}")
        self._write_state()

        def callback(indata, frames, time_info, status) -> None:
            if status:
                print(f"[warn] 采集状态：{status}", file=sys.stderr)
            block = np.asarray(indata[:, 0], dtype=np.float32).copy()
            try:
                self.audio_queue.put_nowait(block)
            except queue.Full:
                pass

        stream, active_rate = open_microphone_stream(sd, device, info, callback)
        self.capture_sample_rate = active_rate
        resampler = StreamingResampler(active_rate, SAMPLE_RATE) if active_rate != SAMPLE_RATE else None
        self._write_state()

        with stream:
            print("开始采集，Ctrl+C 或界面上的停止按钮结束。")
            while not self.stop_event.is_set():
                try:
                    block = self.audio_queue.get(timeout=0.2)
                except queue.Empty:
                    continue
                if resampler is not None:
                    block = resampler.process(block)
                    if block.size == 0:
                        continue
                self._handle_block(block)

        # 排空已入队音频块，再把进行中的尾句刷出，防止停止瞬间丢失最后一句话
        while True:
            try:
                block = self.audio_queue.get_nowait()
            except queue.Empty:
                break
            if resampler is not None:
                block = resampler.process(block)
                if block.size == 0:
                    continue
            self._handle_block(block)
        self._flush_active_utterance()

    def _run_file(self) -> None:
        from faster_whisper.audio import decode_audio

        path = self.args.input_wav.resolve()
        if not path.is_file():
            raise SystemExit(f"音频不存在：{path}")
        waveform = decode_audio(str(path), sampling_rate=SAMPLE_RATE)
        waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
        print(f"回放文件：{path}  时长 {waveform.size / SAMPLE_RATE:.1f} 秒")
        position = 0
        started = time.perf_counter()
        while position < waveform.size and not self.stop_event.is_set():
            block = waveform[position:position + BLOCK_SAMPLES]
            position += BLOCK_SAMPLES
            self._handle_block(block)
            if not self.args.no_throttle:
                target = started + position / SAMPLE_RATE
                delay = target - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
        self._flush_active_utterance()

    def run(self) -> int:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

        # 先把空产物写出来：界面和其它脚本读文件时不会因为"文件不存在"报错
        self.status = "loading"
        self._write_state()
        self._write_transcript()

        if self.args.simplify and not zh_available():
            print("[warn] 未安装 zhconv，繁简转换不可用："
                  "pip install zhconv==1.4.3", file=sys.stderr)

        try:
            self._load_model()
        except Exception as error:
            self.status = "failed"
            self.last_error = f"模型加载失败：{error}"
            print(f"[error] {self.last_error}", file=sys.stderr)
            self._write_state()
            return 4

        self._open_wav()
        self._write_meta()
        self.status = "running"
        self._write_state()

        threading.Thread(target=self._control_loop, daemon=True).start()
        asr_thread = threading.Thread(target=self._transcribe_loop, daemon=True)
        asr_thread.start()

        try:
            if self.args.input_wav:
                self._run_file()
            else:
                self._run_microphone()
        except KeyboardInterrupt:
            print("\n收到 Ctrl+C，正在收尾。")
        except Exception as error:
            if isinstance(error, PermissionError):
                self.last_error = ("写文件被占用，采集已中断。常见原因是杀毒软件或另一个程序"
                                   f"正在读会话目录里的文件。原始信息：{error}")
            else:
                self.last_error = f"采集失败：{error}"
            print(f"[error] {self.last_error}", file=sys.stderr)
        finally:
            self.stop_event.set()

        # 收尾：等识别队列清空，再补一次全量纪要
        deadline = time.perf_counter() + 120
        while (not self.asr_queue.empty()) and time.perf_counter() < deadline:
            time.sleep(0.2)
        asr_thread.join(timeout=60)
        self._close_wav()
        self._encode_playback()
        self._write_transcript()
        need_final = (self.args.final_summary and self.args.summary_mode != "off"
                      and bool(self.records))
        self.status = "summarizing" if need_final else "stopped"
        self._write_state()

        if need_final:
            print("生成全量终稿纪要。")
            self._run_summary(full=True)

        self.status = "stopped"
        self._write_transcript()
        self._write_state()

        print("-" * 68)
        print(f"片段 {len(self.records)} 条，语音 {self.total_speech_s:.1f} 秒，"
              f"用时 {time.perf_counter() - self.started_perf:.1f} 秒")
        print(f"会话目录：{self.session_dir}")
        self.finished_event.set()
        return 0


def main() -> int:
    args = parse_args()
    if args.list_devices:
        try:
            import sounddevice  # noqa: F401
        except ImportError:
            print(INSTALL_HINT, file=sys.stderr)
            return 3
        print_devices()
        return 0
    session = LiveSession(args)
    return session.run()


if __name__ == "__main__":
    raise SystemExit(main())
