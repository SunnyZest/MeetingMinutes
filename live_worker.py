"""实时采集 + 流式端点检测 + faster-whisper 出句 + 增量纪要调度。

用法（PowerShell，yolov8 环境）：

    # 真实麦克风，自动选默认输入设备
    D:\\miniconda3\\envs\\yolov8\\python.exe live_worker.py --summary-mode api

    # 先看有哪些输入设备
    D:\\miniconda3\\envs\\yolov8\\python.exe live_worker.py --list-devices

    # 指定设备与会话目录
    D:\\miniconda3\\envs\\yolov8\\python.exe live_worker.py --input-device 1 --session-id demo_01

    # 不用麦克风，用已有音频回放验证整条链路
    D:\\miniconda3\\envs\\yolov8\\python.exe live_worker.py --input-wav data\\raw\\meeting_01.wav --no-throttle

设计说明：
    1. 采集与识别都在本进程内，界面只读 JSON，沿用离线链路的产物约定。
    2. 端点检测复用 speaker_attribution.py 的双门限思路，但改成滑动窗口统计，
       因为流式拿不到整段音频的全局分位数。
    3. 按"句"出结果，不做逐帧流式：whisper 是 30 秒窗口模型，滑窗拼接要额外做
       文本对齐去重，收益不抵成本；按端点出句延迟约等于一句话时长 + 一次推理。
    4. 实时阶段不标说话人，speaker 留空，会话结束由 speaker_attribution.py 补。
    5. 纪要由 live_summary.py 子进程完成，失败不影响采集；调度是单飞的，
       上一轮没跑完就跳过这一轮，避免堆积。
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
import wave
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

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
HISTORY_S = 25.0                 # 环形音频历史，需大于 max_utterance + preroll

INSTALL_HINT = """未安装 sounddevice，无法采集麦克风。

安装命令：
    D:\\miniconda3\\envs\\yolov8\\python.exe -m pip install sounddevice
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
    parser.add_argument("--model", default="small", help="faster-whisper 模型，默认 small")
    parser.add_argument("--language", default="zh")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--compute-type", dest="compute_type", default="auto")
    parser.add_argument("--beam-size", dest="beam_size", type=int, default=1,
                        help="实时场景建议 1，牺牲少量精度换延迟")
    parser.add_argument("--initial-prompt", dest="initial_prompt", default="",
                        help="识别提示词，可引导简体中文与专名")
    parser.add_argument("--max-utterance-s", dest="max_utterance_s", type=float, default=15.0,
                        help="单句最长秒数，超过强制切分，避免长时间不出结果")
    parser.add_argument("--min-speech-db", dest="min_speech_db", type=float, default=-60.0,
                        help="整句电平低于此值（dBFS）视为静音丢弃，默认 -60")
    parser.add_argument("--debug", action="store_true", help="打印识别置信度等调试信息")
    parser.add_argument("--simplify", action="store_true", default=True,
                        help="把繁体输出转成简体，默认开启")
    parser.add_argument("--no-simplify", dest="simplify", action="store_false",
                        help="保留模型原始输出，不做繁简转换")
    parser.add_argument("--summary-mode", dest="summary_mode", choices=["api", "rule", "off"],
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
    """滑动窗口版双门限端点检测。

    与 speaker_attribution.detect_regions 的差别只有一处：那里的噪声底和局部峰值
    是整段音频的分位数，流式拿不到未来数据，这里改成最近 NOISE_WINDOW_S 秒的
    分位数，并每 50 ms 刷新一次阈值。
    """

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
        self.audio_queue: queue.Queue = queue.Queue(maxsize=600)
        self.stop_event = threading.Event()
        self.finished_event = threading.Event()

        self.blocks: deque[tuple[int, np.ndarray]] = deque()
        self.total_samples = 0
        self.pcm_buffer = np.zeros(0, dtype=np.float32)
        self.vad = StreamingVAD()

        self.wav_handle: wave.Wave_write | None = None
        self.wav_lock = threading.Lock()

        self.model = None
        self.device = "cpu"
        self.compute_type = "int8"
        self.input_device_name = "file" if args.input_wav else ""
        self.is_hallucination = lambda text: False  # 加载模型时替换成 transcribe 里的实现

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

    # ---------- 落盘 ----------

    def _atomic_write(self, path: Path, payload: dict) -> None:
        """写文件失败不能影响采集：Windows 上 os.replace 会撞上界面正在读同一文件。"""
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        tmp = path.with_suffix(path.suffix + ".tmp")
        for attempt in range(4):
            try:
                tmp.write_text(text, encoding="utf-8")
                os.replace(tmp, path)
                return
            except OSError:
                time.sleep(0.05 * (attempt + 1))
        try:
            path.write_text(text, encoding="utf-8")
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
            "vad_active": bool(self.vad.active),
            "asr_backlog": self.asr_queue.qsize(),
            "model": self.args.model,
            "device": self.device,
            "compute_type": self.compute_type,
            "input_device": self.input_device_name,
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
        payload = {
            "audio": {
                "audio_id": self.session_id,
                "path": str(self.audio_path),
                "playback_path": str(self.playback_path) if self.playback_path else None,
                "duration_s": round(self.total_samples / SAMPLE_RATE, 3),
                "sample_rate_hz": SAMPLE_RATE,
            },
            "config": {
                "model": self.args.model,
                "device": self.device,
                "compute_type": self.compute_type,
                "language": self.args.language,
                "beam_size": self.args.beam_size,
                "vad_filter": False,
                "min_silence_duration_ms": int(HANGOVER_FRAMES * HOP_MS),
                "max_utterance_s": self.args.max_utterance_s,
                "initial_prompt": self.args.initial_prompt,
            },
            "segments": self.records,
            "timing": {
                "mean_rtf": round(float(np.mean(self.rtf_samples)), 4) if self.rtf_samples else None,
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
        """把整场录音压成 32 kbps AAC，供回听台内嵌播放。

        原始 wav 是 32 KB/s，半小时就 57 MB，超过回听台 30 MB 的内嵌上限，
        一旦超限就退回原生播放器，点片段跳转定位会失效。压到 4 KB/s 后
        半小时约 7 MB，跳转能正常工作。原始 wav 保留不动。
        """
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
        while self.pcm_buffer.size >= FRAME_SAMPLES:
            frame = self.pcm_buffer[:FRAME_SAMPLES]
            self.pcm_buffer = self.pcm_buffer[HOP_SAMPLES:]
            energy = float(np.log10(np.mean(frame.astype(np.float64) ** 2) + 1e-10))
            signs = np.signbit(frame)
            zcr = float(np.mean(signs[1:] != signs[:-1]))
            event = self.vad.push(energy, zcr)
            if event is None:
                continue
            if event[0] == "start":
                continue
            self._finalize(event[1], event[2])

        max_frames = int(self.args.max_utterance_s * 1000 / HOP_MS)
        if self.vad.active and self.vad.frame_index - self.vad.start_frame >= max_frames:
            end_frame = self.vad.frame_index
            self._finalize(self.vad.start_frame, end_frame)
            # 强制切分后立刻重新开始，避免长段落被整体丢弃
            self.vad.active = True
            self.vad.start_frame = end_frame
            self.vad.hangover = 0

    def _finalize(self, start_frame: int, end_frame: int) -> None:
        start_s = max(0.0, (start_frame * HOP_SAMPLES) / SAMPLE_RATE - PREROLL_S)
        end_s = (end_frame * HOP_SAMPLES + FRAME_SAMPLES) / SAMPLE_RATE
        if (end_s - start_s) * 1000 < MIN_SPEECH_MS:
            return
        audio = self._extract(start_s, end_s)
        if audio.size < int(0.2 * SAMPLE_RATE):
            return
        # 整句电平兜底：安静房间里的瞬时噪声能让双门限误触发，这里再挡一道
        rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))) if audio.size else 0.0
        speech_db = 20 * float(np.log10(max(rms, 1e-12)))
        if speech_db < self.args.min_speech_db:
            return
        self.total_speech_s += end_s - start_s
        self.asr_queue.put((round(start_s, 3), round(end_s, 3), audio))

    # ---------- 识别 ----------

    def _transcribe_loop(self) -> None:
        while True:
            try:
                start_s, end_s, audio = self.asr_queue.get(timeout=0.2)
            except queue.Empty:
                if self.stop_event.is_set():
                    return
                continue
            if audio.size == 0:
                continue
            started = time.perf_counter()
            try:
                options = {
                    "language": self.args.language,
                    "beam_size": max(1, self.args.beam_size),
                    "vad_filter": False,
                    "condition_on_previous_text": False,
                }
                if self.args.initial_prompt:
                    options["initial_prompt"] = self.args.initial_prompt
                segments, _info = self.model.transcribe(audio, **options)
                pieces = []
                for segment in segments:
                    text = to_simplified(str(segment.text).strip(), self.args.simplify)
                    nsp = float(getattr(segment, "no_speech_prob", 0.0))
                    logp = float(getattr(segment, "avg_logprob", 0.0))
                    ratio = float(getattr(segment, "compression_ratio", 1.0))
                    if self.args.debug:
                        print(f"[dbg] nsp={nsp:.2f} logp={logp:.2f} cr={ratio:.2f} {text}")
                    if not text:
                        continue
                    # whisper 在噪声上会凭空编句子。这里不能用 no_speech_prob：
                    # 远场录音的正常句子 nsp 也能到 0.7（实测 meeting_01 有 0.72 的），
                    # 按它会误杀真话。改用平均对数概率 + 重复度。
                    if logp < -1.2 or ratio > 2.4:
                        continue
                    if self.is_hallucination(text):
                        continue
                    pieces.append({
                        "start": round(start_s + float(segment.start), 3),
                        "end": round(min(end_s, start_s + float(segment.end)), 3),
                        "text": text,
                    })
            except Exception as error:  # 单句失败不影响整场
                self.last_error = f"识别失败：{error}"
                print(f"[warn] 识别失败：{error}", file=sys.stderr)
                continue

            elapsed = time.perf_counter() - started
            duration = max(end_s - start_s, 0.001)
            self.rtf_samples.append(elapsed / duration)

            if not pieces:
                continue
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
        if not self.summary_lock.acquire(blocking=False):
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
            try:
                if self.control_path.is_file():
                    payload = json.loads(self.control_path.read_text(encoding="utf-8"))
                    if str(payload.get("cmd", "")).lower() in ("stop", "quit"):
                        print("[ctl] 收到停止指令")
                        self.stop_event.set()
                        return
            except (OSError, json.JSONDecodeError):
                pass
            time.sleep(0.3)

    def request_stop(self) -> None:
        self.stop_event.set()

    # ---------- 主流程 ----------

    def _load_model(self) -> None:
        from transcribe import (MODEL_DIR, is_hallucination, register_torch_cuda_dlls,
                                resolve_compute_type, resolve_device, resolve_model_path)
        from faster_whisper import WhisperModel

        self.is_hallucination = is_hallucination

        register_torch_cuda_dlls()
        self.device = resolve_device(self.args.device)
        self.compute_type = resolve_compute_type(self.args.compute_type, self.device)
        model_path = resolve_model_path(self.args.model)
        print(f"加载模型：{model_path} / device={self.device} / compute_type={self.compute_type}")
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

        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                            blocksize=BLOCK_SAMPLES, device=device, callback=callback):
            print("开始采集，Ctrl+C 或界面上的停止按钮结束。")
            while not self.stop_event.is_set():
                try:
                    block = self.audio_queue.get(timeout=0.2)
                except queue.Empty:
                    continue
                self._handle_block(block)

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
        if self.vad.active:
            self._finalize(self.vad.start_frame, self.vad.frame_index + 1)
            self.vad.active = False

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
