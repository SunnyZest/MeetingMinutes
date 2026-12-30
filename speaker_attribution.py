"""说话人分段：端点检测 + CMVN MFCC/Δ-MFCC（或可选 ONNX 神经嵌入）+ O(N^2) 层次聚类。

用法（PowerShell）：
    .\\.venv\\Scripts\\python.exe speaker_attribution.py `
        --transcript outputs\\transcript\\transcript.json --num-speakers 2

    # 人数未知时自动用轮廓系数在 2..max-speakers 之间选
    .\\.venv\\Scripts\\python.exe speaker_attribution.py --transcript ...

    # 可选：使用 ONNX 神经说话人嵌入模型（如 WeSpeaker / CAM++，输入 80 维 log-Fbank）
    .\\.venv\\Scripts\\python.exe speaker_attribution.py --transcript ... `
        --backend onnx --embedding-model models\\wespeaker_cn.onnx

流程：
    1. 解码音频为 16 kHz 单声道
    2. 25 ms 帧 / 10 ms 帧移，计算对数能量与过零率，做双门限端点检测
    3. 合并短停顿、切分过长区间，得到聚类单元
    4. mfcc 后端：提取 c1..c12 静态 MFCC + 12 维一阶 Δ-MFCC，整场语音帧做 CMVN 消除信道偏色，
       每单元聚合均值/标准差（48 维）+ Hann 窗抛物线插值平滑 F0/能量（5 维），清音 F0 中位数插补
       onnx 后端：提取 80 维 log-Fbank 送入 ONNX 说话人编码器，得到 L2 归一化嵌入向量
    5. O(N^2) Lance-Williams 余弦平均连接层次聚类
    6. 聚类单元按首次出现映射为 SPEAKER_00…
    7. 按时间交集把说话人写入每个 ASR 片段，并记录重叠比例
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from common import atomic_write_json, load_json

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_TRANSCRIPT = SCRIPT_DIR / "outputs" / "transcript" / "transcript.json"
DEFAULT_OUTPUT = SCRIPT_DIR / "outputs" / "diarization" / "transcript_with_speaker.json"
DEFAULT_TURNS = SCRIPT_DIR / "outputs" / "diarization" / "diarization.json"

SAMPLE_RATE = 16000
FRAME_SAMPLES = 400          # 25 ms
HOP_SAMPLES = 160            # 10 ms
N_FFT = 512
N_MELS = 40
N_MFCC = 13                  # 保留 c1..c12（丢弃与能量冗余的 c0）
N_STATIC_MFCC = N_MFCC - 1   # 12 维静态 MFCC
ACOUSTIC_DIM = 4 * N_STATIC_MFCC  # (12 static + 12 delta) * (mean + std) = 48
PROSODY_DIM = 5              # f0_mean, f0_std, voiced_ratio, energy_mean, energy_std
PREEMPHASIS = 0.97
EPS = 1e-12

ONNX_N_MELS = 80

SPEECH_ENTER_RATIO = 0.35    # 进入语音：噪声底 + 0.35 × 动态范围
SPEECH_EXIT_RATIO = 0.15     # 退出语音：噪声底 + 0.15 × 动态范围
HANGOVER_FRAMES = 15         # 退出后保持 150 ms，避免切碎
ZCR_MAX = 0.60               # 高过零率且能量不高时视为噪声
MIN_REGION_MS = 300          # 短于此值的语音区间不参与聚类
MIN_ACTIVE_RATIO = 0.25      # 区间内至少 25% 的帧达到进入阈值
MIN_PEAK_RATIO = 0.55        # 区间峰值至少达到动态范围的 55%
MIN_ACTIVE_FRAMES = 8        # 至少 80 ms 的有效高能帧

F0_FRAME_SAMPLES = 800       # 50 ms，覆盖 60 Hz 的 3 个周期
F0_MIN_HZ = 60.0
F0_MAX_HZ = 400.0
VOICING_THRESHOLD = 0.30
DEFAULT_PROSODY_WEIGHT = 0.5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="基于 MFCC/ONNX 聚类的说话人分段")
    parser.add_argument("--transcript", type=Path, default=DEFAULT_TRANSCRIPT)
    parser.add_argument("--audio", type=Path, help="原始音频；省略时读取 transcript 里的 path")
    parser.add_argument("--num-speakers", type=int, default=0, help="已知人数；0 表示自动选择")
    parser.add_argument("--max-speakers", type=int, default=4)
    parser.add_argument("--merge-gap-ms", type=int, default=200)
    parser.add_argument("--min-turn-ms", type=int, default=300)
    parser.add_argument("--min-region-ms", dest="min_region_ms", type=int, default=MIN_REGION_MS,
                        help="短于此值的语音区间直接丢弃，默认 300 毫秒")
    parser.add_argument("--prosody-weight", dest="prosody_weight", type=float, default=DEFAULT_PROSODY_WEIGHT,
                        help="F0/能量特征在聚类中的权重，默认 0.5（让声学音色特征占主导）")
    parser.add_argument("--vad-mode", dest="vad_mode", choices=["energy", "silero", "auto"], default="energy",
                        help="端点检测模式：energy（默认，能量+ZCR）/ silero（Silero ONNX）/ auto（优先 Silero）")
    parser.add_argument("--backend", choices=["mfcc", "onnx"], default="mfcc",
                        help="声纹特征后端：mfcc（默认）或 onnx（神经说话人嵌入）")
    parser.add_argument("--embedding-model", dest="embedding_model", type=Path, default=None,
                        help="ONNX 说话人嵌入模型路径（--backend onnx 时必填）")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--turns-output", type=Path, default=DEFAULT_TURNS)
    return parser.parse_args()


def load_transcript(path: Path) -> dict:
    data = load_json(path)
    if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
        raise ValueError("transcript.json 缺少 segments 列表")
    return data


def load_audio(path: Path) -> np.ndarray:
    from faster_whisper.audio import decode_audio

    waveform = decode_audio(str(path), sampling_rate=SAMPLE_RATE)
    waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if waveform.size < FRAME_SAMPLES:
        raise ValueError("音频太短，不足一帧")
    peak = float(np.max(np.abs(waveform))) or 1.0
    return waveform / peak


def frame_features(waveform: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """返回逐帧对数能量与过零率，按块计算以控制内存。"""
    total = 1 + (waveform.size - FRAME_SAMPLES) // HOP_SAMPLES
    energy = np.empty(total, dtype=np.float64)
    zcr = np.empty(total, dtype=np.float64)
    offsets = np.arange(FRAME_SAMPLES)
    block = 20000

    for start in range(0, total, block):
        stop = min(start + block, total)
        starts = np.arange(start, stop) * HOP_SAMPLES
        frames = waveform[starts[:, None] + offsets[None, :]].astype(np.float64)
        energy[start:stop] = np.log10(np.mean(frames * frames, axis=1) + 1e-10)
        signs = np.signbit(frames)
        zcr[start:stop] = np.mean(signs[:, 1:] != signs[:, :-1], axis=1)

    kernel = np.ones(5) / 5.0
    energy = np.convolve(energy, kernel, mode="same")
    return energy, zcr


def detect_regions(energy: np.ndarray, zcr: np.ndarray,
                   min_region_ms: float = MIN_REGION_MS) -> list[tuple[float, float]]:
    global_noise = float(np.percentile(energy, 10))
    head_noise = float(np.percentile(energy[:max(1, len(energy) // 10)], 10))
    noise = max(global_noise, head_noise)
    global_peak = float(np.percentile(energy, 95))
    if global_peak - noise < 0.5:  # 动态范围过小，视为无语音
        return []

    # 局部峰值：每 2 秒窗口内的 p95，避免一段强语音抬高全局门限。
    window = max(1, int(2.0 * SAMPLE_RATE / HOP_SAMPLES))
    local_peak = np.empty_like(energy)
    for start in range(0, len(energy), window):
        stop = min(start + window, len(energy))
        local_peak[start:stop] = float(np.percentile(energy[start:stop], 95))
    local_peak = np.minimum(local_peak, global_peak)
    spread = local_peak - noise
    high = noise + SPEECH_ENTER_RATIO * spread
    low = noise + SPEECH_EXIT_RATIO * spread
    regions: list[tuple[int, int]] = []
    active = False
    start = 0
    hangover = 0

    for index, (value, crossing, enter, exit_level) in enumerate(zip(energy, zcr, high, low)):
        noisy = crossing > ZCR_MAX
        if not active:
            if value >= enter and not noisy:
                active = True
                start = index
                hangover = 0
        else:
            if value >= exit_level and not noisy:
                hangover = 0
            else:
                hangover += 1
                if hangover >= HANGOVER_FRAMES:
                    end = index - hangover + 1
                    if end > start:
                        regions.append((start, end))
                    active = False

    if active:
        regions.append((start, len(energy)))
    filtered = []
    for start_frame, end_frame in regions:
        span = end_frame - start_frame
        if span <= 0:
            continue
        local_enter = high[start_frame:end_frame]
        active_ratio = float(np.mean(energy[start_frame:end_frame] >= local_enter))
        local_spread = max(float(np.max(spread[start_frame:end_frame])), EPS)
        peak_ratio = (float(np.max(energy[start_frame:end_frame])) - noise) / local_spread
        active_frames = int(np.sum(energy[start_frame:end_frame] >= local_enter))
        if span * HOP_SAMPLES / SAMPLE_RATE < min_region_ms / 1000.0:
            continue
        if active_frames < MIN_ACTIVE_FRAMES:
            continue
        if active_ratio < MIN_ACTIVE_RATIO or peak_ratio < MIN_PEAK_RATIO:
            continue
        filtered.append((start_frame * HOP_SAMPLES / SAMPLE_RATE,
                         end_frame * HOP_SAMPLES / SAMPLE_RATE))
    return filtered


DEFAULT_SILERO_VAD_MODEL = SCRIPT_DIR / "models" / "sensevoice" / "silero_vad.onnx"


def detect_regions_silero(
    waveform: np.ndarray,
    *,
    min_region_ms: float = MIN_REGION_MS,
    merge_gap_ms: float = 200.0,
    threshold: float = 0.5,
) -> list[tuple[float, float]]:
    """使用 Silero ONNX VAD 检测语音区间（优先 faster-whisper 内置模型，其次 sherpa-onnx 本地模型）。"""
    samples = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if samples.size == 0:
        return []

    first_error: Exception | None = None
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        opts = VadOptions(
            threshold=threshold,
            min_speech_duration_ms=max(50, int(round(min_region_ms))),
            min_silence_duration_ms=max(50, int(round(merge_gap_ms))),
            speech_pad_ms=80,
        )
        stamps = get_speech_timestamps(samples, vad_options=opts, sampling_rate=SAMPLE_RATE)
        duration = samples.size / float(SAMPLE_RATE)
        return [
            (max(0.0, item["start"] / float(SAMPLE_RATE)), min(duration, item["end"] / float(SAMPLE_RATE)))
            for item in stamps
            if item["end"] > item["start"]
        ]
    except Exception as error:
        first_error = error

    if DEFAULT_SILERO_VAD_MODEL.is_file():
        import sherpa_onnx

        config = sherpa_onnx.VadModelConfig()
        config.silero_vad.model = str(DEFAULT_SILERO_VAD_MODEL)
        config.silero_vad.threshold = float(threshold)
        config.silero_vad.min_silence_duration = max(0.05, merge_gap_ms / 1000.0)
        config.silero_vad.min_speech_duration = max(0.05, min_region_ms / 1000.0)
        config.silero_vad.max_speech_duration = 30.0
        config.sample_rate = SAMPLE_RATE
        vad = sherpa_onnx.VoiceActivityDetector(
            config,
            buffer_size_in_seconds=max(120.0, samples.size / float(SAMPLE_RATE) + 10.0),
        )
        regions: list[tuple[float, float]] = []
        chunk = 512
        for offset in range(0, samples.size, chunk):
            vad.accept_waveform(samples[offset:offset + chunk])
            while not vad.empty():
                seg = vad.front
                start = seg.start / float(SAMPLE_RATE)
                end = start + len(seg.samples) / float(SAMPLE_RATE)
                vad.pop()
                if end > start:
                    regions.append((start, end))
        vad.flush()
        while not vad.empty():
            seg = vad.front
            start = seg.start / float(SAMPLE_RATE)
            end = start + len(seg.samples) / float(SAMPLE_RATE)
            vad.pop()
            if end > start:
                regions.append((start, end))
        return regions

    raise RuntimeError(f"Silero VAD 不可用：{first_error}")


def detect_speech_regions(
    waveform: np.ndarray,
    *,
    vad_mode: str = "energy",
    min_region_ms: float = MIN_REGION_MS,
    merge_gap_ms: float = 200.0,
) -> tuple[list[tuple[float, float]], str]:
    """按 vad_mode（energy / silero / auto）检测语音区间，返回 (区间列表, 实际使用的 VAD 模式)。"""
    mode = str(vad_mode or "energy").lower()
    if mode in ("silero", "auto"):
        try:
            regions = detect_regions_silero(
                waveform,
                min_region_ms=min_region_ms,
                merge_gap_ms=merge_gap_ms,
            )
            return regions, "silero"
        except Exception as error:
            if mode == "silero":
                raise
            print(f"[warn] Silero VAD 不可用，自动退回能量+ZCR 端点检测：{error}", file=sys.stderr)
    energy, zcr = frame_features(waveform)
    return detect_regions(energy, zcr, min_region_ms), "energy"


def merge_regions(regions: list[tuple[float, float]], gap_s: float) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for start, end in sorted(regions):
        if merged and start - merged[-1][1] <= gap_s:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def split_long_regions(regions: list[tuple[float, float]], max_s: float = 6.0,
                       chunk_s: float = 3.0) -> list[tuple[float, float]]:
    result: list[tuple[float, float]] = []
    for start, end in regions:
        duration = end - start
        if duration <= max_s:
            result.append((start, end))
            continue
        count = max(2, int(np.ceil(duration / chunk_s)))
        step = duration / count
        for i in range(count):
            result.append((start + i * step, start + (i + 1) * step))
    return result


def smooth_turns(turns: list[dict], max_s: float = 0.6) -> list[dict]:
    """把夹在同一说话人之间、短于 max_s 的轮次并入邻居。"""
    if len(turns) < 3:
        return turns
    changed = True
    while changed and len(turns) >= 3:
        changed = False
        for index in range(1, len(turns) - 1):
            current = turns[index]
            prev_turn = turns[index - 1]
            next_turn = turns[index + 1]
            if prev_turn["speaker"] != next_turn["speaker"]:
                continue
            if current["end"] - current["start"] > max_s:
                continue
            prev_turn["end"] = next_turn["end"]
            del turns[index:index + 2]
            changed = True
            break
    return turns


def merge_short_turns(turns: list[dict], features: list[np.ndarray],
                      labels: np.ndarray, max_s: float = 2.0) -> list[dict]:
    """短轮次按特征相似度并入相邻说话人，避免同一人被拆成多段。"""
    if len(turns) != len(features):
        return [{"start": t["start"], "end": t["end"], "label": int(l)}
                for t, l in zip(turns, labels)]
    centroids: dict[int, np.ndarray] = {}
    for label in np.unique(labels):
        centroids[int(label)] = np.mean([f for f, l in zip(features, labels) if l == label], axis=0)

    new_labels = labels.copy()
    for index, turn in enumerate(turns):
        if turn["end"] - turn["start"] > max_s or len(turns) < 3:
            continue
        current = int(new_labels[index])
        duration = turn["end"] - turn["start"]
        neighbours = [i for i in (index - 1, index + 1) if 0 <= i < len(turns)]
        longer = [i for i in neighbours
                  if turns[i]["end"] - turns[i]["start"] > duration]
        candidates = [int(new_labels[i]) for i in longer if int(new_labels[i]) != current]
        if not candidates:
            continue
        vector = features[index] / max(float(np.linalg.norm(features[index])), EPS)
        best, best_score = current, -np.inf
        for candidate in candidates:
            centroid = centroids[candidate] / max(float(np.linalg.norm(centroids[candidate])), EPS)
            score = float(vector @ centroid)
            if score > best_score:
                best, best_score = candidate, score
        current_centroid = centroids[current] / max(float(np.linalg.norm(centroids[current])), EPS)
        if best_score > float(vector @ current_centroid) + 0.02:
            new_labels[index] = best

    merged: list[dict] = []
    for turn, label in zip(turns, new_labels):
        if merged and merged[-1]["label"] == int(label):
            merged[-1]["end"] = turn["end"]
        else:
            merged.append({"start": turn["start"], "end": turn["end"], "label": int(label)})
    return merged


def hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595 * np.log10(1 + hz / 700)


def mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700 * (10 ** (mel / 2595) - 1)


def mel_filterbank(n_mels: int = N_MELS, fmin: float = 0.0, fmax: float = SAMPLE_RATE / 2) -> np.ndarray:
    edges = mel_to_hz(np.linspace(hz_to_mel(np.array(fmin)), hz_to_mel(np.array(fmax)), n_mels + 2))
    fft_hz = np.fft.rfftfreq(N_FFT, d=1 / SAMPLE_RATE)
    bank = np.zeros((n_mels, fft_hz.size), dtype=np.float64)
    for band in range(n_mels):
        left, center, right = edges[band:band + 3]
        rising = (fft_hz - left) / max(center - left, EPS)
        falling = (right - fft_hz) / max(right - center, EPS)
        bank[band] = np.maximum(0.0, np.minimum(rising, falling))
    return bank


def dct_matrix(n_mels: int = N_MELS) -> np.ndarray:
    """正交 DCT-II 矩阵，等价于 scipy.fft.dct(norm="ortho")。"""
    k = np.arange(n_mels)[:, None]
    n = np.arange(n_mels)[None, :]
    matrix = np.cos(np.pi * k * (2 * n + 1) / (2 * n_mels)) * np.sqrt(2.0 / n_mels)
    matrix[0, :] = np.sqrt(1.0 / n_mels)
    return matrix


MEL_BANK = mel_filterbank(N_MELS, 0.0, SAMPLE_RATE / 2)
FBANK80_BANK = mel_filterbank(ONNX_N_MELS, 20.0, 7600.0)
DCT_MATRIX = dct_matrix(N_MELS)
WINDOW = np.hanning(FRAME_SAMPLES)
F0_WINDOW = np.hanning(F0_FRAME_SAMPLES)


def compute_deltas(features: np.ndarray, width: int = 2) -> np.ndarray:
    """计算一阶差分特征 Δ（输入 shape=(D, T)，边缘复制填充）。"""
    if features.ndim != 2:
        raise ValueError("features must be 2D (D, T)")
    if features.shape[1] < 2:
        return np.zeros_like(features)
    padded = np.pad(features, ((0, 0), (width, width)), mode="edge")
    denom = 2.0 * sum(n * n for n in range(1, width + 1))
    delta = np.zeros_like(features, dtype=np.float64)
    for n in range(1, width + 1):
        delta += n * (padded[:, width + n:width + n + features.shape[1]]
                      - padded[:, width - n:width - n + features.shape[1]])
    return delta / denom


def _slice_segment(waveform: np.ndarray, start: float, end: float) -> np.ndarray | None:
    first = int(round(start * SAMPLE_RATE))
    last = int(round(end * SAMPLE_RATE))
    first = max(0, first - FRAME_SAMPLES // 2)
    segment = waveform[first:last + FRAME_SAMPLES // 2]
    if segment.size < FRAME_SAMPLES:
        segment = np.pad(segment, (0, FRAME_SAMPLES - segment.size))
    if segment.size < 2:
        return None
    return segment


def _extract_unit_acoustic_and_prosody(
    waveform: np.ndarray,
    start: float,
    end: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """提取单个聚类单元的逐帧 (c1..c12 + Δc1..c12) 与 5 维韵律统计。"""
    segment = _slice_segment(waveform, start, end)
    if segment is None:
        return None

    pre = np.empty_like(segment)
    pre[0] = segment[0]
    pre[1:] = segment[1:] - PREEMPHASIS * segment[:-1]

    total = 1 + (pre.size - FRAME_SAMPLES) // HOP_SAMPLES
    offsets = np.arange(FRAME_SAMPLES)
    starts = np.arange(total) * HOP_SAMPLES
    raw_frames = segment[starts[:, None] + offsets[None, :]].astype(np.float64)
    frames = pre[starts[:, None] + offsets[None, :]].astype(np.float64) * WINDOW
    spectrum = np.fft.rfft(frames, n=N_FFT, axis=1)
    power = np.abs(spectrum) ** 2
    log_mel = np.log(np.maximum(MEL_BANK @ power.T, EPS))
    mfcc_all = (DCT_MATRIX @ log_mel)[:N_MFCC]
    # 丢弃与能量冗余的 c0，仅取 c1..c12 并拼接一阶 Δ-MFCC -> 24 维
    static_mfcc = mfcc_all[1:N_MFCC]
    delta_mfcc = compute_deltas(static_mfcc, width=2)
    acoustic_frames = np.vstack([static_mfcc, delta_mfcc])  # (24, T)

    energy = np.log(np.mean(raw_frames * raw_frames, axis=1) + EPS)
    f0 = estimate_f0(segment)
    voiced = f0[f0 > 0]
    f0_mean = float(np.mean(voiced)) if voiced.size else 0.0
    f0_std = float(np.std(voiced)) if voiced.size else 0.0
    voiced_ratio = float(np.mean(f0 > 0)) if f0.size else 0.0
    prosody = np.array([f0_mean, f0_std, voiced_ratio, float(energy.mean()), float(energy.std())],
                       dtype=np.float64)
    return acoustic_frames, prosody


def region_feature(waveform: np.ndarray, start: float, end: float) -> np.ndarray | None:
    """提取单段 53 维特征（24 维 c1..c12 + Δ 的均值与标准差共 48 维 + 5 维韵律）。"""
    extracted = _extract_unit_acoustic_and_prosody(waveform, start, end)
    if extracted is None:
        return None
    acoustic_frames, prosody = extracted
    return np.concatenate([
        acoustic_frames.mean(axis=1),
        acoustic_frames.std(axis=1),
        prosody,
    ])


def extract_mfcc_features(
    waveform: np.ndarray,
    units: list[tuple[float, float]],
) -> tuple[list[np.ndarray], list[tuple[float, float]]]:
    """对整场全部语音帧做 CMVN 后再按单元聚合均值/标准差，并拼接韵律特征。"""
    unit_frames: list[np.ndarray] = []
    unit_prosody: list[np.ndarray] = []
    kept: list[tuple[float, float]] = []

    for start, end in units:
        extracted = _extract_unit_acoustic_and_prosody(waveform, start, end)
        if extracted is None:
            continue
        acoustic_frames, prosody = extracted
        if not (np.isfinite(acoustic_frames).all() and np.isfinite(prosody).all()):
            continue
        unit_frames.append(acoustic_frames)
        unit_prosody.append(prosody)
        kept.append((start, end))

    if not unit_frames:
        return [], []

    # 整场语音帧级别的 CMVN（消除麦克风频响与信道偏色）
    all_frames = np.concatenate(unit_frames, axis=1)
    cmvn_mean = all_frames.mean(axis=1, keepdims=True)
    cmvn_std = all_frames.std(axis=1, keepdims=True)
    cmvn_std = np.where(cmvn_std < 1e-8, 1.0, cmvn_std)

    vectors: list[np.ndarray] = []
    for acoustic_frames, prosody in zip(unit_frames, unit_prosody):
        normed = (acoustic_frames - cmvn_mean) / cmvn_std
        vec = np.concatenate([
            normed.mean(axis=1),
            normed.std(axis=1),
            prosody,
        ])
        vectors.append(vec)
    return vectors, kept


def impute_unvoiced_f0(features: np.ndarray, f0_mean_col: int = -5, voiced_ratio_col: int = -3) -> np.ndarray:
    """标准化前，把无浊音单元的 f0_mean 用所有浊音单元的中位数插补，避免 0 值拉偏 z-score。"""
    result = np.array(features, dtype=np.float64, copy=True)
    if result.ndim != 2 or result.shape[0] == 0:
        return result
    f0_vals = result[:, f0_mean_col]
    voiced_ratios = result[:, voiced_ratio_col]
    voiced_mask = (f0_vals > 0.0) & (voiced_ratios > 0.0)
    if np.any(voiced_mask) and not np.all(voiced_mask):
        median_f0 = float(np.median(f0_vals[voiced_mask]))
        result[~voiced_mask, f0_mean_col] = median_f0
    return result


def compute_log_fbank(segment: np.ndarray, n_mels: int = ONNX_N_MELS) -> np.ndarray:
    """提取 80 维 log-Fbank（shape=(T, 80)，含句级 CMN），适配 WeSpeaker / CAM++ ONNX 模型。"""
    if segment.size < FRAME_SAMPLES:
        segment = np.pad(segment, (0, FRAME_SAMPLES - segment.size))
    pre = np.empty_like(segment, dtype=np.float64)
    pre[0] = segment[0]
    pre[1:] = segment[1:] - PREEMPHASIS * segment[:-1]

    total = 1 + (pre.size - FRAME_SAMPLES) // HOP_SAMPLES
    offsets = np.arange(FRAME_SAMPLES)
    starts = np.arange(total) * HOP_SAMPLES
    frames = pre[starts[:, None] + offsets[None, :]] * WINDOW
    spectrum = np.fft.rfft(frames, n=N_FFT, axis=1)
    power = np.abs(spectrum) ** 2
    bank = FBANK80_BANK if n_mels == ONNX_N_MELS else mel_filterbank(n_mels, 20.0, 7600.0)
    fbank = np.log(np.maximum(power @ bank.T, EPS))  # (T, n_mels)
    fbank -= fbank.mean(axis=0, keepdims=True)
    return fbank.astype(np.float32)


class OnnxSpeakerEncoder:
    """通用 ONNX 说话人嵌入编码器封装（支持 WeSpeaker / CAM++ 等 80 维 Fbank 模型）。"""

    def __init__(self, model_path: Path | str) -> None:
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise ImportError("缺少 onnxruntime，无法启用 --backend onnx：pip install onnxruntime") from error

        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"ONNX 说话人模型不存在：{self.model_path}")

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=["CPUExecutionProvider"],
            sess_options=opts,
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = list(inp.shape) if inp.shape else []
        # 判断模型期望 (B, T, 80) 还是 (B, 80, T)
        self.channel_first = (
            len(shape) == 3
            and isinstance(shape[1], int) and shape[1] == ONNX_N_MELS
            and not (isinstance(shape[2], int) and shape[2] == ONNX_N_MELS)
        )

    def encode(self, segment: np.ndarray) -> np.ndarray:
        fbank = compute_log_fbank(segment, n_mels=ONNX_N_MELS)
        if self.channel_first:
            tensor = fbank.T[None, :, :]  # (1, 80, T)
        else:
            tensor = fbank[None, :, :]    # (1, T, 80)
        outputs = self.session.run(None, {self.input_name: tensor})
        emb = np.asarray(outputs[0], dtype=np.float64).reshape(-1)
        norm = float(np.linalg.norm(emb))
        return emb / max(norm, EPS)


def extract_onnx_features(
    waveform: np.ndarray,
    units: list[tuple[float, float]],
    model_path: Path | str,
) -> tuple[list[np.ndarray], list[tuple[float, float]]]:
    encoder = OnnxSpeakerEncoder(model_path)
    vectors: list[np.ndarray] = []
    kept: list[tuple[float, float]] = []
    for start, end in units:
        segment = _slice_segment(waveform, start, end)
        if segment is None:
            continue
        vec = encoder.encode(segment)
        if vec.size and np.isfinite(vec).all():
            vectors.append(vec)
            kept.append((start, end))
    return vectors, kept


def _median_filter_3(values: np.ndarray) -> np.ndarray:
    """3 帧中值平滑，抑制单帧倍频/半频跳变与孤立清浊误判。"""
    n = values.size
    if n < 3:
        return values.copy()
    padded = np.pad(values, (1, 1), mode="edge")
    stacked = np.vstack([padded[:-2], padded[1:-1], padded[2:]])
    return np.median(stacked, axis=0)


def estimate_f0(segment: np.ndarray) -> np.ndarray:
    """加 Hann 窗 + 抛物线峰值插值 + 3 帧中值平滑的自相关基频估计；清音帧记为 0。"""
    if segment.size < F0_FRAME_SAMPLES:
        segment = np.pad(segment, (0, F0_FRAME_SAMPLES - segment.size))
    total = 1 + (segment.size - F0_FRAME_SAMPLES) // HOP_SAMPLES
    offsets = np.arange(F0_FRAME_SAMPLES)
    starts = np.arange(total) * HOP_SAMPLES
    frames = segment[starts[:, None] + offsets[None, :]].astype(np.float64)
    frames -= frames.mean(axis=1, keepdims=True)
    windowed = frames * F0_WINDOW

    n_fft = 1 << int(np.ceil(np.log2(2 * F0_FRAME_SAMPLES)))
    spectrum = np.fft.rfft(windowed, n=n_fft, axis=1)
    autocorr = np.fft.irfft(np.abs(spectrum) ** 2, n=n_fft, axis=1)[:, :F0_FRAME_SAMPLES]
    autocorr /= np.maximum(autocorr[:, :1], EPS)

    min_lag = max(2, int(round(SAMPLE_RATE / F0_MAX_HZ)))
    max_lag = min(F0_FRAME_SAMPLES - 2, int(round(SAMPLE_RATE / F0_MIN_HZ)))
    region = autocorr[:, min_lag:max_lag + 1]
    peak = np.max(region, axis=1)
    threshold = VOICING_THRESHOLD * peak

    local_peak = np.zeros_like(region, dtype=bool)
    local_peak[:, 1:-1] = (region[:, 1:-1] >= region[:, :-2]) & (region[:, 1:-1] >= region[:, 2:])
    candidate = local_peak & (region >= threshold[:, None])
    has_candidate = candidate.any(axis=1)
    best_rel = np.where(has_candidate, np.argmax(candidate, axis=1), np.argmax(region, axis=1))

    # 抛物线插值获得亚采样精度延迟
    lags = (best_rel + min_lag).astype(np.float64)
    width = region.shape[1]
    interior = (best_rel > 0) & (best_rel < width - 1)
    if np.any(interior):
        rows = np.where(interior)[0]
        k = best_rel[rows]
        alpha = region[rows, k - 1]
        beta = region[rows, k]
        gamma = region[rows, k + 1]
        denom = alpha - 2.0 * beta + gamma
        valid_curve = denom < -1e-12
        delta = np.zeros_like(denom)
        delta[valid_curve] = 0.5 * (alpha[valid_curve] - gamma[valid_curve]) / denom[valid_curve]
        delta = np.clip(delta, -0.5, 0.5)
        lags[rows] += delta

    f0 = SAMPLE_RATE / np.maximum(lags, 1.0)
    f0[peak < VOICING_THRESHOLD] = 0.0
    return _median_filter_3(f0)


def standardize(features: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    normalized = (features - mean) / scale
    if weights is not None:
        normalized = normalized * weights
    return normalized


def feature_weights(prosody_weight: float, acoustic_dim: int = ACOUSTIC_DIM) -> np.ndarray:
    """声学特征（MFCC + Δ 的均值/标准差，48 维）权重为 1，F0 与能量 5 维按 prosody_weight 加权。"""
    return np.concatenate([
        np.ones(acoustic_dim, dtype=np.float64),
        np.full(PROSODY_DIM, max(prosody_weight, 0.0), dtype=np.float64),
    ])


def cosine_similarity(features: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(features, axis=1, keepdims=True)
    normalized = features / np.maximum(norm, EPS)
    return np.clip(normalized @ normalized.T, -1.0, 1.0)


def silhouette(features: np.ndarray, labels: np.ndarray) -> float:
    unique = np.unique(labels)
    if unique.size < 2:
        return -1.0
    distance = 1.0 - cosine_similarity(features)
    n = features.shape[0]
    scores = np.zeros(n, dtype=np.float64)
    cluster_indices = {int(c): np.where(labels == c)[0] for c in unique}
    for own, own_idx in cluster_indices.items():
        if own_idx.size <= 1:
            scores[own_idx] = 0.0
            continue
        # 簇内平均距离（排除自身距离 0）
        a = distance[np.ix_(own_idx, own_idx)].sum(axis=1) / (own_idx.size - 1)
        b = np.full(own_idx.size, np.inf, dtype=np.float64)
        for other, other_idx in cluster_indices.items():
            if other == own:
                continue
            mean_other = distance[np.ix_(own_idx, other_idx)].mean(axis=1)
            b = np.minimum(b, mean_other)
        denom = np.maximum(a, b)
        scores[own_idx] = np.where(denom > 0, (b - a) / denom, 0.0)
    return float(np.mean(scores))


def agglomerative(features: np.ndarray, k: int) -> np.ndarray:
    """O(N^2) Lance-Williams 增量平均连接层次聚类（余弦相似度最大优先合并）。"""
    count = features.shape[0]
    if count <= 1 or k >= count:
        return np.arange(count, dtype=int)
    k = max(1, int(k))

    sim = cosine_similarity(features).astype(np.float64, copy=True)
    np.fill_diagonal(sim, -np.inf)

    sizes = np.ones(count, dtype=np.float64)
    active = np.ones(count, dtype=bool)
    members: list[list[int]] = [[i] for i in range(count)]

    # 每行维护当前最佳合并伙伴及最高相似度，避免每轮 O(N^2) 全矩阵扫描
    best_j = np.argmax(sim, axis=1)
    best_val = sim[np.arange(count), best_j]
    active_count = count

    while active_count > k:
        a = int(np.argmax(best_val))
        b = int(best_j[a])
        if a > b:
            a, b = b, a

        na, nb = sizes[a], sizes[b]
        total_size = na + nb
        # Lance-Williams 平均连接更新：s(A∪B, C) = (|A|*s(A,C) + |B|*s(B,C)) / (|A|+|B|)
        new_row = (na * sim[a] + nb * sim[b]) / total_size
        new_row[~active] = -np.inf
        new_row[a] = -np.inf
        new_row[b] = -np.inf

        sim[a, :] = new_row
        sim[:, a] = new_row
        sim[b, :] = -np.inf
        sim[:, b] = -np.inf

        sizes[a] = total_size
        active[b] = False
        best_val[b] = -np.inf
        best_j[b] = -1
        members[a].extend(members[b])
        members[b] = []
        active_count -= 1

        if active_count <= k:
            break

        # 更新新簇 a 的最佳伙伴
        ja = int(np.argmax(sim[a]))
        best_j[a] = ja
        best_val[a] = sim[a, ja]

        # 对受影响的活跃行（原最佳伙伴是 a 或 b）重算最大值；其余行只需 O(N) 与列 a 比较
        affected = active & ((best_j == a) | (best_j == b))
        affected[a] = False
        if np.any(affected):
            affected_rows = np.where(affected)[0]
            sub_j = np.argmax(sim[affected_rows], axis=1)
            best_j[affected_rows] = sub_j
            best_val[affected_rows] = sim[affected_rows, sub_j]

        unaffected = active & (~affected)
        unaffected[a] = False
        if np.any(unaffected):
            col_a = sim[:, a]
            improved = unaffected & (col_a > best_val)
            best_val[improved] = col_a[improved]
            best_j[improved] = a

    labels = np.empty(count, dtype=int)
    cluster_id = 0
    for idx in range(count):
        if active[idx]:
            labels[members[idx]] = cluster_id
            cluster_id += 1
    return labels


def choose_clusters(features: np.ndarray, requested: int, max_speakers: int) -> tuple[np.ndarray, int, float]:
    count = features.shape[0]
    if count < 2:
        return np.zeros(count, dtype=int), 1, -1.0
    if requested > 0:
        k = min(requested, count)
        labels = agglomerative(features, k)
        return labels, k, silhouette(features, labels)

    best_labels = np.zeros(count, dtype=int)
    best_k, best_score = 1, -1.0
    for k in range(2, min(max_speakers, count - 1) + 1):
        labels = agglomerative(features, k)
        score = silhouette(features, labels)
        if score > best_score:
            best_k, best_score, best_labels = k, score, labels

    if best_score < 0.15:  # 分不开时退回单人，避免硬切
        return np.zeros(count, dtype=int), 1, best_score
    return best_labels, best_k, best_score


def relabel_by_time(labels: np.ndarray, regions: list[tuple[float, float]]) -> dict[int, str]:
    order: list[int] = []
    for label in labels:
        if int(label) not in order:
            order.append(int(label))
    return {label: f"SPEAKER_{index:02d}" for index, label in enumerate(order)}


def assign_speakers(segments: list[dict], turns: list[dict]) -> list[dict]:
    enriched = []
    for segment in segments:
        start = float(segment.get("start", 0.0))
        end = float(segment.get("end", 0.0))
        duration = max(end - start, EPS)
        overlap: dict[str, float] = {}
        for turn in turns:
            shared = min(end, turn["end"]) - max(start, turn["start"])
            if shared > 0:
                overlap[turn["speaker"]] = overlap.get(turn["speaker"], 0.0) + shared

        item = dict(segment)
        if not overlap:
            item["speaker"] = None
            item["speaker_overlap_ratio"] = 0.0
            item["speaker_mixed"] = False
            item["speaker_low_confidence"] = True
        else:
            ranked = sorted(overlap.items(), key=lambda pair: pair[1], reverse=True)
            best, best_seconds = ranked[0]
            ratio = round(best_seconds / duration, 3)
            item["speaker"] = best
            item["speaker_overlap_ratio"] = ratio
            item["speaker_mixed"] = len(ranked) > 1 and ranked[1][1] / duration > 0.3
            item["speaker_low_confidence"] = ratio < 0.3
        enriched.append(item)
    return enriched


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()
    try:
        transcript = load_transcript(args.transcript)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as error:
        print(f"读取转录失败：{error}", file=sys.stderr)
        return 2
    if not transcript["segments"]:
        print("转录里没有片段，先完成 ASR。", file=sys.stderr)
        return 2

    if args.backend == "onnx" and not args.embedding_model:
        print("使用 --backend onnx 时必须指定 --embedding-model <path.onnx>。", file=sys.stderr)
        return 2

    audio = args.audio or Path((transcript.get("audio") or {}).get("path", ""))
    if not audio.is_file():
        print(f"音频不存在：{audio}\n用 --audio 指定原始录音。", file=sys.stderr)
        return 2

    try:
        waveform = load_audio(audio)
    except ImportError:
        print("缺少 faster-whisper 的解码模块，先安装 faster-whisper。", file=sys.stderr)
        return 3
    except Exception as error:
        print(f"解码音频失败：{error}", file=sys.stderr)
        return 2

    try:
        regions, active_vad_mode = detect_speech_regions(
            waveform,
            vad_mode=args.vad_mode,
            min_region_ms=args.min_region_ms,
            merge_gap_ms=args.merge_gap_ms,
        )
    except Exception as error:
        print(f"端点检测失败（vad_mode={args.vad_mode}）：{error}", file=sys.stderr)
        return 3
    regions = merge_regions(regions, args.merge_gap_ms / 1000.0)
    regions = [(s, e) for s, e in regions if e - s >= args.min_turn_ms / 1000.0]
    units = split_long_regions(regions)
    if not units:
        print("端点检测没有找到语音区间，检查录音音量或降低阈值。", file=sys.stderr)
        return 4

    if args.backend == "onnx":
        try:
            features, kept = extract_onnx_features(waveform, units, args.embedding_model)
        except (FileNotFoundError, ImportError, Exception) as error:
            print(f"ONNX 说话人特征提取失败：{error}", file=sys.stderr)
            return 3
    else:
        features, kept = extract_mfcc_features(waveform, units)

    if len(features) < 2:
        print("可用于聚类的区间不足两个，无法区分说话人。", file=sys.stderr)
        return 4

    raw_matrix = np.vstack(features)
    if args.backend == "onnx":
        matrix = raw_matrix
    else:
        imputed = impute_unvoiced_f0(raw_matrix)
        matrix = standardize(imputed, feature_weights(args.prosody_weight))

    labels, k, score = choose_clusters(matrix, args.num_speakers, args.max_speakers)
    raw_turns = [
        {"start": start, "end": end, "label": int(label)}
        for (start, end), label in zip(kept, labels)
    ]
    raw_turns = merge_short_turns(raw_turns, list(matrix), labels)
    labels = np.array([turn["label"] for turn in raw_turns])
    mapping = relabel_by_time(labels, [(t["start"], t["end"]) for t in raw_turns])
    turns = [
        {"start": round(turn["start"], 3), "end": round(turn["end"], 3),
         "speaker": mapping[int(turn["label"])]}
        for turn in raw_turns
    ]
    turns = smooth_turns(turns)

    enriched = assign_speakers(transcript["segments"], turns)
    assigned = sum(1 for item in enriched if item["speaker"])
    mixed = sum(1 for item in enriched if item["speaker_mixed"])

    stats: dict[str, dict] = {}
    for turn in turns:
        entry = stats.setdefault(turn["speaker"], {"speech_s": 0.0, "turn_count": 0})
        entry["speech_s"] = round(entry["speech_s"] + turn["end"] - turn["start"], 3)
        entry["turn_count"] += 1

    params = {
        "backend": args.backend,
        "embedding_model": str(args.embedding_model) if args.embedding_model else None,
        "vad_mode": active_vad_mode,
        "sample_rate": SAMPLE_RATE,
        "frame_ms": round(FRAME_SAMPLES / SAMPLE_RATE * 1000, 1),
        "hop_ms": round(HOP_SAMPLES / SAMPLE_RATE * 1000, 1),
        "n_mels": ONNX_N_MELS if args.backend == "onnx" else N_MELS,
        "n_mfcc": N_STATIC_MFCC if args.backend == "mfcc" else None,
        "delta_mfcc": args.backend == "mfcc",
        "cmvn": args.backend == "mfcc",
        "merge_gap_ms": args.merge_gap_ms,
        "min_turn_ms": args.min_turn_ms,
        "num_speakers": k,
        "max_speakers": args.max_speakers,
        "requested_speakers": args.num_speakers,
        "prosody_weight": args.prosody_weight if args.backend == "mfcc" else None,
        "min_region_ms": args.min_region_ms,
        "smooth_turn_ms": 600,
        "method": "cosine-average-link-lw",
        "silhouette": round(score, 4),
    }

    result = dict(transcript)
    result["segments"] = enriched
    result["diarization"] = {
        "params": params,
        "num_speakers": k,
        "speaker_stats": stats,
        "assigned_segments": assigned,
        "mixed_segments": mixed,
        "turns_path": str(args.turns_output),
    }

    atomic_write_json(args.output, result)
    atomic_write_json(
        args.turns_output,
        {
            "audio_id": (transcript.get("audio") or {}).get("audio_id"),
            "params": params,
            "speaker_stats": stats,
            "turns": turns,
        },
    )

    print(f"后端：{args.backend}    语音区间：{len(regions)} 段，聚类单元：{len(kept)} 个")
    print(f"聚类结果：k={k}，轮廓系数 {score:.3f}")
    for name, entry in stats.items():
        print(f"  {name}: {entry['speech_s']:.1f} 秒 / {entry['turn_count']} 段")
    print(f"片段归属：{assigned}/{len(enriched)} 条有说话人，{mixed} 条标记为跨说话人")
    print(f"已保存：{args.output}")
    print(f"已保存：{args.turns_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
