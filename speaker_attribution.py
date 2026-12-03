"""说话人分段：用 Lab1 的端点检测 + Lab2 的 MFCC 聚类，为转录片段补 speaker 字段。

用法（PowerShell）：
    D:\\miniconda3\\envs\\yolov8\\python.exe speaker_attribution.py `
        --transcript outputs\\transcript\\transcript.json --num-speakers 2

    # 人数未知时自动用轮廓系数在 2..max-speakers 之间选
    D:\\miniconda3\\envs\\yolov8\\python.exe speaker_attribution.py --transcript ...

流程：
    1. 解码音频为 16 kHz 单声道
    2. 25 ms 帧 / 10 ms 帧移，计算对数能量与过零率，做端点检测
    3. 合并短停顿、切分过长区间，得到聚类单元
    4. 每个单元提取 13 维 MFCC 的均值与标准差（26 维）
    5. 标准化后用余弦距离的层次聚类（平均连接）
    6. 聚类单元按首次出现映射为 SPEAKER_00…
    7. 按时间交集把说话人写入每个 ASR 片段，并记录重叠比例

说明：
    - 这是课程项目内的简化 diarization，不是说话人识别，没有注册名单。
    - 抢话、重叠、极短片段会让归属出错，这些片段会在 speaker_mixed 中标出。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_TRANSCRIPT = SCRIPT_DIR / "outputs" / "transcript" / "transcript.json"
DEFAULT_OUTPUT = SCRIPT_DIR / "outputs" / "diarization" / "transcript_with_speaker.json"
DEFAULT_TURNS = SCRIPT_DIR / "outputs" / "diarization" / "diarization.json"

SAMPLE_RATE = 16000
FRAME_SAMPLES = 400          # 25 ms
HOP_SAMPLES = 160            # 10 ms
N_FFT = 512
N_MELS = 40
N_MFCC = 13
PREEMPHASIS = 0.97
EPS = 1e-12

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="基于 MFCC 聚类的说话人分段")
    parser.add_argument("--transcript", type=Path, default=DEFAULT_TRANSCRIPT)
    parser.add_argument("--audio", type=Path, help="原始音频；省略时读取 transcript 里的 path")
    parser.add_argument("--num-speakers", type=int, default=0, help="已知人数；0 表示自动选择")
    parser.add_argument("--max-speakers", type=int, default=4)
    parser.add_argument("--merge-gap-ms", type=int, default=200)
    parser.add_argument("--min-turn-ms", type=int, default=300)
    parser.add_argument("--min-region-ms", dest="min_region_ms", type=int, default=MIN_REGION_MS,
                        help="短于此值的语音区间直接丢弃，默认 300 毫秒")
    parser.add_argument("--prosody-weight", dest="prosody_weight", type=float, default=6.0,
                        help="F0/能量特征在聚类中的权重，默认 6.0")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--turns-output", type=Path, default=DEFAULT_TURNS)
    return parser.parse_args()


def load_transcript(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"转录文件不存在：{path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data.get("segments"), list):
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


def mel_filterbank() -> np.ndarray:
    edges = mel_to_hz(np.linspace(hz_to_mel(np.array(0.0)), hz_to_mel(np.array(SAMPLE_RATE / 2)), N_MELS + 2))
    fft_hz = np.fft.rfftfreq(N_FFT, d=1 / SAMPLE_RATE)
    bank = np.zeros((N_MELS, fft_hz.size), dtype=np.float64)
    for band in range(N_MELS):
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


MEL_BANK = mel_filterbank()
DCT_MATRIX = dct_matrix()
WINDOW = np.hanning(FRAME_SAMPLES)


def region_feature(waveform: np.ndarray, start: float, end: float) -> np.ndarray | None:
    first = int(round(start * SAMPLE_RATE))
    last = int(round(end * SAMPLE_RATE))
    first = max(0, first - FRAME_SAMPLES // 2)
    segment = waveform[first:last + FRAME_SAMPLES // 2]
    if segment.size < FRAME_SAMPLES:
        segment = np.pad(segment, (0, FRAME_SAMPLES - segment.size))
    if segment.size < 2:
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
    mfcc = (DCT_MATRIX @ log_mel)[:N_MFCC]

    energy = np.log(np.mean(raw_frames * raw_frames, axis=1) + EPS)
    f0 = estimate_f0(segment)
    voiced = f0[f0 > 0]
    f0_mean = float(np.mean(voiced)) if voiced.size else 0.0
    f0_std = float(np.std(voiced)) if voiced.size else 0.0
    voiced_ratio = float(np.mean(f0 > 0)) if f0.size else 0.0

    return np.concatenate([
        mfcc.mean(axis=1),
        mfcc.std(axis=1),
        np.array([f0_mean, f0_std, voiced_ratio, energy.mean(), energy.std()]),
    ])


def estimate_f0(segment: np.ndarray) -> np.ndarray:
    """自相关基频估计，返回逐帧 F0；清音帧记为 0。"""
    if segment.size < F0_FRAME_SAMPLES:
        segment = np.pad(segment, (0, F0_FRAME_SAMPLES - segment.size))
    total = 1 + (segment.size - F0_FRAME_SAMPLES) // HOP_SAMPLES
    offsets = np.arange(F0_FRAME_SAMPLES)
    starts = np.arange(total) * HOP_SAMPLES
    frames = segment[starts[:, None] + offsets[None, :]].astype(np.float64)
    frames -= frames.mean(axis=1, keepdims=True)

    n_fft = 1 << int(np.ceil(np.log2(2 * F0_FRAME_SAMPLES)))
    spectrum = np.fft.rfft(frames, n=n_fft, axis=1)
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
    best = np.where(has_candidate, np.argmax(candidate, axis=1), np.argmax(region, axis=1))

    f0 = SAMPLE_RATE / (best + min_lag).astype(np.float64)
    f0[peak < VOICING_THRESHOLD] = 0.0
    return f0


def standardize(features: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    normalized = (features - mean) / scale
    if weights is not None:
        normalized = normalized * weights
    return normalized


def feature_weights(prosody_weight: float) -> np.ndarray:
    """MFCC 均值/标准差各占 1，F0 与能量共 5 维按 prosody_weight 加权。"""
    return np.concatenate([
        np.ones(2 * N_MFCC),
        np.full(5, max(prosody_weight, 0.0)),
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
    scores = []
    for index in range(features.shape[0]):
        own = labels[index]
        same = np.where(labels == own)[0]
        same = same[same != index]
        if same.size == 0:
            scores.append(0.0)
            continue
        a = float(np.mean(distance[index, same]))
        b = min(
            float(np.mean(distance[index, np.where(labels == other)[0]]))
            for other in unique if other != own
        )
        scores.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return float(np.mean(scores))


def agglomerative(features: np.ndarray, k: int) -> np.ndarray:
    """平均连接的层次聚类，余弦相似度取最大者为优先合并。"""
    count = features.shape[0]
    similarity = cosine_similarity(features)
    clusters: list[list[int]] = [[i] for i in range(count)]

    while len(clusters) > k:
        best_pair = (0, 1)
        best_score = -np.inf
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                score = float(similarity[np.ix_(clusters[a], clusters[b])].mean())
                if score > best_score:
                    best_score = score
                    best_pair = (a, b)
        a, b = best_pair
        clusters[a] = clusters[a] + clusters[b]
        del clusters[b]

    labels = np.empty(count, dtype=int)
    for cluster_index, members in enumerate(clusters):
        labels[members] = cluster_index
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

    energy, zcr = frame_features(waveform)
    regions = detect_regions(energy, zcr, args.min_region_ms)
    regions = merge_regions(regions, args.merge_gap_ms / 1000.0)
    regions = [(s, e) for s, e in regions if e - s >= args.min_turn_ms / 1000.0]
    units = split_long_regions(regions)
    if not units:
        print("端点检测没有找到语音区间，检查录音音量或降低阈值。", file=sys.stderr)
        return 4

    features, kept = [], []
    for start, end in units:
        vector = region_feature(waveform, start, end)
        if vector is not None and np.isfinite(vector).all():
            features.append(vector)
            kept.append((start, end))
    if len(features) < 2:
        print("可用于聚类的区间不足两个，无法区分说话人。", file=sys.stderr)
        return 4

    matrix = standardize(np.vstack(features), feature_weights(args.prosody_weight))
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
        "sample_rate": SAMPLE_RATE,
        "frame_ms": round(FRAME_SAMPLES / SAMPLE_RATE * 1000, 1),
        "hop_ms": round(HOP_SAMPLES / SAMPLE_RATE * 1000, 1),
        "n_mels": N_MELS,
        "n_mfcc": N_MFCC,
        "merge_gap_ms": args.merge_gap_ms,
        "min_turn_ms": args.min_turn_ms,
        "num_speakers": k,
        "max_speakers": args.max_speakers,
        "requested_speakers": args.num_speakers,
        "prosody_weight": args.prosody_weight,
        "min_region_ms": args.min_region_ms,
        "smooth_turn_ms": 600,
        "method": "cosine-average-link",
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

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    args.turns_output.parent.mkdir(parents=True, exist_ok=True)
    args.turns_output.write_text(
        json.dumps({"audio_id": (transcript.get("audio") or {}).get("audio_id"),
                    "params": params, "speaker_stats": stats, "turns": turns},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"语音区间：{len(regions)} 段，聚类单元：{len(kept)} 个")
    print(f"聚类结果：k={k}，轮廓系数 {score:.3f}")
    for name, entry in stats.items():
        print(f"  {name}: {entry['speech_s']:.1f} 秒 / {entry['turn_count']} 段")
    print(f"片段归属：{assigned}/{len(enriched)} 条有说话人，{mixed} 条标记为跨说话人")
    print(f"已保存：{args.output}")
    print(f"已保存：{args.turns_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
