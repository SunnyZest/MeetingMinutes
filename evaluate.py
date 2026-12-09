"""计算中文 CER（含 S/D/I）、说话人归属正确率与标准 DER（Diarization Error Rate）。

用法（PowerShell）：
    .\\.venv\\Scripts\\python.exe evaluate.py `
        --transcript outputs\\diarization\\transcript_with_speaker.json `
        --reference data\\ref\\meeting_01.json

    # 说话人时间线更细时，可直接用 diarization.json 的 turns 评价
    .\\.venv\\Scripts\\python.exe evaluate.py --transcript ... --reference ... --turns outputs\\diarization\\diarization.json

人工参考格式（两种都支持）：
    {"audio_id": "meeting_01", "segments": [
        {"start": 0.0, "end": 3.0, "speaker": "SPK1", "text": "周五提交第一版原型。"}
    ]}
    或直接给一个 segments 列表。

口径说明：
    - CER = (S + D + I) / N_ref，分母是参考字符数；文本先做 NFKC、转小写、去标点与空白。
    - 说话人标签是匿名的，评价前先用匈牙利算法（Kuhn-Munkres）按重叠时长求全局最优一对一映射，
      支持任意人数与参考/预测人数不等场景。
    - 归属正确率按参考轮次计算；同时给出按重叠时长加权的正确率、完整混淆矩阵与标准 DER。
    - 参考与预测的文本都按 start 排序后拼接，忽略切分差异。
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np

from common import atomic_write_json, load_json as _common_load_json

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_TRANSCRIPT = SCRIPT_DIR / "outputs" / "diarization" / "transcript_with_speaker.json"
DEFAULT_OUTPUT = SCRIPT_DIR / "outputs" / "evaluation" / "report.json"

MAX_ALIGN_CELLS = 25_000_000   # 对齐矩阵上限，约 5000 × 5000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CER、说话人归属正确率与 DER")
    parser.add_argument("--transcript", type=Path, default=DEFAULT_TRANSCRIPT, help="ASR 输出的转录文件")
    parser.add_argument("--reference", type=Path, required=True, help="人工参考 JSON")
    parser.add_argument("--turns", type=Path, help="可选的 diarization.json，用其中的 turns 评价说话人")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--keep-punctuation", action="store_true", help="保留标点，只去空白")
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return _common_load_json(path)


def read_segments(path: Path) -> list[dict]:
    data = load_json(path)
    items = data.get("segments") if isinstance(data, dict) else data
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path.name} 里没有 segments")
    offset = 0.0
    if isinstance(data, dict) and isinstance(data.get("clip"), dict):
        offset = float(data["clip"].get("start", 0.0) or 0.0)
    for item in items:
        if "start" not in item or "end" not in item:
            raise ValueError(f"{path.name} 的片段缺少 start/end")
    shifted = []
    for item in items:
        copy = dict(item)
        copy["start"] = round(float(item["start"]) - offset, 3)
        copy["end"] = round(float(item["end"]) - offset, 3)
        shifted.append(copy)
    return sorted(shifted, key=lambda item: float(item["start"]))


def normalize_text(text: str, keep_punctuation: bool) -> str:
    text = unicodedata.normalize("NFKC", str(text)).lower()
    if keep_punctuation:
        return "".join(ch for ch in text if not ch.isspace())
    return "".join(
        ch for ch in text
        if not ch.isspace() and not unicodedata.category(ch).startswith("P")
    )


def join_text(segments: list[dict], keep_punctuation: bool) -> str:
    return "".join(normalize_text(item.get("text", ""), keep_punctuation) for item in segments)


def align_counts(reference: str, hypothesis: str) -> tuple[int, int, int]:
    """最小编辑距离回溯，返回 (S, D, I)。"""
    n, m = len(reference), len(hypothesis)
    if n == 0:
        return 0, 0, m
    if m == 0:
        return 0, n, 0
    if n * m > MAX_ALIGN_CELLS:
        raise ValueError(f"文本过长（{n}×{m}），请缩短评价片段或分段计算")

    matrix = np.empty((n + 1, m + 1), dtype=np.int32)
    matrix[:, 0] = np.arange(n + 1, dtype=np.int32)
    matrix[0, :] = np.arange(m + 1, dtype=np.int32)
    hyp_codes = np.frombuffer(hypothesis.encode("utf-32-le"), dtype=np.uint32).astype(np.int64)
    columns = np.arange(1, m + 1, dtype=np.int32)

    for row in range(1, n + 1):
        previous = matrix[row - 1]
        cost = (hyp_codes != ord(reference[row - 1])).astype(np.int32)
        local = np.minimum(previous[1:] + 1, previous[:-1] + cost)
        matrix[row, 1:] = columns + np.minimum.accumulate(local - columns)

    substitutions = deletions = insertions = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            same = reference[i - 1] == hypothesis[j - 1]
            if matrix[i, j] == matrix[i - 1, j - 1] + (0 if same else 1):
                substitutions += 0 if same else 1
                i -= 1
                j -= 1
                continue
        if i > 0 and matrix[i, j] == matrix[i - 1, j] + 1:
            deletions += 1
            i -= 1
        else:
            insertions += 1
            j -= 1
    return substitutions, deletions, insertions


def overlap_seconds(turn_a: dict, turn_b: dict) -> float:
    return min(float(turn_a["end"]), float(turn_b["end"])) - max(float(turn_a["start"]), float(turn_b["start"]))


def merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """合并重叠或相接的区间，返回按起点排序的不相交正长度区间列表。"""
    cleaned = sorted((float(s), float(e)) for s, e in intervals if float(e) > float(s))
    if not cleaned:
        return []
    merged: list[tuple[float, float]] = [cleaned[0]]
    for start, end in cleaned[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def hungarian_max_weight(weights: np.ndarray) -> list[tuple[int, int]]:
    """精确匈牙利算法（Kuhn-Munkres，O(n^3)），求解任意维矩形矩阵的最大权一对一匹配。"""
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 2 or w.shape[0] == 0 or w.shape[1] == 0:
        return []
    rows, cols = w.shape
    n = max(rows, cols)
    padded = np.zeros((n, n), dtype=np.float64)
    padded[:rows, :cols] = w
    max_val = float(np.max(padded))
    cost = max_val - padded  # 非负最小化代价矩阵

    # 1-indexed Kuhn-Munkres 最短增广路实现
    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(n + 1, dtype=np.float64)
    p = np.zeros(n + 1, dtype=np.int64)
    way = np.zeros(n + 1, dtype=np.int64)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, np.inf, dtype=np.float64)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = int(p[j0])
            delta = np.inf
            j1 = 0
            row_cost = cost[i0 - 1]
            for j in range(1, n + 1):
                if not used[j]:
                    cur = row_cost[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = int(way[j0])
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    assignment: list[tuple[int, int]] = []
    for j in range(1, n + 1):
        r = int(p[j]) - 1
        c = j - 1
        if 0 <= r < rows and 0 <= c < cols:
            assignment.append((r, c))
    assignment.sort(key=lambda pair: pair[0])
    return assignment


def _group_merged_intervals(turns: list[dict]) -> dict[str, list[tuple[float, float]]]:
    raw: dict[str, list[tuple[float, float]]] = {}
    for item in turns:
        spk = item.get("speaker")
        if not spk:
            continue
        start = float(item["start"])
        end = float(item["end"])
        if end > start:
            raw.setdefault(str(spk), []).append((start, end))
    return {spk: merge_intervals(iv) for spk, iv in raw.items()}


def _intervals_overlap(a: list[tuple[float, float]], b: list[tuple[float, float]]) -> float:
    i = j = 0
    total = 0.0
    while i < len(a) and j < len(b):
        shared = min(a[i][1], b[j][1]) - max(a[i][0], b[j][0])
        if shared > 0:
            total += shared
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total


def speaker_mapping(reference: list[dict], hypothesis: list[dict]) -> tuple[dict[str, str], dict[str, dict[str, float]]]:
    ref_grouped = _group_merged_intervals(reference)
    hyp_grouped = _group_merged_intervals(hypothesis)
    ref_names = sorted(ref_grouped.keys())
    hyp_names = sorted(hyp_grouped.keys())
    matrix = {ref: {hyp: 0.0 for hyp in hyp_names} for ref in ref_names}

    for ref_name in ref_names:
        for hyp_name in hyp_names:
            matrix[ref_name][hyp_name] = _intervals_overlap(ref_grouped[ref_name], hyp_grouped[hyp_name])

    if not ref_names or not hyp_names:
        return {}, matrix

    weight_mat = np.array(
        [[matrix[r][h] for h in hyp_names] for r in ref_names],
        dtype=np.float64,
    )
    pairs = hungarian_max_weight(weight_mat)
    best_mapping = {
        ref_names[r]: hyp_names[c]
        for r, c in pairs
        if weight_mat[r, c] > 0.0
    }
    return best_mapping, matrix


def compute_der(
    reference: list[dict],
    hypothesis: list[dict],
    mapping: dict[str, str],
) -> dict[str, float | None]:
    """在合并区间事件扫描时间线上计算标准 NIST DER（miss + false_alarm + confusion）。"""
    ref_grouped = _group_merged_intervals(reference)
    hyp_grouped = _group_merged_intervals(hypothesis)

    events: dict[float, list[tuple[str, str, int]]] = {}
    for spk, ivs in ref_grouped.items():
        for start, end in ivs:
            events.setdefault(start, []).append(("ref", spk, 1))
            events.setdefault(end, []).append(("ref", spk, -1))
    for spk, ivs in hyp_grouped.items():
        for start, end in ivs:
            events.setdefault(start, []).append(("hyp", spk, 1))
            events.setdefault(end, []).append(("hyp", spk, -1))

    if not events:
        return {
            "der": None,
            "miss_s": 0.0,
            "false_alarm_s": 0.0,
            "confusion_s": 0.0,
            "scored_speech_s": 0.0,
        }

    times = sorted(events.keys())
    active_ref: set[str] = set()
    active_hyp: set[str] = set()
    miss_s = 0.0
    false_alarm_s = 0.0
    confusion_s = 0.0
    scored_speech_s = 0.0

    for idx, t in enumerate(times):
        for side, spk, delta in events[t]:
            target = active_ref if side == "ref" else active_hyp
            if delta > 0:
                target.add(spk)
            else:
                target.discard(spk)
        if idx + 1 >= len(times):
            break
        dt = times[idx + 1] - t
        if dt <= 0:
            continue
        n_ref = len(active_ref)
        n_hyp = len(active_hyp)
        scored_speech_s += n_ref * dt
        if n_ref > n_hyp:
            miss_s += (n_ref - n_hyp) * dt
        elif n_hyp > n_ref:
            false_alarm_s += (n_hyp - n_ref) * dt
        matched = sum(1 for r in active_ref if mapping.get(r) in active_hyp)
        confusion_s += max(0, min(n_ref, n_hyp) - matched) * dt

    der = (miss_s + false_alarm_s + confusion_s) / scored_speech_s if scored_speech_s > 0 else None
    return {
        "der": round(der, 4) if der is not None else None,
        "miss_s": round(miss_s, 3),
        "false_alarm_s": round(false_alarm_s, 3),
        "confusion_s": round(confusion_s, 3),
        "scored_speech_s": round(scored_speech_s, 3),
    }


def evaluate_speakers(reference: list[dict], hypothesis: list[dict]) -> dict:
    ref_turns = [item for item in reference if item.get("speaker")]
    if not ref_turns:
        return {"available": False, "reason": "参考里没有 speaker 字段"}
    if not any(item.get("speaker") for item in hypothesis):
        return {"available": False, "reason": "预测里没有 speaker 字段，先跑 speaker_attribution.py"}

    mapping, matrix = speaker_mapping(reference, hypothesis)
    hyp_grouped = _group_merged_intervals(hypothesis)
    all_hyp_merged = merge_intervals(
        [(float(h["start"]), float(h["end"])) for h in hypothesis if h.get("speaker")]
    )

    correct = 0
    correct_seconds = 0.0
    unassigned = 0
    confusion: dict[str, dict[str, float]] = {}
    total_seconds = 0.0

    for ref_turn in ref_turns:
        r_start = float(ref_turn["start"])
        r_end = float(ref_turn["end"])
        duration = max(0.0, r_end - r_start)
        total_seconds += duration
        ref_interval = [(r_start, r_end)]
        ref_name = str(ref_turn["speaker"])
        confusion.setdefault(ref_name, {})

        # 记录每个预测说话人在该参考轮次上的真实重叠秒数，以及该轮次内实际未归属秒数
        overlap: dict[str, float] = {}
        for hyp_name, hyp_ivs in hyp_grouped.items():
            shared = _intervals_overlap(ref_interval, hyp_ivs)
            if shared > 0:
                overlap[hyp_name] = shared
                confusion[ref_name][hyp_name] = confusion[ref_name].get(hyp_name, 0.0) + shared

        covered = _intervals_overlap(ref_interval, all_hyp_merged)
        unattributed = max(0.0, duration - covered)
        if unattributed > 1e-6:
            confusion[ref_name]["<未归属>"] = confusion[ref_name].get("<未归属>", 0.0) + unattributed

        if not overlap:
            unassigned += 1
            continue

        best_hyp = max(overlap.items(), key=lambda pair: pair[1])
        if mapping.get(ref_name) == best_hyp[0]:
            correct += 1
            correct_seconds += min(best_hyp[1], duration)

    der_stats = compute_der(reference, hypothesis, mapping)

    return {
        "available": True,
        "reference_speakers": len(matrix),
        "hypothesis_speakers": len(next(iter(matrix.values()))) if matrix else 0,
        "mapping": mapping,
        "reference_turns": len(ref_turns),
        "correct_turns": correct,
        "unassigned_turns": unassigned,
        "accuracy": round(correct / len(ref_turns), 4),
        "duration_weighted_accuracy": round(correct_seconds / total_seconds, 4) if total_seconds else None,
        "der": der_stats["der"],
        "miss_s": der_stats["miss_s"],
        "false_alarm_s": der_stats["false_alarm_s"],
        "confusion_s": der_stats["confusion_s"],
        "scored_speech_s": der_stats["scored_speech_s"],
        "confusion_seconds": {
            ref: {hyp: round(value, 2) for hyp, value in row.items()}
            for ref, row in confusion.items()
        },
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()
    try:
        transcript = load_json(args.transcript)
        reference = read_segments(args.reference)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as error:
        print(f"读取失败：{error}", file=sys.stderr)
        return 2

    segments = transcript.get("segments") if isinstance(transcript, dict) else transcript
    if not isinstance(segments, list) or not segments:
        print("转录文件里没有 segments。", file=sys.stderr)
        return 2
    segments = sorted(segments, key=lambda item: float(item["start"]))

    reference_text = join_text(reference, args.keep_punctuation)
    hypothesis_text = join_text(segments, args.keep_punctuation)
    if not reference_text:
        print("参考文本为空，无法计算 CER。", file=sys.stderr)
        return 2

    try:
        substitutions, deletions, insertions = align_counts(reference_text, hypothesis_text)
    except ValueError as error:
        print(f"CER 计算失败：{error}", file=sys.stderr)
        return 2
    errors = substitutions + deletions + insertions
    cer = errors / len(reference_text)

    hypothesis_turns = segments
    if args.turns:
        try:
            turns_data = load_json(args.turns)
            hypothesis_turns = turns_data.get("turns") or turns_data.get("segments") or []
        except (FileNotFoundError, json.JSONDecodeError) as error:
            print(f"读取 turns 失败：{error}", file=sys.stderr)
            return 2
    speaker_report = evaluate_speakers(reference, hypothesis_turns)

    rtf = None
    if isinstance(transcript, dict):
        timing = transcript.get("timing") or {}
        rtf = timing.get("rtf") if timing.get("rtf") is not None else timing.get("mean_rtf")

    report = {
        "audio_id": (transcript.get("audio") or {}).get("audio_id") if isinstance(transcript, dict) else None,
        "files": {
            "transcript": str(args.transcript),
            "reference": str(args.reference),
            "turns": str(args.turns) if args.turns else None,
        },
        "normalization": "NFKC + 小写 + " + ("去空白" if args.keep_punctuation else "去标点与空白"),
        "asr": {
            "cer": round(cer, 4),
            "substitutions": substitutions,
            "deletions": deletions,
            "insertions": insertions,
            "reference_chars": len(reference_text),
            "hypothesis_chars": len(hypothesis_text),
            "rtf": rtf,
        },
        "speaker": speaker_report,
    }

    atomic_write_json(args.output, report)

    print(f"CER = ({substitutions}+{deletions}+{insertions}) / {len(reference_text)} = {cer:.2%}")
    if speaker_report.get("available"):
        der_text = f"，DER {speaker_report['der']:.2%}" if speaker_report.get("der") is not None else ""
        print(f"说话人归属正确率：{speaker_report['accuracy']:.2%} "
              f"({speaker_report['correct_turns']}/{speaker_report['reference_turns']})，"
              f"按时长加权 {speaker_report['duration_weighted_accuracy']:.2%}{der_text}")
        print(f"DER 拆解：miss={speaker_report['miss_s']:.2f}s / "
              f"fa={speaker_report['false_alarm_s']:.2f}s / "
              f"conf={speaker_report['confusion_s']:.2f}s / "
              f"scored={speaker_report['scored_speech_s']:.2f}s")
        print(f"标签映射：{speaker_report['mapping']}")
        if speaker_report["unassigned_turns"]:
            print(f"未归属轮次：{speaker_report['unassigned_turns']}")
    else:
        print(f"说话人指标跳过：{speaker_report.get('reason')}")
    if rtf is not None:
        print(f"RTF（来自转录文件）：{rtf}")
    print(f"已保存：{args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
