"""计算中文 CER（含 S/D/I）与说话人归属正确率。

用法（PowerShell）：
    D:\\miniconda3\\envs\\yolov8\\python.exe evaluate.py `
        --transcript outputs\\diarization\\transcript_with_speaker.json `
        --reference data\\ref\\meeting_01.json

    # 说话人时间线更细时，可直接用 diarization.json 的 turns 评价
    D:\\miniconda3\\envs\\yolov8\\python.exe evaluate.py --transcript ... --reference ... --turns outputs\\diarization\\diarization.json

人工参考格式（两种都支持）：
    {"audio_id": "meeting_01", "segments": [
        {"start": 0.0, "end": 3.0, "speaker": "SPK1", "text": "周五提交第一版原型。"}
    ]}
    或直接给一个 segments 列表。

口径说明：
    - CER = (S + D + I) / N_ref，分母是参考字符数；文本先做 NFKC、转小写、去标点与空白。
    - 说话人标签是匿名的，评价前先用重叠时长求最优一对一映射（k <= 5 时穷举）。
    - 归属正确率按参考轮次计算；同时给出按重叠时长加权的正确率。
    - 参考与预测的文本都按 start 排序后拼接，忽略切分差异。
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from itertools import permutations
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_TRANSCRIPT = SCRIPT_DIR / "outputs" / "diarization" / "transcript_with_speaker.json"
DEFAULT_OUTPUT = SCRIPT_DIR / "outputs" / "evaluation" / "report.json"

MAX_ALIGN_CELLS = 25_000_000   # 对齐矩阵上限，约 5000 × 5000
MAX_MAPPING_SPEAKERS = 5       # 超过 5 人不再穷举标签映射


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CER 与说话人归属正确率")
    parser.add_argument("--transcript", type=Path, default=DEFAULT_TRANSCRIPT, help="ASR 输出的转录文件")
    parser.add_argument("--reference", type=Path, required=True, help="人工参考 JSON")
    parser.add_argument("--turns", type=Path, help="可选的 diarization.json，用其中的 turns 评价说话人")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--keep-punctuation", action="store_true", help="保留标点，只去空白")
    return parser.parse_args()


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"文件不存在：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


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


def speaker_mapping(reference: list[dict], hypothesis: list[dict]) -> tuple[dict[str, str], dict[str, dict[str, float]]]:
    ref_names = sorted({item.get("speaker") for item in reference if item.get("speaker")})
    hyp_names = sorted({item.get("speaker") for item in hypothesis if item.get("speaker")})
    matrix = {ref: {hyp: 0.0 for hyp in hyp_names} for ref in ref_names}

    for ref_turn in reference:
        ref_name = ref_turn.get("speaker")
        if not ref_name:
            continue
        for hyp_turn in hypothesis:
            hyp_name = hyp_turn.get("speaker")
            if not hyp_name:
                continue
            shared = overlap_seconds(ref_turn, hyp_turn)
            if shared > 0:
                matrix[ref_name][hyp_name] += shared

    if not ref_names or not hyp_names:
        return {}, matrix
    if max(len(ref_names), len(hyp_names)) > MAX_MAPPING_SPEAKERS:
        raise ValueError(f"说话人数超过 {MAX_MAPPING_SPEAKERS}，请改用匈牙利算法实现")

    if len(ref_names) <= len(hyp_names):
        targets = ref_names
        candidates = hyp_names
    else:
        durations = {
            name: sum(float(item["end"]) - float(item["start"]) for item in reference
                      if item.get("speaker") == name)
            for name in ref_names
        }
        targets = sorted(ref_names, key=lambda name: durations[name], reverse=True)[:len(hyp_names)]
        candidates = hyp_names

    best_mapping: dict[str, str] = {}
    best_score = -1.0
    for permutation in permutations(candidates, len(targets)):
        score = sum(matrix[ref][hyp] for ref, hyp in zip(targets, permutation))
        if score > best_score:
            best_score = score
            best_mapping = dict(zip(targets, permutation))
    return best_mapping, matrix


def evaluate_speakers(reference: list[dict], hypothesis: list[dict]) -> dict:
    ref_turns = [item for item in reference if item.get("speaker")]
    if not ref_turns:
        return {"available": False, "reason": "参考里没有 speaker 字段"}
    if not any(item.get("speaker") for item in hypothesis):
        return {"available": False, "reason": "预测里没有 speaker 字段，先跑 speaker_attribution.py"}

    mapping, matrix = speaker_mapping(reference, hypothesis)
    correct = 0
    correct_seconds = 0.0
    unassigned = 0
    confusion: dict[str, dict[str, float]] = {}
    total_seconds = 0.0

    for ref_turn in ref_turns:
        duration = float(ref_turn["end"]) - float(ref_turn["start"])
        total_seconds += duration
        overlap: dict[str, float] = {}
        for hyp_turn in hypothesis:
            hyp_name = hyp_turn.get("speaker")
            if not hyp_name:
                continue
            shared = overlap_seconds(ref_turn, hyp_turn)
            if shared > 0:
                overlap[hyp_name] = overlap.get(hyp_name, 0.0) + shared

        ref_name = ref_turn["speaker"]
        confusion.setdefault(ref_name, {})
        if not overlap:
            unassigned += 1
            confusion[ref_name]["<未归属>"] = confusion[ref_name].get("<未归属>", 0.0) + duration
            continue

        best_hyp = max(overlap.items(), key=lambda pair: pair[1])
        confusion[ref_name][best_hyp[0]] = confusion[ref_name].get(best_hyp[0], 0.0) + best_hyp[1]
        if mapping.get(ref_name) == best_hyp[0]:
            correct += 1
            correct_seconds += min(best_hyp[1], duration)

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
        rtf = (transcript.get("timing") or {}).get("rtf")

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

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"CER = ({substitutions}+{deletions}+{insertions}) / {len(reference_text)} = {cer:.2%}")
    if speaker_report.get("available"):
        print(f"说话人归属正确率：{speaker_report['accuracy']:.2%} "
              f"({speaker_report['correct_turns']}/{speaker_report['reference_turns']})，"
              f"按时长加权 {speaker_report['duration_weighted_accuracy']:.2%}")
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
