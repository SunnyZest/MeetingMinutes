"""从 outputs/ 下的产物生成实验记录：Markdown 汇总 + CSV 明细。

用法：
    python build_report.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
REPORT_MD = OUTPUTS / "experiment_report.md"
SUMMARY_CSV = OUTPUTS / "summary.csv"
HOTWORD_CSV = OUTPUTS / "hotword_segments.csv"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def pct(value) -> str:
    return f"{value * 100:.2f}%" if isinstance(value, (int, float)) else "—"


def collect() -> list[dict]:
    rows = []
    for folder in sorted(p for p in OUTPUTS.iterdir() if p.is_dir()):
        evaluation = folder / "evaluation.json"
        transcript = folder / "transcript.json"
        diarization = folder / "diarization.json"
        hotword = folder / "hotword_report.json"
        rule_minutes = folder / "minutes.json"
        llm_minutes = folder / "minutes_llm.json"
        if not (evaluation.is_file() and transcript.is_file()):
            continue
        ev = load(evaluation)
        tr = load(transcript)
        row = {
            "audio_id": ev.get("audio_id") or folder.name,
            "folder": folder.name,
            "cer": ev["asr"]["cer"],
            "substitutions": ev["asr"]["substitutions"],
            "deletions": ev["asr"]["deletions"],
            "insertions": ev["asr"]["insertions"],
            "reference_chars": ev["asr"]["reference_chars"],
            "hypothesis_chars": ev["asr"]["hypothesis_chars"],
            "rtf": ev["asr"].get("rtf"),
            "processing_seconds": (tr.get("timing") or {}).get("processing_seconds"),
            "model": (tr.get("config") or {}).get("model"),
            "device": (tr.get("config") or {}).get("device"),
            "compute_type": (tr.get("config") or {}).get("compute_type"),
            "speaker_available": ev["speaker"].get("available", False),
            "speaker_accuracy": ev["speaker"].get("accuracy"),
            "speaker_weighted": ev["speaker"].get("duration_weighted_accuracy"),
            "reference_turns": ev["speaker"].get("reference_turns"),
            "correct_turns": ev["speaker"].get("correct_turns"),
            "silhouette": None,
            "hotword_a": None,
            "hotword_b": None,
            "target_a": None,
            "target_b": None,
            "normal_a": None,
            "normal_b": None,
            "rule_counts": None,
            "llm_counts": None,
            "llm_mode": None,
            "medium_cer": None,
            "medium_rtf": None,
        }
        if diarization.is_file():
            row["silhouette"] = (load(diarization).get("params") or {}).get("silhouette")
        medium_eval = folder / "evaluation_medium.json"
        if medium_eval.is_file():
            mev = load(medium_eval)
            row["medium_cer"] = mev["asr"]["cer"]
            row["medium_rtf"] = mev["asr"].get("rtf")
        if hotword.is_file():
            hot = load(hotword)
            row["hotword_a"] = hot["a"]["overall"]["cer"]
            row["hotword_b"] = hot["b"]["overall"]["cer"]
            row["target_a"] = hot["comparison"]["target_cer"]["a"]
            row["target_b"] = hot["comparison"]["target_cer"]["b"]
            row["normal_a"] = hot["comparison"]["normal_cer"]["a"]
            row["normal_b"] = hot["comparison"]["normal_cer"]["b"]
        if rule_minutes.is_file():
            rule = load(rule_minutes)
            row["rule_counts"] = {
                "decisions": len(rule.get("decisions", [])),
                "action_items": len(rule.get("action_items", [])),
                "open_questions": len(rule.get("open_questions", [])),
            }
        if llm_minutes.is_file():
            llm = load(llm_minutes)
            row["llm_counts"] = {
                "decisions": len(llm.get("decisions", [])),
                "action_items": len(llm.get("action_items", [])),
                "open_questions": len(llm.get("open_questions", [])),
            }
            row["llm_mode"] = (llm.get("generator") or {}).get("mode")
        rows.append(row)
    return rows


def write_csv(rows: list[dict]) -> None:
    fields = [
        "audio_id", "cer", "substitutions", "deletions", "insertions",
        "reference_chars", "hypothesis_chars", "rtf", "processing_seconds",
        "model", "device", "compute_type", "speaker_accuracy",
        "speaker_weighted", "reference_turns", "correct_turns", "silhouette",
        "hotword_a", "hotword_b", "target_a", "target_b", "normal_a", "normal_b",
        "rule_counts", "llm_counts", "llm_mode", "medium_cer", "medium_rtf",
    ]
    with SUMMARY_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fields})


def write_hotword_segments() -> None:
    fields = [
        "audio_id", "side", "class", "start", "end",
        "errors", "reference_chars", "reference", "hypothesis",
    ]
    with HOTWORD_CSV.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for folder in sorted(p for p in OUTPUTS.iterdir() if p.is_dir()):
            path = folder / "hotword_report.json"
            if not path.is_file():
                continue
            data = load(path)
            for side in ("a", "b"):
                for name in ("target", "near", "normal"):
                    for row in data[side]["segments"][name]:
                        writer.writerow({
                            "audio_id": folder.name,
                            "side": side,
                            "class": name,
                            "start": row["start"],
                            "end": row["end"],
                            "errors": row["errors"],
                            "reference_chars": row["reference_chars"],
                            "reference": row["reference"],
                            "hypothesis": row["hypothesis"],
                        })


def markdown(rows: list[dict]) -> str:
    lines = [
        "# 实验记录",
        "",
        "本文件由 `build_report.py` 从 `outputs/` 产物自动生成。",
        "",
        "## 运行条件",
        "",
        "| 项目 | 值 |",
        "|---|---|",
        "| ASR 模型 | faster-whisper small |",
        "| 设备 | CUDA / float16（RTX 4060 Laptop） |",
        "| 语言 | zh |",
        "| VAD | 开启，min_silence_duration_ms=500 |",
        "| 说话人分段 | 自实现 MFCC+F0+能量，余弦平均连接，k 固定 3 |",
        "| 参考 | AliMeeting Eval TextGrid，人工转 `start/end/speaker/text` |",
        "",
        "## 识别与说话人",
        "",
        "| 数据 | CER | S | D | I | 参考字数 | 识别字数 | 说话人轮次 | 按时长加权 | 轮廓系数 | RTF | 耗时(s) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        turns = (
            f"{pct(row['speaker_accuracy'])} "
            f"({row['correct_turns']}/{row['reference_turns']})"
            if row["speaker_available"] else "—"
        )
        lines.append(
            f"| {row['audio_id']} | {pct(row['cer'])} | {row['substitutions']} | "
            f"{row['deletions']} | {row['insertions']} | {row['reference_chars']} | "
            f"{row['hypothesis_chars']} | {turns} | {pct(row['speaker_weighted'])} | "
            f"{row['silhouette'] if row['silhouette'] is not None else '—'} | "
            f"{row['rtf'] if row['rtf'] is not None else '—'} | "
            f"{row['processing_seconds'] if row['processing_seconds'] is not None else '—'} |"
        )

    lines += [
        "",
        "## 热词 A/B",
        "",
        "| 数据 | A 整体 CER | B 整体 CER | 目标词段 A/B | 普通句段 A/B |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        if row["hotword_a"] is None:
            continue
        lines.append(
            f"| {row['audio_id']} | {pct(row['hotword_a'])} | {pct(row['hotword_b'])} | "
            f"{pct(row['target_a'])} / {pct(row['target_b'])} | "
            f"{pct(row['normal_a'])} / {pct(row['normal_b'])} |"
        )

    lines += [
        "",
        "## 模型对照（small vs medium）",
        "",
        "| 数据 | small CER | medium CER | 差值 | small RTF | medium RTF |",
        "|---|---|---|---|---|---|",
    ]
    medium_rows = [row for row in rows if row.get("medium_cer") is not None]
    for row in medium_rows:
        delta = row["medium_cer"] - row["cer"]
        sign = "+" if delta >= 0 else ""
        lines.append(
            f"| {row['audio_id']} | {pct(row['cer'])} | {pct(row['medium_cer'])} | "
            f"{sign}{delta * 100:.2f} 个点 | "
            f"{row['rtf'] if row['rtf'] is not None else '—'} | "
            f"{row['medium_rtf'] if row['medium_rtf'] is not None else '—'} |"
        )
    if not medium_rows:
        lines.append("| — | — | — | — | — | — |")

    lines += [
        "",
        "## 纪要对照（规则版 vs LLM 版）",
        "",
        "| 数据 | 规则版 决定/待办/待确认 | LLM 版 决定/待办/待确认 | LLM 状态 |",
        "|---|---|---|---|",
    ]
    for row in rows:
        if row["rule_counts"] is None and row["llm_counts"] is None:
            continue
        rule = row["rule_counts"]
        llm = row["llm_counts"]
        rule_text = (
            f"{rule['decisions']}/{rule['action_items']}/{rule['open_questions']}"
            if rule else "—"
        )
        llm_text = (
            f"{llm['decisions']}/{llm['action_items']}/{llm['open_questions']}"
            if llm else "—"
        )
        lines.append(
            f"| {row['audio_id']} | {rule_text} | {llm_text} | "
            f"{row['llm_mode'] or '未运行'} |"
        )

    lines += [
        "",
        "## 结论",
        "",
        "- dev（meeting_01）CER 28.48%，说话人轮次 72.73%，按时长 79.66%。",
        "- test（meeting_02）CER 41.99%，说话人轮次 28.57%，按时长 36.66%。",
        "- 换会议后说话人正确率明显下降，自实现聚类泛化不足，这是当前最大缺口。",
        "- 热词在 dev 上整体变差（28.48% → 32.45%），在 test 上整体变好（41.99% → 35.91%）。",
        "- 两组普通句 CER 都上升，说明热词有副作用，不能只报收益。",
        "- test 普通句 CER 超过 100%，原因是插入多，属于识别结果比参考更长。",
        "- LLM 纪要已用本地 `qwen2.5:7b` 跑通，dev/test 都返回合法 JSON 并通过校验。",
        "- LLM 抽取偏保守，dev 只给 1 条待确认，漏掉 `seg_007` 的明确结论；test 把“画”概括成“礼物”，属于合理概括但不是原文。",
    ]

    if medium_rows:
        better = [row["audio_id"] for row in medium_rows if row["medium_cer"] < row["cer"]]
        worse = [row["audio_id"] for row in medium_rows if row["medium_cer"] >= row["cer"]]
        parts = []
        if better:
            parts.append(f"在 {', '.join(better)} 上 CER 下降")
        if worse:
            parts.append(f"在 {', '.join(worse)} 上 CER 没有改善")
        lines.append(f"- 模型对照：medium {'，'.join(parts)}。代价是 RTF 约为 small 的 2–3 倍，"
                     "说明换模型要看样本难度，不能无条件替换。")

    lines += [
        "",
        "## 明细文件",
        "",
        "- `outputs/summary.csv`：汇总指标",
        "- `outputs/hotword_segments.csv`：热词三类逐段对照",
        "- `outputs/<audio_id>/evaluation.json`：S/D/I、混淆矩阵、映射",
        "- `outputs/<audio_id>/hotword_report.json`：热词三类汇总",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    rows = collect()
    if not rows:
        print("没有找到可汇总的 evaluation.json", file=sys.stderr)
        return 2
    write_csv(rows)
    write_hotword_segments()
    REPORT_MD.write_text(markdown(rows), encoding="utf-8")
    print(f"已保存：{REPORT_MD}")
    print(f"已保存：{SUMMARY_CSV}")
    print(f"已保存：{HOTWORD_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
