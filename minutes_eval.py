"""按课程口径评价会议纪要：事实支持率、参考要点覆盖率、待办字段正确率。

用法：
    ./.venv/Scripts/python.exe minutes_eval.py --minutes outputs/meeting_03/minutes_sourced.json
    ./.venv/Scripts/python.exe minutes_eval.py --ab A=outputs/meeting_03/minutes_general.json \
                                                   B=outputs/meeting_03/minutes_sourced.json

参考文件：data/ref/minutes_<audio_id>.json（人工基于官方标注整理）
产出：outputs/minutes_eval.json、outputs/minutes_eval.md、outputs/minutes_review.csv（人工复核用）
"""

from __future__ import annotations

import argparse
import csv
import difflib
import hashlib
import json
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PENDING = "待确认"
SECTIONS = ("decisions", "action_items", "open_questions")
TYPE_TO_SECTION = {"decision": "decisions", "action": "action_items", "open": "open_questions"}


def normalize(text: str) -> str:
    value = unicodedata.normalize("NFKC", str(text or "")).lower()
    return "".join(ch for ch in value if not ch.isspace()
                   and not unicodedata.category(ch).startswith("P"))


def item_text(section: str, item: dict) -> str:
    return str(item.get("text") or item.get("task") or "").strip()


def similarity(a: str, b: str) -> float:
    """归一化后的字符序列相似度，用来兜住改写过的同义表述。"""
    norm_a, norm_b = normalize(a), normalize(b)
    if not norm_a or not norm_b:
        return 0.0
    return difflib.SequenceMatcher(None, norm_a, norm_b).ratio()


def keyword_hit(keywords: list[str], text: str) -> float:
    """关键词在文本中的命中比例（按归一化后的子串判断）。"""
    if not keywords:
        return 0.0
    norm = normalize(text)
    hit = sum(1 for kw in keywords if normalize(kw) and normalize(kw) in norm)
    return hit / len(keywords)


def fact_support(minutes: dict, transcript: dict) -> tuple[float, list[dict]]:
    """逐条检查来源是否真实存在、且被引用片段是否支持该条内容。

    支持度用条目与所引片段原文的关键词重叠衡量：条目里出现的实词比例越高越可信。
    这只是自动化近似，最终以人工复核表为准。
    """
    segments = {seg["seg_id"]: seg for seg in transcript.get("segments", [])}
    rows = []
    for section in SECTIONS:
        for item in minutes.get(section, []):
            text = item_text(section, item)
            source_ids = item.get("source_ids") or []
            cited = "".join(str(segments[sid].get("text", "")) for sid in source_ids if sid in segments)
            known = all(sid in segments for sid in source_ids)
            # 条目字符在引用片段中的覆盖比例
            norm_text = normalize(text)
            norm_cited = normalize(cited)
            if not norm_text or not norm_cited:
                overlap = 0.0
            else:
                overlap = sum(1 for ch in set(norm_text) if ch in norm_cited) / len(set(norm_text))
            supported = bool(source_ids) and known and overlap >= 0.6
            rows.append({
                "section": section,
                "text": text,
                "source_ids": source_ids,
                "source_exists": known,
                "char_overlap": round(overlap, 3),
                "supported": supported,
            })
    total = len(rows)
    ok = sum(1 for row in rows if row["supported"])
    return (ok / total if total else 0.0), rows


def coverage(minutes: dict, reference: dict) -> tuple[float, list[dict]]:
    """参考要点被覆盖的比例：同类型条目里关键词命中达到阈值即视为覆盖。"""
    rows = []
    for point in reference.get("key_points", []):
        section = TYPE_TO_SECTION.get(point["type"], "decisions")
        best = 0.0
        best_text = ""
        for item in minutes.get(section, []):
            text = item_text(section, item)
            score = max(keyword_hit(point["keywords"], text),
                        similarity(point["text"], text))
            if score > best:
                best, best_text = score, item_text(section, item)
        covered = best >= 0.45
        rows.append({
            "id": point["id"],
            "type": point["type"],
            "point": point["text"],
            "matched": best_text,
            "score": round(best, 3),
            "covered": covered,
        })
    total = len(rows)
    ok = sum(1 for row in rows if row["covered"])
    return (ok / total if total else 0.0), rows


def action_fields(minutes: dict, reference: dict) -> tuple[dict, list[dict]]:
    """待办字段正确率：先按任务关键词配对，再逐项核对 task / owner / due。"""
    predicted = minutes.get("action_items", [])
    rows = []
    for ref in reference.get("action_items", []):
        best, best_score = None, 0.0
        for item in predicted:
            task = str(item.get("task", ""))
            score = max(keyword_hit(ref["task_keywords"], task),
                        similarity(ref["task"], task))
            if score > best_score:
                best, best_score = item, score
        matched = best is not None and best_score >= 0.45
        pred_task = str(best.get("task", "")) if best else ""
        pred_owner = str(best.get("owner") or PENDING) if best else ""
        pred_due = str(best.get("due") or PENDING) if best else ""
        rows.append({
            "reference_task": ref["task"],
            "predicted_task": pred_task,
            "task_ok": matched,
            "reference_owner": ref["owner"],
            "predicted_owner": pred_owner,
            "owner_ok": matched and normalize(pred_owner) == normalize(ref["owner"]),
            "reference_due": ref["due"],
            "predicted_due": pred_due,
            "due_ok": matched and normalize(pred_due) == normalize(ref["due"]),
        })
    total = len(rows) or 1
    summary = {
        "task": sum(1 for row in rows if row["task_ok"]) / total,
        "owner": sum(1 for row in rows if row["owner_ok"]) / total,
        "due": sum(1 for row in rows if row["due_ok"]) / total,
        "all": sum(1 for row in rows if row["task_ok"] and row["owner_ok"] and row["due_ok"]) / total,
        "count": len(rows),
    }
    return summary, rows


def evaluate(minutes_path: Path) -> dict:
    minutes_path = minutes_path.resolve()
    payload = json.loads(minutes_path.read_text(encoding="utf-8"))
    audio_id = payload.get("audio_id") or minutes_path.parent.name
    transcript_path = minutes_path.parent / "transcript_with_speaker.json"
    if not transcript_path.is_file():
        transcript_path = minutes_path.parent / "transcript.json"
    transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    ref_path = ROOT / "data" / "ref" / f"minutes_{audio_id}.json"
    if not ref_path.is_file():
        print(f"跳过 {audio_id}：缺少人工参考 {ref_path.relative_to(ROOT)}")
        return None
    reference = json.loads(ref_path.read_text(encoding="utf-8"))

    support_rate, support_rows = fact_support(payload, transcript)
    cover_rate, cover_rows = coverage(payload, reference)
    fields, field_rows = action_fields(payload, reference)

    return {
        "audio_id": audio_id,
        "minutes_file": str(minutes_path.relative_to(ROOT)),
        "generator": payload.get("generator"),
        "counts": {section: len(payload.get(section, [])) for section in SECTIONS},
        "locatable": {
            "ok": sum(1 for r in support_rows if r["source_ids"] and r["source_exists"]),
            "total": len(support_rows),
        },
        "fact_support": {"rate": round(support_rate, 4),
                         "ok": sum(1 for r in support_rows if r["supported"]),
                         "total": len(support_rows)},
        "coverage": {"rate": round(cover_rate, 4),
                     "ok": sum(1 for r in cover_rows if r["covered"]),
                     "total": len(cover_rows)},
        "action_fields": {key: round(value, 4) if isinstance(value, float) else value
                          for key, value in fields.items()},
        "details": {"support": support_rows, "coverage": cover_rows, "actions": field_rows},
    }


def to_markdown(results: list[dict]) -> str:
    lines = [
        "# 会议纪要评价",
        "",
        "口径：**可定位率**＝给出 source_ids 且能在转录中找到的条目比例（客观）；"
        "**自动支持率**＝条目与所引片段字面重合 ≥ 0.6 的比例（初筛，改写过的正确摘要可能被判不支持，以 `minutes_review.csv` 人工复核为准）；"
        "**要点覆盖率**＝人工参考要点被覆盖的比例；**待办字段正确率**＝task/owner/due 逐项核对。",
        "",
        "| 组 | 决定 | 待办 | 待确认 | 可定位率 | 自动支持率 | 要点覆盖率 | 待办 task | 待办 owner | 待办 due |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for item in results:
        counts = item["counts"]
        fields = item["action_fields"]
        support = item["fact_support"]
        cover = item["coverage"]
        locatable = item["locatable"]
        lines.append(
            f"| {item['label']} | {counts['decisions']} | {counts['action_items']} | "
            f"{counts['open_questions']} | {locatable['ok']}/{locatable['total']} "
            f"| {support['ok']}/{support['total']} ({support['rate'] * 100:.1f}%) "
            f"| {cover['ok']}/{cover['total']} ({cover['rate'] * 100:.1f}%) "
            f"| {fields['task'] * 100:.1f}% | {fields['owner'] * 100:.1f}% | "
            f"{fields['due'] * 100:.1f}% |"
        )
    lines.append("")
    lines.append("## 输入快照")
    lines.append("")
    lines.append("LLM 接口即使 temperature=0 也不保证逐次一致，报告数字对应下列文件的这一次输出；"
                 "复现时用 `MEETING_REUSE_MINUTES=1` 直接读这些快照。")
    lines.append("")
    lines.append("| 组 | 文件 | SHA-256 前 12 位 |")
    lines.append("|---|---|---|")
    for item in results:
        path = ROOT / item["minutes_file"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12] if path.is_file() else "—"
        lines.append(f"| {item['label']} | {item['minutes_file']} | {digest} |")
    lines.append("")
    for item in results:
        missed = [row["point"] for row in item["details"]["coverage"] if not row["covered"]]
        if missed:
            lines.append(f"**{item['label']} 未覆盖的要点**：")
            for point in missed:
                lines.append(f"- {point}")
            lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="会议纪要三项指标评价")
    parser.add_argument("--minutes", type=Path, action="append", default=None,
                        help="minutes.json 路径，可重复传入")
    parser.add_argument("--ab", nargs="*", default=None,
                        help="形如 A=path B=path 的对照")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "minutes_eval.json")
    args = parser.parse_args()

    jobs: list[tuple[str, Path]] = []
    if args.ab:
        for pair in args.ab:
            label, _, path = pair.partition("=")
            jobs.append((label, Path(path)))
    for path in args.minutes or []:
        jobs.append((path.parent.name, path))
    if not jobs:
        print("请用 --minutes 或 --ab 指定要评价的纪要文件")
        return 2

    results = []
    for label, path in jobs:
        item = evaluate(path)
        if item is None:
            continue
        item["label"] = label
        results.append(item)
    if not results:
        print("没有任何可评价的纪要（缺少人工参考文件）")
        return 3

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path = args.output.with_suffix(".md")
    md_path.write_text(to_markdown(results), encoding="utf-8")

    # 人工复核表：逐条列出，留一列给人工判定
    csv_path = args.output.parent / "minutes_review.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["组", "类别", "条目", "来源片段", "来源存在", "字符重叠",
                         "自动判定支持", "人工复核(填 对/错)"])
        for item in results:
            for row in item["details"]["support"]:
                writer.writerow([item["label"], row["section"], row["text"],
                                 " ".join(row["source_ids"]), row["source_exists"],
                                 row["char_overlap"], "支持" if row["supported"] else "不支持", ""])

    for item in results:
        support = item["fact_support"]
        cover = item["coverage"]
        fields = item["action_fields"]
        print(f"{item['label']}: 事实支持 {support['ok']}/{support['total']}"
              f"({support['rate'] * 100:.1f}%)  覆盖 {cover['ok']}/{cover['total']}"
              f"({cover['rate'] * 100:.1f}%)  待办 task/owner/due "
              f"{fields['task'] * 100:.0f}%/{fields['owner'] * 100:.0f}%/{fields['due'] * 100:.0f}%")
    print(f"已保存：{args.output}")
    print(f"已保存：{md_path}")
    print(f"已保存：{csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
