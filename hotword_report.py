"""热词 A/B 三类测试：目标词、近音词、普通句。

按参考片段与预测片段的时间重叠对齐，分别统计：
    - 目标词段 CER：参考里出现目标词的片段
    - 近音词段 CER：参考里出现易混词正确形式的片段
    - 普通句段 CER：不含目标词/近音词的片段
并统计目标词命中次数与错误改写次数。

用法：
    python hotword_report.py --a outputs/meeting_01/transcript.json \
        --b outputs/meeting_01/transcript_hotword.json \
        --reference data/ref/meeting_01.json \
        --terms "研讨会,目标人群,客户群" \
        --confusions "研讨会=研讨,客户群=客户裙" \
        --output outputs/meeting_01/hotword_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from evaluate import align_counts, normalize_text

def parse_terms(raw: str) -> list[str]:
    return [item.strip() for item in raw.replace("，", ",").split(",") if item.strip()]


def parse_confusions(raw: str) -> dict[str, list[str]]:
    pairs: dict[str, list[str]] = {}
    for item in raw.replace("，", ",").split(","):
        item = item.strip()
        if not item or "=" not in item:
            continue
        correct, wrong = item.split("=", 1)
        forms = [w.strip() for w in wrong.replace("|", ";").split(";") if w.strip()]
        if correct.strip() and forms:
            pairs[correct.strip()] = forms
    return pairs


def load_segments(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data.get("segments", data)
    offset = 0.0
    if isinstance(data, dict) and isinstance(data.get("clip"), dict):
        offset = float(data["clip"].get("start", 0.0) or 0.0)
    result = []
    for item in items:
        result.append({
            "start": float(item["start"]) - offset,
            "end": float(item["end"]) - offset,
            "text": item.get("text", ""),
        })
    return sorted(result, key=lambda x: x["start"])


def overlap(a: dict, b: dict) -> float:
    return min(a["end"], b["end"]) - max(a["start"], b["start"])


def align_text(ref_seg: dict, hypothesis: list[dict]) -> str:
    matched = [h for h in hypothesis if overlap(ref_seg, h) > 0]
    matched.sort(key=lambda x: x["start"])
    return "".join(normalize_text(h["text"], False) for h in matched)


def segment_cer(reference: str, hypothesis: str) -> tuple[int, int]:
    s, d, i = align_counts(reference, hypothesis)
    return s + d + i, len(reference)


def summarize(rows: list[dict]) -> dict:
    errors = sum(row["errors"] for row in rows)
    chars = sum(row["reference_chars"] for row in rows)
    return {
        "segments": len(rows),
        "errors": errors,
        "reference_chars": chars,
        "cer": round(errors / chars, 4) if chars else None,
    }


def overall_cer(reference: list[dict], hypothesis: list[dict]) -> dict:
    ref_text = "".join(normalize_text(item["text"], False) for item in reference)
    hyp_text = "".join(normalize_text(item["text"], False) for item in hypothesis)
    s, d, i = align_counts(ref_text, hyp_text)
    return {
        "substitutions": s,
        "deletions": d,
        "insertions": i,
        "errors": s + d + i,
        "reference_chars": len(ref_text),
        "cer": round((s + d + i) / len(ref_text), 4) if ref_text else None,
    }


def evaluate_side(reference: list[dict], hypothesis: list[dict],
                  terms: list[str], confusions: dict[str, list[str]]) -> dict:
    classes = {"target": [], "near": [], "normal": []}
    term_hits = {term: {"reference": 0, "hypothesis": 0} for term in terms}
    wrong_forms = {correct: {form: 0 for form in forms} for correct, forms in confusions.items()}

    full_hyp = "".join(normalize_text(h["text"], False) for h in hypothesis)
    for term in terms:
        term_hits[term]["hypothesis"] = full_hyp.count(term)
    for correct, forms in confusions.items():
        for form in forms:
            wrong_forms[correct][form] = full_hyp.count(form)

    for ref_seg in reference:
        ref_text = normalize_text(ref_seg["text"], False)
        if not ref_text:
            continue
        hyp_text = align_text(ref_seg, hypothesis)
        errors, chars = segment_cer(ref_text, hyp_text)
        row = {
            "start": round(ref_seg["start"], 2),
            "end": round(ref_seg["end"], 2),
            "reference": ref_text,
            "hypothesis": hyp_text,
            "errors": errors,
            "reference_chars": chars,
        }
        for term in terms:
            term_hits[term]["reference"] += ref_text.count(term)
        if any(term in ref_text for term in terms):
            classes["target"].append(row)
        elif any(correct in ref_text for correct in confusions):
            classes["near"].append(row)
        else:
            classes["normal"].append(row)

    return {
        "overall": overall_cer(reference, hypothesis),
        "classes": {name: summarize(rows) for name, rows in classes.items()},
        "term_hits": term_hits,
        "wrong_forms": wrong_forms,
        "segments": {name: rows for name, rows in classes.items()},
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="热词 A/B 三类测试报告")
    parser.add_argument("--a", type=Path, required=True, help="A 组默认转录")
    parser.add_argument("--b", type=Path, required=True, help="B 组加热词转录")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--terms", required=True, help="目标词，逗号分隔")
    parser.add_argument("--confusions", default="", help="易混词，格式 正确=错误1|错误2，逗号分隔")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    terms = parse_terms(args.terms)
    confusions = parse_confusions(args.confusions)
    reference = load_segments(args.reference)
    side_a = evaluate_side(reference, load_segments(args.a), terms, confusions)
    side_b = evaluate_side(reference, load_segments(args.b), terms, confusions)
    report = {
        "reference": str(args.reference),
        "files": {"a": str(args.a), "b": str(args.b)},
        "terms": terms,
        "confusions": confusions,
        "a": side_a,
        "b": side_b,
        "comparison": {
            "target_cer": {"a": side_a["classes"]["target"]["cer"], "b": side_b["classes"]["target"]["cer"]},
            "near_cer": {"a": side_a["classes"]["near"]["cer"], "b": side_b["classes"]["near"]["cer"]},
            "normal_cer": {"a": side_a["classes"]["normal"]["cer"], "b": side_b["classes"]["normal"]["cer"]},
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for name in ("target", "near", "normal"):
        a = side_a["classes"][name]
        b = side_b["classes"][name]
        print(f"{name:6s} A={a['cer']} B={b['cer']}  segments={a['segments']}")
    print(f"已保存：{args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
