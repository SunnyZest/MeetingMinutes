"""热词 A/B 三类测试：目标词、近音词、普通句。

按参考片段与预测片段的时间重叠对齐，分别统计：
    - 目标词段 CER：参考里出现目标词的片段
    - 近音词段 CER：参考里不含目标词，但出现近音词（--near-terms 或非目标易混键）的片段
    - 普通句段 CER：不含目标词/近音词的片段
并统计目标词命中次数、错误改写次数以及非目标句中的热词误触发（false_hits）。

用法：
    python hotword_report.py --a outputs/meeting_01/transcript.json \
        --b outputs/meeting_01/transcript_hotword.json \
        --reference data/ref/meeting_01.json \
        --terms "研讨会,目标人群,客户群" \
        --near-terms "人群,设计外观,设定,年龄段" \
        --confusions "研讨会=研讨,客户群=客户裙" \
        --output outputs/meeting_01/hotword_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from common import atomic_write_json, load_json
from evaluate import align_counts, normalize_text


def parse_terms(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [item.strip() for item in raw.replace("，", ",").split(",") if item.strip()]


def parse_confusions(raw: str | None) -> dict[str, list[str]]:
    if not raw:
        return {}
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
    data = load_json(path)
    items = data.get("segments", data) if isinstance(data, dict) else data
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


def assign_hypothesis(reference: list[dict], hypothesis: list[dict]) -> dict[int, int]:
    """每个识别片段只归给重叠时长最大的那个参考轮次。

    原来按"只要有重叠就算"来归属，一个片段跨两三个参考轮时文字会被重复计入，
    插入量暴涨，导致逐段 CER 出现 100% 以上的假数字。
    """
    owner: dict[int, int] = {}
    for index, hyp in enumerate(hypothesis):
        best_ref = -1
        best_overlap = 0.0
        for ref_index, ref in enumerate(reference):
            value = overlap(ref, hyp)
            if value > best_overlap:
                best_ref, best_overlap = ref_index, value
        owner[index] = best_ref
    return owner


def align_text(ref_index: int, reference: list[dict], hypothesis: list[dict],
               owner: dict[int, int]) -> str:
    matched = [
        hyp for index, hyp in enumerate(hypothesis)
        if owner.get(index) == ref_index
    ]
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


def resolve_near_terms(
    terms: list[str],
    confusions: dict[str, list[str]],
    near_terms: list[str] | None = None,
) -> list[str]:
    """合并 --near-terms 与非目标 confusions 键，剔除已属于 terms 的词。"""
    norm_terms = {normalize_text(t, False) for t in terms if normalize_text(t, False)}
    resolved: list[str] = []
    seen: set[str] = set()
    for candidate in list(near_terms or []) + list(confusions.keys()):
        norm = normalize_text(candidate, False)
        if not norm or norm in norm_terms or norm in seen:
            continue
        seen.add(norm)
        resolved.append(candidate)
    return resolved


def evaluate_side(
    reference: list[dict],
    hypothesis: list[dict],
    terms: list[str],
    confusions: dict[str, list[str]],
    near_terms: list[str] | None = None,
) -> dict:
    classes: dict[str, list[dict]] = {"target": [], "near": [], "normal": []}
    norm_terms = [(term, normalize_text(term, False)) for term in terms]
    effective_near = resolve_near_terms(terms, confusions, near_terms)
    norm_near = [(term, normalize_text(term, False)) for term in effective_near]

    term_hits = {term: {"reference": 0, "hypothesis": 0} for term in terms}
    wrong_forms = {correct: {form: 0 for form in forms} for correct, forms in confusions.items()}
    false_hits_by_term = {term: 0 for term in terms}
    false_hits_total = 0

    full_hyp = "".join(normalize_text(h["text"], False) for h in hypothesis)
    for term, norm_term in norm_terms:
        if norm_term:
            term_hits[term]["hypothesis"] = full_hyp.count(norm_term)
    for correct, forms in confusions.items():
        for form in forms:
            norm_form = normalize_text(form, False)
            wrong_forms[correct][form] = full_hyp.count(norm_form) if norm_form else 0

    owner = assign_hypothesis(reference, hypothesis)
    for ref_index, ref_seg in enumerate(reference):
        ref_text = normalize_text(ref_seg["text"], False)
        if not ref_text:
            continue
        hyp_text = align_text(ref_index, reference, hypothesis, owner)
        errors, chars = segment_cer(ref_text, hyp_text)
        row = {
            "start": round(ref_seg["start"], 2),
            "end": round(ref_seg["end"], 2),
            "reference": ref_text,
            "hypothesis": hyp_text,
            "errors": errors,
            "reference_chars": chars,
        }
        is_target = False
        for term, norm_term in norm_terms:
            if not norm_term:
                continue
            ref_count = ref_text.count(norm_term)
            term_hits[term]["reference"] += ref_count
            if ref_count > 0:
                is_target = True

        if is_target:
            classes["target"].append(row)
        else:
            seg_false_hits: dict[str, int] = {}
            for term, norm_term in norm_terms:
                if not norm_term:
                    continue
                hyp_count = hyp_text.count(norm_term)
                if hyp_count > 0:
                    false_hits_by_term[term] += hyp_count
                    false_hits_total += hyp_count
                    seg_false_hits[term] = hyp_count
            if seg_false_hits:
                row["false_hits"] = seg_false_hits

            if any(norm_word and norm_word in ref_text for _, norm_word in norm_near):
                classes["near"].append(row)
            else:
                classes["normal"].append(row)

    return {
        "overall": overall_cer(reference, hypothesis),
        "classes": {name: summarize(rows) for name, rows in classes.items()},
        "term_hits": term_hits,
        "wrong_forms": wrong_forms,
        "false_hits": {
            "total": false_hits_total,
            "by_term": false_hits_by_term,
        },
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
    parser.add_argument("--near-terms", dest="near_terms", default="",
                        help="近音词，逗号分隔（不属于目标词，用于评估热词副作用）")
    parser.add_argument("--confusions", default="", help="易混词，格式 正确=错误1|错误2，逗号分隔")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    terms = parse_terms(args.terms)
    near_terms = parse_terms(args.near_terms)
    confusions = parse_confusions(args.confusions)
    effective_near = resolve_near_terms(terms, confusions, near_terms)

    reference = load_segments(args.reference)
    side_a = evaluate_side(reference, load_segments(args.a), terms, confusions, effective_near)
    side_b = evaluate_side(reference, load_segments(args.b), terms, confusions, effective_near)
    report = {
        "reference": str(args.reference),
        "files": {"a": str(args.a), "b": str(args.b)},
        "terms": terms,
        "near_terms": effective_near,
        "confusions": confusions,
        "a": side_a,
        "b": side_b,
        "comparison": {
            "target_cer": {"a": side_a["classes"]["target"]["cer"], "b": side_b["classes"]["target"]["cer"]},
            "near_cer": {"a": side_a["classes"]["near"]["cer"], "b": side_b["classes"]["near"]["cer"]},
            "normal_cer": {"a": side_a["classes"]["normal"]["cer"], "b": side_b["classes"]["normal"]["cer"]},
            "false_hits": {"a": side_a["false_hits"]["total"], "b": side_b["false_hits"]["total"]},
        },
    }
    atomic_write_json(args.output, report)
    for name in ("target", "near", "normal"):
        a = side_a["classes"][name]
        b = side_b["classes"][name]
        print(f"{name:6s} A={a['cer']} B={b['cer']}  segments={a['segments']}")
    print(f"false_hits A={side_a['false_hits']['total']} B={side_b['false_hits']['total']}")
    print(f"已保存：{args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
