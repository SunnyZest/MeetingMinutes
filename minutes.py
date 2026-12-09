"""把 transcript.json 整理成 minutes.json：规则版、本地 Ollama 版与在线 API 版共用同一套字段与校验。

用法（PowerShell）：
    # 规则版（基线）
    .\\.venv\\Scripts\\python.exe minutes.py --transcript outputs\\transcript\\transcript.json

    # 本地 Ollama 版（向后兼容 --mode llm）
    .\\.venv\\Scripts\\python.exe minutes.py --mode llm --model qwen2.5:7b

    # OpenAI 兼容 API 版（复用 llm_client.py 配置）
    .\\.venv\\Scripts\\python.exe minutes.py --mode api --model deepseek-flash

设计约束：
    1. LLM 只负责整理，不生成转录文字。
    2. owner 只能来自转录中实际出现过的说话人编号，无法确定或未标注说话人时填“待确认”。
    3. due 只能来自对应引用片段原文明确出现的时间表达，无法确定时填“待确认”。
    4. 每条结果必须带 source_ids，且必须能在 transcript.json 中找到。
    5. LLM 失败、格式错误或校验全部失败时，整体退回规则版并记录原因。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
import urllib.error
from datetime import datetime
from pathlib import Path

from common import PENDING, SECTIONS, atomic_write_json, load_json, segment_line
from llm_client import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    call_llm_json,
    call_ollama_json,
    list_ollama_models,
    resolve_config,
)

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_TRANSCRIPT = SCRIPT_DIR / "outputs" / "transcript" / "transcript.json"
OUTPUT_DIR = SCRIPT_DIR / "outputs" / "minutes"

SCHEMA_VERSION = "1.0"
PROMPT_VERSION = "minutes-v1"
DEFAULT_MODEL = DEFAULT_OLLAMA_MODEL

DECISION_CUES = ("决定", "定了", "定下来", "就按", "结论", "通过", "确定", "统一", "采用")
DECISION_NEGATIVE = re.compile(r"(下次|再|还要|需要|待).{0,4}(确定|确认)")
ACTION_CUES = ("负责", "我来", "提交", "完成", "改一下", "补一下", "写", "安排", "对接", "确认一下")
QUESTION_CUES = ("待确认", "再确认", "不确定", "看情况", "要不要", "是否", "下次")
DUE_PATTERN = re.compile(
    r"(今天|明天|后天|大后天|本周[一二三四五六日天]?|下周[一二三四五六日天]?"
    r"|周[一二三四五六日天]|星期[一二三四五六日天]|\d{1,2}月\d{1,2}[日号]"
    r"|\d{1,2}号|月底|周末|尽快)"
)

SYSTEM_PROMPT = """你是会议纪要抽取器。只输出一个 JSON 对象，不要输出解释、Markdown 或代码块。
JSON 结构与字段：
{
  "decisions": [{"text": "决定内容", "source_ids": ["seg_001"]}],
  "action_items": [{"task": "待办内容", "owner": "SPEAKER_02 或 待确认", "due": "周五 或 待确认", "source_ids": ["seg_002"]}],
  "open_questions": [{"text": "待确认问题", "source_ids": ["seg_003"]}]
}
必须遵守的规则：
1. 每一条都必须给出 source_ids，且只能使用输入中出现过的 seg_id。
2. owner 只能填输入中出现的说话人编号，无法确定时填“待确认”，不要推测姓名。
3. due 只能填原文明确出现的时间表达，无法确定时填“待确认”，不要编造日期。
4. 不要编造未出现的内容；没有对应条目时返回空数组。
"""


GENERAL_PROMPT = """你是会议纪要整理助手。只输出一个 JSON 对象，不要输出解释、Markdown 或代码块。
JSON 结构与字段：
{
  "decisions": [{"text": "决定内容"}],
  "action_items": [{"task": "待办内容", "owner": "负责人", "due": "截止时间"}],
  "open_questions": [{"text": "待确认问题"}]
}
整理要求：把会议里已经明确的决定、需要有人去做的事、还没定下来的问题分别列出；
owner 和 due 如果原文没有明确说，就填“待确认”，不要推测；没有对应条目时返回空数组。
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="transcript.json -> minutes.json")
    parser.add_argument("--transcript", type=Path, default=DEFAULT_TRANSCRIPT, help="输入的 transcript.json")
    parser.add_argument("--mode", choices=["rule", "llm", "api"], default="rule",
                        help="整理方式：rule / llm (Ollama) / api (OpenAI兼容)，默认 rule")
    parser.add_argument("--model", default=None, help="模型名（llm 默认 qwen2.5:7b，api 默认读配置）")
    parser.add_argument("--ollama-url", dest="ollama_url", default=None, help="Ollama 地址，默认 http://127.0.0.1:11434")
    parser.add_argument("--base-url", dest="base_url", default=None, help="OpenAI 兼容 API 地址")
    parser.add_argument("--api-key", dest="api_key", default=None, help="OpenAI 兼容 API key")
    parser.add_argument("--prompt-mode", dest="prompt_mode", choices=["sourced", "general"],
                        default="sourced",
                        help="sourced=要求每条带 source_ids（默认）；general=通用要求，不强制来源（A/B 对照用）")
    parser.add_argument("--timeout", type=int, default=180, help="LLM 请求超时秒数")
    parser.add_argument("--output", type=Path, help="输出路径，默认 outputs/minutes/<mode>_minutes.json")
    return parser.parse_args()


def load_transcript(path: Path) -> dict:
    data = load_json(path)
    segments = data.get("segments") if isinstance(data, dict) else None
    if not isinstance(segments, list):
        raise ValueError("transcript.json 缺少 segments 列表")
    return data


def find_due(text: str) -> str:
    match = DUE_PATTERN.search(text)
    return match.group(1) if match else PENDING


def is_question(text: str) -> bool:
    return text.endswith(("？", "?")) or any(cue in text for cue in QUESTION_CUES)


def build_from_rules(transcript: dict) -> dict:
    """规则基线：关键词触发，按分区独立去重，作为 LLM/API 版的对照与降级路径。"""
    decisions: list[dict] = []
    actions: list[dict] = []
    questions: list[dict] = []
    seen_decisions: set[str] = set()
    seen_actions: set[str] = set()
    seen_questions: set[str] = set()

    for segment in transcript["segments"]:
        text = str(segment.get("text", "")).strip()
        if not text:
            continue
        source_ids = [segment.get("seg_id")]
        owner = segment.get("speaker") or PENDING

        if (text not in seen_decisions
                and any(cue in text for cue in DECISION_CUES)
                and not DECISION_NEGATIVE.search(text)):
            decisions.append({"text": text, "source_ids": source_ids})
            seen_decisions.add(text)
        if text not in seen_actions and any(cue in text for cue in ACTION_CUES):
            actions.append({"task": text, "owner": owner, "due": find_due(text), "source_ids": source_ids})
            seen_actions.add(text)
        if text not in seen_questions and is_question(text):
            questions.append({"text": text, "source_ids": source_ids})
            seen_questions.add(text)

    return {"decisions": decisions, "action_items": actions, "open_questions": questions}


# 向后兼容旧函数名
def list_models(url: str, timeout: int = 5) -> list[str]:
    return list_ollama_models(url, timeout=timeout)


def call_ollama(url: str, model: str, transcript: dict, timeout: int) -> dict:
    lines = "\n".join(segment_line(item) for item in transcript["segments"])
    return call_ollama_json(
        url,
        model,
        SYSTEM_PROMPT,
        f"以下是会议转录，请抽取纪要：\n{lines}",
        timeout=timeout,
        temperature=0,
    )


def normalize(payload: dict) -> dict:
    result = {}
    for key in SECTIONS:
        items = payload.get(key) if isinstance(payload, dict) else []
        result[key] = [dict(item) for item in items if isinstance(item, dict)] if isinstance(items, list) else []
    for item in result["action_items"]:
        item["owner"] = str(item.get("owner") or PENDING).strip() or PENDING
        item["due"] = str(item.get("due") or PENDING).strip() or PENDING
    return result


def _strip_punct_and_space(text: str) -> str:
    norm = unicodedata.normalize("NFKC", str(text or "")).lower()
    return "".join(
        ch for ch in norm
        if not ch.isspace() and not unicodedata.category(ch).startswith("P")
    )


def _due_is_grounded(due: str, cited_text: str) -> bool:
    """检查截止时间是否能在所引用片段原文中找到依据。"""
    if due == PENDING:
        return True
    norm_due = _strip_punct_and_space(due)
    norm_src = _strip_punct_and_space(cited_text)
    if not norm_due:
        return True
    if not norm_src:
        return False
    if norm_due in norm_src:
        return True

    # 允许剥离常见修饰前后缀（如 “本周五前” -> “周五”、“3月15日前” -> “3月15日”）
    core = re.sub(r"^(?:本|这|最晚|截止到?|不晚于)", "", norm_due)
    core = re.sub(r"(?:以前|之前|以内|左右|底前|之前完成|前|内|底)$", "", core)
    if len(core) >= 2 and core in norm_src:
        return True

    # 兼容 “3月5日” 与 “3月5号”、“星期五” 与 “周五” 等等价中文时间写法
    alt = norm_due.replace("星期", "周").replace("礼拜", "周")
    if alt != norm_due and alt in norm_src:
        return True
    alt_src = norm_src.replace("星期", "周").replace("礼拜", "周")
    if alt in alt_src:
        return True

    date_match = re.fullmatch(r"(\d{1,2})月(\d{1,2})[日号]?", norm_due)
    if date_match:
        m, d = date_match.group(1), date_match.group(2)
        if re.search(rf"{m}月{d}[日号]?", norm_src):
            return True
    return False


def validate(payload: dict, transcript: dict, require_source: bool = True) -> tuple[dict, dict]:
    """校验 source_ids、owner、due 与文本字段；不合法条目进入 rejected，不静默丢弃。"""
    segments = transcript.get("segments", [])
    seg_map = {str(item.get("seg_id")): item for item in segments if item.get("seg_id") is not None}
    known_ids = set(seg_map.keys())
    known_speakers = {
        str(item.get("speaker")).strip()
        for item in segments
        if item.get("speaker") is not None and str(item.get("speaker")).strip()
    }

    rejected: list[dict] = []
    issues: list[str] = []
    cleaned = {key: [] for key in SECTIONS}

    for key in SECTIONS:
        for item in payload.get(key, []):
            text = str(item.get("text") or item.get("task") or "").strip()
            source_ids = item.get("source_ids")

            if not text:
                rejected.append({"section": key, "reason": "empty_text", "item": item})
                continue
            if not isinstance(source_ids, list) or not source_ids:
                if require_source:
                    rejected.append({"section": key, "reason": "missing_source_ids", "item": item})
                    continue
                # A 组（通用提示）不强制来源，但仍要保留文本与其他字段校验
                cleaned_item = {"text": text} if key != "action_items" else {
                    "task": text,
                    "owner": str(item.get("owner") or PENDING).strip() or PENDING,
                    "due": str(item.get("due") or PENDING).strip() or PENDING,
                }
                cleaned.setdefault(key, []).append(cleaned_item)
                continue
            str_ids = [str(sid) for sid in source_ids]
            unknown = [sid for sid in str_ids if sid not in known_ids]
            if unknown:
                rejected.append({"section": key, "reason": f"unknown_source_ids:{unknown}", "item": item})
                continue

            if key == "action_items":
                owner = str(item.get("owner") or PENDING).strip() or PENDING
                if owner != PENDING:
                    if not known_speakers or owner not in known_speakers:
                        rejected.append({"section": key, "reason": f"invalid_owner:{owner}", "item": item})
                        continue
                due = str(item.get("due") or PENDING).strip() or PENDING
                cited_text = "".join(str(seg_map[sid].get("text", "")) for sid in str_ids)
                if not _due_is_grounded(due, cited_text):
                    rejected.append({"section": key, "reason": f"ungrounded_due:{due}", "item": item})
                    continue
                cleaned_item = {
                    "task": text,
                    "owner": owner,
                    "due": due,
                    "source_ids": str_ids,
                }
            else:
                cleaned_item = {"text": text, "source_ids": str_ids}

            cleaned[key].append(cleaned_item)

    if rejected:
        issues.append(f"{len(rejected)} 条未通过校验")
    report = {
        "ok": not rejected,
        "issues": issues,
        "rejected": rejected,
        "counts": {key: len(value) for key, value in cleaned.items()},
    }
    return cleaned, report


def generate_minutes(
    transcript: dict,
    *,
    mode: str = "rule",
    model: str | None = None,
    ollama_url: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    prompt_mode: str = "sourced",
    timeout: int = 180,
) -> dict:
    """核心纪要生成与严格校验/降级入口，便于 CLI 与测试直接调用。"""
    generator: dict = {
        "mode": mode,
        "model": None,
        "prompt_version": PROMPT_VERSION if mode in ("llm", "api") else None,
        "temperature": 0,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    used_llm = False
    if mode in ("llm", "api"):
        config = resolve_config(
            mode,
            model=model,
            base_url=base_url,
            api_key=api_key,
            ollama_url=ollama_url,
        )
        generator["model"] = config["model"]
        generator["endpoint"] = config["base_url"]
        generator["prompt_mode"] = prompt_mode
        system_prompt = SYSTEM_PROMPT if prompt_mode == "sourced" else GENERAL_PROMPT
        lines = "\n".join(segment_line(item) for item in transcript["segments"])
        user_content = f"以下是会议转录，请抽取纪要：\n{lines}"
        try:
            raw = call_llm_json(config, system_prompt, user_content, timeout=timeout, temperature=0)
            used_llm = True
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as error:
            hint = "\n先启动服务：ollama serve" if mode == "llm" else ""
            print(f"连接 {mode} 服务失败：{error}{hint}", file=sys.stderr)
            raw = build_from_rules(transcript)
            generator.update({
                "mode": "rule",
                "prompt_version": None,
                "fallback_from": mode,
                "fallback_reason": str(error),
            })
        except (RuntimeError, ValueError, json.JSONDecodeError) as error:
            print(f"{mode} 整理失败，退回规则版：{error}", file=sys.stderr)
            raw = build_from_rules(transcript)
            generator.update({
                "mode": "rule",
                "prompt_version": None,
                "fallback_from": mode,
                "fallback_reason": str(error),
            })
    else:
        raw = build_from_rules(transcript)

    normalized_raw = normalize(raw)
    raw_total = sum(len(normalized_raw[k]) for k in SECTIONS)
    cleaned, report = validate(normalized_raw, transcript,
                               require_source=(prompt_mode == "sourced"))
    kept_total = sum(report["counts"].values())

    # LLM/API 产出的条目全部被校验拒绝（0 条有效保留）时，自动降级为规则版并保留原校验明细
    if used_llm and not report["ok"] and kept_total == 0:
        reason = (
            f"validation_failed: all {raw_total} extracted items rejected "
            f"({len(report['rejected'])} rejected)"
        )
        print(f"{mode} 输出全部未通过校验，退回规则版：{reason}", file=sys.stderr)
        rule_raw = build_from_rules(transcript)
        cleaned, fallback_report = validate(normalize(rule_raw), transcript)
        fallback_report["fallback_from_validation"] = report
        fallback_report["issues"] = list(fallback_report["issues"]) + [
            f"{mode} 校验全部失败（拒绝 {len(report['rejected'])} 条），已降级为规则版"
        ]
        report = fallback_report
        generator.update({
            "mode": "rule",
            "prompt_version": None,
            "fallback_from": mode,
            "fallback_reason": reason,
        })

    return {
        "schema_version": SCHEMA_VERSION,
        "audio_id": (transcript.get("audio") or {}).get("audio_id"),
        "generator": generator,
        "decisions": cleaned["decisions"],
        "action_items": cleaned["action_items"],
        "open_questions": cleaned["open_questions"],
        "validation": report,
    }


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
        print("转录里没有片段，先完成 ASR 再来整理。", file=sys.stderr)
        return 2

    output = generate_minutes(
        transcript,
        mode=args.mode,
        model=args.model,
        ollama_url=args.ollama_url,
        base_url=args.base_url,
        api_key=args.api_key,
        prompt_mode=args.prompt_mode,
        timeout=args.timeout,
    )
    generator = output["generator"]
    report = output["validation"]

    output_path = args.output or OUTPUT_DIR / f"{generator['mode']}_minutes.json"
    atomic_write_json(output_path, output)

    counts = report["counts"]
    fallback = generator.get("fallback_from")
    print(f"方式：{generator['mode']}" + (f"（由 {fallback} 降级）" if fallback else ""))
    print(f"决定 {counts['decisions']} 条 / 待办 {counts['action_items']} 条 / 待确认 {counts['open_questions']} 条")
    if report["rejected"]:
        print(f"未通过校验 {len(report['rejected'])} 条，详见 validation.rejected")
    print(f"已保存：{output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
