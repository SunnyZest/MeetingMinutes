"""把 transcript.json 整理成 minutes.json：规则版与 LLM 版共用同一套字段与校验。

用法（PowerShell）：
    # 规则版（第 4 周基线）
    D:\\miniconda3\\envs\\yolov8\\python.exe minutes.py --transcript outputs\\transcript\\transcript.json

    # LLM 版（第 5 周对照，需要 Ollama 服务与本地模型）
    D:\\miniconda3\\envs\\yolov8\\python.exe minutes.py --mode llm --model qwen2.5:7b

设计约束：
    1. LLM 只负责整理，不生成转录文字。
    2. owner 只能来自转录中的说话人编号，无法确定时填“待确认”。
    3. due 只能来自原文明确出现的时间表达，无法确定时填“待确认”。
    4. 每条结果必须带 source_ids，且必须能在 transcript.json 中找到。
    5. LLM 失败、格式错误或校验不通过时，整体退回规则版并记录原因。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_TRANSCRIPT = SCRIPT_DIR / "outputs" / "transcript" / "transcript.json"
OUTPUT_DIR = SCRIPT_DIR / "outputs" / "minutes"

SCHEMA_VERSION = "1.0"
PROMPT_VERSION = "minutes-v1"
PENDING = "待确认"
DEFAULT_MODEL = "qwen2.5:7b"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="transcript.json -> minutes.json")
    parser.add_argument("--transcript", type=Path, default=DEFAULT_TRANSCRIPT, help="输入的 transcript.json")
    parser.add_argument("--mode", choices=["rule", "llm"], default="rule", help="整理方式，默认 rule")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama 模型名，默认 qwen2.5:7b")
    parser.add_argument("--ollama-url", dest="ollama_url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--timeout", type=int, default=180, help="LLM 请求超时秒数")
    parser.add_argument("--output", type=Path, help="输出路径，默认 outputs/minutes/<mode>_minutes.json")
    return parser.parse_args()


def load_transcript(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"转录文件不存在：{path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    segments = data.get("segments")
    if not isinstance(segments, list):
        raise ValueError("transcript.json 缺少 segments 列表")
    return data


def segment_line(segment: dict) -> str:
    speaker = segment.get("speaker") or "SPEAKER_?"
    start = float(segment.get("start", 0.0))
    end = float(segment.get("end", 0.0))
    return f"[{segment.get('seg_id')}] {speaker} {start:.2f}-{end:.2f}s {segment.get('text', '')}"


def find_due(text: str) -> str:
    match = DUE_PATTERN.search(text)
    return match.group(1) if match else PENDING


def is_question(text: str) -> bool:
    return text.endswith(("？", "?")) or any(cue in text for cue in QUESTION_CUES)


def build_from_rules(transcript: dict) -> dict:
    """规则基线：关键词触发，只做粗筛，作为 LLM 版的对照与降级路径。"""
    decisions: list[dict] = []
    actions: list[dict] = []
    questions: list[dict] = []
    seen: set[str] = set()

    for segment in transcript["segments"]:
        text = str(segment.get("text", "")).strip()
        if not text or text in seen:
            continue
        source_ids = [segment.get("seg_id")]
        owner = segment.get("speaker") or PENDING

        if any(cue in text for cue in DECISION_CUES) and not DECISION_NEGATIVE.search(text):
            decisions.append({"text": text, "source_ids": source_ids})
            seen.add(text)
        if any(cue in text for cue in ACTION_CUES):
            actions.append({"task": text, "owner": owner, "due": find_due(text), "source_ids": source_ids})
            seen.add(text)
        if is_question(text):
            questions.append({"text": text, "source_ids": source_ids})
            seen.add(text)

    return {"decisions": decisions, "action_items": actions, "open_questions": questions}


def list_models(url: str, timeout: int = 5) -> list[str]:
    with urllib.request.urlopen(f"{url}/api/tags", timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    return [item.get("name", "") for item in data.get("models", [])]


def call_ollama(url: str, model: str, transcript: dict, timeout: int) -> dict:
    available = list_models(url)
    if model not in available:
        raise RuntimeError(
            f"Ollama 中没有模型 {model}。先运行：ollama pull {model}\n"
            f"当前已安装：{', '.join(available) if available else '无'}"
        )

    lines = "\n".join(segment_line(item) for item in transcript["segments"])
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"以下是会议转录，请抽取纪要：\n{lines}"},
        ],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0},
    }
    request = urllib.request.Request(
        f"{url}/api/chat",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))

    content = (data.get("message") or {}).get("content", "")
    if not content.strip():
        raise RuntimeError("LLM 返回空内容")
    return json.loads(content)


def normalize(payload: dict) -> dict:
    result = {}
    for key in ("decisions", "action_items", "open_questions"):
        items = payload.get(key)
        result[key] = [item for item in items if isinstance(item, dict)] if isinstance(items, list) else []
    for item in result["action_items"]:
        item["owner"] = str(item.get("owner") or PENDING).strip() or PENDING
        item["due"] = str(item.get("due") or PENDING).strip() or PENDING
    return result


def validate(payload: dict, transcript: dict) -> tuple[dict, dict]:
    """校验 source_ids、owner、due 与文本字段；不合法条目进入 rejected，不静默丢弃。"""
    known_ids = {str(item.get("seg_id")) for item in transcript["segments"]}
    rejected: list[dict] = []
    issues: list[str] = []
    cleaned = {"decisions": [], "action_items": [], "open_questions": []}

    for key in ("decisions", "action_items", "open_questions"):
        for item in payload[key]:
            text = str(item.get("text") or item.get("task") or "").strip()
            source_ids = item.get("source_ids")

            if not text:
                rejected.append({"section": key, "reason": "empty_text", "item": item})
                continue
            if not isinstance(source_ids, list) or not source_ids:
                rejected.append({"section": key, "reason": "missing_source_ids", "item": item})
                continue
            unknown = [sid for sid in source_ids if str(sid) not in known_ids]
            if unknown:
                rejected.append({"section": key, "reason": f"unknown_source_ids:{unknown}", "item": item})
                continue

            if key == "action_items":
                owner = str(item.get("owner") or PENDING)
                if owner != PENDING and not re.fullmatch(r"SPEAKER_\d+", owner):
                    rejected.append({"section": key, "reason": f"invalid_owner:{owner}", "item": item})
                    continue
                cleaned_item = {
                    "task": text,
                    "owner": owner,
                    "due": str(item.get("due") or PENDING),
                    "source_ids": [str(sid) for sid in source_ids],
                }
            else:
                cleaned_item = {"text": text, "source_ids": [str(sid) for sid in source_ids]}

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

    generator = {
        "mode": args.mode,
        "model": args.model if args.mode == "llm" else None,
        "prompt_version": PROMPT_VERSION if args.mode == "llm" else None,
        "temperature": 0,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    if args.mode == "llm":
        try:
            raw = call_ollama(args.ollama_url, args.model, transcript, args.timeout)
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as error:
            print(f"连接 Ollama 失败：{error}\n先启动服务：ollama serve", file=sys.stderr)
            raw = build_from_rules(transcript)
            generator.update({"mode": "rule", "fallback_from": "llm", "fallback_reason": str(error)})
        except (RuntimeError, json.JSONDecodeError) as error:
            print(f"LLM 整理失败，退回规则版：{error}", file=sys.stderr)
            raw = build_from_rules(transcript)
            generator.update({"mode": "rule", "fallback_from": "llm", "fallback_reason": str(error)})
    else:
        raw = build_from_rules(transcript)

    cleaned, report = validate(normalize(raw), transcript)

    output = {
        "schema_version": SCHEMA_VERSION,
        "audio_id": (transcript.get("audio") or {}).get("audio_id"),
        "generator": generator,
        "decisions": cleaned["decisions"],
        "action_items": cleaned["action_items"],
        "open_questions": cleaned["open_questions"],
        "validation": report,
    }

    output_path = args.output or OUTPUT_DIR / f"{generator['mode']}_minutes.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    counts = report["counts"]
    print(f"方式：{generator['mode']}" + (f"（由 llm 降级）" if generator.get("fallback_from") else ""))
    print(f"决定 {counts['decisions']} 条 / 待办 {counts['action_items']} 条 / 待确认 {counts['open_questions']} 条")
    if report["rejected"]:
        print(f"未通过校验 {len(report['rejected'])} 条，详见 validation.rejected")
    print(f"已保存：{output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
