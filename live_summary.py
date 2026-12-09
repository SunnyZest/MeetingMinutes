"""增量纪要：上一版纪要 + 新增转录片段 -> 更新后的 minutes_live.json。

用法（PowerShell）：

    # 增量（默认，只处理 coverage 之后的新片段）
    .\\.venv\\Scripts\\python.exe live_summary.py `
        --transcript outputs\\live\\live_20261207_223000\\transcript_live.json `
        --output outputs\\live\\live_20261207_223000\\minutes_live.json --mode api

    # 使用本地 Ollama
    .\\.venv\\Scripts\\python.exe live_summary.py --transcript ... --output ... --mode ollama

    # 全量终稿（忽略 coverage，用整场转录重算）
    .\\.venv\\Scripts\\python.exe live_summary.py --transcript ... --output ... --full

    # 不联网，只用关键词规则
    .\\.venv\\Scripts\\python.exe live_summary.py --transcript ... --mode rule

密钥与地址的读取顺序：命令行参数 > 环境变量 > config/llm.local.json。
环境变量：LLM_BASE_URL / LLM_API_KEY / LLM_MODEL / OLLAMA_URL / OLLAMA_MODEL。

设计约束（沿用 minutes.py）：
    1. LLM 只负责合并整理，不生成或改写转录文字。
    2. owner 只能来自转录中的说话人编号，实时阶段没有说话人，统一填"待确认"。
    3. due 只能来自原文明确出现的时间表达，否则"待确认"。
    4. 每条必须带 source_ids，且必须能在 transcript 中找到。
    5. 接口失败、格式错误或结构失效时退回规则版，并把原因写进 generator。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
from datetime import datetime
from pathlib import Path

from common import PENDING, SECTIONS, atomic_write_json, load_json_safe, segment_line
from llm_client import (
    CONFIG_PATH,
    DEFAULT_API_BASE_URL,
    DEFAULT_API_MODEL,
    call_llm_json,
    check_endpoint,
    extract_json,
    resolve_config,
)

SCRIPT_DIR = Path(__file__).resolve().parent

SCHEMA_VERSION = "1.0"
PROMPT_VERSION = "live-minutes-v1"
DEFAULT_MODEL = DEFAULT_API_MODEL
DEFAULT_BASE_URL = DEFAULT_API_BASE_URL

SYSTEM_PROMPT = """你是会议纪要合并器。输入包含两部分：
A. 已有纪要（JSON，可能为空数组）
B. 本次新增的转录片段，每行格式为 [seg_id] SPEAKER_x start-end秒 文字

任务：把 B 里的新信息合并进 A，输出合并后的完整纪要。

输出一个 JSON 对象，不要输出解释、Markdown 或代码块：
{
  "decisions": [{"text": "决定内容", "source_ids": ["seg_0001"]}],
  "action_items": [{"task": "待办内容", "owner": "待确认", "due": "周五 或 待确认", "source_ids": ["seg_0002"]}],
  "open_questions": [{"text": "待确认问题", "source_ids": ["seg_0003"]}]
}

必须遵守的规则：
1. A 中仍然有效的条目要保留，source_ids 不许修改、不许删除；若被新结论推翻或合并，可更新措辞并合并 source_ids。
2. 新增条目只能引用 B 中出现过的 seg_id。
3. 同一件事不要重复：语义相同就合并成一条，source_ids 取并集。
4. owner 只能填转录中出现的 SPEAKER_数字 或"待确认"，实时阶段没有说话人信息，一律填"待确认"。
5. due 只能填原文明确出现的时间表达，否则填"待确认"，不要推测。
6. 没有对应条目时返回空数组，不要编造。
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="增量纪要：transcript_live.json -> minutes_live.json")
    parser.add_argument("--transcript", type=Path, help="输入的 transcript_live.json")
    parser.add_argument("--output", type=Path, help="输出的 minutes_live.json")
    parser.add_argument("--mode", choices=["api", "ollama", "rule"], default="api")
    parser.add_argument("--full", action="store_true", help="忽略 coverage，用整场转录重算")
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", dest="base_url", default=None)
    parser.add_argument("--ollama-url", dest="ollama_url", default=None)
    parser.add_argument("--api-key", dest="api_key", default=None)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max-new-segments", dest="max_new_segments", type=int, default=200,
                        help="单次最多合并多少条新片段，超出的留到下一轮")
    parser.add_argument("--check", action="store_true",
                        help="只测接口连通性与模型名，不读写任何纪要文件")
    return parser.parse_args()


def load_json(path: Path) -> dict | None:
    return load_json_safe(path, default=None)


def load_config(args: argparse.Namespace) -> dict:
    mode = getattr(args, "mode", "api")
    return resolve_config(
        "ollama" if mode == "ollama" else "api",
        model=getattr(args, "model", None),
        base_url=getattr(args, "base_url", None),
        api_key=getattr(args, "api_key", None),
        ollama_url=getattr(args, "ollama_url", None),
    )


def compact_minutes(minutes: dict) -> dict:
    """喂给模型的已有纪要，去掉校验报告等无关字段，控制 token。"""
    result = {}
    for key in SECTIONS:
        items = []
        for item in minutes.get(key, []) or []:
            if not isinstance(item, dict):
                continue
            if key == "action_items":
                items.append({
                    "task": item.get("task", ""),
                    "owner": item.get("owner", PENDING),
                    "due": item.get("due", PENDING),
                    "source_ids": list(item.get("source_ids", []) or []),
                })
            else:
                items.append({
                    "text": item.get("text", ""),
                    "source_ids": list(item.get("source_ids", []) or []),
                })
        result[key] = items
    return result


def call_api(config: dict, user_content: str, timeout: int) -> dict:
    return call_llm_json(config, SYSTEM_PROMPT, user_content, timeout=timeout, temperature=0)


def normalize_key(text: str) -> str:
    """去标点与空白，用于判重。"""
    return re.sub(r"[\s，。、；：？！,.;:?!\-—\"'“”‘’（）()《》\[\]]", "", str(text or ""))


def _prepare_item(item: dict, key: str, *, coerce_owner: bool = False) -> dict:
    """规范化条目基本结构；LLM 模式下保留非法 owner，交由 validate() 明确记入 rejected。"""
    if key == "action_items":
        owner = str(item.get("owner") or PENDING).strip() or PENDING
        if coerce_owner and owner != PENDING and not re.fullmatch(r"SPEAKER_\d+", owner):
            owner = PENDING
        due = str(item.get("due") or PENDING).strip() or PENDING
        return {
            "task": str(item.get("task") or item.get("text") or "").strip(),
            "owner": owner,
            "due": due,
            "source_ids": list(item.get("source_ids") or []) if isinstance(item.get("source_ids"), list) else [],
        }
    return {
        "text": str(item.get("text") or item.get("task") or "").strip(),
        "source_ids": list(item.get("source_ids") or []) if isinstance(item.get("source_ids"), list) else [],
    }


# 向后兼容（显式保留但不用于静默掩盖 LLM 字段）
def coerce_fields(item: dict, key: str) -> dict:
    return _prepare_item(item, key, coerce_owner=False)


def _has_any_items(payload: dict) -> bool:
    return any(bool(payload.get(key)) for key in SECTIONS)


def deduplicate_sections(payload: dict, *, coerce_owner: bool = False) -> dict:
    """对单份完整纪要内部做同键去重（合并 source_ids），不把旧条目强行并回。"""
    cleaned: dict[str, list[dict]] = {}
    for key in SECTIONS:
        bucket: list[dict] = []
        index: dict[str, int] = {}
        raw_items = payload.get(key, []) if isinstance(payload, dict) else []
        for source in raw_items or []:
            if not isinstance(source, dict):
                continue
            item = _prepare_item(source, key, coerce_owner=coerce_owner)
            content = item.get("task") if key == "action_items" else item.get("text")
            if not content:
                continue
            lookup = normalize_key(content)
            if not lookup:
                continue
            if lookup in index:
                target = bucket[index[lookup]]
                ids = list(dict.fromkeys(list(target.get("source_ids", [])) + list(item.get("source_ids", []))))
                target["source_ids"] = ids
                continue
            index[lookup] = len(bucket)
            bucket.append(item)
        cleaned[key] = bucket
    return cleaned


def merge_sections(previous: dict, incoming: dict, *, coerce_owner: bool = False) -> dict:
    """按语义键合并两份纪要（仅用于 rule 模式增量合并，因为规则版只看新增 batch）。"""
    combined = {
        key: list(previous.get(key, []) or []) + list(incoming.get(key, []) or [])
        for key in SECTIONS
    }
    return deduplicate_sections(combined, coerce_owner=coerce_owner)


def build_user_content(previous: dict, new_segments: list[dict], full: bool) -> str:
    existing = "（空，这是本场第一次整理）" if not any(previous.values()) else json.dumps(
        previous, ensure_ascii=False, indent=1)
    lines = "\n".join(segment_line(segment) for segment in new_segments)
    scope = "整场转录" if full else "新增转录片段"
    return (f"A. 已有纪要：\n{existing}\n\n"
            f"B. {scope}（共 {len(new_segments)} 条）：\n{lines}\n\n"
            "请输出合并后的完整纪要 JSON。")


def check_api(config: dict, timeout: int) -> int:
    """发一次最小请求，确认 key、地址与模型名都对。"""
    ok, message, details = check_endpoint(config, timeout=timeout)
    stream = sys.stdout if ok else sys.stderr
    print(message, file=stream)
    if ok:
        return 0
    return 2 if details.get("missing_api_key") else 1


def build_from_rules(segments: list[dict]) -> dict:
    from minutes import build_from_rules as rule_build

    return rule_build({"segments": segments})


def run_incremental_summary(
    transcript: dict,
    previous_payload: dict | None,
    *,
    mode: str = "api",
    full: bool = False,
    config: dict | None = None,
    timeout: int = 120,
    max_new_segments: int = 200,
) -> dict | None:
    """执行增量或全量纪要整理，返回待落盘的 minutes payload；若无新增片段返回 None。"""
    from minutes import normalize, validate

    segments: list[dict] = transcript["segments"]
    if not segments:
        return None

    prev_data = previous_payload or {}
    coverage = prev_data.get("coverage") or {}
    covered = 0 if full else int(coverage.get("segment_count") or 0)
    covered = max(0, min(covered, len(segments)))

    pending = segments if full else segments[covered:]
    if not pending and not full:
        return None

    chunk = max(1, max_new_segments) if max_new_segments > 0 else len(pending)
    batches = [pending[i:i + chunk] for i in range(0, len(pending), chunk)] or [[]]

    previous = ({key: [] for key in SECTIONS} if full else compact_minutes(prev_data))

    use_llm = mode in ("api", "ollama")
    generator: dict = {
        "mode": mode,
        "model": None,
        "prompt_version": PROMPT_VERSION if use_llm else None,
        "temperature": 0,
        "full": bool(full),
        "batches": len(batches),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    if use_llm and config is not None:
        generator["model"] = config["model"]
        generator["endpoint"] = config["base_url"]

    merged = previous
    processed = 0
    llm_ok_batches = 0
    fallback_batches = 0
    fallback_reasons: list[str] = []

    for index, batch in enumerate(batches, start=1):
        if not batch:
            continue
        if len(batches) > 1:
            print(f"第 {index}/{len(batches)} 批：{len(batch)} 条片段")

        if use_llm and config is not None:
            try:
                raw = call_api(config, build_user_content(merged, batch, full), timeout)
                if not isinstance(raw, dict):
                    raise ValueError("接口返回的不是 JSON 对象")
                has_schema = any(k in raw for k in SECTIONS)
                if not has_schema:
                    raise ValueError("返回 JSON 缺少标准纪要字段")

                candidate = deduplicate_sections(raw, coerce_owner=False)
                raw_entry_count = sum(
                    len(raw.get(k) or []) for k in SECTIONS if isinstance(raw.get(k), list)
                )
                # 安全保护：已有非空纪要时，若增量整理返回全空（或模型返回条目均损坏）则保留 previous 并退回规则补充
                if _has_any_items(merged) and not _has_any_items(candidate):
                    if raw_entry_count > 0:
                        raise ValueError("模型返回条目均无法解析，已保留已有纪要并降级")
                    if not full:
                        raise ValueError("增量整理返回空纪要，已保留已有纪要并降级")
                merged = candidate
                llm_ok_batches += 1
            except (RuntimeError, ValueError, json.JSONDecodeError, urllib.error.URLError,
                    ConnectionError, TimeoutError, OSError) as error:
                print(f"接口整理失败，本批退回规则版：{error}", file=sys.stderr)
                rule_raw = build_from_rules(batch)
                merged = merge_sections(merged, rule_raw, coerce_owner=True)
                fallback_batches += 1
                fallback_reasons.append(f"batch#{index}:{error}")
        else:
            rule_raw = build_from_rules(batch)
            merged = merge_sections(merged, rule_raw, coerce_owner=True)
        processed += len(batch)

    if use_llm and fallback_batches > 0:
        reason_text = "; ".join(fallback_reasons)[:300]
        if llm_ok_batches == 0:
            generator.update({
                "mode": "rule",
                "prompt_version": None,
                "fallback_from": mode,
                "fallback_reason": reason_text,
                "partial_fallback": False,
            })
        else:
            generator.update({
                "mode": mode,
                "fallback_from": mode,
                "fallback_reason": reason_text,
                "partial_fallback": True,
                "fallback_batches": fallback_batches,
            })

    cleaned, report = validate(normalize(merged), {"segments": segments})

    # 若全部批次都走 LLM，且本轮校验拒绝了全部条目导致 0 条保留，而此前已有纪要，保留之前已校验纪要并标记回退
    if (use_llm and fallback_batches == 0 and not report["ok"]
            and sum(report["counts"].values()) == 0 and _has_any_items(previous)):
        prev_cleaned, prev_report = validate(normalize(previous), {"segments": segments})
        prev_report["rejected_from_llm"] = report["rejected"]
        prev_report["issues"] = list(prev_report["issues"]) + [
            f"本轮 {mode} 输出全部未通过校验（拒绝 {len(report['rejected'])} 条），已保留上一版纪要"
        ]
        cleaned, report = prev_cleaned, prev_report
        generator.update({
            "fallback_from": mode,
            "fallback_reason": f"validation_rejected_all:{len(report['rejected_from_llm'])}",
            "partial_fallback": True,
        })

    return {
        "schema_version": SCHEMA_VERSION,
        "audio_id": (transcript.get("audio") or {}).get("audio_id"),
        "generator": generator,
        "decisions": cleaned["decisions"],
        "action_items": cleaned["action_items"],
        "open_questions": cleaned["open_questions"],
        "validation": report,
        "coverage": {
            "segment_count": covered + processed,
            "last_seg_id": segments[min(covered + processed, len(segments)) - 1].get("seg_id"),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        },
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()

    if args.check:
        return check_api(load_config(args), args.timeout)

    if not args.transcript or not args.output:
        print("需要 --transcript 和 --output；只想测接口就加 --check。", file=sys.stderr)
        return 2

    transcript = load_json(args.transcript)
    if not transcript or not isinstance(transcript.get("segments"), list):
        print(f"读取转录失败或没有片段：{args.transcript}", file=sys.stderr)
        return 2
    segments: list[dict] = transcript["segments"]
    if not segments:
        print("转录里还没有片段，跳过本轮纪要。")
        return 0

    previous_payload = load_json(args.output) or {}
    config = load_config(args) if args.mode in ("api", "ollama") else None

    output = run_incremental_summary(
        transcript,
        previous_payload,
        mode=args.mode,
        full=bool(args.full),
        config=config,
        timeout=args.timeout,
        max_new_segments=args.max_new_segments,
    )
    if output is None:
        covered = int((previous_payload.get("coverage") or {}).get("segment_count") or 0)
        print(f"没有新增片段（已覆盖 {covered} 条），跳过本轮纪要。")
        return 0

    atomic_write_json(args.output, output)

    generator = output["generator"]
    report = output["validation"]
    counts = report["counts"]
    if generator.get("partial_fallback"):
        mode_text = f"{generator['mode']}（部分批次降级）"
    elif generator.get("fallback_from"):
        mode_text = f"{generator['mode']}（降级）"
    else:
        mode_text = str(generator["mode"])
    processed = output["coverage"]["segment_count"] - (
        0 if args.full else min(int((previous_payload.get("coverage") or {}).get("segment_count") or 0), len(segments))
    )
    print(f"方式：{mode_text}  处理 {processed} 条片段（{generator['batches']} 批）  "
          f"决定 {counts['decisions']} / 待办 {counts['action_items']} / 待确认 {counts['open_questions']}")
    if report["rejected"]:
        print(f"未通过校验 {len(report['rejected'])} 条，详见 validation.rejected")
    print(f"已保存：{args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
