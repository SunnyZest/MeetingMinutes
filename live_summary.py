"""增量纪要：上一版纪要 + 新增转录片段 -> 更新后的 minutes_live.json。

用法（PowerShell，yolov8 环境）：

    # 增量（默认，只处理 coverage 之后的新片段）
    D:\\miniconda3\\envs\\yolov8\\python.exe live_summary.py `
        --transcript outputs\\live\\live_20261207_223000\\transcript_live.json `
        --output outputs\\live\\live_20261207_223000\\minutes_live.json --mode api

    # 全量终稿（忽略 coverage，用整场转录重算）
    D:\\miniconda3\\envs\\yolov8\\python.exe live_summary.py --transcript ... --output ... --full

    # 不联网，只用关键词规则
    D:\\miniconda3\\envs\\yolov8\\python.exe live_summary.py --transcript ... --mode rule

密钥与地址的读取顺序：命令行参数 > 环境变量 > config/llm.local.json。
环境变量：LLM_BASE_URL / LLM_API_KEY / LLM_MODEL。

设计约束（沿用 minutes.py）：
    1. LLM 只负责合并整理，不生成或改写转录文字。
    2. owner 只能来自转录中的说话人编号，实时阶段没有说话人，统一填"待确认"。
    3. due 只能来自原文明确出现的时间表达，否则"待确认"。
    4. 每条必须带 source_ids，且必须能在 transcript 中找到。
    5. 接口失败、格式错误或校验不通过时退回规则版，并把原因写进 generator。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = SCRIPT_DIR / "config" / "llm.local.json"

SCHEMA_VERSION = "1.0"
PROMPT_VERSION = "live-minutes-v1"
PENDING = "待确认"
# 2026-12 起 DeepSeek 的通用模型叫 deepseek-flash（deepseek-chat 是旧名）
DEFAULT_MODEL = "deepseek-flash"
DEFAULT_BASE_URL = "https://api.deepseek.com"
SECTIONS = ("decisions", "action_items", "open_questions")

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
1. A 中仍然有效的条目要保留，source_ids 不许修改、不许删除。
2. 新增条目只能引用 B 中出现过的 seg_id。
3. 同一件事不要重复：语义相同就合并成一条，source_ids 取并集。
4. owner 只能填 SPEAKER_数字 或"待确认"，实时阶段没有说话人信息，一律填"待确认"。
5. due 只能填原文明确出现的时间表达，否则填"待确认"，不要推测。
6. 没有对应条目时返回空数组，不要编造。
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="增量纪要：transcript_live.json -> minutes_live.json")
    parser.add_argument("--transcript", type=Path, help="输入的 transcript_live.json")
    parser.add_argument("--output", type=Path, help="输出的 minutes_live.json")
    parser.add_argument("--mode", choices=["api", "rule"], default="api")
    parser.add_argument("--full", action="store_true", help="忽略 coverage，用整场转录重算")
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", dest="base_url", default=None)
    parser.add_argument("--api-key", dest="api_key", default=None)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max-new-segments", dest="max_new_segments", type=int, default=200,
                        help="单次最多合并多少条新片段，超出的留到下一轮")
    parser.add_argument("--check", action="store_true",
                        help="只测接口连通性与模型名，不读写任何纪要文件")
    return parser.parse_args()


def load_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def load_config(args: argparse.Namespace) -> dict:
    file_config = load_json(CONFIG_PATH) or {}
    base_url = (args.base_url or os.environ.get("LLM_BASE_URL")
                or file_config.get("base_url") or DEFAULT_BASE_URL)
    api_key = (args.api_key or os.environ.get("LLM_API_KEY")
               or file_config.get("api_key") or "")
    model = (args.model or os.environ.get("LLM_MODEL")
             or file_config.get("model") or DEFAULT_MODEL)
    return {"base_url": str(base_url).rstrip("/"), "api_key": str(api_key), "model": str(model)}


def segment_line(segment: dict) -> str:
    speaker = segment.get("speaker") or "SPEAKER_?"
    start = float(segment.get("start", 0.0))
    end = float(segment.get("end", 0.0))
    return f"[{segment.get('seg_id')}] {speaker} {start:.2f}-{end:.2f}s {segment.get('text', '')}"


def compact_minutes(minutes: dict) -> dict:
    """喂给模型的已有纪要，去掉校验报告等无关字段，控制 token。"""
    result = {}
    for key in SECTIONS:
        items = []
        for item in minutes.get(key, []) or []:
            if key == "action_items":
                items.append({
                    "task": item.get("task", ""),
                    "owner": item.get("owner", PENDING),
                    "due": item.get("due", PENDING),
                    "source_ids": item.get("source_ids", []),
                })
            else:
                items.append({
                    "text": item.get("text", ""),
                    "source_ids": item.get("source_ids", []),
                })
        result[key] = items
    return result


def extract_json(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("返回内容里没有 JSON 对象")
    return json.loads(cleaned[start:end + 1])


def call_api(config: dict, user_content: str, timeout: int) -> dict:
    if not config["api_key"]:
        raise RuntimeError(
            "没有配置 API key。三种方式任选：\n"
            "  1) 环境变量 LLM_API_KEY\n"
            f"  2) 写进 {CONFIG_PATH}（已被 .gitignore 的 *.local.json 忽略）\n"
            "  3) 命令行 --api-key"
        )

    url = f"{config['base_url']}/chat/completions"
    body = {
        "model": config["model"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0,
        "stream": False,
    }
    attempts = [dict(body, response_format={"type": "json_object"}), body]
    last_error: Exception | None = None
    for payload in attempts:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {config['api_key']}",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
            content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "")
            if not str(content).strip():
                raise RuntimeError("接口返回空内容")
            return extract_json(content)
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:300]
            last_error = RuntimeError(f"HTTP {error.code}：{detail}")
            if error.code in (400, 404, 422) and payload is attempts[0]:
                continue  # 有的服务不支持 response_format，去掉再试一次
            raise last_error
        except urllib.error.URLError as error:
            raise RuntimeError(f"连接失败：{error.reason}") from error
    raise last_error or RuntimeError("接口调用失败")


def normalize_key(text: str) -> str:
    """去标点与空白，用于判重。"""
    return re.sub(r"[\s，。、；：？！,.;:?!\-—\"'“”‘’（）()《》\[\]]", "", str(text or ""))


def coerce_fields(item: dict, key: str) -> dict:
    """把明显不合规的字段拉回可校验范围，避免整条被丢弃。"""
    if key == "action_items":
        owner = str(item.get("owner") or PENDING).strip()
        if not re.fullmatch(r"SPEAKER_\d+", owner):
            owner = PENDING
        due = str(item.get("due") or PENDING).strip() or PENDING
        return {
            "task": str(item.get("task") or item.get("text") or "").strip(),
            "owner": owner,
            "due": due,
            "source_ids": item.get("source_ids") or [],
        }
    return {
        "text": str(item.get("text") or item.get("task") or "").strip(),
        "source_ids": item.get("source_ids") or [],
    }


def merge_sections(previous: dict, incoming: dict) -> dict:
    """按语义键合并：同键条目合并 source_ids，保持已有顺序。"""
    merged: dict[str, list[dict]] = {}
    for key in SECTIONS:
        bucket: list[dict] = []
        index: dict[str, int] = {}
        for source in (previous.get(key, []) or []) + (incoming.get(key, []) or []):
            item = coerce_fields(source, key)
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
        merged[key] = bucket
    return merged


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
    if not config["api_key"]:
        print("没有配置 API key。设置环境变量 LLM_API_KEY，或填进 "
              f"{CONFIG_PATH}（模板见 config/llm.example.json）。", file=sys.stderr)
        return 2

    url = f"{config['base_url']}/chat/completions"
    body = {
        "model": config["model"],
        "messages": [{"role": "user", "content": "只回复两个字符：ok"}],
        "max_tokens": 32,
        "temperature": 0,
        "stream": False,
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {config['api_key']}"},
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:300]
        print(f"接口返回 HTTP {error.code}：{detail}", file=sys.stderr)
        if error.code == 401:
            print("key 无效或已过期，去 platform.deepseek.com/api_keys 重新生成。", file=sys.stderr)
        elif error.code == 400 and "model" in detail.lower():
            print("模型名可能不对，试试 --model deepseek-flash。", file=sys.stderr)
        elif error.code == 402:
            print("账户余额不足。", file=sys.stderr)
        return 1
    except urllib.error.URLError as error:
        print(f"连接失败：{error.reason}", file=sys.stderr)
        return 1

    elapsed = time.perf_counter() - started
    content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "")
    usage = data.get("usage") or {}
    print(f"接口可用：{config['base_url']}")
    print(f"模型：{config['model']}    延迟：{elapsed:.2f} 秒    "
          f"tokens：{usage.get('prompt_tokens')} + {usage.get('completion_tokens')}")
    print(f"返回：{str(content).strip()!r}")
    return 0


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
    coverage = previous_payload.get("coverage") or {}
    covered = 0 if args.full else int(coverage.get("segment_count") or 0)
    covered = max(0, min(covered, len(segments)))

    pending = segments if args.full else segments[covered:]
    if not pending and not args.full:
        print(f"没有新增片段（已覆盖 {covered} 条），跳过本轮纪要。")
        return 0

    # 分批：既避免一次塞进超长上下文，也保证不会漏片段。
    # 之前是先截断再写 coverage=len(segments)，被截掉的尾巴会被永久跳过。
    chunk = max(1, args.max_new_segments) if args.max_new_segments > 0 else len(pending)
    batches = [pending[i:i + chunk] for i in range(0, len(pending), chunk)] or [[]]

    previous = ({key: [] for key in SECTIONS} if args.full
                else compact_minutes(previous_payload))

    generator = {
        "mode": args.mode,
        "model": None,
        "prompt_version": PROMPT_VERSION,
        "temperature": 0,
        "full": bool(args.full),
        "batches": len(batches),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    config = load_config(args) if args.mode == "api" else None
    if config is not None:
        generator["model"] = config["model"]
        generator["endpoint"] = config["base_url"]

    merged = previous
    processed = 0
    for index, batch in enumerate(batches, start=1):
        if not batch:
            continue
        if len(batches) > 1:
            print(f"第 {index}/{len(batches)} 批：{len(batch)} 条片段")
        raw: dict
        if config is not None:
            try:
                raw = call_api(config, build_user_content(merged, batch, args.full), args.timeout)
            except (RuntimeError, ValueError, json.JSONDecodeError) as error:
                print(f"接口整理失败，本批退回规则版：{error}", file=sys.stderr)
                raw = build_from_rules(batch)
                generator.update({"mode": "rule", "fallback_from": "api",
                                  "fallback_reason": str(error)[:300]})
        else:
            raw = build_from_rules(batch)
        merged = merge_sections(merged, raw if isinstance(raw, dict) else {})
        processed += len(batch)

    # 复用 minutes.py 的三道校验：结构、来源、字段
    from minutes import normalize, validate

    cleaned, report = validate(normalize(merged), {"segments": segments})

    output = {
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
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    counts = report["counts"]
    mode_text = generator["mode"] + ("（降级）" if generator.get("fallback_from") else "")
    print(f"方式：{mode_text}  处理 {processed} 条片段（{len(batches)} 批）  "
          f"决定 {counts['decisions']} / 待办 {counts['action_items']} / 待确认 {counts['open_questions']}")
    if report["rejected"]:
        print(f"未通过校验 {len(report['rejected'])} 条，详见 validation.rejected")
    print(f"已保存：{args.output}")
    return 0


def build_from_rules(segments: list[dict]) -> dict:
    from minutes import build_from_rules as rule_build

    return rule_build({"segments": segments})


if __name__ == "__main__":
    raise SystemExit(main())
