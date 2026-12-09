"""共享工具与常量：UTF-8 BOM 兼容读写、线程安全原子写、转录行格式化。"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

PENDING = "待确认"
SECTIONS = ("decisions", "action_items", "open_questions")

_PATH_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[Path, threading.Lock] = {}


def _lock_for(path: Path) -> threading.Lock:
    resolved = path.resolve()
    with _PATH_LOCKS_GUARD:
        lock = _PATH_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _PATH_LOCKS[resolved] = lock
        return lock


def read_text_utf8(path: Path | str) -> str:
    """读取 UTF-8 文本，自动剥离 Windows 下常见的 UTF-8 BOM。"""
    return Path(path).read_text(encoding="utf-8-sig")


def load_json(path: Path | str) -> Any:
    """严格读取 JSON（兼容 UTF-8 BOM）；文件不存在或格式损坏时抛出异常。"""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"文件不存在：{target}")
    return json.loads(read_text_utf8(target))


def load_json_safe(path: Path | str, default: Any = None) -> Any:
    """容错读取 JSON（兼容 UTF-8 BOM）；不存在、可读异常或格式错误时返回 default。"""
    target = Path(path)
    if not target.is_file():
        return default
    try:
        return json.loads(read_text_utf8(target))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return default


def atomic_write_json(
    path: Path | str,
    payload: Any,
    *,
    retries: int = 5,
    fallback_direct: bool = True,
) -> None:
    """线程安全的原子 JSON 写入。

    使用按路径加锁 + 唯一临时文件名，避免多线程并发写同一文件时相互覆盖或撞上
    同一个 `.tmp` 路径，并在异常时自动清理临时文件。
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2)

    lock = _lock_for(target)
    with lock:
        tmp = target.parent / (
            f".{target.name}.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp"
        )
        last_error: OSError | None = None
        try:
            tmp.write_text(text, encoding="utf-8")
            for attempt in range(max(1, retries)):
                try:
                    os.replace(tmp, target)
                    return
                except OSError as error:
                    last_error = error
                    time.sleep(0.03 * (attempt + 1))
        except OSError as error:
            last_error = error
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

        if fallback_direct:
            target.write_text(text, encoding="utf-8")
            return
        if last_error is not None:
            raise last_error


def segment_line(segment: dict) -> str:
    """把一条转录片段格式化为喂给 LLM 的标准行。"""
    speaker = segment.get("speaker") or "SPEAKER_?"
    start = float(segment.get("start", 0.0))
    end = float(segment.get("end", 0.0))
    return f"[{segment.get('seg_id')}] {speaker} {start:.2f}-{end:.2f}s {segment.get('text', '')}"
