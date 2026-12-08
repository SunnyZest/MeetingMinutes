"""繁简转换：Whisper 识别中文时会夹杂繁体，这里统一转成简体。

用 zhconv（纯 Python，无需编译）。没装就原样返回，不影响主流程，
只是输出可能仍带繁体。

单独测试：
    python -c "from zh_text import to_simplified; print(to_simplified('這樣咱們能變成較過'))"
"""

from __future__ import annotations

import warnings

_CONVERT = None
try:
    with warnings.catch_warnings():
        # zhconv 内部用 pkg_resources，导入时会打一条弃用警告，这里压掉
        warnings.simplefilter("ignore")
        from zhconv import convert as _convert

    _CONVERT = _convert
except ImportError:
    _CONVERT = None


def available() -> bool:
    return _CONVERT is not None


def to_simplified(text: str, enabled: bool = True) -> str:
    """繁体转简体；失败时原样返回，不抛异常。"""
    if not text or not enabled or _CONVERT is None:
        return text
    try:
        return _CONVERT(text, "zh-cn")
    except Exception:
        return text
