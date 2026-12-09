"""统一 LLM 客户端：支持 OpenAI 兼容 API 与本地 Ollama，供离线与实时纪要共用。

配置读取顺序：命令行参数 > 环境变量 > config/llm.local.json > 默认值。
OpenAI 兼容 API 环境变量：LLM_BASE_URL / LLM_API_KEY / LLM_MODEL
Ollama 环境变量：OLLAMA_URL / OLLAMA_MODEL
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from common import load_json_safe

SCRIPT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = SCRIPT_DIR / "config" / "llm.local.json"

# 2026-12 起 DeepSeek 的通用模型叫 deepseek-flash（deepseek-chat 是旧名）
DEFAULT_API_BASE_URL = "https://api.deepseek.com"
DEFAULT_API_MODEL = "deepseek-flash"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_OLLAMA_MODEL = "qwen2.5:7b"


def resolve_config(
    mode: str = "api",
    *,
    model: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    ollama_url: str | None = None,
    config_path: Path | str = CONFIG_PATH,
) -> dict[str, str]:
    """按 CLI > 环境变量 > config/llm.local.json > 默认值 解析模型配置。"""
    file_config = load_json_safe(config_path) or {}
    if not isinstance(file_config, dict):
        file_config = {}

    normalized_mode = "ollama" if mode in ("ollama", "llm") else "api"
    if normalized_mode == "ollama":
        resolved_url = (
            ollama_url
            or base_url
            or os.environ.get("OLLAMA_URL")
            or file_config.get("ollama_url")
            or DEFAULT_OLLAMA_URL
        )
        resolved_model = (
            model
            or os.environ.get("OLLAMA_MODEL")
            or file_config.get("ollama_model")
            or DEFAULT_OLLAMA_MODEL
        )
        return {
            "mode": "ollama",
            "base_url": str(resolved_url).rstrip("/"),
            "api_key": "",
            "model": str(resolved_model),
        }

    resolved_url = (
        base_url
        or os.environ.get("LLM_BASE_URL")
        or file_config.get("base_url")
        or DEFAULT_API_BASE_URL
    )
    resolved_key = (
        api_key
        or os.environ.get("LLM_API_KEY")
        or file_config.get("api_key")
        or ""
    )
    resolved_model = (
        model
        or os.environ.get("LLM_MODEL")
        or file_config.get("model")
        or DEFAULT_API_MODEL
    )
    return {
        "mode": "api",
        "base_url": str(resolved_url).rstrip("/"),
        "api_key": str(resolved_key),
        "model": str(resolved_model),
    }


def extract_json(text: str) -> dict[str, Any]:
    """从模型输出中提取最外层 JSON 对象，兼容 Markdown 代码块包裹。"""
    cleaned = str(text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("返回内容里没有 JSON 对象")
    parsed = json.loads(cleaned[start:end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("返回的 JSON 顶层不是对象")
    return parsed


def list_ollama_models(url: str, timeout: int = 5) -> list[str]:
    endpoint = f"{url.rstrip('/')}/api/tags"
    with urllib.request.urlopen(endpoint, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    return [str(item.get("name", "")) for item in data.get("models", []) if item.get("name")]


def call_ollama_json(
    base_url: str,
    model: str,
    system_prompt: str,
    user_content: str,
    *,
    timeout: int = 180,
    temperature: float = 0,
) -> dict[str, Any]:
    """调用本地 Ollama `/api/chat` 并解析 JSON 对象。"""
    url = base_url.rstrip("/")
    available = list_ollama_models(url)
    if model not in available and f"{model}:latest" not in available:
        raise RuntimeError(
            f"Ollama 中没有模型 {model}。先运行：ollama pull {model}\n"
            f"当前已安装：{', '.join(available) if available else '无'}"
        )

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "stream": False,
        "format": "json",
        "options": {"temperature": temperature},
    }
    request = urllib.request.Request(
        f"{url}/api/chat",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))

    content = (data.get("message") or {}).get("content", "")
    if not str(content).strip():
        raise RuntimeError("Ollama 返回空内容")
    return extract_json(content)


def _chat_completions_url(base_url: str) -> str:
    cleaned = base_url.rstrip("/")
    if cleaned.endswith("/chat/completions"):
        return cleaned
    return f"{cleaned}/chat/completions"


def call_openai_json(
    base_url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_content: str,
    *,
    timeout: int = 120,
    temperature: float = 0,
    config_path: Path | str = CONFIG_PATH,
) -> dict[str, Any]:
    """调用 OpenAI 兼容 `/chat/completions`，不支持 `response_format` 时自动降级重试。"""
    if not api_key:
        raise RuntimeError(
            "没有配置 API key。三种方式任选：\n"
            "  1) 环境变量 LLM_API_KEY\n"
            f"  2) 写进 {config_path}（已被 .gitignore 的 *.local.json 忽略）\n"
            "  3) 命令行 --api-key"
        )

    url = _chat_completions_url(base_url)
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "temperature": temperature,
        "stream": False,
    }
    attempts = [dict(body, response_format={"type": "json_object"}), body]
    last_error: Exception | None = None
    for index, payload in enumerate(attempts):
        request = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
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
            if error.code in (400, 404, 422) and index == 0:
                continue  # 有的服务不支持 response_format，去掉再试一次
            raise last_error
        except urllib.error.URLError as error:
            raise RuntimeError(f"连接失败：{error.reason}") from error
    raise last_error or RuntimeError("接口调用失败")


def call_llm_json(
    config: dict[str, str],
    system_prompt: str,
    user_content: str,
    *,
    timeout: int = 120,
    temperature: float = 0,
) -> dict[str, Any]:
    """统一分发到 Ollama 或 OpenAI 兼容 API。"""
    mode = config.get("mode", "api")
    if mode in ("ollama", "llm"):
        return call_ollama_json(
            config["base_url"],
            config["model"],
            system_prompt,
            user_content,
            timeout=timeout,
            temperature=temperature,
        )
    return call_openai_json(
        config["base_url"],
        config.get("api_key", ""),
        config["model"],
        system_prompt,
        user_content,
        timeout=timeout,
        temperature=temperature,
    )


def check_endpoint(
    config: dict[str, str],
    *,
    timeout: int = 30,
    config_path: Path | str = CONFIG_PATH,
) -> tuple[bool, str, dict[str, Any]]:
    """探测 API 或 Ollama 连通性与模型可用性，返回 (ok, message, details)。"""
    mode = config.get("mode", "api")
    started = time.perf_counter()

    if mode in ("ollama", "llm"):
        try:
            models = list_ollama_models(config["base_url"], timeout=min(timeout, 10))
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as error:
            return False, f"连接 Ollama 失败：{error}（先启动服务：ollama serve）", {"error": str(error)}
        elapsed = time.perf_counter() - started
        model = config["model"]
        found = model in models or f"{model}:latest" in models
        if not found:
            msg = (
                f"Ollama 可达（{config['base_url']}），但缺少模型 {model}。"
                f"当前已安装：{', '.join(models) if models else '无'}"
            )
            return False, msg, {"elapsed_s": round(elapsed, 3), "models": models}
        msg = f"Ollama 可用：{config['base_url']}\n模型：{model}    延迟：{elapsed:.2f} 秒"
        return True, msg, {"elapsed_s": round(elapsed, 3), "models": models}

    if not config.get("api_key"):
        return (
            False,
            f"没有配置 API key。设置环境变量 LLM_API_KEY，或填进 {config_path}（模板见 config/llm.example.json）。",
            {"missing_api_key": True},
        )

    url = _chat_completions_url(config["base_url"])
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
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {config['api_key']}",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:300]
        hints = [f"接口返回 HTTP {error.code}：{detail}"]
        if error.code == 401:
            hints.append("key 无效或已过期，请检查对应平台的 API Key。")
        elif error.code == 400 and "model" in detail.lower():
            hints.append(f"模型名可能不对，试试 --model {DEFAULT_API_MODEL}。")
        elif error.code == 402:
            hints.append("账户余额不足。")
        return False, "\n".join(hints), {"http_status": error.code, "detail": detail}
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as error:
        reason = getattr(error, "reason", error)
        return False, f"连接失败：{reason}", {"error": str(reason)}

    elapsed = time.perf_counter() - started
    content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "")
    usage = data.get("usage") or {}
    msg = (
        f"接口可用：{config['base_url']}\n"
        f"模型：{config['model']}    延迟：{elapsed:.2f} 秒    "
        f"tokens：{usage.get('prompt_tokens')} + {usage.get('completion_tokens')}\n"
        f"返回：{str(content).strip()!r}"
    )
    return True, msg, {
        "elapsed_s": round(elapsed, 3),
        "usage": usage,
        "content": str(content).strip(),
    }
