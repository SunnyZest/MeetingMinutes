"""Tests for common.py (UTF-8 BOM, thread-safe atomic writes) and llm_client.py."""

from __future__ import annotations

import io
import json
import threading
import urllib.error
from pathlib import Path
from unittest.mock import patch

import pytest

import common
import llm_client


def test_load_json_handles_utf8_bom(tmp_path: Path) -> None:
    target = tmp_path / "bom.json"
    payload = {"audio_id": "测试", "segments": [{"seg_id": "seg_001", "text": "你好"}]}
    target.write_bytes(b"\xef\xbb\xbf" + json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    assert common.read_text_utf8(target).startswith("{")
    assert common.load_json(target) == payload
    assert common.load_json_safe(target) == payload


def test_load_json_safe_returns_default_on_missing_or_corrupt(tmp_path: Path) -> None:
    assert common.load_json_safe(tmp_path / "nope.json", default={"x": 1}) == {"x": 1}
    bad = tmp_path / "bad.json"
    bad.write_text("{not valid json", encoding="utf-8")
    assert common.load_json_safe(bad, default=None) is None
    with pytest.raises(FileNotFoundError):
        common.load_json(tmp_path / "nope.json")


def test_atomic_write_json_thread_safety_and_no_tmp_leak(tmp_path: Path) -> None:
    target = tmp_path / "state.json"
    errors: list[Exception] = []

    def writer(worker_id: int) -> None:
        try:
            for step in range(25):
                common.atomic_write_json(target, {"worker": worker_id, "step": step})
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    loaded = common.load_json(target)
    assert "worker" in loaded and "step" in loaded
    leftover = [p for p in tmp_path.iterdir() if p.suffix == ".tmp"]
    assert leftover == []


def test_atomic_write_cleans_tmp_on_replace_failure(tmp_path: Path) -> None:
    target = tmp_path / "fail.json"
    with patch("common.os.replace", side_effect=OSError("locked")):
        with pytest.raises(OSError):
            common.atomic_write_json(target, {"a": 1}, retries=2, fallback_direct=False)
    leftover = [p for p in tmp_path.iterdir() if p.suffix == ".tmp"]
    assert leftover == []


def test_llm_client_config_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "llm.local.json"
    cfg.write_bytes(
        b"\xef\xbb\xbf"
        + json.dumps({
            "base_url": "https://from-file.example/v1",
            "api_key": "file-key",
            "model": "file-model",
            "ollama_url": "http://file-ollama:11434",
            "ollama_model": "file-qwen",
        }).encode("utf-8")
    )

    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    c1 = llm_client.resolve_config("api", config_path=cfg)
    assert c1["base_url"] == "https://from-file.example/v1"
    assert c1["api_key"] == "file-key"
    assert c1["model"] == "file-model"

    monkeypatch.setenv("LLM_API_KEY", "env-key")
    monkeypatch.setenv("LLM_MODEL", "env-model")
    c2 = llm_client.resolve_config("api", config_path=cfg)
    assert c2["api_key"] == "env-key"
    assert c2["model"] == "env-model"

    c3 = llm_client.resolve_config("api", api_key="cli-key", model="cli-model", config_path=cfg)
    assert c3["api_key"] == "cli-key"
    assert c3["model"] == "cli-model"

    c4 = llm_client.resolve_config("ollama", config_path=cfg)
    assert c4["mode"] == "ollama"
    assert c4["base_url"] == "http://file-ollama:11434"
    assert c4["model"] == "file-qwen"


def test_llm_client_extract_json_markdown_fences() -> None:
    raw = '```json\n{"decisions": [], "action_items": [], "open_questions": []}\n```'
    assert llm_client.extract_json(raw) == {"decisions": [], "action_items": [], "open_questions": []}


def test_llm_client_retries_without_response_format_on_http_400() -> None:
    payloads_seen: list[dict] = []

    class FakeResp:
        def __init__(self, body: dict) -> None:
            self._data = json.dumps(body).encode("utf-8")

        def read(self) -> bytes:
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=120):
        body = json.loads(req.data.decode("utf-8"))
        payloads_seen.append(body)
        if "response_format" in body:
            raise urllib.error.HTTPError(
                req.full_url, 400, "Bad Request", {}, io.BytesIO(b"response_format unsupported")
            )
        return FakeResp({"choices": [{"message": {"content": '{"ok": true}'}}]})

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        result = llm_client.call_openai_json(
            "https://api.example.com",
            "secret-key",
            "test-model",
            "sys",
            "user",
        )
    assert result == {"ok": True}
    assert len(payloads_seen) == 2
    assert "response_format" in payloads_seen[0]
    assert "response_format" not in payloads_seen[1]
