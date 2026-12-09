"""Tests for minutes.py (validation, fallback, per-section dedup) and live_summary.py (incremental merge)."""

from __future__ import annotations

from unittest.mock import patch

import live_summary
import minutes


def _sample_transcript(with_speakers: bool = True) -> dict:
    return {
        "audio": {"audio_id": "demo"},
        "segments": [
            {
                "seg_id": "seg_001",
                "start": 0.0,
                "end": 3.0,
                "speaker": "SPEAKER_00" if with_speakers else None,
                "text": "我们决定本周五发布第一版原型，我来负责提交。",
            },
            {
                "seg_id": "seg_002",
                "start": 3.5,
                "end": 6.0,
                "speaker": "SPEAKER_01" if with_speakers else None,
                "text": "下周一确认一下部署环境是否就绪？",
            },
        ],
    }


def test_minutes_build_from_rules_per_section_seen() -> None:
    tr = {
        "audio": {"audio_id": "dup"},
        "segments": [
            {"seg_id": "seg_001", "start": 0.0, "end": 2.0, "speaker": "SPEAKER_00",
             "text": "我们决定由我来负责本周五提交报告？"},
            {"seg_id": "seg_002", "start": 2.0, "end": 4.0, "speaker": "SPEAKER_00",
             "text": "我们决定由我来负责本周五提交报告？"},
        ],
    }
    res = minutes.build_from_rules(tr)
    # Must extract into ALL matching sections (decisions, action_items, open_questions) while deduplicating within each
    assert len(res["decisions"]) == 1
    assert len(res["action_items"]) == 1
    assert len(res["open_questions"]) == 1


def test_minutes_validate_owner_and_due_grounding() -> None:
    tr_spk = _sample_transcript(with_speakers=True)
    payload = minutes.normalize({
        "decisions": [{"text": "发布第一版原型", "source_ids": ["seg_001"]}],
        "action_items": [
            # Valid: SPEAKER_00 exists in transcript, "周五" appears inside "本周五"
            {"task": "提交原型", "owner": "SPEAKER_00", "due": "周五", "source_ids": ["seg_001"]},
            # Invalid owner: SPEAKER_99 not in transcript
            {"task": "编造说话人", "owner": "SPEAKER_99", "due": "待确认", "source_ids": ["seg_001"]},
            # Invalid due: "2026-12-31" does not appear in seg_001
            {"task": "编造日期", "owner": "SPEAKER_00", "due": "2026-12-31", "source_ids": ["seg_001"]},
        ],
        "open_questions": [],
    })
    cleaned, report = minutes.validate(payload, tr_spk)
    assert len(cleaned["action_items"]) == 1
    assert cleaned["action_items"][0]["owner"] == "SPEAKER_00"
    assert cleaned["action_items"][0]["due"] == "周五"
    reasons = [r["reason"] for r in report["rejected"]]
    assert "invalid_owner:SPEAKER_99" in reasons
    assert "ungrounded_due:2026-12-31" in reasons

    # Transcript WITHOUT assigned speakers: any SPEAKER_xx owner must be rejected
    tr_no_spk = _sample_transcript(with_speakers=False)
    payload_no_spk = minutes.normalize({
        "decisions": [],
        "action_items": [
            {"task": "提交原型", "owner": "SPEAKER_00", "due": "本周五", "source_ids": ["seg_001"]},
            {"task": "合法待办", "owner": "待确认", "due": "本周五", "source_ids": ["seg_001"]},
        ],
        "open_questions": [],
    })
    cleaned2, report2 = minutes.validate(payload_no_spk, tr_no_spk)
    assert len(cleaned2["action_items"]) == 1
    assert cleaned2["action_items"][0]["task"] == "合法待办"
    assert any(r["reason"] == "invalid_owner:SPEAKER_00" for r in report2["rejected"])


def test_minutes_llm_total_validation_failure_falls_back_to_rules() -> None:
    tr = _sample_transcript(with_speakers=True)
    bad_llm_output = {
        "decisions": [{"text": "幻觉决定", "source_ids": ["seg_999"]}],
        "action_items": [{"task": "幻觉任务", "owner": "SPEAKER_99", "due": "2099年", "source_ids": ["seg_001"]}],
        "open_questions": [],
    }
    with patch("minutes.call_llm_json", return_value=bad_llm_output):
        out = minutes.generate_minutes(tr, mode="api", api_key="fake", model="test-m")

    assert out["generator"]["mode"] == "rule"
    assert out["generator"]["fallback_from"] == "api"
    assert "validation_failed" in out["generator"]["fallback_reason"]
    assert out["generator"]["prompt_version"] is None
    assert len(out["decisions"]) >= 1
    assert "fallback_from_validation" in out["validation"]


def test_live_summary_incremental_llm_replaces_superseded_without_duplication() -> None:
    transcript = {
        "audio": {"audio_id": "live_1"},
        "segments": [
            {"seg_id": "seg_0001", "start": 0.0, "end": 3.0, "speaker": None, "text": "原定周五发布版本"},
            {"seg_id": "seg_0002", "start": 3.0, "end": 6.0, "speaker": None, "text": "最新决定改到下周一发布版本"},
        ],
    }
    previous_payload = {
        "decisions": [{"text": "周五发布版本", "source_ids": ["seg_0001"]}],
        "action_items": [],
        "open_questions": [{"text": "发布日期是否调整", "source_ids": ["seg_0001"]}],
        "coverage": {"segment_count": 1, "last_seg_id": "seg_0001"},
    }
    # LLM outputs updated complete minutes (reworded decision & resolved open_question)
    llm_response = {
        "decisions": [{"text": "下周一发布版本", "source_ids": ["seg_0001", "seg_0002"]}],
        "action_items": [],
        "open_questions": [],
    }
    cfg = {"mode": "api", "base_url": "https://api.example.com", "api_key": "k", "model": "m"}
    with patch("live_summary.call_api", return_value=llm_response):
        out = live_summary.run_incremental_summary(
            transcript, previous_payload, mode="api", full=False, config=cfg
        )

    assert out is not None
    # Old superseded wording MUST NOT be re-added!
    assert len(out["decisions"]) == 1
    assert out["decisions"][0]["text"] == "下周一发布版本"
    assert out["decisions"][0]["source_ids"] == ["seg_0001", "seg_0002"]
    assert out["open_questions"] == []


def test_live_summary_does_not_mask_invalid_llm_owner_and_handles_rule_prompt_version() -> None:
    transcript = {
        "audio": {"audio_id": "live_2"},
        "segments": [
            {"seg_id": "seg_0001", "start": 0.0, "end": 3.0, "speaker": None, "text": "我来负责周五提交报告"},
        ],
    }
    llm_response = {
        "decisions": [],
        "action_items": [
            {"task": "提交报告", "owner": "张三", "due": "周五", "source_ids": ["seg_0001"]},
            {"task": "合规待办", "owner": "待确认", "due": "周五", "source_ids": ["seg_0001"]},
        ],
        "open_questions": [],
    }
    cfg = {"mode": "api", "base_url": "https://api.example.com", "api_key": "k", "model": "m"}
    with patch("live_summary.call_api", return_value=llm_response):
        out = live_summary.run_incremental_summary(transcript, None, mode="api", config=cfg)

    assert out is not None
    assert len(out["action_items"]) == 1
    assert out["action_items"][0]["task"] == "合规待办"
    assert any(r["reason"] == "invalid_owner:张三" for r in out["validation"]["rejected"])

    # Rule mode must set prompt_version to None
    rule_out = live_summary.run_incremental_summary(transcript, None, mode="rule")
    assert rule_out is not None
    assert rule_out["generator"]["mode"] == "rule"
    assert rule_out["generator"]["prompt_version"] is None


def test_live_summary_partial_fallback_across_batches() -> None:
    transcript = {
        "audio": {"audio_id": "live_3"},
        "segments": [
            {"seg_id": "seg_0001", "start": 0.0, "end": 2.0, "speaker": None, "text": "决定采用新架构"},
            {"seg_id": "seg_0002", "start": 2.0, "end": 4.0, "speaker": None, "text": "我来负责明天完成联调"},
        ],
    }
    calls = {"n": 0}

    def flaky_api(config, user_content, timeout):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"decisions": [{"text": "采用新架构", "source_ids": ["seg_0001"]}],
                    "action_items": [], "open_questions": []}
        raise RuntimeError("transient timeout")

    cfg = {"mode": "api", "base_url": "https://api.example.com", "api_key": "k", "model": "m"}
    with patch("live_summary.call_api", side_effect=flaky_api):
        out = live_summary.run_incremental_summary(
            transcript, None, mode="api", config=cfg, max_new_segments=1
        )

    assert out is not None
    assert out["generator"]["mode"] == "api"
    assert out["generator"]["partial_fallback"] is True
    assert out["generator"]["fallback_batches"] == 1
    assert len(out["decisions"]) == 1
    assert len(out["action_items"]) == 1


def test_live_summary_incremental_empty_wipe_guard_vs_full_allowed() -> None:
    transcript = {
        "audio": {"audio_id": "live_empty_guard"},
        "segments": [
            {"seg_id": "seg_0001", "start": 0.0, "end": 2.0, "speaker": None, "text": "决定采用方案A"},
            {"seg_id": "seg_0002", "start": 2.0, "end": 4.0, "speaker": None, "text": "我来负责周五提交材料"},
        ],
    }
    previous_payload = {
        "decisions": [{"text": "采用方案A", "source_ids": ["seg_0001"]}],
        "action_items": [],
        "open_questions": [],
        "coverage": {"segment_count": 1, "last_seg_id": "seg_0001"},
    }
    empty_llm = {"decisions": [], "action_items": [], "open_questions": []}
    cfg = {"mode": "api", "base_url": "https://api.example.com", "api_key": "k", "model": "m"}

    # Incremental mode (full=False): empty response MUST NOT wipe existing merged items; triggers rule fallback
    with patch("live_summary.call_api", return_value=empty_llm):
        out_inc = live_summary.run_incremental_summary(
            transcript, previous_payload, mode="api", full=False, config=cfg
        )
    assert out_inc is not None
    assert out_inc["generator"]["mode"] == "rule"
    assert out_inc["generator"]["fallback_from"] == "api"
    assert len(out_inc["decisions"]) == 1
    assert out_inc["decisions"][0]["text"] == "采用方案A"
    assert len(out_inc["action_items"]) == 1

    # Full mode (full=True): empty arrays remain allowed
    with patch("live_summary.call_api", return_value=empty_llm):
        out_full = live_summary.run_incremental_summary(
            transcript, previous_payload, mode="api", full=True, config=cfg
        )
    assert out_full is not None
    assert out_full["generator"]["mode"] == "api"
    assert out_full["decisions"] == []
    assert out_full["action_items"] == []
    assert out_full["open_questions"] == []
