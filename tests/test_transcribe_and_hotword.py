"""Tests for transcribe.py (CUDA DLLs, hallucination filter, seg_id), hotword_report.py, and build_report.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import build_report
import common
import hotword_report
import transcribe


def test_register_cuda_dlls_alias_and_availability() -> None:
    assert transcribe.register_torch_cuda_dlls is transcribe.register_cuda_dlls
    dirs = transcribe.register_cuda_dlls()
    if sys.platform == "win32":
        # Our venv has nvidia-cublas-cu12 + nvidia-cudnn-cu12 installed
        names = [str(d).lower() for d in dirs]
        assert any("cublas" in n for n in names)
        assert any("cudnn" in n for n in names)
        assert len(transcribe._CUDA_DLL_HANDLES) >= 1
        assert transcribe.cuda_available() is True
        assert transcribe.resolve_device("auto") == "cuda"
        assert transcribe.resolve_compute_type("auto", "cuda") == "float16"


def test_cuda_available_returns_false_when_dll_missing() -> None:
    if sys.platform != "win32":
        return
    with patch("transcribe._can_load_dll", return_value=False):
        assert transcribe.cuda_available() is False
        assert transcribe.resolve_device("auto") == "cpu"
        assert transcribe.resolve_compute_type("auto", "cpu") == "int8"


def test_resolve_compute_type_adapts_for_older_cuda_gpus() -> None:
    import ctranslate2

    with patch.object(ctranslate2, "get_supported_compute_types", return_value={"int8_float32", "float32"}):
        assert transcribe.resolve_compute_type("auto", "cuda") == "int8_float32"
    with patch.object(ctranslate2, "get_supported_compute_types", return_value={"float32"}):
        assert transcribe.resolve_compute_type("auto", "cuda") == "float32"
    with patch.object(ctranslate2, "get_supported_compute_types", return_value={"float16", "float32"}):
        assert transcribe.resolve_compute_type("auto", "cuda") == "float16"
    assert transcribe.resolve_compute_type("int8_float16", "cuda") == "int8_float16"


def test_hallucination_filter_strong_vs_weak_and_everyday_speech() -> None:
    # Strong subtitle / outro junk always dropped
    assert transcribe.is_hallucination("中文字幕由字幕组提供") is True
    assert transcribe.is_hallucination("请访问 amara.org") is True
    assert transcribe.is_hallucination("感谢观看！") is True
    assert transcribe.is_hallucination("零零零零零零零零零") is True

    # Everyday meeting speech mentioning weak keywords MUST NOT be dropped
    assert transcribe.is_hallucination("我们下季度改成订阅制收费方案", avg_logprob=-0.25, no_speech_prob=0.1) is False
    assert transcribe.is_hallucination("请把邮件转发给测试组", avg_logprob=-0.2, no_speech_prob=0.1) is False
    assert transcribe.is_hallucination("客户给这个方案点赞很多", avg_logprob=-0.2, no_speech_prob=0.05) is False

    # Short exact weak outro phrases ARE dropped
    assert transcribe.is_hallucination("请订阅") is True
    assert transcribe.is_hallucination("点赞转发") is True

    # Short weak pattern with low confidence IS dropped
    assert transcribe.is_hallucination("记得订阅哦", avg_logprob=-0.95) is True
    assert transcribe.is_hallucination("记得订阅哦", no_speech_prob=0.75) is True
    # Same short phrase with confident speech is preserved
    assert transcribe.is_hallucination("开通订阅吧", avg_logprob=-0.2, no_speech_prob=0.1) is False


def test_transcribe_seg_id_continuity_when_skipping_hallucinations(tmp_path: Path, monkeypatch) -> None:
    audio_path = tmp_path / "dummy.wav"
    audio_path.write_bytes(b"RIFF" + b"\x00" * 40)
    out_path = tmp_path / "transcript.json"

    class FakeSeg:
        def __init__(self, start: float, end: float, text: str, avg_logprob: float = -0.2) -> None:
            self.start = start
            self.end = end
            self.text = text
            self.avg_logprob = avg_logprob
            self.no_speech_prob = 0.05
            self.compression_ratio = 1.1

    class FakeInfo:
        duration = 10.0

    class FakeWhisperModel:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def transcribe(self, *args, **kwargs):
            return [
                FakeSeg(0.0, 2.0, "第一句正常发言"),
                FakeSeg(2.0, 3.5, "谢谢观看"),
                FakeSeg(3.5, 5.0, "中文字幕由字幕组制作"),
                FakeSeg(5.0, 7.5, "我们讨论订阅制收费方案"),
            ], FakeInfo()

    monkeypatch.setattr(sys, "argv", [
        "transcribe.py", "--audio", str(audio_path), "--device", "cpu", "--output", str(out_path)
    ])
    with patch("faster_whisper.WhisperModel", FakeWhisperModel):
        rc = transcribe.main()

    assert rc == 0
    data = common.load_json(out_path)
    seg_ids = [s["seg_id"] for s in data["segments"]]
    texts = [s["text"] for s in data["segments"]]
    assert seg_ids == ["seg_001", "seg_002"]
    assert texts == ["第一句正常发言", "我们讨论订阅制收费方案"]


def test_hotword_report_near_branch_and_false_hits() -> None:
    reference = [
        {"start": 0.0, "end": 3.0, "text": "今天召开产品研讨会"},
        {"start": 3.0, "end": 6.0, "text": "各种人群都可以选择"},
        {"start": 6.0, "end": 9.0, "text": "明天上午十点开会"},
    ]
    # Hypothesis B mistakenly injects "研讨会" into the normal segment and "目标人群" into the near segment
    hyp_a = [
        {"start": 0.0, "end": 3.0, "text": "今天召开产品研讨"},
        {"start": 3.0, "end": 6.0, "text": "各种人群都可以选择"},
        {"start": 6.0, "end": 9.0, "text": "明天上午十点开会"},
    ]
    hyp_b = [
        {"start": 0.0, "end": 3.0, "text": "今天召开产品研讨会"},
        {"start": 3.0, "end": 6.0, "text": "各种目标人群都可以选择"},
        {"start": 6.0, "end": 9.0, "text": "明天上午十点研讨会"},
    ]
    terms = ["研讨会", "目标人群"]
    near_terms = ["人群"]
    confusions = {"研讨会": ["研讨"]}

    side_a = hotword_report.evaluate_side(reference, hyp_a, terms, confusions, near_terms)
    side_b = hotword_report.evaluate_side(reference, hyp_b, terms, confusions, near_terms)

    assert side_a["classes"]["target"]["segments"] == 1
    assert side_a["classes"]["near"]["segments"] == 1
    assert side_a["classes"]["normal"]["segments"] == 1
    assert side_a["false_hits"]["total"] == 0

    assert side_b["classes"]["target"]["cer"] == 0.0
    assert side_b["classes"]["near"]["cer"] > side_a["classes"]["near"]["cer"]
    assert side_b["false_hits"]["total"] == 2
    assert side_b["false_hits"]["by_term"]["目标人群"] == 1
    assert side_b["false_hits"]["by_term"]["研讨会"] == 1


def test_hotwords_config_populates_all_three_classes_on_ref_data() -> None:
    root = Path(__file__).resolve().parent.parent
    cfg = common.load_json(root / "config" / "hotwords.json")
    for audio_id in ("meeting_01", "meeting_02"):
        entry = cfg[audio_id]
        ref = hotword_report.load_segments(root / "data" / "ref" / f"{audio_id}.json")
        res = hotword_report.evaluate_side(
            ref, ref, entry["terms"], entry["confusions"], entry.get("near_terms")
        )
        assert res["classes"]["target"]["segments"] >= 1
        assert res["classes"]["near"]["segments"] >= 1
        assert res["classes"]["normal"]["segments"] >= 1


def test_build_report_excludes_live_and_generates_dynamic_markdown(tmp_path: Path) -> None:
    # Create fake live dir (should be excluded)
    live_dir = tmp_path / "live"
    live_dir.mkdir()
    (live_dir / "evaluation.json").write_text("{}", encoding="utf-8")
    (live_dir / "transcript.json").write_text("{}", encoding="utf-8")

    # Create one offline experiment dir with UTF-8 BOM
    exp = tmp_path / "sample_01"
    exp.mkdir()
    ev = {
        "audio_id": "sample_01",
        "asr": {"cer": 0.1234, "substitutions": 5, "deletions": 2, "insertions": 1,
                "reference_chars": 65, "hypothesis_chars": 64, "rtf": 0.08},
        "speaker": {"available": True, "accuracy": 0.9, "duration_weighted_accuracy": 0.92,
                    "der": 0.08, "reference_turns": 10, "correct_turns": 9},
    }
    tr = {
        "config": {"model": "tiny", "device": "cuda", "compute_type": "float16",
                   "language": "zh", "vad_filter": True, "min_silence_duration_ms": 500},
        "timing": {"processing_seconds": 1.23, "rtf": 0.08},
    }
    hot = {
        "a": {"overall": {"cer": 0.1234}, "segments": {"target": [], "near": [], "normal": []}},
        "b": {"overall": {"cer": 0.1000}, "segments": {"target": [], "near": [], "normal": []}},
        "comparison": {
            "target_cer": {"a": 0.2, "b": 0.05},
            "near_cer": {"a": 0.1, "b": 0.12},
            "normal_cer": {"a": 0.08, "b": 0.09},
            "false_hits": {"a": 0, "b": 1},
        },
    }
    (exp / "evaluation.json").write_bytes(b"\xef\xbb\xbf" + json.dumps(ev).encode("utf-8"))
    (exp / "transcript.json").write_bytes(b"\xef\xbb\xbf" + json.dumps(tr).encode("utf-8"))
    (exp / "hotword_report.json").write_text(json.dumps(hot), encoding="utf-8")

    rows = build_report.collect(tmp_path)
    assert len(rows) == 1
    assert rows[0]["audio_id"] == "sample_01"
    assert rows[0]["near_a"] == 0.1
    assert rows[0]["near_b"] == 0.12
    assert rows[0]["der"] == 0.08

    md = build_report.markdown(rows, gpu_name="Test GPU 9000")
    assert "RTX 4060 Laptop" not in md
    assert "28.48%" not in md
    assert "seg_007" not in md
    assert "Test GPU 9000" in md
    assert "近音词段 A/B" in md
    assert "12.34%" in md
    assert "8.00%" in md
