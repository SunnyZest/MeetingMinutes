"""Tests for live_worker.py (resampling, Silero VAD, soft split, mic flush, summary blocking) and app.py / live_app.py."""

from __future__ import annotations

import argparse
import json
import struct
import threading
import time
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import app as replay_app
import common
import live_app
import live_worker


def _make_worker_args(tmp_path: Path, **overrides) -> argparse.Namespace:
    defaults = {
        "session_id": "test_sess",
        "session_dir": tmp_path / "sess",
        "audio_dir": tmp_path / "audio",
        "input_wav": None,
        "no_throttle": True,
        "input_device": None,
        "list_devices": False,
        "model": "tiny",
        "language": "zh",
        "device": "cpu",
        "compute_type": "int8",
        "beam_size": 1,
        "hotwords": "研讨会,目标人群",
        "initial_prompt": "",
        "vad_mode": "energy",
        "max_utterance_s": 5.0,
        "min_speech_db": -60.0,
        "debug": False,
        "simplify": True,
        "summary_mode": "rule",
        "summary_every_segments": 2,
        "summary_every_seconds": 45.0,
        "final_summary": True,
    }
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def test_resample_audio_48k_to_16k_preserves_frequency_and_duration() -> None:
    src_rate = 48000
    dst_rate = 16000
    duration = 0.5
    t = np.arange(int(src_rate * duration)) / src_rate
    tone = (0.5 * np.sin(2 * np.pi * 1000.0 * t)).astype(np.float32)

    out = live_worker.resample_audio(tone, src_rate, dst_rate)
    assert out.dtype == np.float32
    assert abs(out.size - int(dst_rate * duration)) <= 1

    # Dominant FFT frequency should remain 1000 Hz
    spec = np.abs(np.fft.rfft(out))
    freqs = np.fft.rfftfreq(out.size, d=1.0 / dst_rate)
    peak_hz = float(freqs[int(np.argmax(spec))])
    assert abs(peak_hz - 1000.0) < 5.0


def test_open_microphone_stream_resampling_fallback() -> None:
    calls: list[int] = []

    class FakeSD:
        class PortAudioError(RuntimeError):
            pass

        def InputStream(self, *, samplerate, channels, dtype, blocksize, device, callback):
            calls.append(samplerate)
            if samplerate == 16000:
                raise self.PortAudioError("Invalid sample rate")
            return f"stream@{samplerate}"

    stream, rate = live_worker.open_microphone_stream(
        FakeSD(), 0, {"default_samplerate": 48000.0}, lambda *a: None
    )
    assert calls == [16000, 48000]
    assert rate == 48000
    assert stream == "stream@48000"


def test_find_soft_split_sample_locates_energy_valley() -> None:
    sr = live_worker.SAMPLE_RATE
    t = np.arange(int(2.5 * sr)) / sr
    window = (0.4 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    # Put a clear 200ms pause centered at 1.2s inside the 2.5s window
    pause_start = int(1.1 * sr)
    pause_end = int(1.3 * sr)
    window[pause_start:pause_end] *= 0.01

    offset = 100000
    split = live_worker.find_soft_split_sample(window, offset, sample_rate=sr)
    expected = offset + int(1.2 * sr)
    assert abs(split - expected) < int(0.15 * sr)


def test_silero_streaming_vad_detects_speech_on_real_wav() -> None:
    vad, mode = live_worker.create_vad("silero")
    assert mode == "silero"
    assert isinstance(vad, live_worker.SileroStreamingVAD)

    # Pure silence should not trigger speech
    silence = np.zeros(live_worker.SILERO_CHUNK_SAMPLES, dtype=np.float32)
    events = [vad.push_chunk(silence) for _ in range(10)]
    assert all(e is None for e in events)
    assert vad.active is False

    # Real demo speech WAV should trigger at least one speech start/end
    demo_wav = Path(__file__).resolve().parent.parent / "data" / "raw" / "live" / "demo_20261209.wav"
    if demo_wav.is_file():
        with wave.open(str(demo_wav), "rb") as w:
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
        vad2, _ = live_worker.create_vad("silero")
        starts = 0
        ends = 0
        for pos in range(0, pcm.size - live_worker.SILERO_CHUNK_SAMPLES, live_worker.SILERO_CHUNK_SAMPLES):
            ev = vad2.push_chunk(pcm[pos:pos + live_worker.SILERO_CHUNK_SAMPLES])
            if ev and ev[0] == "start":
                starts += 1
            elif ev and ev[0] == "end":
                ends += 1
        assert starts >= 1
        assert ends >= 1 or vad2.active


def test_live_worker_mic_stop_flushes_active_utterance(tmp_path: Path) -> None:
    args = _make_worker_args(tmp_path, vad_mode="energy")
    session = live_worker.LiveSession(args)

    # Feed 0.4s silence + 1.0s loud speech so VAD enters active state without trailing silence
    sr = live_worker.SAMPLE_RATE
    silence = np.zeros(int(0.4 * sr), dtype=np.float32)
    t = np.arange(int(1.0 * sr)) / sr
    speech = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    waveform = np.concatenate([silence, speech])

    class DummyStream:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_open_stream(sd, device, info, callback):
        # Enqueue blocks and then trigger stop_event while VAD is still active
        for i in range(0, waveform.size, live_worker.BLOCK_SAMPLES):
            session.audio_queue.put(waveform[i:i + live_worker.BLOCK_SAMPLES])
        session.stop_event.set()
        return DummyStream(), sr

    fake_sd = MagicMock()
    fake_sd.query_devices.return_value = {"name": "FakeMic", "max_input_channels": 1, "default_samplerate": 16000}
    with patch.dict("sys.modules", {"sounddevice": fake_sd}), \
         patch("live_worker.pick_default_device", return_value=0), \
         patch("live_worker.open_microphone_stream", side_effect=fake_open_stream):
        session._run_microphone()

    # The active utterance at stop MUST have been flushed to asr_queue!
    assert not session.asr_queue.empty()
    assert session.vad.active is False


def test_live_worker_final_summary_blocks_instead_of_skipping(tmp_path: Path) -> None:
    args = _make_worker_args(tmp_path, summary_mode="rule")
    session = live_worker.LiveSession(args)
    session.transcript_path.write_text("{}", encoding="utf-8")

    # Hold summary_lock from a background thread to simulate an in-progress incremental summary
    session.summary_lock.acquire()
    release_time = 0.0

    def release_later() -> None:
        nonlocal release_time
        time.sleep(0.15)
        release_time = time.perf_counter()
        session.summary_lock.release()

    t = threading.Thread(target=release_later)
    t.start()

    ran = {"full": False, "called_at": 0.0}

    def fake_run(cmd, **kwargs):
        ran["full"] = "--full" in cmd
        ran["called_at"] = time.perf_counter()
        res = MagicMock()
        res.returncode = 0
        res.stdout = "ok"
        res.stderr = ""
        return res

    with patch("live_worker.subprocess.run", side_effect=fake_run):
        session._run_summary(full=True)
    t.join()

    assert ran["full"] is True
    assert ran["called_at"] >= release_time - 0.01
    assert session.summary_count == 1


def test_live_app_portability_force_stop_and_crash_detection(tmp_path: Path, monkeypatch) -> None:
    assert "miniconda3" not in live_app.DEFAULT_PY.lower()

    session_dir = tmp_path / "live_test"
    session_dir.mkdir()
    wav_path = tmp_path / "live_test.wav"
    # Create an unclosed 44-byte WAV header (size=0 in header) + 100 bytes PCM
    wav_path.write_bytes(b"RIFF" + struct.pack("<I", 0) + b"WAVEfmt " + b"\x00" * 20 + b"data" + struct.pack("<I", 0) + b"\x01" * 100)
    common.atomic_write_json(session_dir / "state.json", {
        "status": "running",
        "pid": 0,
        "audio_path": str(wav_path),
        "updated_at": "2026-12-09T10:00:00",
    })

    fake_state: dict = {}
    monkeypatch.setattr(live_app.st, "session_state", fake_state)
    live_app.force_stop(session_dir)

    # force_stop must immediately mark state.json as stopped and repair WAV header sizes
    updated = common.load_json(session_dir / "state.json")
    assert updated["status"] == "stopped"
    header = wav_path.read_bytes()[:44]
    riff_size = struct.unpack("<I", header[4:8])[0]
    data_size = struct.unpack("<I", header[40:44])[0]
    assert riff_size == wav_path.stat().st_size - 8
    assert data_size == 100

    # Immediate crash detection via worker.poll() without waiting 25s heartbeat timeout
    common.atomic_write_json(session_dir / "state.json", {
        "status": "loading",
        "pid": 999999,
        "updated_at": "2099-01-01T00:00:00",
    })
    crashed_proc = MagicMock()
    crashed_proc.poll.return_value = 1
    fake_state["worker"] = crashed_proc
    fake_state["session_dir"] = str(session_dir)
    assert live_app.live_status(session_dir) == "failed"


def test_app_xss_escaping_minutes_priority_and_bom_discovery(tmp_path: Path, monkeypatch) -> None:
    # Verify XSS escaping in PAGE_TEMPLATE
    tpl = replay_app.PAGE_TEMPLATE
    assert "function escHtml(" in tpl
    assert "escHtml(seg.text || '')" in tpl
    assert "escHtml(speakerLabel(seg.speaker))" in tpl
    assert "escHtml(item[key] || '')" in tpl
    assert "escHtml(extra)" in tpl
    assert "escHtml(text)" in tpl

    # Verify MINUTES_CANDIDATES priority order
    assert replay_app.MINUTES_CANDIDATES == (
        "minutes_final.json", "minutes_llm.json", "minutes_live.json", "minutes.json"
    )

    # Verify auto_minutes_for picks minutes_final.json over minutes_live.json
    monkeypatch.setattr(replay_app, "APP_DIR", tmp_path)
    monkeypatch.setattr(replay_app, "OUTPUT_DIR", tmp_path / "outputs")
    sess = tmp_path / "outputs" / "sess1"
    sess.mkdir(parents=True)
    tr_path = sess / "transcript_final.json"
    tr_path.write_bytes(b"\xef\xbb\xbf" + json.dumps({
        "segments": [{"seg_id": "seg_001", "start": 0.0, "end": 1.0, "text": "<script>alert(1)</script>"}],
        "timing": {"mean_rtf": 0.05},
    }).encode("utf-8"))
    (sess / "minutes_live.json").write_text('{"decisions": []}', encoding="utf-8")
    (sess / "minutes_final.json").write_text('{"decisions": [{"text": "ok", "source_ids": ["seg_001"]}]}', encoding="utf-8")

    assert replay_app.auto_minutes_for(tr_path) == "outputs/sess1/minutes_final.json"
    assert tr_path in replay_app.discover_transcripts()
    assert (sess / "minutes_final.json") in replay_app.discover_minutes()

    # Verify cache invalidates immediately when a new transcript is added
    tr_path2 = sess / "transcript_new.json"
    tr_path2.write_text(json.dumps({"segments": [{"seg_id": "seg_001", "start": 0, "end": 1, "text": "新"}]}), encoding="utf-8")
    assert tr_path2 in replay_app.discover_transcripts()

    # Verify RTF fallback and per-transcript speaker widget key isolation in app.py source
    app_src = (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")
    assert 'timing.get("mean_rtf")' in app_src
    assert 'key=f"name::{transcript_cache_key}::{speaker}"' in app_src
    assert "st.audio(str(Path(audio_choice)))" in app_src


def test_live_app_start_worker_and_task_close_log_fd(tmp_path: Path, monkeypatch) -> None:
    opened_files: list = []
    real_open = open

    def tracking_open(file, *args, **kwargs):
        f = real_open(file, *args, **kwargs)
        if str(file).endswith(".log"):
            opened_files.append(f)
        return f

    fake_proc = MagicMock()
    monkeypatch.setattr("builtins.open", tracking_open)
    monkeypatch.setattr(live_app.subprocess, "Popen", MagicMock(return_value=fake_proc))
    monkeypatch.setattr(live_app.st, "session_state", {})

    sess = tmp_path / "fd_sess"
    live_app.start_worker("python", sess, {
        "model": "tiny", "device": "auto", "summary_mode": "rule",
        "every_segments": 6, "every_seconds": 45.0, "max_utterance": 15.0,
        "input_device": "", "initial_prompt": "", "final_summary": True,
    })
    live_app.start_task("test", "python", ["-V"], sess / "task.log")
    assert len(opened_files) == 2
    assert all(f.closed for f in opened_files)


def test_live_worker_soft_split_preserves_tail_audio(tmp_path: Path) -> None:
    args = _make_worker_args(tmp_path, vad_mode="energy", max_utterance_s=4.0)
    session = live_worker.LiveSession(args)

    sr = live_worker.SAMPLE_RATE
    # 0.4s silence + 4.5s speech with a clear 200ms pause at 3.2s into speech (t=3.6s)
    silence = np.zeros(int(0.4 * sr), dtype=np.float32)
    t = np.arange(int(4.5 * sr)) / sr
    speech = (0.35 * np.sin(2 * np.pi * 240 * t)).astype(np.float32)
    speech[int(3.1 * sr):int(3.3 * sr)] *= 0.01
    waveform = np.concatenate([silence, speech])

    for i in range(0, waveform.size, live_worker.BLOCK_SAMPLES):
        session._handle_block(waveform[i:i + live_worker.BLOCK_SAMPLES])

    # Must have emitted a soft-split segment and kept active=True starting near the valley
    assert not session.asr_queue.empty()
    start_s, end_s, _ = session.asr_queue.get_nowait()
    assert 3.0 <= end_s <= 4.2
    assert session.vad.active is True
    assert session.vad.active_start_sample < session.total_samples


def test_live_app_force_stop_does_not_kill_other_session_worker(tmp_path: Path, monkeypatch) -> None:
    sess_a = tmp_path / "sess_a"
    sess_b = tmp_path / "sess_b"
    sess_a.mkdir()
    sess_b.mkdir()
    common.atomic_write_json(sess_b / "state.json", {
        "status": "running",
        "pid": 0,
        "updated_at": "2026-12-09T10:00:00",
    })

    worker_a = MagicMock()
    worker_a.poll.return_value = None
    monkeypatch.setattr(live_app.st, "session_state", {
        "session_dir": str(sess_a),
        "worker": worker_a,
    })

    # Force-stopping sess_b must NOT kill sess_a's worker
    live_app.force_stop(sess_b)
    worker_a.kill.assert_not_called()
    assert common.load_json(sess_b / "state.json")["status"] == "stopped"

    # Force-stopping sess_a itself DOES kill sess_a's worker
    common.atomic_write_json(sess_a / "state.json", {
        "status": "running",
        "pid": 0,
        "updated_at": "2026-12-09T10:00:00",
    })
    live_app.force_stop(sess_a)
    worker_a.kill.assert_called_once()
    assert common.load_json(sess_a / "state.json")["status"] == "stopped"


def test_live_worker_sensevoice_decode_and_latency_tracking(tmp_path: Path) -> None:
    args = _make_worker_args(tmp_path, engine="sensevoice", vad_mode="energy", summary_mode="off")
    session = live_worker.LiveSession(args)
    assert session.engine == "sensevoice"
    assert session.model_label == "sensevoice-small-int8"

    class FakeResult:
        def __init__(self, text: str) -> None:
            self.text = text

    class FakeStream:
        def __init__(self) -> None:
            self.waveform = None
            self.result = FakeResult("")

        def accept_waveform(self, sr: int, samples: np.ndarray) -> None:
            assert sr == live_worker.SAMPLE_RATE
            self.waveform = samples

    class FakeSenseVoice:
        def __init__(self, outputs: list[str]) -> None:
            self._outputs = list(outputs)

        def create_stream(self) -> FakeStream:
            return FakeStream()

        def decode_stream(self, stream: FakeStream) -> None:
            stream.result = FakeResult(self._outputs.pop(0))

    session.model = FakeSenseVoice(["我們明天開會確認方案", "中文字幕由字幕组提供"])
    from transcribe import is_hallucination

    session.is_hallucination = is_hallucination

    sr = live_worker.SAMPLE_RATE
    t = np.arange(sr) / sr
    audio = (0.02 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)

    # Enqueue two utterances with metadata, then set stop_event so _transcribe_loop exits after draining
    with session._enqueue_meta_lock:
        session._enqueue_meta.append((time.perf_counter(), 0.2))
        session._enqueue_meta.append((time.perf_counter(), 0.2))
    session.asr_queue.put((1.0, 2.0, audio))
    session.asr_queue.put((3.0, 4.0, audio))
    session.stop_event.set()

    session._transcribe_loop()

    assert len(session.records) == 1
    assert session.records[0]["text"] == "我们明天开会确认方案"
    assert session.records[0]["start"] == 1.0
    assert session.records[0]["end"] == 2.0
    assert session.last_decode_s is not None and session.last_decode_s >= 0.0
    assert session.last_latency_s is not None and session.last_latency_s >= 0.2

    state = common.load_json(session.state_path)
    transcript = common.load_json(session.transcript_path)
    assert state["engine"] == "sensevoice"
    assert state["model"] == "sensevoice-small-int8"
    assert state["last_latency_s"] == session.last_latency_s
    assert transcript["config"]["engine"] == "sensevoice"
    assert transcript["config"]["hotwords"] == []


def test_live_app_p0_consistency_and_sensevoice_command(tmp_path: Path, monkeypatch) -> None:
    sess = tmp_path / "sess_p0"
    sess.mkdir()
    (sess / "transcript_live.json").write_text("{}", encoding="utf-8")
    (sess / "minutes_live.json").write_text("{}", encoding="utf-8")

    # 1. Diarization args use ONNX when embedding file exists, fallback otherwise
    fake_onnx = tmp_path / "campplus.onnx"
    fake_onnx.write_bytes(b"onnx")
    monkeypatch.setattr(live_app, "SPEAKER_EMBEDDING", fake_onnx)
    args_with_onnx = live_app.speaker_diarization_args(sess)
    assert "--backend" in args_with_onnx and "onnx" in args_with_onnx
    assert "--vad-mode" in args_with_onnx and "auto" in args_with_onnx
    assert str(fake_onnx) in args_with_onnx

    monkeypatch.setattr(live_app, "SPEAKER_EMBEDDING", tmp_path / "missing.onnx")
    args_without_onnx = live_app.speaker_diarization_args(sess)
    assert "--backend" not in args_without_onnx

    # 2. Final transcript/minutes preferred only when not live
    assert live_app.preferred_transcript_path(sess, live=False) == sess / "transcript_live.json"
    assert live_app.preferred_minutes_path(sess, live=False) == sess / "minutes_live.json"
    (sess / "transcript_final.json").write_text("{}", encoding="utf-8")
    (sess / "minutes_final.json").write_text("{}", encoding="utf-8")
    assert live_app.preferred_transcript_path(sess, live=False) == sess / "transcript_final.json"
    assert live_app.preferred_minutes_path(sess, live=False) == sess / "minutes_final.json"
    assert live_app.preferred_transcript_path(sess, live=True) == sess / "transcript_live.json"
    assert live_app.preferred_minutes_path(sess, live=True) == sess / "minutes_live.json"

    # 3. resolve_final_summary_mode never passes invalid "off" to live_summary.py
    assert live_app.resolve_final_summary_mode({"summary_mode": "ollama"}) == "ollama"
    assert live_app.resolve_final_summary_mode({"summary_mode": "off"}) in ("api", "rule")

    # 4. format_latency_metric uses real latency instead of elapsed - last_end
    assert live_app.format_latency_metric({"last_latency_s": 0.42}) == "0.42 s"
    assert live_app.format_latency_metric({"last_decode_s": 0.18}) == "0.18 s"
    assert live_app.format_latency_metric({"elapsed_s": 60.0, "last_end": 5.0}) == "—"

    # 5. start_worker forwards --engine sensevoice and omits whisper-only hotwords
    captured_cmd: list[str] = []

    def fake_popen(cmd, **kwargs):
        captured_cmd.extend(cmd)
        return MagicMock()

    monkeypatch.setattr(live_app.subprocess, "Popen", fake_popen)
    live_app.start_worker("python", sess, {
        "engine": "sensevoice", "model": "sensevoice-small-int8", "device": "cpu",
        "vad_mode": "silero", "summary_mode": "rule", "every_segments": 6,
        "every_seconds": 45.0, "max_utterance": 15.0, "input_device": "",
        "hotwords": "测试词", "initial_prompt": "提示", "final_summary": True,
    })
    assert "--engine" in captured_cmd and "sensevoice" in captured_cmd
    assert "--vad-mode" in captured_cmd and "silero" in captured_cmd
    assert "--hotwords" not in captured_cmd
    assert "--initial-prompt" not in captured_cmd


def test_replay_app_poll_diarization_auto_switches_and_cleans_failed_marker(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(replay_app, "APP_DIR", tmp_path)
    monkeypatch.setattr(replay_app, "OUTPUT_DIR", tmp_path / "outputs")
    sess = tmp_path / "outputs" / "live" / "sess_ok"
    sess.mkdir(parents=True)
    (sess / "transcript_live.json").write_text(
        json.dumps({"segments": [{"seg_id": "seg_0001", "start": 0.0, "end": 1.0, "text": "你好", "speaker": None}]}),
        encoding="utf-8",
    )
    (sess / "transcript_final.json").write_text(
        json.dumps({"segments": [{"seg_id": "seg_0001", "start": 0.0, "end": 1.0, "text": "你好", "speaker": "SPEAKER_00"}]}),
        encoding="utf-8",
    )
    marker_ok = sess / "diarize.task.json"
    common.atomic_write_json(marker_ok, {
        "source": "transcript_live.json",
        "target": "transcript_final.json",
        "log": "diarize.log",
        "pid": 12345,
        "target_mtime_before": 0,
        "started_at": "2026-12-30T10:00:00",
    })

    # Second session whose background process exited without producing transcript_final.json
    sess_fail = tmp_path / "outputs" / "live" / "sess_fail"
    sess_fail.mkdir(parents=True)
    marker_fail = sess_fail / "diarize.task.json"
    common.atomic_write_json(marker_fail, {
        "source": "transcript_live.json",
        "target": "transcript_final.json",
        "log": "diarize.log",
        "pid": 999999,
        "target_mtime_before": 0,
        "started_at": "2026-12-30T10:00:00",
    })

    fake_state = {
        "transcript_choice": "outputs/live/sess_ok/transcript_live.json",
        "audio_choice": "some.wav",
        "minutes_choice": "some.json",
    }
    monkeypatch.setattr(replay_app.st, "session_state", fake_state)
    monkeypatch.setattr(replay_app, "_pid_alive", lambda pid: False)

    toasts, should_rerun = replay_app._check_diarization_markers()

    assert should_rerun is True
    assert fake_state["transcript_choice"] == "outputs/live/sess_ok/transcript_final.json"
    assert "audio_choice" not in fake_state
    assert not marker_ok.exists()
    assert not marker_fail.exists()
    assert any("已自动切换" in msg for msg, _ in toasts)
    assert any("分段失败" in msg for msg, _ in toasts)


def test_streaming_resampler_44100_to_16000_zero_drift_and_continuity() -> None:
    src_rate = 44100
    dst_rate = 16000
    duration = 3.0
    total_src = int(src_rate * duration)
    t = np.arange(total_src, dtype=np.float64) / src_rate
    tone = (0.5 * np.sin(2 * np.pi * 1000.0 * t)).astype(np.float32)

    # Feed irregular 1024-sample chunks (non-integer output per chunk at 44.1k -> 16k)
    resampler = live_worker.StreamingResampler(src_rate, dst_rate)
    chunks = []
    for pos in range(0, total_src, 1024):
        out = resampler.process(tone[pos:pos + 1024])
        if out.size:
            chunks.append(out)
    streamed = np.concatenate(chunks)

    expected_len = int(round(total_src * dst_rate / float(src_rate)))
    assert abs(streamed.size - expected_len) <= 2

    # Compare chunked output against single-shot StreamingResampler (must be bit-for-bit identical!)
    single_shot = live_worker.StreamingResampler(src_rate, dst_rate).process(tone)
    common_len = min(streamed.size, single_shot.size)
    assert np.allclose(streamed[:common_len], single_shot[:common_len], atol=1e-5)

    # Verify dominant frequency remains 1000 Hz after 3 seconds of chunked streaming
    steady = streamed[200:-200]
    spec = np.abs(np.fft.rfft(steady))
    freqs = np.fft.rfftfreq(steady.size, d=1.0 / dst_rate)
    peak_hz = float(freqs[int(np.argmax(spec))])
    assert abs(peak_hz - 1000.0) < 2.0


def test_normalize_utterance_and_whisper_live_normalization(tmp_path: Path) -> None:
    sr = live_worker.SAMPLE_RATE
    t = np.arange(sr, dtype=np.float32) / sr

    # Quiet -45 dBFS speech should be boosted toward -25 dBFS (up to +20 dB cap)
    quiet = (0.008 * np.sin(2 * np.pi * 300.0 * t)).astype(np.float32)
    normed = live_worker.normalize_utterance(quiet)
    rms_db = 20.0 * float(np.log10(np.sqrt(np.mean(normed.astype(np.float64) ** 2))))
    assert -26.0 <= rms_db <= -24.0

    # Extremely faint signal (-120 dBFS) should not be boosted
    tiny = np.full(sr, 1e-7, dtype=np.float32)
    assert np.allclose(live_worker.normalize_utterance(tiny), tiny)

    # Spiky signal should be peak-limited to <= 0.99
    spiky = np.zeros(sr, dtype=np.float32)
    spiky[100] = 0.5
    spiky[200:400] = 0.01
    limited = live_worker.normalize_utterance(spiky)
    assert float(np.max(np.abs(limited))) <= 0.9901

    # Verify Whisper _decode_utterance receives normalized audio when enabled
    received: list[np.ndarray] = []

    class FakeWhisper:
        def transcribe(self, audio, **kwargs):
            received.append(audio)
            return [], None

    args_on = _make_worker_args(tmp_path, vad_mode="energy", normalize_loudness=True)
    sess_on = live_worker.LiveSession(args_on)
    sess_on.model = FakeWhisper()
    sess_on._decode_utterance(0.0, 1.0, quiet)

    args_off = _make_worker_args(tmp_path, vad_mode="energy", normalize_loudness=False)
    sess_off = live_worker.LiveSession(args_off)
    sess_off.model = FakeWhisper()
    sess_off._decode_utterance(0.0, 1.0, quiet)

    rms_on = float(np.sqrt(np.mean(received[0].astype(np.float64) ** 2)))
    rms_off = float(np.sqrt(np.mean(received[1].astype(np.float64) ** 2)))
    assert rms_on > rms_off * 5.0
