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
