"""实时会议助手 · 直播台（Streamlit）。

启动（界面只依赖 streamlit，不需要 faster-whisper）：
    D:\\Python_\\python.exe -m streamlit run d:\\ayuyin\\MeetingMinutes\\home.py

设计要点：
    - 采集识别跑在独立进程 live_worker.py（yolov8 环境），本页只读 JSON。
    - 按钮全部放进 fragment，点击只刷新这一块，不整页重跑。
    - 停止录音只写 control.json 就返回，不等进程退出，避免界面卡十几秒。
    - 补说话人、重跑纪要走后台子进程，页面只轮询日志。
    - 心跳超过 25 秒没更新就认为进程已断，不再一直显示"录制中"。
"""

from __future__ import annotations

import html
import json
import os
import signal
import struct
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import streamlit as st

from common import atomic_write_json, load_json_safe
from workspace_ui import configure_page, empty_state, fmt_clock, page_heading, session_summary, workspace_brand

APP_DIR = Path(__file__).resolve().parent
LIVE_ROOT = APP_DIR / "outputs" / "live"
WORKER = APP_DIR / "live_worker.py"
DIARIZER = APP_DIR / "speaker_attribution.py"
SUMMARY = APP_DIR / "live_summary.py"

DEFAULT_PY = os.environ.get("LIVE_PY", sys.executable)

SPEAKER_TONES = ("s1", "s2", "s3", "s4", "s5", "s6")
HEARTBEAT_TIMEOUT_S = 25
LIVE_STATUSES = ("loading", "running")

STATUS_TEXT = {"loading": "启动中", "running": "录制中", "summarizing": "生成终稿",
               "stopped": "已结束", "failed": "启动失败", "stale": "已断开", "none": "无状态"}


def load_json(path: Path) -> dict | None:
    return load_json_safe(path, default=None)


def list_sessions() -> list[Path]:
    if not LIVE_ROOT.is_dir():
        return []
    found = [p for p in LIVE_ROOT.iterdir() if p.is_dir() and (p / "state.json").is_file()]
    return sorted(found, key=lambda p: p.name, reverse=True)


MODEL_ORDER = ("tiny", "base", "small", "medium", "large-v3")


def available_models() -> list[str]:
    """扫描 models/ 下已经下好的 faster-whisper 快照。"""
    root = APP_DIR / "models"
    found: list[str] = []
    if root.is_dir():
        for path in root.glob("models--Systran--faster-whisper-*"):
            name = path.name.replace("models--Systran--faster-whisper-", "")
            snapshots = path / "snapshots"
            if snapshots.is_dir() and any((s / "model.bin").is_file() for s in snapshots.iterdir()):
                found.append(name)
    found.sort(key=lambda n: MODEL_ORDER.index(n) if n in MODEL_ORDER else 99)
    return found


def _matches_active_session(session_dir: Path) -> bool:
    saved_dir = st.session_state.get("session_dir")
    if not saved_dir:
        return False
    try:
        return Path(saved_dir).resolve() == session_dir.resolve()
    except OSError:
        return False


def _active_worker_exit_code(session_dir: Path) -> int | None:
    """检查当前会话对应的子进程是否已经退出，避免崩溃后界面傻等 25 秒超时。"""
    worker = st.session_state.get("worker")
    if worker is None or not _matches_active_session(session_dir):
        return None
    return worker.poll()


def live_status(session_dir: Path) -> str:
    """返回 loading / running / stopped / failed / stale / none。"""
    state = load_json(session_dir / "state.json")
    if not state:
        return "none"
    status = str(state.get("status") or "stopped")
    if status not in LIVE_STATUSES:
        return status

    # 若子进程已退出但 state.json 仍停留在 loading/running，立即识别崩溃或结束
    exit_code = _active_worker_exit_code(session_dir)
    if exit_code is not None:
        fresh = load_json(session_dir / "state.json") or state
        fresh_status = str(fresh.get("status") or status)
        if fresh_status not in LIVE_STATUSES:
            return fresh_status
        return "failed" if exit_code != 0 else "stopped"

    updated = state.get("updated_at")
    if not updated:
        return "stale"
    try:
        age = (datetime.now() - datetime.fromisoformat(updated)).total_seconds()
    except ValueError:
        return "stale"
    return status if age <= HEARTBEAT_TIMEOUT_S else "stale"


def elapsed_seconds(state: dict) -> float:
    started = state.get("started_at")
    if not started:
        return float(state.get("elapsed_s") or 0)
    try:
        return (datetime.now() - datetime.fromisoformat(started)).total_seconds()
    except ValueError:
        return float(state.get("elapsed_s") or 0)


def start_worker(py: str, session_dir: Path, options: dict) -> subprocess.Popen:
    session_dir.mkdir(parents=True, exist_ok=True)
    # 先占位写一个 state.json：worker 加载模型要几秒，这期间界面得知道"已在启动"，
    # 否则连点两下会起两个进程抢同一个麦克风。
    placeholder = {
        "status": "loading",
        "pid": 0,
        "session_id": session_dir.name,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "segment_count": 0,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    atomic_write_json(session_dir / "state.json", placeholder)

    command = [
        py, "-u", str(WORKER),
        "--session-dir", str(session_dir),
        "--session-id", session_dir.name,
        "--model", options["model"],
        "--device", options["device"],
        "--summary-mode", options["summary_mode"],
        "--summary-every-segments", str(options["every_segments"]),
        "--summary-every-seconds", str(options["every_seconds"]),
        "--max-utterance-s", str(options["max_utterance"]),
    ]
    if options["input_device"]:
        command += ["--input-device", str(options["input_device"])]
    if options["initial_prompt"]:
        command += ["--initial-prompt", options["initial_prompt"]]
    if not options["final_summary"]:
        command.append("--no-final-summary")
    try:
        with open(session_dir / "worker.log", "w", encoding="utf-8") as log_file:
            return subprocess.Popen(command, cwd=str(APP_DIR), stdout=log_file,
                                    stderr=subprocess.STDOUT, text=True)
    except OSError as error:
        atomic_write_json(session_dir / "state.json", {
            **placeholder, "status": "failed", "last_error": str(error),
        })
        raise


def request_stop(session_dir: Path) -> None:
    """只发指令，不等进程退出，避免界面卡十几秒。"""
    payload = {"cmd": "stop", "at": datetime.now().isoformat(timespec="seconds")}
    atomic_write_json(session_dir / "control.json", payload)


def repair_wav(path: Path) -> None:
    """强制结束时进程来不及关闭 wav，头部记录的长度还是 0，播放器会读不到音频。

    wave 模块是关闭时才回填 RIFF/data 长度的，所以这里按实际文件大小补一次。
    """
    try:
        size = path.stat().st_size
    except OSError:
        return
    if size <= 44:
        return
    try:
        with open(path, "r+b") as handle:
            handle.seek(4)
            handle.write(struct.pack("<I", size - 8))
            handle.seek(40)
            handle.write(struct.pack("<I", size - 44))
    except OSError:
        pass


def force_stop(session_dir: Path) -> None:
    state = load_json(session_dir / "state.json") or {}
    proc = st.session_state.get("worker") if _matches_active_session(session_dir) else None
    if proc is not None and proc.poll() is None:
        try:
            proc.kill()
        except OSError:
            pass

    pid = state.get("pid")
    if isinstance(pid, int) and pid > 0:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/PID", str(pid), "/F", "/T"],
                           capture_output=True, text=True, errors="replace")
        else:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass

    audio_path = Path(state.get("audio_path") or (session_dir / "audio.wav"))
    if audio_path.is_file():
        time.sleep(0.05)
        repair_wav(audio_path)

    # 立刻落盘 stopped 状态，避免界面在心跳超时前继续显示"录制中"
    updated_state = dict(state)
    updated_state["status"] = "stopped"
    updated_state["vad_active"] = False
    updated_state["updated_at"] = datetime.now().isoformat(timespec="seconds")
    atomic_write_json(session_dir / "state.json", updated_state)


def start_task(label: str, py: str, args: list[str], log_path: Path) -> None:
    """耗时脚本（聚类、全量纪要）丢到后台，页面只轮询日志。"""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as handle:
        proc = subprocess.Popen([py, "-u"] + args, cwd=str(APP_DIR),
                                stdout=handle, stderr=subprocess.STDOUT, text=True)
    st.session_state["task"] = {"label": label, "proc": proc, "log": str(log_path)}


def log_tail(path: Path, lines: int = 12) -> str:
    if not path.is_file():
        return ""
    try:
        content = path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    except OSError:
        return ""
    return "\n".join(content[-lines:])


def tone_for(speaker: str | None) -> str:
    if not speaker:
        return ""
    index = sum(ord(ch) for ch in speaker) % len(SPEAKER_TONES)
    return SPEAKER_TONES[index]


def level_meter(level_db: float | None) -> None:
    """Map -60 dB to 0 dB onto the input meter."""
    if not isinstance(level_db, (int, float)):
        return
    ratio = max(0.0, min(1.0, (level_db + 60.0) / 60.0))
    color = "#287d68" if ratio > 0.25 else "#a46b21"
    st.html(
        f"<div class='lv-level'><span>输入电平 {level_db:.0f} dB</span>"
        f"<div class='lv-meter' aria-hidden='true'>"
        f"<i style='width:{ratio * 100:.0f}%;--meter-color:{color}'></i></div></div>"
    )


def render_transcript(session_dir: Path) -> None:
    data = load_json(session_dir / "transcript_live.json") or {}
    segments = data.get("segments") or []
    shown = list(reversed(segments[-40:]))
    rows = []
    for position, segment in enumerate(shown):
        start = fmt_clock(float(segment.get("start", 0)))
        speaker = segment.get("speaker")
        text = html.escape(str(segment.get("text", "")))
        flags = ""
        if segment.get("speaker_low_confidence"):
            flags += "<span class='lv-flag'>低置信</span>"
        if segment.get("speaker_mixed"):
            flags += "<span class='lv-flag'>跨说话人</span>"
        fresh = " fresh" if position == 0 else ""
        rows.append(
            f"<div class='lv-row{fresh}'><time class='lv-time'>{start}</time>"
            f"<span class='lv-spk {tone_for(speaker)}'>{html.escape(speaker or '未归属')}</span>"
            f"<span class='lv-text'>{text}{flags}</span></div>"
        )

    info = f"最近 {len(shown)} / 共 {len(segments)} 段" if len(shown) < len(segments) else f"{len(segments)} 段"
    body = (
        f"<div class='live-transcript' tabindex='0' aria-label='转录片段'>{''.join(rows)}</div>"
        if shown else "<p class='live-card-note'>暂无转录。录制开始后，识别到的文字会显示在这里。</p>"
    )
    st.html(
        "<section class='live-card'><header class='live-card-head'>"
        f"<h3>转录片段</h3><span>{info}</span></header>{body}</section>"
    )


def render_minutes_overview(session_dir: Path) -> None:
    payload = load_json(session_dir / "minutes_live.json") or {}
    counts = "".join(
        f"<div><dt>{title}</dt><dd>{len(payload.get(field) or [])}</dd></div>"
        for title, field in (("决定", "decisions"), ("待办", "action_items"), ("待确认", "open_questions"))
    )
    covered = (payload.get("coverage") or {}).get("segment_count", 0)
    note = f"已整理 {covered} 段转录" if payload else "等待生成滚动纪要"
    st.html(
        "<section class='live-card'><header class='live-card-head'><h3>纪要概览</h3></header>"
        f"<dl class='live-counts'>{counts}</dl><p class='live-card-note'>{html.escape(note)}</p></section>"
    )


def render_minutes(session_dir: Path) -> None:
    payload = load_json(session_dir / "minutes_live.json")
    if not payload:
        empty_state("暂无滚动纪要", "录音中会按设定频率生成纪要，也可在会后生成全量纪要。")
        return

    generator = payload.get("generator") or {}
    mode = generator.get("mode", "—")
    coverage = (payload.get("coverage") or {}).get("segment_count", 0)
    if generator.get("fallback_from"):
        st.warning(f"整理方式：{mode}（由 {generator['fallback_from']} 降级："
                   f"{str(generator.get('fallback_reason', ''))[:120]}）")
    else:
        st.caption(f"已整理 {coverage} 段 · {mode} · {generator.get('model') or '—'}")

    groups = (("决定", "decisions", "text", "#287d68"),
              ("待办", "action_items", "task", "#4164ac"),
              ("待确认", "open_questions", "text", "#a46b21"))
    for title, section, field, color in groups:
        items = payload.get(section) or []
        if not items:
            continue
        st.markdown(f"#### {title} · {len(items)}")
        cards = []
        for item in items:
            meta = []
            if item.get("owner"):
                meta.append(f"负责人 {html.escape(str(item['owner']))}")
            if item.get("due"):
                meta.append(f"截止 {html.escape(str(item['due']))}")
            sources = " ".join(str(source) for source in item.get("source_ids") or [])
            meta_html = f"<div class='m'>{' · '.join(meta)}</div>" if meta else ""
            source_html = f"<div class='m'>来源 {html.escape(sources)}</div>" if sources else ""
            cards.append(
                f"<div class='lv-card' style='--accent:{color}'>"
                f"<div class='t'>{html.escape(str(item.get(field, '')))}</div>"
                f"{meta_html}{source_html}</div>"
            )
        st.html("".join(cards))
    if not any(payload.get(section) for _, section, _, _ in groups):
        empty_state("暂无纪要条目", "已整理的片段中没有明确的决定、待办或待确认事项。")


def session_audio_path(value: str | None, fallback: Path) -> Path:
    if not value:
        return fallback
    path = Path(value)
    if path.is_file():
        return path
    local_path = APP_DIR / "data" / "raw" / "live" / path.name
    return local_path if local_path.is_file() else fallback


def render_files(session_dir: Path) -> None:
    state = load_json(session_dir / "state.json") or {}
    files = [
        ("实时转录", session_dir / "transcript_live.json"),
        ("滚动纪要", session_dir / "minutes_live.json"),
        ("会后转录", session_dir / "transcript_final.json"),
        ("全量纪要", session_dir / "minutes_final.json"),
        ("分段结果", session_dir / "diarization.json"),
        ("运行日志", session_dir / "worker.log"),
    ]
    audio = session_audio_path(state.get("audio_path"), session_dir / "audio.wav")
    playback = session_audio_path(state.get("playback_path"), audio)
    files.append(("原始录音", audio))
    if playback != audio:
        files.append(("回放音频", playback))
    found = [(label, path) for label, path in files if path.is_file()]
    if not found:
        empty_state("暂无会话文件", "完成录音后，可在这里查看产物和回放。")
        return

    with st.container(border=True, key="live_files"):
        for label, path in found:
            metadata, action = st.columns([5, 2], vertical_alignment="center")
            size_kb = path.stat().st_size / 1024
            metadata.html(
                f"<span class='file-title'>{label}</span>"
                f"<span class='file-detail'>{html.escape(path.name)} · {size_kb:,.1f} KB</span>"
            )
            if path.suffix == ".json":
                action.download_button(
                    "下载 JSON", path.read_bytes(), file_name=path.name, mime="application/json",
                    icon=":material/download:", on_click="ignore", key=f"live_file::{path}",
                )
        if playback.is_file():
            with st.expander("播放录音"):
                if st.checkbox("加载录音"):
                    st.audio(str(playback))
        with st.expander("文件位置"):
            st.code(str(session_dir), language=None)
            if audio.is_file() and audio.parent != session_dir:
                st.code(str(audio.parent), language=None)


def session_label(path: Path) -> str:
    if path.name.startswith("live_"):
        try:
            date = datetime.strptime(path.name[5:20], "%Y%m%d_%H%M%S")
        except ValueError:
            pass
        else:
            return date.strftime("%Y-%m-%d %H:%M:%S")
    return path.name


def sidebar_sessions() -> Path | None:
    sessions = list_sessions()
    if not sessions:
        st.sidebar.caption("首次录音后，会话会显示在这里。")
        return None
    pending = st.session_state.pop("live_new_session", None)
    if pending in sessions:
        st.session_state["live_session_choice"] = pending
    return st.sidebar.selectbox(
        "最近会话", sessions, format_func=session_label, key="live_session_choice",
    )


def recording_setup(py: str, busy_session: Path | None) -> None:
    with st.popover(
        "新建录音", type="primary", icon=":material/mic:", use_container_width=True,
        disabled=busy_session is not None,
        help=f"「{session_label(busy_session)}」仍在录音。" if busy_session else None,
    ):
        local_models = available_models()
        model_options = local_models + [name for name in ("small", "base", "medium") if name not in local_models]
        model = st.selectbox(
            "识别模型", model_options,
            format_func=lambda name: f"{name} · 本地" if name in local_models else f"{name} · 需下载",
        )
        summary_mode = st.selectbox(
            "纪要方式", ["api", "rule", "off"],
            format_func={"api": "在线大模型", "rule": "关键词规则", "off": "不生成"}.get,
        )
        input_device = st.text_input("麦克风", placeholder="留空自动选择，或填写设备名称／序号")
        with st.expander("高级设置"):
            device = st.selectbox(
                "推理设备", ["auto", "cuda", "cpu"],
                format_func={"auto": "自动", "cuda": "CUDA", "cpu": "CPU"}.get,
                help="自动模式优先使用 CUDA，找不到时使用 CPU int8。",
            )
            initial_prompt = st.text_input("识别提示词", placeholder="可填写人名、术语等专有名词")
            every_segments = st.number_input("纪要更新间隔（片段）", min_value=1, value=6)
            every_seconds = st.number_input("或每隔多少秒更新", min_value=5.0, value=45.0)
            max_utterance = st.number_input("单句最长秒数", min_value=3.0, value=15.0)
            final_summary = st.checkbox("结束时生成全量纪要", value=True)
        if not st.button("开始录音", type="primary", use_container_width=True):
            return
        if next((p for p in list_sessions() if live_status(p) in LIVE_STATUSES), None):
            st.warning("已有会话正在录音，请先结束当前录音。")
            return
        if not Path(py).is_file():
            st.error("找不到 Python 解释器，请检查侧栏的运行环境。")
            return

        session_dir = LIVE_ROOT / datetime.now().strftime("live_%Y%m%d_%H%M%S_%f")[:-3]
        options = {
            "model": model, "device": device, "summary_mode": summary_mode,
            "input_device": input_device.strip(), "initial_prompt": initial_prompt.strip(),
            "every_segments": int(every_segments), "every_seconds": float(every_seconds),
            "max_utterance": float(max_utterance), "final_summary": bool(final_summary),
        }
        try:
            worker = start_worker(py, session_dir, options)
        except OSError as exc:
            st.error(f"无法启动录音：{exc}")
            return
        st.session_state["worker"] = worker
        st.session_state["session_dir"] = str(session_dir)
        st.session_state["live_new_session"] = session_dir
        st.session_state.pop("task", None)
        st.rerun()


def render_page() -> None:
    session_dir = sidebar_sessions()
    with st.sidebar.expander("运行环境"):
        py = st.text_input("Python 解释器", value=DEFAULT_PY, help="录音与识别进程使用的 Python。")
    render_header_fragment(session_dir, py)
    if session_dir is None:
        empty_state("还没有录音会话", "点击「新建录音」，确认麦克风和纪要方式后开始。")
        return

    tab_live, tab_minutes, tab_files = st.tabs(
        ["实时转录", "滚动纪要", "会话文件"], key="live_view", on_change="rerun",
    )
    with tab_live, st.container(key="live_content"):
        transcript, overview = st.columns([7, 3])
        with transcript:
            render_transcript_fragment(session_dir)
        with overview:
            render_overview_fragment(session_dir)
    with tab_minutes:
        render_minutes_fragment(session_dir)
    with tab_files:
        render_files(session_dir)


@st.fragment(run_every=1.0)
def render_header_fragment(session_dir: Path | None, py: str) -> None:
    """Refresh recording controls, status, and signal level together."""
    busy_session = next((p for p in list_sessions() if live_status(p) in LIVE_STATUSES), None)
    with st.container(key="live_heading"):
        title, action = st.columns([4, 1], vertical_alignment="center")
        with title:
            page_heading("直播台", "录制会议、查看实时转录与纪要。")
        with action:
            recording_setup(py, busy_session)

    if session_dir is None:
        return
    state = load_json(session_dir / "state.json") or {}
    status = live_status(session_dir)
    live = status in LIVE_STATUSES
    stop_requested = live and (load_json(session_dir / "control.json") or {}).get("cmd") == "stop"
    elapsed = elapsed_seconds(state) if live else float(state.get("elapsed_s") or 0)
    last_end = float(state.get("last_end") or 0)
    latency = max(0.0, elapsed - last_end) if live and last_end else None
    level_db = state.get("level_db")
    char_count = state.get("char_count")
    tone = {
        "running": "recording", "stopped": "ready", "loading": "pending",
        "summarizing": "pending", "failed": "error", "stale": "error",
    }.get(status, "neutral")
    session_summary(
        "当前会话", session_label(session_dir),
        "正在停止" if stop_requested else STATUS_TEXT.get(status, status),
        "pending" if stop_requested else tone,
        [
            ("录音时长", fmt_clock(float(state.get("capture_s") or elapsed))),
            ("转录片段", str(state.get("segment_count") or 0)),
            ("转录字数", str(char_count) if char_count is not None else "—"),
            ("识别延迟", f"{latency:.1f} s" if latency is not None else "—"),
        ],
    )

    details, actions = st.columns([1, 1], vertical_alignment="center")
    with details:
        if live:
            level_meter(level_db)
        with st.expander("采集详情"):
            st.caption(f"采集 {fmt_clock(float(state.get('capture_s') or 0))} · "
                       f"语音 {fmt_clock(float(state.get('speech_s') or 0))}")
            st.caption(f"模型 {state.get('model') or '—'} · 设备 {state.get('device') or '—'}")
            st.text(session_dir.name)
    with actions, st.container(key="live_actions"):
        render_actions_inline(session_dir, py, state, status, stop_requested)

    if live and not stop_requested and float(state.get("capture_s") or 0) > 4 and not state.get("segment_count"):
        if isinstance(level_db, (int, float)) and level_db < -60:
            st.warning(f"麦克风输入接近静音（{level_db:.0f} dB）。请检查静音状态，或在新建录音时指定麦克风。")
        else:
            st.caption("已检测到语音，正在等待首段转录。")

    if status == "summarizing":
        st.info("录音已停止，正在生成全量纪要。")

    error_text = state.get("last_error")
    if not error_text and status == "failed":
        error_text = log_tail(session_dir / "worker.log")
    if error_text:
        if live:
            st.warning(f"采集遇到问题：{error_text}")
        elif status == "failed":
            st.error(f"启动失败：{error_text}")
        else:
            with st.expander("上次运行记录"):
                st.code(str(error_text))


def render_actions_inline(
    session_dir: Path, py: str, state: dict, status: str, stop_requested: bool,
) -> None:
    """按钮区。被 header fragment 调用，所以是普通函数，不能再套 fragment。"""
    has_segments = (state.get("segment_count") or 0) > 0
    task = st.session_state.get("task")
    busy = status == "summarizing" or (task is not None and task["proc"].poll() is None)

    cols = st.columns(2)
    if status in LIVE_STATUSES:
        if cols[0].button("停止录音", type="primary", use_container_width=True, disabled=stop_requested):
            request_stop(session_dir)
            st.toast("已发送停止指令，后台收尾中")
            st.rerun(scope="fragment")
        if cols[1].button("强制结束", use_container_width=True):
            force_stop(session_dir)
            st.toast("已强制结束进程")
            st.rerun(scope="fragment")
        return

    hint = None if has_segments else "还没有转录片段，先录一段"
    if cols[0].button("补说话人", use_container_width=True,
                      disabled=busy or not has_segments, help=hint):
        start_task("补说话人", py, [
            str(DIARIZER),
            "--transcript", str(session_dir / "transcript_live.json"),
            "--output", str(session_dir / "transcript_final.json"),
            "--turns-output", str(session_dir / "diarization.json"),
        ], session_dir / "diarize.log")
        st.rerun(scope="fragment")

    if cols[1].button("生成全量纪要", use_container_width=True,
                      disabled=busy or not has_segments, help=hint):
        start_task("生成全量纪要", py, [
            str(SUMMARY),
            "--transcript", str(session_dir / "transcript_live.json"),
            "--output", str(session_dir / "minutes_final.json"),
            "--mode", state.get("summary_mode") or "api",
            "--full",
        ], session_dir / "summary.log")
        st.rerun(scope="fragment")

    if task is not None and Path(task["log"]).parent == session_dir:
        code = task["proc"].poll()
        if code is None:
            st.info(f"{task['label']} 运行中")
        elif code == 0:
            st.success(f"{task['label']} 完成")
        else:
            st.error(f"{task['label']} 失败（退出码 {code}）")
        tail = log_tail(Path(task["log"]))
        if tail:
            with st.expander("任务日志", expanded=code not in (None, 0)):
                st.code(tail)


@st.fragment(run_every=1.5)
def render_transcript_fragment(session_dir: Path) -> None:
    render_transcript(session_dir)


@st.fragment(run_every=3.0)
def render_minutes_fragment(session_dir: Path) -> None:
    render_minutes(session_dir)


@st.fragment(run_every=3.0)
def render_overview_fragment(session_dir: Path) -> None:
    render_minutes_overview(session_dir)


def main() -> None:
    configure_page("会议纪要助手 · 直播台")
    with st.sidebar:
        workspace_brand()
    render_page()


if __name__ == "__main__":
    main()
