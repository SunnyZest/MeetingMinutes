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
import struct
import subprocess
from datetime import datetime
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
LIVE_ROOT = APP_DIR / "outputs" / "live"
WORKER = APP_DIR / "live_worker.py"
DIARIZER = APP_DIR / "speaker_attribution.py"
SUMMARY = APP_DIR / "live_summary.py"

DEFAULT_PY = os.environ.get("LIVE_PY", r"D:\miniconda3\envs\yolov8\python.exe")

SPEAKER_TONES = ("s1", "s2", "s3", "s4", "s5", "s6")
HEARTBEAT_TIMEOUT_S = 25
LIVE_STATUSES = ("loading", "running")

STATUS_TEXT = {"loading": "启动中", "running": "录制中", "summarizing": "生成终稿",
               "stopped": "已结束", "failed": "启动失败", "stale": "已断开", "none": "无状态"}


def load_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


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


def fmt_clock(seconds: float) -> str:
    total = max(0, int(seconds))
    return f"{total // 60:02d}:{total % 60:02d}"


def live_status(session_dir: Path) -> str:
    """返回 loading / running / stopped / failed / stale / none。"""
    state = load_json(session_dir / "state.json")
    if not state:
        return "none"
    status = str(state.get("status") or "stopped")
    if status not in LIVE_STATUSES:
        return status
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
    (session_dir / "state.json").write_text(
        json.dumps(placeholder, ensure_ascii=False, indent=2), encoding="utf-8")

    log_file = open(session_dir / "worker.log", "w", encoding="utf-8")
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
    return subprocess.Popen(command, cwd=str(APP_DIR), stdout=log_file,
                            stderr=subprocess.STDOUT, text=True)


def request_stop(session_dir: Path) -> None:
    """只发指令，不等进程退出，避免界面卡十几秒。"""
    payload = {"cmd": "stop", "at": datetime.now().isoformat(timespec="seconds")}
    (session_dir / "control.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8")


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
    pid = state.get("pid")
    if isinstance(pid, int) and pid > 0:
        subprocess.run(["taskkill", "/PID", str(pid), "/F"],
                       capture_output=True, text=True, errors="replace")
    proc = st.session_state.get("worker")
    if proc is not None and proc.poll() is None:
        proc.terminate()
    audio_path = Path(state.get("audio_path") or (session_dir / "audio.wav"))
    if audio_path.is_file():
        repair_wav(audio_path)


def start_task(label: str, py: str, args: list[str], log_path: Path) -> None:
    """耗时脚本（聚类、全量纪要）丢到后台，页面只轮询日志。"""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(log_path, "w", encoding="utf-8")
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


CSS = """
<style>
.lv-status { display:inline-flex; align-items:center; gap:6px; padding:3px 10px;
  border-radius:999px; font-size:12px; font-weight:500; border:1px solid rgba(128,128,128,.35); }
.lv-status .dot { width:7px; height:7px; border-radius:50%; background:currentColor; }
.lv-status.on { color:#16a34a; border-color:currentColor; }
.lv-status.on .dot { animation:lv-pulse 1.4s ease-in-out infinite; }
.lv-status.off { color:#8a8a8a; }
.lv-status.bad { color:#dc2626; border-color:currentColor; }
@keyframes lv-pulse { 0%,100%{opacity:1;transform:scale(1)} 50%{opacity:.35;transform:scale(.8)} }
.lv-box { max-height:520px; overflow-y:auto; border:1px solid rgba(128,128,128,.25);
  border-radius:10px; padding:6px; }
.lv-row { display:flex; gap:10px; padding:6px 8px; border-radius:8px; align-items:flex-start; }
.lv-row + .lv-row { border-top:1px solid rgba(128,128,128,.12); }
.lv-row.fresh { background:rgba(22,163,74,.10); }
.lv-time { font-family:ui-monospace,Consolas,monospace; font-size:11.5px; color:#8a8a8a;
  min-width:42px; padding-top:2px; }
.lv-spk { font-size:11px; padding:1px 7px; border-radius:999px; white-space:nowrap;
  border:1px solid currentColor; opacity:.9; margin-top:1px; }
.lv-spk.s1 { color:#0f9d58 } .lv-spk.s2 { color:#3b82f6 } .lv-spk.s3 { color:#d97706 }
.lv-spk.s4 { color:#8b5cf6 } .lv-spk.s5 { color:#db2777 } .lv-spk.s6 { color:#0891b2 }
.lv-text { flex:1; font-size:13.5px; line-height:1.65; }
.lv-flag { font-size:10.5px; color:#b45309; margin-left:4px; }
.lv-empty { padding:22px 12px; text-align:center; color:#8a8a8a; font-size:13px; }
.lv-card { border:1px solid rgba(128,128,128,.25); border-left:3px solid var(--accent,#0f9d58);
  border-radius:8px; padding:8px 11px; margin:0 0 7px; }
.lv-card .t { font-size:13.5px; line-height:1.6; }
.lv-card .m { font-size:11px; color:#8a8a8a; margin-top:3px; }
.lv-card .m code { font-size:10.5px; }
.lv-meter { height:6px; border-radius:3px; background:rgba(128,128,128,.2); overflow:hidden; }
.lv-meter i { display:block; height:100%; transition:width .3s ease; }
</style>
"""


def inject_css() -> None:
    """样式只注入一次；fragment 局部刷新时该元素保留，不会重复插入。"""
    st.markdown(CSS, unsafe_allow_html=True)


def tone_for(speaker: str | None) -> str:
    if not speaker:
        return "s1"
    index = sum(ord(ch) for ch in speaker) % len(SPEAKER_TONES)
    return SPEAKER_TONES[index]


def status_pill(status: str) -> None:
    label = STATUS_TEXT.get(status, status)
    if status in LIVE_STATUSES:
        cls = "on"
    elif status in ("failed", "stale"):
        cls = "bad"
    else:
        cls = "off"
    st.markdown(f"<span class='lv-status {cls}'><span class='dot'></span>{label}</span>",
                unsafe_allow_html=True)


def level_meter(level_db: float | None) -> None:
    """输入电平条：-60 dB 到 0 dB 映射成 0% 到 100%。"""
    if not isinstance(level_db, (int, float)):
        return
    ratio = max(0.0, min(1.0, (float(level_db) + 60.0) / 60.0))
    color = "#16a34a" if ratio > 0.25 else ("#d97706" if ratio > 0.1 else "#dc2626")
    st.markdown(
        f"<div style='font-size:11px;color:#8a8a8a;margin-top:2px'>输入电平 {level_db:.0f} dB</div>"
        f"<div class='lv-meter'><i style='width:{ratio * 100:.0f}%;background:{color}'></i></div>",
        unsafe_allow_html=True)


def render_transcript(session_dir: Path) -> None:
    data = load_json(session_dir / "transcript_live.json") or {}
    segments = data.get("segments") or []
    if not segments:
        st.markdown("<div class='lv-box'><div class='lv-empty'>"
                    "还没有识别结果。看上面的输入电平：一直是 -60 dB 说明麦克风没收到声音。"
                    "</div></div>", unsafe_allow_html=True)
        return

    limit = 40
    shown = list(reversed(segments[-limit:]))
    rows = []
    for position, segment in enumerate(shown):
        start = fmt_clock(float(segment.get("start", 0)))
        speaker = segment.get("speaker") or "未归属"
        text = html.escape(str(segment.get("text", "")))
        flags = ""
        if segment.get("speaker_low_confidence"):
            flags += "<span class='lv-flag'>低置信</span>"
        if segment.get("speaker_mixed"):
            flags += "<span class='lv-flag'>跨说话人</span>"
        fresh = " fresh" if position == 0 else ""
        rows.append(
            f"<div class='lv-row{fresh}'><span class='lv-time'>{start}</span>"
            f"<span class='lv-spk {tone_for(segment.get('speaker'))}'>{html.escape(speaker)}</span>"
            f"<span class='lv-text'>{text}{flags}</span></div>")

    header = (f"<div style='font-size:12px;color:#8a8a8a;margin:0 0 6px'>"
              f"共 {len(segments)} 条，最新在上，显示最近 {len(shown)} 条</div>")
    st.markdown(f"{header}<div class='lv-box'>{''.join(rows)}</div>", unsafe_allow_html=True)


def render_minutes(session_dir: Path) -> None:
    payload = load_json(session_dir / "minutes_live.json")
    if not payload:
        st.info("还没有纪要。攒够片段会自动整理一次，也可以结束后点「重跑全量纪要」。")
        return

    generator = payload.get("generator") or {}
    mode = generator.get("mode", "?")
    coverage = (payload.get("coverage") or {}).get("segment_count", 0)
    if generator.get("fallback_from"):
        st.warning(f"整理方式：{mode}（由 {generator['fallback_from']} 降级："
                   f"{str(generator.get('fallback_reason', ''))[:120]}）")
    else:
        st.caption(f"整理方式：{mode} · 模型：{generator.get('model') or '—'} · "
                   f"已覆盖 {coverage} 条片段")

    groups = [("决定", payload.get("decisions") or [], "text", "#0f9d58"),
              ("待办", payload.get("action_items") or [], "task", "#3b82f6"),
              ("待确认", payload.get("open_questions") or [], "text", "#d97706")]
    any_item = False
    for title, items, field, color in groups:
        if not items:
            continue
        any_item = True
        st.markdown(f"**{title}** · {len(items)} 条")
        cards = []
        for item in items:
            meta = []
            if item.get("owner"):
                meta.append(f"负责人 {html.escape(str(item['owner']))}")
            if item.get("due"):
                meta.append(f"截止 {html.escape(str(item['due']))}")
            sources = " ".join(item.get("source_ids") or [])
            meta_html = f"<div class='m'>{' · '.join(meta)}</div>" if meta else ""
            cards.append(
                f"<div class='lv-card' style='--accent:{color}'>"
                f"<div class='t'>{html.escape(str(item.get(field, '')))}</div>"
                f"{meta_html}<div class='m'><code>{html.escape(sources)}</code></div></div>")
        st.markdown("".join(cards), unsafe_allow_html=True)
    if not any_item:
        st.info("这一轮没有抽到决定、待办或待确认。转录里没有明确的任务、结论或待确认事项时，"
                "空结果是正常的；如果转录本身就不对，先看实时转录那一页。")


def render_files(session_dir: Path) -> None:
    state = load_json(session_dir / "state.json") or {}
    names = ("transcript_live.json", "minutes_live.json", "transcript_final.json",
             "minutes_final.json", "worker.log")
    found = [(name, session_dir / name) for name in names if (session_dir / name).is_file()]

    # 录音现在放 data/raw/live/，不在会话目录里
    audio_path = Path(state.get("audio_path") or (session_dir / "audio.wav"))
    if audio_path.is_file():
        found.append((audio_path.name, audio_path))
    playback_path = Path(state.get("playback_path") or "")
    if playback_path and playback_path.is_file():
        found.append((playback_path.name, playback_path))

    if not found:
        st.caption("还没有产物。")
        return
    for name, path in found:
        size_kb = path.stat().st_size / 1024
        col1, col2 = st.columns([3, 1])
        col1.write(f"`{name}`  ·  {size_kb:.1f} KB  ·  {path.parent}")
        if path.suffix == ".json":
            col2.download_button("下载", path.read_bytes(), file_name=name,
                                 mime="application/json", use_container_width=True,
                                 key=f"dl::{name}::{size_kb:.0f}")
    playable = playback_path if playback_path and playback_path.is_file() else audio_path
    if playable.is_file():
        if st.checkbox("加载录音回放（文件较大，按需加载）"):
            st.audio(str(playable))


def sidebar_sessions() -> Path | None:
    st.sidebar.subheader("会话")
    sessions = list_sessions()
    if not sessions:
        st.sidebar.caption("还没有会话。")
        return None
    labels = []
    for path in sessions:
        status = live_status(path)
        suffix = f"  ·  {STATUS_TEXT.get(status, status)}" if status in LIVE_STATUSES else ""
        labels.append(f"{path.name}{suffix}")
    choice = st.sidebar.selectbox("选择会话", labels, index=0, label_visibility="collapsed")
    return sessions[labels.index(choice)]


def sidebar_start(py: str) -> None:
    busy_session = next((p for p in list_sessions() if live_status(p) in LIVE_STATUSES), None)

    with st.sidebar.expander("开始新会话", expanded=not list_sessions()):
        if busy_session is not None:
            st.warning(f"会话 {busy_session.name} 还在录制，先停止再开新的。")
        local_models = available_models() or ["small"]
        model_options = local_models + [m for m in ("base", "medium") if m not in local_models]
        model = st.selectbox(
            "模型", model_options, index=0,
            format_func=lambda m: f"{m}（本地）" if m in local_models else f"{m}（需联网下载）")
        if model not in local_models:
            st.caption(f"{model} 不在 models/ 里，启动时会联网下载，代理不通会直接失败。")
        device = st.selectbox("推理设备", ["auto", "cuda", "cpu"], index=0,
                              help="auto 有 CUDA 就用 GPU，否则 CPU int8")
        summary_mode = st.selectbox(
            "纪要方式", ["api", "rule", "off"], index=0,
            format_func=lambda x: {"api": "在线大模型", "rule": "关键词规则", "off": "不生成"}[x])
        input_device = st.text_input("输入设备", value="",
                                     placeholder="序号或名称，留空自动挑真实麦克风")
        initial_prompt = st.text_input("识别提示词", value="", placeholder="可选，引导专名")
        col1, col2 = st.columns(2)
        every_segments = col1.number_input("每 N 条整理", min_value=1, value=6)
        every_seconds = col2.number_input("或每 N 秒", min_value=5.0, value=45.0)
        max_utterance = st.number_input("单句最长秒数", min_value=3.0, value=15.0)
        final_summary = st.checkbox("结束时生成全量终稿", value=True)
        submitted = st.button("开始录音", type="primary", use_container_width=True,
                              disabled=busy_session is not None)

    if not submitted:
        return
    session_dir = LIVE_ROOT / datetime.now().strftime("live_%Y%m%d_%H%M%S_%f")[:-3]
    options = {
        "model": model, "device": device, "summary_mode": summary_mode,
        "input_device": input_device.strip(), "initial_prompt": initial_prompt.strip(),
        "every_segments": int(every_segments), "every_seconds": float(every_seconds),
        "max_utterance": float(max_utterance), "final_summary": bool(final_summary),
    }
    if not Path(py).is_file():
        st.sidebar.error(f"找不到 yolov8 解释器：{py}，可用环境变量 LIVE_PY 指定。")
        return
    st.session_state["worker"] = start_worker(py, session_dir, options)
    st.session_state["session_dir"] = str(session_dir)
    st.session_state.pop("task", None)
    st.rerun()


def render_page() -> None:
    """页面主体。单独运行本文件时由 main() 调用，合并入口时由 home.py 调用。"""
    inject_css()
    st.title("会议纪要助手 · 直播台")

    with st.sidebar:
        st.subheader("运行环境")
        py = st.text_input("yolov8 解释器", value=DEFAULT_PY, label_visibility="collapsed")
        st.caption("采集与识别在该环境运行；本页只读 JSON，不加载模型。")
        st.divider()

    session_dir = sidebar_sessions()
    sidebar_start(py)

    if session_dir is None:
        st.info("左侧「开始新会话」里点开始录音。第一次用建议先执行 "
                "`live_worker.py --list-devices` 确认输入设备。")
        return

    render_header_fragment(session_dir, py)

    tab_live, tab_minutes, tab_files = st.tabs(["实时转录", "滚动纪要", "文件"])
    with tab_live:
        render_transcript_fragment(session_dir)
    with tab_minutes:
        render_minutes_fragment(session_dir)
    with tab_files:
        render_files(session_dir)


@st.fragment(run_every=1.0)
def render_header_fragment(session_dir: Path, py: str) -> None:
    """状态、按钮、指标、电平整块每秒刷新。

    这些原来放在主脚本里，而主脚本只在交互时才重跑，所以"已运行"要等到点按钮
    才会跳一下。放进 fragment 才能真的按秒走。
    """
    state = load_json(session_dir / "state.json") or {}
    status = live_status(session_dir)
    live = status in LIVE_STATUSES

    head_left, head_right = st.columns([3, 2])
    with head_left:
        st.caption(f"会话 {session_dir.name}")
        status_pill(status)
    with head_right:
        render_actions_inline(session_dir, py, state, status)

    elapsed = elapsed_seconds(state) if live else float(state.get("elapsed_s") or 0)
    last_end = float(state.get("last_end") or 0.0)
    latency = max(0.0, elapsed - last_end) if live and last_end else 0.0
    level_db = state.get("level_db")

    cols = st.columns(6)
    cols[0].metric("已运行", fmt_clock(elapsed))
    cols[1].metric("片段", state.get("segment_count") or 0)
    cols[2].metric("采集", f"{float(state.get('capture_s') or 0):.0f} s")
    cols[3].metric("语音", f"{float(state.get('speech_s') or 0):.0f} s")
    cols[4].metric("识别延迟", f"{latency:.1f} s" if live and last_end else "—")
    char_count = state.get("char_count")
    cols[5].metric("字数", char_count if char_count is not None else "—")

    if live:
        level_meter(level_db if isinstance(level_db, (int, float)) else None)
        if float(state.get("capture_s") or 0) > 4 and not (state.get("segment_count") or 0):
            if isinstance(level_db, (int, float)) and level_db < -60:
                st.warning("采集到的基本是静音（约 %.0f dB）。检查麦克风是否被静音或被别的程序占用，"
                           "或在「开始新会话」里填输入设备序号。" % level_db)
            else:
                st.info("已经有声音，正在等一句话说完（停顿 150 毫秒才切句）。")

    if status == "summarizing":
        st.info("录音已停止，正在用整场转录生成全量终稿，一般十几秒。")

    audio_path = Path(state.get("audio_path") or (session_dir / "audio.wav"))
    if audio_path.is_file():
        size_mb = audio_path.stat().st_size / 1024 / 1024
        st.caption(f"录音文件：`{audio_path}`（{size_mb:.1f} MB，可在「文件」页回放或下载）")

    # 已经结束的会话里残留的 last_error 属于历史记录，不该当成当前故障弹红条
    error_text = state.get("last_error")
    if error_text:
        if live:
            st.warning(f"运行中出现问题（采集中断）：{error_text}")
        elif status == "failed":
            st.error(f"启动失败：{error_text}")
        else:
            with st.expander("上次运行记录（已结束，仅供参考）"):
                st.code(str(error_text))


def render_actions_inline(session_dir: Path, py: str, state: dict, status: str) -> None:
    """按钮区。被 header fragment 调用，所以是普通函数，不能再套 fragment。"""
    has_segments = (state.get("segment_count") or 0) > 0
    task = st.session_state.get("task")
    busy = task is not None and task["proc"].poll() is None

    cols = st.columns(2)
    if status in LIVE_STATUSES:
        if cols[0].button("停止录音", type="primary", use_container_width=True):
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

    if cols[1].button("重跑全量纪要", use_container_width=True,
                      disabled=busy or not has_segments, help=hint):
        start_task("重跑全量纪要", py, [
            str(SUMMARY),
            "--transcript", str(session_dir / "transcript_live.json"),
            "--output", str(session_dir / "minutes_final.json"),
            "--mode", state.get("summary_mode") or "api",
            "--full",
        ], session_dir / "summary.log")
        st.rerun(scope="fragment")

    if task is not None:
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


def main() -> None:
    st.set_page_config(page_title="会议纪要助手 · 直播台", layout="wide")
    render_page()


if __name__ == "__main__":
    main()
