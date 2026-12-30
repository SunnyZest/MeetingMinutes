"""会议纪要助手 · 回听台（Streamlit）。

启动：
    .\\.venv\\Scripts\\python.exe -m streamlit run home.py

设计要点：
    - 不绑定任何固定样本：自动扫描 outputs/ 下的转录与纪要，也可直接上传。
    - 音频来自转录里的 path、data/raw、data/samples，或手动上传。
    - 播放器、转录、纪要放在同一个 HTML 组件里，点击即定位，不触发页面重跑。
    - 说话人可改名为真实姓名，映射可导出为 JSON。
"""

from __future__ import annotations

import base64
import ctypes
import json
import mimetypes
import os
import re
import sys
from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from hashlib import sha256
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from common import atomic_write_json, load_json_safe
from workspace_ui import configure_page, empty_state, fmt_clock, page_heading, session_summary, workspace_brand

APP_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = APP_DIR / "outputs"
AUDIO_DIRS = [APP_DIR / "data" / "raw", APP_DIR / "data" / "samples"]
AUDIO_SUFFIXES = {".wav", ".m4a", ".mp3", ".flac", ".ogg", ".webm"}
ASSET_NAMES = {
    "transcript_live.json": "实时转录",
    "transcript_final.json": "会后转录",
    "minutes_live.json": "滚动纪要",
    "minutes_final.json": "全量纪要",
}
MAX_EMBED_MB = 30.0

PAGE_TEMPLATE = Path(__file__).with_name("replay_player.html").read_text(encoding="utf-8")


def scan_json(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(folder.rglob("*.json"))


def _json_dir_signature(folder: Path) -> tuple[tuple[str, int, int], ...]:
    if not folder.is_dir():
        return ()
    entries: list[tuple[str, int, int]] = []
    for path in sorted(folder.rglob("*.json")):
        try:
            st_info = path.stat()
            entries.append((str(path), st_info.st_mtime_ns, st_info.st_size))
        except OSError:
            continue
    return tuple(entries)


@st.cache_data(show_spinner=False)
def _cached_discover_transcripts(
    signature: tuple[tuple[str, int, int], ...],
) -> list[tuple[str, int, bool]]:
    found: list[tuple[str, int, bool]] = []
    for path_str, _mtime, _size in signature:
        data = load_json_safe(path_str)
        if isinstance(data, dict) and isinstance(data.get("segments"), list) and data["segments"]:
            segments = data["segments"]
            has_speaker = any(seg.get("speaker") for seg in segments if isinstance(seg, dict))
            found.append((path_str, len(segments), has_speaker))
    return found


@st.cache_data(show_spinner=False)
def _cached_discover_minutes(signature: tuple[tuple[str, int, int], ...]) -> list[str]:
    found: list[str] = []
    for path_str, _mtime, _size in signature:
        data = load_json_safe(path_str)
        if isinstance(data, dict) and any(key in data for key in ("decisions", "action_items", "open_questions")):
            found.append(path_str)
    return found


def resolve_worker_python() -> Path | None:
    """找一个能跑说话人分段的解释器。

    回听台本身只依赖 streamlit；分段需要 numpy / onnxruntime，所以调用
    项目 .venv 或环境变量指定的解释器，在后台子进程里执行。
    """
    import os

    candidates = [
        os.environ.get("MEETING_PY"),
        os.environ.get("LIVE_PY"),
        APP_DIR / ".venv" / "Scripts" / "python.exe",
    ]
    for item in candidates:
        if item and Path(item).is_file():
            return Path(item)
    return None


def transcript_needs_speaker(path: Path) -> bool:
    """当前转录是否没有任何说话人标注。"""
    data = load_json_safe(path)
    if not isinstance(data, dict):
        return False
    segments = data.get("segments") or []
    if not segments:
        return False
    return not any(isinstance(seg, dict) and seg.get("speaker") for seg in segments)


def _pid_alive(pid: int) -> bool:
    """跨平台判断后台子进程是否仍在运行。"""
    if not isinstance(pid, int) or pid <= 0:
        return False
    if sys.platform == "win32":
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            ok = ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            return bool(ok and exit_code.value == STILL_ACTIVE)
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def start_diarization(source: Path) -> tuple[bool, str]:
    """在后台启动一次说话人分段，返回 (是否成功启动, 提示信息)。"""
    final = source.with_name("transcript_final.json")
    turns = source.with_name("diarization.json")
    log_path = source.with_name("diarize.log")
    worker = resolve_worker_python()
    embedding = APP_DIR / "models" / "speaker" / "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
    if worker is None:
        return False, "找不到可用解释器，请设置 MEETING_PY 或创建项目 .venv"
    if not (APP_DIR / "speaker_attribution.py").is_file():
        return False, "缺少 speaker_attribution.py"

    command = [
        str(worker), str(APP_DIR / "speaker_attribution.py"),
        "--transcript", str(source),
        "--num-speakers", "0",
        "--vad-mode", "auto",
        "--output", str(final), "--turns-output", str(turns),
    ]
    backend_note = "MFCC"
    if embedding.is_file():
        command += ["--backend", "onnx", "--embedding-model", str(embedding)]
        backend_note = "CAM++ ONNX"

    try:
        target_mtime_before = final.stat().st_mtime_ns if final.is_file() else 0
    except OSError:
        target_mtime_before = 0

    try:
        import subprocess

        with log_path.open("w", encoding="utf-8") as handle:
            proc = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT,
                                    cwd=str(APP_DIR))
        marker = source.with_name("diarize.task.json")
        atomic_write_json(marker, {
            "source": source.name,
            "target": final.name,
            "log": log_path.name,
            "pid": proc.pid,
            "target_mtime_before": target_mtime_before,
            "started_at": datetime.now().isoformat(timespec="seconds"),
        })
    except OSError as error:
        return False, f"启动失败：{error}"
    return True, f"已在后台启动分段（{backend_note}），完成后会自动切换。日志：{log_path.name}"


def discover_transcripts() -> list[Path]:
    sig = _json_dir_signature(OUTPUT_DIR)
    return [Path(p) for p, _cnt, _has_spk in _cached_discover_transcripts(sig)]


def discover_minutes() -> list[Path]:
    sig = _json_dir_signature(OUTPUT_DIR)
    return [Path(p) for p in _cached_discover_minutes(sig)]


MINUTES_CANDIDATES = ("minutes_final.json", "minutes_llm.json", "minutes_live.json", "minutes.json")


def auto_minutes_for(transcript_path: Path | None) -> str | None:
    """转录所在目录里最贴合的那份纪要，用于跟着转录自动切换。"""
    if transcript_path is None:
        return None
    for name in MINUTES_CANDIDATES:
        candidate = transcript_path.parent / name
        if candidate.is_file():
            try:
                return candidate.relative_to(APP_DIR).as_posix()
            except ValueError:
                return None
    return None


def auto_audio_for(data: dict | None, local_files: Sequence[Path] = ()) -> Path | None:
    """Resolve recorded filenames after moving the project, when the match is unique."""
    if not data:
        return None
    audio_meta = data.get("audio") or {}
    for key in ("playback_path", "path"):
        candidate = Path(audio_meta.get(key) or "")
        if candidate.is_file():
            return candidate
        matches = [path for path in local_files if path.name.casefold() == candidate.name.casefold()]
        if len(matches) == 1:
            return matches[0]
    return None


def reset_dependent_choices() -> None:
    """换转录时，音频与纪要回到自动跟随，避免三个文件来自不同会话。"""
    st.session_state.pop("audio_choice", None)
    st.session_state.pop("minutes_choice", None)


def discover_audio() -> list[Path]:
    found = []
    for folder in AUDIO_DIRS:
        if folder.is_dir():
            found.extend(p for p in folder.rglob("*") if p.suffix.lower() in AUDIO_SUFFIXES)

    def mtime(path: Path) -> float:
        try:
            return path.stat().st_mtime
        except OSError:
            return 0.0

    # 最新的排前面：实时录完的会议会落在 data/raw/live/，不用翻到最后去找
    return sorted(found, key=mtime, reverse=True)


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_data_url(path_str: str, mtime_ns: int, size_bytes: int) -> tuple[str | None, float]:
    path = Path(path_str)
    size_mb = size_bytes / 1024 / 1024
    if size_mb > MAX_EMBED_MB:
        return None, size_mb
    mime = mimetypes.guess_type(path.name)[0] or "audio/wav"
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{payload}", size_mb


def data_url(path: Path) -> tuple[str | None, float]:
    st_info = path.stat()
    return _cached_data_url(str(path), st_info.st_mtime_ns, st_info.st_size)


def bytes_data_url(raw: bytes, name: str) -> str:
    mime = mimetypes.guess_type(name)[0] or "audio/wav"
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")


def transcript_payload(data: dict, names: dict[str, str]) -> dict:
    segments = []
    for item in data.get("segments", []):
        segments.append({
            "id": item.get("seg_id") or item.get("segment_id"),
            "start": float(item.get("start", 0.0)),
            "end": float(item.get("end", 0.0)),
            "text": item.get("text", ""),
            "speaker": item.get("speaker"),
            "low": bool(item.get("speaker_low_confidence")),
            "mixed": bool(item.get("speaker_mixed")),
        })
    return {"segments": segments, "names": names}


def render(
    data: dict, audio_src: str | None, minutes: dict | None, names: dict[str, str], audio_note: str = "",
) -> None:
    payload = transcript_payload(data, names)
    payload["minutes"] = minutes
    payload["audio_note"] = audio_note
    html = PAGE_TEMPLATE.replace("__AUDIO__", audio_src or "")
    html = html.replace("__DATA__", json.dumps(payload, ensure_ascii=False).replace("</", "<\\/"))
    if hasattr(st, "iframe"):
        st.iframe(html, height=622, alt="会议录音与转录")
    else:  # 兼容旧版 Streamlit
        components.html(html, height=622, scrolling=True)

SECTION_LABELS = {"decisions": "决定", "action_items": "待办", "open_questions": "待确认"}
SECTION_FIELDS = {
    "decisions": ("text",),
    "action_items": ("task", "owner", "due"),
    "open_questions": ("text",),
}
PENDING = "待确认"


def build_editor_rows(minutes: dict, section: str) -> list[dict]:
    rows = []
    for index, item in enumerate(minutes.get(section, [])):
        row = {"item_id": f"{section}_{index:02d}"}
        if section == "action_items":
            row["task"] = item.get("task", "")
            row["owner"] = item.get("owner", PENDING)
            row["due"] = item.get("due", PENDING)
        else:
            row["text"] = item.get("text", "")
        row["source_ids"] = ", ".join(item.get("source_ids", []))
        rows.append(row)
    return rows


def diff_rows(baseline: dict, rows: list[dict], section: str, audio_id: str,
              log: list[dict]) -> list[dict]:
    """把编辑后的行转回纪要条目，逐字段与基线比对并追加修订记录。"""
    items = []
    for row in rows:
        item_id = str(row["item_id"])
        previous = baseline.setdefault(item_id, {"section": section})
        values = {
            field: str(row.get(field, "") or "")
            for field in SECTION_FIELDS[section]
        }
        for field, value in values.items():
            old_value = str(previous.get(field, ""))
            if value != old_value:
                log.append({
                    "audio_id": audio_id,
                    "item_id": item_id,
                    "section": SECTION_LABELS[section],
                    "field": field,
                    "old": old_value,
                    "new": value,
                    "time": datetime.now().strftime("%H:%M:%S"),
                })
                previous[field] = value

        source_ids = [s.strip() for s in str(row.get("source_ids", "")).split(",") if s.strip()]
        if section == "action_items":
            items.append({
                "task": values["task"],
                "owner": values["owner"] or PENDING,
                "due": values["due"] or PENDING,
                "source_ids": source_ids,
            })
        else:
            items.append({"text": values["text"], "source_ids": source_ids})
    return items


def edit_minutes(minutes: dict, cache_key: str, audio_id: str) -> tuple[dict, list[dict]]:
    """在界面里编辑纪要，逐字段记录修订，返回可直接导出的 payload。"""
    baseline_key = f"baseline::{cache_key}"
    log_key = f"revisions::{cache_key}"

    if baseline_key not in st.session_state:
        baseline: dict[str, dict] = {}
        for section in SECTION_LABELS:
            for index, item in enumerate(minutes.get(section, [])):
                baseline[f"{section}_{index:02d}"] = {
                    "section": section,
                    "text": item.get("text", ""),
                    "task": item.get("task", ""),
                    "owner": item.get("owner", PENDING),
                    "due": item.get("due", PENDING),
                    "source_ids": list(item.get("source_ids", [])),
                }
        st.session_state[baseline_key] = baseline
        st.session_state[log_key] = []
    baseline = st.session_state[baseline_key]
    log = st.session_state[log_key]

    edited_sections: dict[str, list[dict]] = {}
    tabs = st.tabs([SECTION_LABELS[name] for name in SECTION_LABELS])
    for section, tab in zip(SECTION_LABELS, tabs):
        with tab:
            rows = build_editor_rows(minutes, section)
            if not rows:
                st.caption("没有条目")
                edited_sections[section] = []
                continue

            frame = pd.DataFrame(rows)
            config = {
                "item_id": st.column_config.TextColumn("编号", disabled=True, width="small"),
                "source_ids": st.column_config.TextColumn("来源片段", disabled=True, width="medium"),
            }
            if section == "action_items":
                config["task"] = st.column_config.TextColumn("任务", width="large")
                config["owner"] = st.column_config.TextColumn("负责人", help="SPEAKER_xx 或 待确认")
                config["due"] = st.column_config.TextColumn("截止", help="原文明确出现的时间，否则填 待确认")
            else:
                config["text"] = st.column_config.TextColumn("内容", width="large")

            edited = st.data_editor(
                frame,
                key=f"editor::{cache_key}::{section}",
                column_config=config,
                hide_index=True,
                height=320,
            )

            edited_sections[section] = diff_rows(
                baseline, edited.to_dict("records"), section, audio_id, log
            )

    payload = dict(minutes)
    payload.update(edited_sections)
    payload["revisions"] = log
    return payload, log


def build_transcript_rows(segments: list[dict]) -> list[dict]:
    rows = []
    for segment in segments:
        rows.append({
            "seg_id": segment.get("seg_id") or segment.get("segment_id"),
            "time": f"{float(segment.get('start', 0)):.2f}–{float(segment.get('end', 0)):.2f}",
            "speaker": segment.get("speaker") or "未归属",
            "text": segment.get("text", ""),
            "flag": "低置信" if segment.get("speaker_low_confidence")
                    else ("跨说话人" if segment.get("speaker_mixed") else ""),
        })
    return rows


def diff_transcript(baseline: dict, rows: list[dict], log: list[dict], audio_id: str) -> list[dict]:
    items = []
    for row in rows:
        seg_id = str(row["seg_id"])
        previous = baseline.setdefault(seg_id, {"text": "", "speaker": ""})
        speaker = "" if row.get("speaker") in ("", "未归属", None) else str(row["speaker"])
        values = {"text": str(row.get("text", "") or ""), "speaker": speaker}
        for field, value in values.items():
            old_value = str(previous.get(field, ""))
            if value != old_value:
                log.append({
                    "audio_id": audio_id,
                    "item_id": seg_id,
                    "section": "转录",
                    "field": field,
                    "old": old_value,
                    "new": value,
                    "time": datetime.now().strftime("%H:%M:%S"),
                })
                previous[field] = value
        items.append({"seg_id": seg_id, "text": values["text"], "speaker": speaker or None})
    return items


def edit_transcript(data: dict, cache_key: str, audio_id: str) -> tuple[dict, list[dict]]:
    """转录文字与说话人校订，修订记录单独保存。"""
    segments = data.get("segments", [])
    baseline_key = f"tb::{cache_key}"
    log_key = f"tlog::{cache_key}"

    original = {}
    for segment in segments:
        seg_id = segment.get("seg_id") or segment.get("segment_id")
        original[seg_id] = segment

    if baseline_key not in st.session_state:
        st.session_state[baseline_key] = {
            seg_id: {
                "text": segment.get("text", ""),
                "speaker": segment.get("speaker") or "",
            }
            for seg_id, segment in original.items()
        }
        st.session_state[log_key] = []
    baseline = st.session_state[baseline_key]
    log = st.session_state[log_key]

    speakers = sorted({segment.get("speaker") for segment in segments if segment.get("speaker")})
    options = speakers + ["未归属"] if speakers else ["未归属"]

    frame = pd.DataFrame(build_transcript_rows(segments))
    edited = st.data_editor(
        frame,
        key=f"teditor::{cache_key}",
        column_config={
            "seg_id": st.column_config.TextColumn("片段", disabled=True, width="small"),
            "time": st.column_config.TextColumn("起止（秒）", disabled=True, width="small"),
            "speaker": st.column_config.SelectboxColumn("说话人", options=options, width="small"),
            "text": st.column_config.TextColumn("文字", width="large"),
            "flag": st.column_config.TextColumn("标记", disabled=True, width="small"),
        },
        hide_index=True,
        height=340,
    )

    items = diff_transcript(baseline, edited.to_dict("records"), log, audio_id)
    corrected_segments = []
    for item in items:
        segment = dict(original[item["seg_id"]])
        segment["text"] = item["text"]
        segment["speaker"] = item["speaker"]
        corrected_segments.append(segment)

    corrected = dict(data)
    corrected["segments"] = corrected_segments
    corrected["revisions"] = log
    return corrected, log


def validate_payload(payload: dict) -> list[str]:
    issues = []
    known = {"SPEAKER_" + f"{i:02d}" for i in range(100)}
    for section, items in payload.items():
        if section not in SECTION_FIELDS:
            continue
        for index, item in enumerate(items):
            label = f"{SECTION_LABELS[section]}#{index + 1}"
            text = item.get("task") or item.get("text") or ""
            if not text.strip():
                issues.append(f"{label}：内容为空")
            if not item.get("source_ids"):
                issues.append(f"{label}：缺少来源片段")
            if section == "action_items":
                owner = item.get("owner", PENDING)
                if owner != PENDING and owner not in known:
                    issues.append(f"{label}：负责人格式应为 SPEAKER_xx 或 待确认")
                if not str(item.get("due", "")).strip():
                    issues.append(f"{label}：截止时间不能为空，未知请填 待确认")
    return issues


def asset_label(value: str | None, empty: str) -> str:
    if value is None:
        return empty
    path = Path(value)
    label = ASSET_NAMES.get(path.name, path.name)
    if path.is_absolute() or path.suffix in AUDIO_SUFFIXES:
        return label
    parent = path.parts[:-1]
    if parent[:2] == ("outputs", "live"):
        parent = parent[2:]
    elif parent[:1] == ("outputs",):
        parent = parent[1:]
    return f"{label} · {'/'.join(parent)}" if parent else label


def _target_has_speakers(target: Path, mtime_before: int = 0) -> bool:
    if not target.is_file():
        return False
    try:
        if mtime_before > 0 and target.stat().st_mtime_ns <= mtime_before:
            return False
    except OSError:
        return False
    data = load_json_safe(target)
    return (
        isinstance(data, dict)
        and isinstance(data.get("segments"), list)
        and bool(data["segments"])
        and any(isinstance(seg, dict) and seg.get("speaker") for seg in data["segments"])
    )


def _check_diarization_markers() -> tuple[list[tuple[str, str]], bool]:
    """检查后台分段标记文件，自动切换到会后转录并清理失败残留。返回 (toasts, should_rerun)。"""
    toasts: list[tuple[str, str]] = []
    should_rerun = False
    if not OUTPUT_DIR.is_dir():
        return toasts, should_rerun

    for marker in sorted(OUTPUT_DIR.rglob("diarize.task.json")):
        task = load_json_safe(marker)
        if not isinstance(task, dict):
            marker.unlink(missing_ok=True)
            continue
        target = marker.parent / str(task.get("target") or "")
        source = marker.parent / str(task.get("source") or "")
        log_name = str(task.get("log") or "diarize.log")
        mtime_before = int(task.get("target_mtime_before") or 0)

        if _target_has_speakers(target, mtime_before):
            marker.unlink(missing_ok=True)
            switched = False
            try:
                source_rel = source.relative_to(APP_DIR).as_posix()
                target_rel = target.relative_to(APP_DIR).as_posix()
            except ValueError:
                source_rel = target_rel = ""
            if source_rel and st.session_state.get("transcript_choice") == source_rel:
                st.session_state["transcript_choice"] = target_rel
                reset_dependent_choices()
                switched = True
                should_rerun = True
            if switched:
                toasts.append((f"说话人分段完成，已自动切换到 {target.name}", ":material/group:"))
            else:
                toasts.append((f"说话人分段完成：{source.name}", ":material/group:"))
            continue

        # 进程已退出但未产出带说话人的结果 -> 清理残留 marker 并提示失败
        age_s = 0.0
        started_raw = task.get("started_at")
        if isinstance(started_raw, str):
            try:
                age_s = (datetime.now() - datetime.fromisoformat(started_raw)).total_seconds()
            except ValueError:
                age_s = 0.0

        pid = task.get("pid")
        if isinstance(pid, int) and pid > 0:
            if age_s >= 1.0 and not _pid_alive(pid):
                # 进程刚退出时再兜底查一次文件
                if _target_has_speakers(target, mtime_before):
                    marker.unlink(missing_ok=True)
                    toasts.append((f"说话人分段完成：{source.name}", ":material/group:"))
                else:
                    marker.unlink(missing_ok=True)
                    toasts.append((f"说话人分段失败：{source.name}（请查看 {log_name}）", ":material/error:"))
        elif age_s > 600:
            # 清理历史遗留的无 pid 过期标记
            marker.unlink(missing_ok=True)

    return toasts, should_rerun


@st.fragment(run_every="2s")
def _poll_diarization() -> None:
    """页面保持打开时轮询后台分段任务，完成后自动切换并 toast 提示。"""
    toasts, should_rerun = _check_diarization_markers()
    for message, icon in toasts:
        st.toast(message, icon=icon)
    if should_rerun:
        st.rerun()


def render_page() -> None:
    """Render the replay workspace with the same entry points as the live page."""
    _poll_diarization()
    output_sig = _json_dir_signature(OUTPUT_DIR)
    transcript_entries = _cached_discover_transcripts(output_sig)
    transcripts = [Path(path) for path, _, _ in transcript_entries]
    minutes_files = [Path(path) for path in _cached_discover_minutes(output_sig)]
    audio_files = discover_audio()

    with st.sidebar:
        st.subheader("回听素材")
        options = [p.relative_to(APP_DIR).as_posix() for p in transcripts]
        choice = None
        if options:
            scores = [count + (1000 if has_speaker else 0) for _, count, has_speaker in transcript_entries]
            default_choice = max(range(len(options)), key=scores.__getitem__)
            if st.session_state.get("transcript_choice") not in options:
                st.session_state.pop("transcript_choice", None)
            choice = st.selectbox(
                "转录文件", options, index=default_choice, key="transcript_choice",
                format_func=lambda path: asset_label(path, ""), on_change=reset_dependent_choices,
            )
            auto_diarize = st.checkbox(
                "自动补说话人", key="replay_auto_diarize", value=False,
                help="选中没有说话人的转录时自动在后台跑一次分段；每条转录只自动触发一次",
            )
            if choice and transcript_needs_speaker(APP_DIR / choice):
                source = APP_DIR / choice
                started_key = f"_auto_diarized::{source}"
                if auto_diarize and not st.session_state.get(started_key):
                    ok, message = start_diarization(source)
                    st.session_state[started_key] = ok
                    if ok:
                        st.info(f"自动补说话人：{message}")
                    else:
                        st.warning(f"自动补说话人失败：{message}")

                if st.button("补说话人", key="replay_diarize", use_container_width=True,
                             help="当前转录没有说话人标注；后台跑分段后会自动切到会后转录"):
                    ok, message = start_diarization(source)
                    if ok:
                        st.success(message)
                    else:
                        st.error(message)

        with st.expander("上传转录或音频", expanded=not options):
            uploaded_transcript = st.file_uploader(
                "转录 JSON", type=["json"], on_change=reset_dependent_choices,
            )
            uploaded_audio = st.file_uploader("会议音频", type=[suffix[1:] for suffix in sorted(AUDIO_SUFFIXES)])

        transcript_path = None
        data = None
        transcript_cache_key = "uploaded"
        upload_error = None
        if uploaded_transcript is not None:
            raw = uploaded_transcript.getvalue()
            try:
                data = json.loads(raw.decode("utf-8-sig"))
                if not isinstance(data, dict) or not isinstance(data.get("segments"), list) or not all(
                    isinstance(segment, dict) for segment in data["segments"]
                ):
                    raise ValueError
            except (ValueError, UnicodeError):
                data = None
                upload_error = "无法读取这份转录。请上传包含 segments 列表的转录 JSON。"
            else:
                transcript_cache_key = f"uploaded::{uploaded_transcript.name}::{sha256(raw).hexdigest()}"
                st.caption(f"当前使用上传的转录 · {uploaded_transcript.name}")
        elif choice:
            transcript_path = APP_DIR / choice
            transcript_cache_key = choice
            data = load_json_safe(transcript_path)

        auto_audio = auto_audio_for(data, audio_files)
        audio_options = [None, *(str(path) for path in audio_files)]
        if auto_audio is not None and str(auto_audio) not in audio_options:
            audio_options.append(str(auto_audio))
        if "audio_choice" not in st.session_state or st.session_state["audio_choice"] not in audio_options:
            st.session_state["audio_choice"] = str(auto_audio) if auto_audio else None
        audio_name_counts = Counter(Path(path).name.casefold() for path in audio_options if path is not None)
        audio_choice = st.selectbox(
            "录音文件", audio_options, key="audio_choice",
            format_func=lambda path: (
                path if path is not None and audio_name_counts[Path(path).name.casefold()] > 1
                else asset_label(path, "未关联录音")
            ),
            help="换转录时会重新匹配录音。找不到匹配项时，可手动选择或上传音频。",
        )
        if uploaded_audio is not None:
            st.caption(f"当前使用上传的音频 · {uploaded_audio.name}")

        minutes_options = [None, *(path.relative_to(APP_DIR).as_posix() for path in minutes_files)]
        auto_minutes = auto_minutes_for(transcript_path)
        if "minutes_choice" not in st.session_state or st.session_state["minutes_choice"] not in minutes_options:
            st.session_state["minutes_choice"] = auto_minutes if auto_minutes in minutes_options else None
        minutes_choice = st.selectbox(
            "纪要文件", minutes_options, key="minutes_choice",
            format_func=lambda path: asset_label(path, "不显示纪要"),
        )

        names: dict[str, str] = {}
        if data:
            speakers = sorted({item.get("speaker") for item in data.get("segments", []) if item.get("speaker")})
            if speakers:
                with st.expander("说话人名称"):
                    for speaker in speakers:
                        names[speaker] = st.text_input(
                            speaker, value=speaker, key=f"name::{transcript_cache_key}::{speaker}"
                        )

    with st.container(key="replay_heading"):
        title, action = st.columns([4, 1], vertical_alignment="center")
        with title:
            page_heading("回听台", "定位录音原文、核对纪要与来源。")
        if data:
            action.html("<a class='meeting-jump' href='#replay-edits'>校订与导出</a>")

    if upload_error:
        st.error(upload_error)
        return
    if not data:
        empty_state("选择一份会议转录", "从左侧选择已有转录，或上传转录 JSON 开始回听。")
        return

    audio_src = None
    audio_note = ""
    standalone_size = None
    if uploaded_audio is not None:
        raw_audio = uploaded_audio.getvalue()
        uploaded_size = len(raw_audio) / 1024 / 1024
        if uploaded_size <= MAX_EMBED_MB:
            audio_src = bytes_data_url(raw_audio, uploaded_audio.name)
        else:
            standalone_size = uploaded_size
    elif audio_choice:
        try:
            audio_src, size_mb = data_url(Path(audio_choice))
        except OSError:
            audio_note = "选中的音频已无法读取。请重新选择或上传音频。"
        else:
            if audio_src is None:
                standalone_size = size_mb
    else:
        audio_note = "请在左侧选择或上传音频，即可按片段定位播放。"

    if standalone_size is not None:
        audio_note = f"音频 {standalone_size:.1f} MB，已在上方提供单独的播放器。"
    minutes = load_json_safe(APP_DIR / minutes_choice) if minutes_choice else None
    segments = data.get("segments", [])
    audio_meta = data.get("audio") or {}
    duration = audio_meta.get("duration_s") or max((float(item.get("end") or 0) for item in segments), default=0)
    timing = data.get("timing") or {}
    rtf = timing.get("rtf") if timing.get("rtf") is not None else timing.get("mean_rtf")
    audio_id = audio_meta.get("audio_id") or "audio"
    source_name = uploaded_transcript.name if uploaded_transcript is not None else transcript_path.stem
    session_summary(
        "回听会话", str(audio_meta.get("audio_id") or source_name),
        "已关联录音" if audio_src or standalone_size is not None else "未关联录音",
        "ready" if audio_src or standalone_size is not None else "neutral",
        [
            ("录音时长", fmt_clock(float(duration))),
            ("转录片段", str(len(segments))),
            ("说话人", str(len(names)) if names else "未标注"),
            ("识别 RTF", f"{rtf:.3f}" if isinstance(rtf, (int, float)) else "—"),
        ],
    )

    player_slot = st.container()

    with st.container(key="replay_edits"):
        st.html("<h2 id='replay-edits' class='meeting-edit-title'>校订与导出</h2>")
        edited_minutes = minutes
        if minutes:
            with st.expander("纪要校订", expanded=False):
                st.caption("直接编辑表格。负责人可填 SPEAKER_xx 或「待确认」。")
                edited_minutes, revisions = edit_minutes(minutes, minutes_choice, audio_id)

                issues = validate_payload(edited_minutes)
                for issue in issues[:5]:
                    st.warning(issue)
                if len(issues) > 5:
                    st.caption(f"另有 {len(issues) - 5} 条问题")

                bar = st.columns([2, 2, 2, 1])
                bar[0].download_button(
                    "下载纪要 JSON",
                    data=json.dumps(edited_minutes, ensure_ascii=False, indent=2).encode("utf-8"),
                    file_name="minutes_revised.json",
                    mime="application/json",
                    on_click="ignore",
                    use_container_width=True,
                    key=f"dl_minutes::{minutes_choice}",
                )
                bar[1].caption(f"修订记录：{len(revisions)} 条")
                if revisions:
                    bar[2].download_button(
                        "下载修订 CSV",
                        pd.DataFrame(revisions).to_csv(index=False).encode("utf-8-sig"),
                        file_name="revisions.csv",
                        mime="text/csv",
                        on_click="ignore",
                        use_container_width=True,
                        key=f"dl_revisions::{minutes_choice}",
                    )
                    if bar[3].button("清空记录", key=f"clear::{minutes_choice}",
                                     use_container_width=True):
                        st.session_state[f"revisions::{minutes_choice}"] = []
                        st.rerun()
                    with st.expander(f"查看修订明细（{len(revisions)} 条）"):
                        st.dataframe(pd.DataFrame(revisions), hide_index=True, height=200)

        corrected_data = data
        with st.expander("转录校订", expanded=False):
            st.caption("直接编辑文字与说话人，改动会写入修订记录。")
            corrected_data, transcript_revisions = edit_transcript(data, transcript_cache_key, audio_id)

            bar = st.columns([2, 2, 2, 1])
            bar[0].download_button(
                "下载转录 JSON",
                data=json.dumps(corrected_data, ensure_ascii=False, indent=2).encode("utf-8"),
                file_name="transcript_corrected.json",
                mime="application/json",
                on_click="ignore",
                use_container_width=True,
                key=f"dl_transcript::{transcript_cache_key}",
            )
            bar[1].caption(f"修订记录：{len(transcript_revisions)} 条")
            if transcript_revisions:
                bar[2].download_button(
                    "下载修订 CSV",
                    pd.DataFrame(transcript_revisions).to_csv(index=False).encode("utf-8-sig"),
                    file_name="transcript_revisions.csv",
                    mime="text/csv",
                    on_click="ignore",
                    use_container_width=True,
                    key=f"dl_trev::{transcript_cache_key}",
                )
                if bar[3].button("清空记录", key=f"clear_t::{transcript_cache_key}",
                                 use_container_width=True):
                    st.session_state[f"tlog::{transcript_cache_key}"] = []
                    st.rerun()
                with st.expander(f"查看修订明细（{len(transcript_revisions)} 条）"):
                    st.dataframe(pd.DataFrame(transcript_revisions), hide_index=True, height=200)

        with st.expander("导出说话人映射"):
            st.caption("改名后的映射可导出，供纪要中的负责人字段复用。")
            mapping = {"audio_id": (data.get("audio") or {}).get("audio_id"), "names": names}
            st.download_button("导出 speaker_names.json",
                               data=json.dumps(mapping, ensure_ascii=False, indent=2).encode("utf-8"),
                               file_name="speaker_names.json", mime="application/json", on_click="ignore")

    with player_slot:
        if standalone_size is not None:
            if uploaded_audio is not None:
                st.audio(raw_audio, format=mimetypes.guess_type(uploaded_audio.name)[0] or "audio/wav")
            elif audio_choice:
                st.audio(str(Path(audio_choice)))
        render(corrected_data, audio_src, edited_minutes, names, audio_note)


def main() -> None:
    configure_page("会议纪要助手 · 回听台")
    with st.sidebar:
        workspace_brand()
    render_page()


if __name__ == "__main__":
    main()
