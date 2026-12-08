"""会议纪要助手 · 回听台（Streamlit）。

启动（界面只依赖 streamlit，不需要 faster-whisper）：
    D:\\Python_\\python.exe -m streamlit run d:\\ayuyin\\MeetingMinutes\\app.py

设计要点：
    - 不绑定任何固定样本：自动扫描 outputs/ 下的转录与纪要，也可直接上传。
    - 音频来自转录里的 path、data/raw、data/samples，或手动上传。
    - 播放器、转录、纪要放在同一个 HTML 组件里，点击即定位，不触发页面重跑。
    - 说话人可改名为真实姓名，映射可导出为 JSON。
"""

from __future__ import annotations

import base64
import json
import mimetypes
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

APP_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = APP_DIR / "outputs"
AUDIO_DIRS = [APP_DIR / "data" / "raw", APP_DIR / "data" / "samples"]
AUDIO_SUFFIXES = {".wav", ".m4a", ".mp3", ".flac", ".ogg", ".webm"}
MAX_EMBED_MB = 30.0

PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<style>
  :root {
    --bg: #ffffff; --surface: #f7f7f8; --muted: #6b7280; --text: #171717;
    --border: rgba(23,23,23,.12); --brand: #0f9d58; --brand-soft: #e8f7ee;
    --warn: #b45309;
    --c0: #0f9d58; --c1: #3b82f6; --c2: #d97706; --c3: #8b5cf6;
  }
  @media (prefers-color-scheme: dark) {
    :root { --bg:#171717; --surface:#222; --muted:#a1a1aa; --text:#e5e5e5;
            --border:rgba(229,229,229,.14); --brand:#32f08c; --brand-soft:#0b3b26; --warn:#fbbf24;
            --c0:#32f08c; --c1:#60a5fa; --c2:#fbbf24; --c3:#a78bfa; }
  }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--text);
         font: 14px/1.55 -apple-system, "Segoe UI", "PingFang SC", sans-serif; }
  .player { position: sticky; top: 0; z-index: 5; background: var(--bg); padding: 8px 0 10px;
            border-bottom: 1px solid var(--border); }
  audio { width: 100%; height: 38px; }
  .meta { display:flex; gap:14px; color:var(--muted); font-size:12px; padding-top:6px; }
  .tl-wrap { position:relative; margin:8px 0 4px; }
  .timeline { position:relative; height:46px; background:var(--surface); border-radius:6px;
              cursor:pointer; touch-action:none; user-select:none; }
  .block { position:absolute; top:5px; height:24px; border-radius:4px; opacity:.82; }
  .block:hover { opacity:1; }
  .block.active { outline:2px solid var(--text); }
  .playhead { position:absolute; top:0; bottom:14px; width:2px; background:var(--text);
              left:0; pointer-events:none; }
  .ticks { position:absolute; left:0; right:0; bottom:1px; height:13px; pointer-events:none; }
  .tick { position:absolute; transform:translateX(-50%); font-size:11px; color:var(--muted);
          font-family:ui-monospace, Consolas, monospace; }
  .tick::before { content:''; position:absolute; left:50%; top:-5px; width:1px; height:4px;
                  background:var(--border); }
  .tip { position:absolute; bottom:calc(100% + 6px); left:0; max-width:280px; padding:6px 8px;
         border:1px solid var(--border); border-radius:6px; background:var(--bg); color:var(--text);
         font-size:12px; line-height:1.45; box-shadow:0 4px 14px rgba(0,0,0,.12); display:none;
         pointer-events:none; z-index:20; }
  .tip b { color:var(--brand); font-weight:600; }
  .legend { display:flex; gap:12px; flex-wrap:wrap; color:var(--muted); font-size:11px; margin-bottom:6px; }
  .legend i { display:inline-block; width:9px; height:9px; border-radius:2px; margin-right:4px; }
  .tabs { display:flex; gap:8px; margin:12px 0 8px; }
  .tab { padding:4px 12px; border-radius:999px; border:1px solid var(--border);
         background:var(--surface); color:var(--muted); cursor:pointer; font-size:13px; }
  .tab.active { color:var(--brand); border-color:var(--brand); background:var(--brand-soft); }
  .list { max-height: 560px; overflow-y:auto; padding-right:4px; }
  .row { display:flex; gap:10px; padding:7px 8px; border-radius:8px; cursor:pointer;
         border:1px solid transparent; }
  .row:hover { background: var(--surface); }
  .row.active { background: var(--brand-soft); border-color: var(--brand); }
  .time { color: var(--muted); font: 12px/1.6 ui-monospace, Consolas, monospace; min-width:74px; }
  .spk { min-width:86px; font-size:12px; color:var(--brand); }
  .text { flex:1; }
  .warn { color: var(--warn); font-size:11px; margin-left:6px; }
  .card { border:1px solid var(--border); border-radius:10px; padding:10px 12px; margin-bottom:8px;
          background:var(--surface); }
  .card h4 { margin:0 0 4px; font-size:13px; font-weight:600; }
  .src { display:inline-block; margin:2px 6px 0 0; padding:1px 8px; border-radius:999px;
         font-size:11px; color:var(--brand); border:1px solid var(--brand); cursor:pointer;
         background:var(--bg); }
  .empty { color:var(--muted); padding:12px 4px; }
  .tag { font-size:11px; color:var(--muted); margin-left:8px; }
</style>
</head>
<body>
  <div class="player">
    <audio id="au" controls preload="metadata" src="__AUDIO__"></audio>
    <div class="meta"><span id="dur">时长 --:--</span><span id="cur">当前 00:00</span>
      <span>点击行或拖动时间轴定位播放</span></div>
  </div>
  <div class="tl-wrap" id="tlwrap">
    <div class="tip" id="tip"></div>
    <div class="timeline" id="tl">
      <div class="playhead" id="ph"></div>
      <div class="ticks" id="ticks"></div>
    </div>
  </div>
  <div class="legend" id="legend"></div>
  <div class="tabs">
    <div class="tab active" data-tab="transcript">转录</div>
    <div class="tab" data-tab="minutes">纪要</div>
  </div>
  <div class="list" id="list"></div>
<script>
const DATA = __DATA__;
const au = document.getElementById('au');
const list = document.getElementById('list');
const cur = document.getElementById('cur');
const dur = document.getElementById('dur');
let activeTab = 'transcript';
let activeId = null;
const names = DATA.names || {};

function fmt(t) {
  t = Math.max(0, Math.floor(t || 0));
  const m = Math.floor(t / 60), s = t % 60;
  return String(m).padStart(2,'0') + ':' + String(s).padStart(2,'0');
}
function speakerLabel(s) { return s ? (names[s] || s) : '未归属'; }
function seek(t) { au.currentTime = Math.max(0, t - 0.15); au.play(); }
const total = Math.max(...DATA.segments.map(s => s.end), 1);
const palette = ['var(--c0)','var(--c1)','var(--c2)','var(--c3)'];
const speakerColor = {};
[...new Set(DATA.segments.map(s => s.speaker).filter(Boolean))].forEach((s, i) => {
  speakerColor[s] = palette[i % palette.length];
});
const tl = document.getElementById('tl');
const ph = document.getElementById('ph');

const TURNS = [];
function buildTurns() {
  DATA.segments.forEach(seg => {
    const last = TURNS[TURNS.length - 1];
    if (last && last.speaker === seg.speaker && seg.start - last.end <= 0.35) {
      last.end = Math.max(last.end, seg.end);
      last.text = (last.text + ' ' + (seg.text || '')).trim();
    } else {
      TURNS.push({ start: seg.start, end: seg.end, speaker: seg.speaker, text: seg.text || '' });
    }
  });
}

const tip = document.getElementById('tip');

function buildTimeline() {
  buildTurns();
  TURNS.forEach((turn, index) => {
    const block = document.createElement('div');
    block.className = 'block';
    block.dataset.index = String(index);
    block.style.left = (turn.start / total * 100) + '%';
    block.style.width = Math.max(0.4, (turn.end - turn.start) / total * 100) + '%';
    block.style.background = turn.speaker ? (speakerColor[turn.speaker] || 'var(--muted)') : 'var(--muted)';
    tl.appendChild(block);
  });

  const ticks = document.getElementById('ticks');
  for (let i = 0; i <= 4; i++) {
    const ratio = i / 4;
    const tick = document.createElement('span');
    tick.className = 'tick';
    tick.style.left = (ratio * 100) + '%';
    tick.textContent = fmt(total * ratio);
    ticks.appendChild(tick);
  }

  const legend = document.getElementById('legend');
  Object.keys(speakerColor).forEach(name => {
    const item = document.createElement('span');
    item.innerHTML = '<i style="background:' + speakerColor[name] + '"></i>' + speakerLabel(name);
    legend.appendChild(item);
  });
}

tl.addEventListener('mousemove', event => {
  const rect = tl.getBoundingClientRect();
  if (!rect.width) return;
  const ratio = Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width));
  const t = ratio * total;
  const turn = TURNS.find(item => t >= item.start && t <= item.end);
  if (!turn) { tip.style.display = 'none'; return; }
  const text = turn.text.length > 90 ? turn.text.slice(0, 90) + '…' : (turn.text || '（无文字）');
  tip.innerHTML = '<b>' + speakerLabel(turn.speaker) + '</b> ' +
                  fmt(turn.start) + '–' + fmt(turn.end) + '<br>' + text;
  tip.style.display = 'block';
  const x = Math.max(0, Math.min(rect.width - 290, event.clientX - rect.left));
  tip.style.left = x + 'px';
});
tl.addEventListener('mouseleave', () => { tip.style.display = 'none'; });

let dragging = false;
function seekRatio(clientX) {
  const rect = tl.getBoundingClientRect();
  if (!rect.width) return;
  const ratio = Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
  au.currentTime = ratio * total;
  activeId = null;
}
tl.addEventListener('pointerdown', event => {
  dragging = true;
  try { tl.setPointerCapture(event.pointerId); } catch (error) {}
  seekRatio(event.clientX);
  au.play();
});
tl.addEventListener('pointermove', event => { if (dragging) seekRatio(event.clientX); });
tl.addEventListener('pointerup', event => {
  dragging = false;
  try { tl.releasePointerCapture(event.pointerId); } catch (error) {}
});
tl.addEventListener('pointercancel', () => { dragging = false; });

au.addEventListener('loadedmetadata', () => { dur.textContent = '时长 ' + fmt(au.duration); });
au.addEventListener('timeupdate', () => {
  cur.textContent = '当前 ' + fmt(au.currentTime);
  ph.style.left = (au.currentTime / total * 100) + '%';
  const nowIndex = TURNS.findIndex(item => au.currentTime >= item.start && au.currentTime < item.end);
  tl.querySelectorAll('.block').forEach(block => {
    block.classList.toggle('active', Number(block.dataset.index) === nowIndex);
  });
});

function render() {
  list.innerHTML = '';
  if (activeTab === 'transcript') {
    if (!DATA.segments.length) { list.innerHTML = '<div class="empty">没有片段</div>'; return; }
    DATA.segments.forEach(seg => {
      const row = document.createElement('div');
      row.className = 'row' + (seg.id === activeId ? ' active' : '');
      const conf = seg.low ? '<span class="warn">低置信</span>' : '';
      const mixed = seg.mixed ? '<span class="warn">跨说话人</span>' : '';
      row.innerHTML = '<span class="time">' + fmt(seg.start) + '–' + fmt(seg.end) + '</span>' +
        '<span class="spk">' + speakerLabel(seg.speaker) + '</span>' +
        '<span class="text">' + (seg.text || '') + conf + mixed + '</span>';
      row.onclick = () => { activeId = seg.id; seek(seg.start); render(); };
      list.appendChild(row);
    });
  } else {
    if (!DATA.minutes) { list.innerHTML = '<div class="empty">没有纪要文件</div>'; return; }
    const groups = [
      ['决定', DATA.minutes.decisions || [], 'text'],
      ['待办', DATA.minutes.action_items || [], 'task'],
      ['待确认', DATA.minutes.open_questions || [], 'text']
    ];
    let any = false;
    groups.forEach(([title, items, key]) => {
      if (!items.length) return;
      any = true;
      const head = document.createElement('div');
      head.className = 'tag'; head.textContent = title;
      list.appendChild(head);
      items.forEach(item => {
        const card = document.createElement('div');
        card.className = 'card';
        let extra = '';
        if (item.owner) extra += ' · ' + speakerLabel(item.owner);
        if (item.due) extra += ' · ' + item.due;
        card.innerHTML = '<h4>' + (item[key] || '') + '<span class="tag">' + extra + '</span></h4>';
        (item.source_ids || []).forEach(id => {
          const chip = document.createElement('span');
          chip.className = 'src'; chip.textContent = id;
          chip.onclick = () => {
            const seg = DATA.segments.find(s => s.id === id);
            if (seg) { activeId = id; seek(seg.start); }
          };
          card.appendChild(chip);
        });
        list.appendChild(card);
      });
    });
    if (!any) list.innerHTML = '<div class="empty">纪要是空的</div>';
  }
}
document.querySelectorAll('.tab').forEach(tab => {
  tab.onclick = () => {
    activeTab = tab.dataset.tab;
    document.querySelectorAll('.tab').forEach(t => t.classList.toggle('active', t === tab));
    render();
  };
});
render();
buildTimeline();
</script>
</body>
</html>
"""


def scan_json(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(folder.rglob("*.json"))


def discover_transcripts() -> list[Path]:
    found = []
    for path in scan_json(OUTPUT_DIR):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and isinstance(data.get("segments"), list) and data["segments"]:
            found.append(path)
    return found


def discover_minutes() -> list[Path]:
    found = []
    for path in scan_json(OUTPUT_DIR):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and any(key in data for key in ("decisions", "action_items", "open_questions")):
            found.append(path)
    return found


MINUTES_CANDIDATES = ("minutes_live.json", "minutes.json", "minutes_final.json", "minutes_llm.json")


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


def auto_audio_for(data: dict | None) -> Path | None:
    """转录里记录的音频；优先用压缩过的回放版，长会议才跳得动。"""
    if not data:
        return None
    audio_meta = data.get("audio") or {}
    for key in ("playback_path", "path"):
        candidate = Path(audio_meta.get(key) or "")
        if candidate.is_file():
            return candidate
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


def data_url(path: Path) -> tuple[str | None, float]:
    size_mb = path.stat().st_size / 1024 / 1024
    if size_mb > MAX_EMBED_MB:
        return None, size_mb
    mime = mimetypes.guess_type(path.name)[0] or "audio/wav"
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{payload}", size_mb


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


def render(data: dict, audio_src: str, minutes: dict | None, names: dict[str, str]) -> None:
    payload = transcript_payload(data, names)
    payload["minutes"] = minutes
    html = PAGE_TEMPLATE.replace("__AUDIO__", audio_src)
    html = html.replace("__DATA__", json.dumps(payload, ensure_ascii=False).replace("</", "<\\/"))
    if hasattr(st, "iframe"):
        st.iframe(html, height=760)
    else:  # 兼容旧版 Streamlit
        components.html(html, height=760, scrolling=True)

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


def render_page() -> None:
    """页面主体。单独运行本文件时由 main() 调用，合并入口时由 home.py 调用。"""
    st.title("会议纪要助手 · 回听台")

    transcripts = discover_transcripts()
    minutes_files = discover_minutes()
    audio_files = discover_audio()

    with st.sidebar:
        st.header("数据")
        options = [p.relative_to(APP_DIR).as_posix() for p in transcripts]
        default_choice = 0
        if options:
            scores = []
            for path in transcripts:
                try:
                    item = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    scores.append(0)
                    continue
                segments = item.get("segments", [])
                has_speaker = any(seg.get("speaker") for seg in segments)
                scores.append(len(segments) + (1000 if has_speaker else 0))
            default_choice = max(range(len(options)), key=lambda i: scores[i])
        choice = None
        if options:
            # 新会话出现或旧文件被删时，避免 session_state 里存着已不存在的选项
            if st.session_state.get("transcript_choice") not in options:
                st.session_state.pop("transcript_choice", None)
            choice = st.selectbox("转录文件", options, index=default_choice,
                                  key="transcript_choice", on_change=reset_dependent_choices)
        uploaded_transcript = st.file_uploader("或上传 transcript.json", type=["json"])

        transcript_path = None
        data = None
        transcript_cache_key = "uploaded"
        if uploaded_transcript is not None:
            data = json.loads(uploaded_transcript.getvalue().decode("utf-8"))
            transcript_cache_key = f"uploaded::{uploaded_transcript.name}"
            st.caption("使用上传的转录")
        elif choice:
            transcript_path = APP_DIR / choice
            transcript_cache_key = choice
            data = json.loads(transcript_path.read_text(encoding="utf-8"))

        st.header("音频")
        st.caption("默认跟随转录自动切换，需要对比别的音频时再手动改。")
        auto_audio = auto_audio_for(data)
        audio_paths: list[Path] = []
        if auto_audio is not None:
            audio_paths.append(auto_audio)
        audio_paths.extend(p for p in audio_files if p not in audio_paths)
        labels = [str(p) for p in audio_paths]

        audio_choice = None
        if labels:
            if st.session_state.get("audio_choice") not in labels:
                st.session_state["audio_choice"] = str(auto_audio) if auto_audio else labels[0]
            audio_choice = st.selectbox("音频文件", labels, key="audio_choice")
        uploaded_audio = st.file_uploader("或上传音频", type=["wav", "m4a", "mp3", "flac", "ogg"])

        st.header("纪要")
        st.caption("默认跟随转录取同目录的纪要，也可以切到别的或关掉。")
        minutes_labels = [p.relative_to(APP_DIR).as_posix() for p in minutes_files]
        minutes_options = ["（不显示）"] + minutes_labels
        auto_minutes = auto_minutes_for(transcript_path)
        if st.session_state.get("minutes_choice") not in minutes_options:
            st.session_state["minutes_choice"] = (
                auto_minutes if auto_minutes in minutes_options else "（不显示）")
        minutes_choice = st.selectbox("纪要文件（可空）", minutes_options, key="minutes_choice")

        st.header("说话人改名")
        names: dict[str, str] = {}
        if data:
            speakers = sorted({item.get("speaker") for item in data.get("segments", []) if item.get("speaker")})
            for speaker in speakers:
                names[speaker] = st.text_input(speaker, value=speaker, key=f"name_{speaker}")

    if not data:
        st.info("outputs/ 下还没有转录文件。先运行 transcribe.py，或用侧边栏上传 transcript.json。")
        st.stop()

    audio_src = None
    if uploaded_audio is not None:
        audio_src = bytes_data_url(uploaded_audio.getvalue(), uploaded_audio.name)
    elif audio_choice:
        audio_src, size_mb = data_url(Path(audio_choice))
        if audio_src is None:
            st.warning(f"音频 {size_mb:.1f} MB，超过 {MAX_EMBED_MB:.0f} MB 上限，界面内无法直接播放。"
                       "建议先截取 1–2 分钟片段。")
            st.audio(Path(audio_choice).read_bytes())

    minutes = None
    if minutes_choice and minutes_choice != "（不显示）":
        minutes = json.loads((APP_DIR / minutes_choice).read_text(encoding="utf-8"))

    segments = data.get("segments", [])
    duration = max((float(item.get("end", 0)) for item in segments), default=0.0)
    speakers = {item.get("speaker") for item in segments if item.get("speaker")}

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("片段", len(segments))
    col2.metric("时长", f"{duration:.1f} s")
    col3.metric("说话人", len(speakers) if speakers else "未标注")
    rtf = ((data.get("timing") or {}).get("rtf"))
    col4.metric("RTF", f"{rtf:.3f}" if isinstance(rtf, (int, float)) else "—")

    # 播放器与时间线是这个页面的主体，先用占位容器钉在上面，
    # 校订逻辑算完再回填，避免用户要翻过一大张表才能看到时间线。
    player_slot = st.container()

    audio_id = (data.get("audio") or {}).get("audio_id") or "audio"
    edited_minutes = minutes
    if minutes:
        with st.expander("纪要校订与导出", expanded=False):
            st.caption("直接改表格；负责人只填 SPEAKER_xx 或 待确认，改动逐条记入修订日志。")
            edited_minutes, revisions = edit_minutes(minutes, minutes_choice, audio_id)

            issues = validate_payload(edited_minutes)
            for issue in issues[:5]:
                st.warning(issue)
            if len(issues) > 5:
                st.caption(f"另有 {len(issues) - 5} 条问题")

            bar = st.columns([2, 2, 2, 1])
            bar[0].download_button(
                "导出修订后的 minutes.json",
                data=json.dumps(edited_minutes, ensure_ascii=False, indent=2).encode("utf-8"),
                file_name="minutes_revised.json",
                mime="application/json",
                use_container_width=True,
                key=f"dl_minutes::{minutes_choice}",
            )
            bar[1].caption(f"修订记录：{len(revisions)} 条")
            if revisions:
                bar[2].download_button(
                    "导出修订记录 CSV",
                    pd.DataFrame(revisions).to_csv(index=False).encode("utf-8-sig"),
                    file_name="revisions.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key=f"dl_revisions::{minutes_choice}",
                )
                if bar[3].button("清空", key=f"clear::{minutes_choice}",
                                 use_container_width=True):
                    st.session_state[f"revisions::{minutes_choice}"] = []
                    st.rerun()
                with st.expander(f"查看修订明细（{len(revisions)} 条）"):
                    st.dataframe(pd.DataFrame(revisions), hide_index=True, height=200)

    corrected_data = data
    with st.expander("转录校订与导出", expanded=False):
        st.caption("可直接改文字与说话人；时间与来源不变，修订逐条记录。表格内部滚动，不会把页面撑长。")
        corrected_data, transcript_revisions = edit_transcript(data, transcript_cache_key, audio_id)

        bar = st.columns([2, 2, 2, 1])
        bar[0].download_button(
            "导出校订后的 transcript.json",
            data=json.dumps(corrected_data, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name="transcript_corrected.json",
            mime="application/json",
            use_container_width=True,
            key=f"dl_transcript::{transcript_cache_key}",
        )
        bar[1].caption(f"修订记录：{len(transcript_revisions)} 条")
        if transcript_revisions:
            bar[2].download_button(
                "导出转录修订 CSV",
                pd.DataFrame(transcript_revisions).to_csv(index=False).encode("utf-8-sig"),
                file_name="transcript_revisions.csv",
                mime="text/csv",
                use_container_width=True,
                key=f"dl_trev::{transcript_cache_key}",
            )
            if bar[3].button("清空", key=f"clear_t::{transcript_cache_key}",
                             use_container_width=True):
                st.session_state[f"tlog::{transcript_cache_key}"] = []
                st.rerun()
            with st.expander(f"查看修订明细（{len(transcript_revisions)} 条）"):
                st.dataframe(pd.DataFrame(transcript_revisions), hide_index=True, height=200)

    with player_slot:
        if audio_src:
            render(corrected_data, audio_src, edited_minutes, names)
        else:
            st.info("选择或上传音频后即可回听。")

    with st.expander("导出说话人映射"):
        st.caption("改名后的映射可导出，供纪要中的负责人字段复用。")
        mapping = {"audio_id": (data.get("audio") or {}).get("audio_id"), "names": names}
        st.download_button("导出 speaker_names.json",
                           data=json.dumps(mapping, ensure_ascii=False, indent=2).encode("utf-8"),
                           file_name="speaker_names.json", mime="application/json")


def main() -> None:
    st.set_page_config(page_title="会议纪要助手 · 回听台", layout="wide")
    render_page()


if __name__ == "__main__":
    main()
