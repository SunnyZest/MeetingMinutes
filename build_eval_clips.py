"""从 AliMeeting Eval 的 8 声道原始音频 + TextGrid 标注，切出额外的评测片段。

用法：
    ./.venv/Scripts/python.exe build_eval_clips.py --source R8001_M8004 --windows 6
    ./.venv/Scripts/python.exe build_eval_clips.py --source R8003_M8001 --windows 6

产出：
    data/raw/<audio_id>.wav          8 声道均值降混后的 16 kHz 单声道
    data/ref/<audio_id>.json         与既有参考同格式（绝对时间 + clip 窗口）
并把新片段追加到 data/audio_manifest.csv。

已有片段不会被覆盖：脚本会跳过与 data/ref 里已存在窗口重叠的位置。
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
REF = ROOT / "data" / "ref"
FAR = RAW / "Eval_Ali" / "Eval_Ali_far"
MANIFEST = ROOT / "data" / "audio_manifest.csv"

WINDOW_S = 60.0
MIN_SPEECH_S = 12.0


def parse_textgrid(path: Path) -> dict[str, list[dict]]:
    """解析 TextGrid，返回 {tier 名: [{start, end, text}, ...]}。

    TextGrid 是 "item [N]:" 分块的结构，每个块里先有 name 再有 intervals，
    所以遇到新的 item 块必须重置当前 tier，否则所有层的内容会堆到第一层上。
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    tiers: dict[str, list[dict]] = {}
    current: str | None = None
    start = end = None
    pattern = re.compile(r'name = "([^"]+)"')
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("item ["):
            current = None
            start = end = None
            continue
        if line.startswith("name = "):
            match = pattern.search(line)
            current = match.group(1) if match else None
            if current:
                tiers.setdefault(current, [])
            continue
        if line.startswith("xmin = "):
            start = float(line.split("=")[1])
        elif line.startswith("xmax = "):
            end = float(line.split("=")[1])
        elif line.startswith("text = ") and current and start is not None and end is not None:
            value = line.split("=", 1)[1].strip().strip('"')
            if value:
                tiers[current].append({"start": start, "end": end, "text": value})
            start = end = None
    return {name: items for name, items in tiers.items() if items}


def speaker_label(tier_name: str) -> str:
    """N_SPK8013 -> SPK8013"""
    return tier_name.split("_")[-1]


def collect_segments(tiers: dict[str, list[dict]]) -> list[dict]:
    segments = []
    for tier, items in tiers.items():
        speaker = speaker_label(tier)
        for item in items:
            segments.append({
                "start": round(item["start"], 2),
                "end": round(item["end"], 2),
                "speaker": speaker,
                "text": item["text"],
            })
    segments.sort(key=lambda s: s["start"])
    return segments


def load_existing_windows() -> list[tuple[float, float]]:
    windows = []
    for path in REF.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        clip = data.get("clip") or {}
        if "start" in clip and "end" in clip:
            windows.append((float(clip["start"]), float(clip["end"])))
    return windows


def speech_in(segments: list[dict], start: float, end: float) -> float:
    total = 0.0
    for seg in segments:
        lo = max(seg["start"], start)
        hi = min(seg["end"], end)
        if hi > lo:
            total += hi - lo
    return total


def pick_windows(segments: list[dict], duration: float, count: int,
                 taken: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """等间隔扫描，挑语音够多的窗口，跳过与已有片段重叠的位置。"""
    picked: list[tuple[float, float]] = []
    step = WINDOW_S / 2
    cursor = 0.0
    while cursor + WINDOW_S <= duration and len(picked) < count:
        start, end = cursor, cursor + WINDOW_S
        overlaps = any(start < w_end and end > w_start for w_start, w_end in taken + picked)
        if not overlaps and speech_in(segments, start, end) >= MIN_SPEECH_S:
            picked.append((start, end))
            cursor = end  # 跳过一个窗口，避免与刚选的相邻
        cursor += step
    return picked


def downmix(src: Path, dst: Path, start: float, end: float) -> None:
    with wave.open(str(src)) as handle:
        rate = handle.getframerate()
        channels = handle.getnchannels()
        handle.setpos(int(start * rate))
        raw = handle.readframes(int((end - start) * rate))
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    data = data.reshape(-1, channels).mean(axis=1)
    with wave.open(str(dst), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes((np.clip(data, -1, 1) * 32767).astype("<i2").tobytes())


def main() -> int:
    parser = argparse.ArgumentParser(description="从 AliMeeting 原始音频切额外评测片段")
    parser.add_argument("--source", required=True, help="例如 R8001_M8004")
    parser.add_argument("--audio-id", default=None, help="片段名前缀，默认用 source")
    parser.add_argument("--windows", type=int, default=6, help="切几个 60 秒窗口")
    parser.add_argument("--split", default="test", help="manifest 里的 split")
    args = parser.parse_args()

    audio_dir = FAR / "audio_dir"
    candidates = [audio_dir / f"{args.source}.wav"] + sorted(audio_dir.glob(f"{args.source}*.wav"))
    audio_src = next((path for path in candidates if path.is_file()), None)
    grid_src = FAR / "textgrid_dir" / f"{args.source}.TextGrid"
    if audio_src is None or not grid_src.is_file():
        print(f"缺少源文件：{audio_dir / (args.source + '.wav')} 或 {grid_src}")
        return 2

    with wave.open(str(audio_src)) as handle:
        duration = handle.getnframes() / handle.getframerate()

    segments = collect_segments(parse_textgrid(grid_src))
    speakers = sorted({seg["speaker"] for seg in segments})
    print(f"源音频 {duration:.1f} 秒，{len(segments)} 个说话人轮次，{len(speakers)} 个说话人：{speakers}")

    taken = load_existing_windows()
    windows = pick_windows(segments, duration, args.windows, taken)
    if not windows:
        print("没有找到满足条件的窗口")
        return 3

    prefix = args.audio_id or args.source
    rows = []
    for index, (start, end) in enumerate(windows, start=1):
        audio_id = f"{prefix}_{int(start):04d}"
        clip_segments = [
            {**seg, "start": round(seg["start"], 2), "end": round(seg["end"], 2)}
            for seg in segments
            if seg["end"] > start and seg["start"] < end
        ]
        if not clip_segments:
            continue
        wav_path = RAW / f"{audio_id}.wav"
        ref_path = REF / f"{audio_id}.json"
        downmix(audio_src, wav_path, start, end)
        ref_path.write_text(json.dumps({
            "audio_id": audio_id,
            "clip": {"start": start, "end": end},
            "segments": clip_segments,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        clip_speakers = len({seg["speaker"] for seg in clip_segments})
        rows.append({
            "audio_id": audio_id,
            "source_id": args.source,
            "split": args.split,
            "duration_s": WINDOW_S,
            "speakers": clip_speakers,
            "consent": "CC BY-SA 4.0 (AliMeeting Eval)",
            "reference": f"data/ref/{audio_id}.json",
        })
        print(f"  {audio_id}: {start:.0f}-{end:.0f}s  轮次 {len(clip_segments)}  说话人 {clip_speakers}")

    existing = []
    if MANIFEST.is_file():
        with MANIFEST.open(encoding="utf-8") as handle:
            existing = list(csv.DictReader(handle))
    known = {row["audio_id"] for row in existing}
    existing.extend(row for row in rows if row["audio_id"] not in known)
    with MANIFEST.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["audio_id", "source_id", "split", "duration_s",
                                                    "speakers", "consent", "reference"])
        writer.writeheader()
        writer.writerows(existing)
    print(f"已追加 {len(rows)} 条到 {MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
