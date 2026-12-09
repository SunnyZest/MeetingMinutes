"""从 outputs/ 下的离线实验产物生成实验记录：Markdown 汇总 + CSV 明细。

用法：
    python build_report.py
"""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

from common import load_json

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
REPORT_MD = OUTPUTS / "experiment_report.md"
SUMMARY_CSV = OUTPUTS / "summary.csv"
HOTWORD_CSV = OUTPUTS / "hotword_segments.csv"

EXCLUDED_DIRS = frozenset({"live", "transcript", "diarization", "minutes", "evaluation"})


def load(path: Path) -> dict:
    return load_json(path)


def pct(value) -> str:
    return f"{value * 100:.2f}%" if isinstance(value, (int, float)) else "—"


def detect_gpu_name() -> str | None:
    """尝试查询本机 NVIDIA GPU 名称，失败返回 None（绝不硬编码特定型号）。"""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if res.returncode == 0:
            lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
            if lines:
                return lines[0]
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _iter_experiment_dirs(root: Path = OUTPUTS) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(
        p for p in root.iterdir()
        if p.is_dir() and p.name != "live"
    )


def collect(outputs_dir: Path = OUTPUTS) -> list[dict]:
    rows = []
    for folder in _iter_experiment_dirs(outputs_dir):
        evaluation = folder / "evaluation.json"
        transcript = folder / "transcript.json"
        diarization = folder / "diarization.json"
        hotword = folder / "hotword_report.json"
        rule_minutes = folder / "minutes.json"
        llm_minutes = folder / "minutes_llm.json"
        if not (evaluation.is_file() and transcript.is_file()):
            continue
        ev = load(evaluation)
        tr = load(transcript)
        tr_cfg = tr.get("config") or {}
        spk = ev.get("speaker") or {}
        row = {
            "audio_id": ev.get("audio_id") or folder.name,
            "folder": folder.name,
            "cer": ev["asr"]["cer"],
            "substitutions": ev["asr"]["substitutions"],
            "deletions": ev["asr"]["deletions"],
            "insertions": ev["asr"]["insertions"],
            "reference_chars": ev["asr"]["reference_chars"],
            "hypothesis_chars": ev["asr"]["hypothesis_chars"],
            "rtf": ev["asr"].get("rtf"),
            "processing_seconds": (tr.get("timing") or {}).get("processing_seconds"),
            "model": tr_cfg.get("model"),
            "device": tr_cfg.get("device"),
            "compute_type": tr_cfg.get("compute_type"),
            "language": tr_cfg.get("language"),
            "vad_filter": tr_cfg.get("vad_filter"),
            "min_silence_duration_ms": tr_cfg.get("min_silence_duration_ms"),
            "speaker_available": spk.get("available", False),
            "speaker_accuracy": spk.get("accuracy"),
            "speaker_weighted": spk.get("duration_weighted_accuracy"),
            "der": spk.get("der"),
            "reference_turns": spk.get("reference_turns"),
            "correct_turns": spk.get("correct_turns"),
            "silhouette": None,
            "diarization_method": None,
            "diarization_backend": None,
            "diarization_k": None,
            "hotword_a": None,
            "hotword_b": None,
            "target_a": None,
            "target_b": None,
            "near_a": None,
            "near_b": None,
            "normal_a": None,
            "normal_b": None,
            "false_hits_a": None,
            "false_hits_b": None,
            "rule_counts": None,
            "llm_counts": None,
            "llm_mode": None,
            "llm_model": None,
            "llm_ok": None,
            "medium_cer": None,
            "medium_rtf": None,
        }
        if diarization.is_file():
            dparams = load(diarization).get("params") or {}
            row["silhouette"] = dparams.get("silhouette")
            row["diarization_method"] = dparams.get("method")
            row["diarization_backend"] = dparams.get("backend")
            row["diarization_k"] = dparams.get("num_speakers")
        medium_eval = folder / "evaluation_medium.json"
        if medium_eval.is_file():
            mev = load(medium_eval)
            row["medium_cer"] = mev["asr"]["cer"]
            row["medium_rtf"] = mev["asr"].get("rtf")
        if hotword.is_file():
            hot = load(hotword)
            comp = hot.get("comparison") or {}
            row["hotword_a"] = hot["a"]["overall"]["cer"]
            row["hotword_b"] = hot["b"]["overall"]["cer"]
            row["target_a"] = (comp.get("target_cer") or {}).get("a")
            row["target_b"] = (comp.get("target_cer") or {}).get("b")
            row["near_a"] = (comp.get("near_cer") or {}).get("a")
            row["near_b"] = (comp.get("near_cer") or {}).get("b")
            row["normal_a"] = (comp.get("normal_cer") or {}).get("a")
            row["normal_b"] = (comp.get("normal_cer") or {}).get("b")
            fh = comp.get("false_hits") or {}
            row["false_hits_a"] = fh.get("a")
            row["false_hits_b"] = fh.get("b")
        if rule_minutes.is_file():
            rule = load(rule_minutes)
            row["rule_counts"] = {
                "decisions": len(rule.get("decisions", [])),
                "action_items": len(rule.get("action_items", [])),
                "open_questions": len(rule.get("open_questions", [])),
            }
        if llm_minutes.is_file():
            llm = load(llm_minutes)
            gen = llm.get("generator") or {}
            row["llm_counts"] = {
                "decisions": len(llm.get("decisions", [])),
                "action_items": len(llm.get("action_items", [])),
                "open_questions": len(llm.get("open_questions", [])),
            }
            row["llm_mode"] = gen.get("mode")
            row["llm_model"] = gen.get("model")
            row["llm_ok"] = (llm.get("validation") or {}).get("ok")
        rows.append(row)
    return rows


def write_csv(rows: list[dict], target: Path = SUMMARY_CSV) -> None:
    fields = [
        "audio_id", "cer", "substitutions", "deletions", "insertions",
        "reference_chars", "hypothesis_chars", "rtf", "processing_seconds",
        "model", "device", "compute_type", "speaker_accuracy",
        "speaker_weighted", "der", "reference_turns", "correct_turns", "silhouette",
        "hotword_a", "hotword_b", "target_a", "target_b", "near_a", "near_b",
        "normal_a", "normal_b", "false_hits_a", "false_hits_b",
        "rule_counts", "llm_counts", "llm_mode", "medium_cer", "medium_rtf",
    ]
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fields})


def write_hotword_segments(outputs_dir: Path = OUTPUTS, target: Path = HOTWORD_CSV) -> None:
    fields = [
        "audio_id", "side", "class", "start", "end",
        "errors", "reference_chars", "reference", "hypothesis",
    ]
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for folder in _iter_experiment_dirs(outputs_dir):
            path = folder / "hotword_report.json"
            if not path.is_file():
                continue
            data = load(path)
            for side in ("a", "b"):
                for name in ("target", "near", "normal"):
                    for row in data[side]["segments"][name]:
                        writer.writerow({
                            "audio_id": folder.name,
                            "side": side,
                            "class": name,
                            "start": row["start"],
                            "end": row["end"],
                            "errors": row["errors"],
                            "reference_chars": row["reference_chars"],
                            "reference": row["reference"],
                            "hypothesis": row["hypothesis"],
                        })


def _unique_values(rows: list[dict], key: str) -> list[str]:
    seen: list[str] = []
    for row in rows:
        val = row.get(key)
        if val is None or val == "":
            continue
        text = str(val)
        if text not in seen:
            seen.append(text)
    return seen


def _build_conclusions(rows: list[dict]) -> list[str]:
    bullets: list[str] = []
    for row in rows:
        parts = [f"CER {pct(row['cer'])}"]
        if row["speaker_available"]:
            spk_text = f"说话人轮次 {pct(row['speaker_accuracy'])}，按时长 {pct(row['speaker_weighted'])}"
            if row.get("der") is not None:
                spk_text += f"，DER {pct(row['der'])}"
            parts.append(spk_text)
        if row.get("rtf") is not None:
            parts.append(f"RTF {row['rtf']}")
        bullets.append(f"- `{row['audio_id']}`：" + "，".join(parts) + "。")

    if len(rows) >= 2:
        cers = [r["cer"] for r in rows if isinstance(r.get("cer"), (int, float))]
        if cers:
            best = min(rows, key=lambda r: r["cer"])
            worst = max(rows, key=lambda r: r["cer"])
            bullets.append(
                f"- 识别对比：`{best['audio_id']}` CER 最低（{pct(best['cer'])}），"
                f"`{worst['audio_id']}` CER 最高（{pct(worst['cer'])}），"
                f"均值 {pct(sum(cers) / len(cers))}。"
            )
        spk_rows = [r for r in rows if r["speaker_available"] and isinstance(r.get("speaker_accuracy"), (int, float))]
        if len(spk_rows) >= 2:
            best_spk = max(spk_rows, key=lambda r: r["speaker_accuracy"])
            worst_spk = min(spk_rows, key=lambda r: r["speaker_accuracy"])
            gap = (best_spk["speaker_accuracy"] - worst_spk["speaker_accuracy"]) * 100
            bullets.append(
                f"- 说话人分段：`{best_spk['audio_id']}` 轮次正确率 {pct(best_spk['speaker_accuracy'])}，"
                f"`{worst_spk['audio_id']}` 为 {pct(worst_spk['speaker_accuracy'])}（差 {gap:.2f} 个百分点）。"
            )

    hot_rows = [r for r in rows if r.get("hotword_a") is not None and r.get("hotword_b") is not None]
    for row in hot_rows:
        delta = (row["hotword_b"] - row["hotword_a"]) * 100
        trend = "下降" if delta < 0 else ("上升" if delta > 0 else "持平")
        detail = (
            f"- 热词 A/B（`{row['audio_id']}`）：整体 CER {pct(row['hotword_a'])} → {pct(row['hotword_b'])}"
            f"（{trend} {abs(delta):.2f} 个点），目标词段 {pct(row['target_a'])} → {pct(row['target_b'])}"
        )
        if row.get("near_a") is not None or row.get("near_b") is not None:
            detail += f"，近音词段 {pct(row['near_a'])} → {pct(row['near_b'])}"
        detail += f"，普通句段 {pct(row['normal_a'])} → {pct(row['normal_b'])}"
        if row.get("false_hits_a") is not None or row.get("false_hits_b") is not None:
            detail += f"，非目标误触发 {row['false_hits_a']} → {row['false_hits_b']} 次"
        bullets.append(detail + "。")

    llm_rows = [r for r in rows if r.get("llm_counts") is not None]
    if llm_rows:
        models = _unique_values(llm_rows, "llm_model")
        ok_count = sum(1 for r in llm_rows if r.get("llm_ok") is True)
        model_desc = f"（模型：{', '.join(models)}）" if models else ""
        bullets.append(
            f"- 纪要对照：共 {len(llm_rows)} 组运行了 LLM 纪要{model_desc}，"
            f"{ok_count}/{len(llm_rows)} 组全部条目通过严格校验。"
        )

    medium_rows = [row for row in rows if row.get("medium_cer") is not None]
    if medium_rows:
        better = [row["audio_id"] for row in medium_rows if row["medium_cer"] < row["cer"]]
        worse = [row["audio_id"] for row in medium_rows if row["medium_cer"] >= row["cer"]]
        parts = []
        if better:
            parts.append(f"在 {', '.join(better)} 上 CER 下降")
        if worse:
            parts.append(f"在 {', '.join(worse)} 上 CER 没有改善")
        bullets.append(f"- 模型对照：medium {'，'.join(parts)}。")

    return bullets


def markdown(rows: list[dict], gpu_name: str | None = None) -> str:
    models = _unique_values(rows, "model") or ["未记录"]
    devices = []
    for row in rows:
        dev = row.get("device")
        ct = row.get("compute_type")
        if dev or ct:
            pair = f"{dev or '?'} / {ct or '?'}"
            if pair not in devices:
                devices.append(pair)
    device_str = ", ".join(devices) if devices else "未记录"
    if any(str(r.get("device") or "").lower() == "cuda" for r in rows):
        hw = gpu_name if gpu_name is not None else detect_gpu_name()
        if hw:
            device_str += f"（{hw}）"

    languages = ", ".join(_unique_values(rows, "language")) or "未记录"
    vad_flags = _unique_values(rows, "vad_filter")
    silences = _unique_values(rows, "min_silence_duration_ms")
    vad_desc = "未记录"
    if vad_flags or silences:
        vad_state = "开启" if "True" in vad_flags else ("关闭" if "False" in vad_flags else ", ".join(vad_flags))
        vad_desc = vad_state + (f"，min_silence_duration_ms={'/'.join(silences)}" if silences else "")

    diar_parts = []
    backends = _unique_values(rows, "diarization_backend")
    methods = _unique_values(rows, "diarization_method")
    ks = _unique_values(rows, "diarization_k")
    if backends:
        diar_parts.append(f"backend={'/'.join(backends)}")
    if methods:
        diar_parts.append(f"method={'/'.join(methods)}")
    if ks:
        diar_parts.append(f"k={'/'.join(ks)}")
    diar_desc = "，".join(diar_parts) if diar_parts else "未记录"

    lines = [
        "# 实验记录",
        "",
        "本文件由 `build_report.py` 从 `outputs/` 离线产物自动生成（已排除 `outputs/live/`）。",
        "",
        "## 运行条件",
        "",
        "| 项目 | 值 |",
        "|---|---|",
        f"| ASR 模型 | faster-whisper {', '.join(models)} |",
        f"| 设备与精度 | {device_str} |",
        f"| 语言 | {languages} |",
        f"| VAD | {vad_desc} |",
        f"| 说话人分段 | {diar_desc} |",
        f"| 样本数 | {len(rows)} 组（{', '.join(r['audio_id'] for r in rows)}） |",
        "",
        "## 识别与说话人",
        "",
        "| 数据 | CER | S | D | I | 参考字数 | 识别字数 | 说话人轮次 | 按时长加权 | DER | 轮廓系数 | RTF | 耗时(s) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        turns = (
            f"{pct(row['speaker_accuracy'])} "
            f"({row['correct_turns']}/{row['reference_turns']})"
            if row["speaker_available"] else "—"
        )
        lines.append(
            f"| {row['audio_id']} | {pct(row['cer'])} | {row['substitutions']} | "
            f"{row['deletions']} | {row['insertions']} | {row['reference_chars']} | "
            f"{row['hypothesis_chars']} | {turns} | {pct(row['speaker_weighted'])} | "
            f"{pct(row['der'])} | "
            f"{row['silhouette'] if row['silhouette'] is not None else '—'} | "
            f"{row['rtf'] if row['rtf'] is not None else '—'} | "
            f"{row['processing_seconds'] if row['processing_seconds'] is not None else '—'} |"
        )

    lines += [
        "",
        "## 热词 A/B",
        "",
        "| 数据 | A 整体 CER | B 整体 CER | 目标词段 A/B | 近音词段 A/B | 普通句段 A/B | 误触发 A/B |",
        "|---|---|---|---|---|---|---|",
    ]
    hot_written = False
    for row in rows:
        if row["hotword_a"] is None:
            continue
        hot_written = True
        fh_text = (
            f"{row['false_hits_a']} / {row['false_hits_b']}"
            if row["false_hits_a"] is not None or row["false_hits_b"] is not None
            else "—"
        )
        lines.append(
            f"| {row['audio_id']} | {pct(row['hotword_a'])} | {pct(row['hotword_b'])} | "
            f"{pct(row['target_a'])} / {pct(row['target_b'])} | "
            f"{pct(row['near_a'])} / {pct(row['near_b'])} | "
            f"{pct(row['normal_a'])} / {pct(row['normal_b'])} | "
            f"{fh_text} |"
        )
    if not hot_written:
        lines.append("| — | — | — | — | — | — | — |")

    lines += [
        "",
        "## 模型对照（small vs medium）",
        "",
        "| 数据 | small CER | medium CER | 差值 | small RTF | medium RTF |",
        "|---|---|---|---|---|---|",
    ]
    medium_rows = [row for row in rows if row.get("medium_cer") is not None]
    for row in medium_rows:
        delta = row["medium_cer"] - row["cer"]
        sign = "+" if delta >= 0 else ""
        lines.append(
            f"| {row['audio_id']} | {pct(row['cer'])} | {pct(row['medium_cer'])} | "
            f"{sign}{delta * 100:.2f} 个点 | "
            f"{row['rtf'] if row['rtf'] is not None else '—'} | "
            f"{row['medium_rtf'] if row['medium_rtf'] is not None else '—'} |"
        )
    if not medium_rows:
        lines.append("| — | — | — | — | — | — |")

    lines += [
        "",
        "## 纪要对照（规则版 vs LLM 版）",
        "",
        "| 数据 | 规则版 决定/待办/待确认 | LLM 版 决定/待办/待确认 | LLM 状态 |",
        "|---|---|---|---|",
    ]
    min_written = False
    for row in rows:
        if row["rule_counts"] is None and row["llm_counts"] is None:
            continue
        min_written = True
        rule = row["rule_counts"]
        llm = row["llm_counts"]
        rule_text = (
            f"{rule['decisions']}/{rule['action_items']}/{rule['open_questions']}"
            if rule else "—"
        )
        llm_text = (
            f"{llm['decisions']}/{llm['action_items']}/{llm['open_questions']}"
            if llm else "—"
        )
        lines.append(
            f"| {row['audio_id']} | {rule_text} | {llm_text} | "
            f"{row['llm_mode'] or '未运行'} |"
        )
    if not min_written:
        lines.append("| — | — | — | — |")

    lines += [
        "",
        "## 结论",
        "",
        *_build_conclusions(rows),
        "",
        "## 明细文件",
        "",
        "- `outputs/summary.csv`：汇总指标",
        "- `outputs/hotword_segments.csv`：热词三类逐段对照",
        "- `outputs/<audio_id>/evaluation.json`：S/D/I、DER、混淆矩阵、映射",
        "- `outputs/<audio_id>/hotword_report.json`：热词三类汇总与误触发统计",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    rows = collect()
    if not rows:
        print("没有找到可汇总的 evaluation.json", file=sys.stderr)
        return 2
    write_csv(rows)
    write_hotword_segments()
    REPORT_MD.write_text(markdown(rows), encoding="utf-8")
    print(f"已保存：{REPORT_MD}")
    print(f"已保存：{SUMMARY_CSV}")
    print(f"已保存：{HOTWORD_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
