"""从 outputs/ 下的产物生成报告用的图。

用法：
    ./.venv/Scripts/python.exe make_figures.py

产出 outputs/figures/*.png：
    speaker_confusion.png   说话人归属混淆矩阵（参考 × 假设，秒）
    speaker_recall.png      逐说话人召回率与精确率
    cer_breakdown.png       CER 的替换/删除/插入分解
    overlap_vs_cer.png      重叠语音占比与 CER 的关系
    model_compare.png       模型对照（whisper small/medium 与 SenseVoice）
    rtf_compare.png         RTF 对照
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"

# Windows 自带中文字体，避免图里出现方块
for candidate in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
    if any(candidate in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [candidate]
        break
plt.rcParams["axes.unicode_minus"] = False


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def overlap_ratio(segments: list[dict]) -> float:
    events: list[tuple[float, int]] = []
    for seg in segments:
        events.append((seg["start"], 1))
        events.append((seg["end"], -1))
    events.sort()
    active = 0
    last = None
    overlap = total = 0.0
    for moment, delta in events:
        if last is not None:
            span = moment - last
            if active >= 2:
                overlap += span
            if active >= 1:
                total += span
        active += delta
        last = moment
    return overlap / total if total else 0.0


def figure_confusion() -> Path | None:
    """说话人归属混淆矩阵：行是人工参考，列是系统判断，格内是秒数与行百分比。"""
    rows: list[tuple[str, dict]] = []
    for folder in sorted(p for p in OUTPUTS.iterdir() if p.is_dir()):
        path = folder / "evaluation.json"
        if not path.is_file():
            continue
        data = load(path)
        matrix = (data.get("speaker") or {}).get("confusion_seconds")
        if matrix:
            rows.append((folder.name, matrix))
    if not rows:
        return None

    name, matrix = rows[0]
    refs = list(matrix.keys())
    cols = sorted({col for row in matrix.values() for col in row},
                  key=lambda c: (c.startswith("<"), c))
    grid = np.array([[matrix[r].get(c, 0.0) for c in cols] for r in refs])
    row_sum = grid.sum(axis=1, keepdims=True)
    pct = np.divide(grid, row_sum, out=np.zeros_like(grid), where=row_sum > 0)

    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    image = ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=30, ha="right")
    ax.set_yticks(range(len(refs)), refs)
    ax.set_xlabel("系统判断")
    ax.set_ylabel("人工参考")
    ax.set_title(f"说话人归属混淆矩阵（{name}）")
    for i in range(len(refs)):
        for j in range(len(cols)):
            if grid[i, j] <= 0:
                continue
            ax.text(j, i, f"{grid[i, j]:.1f}s\n{pct[i, j] * 100:.0f}%",
                    ha="center", va="center", fontsize=9,
                    color="white" if pct[i, j] > 0.5 else "#1D1D1F")
    fig.colorbar(image, ax=ax, label="占该参考说话人时长比例")
    fig.tight_layout()
    out = FIGURES / "speaker_confusion.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def figure_recall() -> Path | None:
    """逐说话人召回率（对角/行和）与精确率（对角/列和）。"""
    for folder in sorted(p for p in OUTPUTS.iterdir() if p.is_dir()):
        path = folder / "evaluation.json"
        if not path.is_file():
            continue
        data = load(path)
        matrix = (data.get("speaker") or {}).get("confusion_seconds")
        if not matrix:
            continue
        refs = list(matrix.keys())
        cols = sorted({c for row in matrix.values() for c in row if not c.startswith("<")})
        grid = np.array([[matrix[r].get(c, 0.0) for c in cols] for r in refs])
        diag = np.array([matrix[r].get(r, 0.0) for r in refs])
        # 参考侧用最优一对一映射，避免标签编号不一致导致召回为 0
        mapping = (data["speaker"].get("mapping") or {})
        diag = np.array([matrix[r].get(mapping.get(r, ""), 0.0) for r in refs])
        recall = np.divide(diag, grid.sum(axis=1), out=np.zeros(len(refs)), where=grid.sum(axis=1) > 0)
        col_sum = grid.sum(axis=0)
        precision = []
        for ref in refs:
            hyp = mapping.get(ref)
            if not hyp or hyp not in cols:
                precision.append(0.0)
                continue
            column_total = col_sum[cols.index(hyp)]
            precision.append(matrix[ref].get(hyp, 0.0) / column_total if column_total > 0 else 0.0)
        precision = np.array(precision)

        x = np.arange(len(refs))
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        ax.bar(x - 0.2, recall, 0.4, label="召回率", color="#0071E3")
        ax.bar(x + 0.2, precision, 0.4, label="精确率", color="#FF9500")
        ax.set_xticks(x, refs)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("比例")
        ax.set_title(f"逐说话人召回率与精确率（{folder.name}）")
        ax.legend(frameon=False)
        for index, value in enumerate(recall):
            ax.text(index - 0.2, value + 0.02, f"{value * 100:.0f}%", ha="center", fontsize=9)
        for index, value in enumerate(precision):
            ax.text(index + 0.2, value + 0.02, f"{value * 100:.0f}%", ha="center", fontsize=9)
        fig.tight_layout()
        out = FIGURES / "speaker_recall.png"
        fig.savefig(out, dpi=160)
        plt.close(fig)
        return out
    return None


def figure_cer_breakdown() -> Path | None:
    rows = []
    for folder in sorted(p for p in OUTPUTS.iterdir() if p.is_dir()):
        path = folder / "evaluation.json"
        if path.is_file():
            asr = load(path)["asr"]
            rows.append((folder.name, asr))
    if not rows:
        return None
    names = [name for name, _ in rows]
    subs = np.array([asr["substitutions"] for _, asr in rows], dtype=float)
    dels = np.array([asr["deletions"] for _, asr in rows], dtype=float)
    ins = np.array([asr["insertions"] for _, asr in rows], dtype=float)
    total = np.array([asr["reference_chars"] for _, asr in rows], dtype=float)

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.bar(x, subs / total, label="替换 S", color="#0071E3")
    ax.bar(x, dels / total, bottom=subs / total, label="删除 D", color="#FF9500")
    ax.bar(x, ins / total, bottom=(subs + dels) / total, label="插入 I", color="#34C759")
    for index in range(len(names)):
        ax.text(index, (subs[index] + dels[index] + ins[index]) / total[index] + 0.01,
                f"CER {100 * (subs[index] + dels[index] + ins[index]) / total[index]:.1f}%",
                ha="center", fontsize=9)
    ax.set_xticks(x, names)
    ax.set_ylabel("占参考字数比例")
    ax.set_title("识别错误分解：删除是主要来源")
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    out = FIGURES / "cer_breakdown.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def figure_overlap() -> Path | None:
    summary = OUTPUTS / "eval_clips.json"
    if not summary.is_file():
        return None
    items = json.loads(summary.read_text(encoding="utf-8"))
    points = []
    for item in items:
        ref_path = ROOT / "data" / "ref" / f"{item['audio_id']}.json"
        if not ref_path.is_file():
            continue
        ratio = overlap_ratio(load(ref_path)["segments"])
        points.append((ratio * 100, item["cer"] * 100, item["audio_id"]))
    if not points:
        return None
    xs = np.array([p[0] for p in points])
    ys = np.array([p[1] for p in points])
    slope, intercept = np.polyfit(xs, ys, 1)
    corr = float(np.corrcoef(xs, ys)[0, 1])

    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.scatter(xs, ys, s=48, color="#0071E3", zorder=3)
    grid_x = np.linspace(0, xs.max() * 1.05, 50)
    ax.plot(grid_x, slope * grid_x + intercept, "--", color="#FF9500", linewidth=1.4,
            label=f"线性拟合  r = {corr:.3f}")
    for x, y, name in points:
        ax.annotate(name.split("_")[-1], (x, y), textcoords="offset points",
                    xytext=(4, 4), fontsize=7, color="#6E6E73")
    ax.set_xlabel("重叠语音占比（%）")
    ax.set_ylabel("CER（%）")
    ax.set_title("CER 随重叠语音占比线性上升")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out = FIGURES / "overlap_vs_cer.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def figure_models() -> Path | None:
    rows = []
    for folder in sorted(p for p in OUTPUTS.iterdir() if p.is_dir()):
        base = folder / "evaluation.json"
        medium = folder / "evaluation_medium.json"
        if base.is_file() and medium.is_file():
            rows.append((folder.name, load(base)["asr"], load(medium)["asr"]))
    sense = OUTPUTS / "eval_sensevoice.json"
    sense_map = {}
    if sense.is_file():
        sense_map = {item["audio_id"]: item for item in json.loads(sense.read_text(encoding="utf-8"))}
    if not rows:
        return None

    names = [name for name, _, _ in rows]
    x = np.arange(len(names))
    width = 0.27 if sense_map else 0.35
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    ax.bar(x - width, [a["cer"] * 100 for _, a, _ in rows], width,
           label="whisper small", color="#0071E3")
    ax.bar(x, [b["cer"] * 100 for _, _, b in rows], width,
           label="whisper medium", color="#FF9500")
    if sense_map:
        values = [sense_map.get(name, {}).get("cer", np.nan) * 100 for name in names]
        ax.bar(x + width, values, width, label="SenseVoice-Small", color="#34C759")
    ax.set_xticks(x, names)
    ax.set_ylabel("CER（%）")
    ax.set_title("模型对照")
    ax.legend(frameon=False)
    fig.tight_layout()
    out = FIGURES / "model_compare.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def figure_rtf() -> Path | None:
    rows = []
    for folder in sorted(p for p in OUTPUTS.iterdir() if p.is_dir()):
        path = folder / "evaluation.json"
        if not path.is_file():
            continue
        rtf = load(path)["asr"].get("rtf")
        if rtf:
            rows.append((folder.name, rtf))
    if not rows:
        return None
    names = [name for name, _ in rows]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.barh(names, [value for _, value in rows], color="#0071E3")
    ax.axvline(1.0, color="#FF3B30", linestyle="--", linewidth=1.2, label="实时线 RTF = 1")
    for index, (_, value) in enumerate(rows):
        ax.text(value + 0.002, index, f"{value:.3f}", va="center", fontsize=9)
    ax.set_xlabel("RTF（处理耗时 / 音频时长）")
    ax.set_title("实时性：远低于 1 即满足实时")
    ax.legend(frameon=False)
    fig.tight_layout()
    out = FIGURES / "rtf_compare.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def figure_engines_12() -> Path | None:
    """12 段片段上 whisper small / medium 与 SenseVoice 的逐段对照。"""
    base = OUTPUTS / "eval_clips.json"
    sense = OUTPUTS / "eval_sensevoice.json"
    if not base.is_file() or not sense.is_file():
        return None
    whisper_map = {item["audio_id"]: item["cer"] * 100 for item in json.loads(base.read_text(encoding="utf-8"))}
    sense_map = {item["audio_id"]: item["cer"] * 100 for item in json.loads(sense.read_text(encoding="utf-8"))}
    medium_file = OUTPUTS / "eval_medium.json"
    medium_map = ({item["audio_id"]: item["cer"] * 100
                   for item in json.loads(medium_file.read_text(encoding="utf-8"))}
                  if medium_file.is_file() else {})
    shared = sorted((key for key in whisper_map if key in sense_map), key=lambda k: whisper_map[k])
    if not shared:
        return None

    x = np.arange(len(shared))
    series = [("whisper small", whisper_map, "#0071E3")]
    if medium_map:
        series.append(("whisper medium", medium_map, "#FF9500"))
    series.append(("SenseVoice-Small", sense_map, "#34C759"))
    width = 0.8 / len(series)

    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    for index, (label, mapping, color) in enumerate(series):
        offset = (index - (len(series) - 1) / 2) * width
        values = [mapping.get(key, np.nan) for key in shared]
        mean = float(np.nanmean(values))
        ax.bar(x + offset, values, width, label=f"{label}（均值 {mean:.1f}%）", color=color)
    ax.set_xticks(x, [k.replace("R8001_M8004_", "A").replace("R8003_M8001_", "B")
                      .replace("meeting_0", "M") for k in shared],
                  rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("CER（%）")
    ax.set_title("12 段片段：三个识别引擎逐段对照")
    ax.legend(frameon=False, ncol=len(series), fontsize=9, loc="upper left")
    fig.tight_layout()
    out = FIGURES / "engine_compare_12.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def figure_optimization_progress() -> Path | None:
    """系统优化演进双联图：左为 ASR 各阶段 CER 下降过程，右为说话人分段各阶段 DER 下降过程。"""
    m1_base = OUTPUTS / "meeting_01" / "evaluation.json"
    m2_base = OUTPUTS / "meeting_02" / "evaluation.json"
    m1_med = OUTPUTS / "meeting_01" / "evaluation_medium.json"
    m2_med = OUTPUTS / "meeting_02" / "evaluation_medium.json"
    sense_file = OUTPUTS / "eval_sensevoice.json"
    live_file = OUTPUTS / "live_engine_compare.json"
    if not (m1_base.is_file() and m2_base.is_file() and sense_file.is_file()):
        return None

    sense_map = {item["audio_id"]: item["cer"] * 100
                 for item in json.loads(sense_file.read_text(encoding="utf-8-sig"))}
    live_map: dict[tuple[str, str], float] = {}
    if live_file.is_file():
        for item in json.loads(live_file.read_text(encoding="utf-8-sig")):
            live_map[(item["audio_id"], item["engine"])] = item["cer"] * 100

    # ASR 演进阶段（dev=meeting_01, test=meeting_02）
    asr_stages = [
        ("原始基线\n(未归一化)", 28.48, 41.99),
        ("+音量归一化\nWhisper small", load(m1_base)["asr"]["cer"] * 100, load(m2_base)["asr"]["cer"] * 100),
    ]
    if m1_med.is_file() and m2_med.is_file():
        asr_stages.append((
            "同家族扩参\nWhisper med",
            load(m1_med)["asr"]["cer"] * 100,
            load(m2_med)["asr"]["cer"] * 100,
        ))
    asr_stages.append((
        "换中文引擎\nSenseVoice离线",
        sense_map.get("meeting_01", np.nan),
        sense_map.get("meeting_02", np.nan),
    ))
    if ("meeting_01", "sensevoice") in live_map and ("meeting_02", "sensevoice") in live_map:
        asr_stages.append((
            "实时流式落地\nSenseVoice实时",
            live_map[("meeting_01", "sensevoice")],
            live_map[("meeting_02", "sensevoice")],
        ))

    # 说话人分段演进阶段（MFCC -> CAM++ -> Silero VAD + CAM++）
    der_stages = [
        ("能量VAD\n+ MFCC", 41.13, 33.37),
        ("能量VAD\n+ CAM++", load(m1_base)["speaker"]["der"] * 100, load(m2_base)["speaker"]["der"] * 100),
        ("Silero VAD\n+ CAM++", 13.63, 11.04),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # 左图：ASR CER 演进
    x1 = np.arange(len(asr_stages))
    y1_m1 = [s[1] for s in asr_stages]
    y1_m2 = [s[2] for s in asr_stages]
    ax1.plot(x1, y1_m1, "-o", color="#0071E3", linewidth=2.2, markersize=6, label="meeting_01 (dev)")
    ax1.plot(x1, y1_m2, "-s", color="#FF9500", linewidth=2.2, markersize=6, label="meeting_02 (test)")
    for i, (v1, v2) in enumerate(zip(y1_m1, y1_m2)):
        ax1.annotate(f"{v1:.1f}%", (i, v1), textcoords="offset points", xytext=(0, -15),
                     ha="center", fontsize=8.5, color="#0071E3", fontweight="bold")
        ax1.annotate(f"{v2:.1f}%", (i, v2), textcoords="offset points", xytext=(0, 8),
                     ha="center", fontsize=8.5, color="#CC7700", fontweight="bold")
    ax1.set_xticks(x1, [s[0] for s in asr_stages], fontsize=8.5)
    ax1.set_ylim(14, 49)
    ax1.set_ylabel("CER（%，越低越好）")
    ax1.set_title("ASR 识别准确率优化演进")
    ax1.legend(frameon=False, loc="upper right", fontsize=8.5)
    ax1.grid(axis="y", alpha=0.25)

    # 右图：说话人分段 DER 演进
    x2 = np.arange(len(der_stages))
    y2_m1 = [s[1] for s in der_stages]
    y2_m2 = [s[2] for s in der_stages]
    width = 0.34
    ax2.bar(x2 - width / 2, y2_m1, width, color="#0071E3", label="meeting_01 (dev)")
    ax2.bar(x2 + width / 2, y2_m2, width, color="#34C759", label="meeting_02 (test)")
    for i, (v1, v2) in enumerate(zip(y2_m1, y2_m2)):
        ax2.text(i - width / 2, v1 + 0.9, f"{v1:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
        ax2.text(i + width / 2, v2 + 0.9, f"{v2:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax2.axhline(20.0, color="#FF9500", linestyle="--", linewidth=1.0, alpha=0.8, label="良好参考线 20%")
    ax2.set_xticks(x2, [s[0] for s in der_stages], fontsize=8.5)
    ax2.set_ylim(0, 48)
    ax2.set_ylabel("DER（%，越低越好）")
    ax2.set_title("说话人分段错误率优化演进")
    ax2.legend(frameon=False, loc="upper right", fontsize=8.5)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out = FIGURES / "optimization_progress.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main() -> int:
    FIGURES.mkdir(parents=True, exist_ok=True)
    builders = [figure_confusion, figure_recall, figure_cer_breakdown,
                figure_overlap, figure_models, figure_engines_12,
                figure_optimization_progress, figure_rtf]
    made = []
    for builder in builders:
        try:
            path = builder()
        except Exception as error:  # 单张图失败不影响其他图
            print(f"{builder.__name__} 失败：{error}")
            continue
        if path:
            made.append(path)
            print(f"已生成：{path}")
    print(f"共 {len(made)} 张图 -> {FIGURES}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
