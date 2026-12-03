"""检查本地数据与模型是否就位，并给出缺失项的获取方式。

用法：
    python prepare_data.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "data" / "audio_manifest.csv"
MODEL_DIR = ROOT / "models"

ALIMEETING_PAGE = "http://www.openslr.org/119/"
ALIMEETING_EVAL = (
    "https://speech-lab-share-data.oss-cn-shanghai.aliyuncs.com/"
    "AliMeeting/openlr/Eval_Ali.tar.gz"
)


def check_manifest() -> tuple[int, int]:
    if not MANIFEST.is_file():
        print(f"[缺失] {MANIFEST}")
        return 0, 0
    with MANIFEST.open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    missing = 0
    for row in rows:
        audio = ROOT / "data" / "raw" / f"{row['audio_id']}.wav"
        reference = ROOT / row["reference"]
        audio_ok = audio.is_file()
        reference_ok = reference.is_file()
        if not (audio_ok and reference_ok):
            missing += 1
        print(
            f"[{'OK' if audio_ok and reference_ok else '缺失'}] {row['audio_id']} "
            f"split={row['split']} audio={audio_ok} reference={reference_ok}"
        )
    return len(rows), missing


def check_models() -> list[str]:
    found = []
    if MODEL_DIR.is_dir():
        found = sorted(p.name for p in MODEL_DIR.glob("models--*"))
    if found:
        for name in found:
            print(f"[OK] 模型缓存 {name}")
    else:
        print("[缺失] models/ 下没有 faster-whisper 缓存")
    return found


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(f"项目目录：{ROOT}")
    print("\n== 数据清单 ==")
    total, missing = check_manifest()
    print("\n== 模型缓存 ==")
    models = check_models()

    print("\n== 获取方式 ==")
    print(f"AliMeeting 页面：{ALIMEETING_PAGE}")
    print(f"Eval 分卷（约 3.42 GB）：{ALIMEETING_EVAL}")
    print("解压后取远场 8 声道音频，按 8 声道均值降混为 16 kHz 单声道。")
    print("faster-whisper 首次运行会自动下载 small 模型到 models/。")

    if total and not missing and models:
        print("\n结论：数据与模型已就位，可以运行 run_all.ps1。")
        return 0
    print("\n结论：还有缺失项，补齐后再运行 run_all.ps1。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
