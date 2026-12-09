"""对 data/audio_manifest.csv 里的片段批量跑「转录 → 说话人分段 → 评价」。

用法：
    ./.venv/Scripts/python.exe eval_clips.py --split test
    ./.venv/Scripts/python.exe eval_clips.py --ids R8001_M8004_0120,R8003_M8001_0540

每条的说话人数取参考里实际出现的个数（AliMeeting 这几场是 4 人，
但 0–60 秒窗口只有 3 人说话，所以按窗口真实人数给 k 才公平）。
结果写到 outputs/eval_clips.json 并在终端打印汇总。
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = Path(sys.executable)
MANIFEST = ROOT / "data" / "audio_manifest.csv"
OUT_DIR = ROOT / "outputs" / "clip_eval"
SUMMARY = ROOT / "outputs" / "eval_clips.json"
EMBEDDING = ROOT / "models" / "speaker" / "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"


def run(cmd: list[str]) -> str:
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[:3])} 失败：{result.stderr[-400:]}")
    return result.stdout


def speaker_count(reference: dict) -> int:
    return len({seg["speaker"] for seg in reference.get("segments", [])})


def main() -> int:
    parser = argparse.ArgumentParser(description="批量评测片段")
    parser.add_argument("--split", default=None, help="只跑某个 split")
    parser.add_argument("--ids", default=None, help="逗号分隔的 audio_id")
    parser.add_argument("--model", default="small")
    args = parser.parse_args()

    with MANIFEST.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if args.ids:
        wanted = {item.strip() for item in args.ids.split(",")}
        rows = [row for row in rows if row["audio_id"] in wanted]
    elif args.split:
        rows = [row for row in rows if row["split"] == args.split]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for row in rows:
        audio_id = row["audio_id"]
        audio = ROOT / "data" / "raw" / f"{audio_id}.wav"
        ref = ROOT / "data" / "ref" / f"{audio_id}.json"
        if not audio.is_file() or not ref.is_file():
            print(f"跳过 {audio_id}（缺文件）")
            continue
        reference = json.loads(ref.read_text(encoding="utf-8"))
        k = speaker_count(reference)

        transcript = OUT_DIR / f"{audio_id}_transcript.json"
        diarized = OUT_DIR / f"{audio_id}_speaker.json"
        turns = OUT_DIR / f"{audio_id}_turns.json"
        evaluation = OUT_DIR / f"{audio_id}_eval.json"

        run([str(PY), str(ROOT / "transcribe.py"), "--audio", str(audio),
             "--model", args.model, "--language", "zh", "--output", str(transcript)])
        speaker_cmd = [str(PY), str(ROOT / "speaker_attribution.py"),
                       "--transcript", str(transcript), "--num-speakers", str(k),
                       "--output", str(diarized), "--turns-output", str(turns)]
        if EMBEDDING.is_file():
            speaker_cmd += ["--backend", "onnx", "--embedding-model", str(EMBEDDING)]
        run(speaker_cmd)
        run([str(PY), str(ROOT / "evaluate.py"), "--transcript", str(diarized),
             "--reference", str(ref), "--turns", str(turns), "--output", str(evaluation)])

        data = json.loads(evaluation.read_text(encoding="utf-8"))
        asr = data["asr"]
        spk = data["speaker"]
        item = {
            "audio_id": audio_id,
            "split": row["split"],
            "speakers": k,
            "cer": asr["cer"],
            "substitutions": asr["substitutions"],
            "deletions": asr["deletions"],
            "insertions": asr["insertions"],
            "reference_chars": asr["reference_chars"],
            "turn_accuracy": spk.get("accuracy"),
            "duration_weighted": spk.get("duration_weighted_accuracy"),
            "der": spk.get("der"),
            "rtf": asr.get("rtf"),
        }
        results.append(item)
        print(f"{audio_id}  k={k}  CER {item['cer']*100:.2f}%  "
              f"轮次 {item['turn_accuracy']*100:.2f}%  加权 {item['duration_weighted']*100:.2f}%  "
              f"DER {item['der']*100:.2f}%")

    if results:
        SUMMARY.parent.mkdir(parents=True, exist_ok=True)
        SUMMARY.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        cers = sorted(item["cer"] for item in results)
        ders = sorted(item["der"] for item in results)
        print("\n汇总")
        print(f"  片段数 {len(results)}")
        print(f"  CER  中位数 {cers[len(cers)//2]*100:.2f}%  "
              f"范围 {cers[0]*100:.2f}% ~ {cers[-1]*100:.2f}%  "
              f"均值 {sum(cers)/len(cers)*100:.2f}%")
        print(f"  DER  中位数 {ders[len(ders)//2]*100:.2f}%  "
              f"范围 {ders[0]*100:.2f}% ~ {ders[-1]*100:.2f}%  "
              f"均值 {sum(ders)/len(ders)*100:.2f}%")
        print(f"已保存：{SUMMARY}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
