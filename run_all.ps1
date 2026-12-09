$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

function Resolve-Python {
    $candidates = @(
        $env:MEETING_PY,
        $env:LIVE_PY,
        (Join-Path $root ".venv\Scripts\python.exe")
    )
    foreach ($candidate in $candidates) {
        if ($candidate -and (Test-Path -LiteralPath $candidate)) {
            return (Resolve-Path -LiteralPath $candidate).Path
        }
    }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }
    throw "未找到 Python 解释器。请先创建 .venv，或设置环境变量 MEETING_PY / LIVE_PY。"
}

$py = Resolve-Python
Write-Host "使用解释器：$py"

$configPath = Join-Path $root "config\hotwords.json"
$config = Get-Content -LiteralPath $configPath -Raw -Encoding UTF8 | ConvertFrom-Json

# 说话人分段优先用神经说话人嵌入（CAM++）；模型不在本地时退回 MFCC
$embeddingModel = Join-Path $root "models\speaker\3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
$speakerArgs = @("--num-speakers", "3")
if (Test-Path -LiteralPath $embeddingModel) {
    $speakerArgs += @("--backend", "onnx", "--embedding-model", $embeddingModel)
    Write-Host "说话人特征后端：onnx（CAM++）"
} else {
    Write-Host "说话人特征后端：mfcc（未找到 ONNX 模型，结果会明显变差）"
}

foreach ($id in @("meeting_01", "meeting_02")) {
    $out = Join-Path $root "outputs\$id"
    New-Item -ItemType Directory -Force -Path $out | Out-Null
    $entry = $config.$id
    $hotwords = ($entry.hotwords -join ",")
    $terms = ($entry.terms -join ",")
    $nearTerms = if ($entry.near_terms) { ($entry.near_terms -join ",") } else { "" }

    $confusionPairs = @()
    foreach ($prop in $entry.confusions.PSObject.Properties) {
        $confusionPairs += ($prop.Name + "=" + ($prop.Value -join "|"))
    }
    $confusions = ($confusionPairs -join ",")

    Write-Host "== $id baseline =="
    & $py transcribe.py --audio "data\raw\$id.wav" --model small --language zh --output "$out\transcript.json"
    & $py speaker_attribution.py --transcript "$out\transcript.json" @speakerArgs --output "$out\transcript_with_speaker.json" --turns-output "$out\diarization.json"
    & $py minutes.py --transcript "$out\transcript_with_speaker.json" --output "$out\minutes.json"
    & $py evaluate.py --transcript "$out\transcript_with_speaker.json" --reference "data\ref\$id.json" --turns "$out\diarization.json" --output "$out\evaluation.json"

    Write-Host "== $id hotwords =="
    & $py transcribe.py --audio "data\raw\$id.wav" --model small --language zh --hotwords $hotwords --output "$out\transcript_hotword.json"
    & $py speaker_attribution.py --transcript "$out\transcript_hotword.json" @speakerArgs --output "$out\transcript_hotword_with_speaker.json" --turns-output "$out\diarization_hotword.json"
    & $py evaluate.py --transcript "$out\transcript_hotword_with_speaker.json" --reference "data\ref\$id.json" --turns "$out\diarization_hotword.json" --output "$out\evaluation_hotword.json"
    $hotwordArgs = @(
        "hotword_report.py",
        "--a", "$out\transcript.json",
        "--b", "$out\transcript_hotword.json",
        "--reference", "data\ref\$id.json",
        "--terms", $terms,
        "--confusions", $confusions,
        "--output", "$out\hotword_report.json"
    )
    if ($nearTerms) {
        $hotwordArgs += @("--near-terms", $nearTerms)
    }
    & $py @hotwordArgs

    Write-Host "== $id medium =="
    & $py transcribe.py --audio "data\raw\$id.wav" --model medium --language zh --output "$out\transcript_medium.json"
    & $py evaluate.py --transcript "$out\transcript_medium.json" --reference "data\ref\$id.json" --output "$out\evaluation_medium.json"
}

Write-Host "== report =="
& $py build_report.py

# 纪要专用案例：这段有明确的决定、待办与截止时间，可支撑待办字段核对
Write-Host "== meeting_03 纪要案例 =="
$case03 = Join-Path $root "outputs\meeting_03"
New-Item -ItemType Directory -Force -Path $case03 | Out-Null
$wav03 = Join-Path $root "data\raw\meeting_03.wav"
$ref03 = Join-Path $root "data\ref\meeting_03.json"
if ((Test-Path -LiteralPath $wav03) -and (Test-Path -LiteralPath $ref03)) {
    & $py transcribe.py --audio "data\raw\meeting_03.wav" --model small --language zh --output "$case03\transcript.json"
    $spk03 = @("--num-speakers", "4")
    if (Test-Path -LiteralPath $embeddingModel) {
        $spk03 += @("--backend", "onnx", "--embedding-model", $embeddingModel)
    }
    & $py speaker_attribution.py --transcript "$case03\transcript.json" @spk03 `
        --output "$case03\transcript_with_speaker.json" --turns-output "$case03\diarization.json"
    & $py evaluate.py --transcript "$case03\transcript_with_speaker.json" `
        --reference "data\ref\meeting_03.json" --turns "$case03\diarization.json" `
        --output "$case03\evaluation.json"
} else {
    Write-Host "跳过 meeting_03：缺少音频或人工参考"
}

# 课程要求的纪要 A/B：同一转录、同一模型，只改「是否要求来源编号」
Write-Host "== 纪要 A/B =="
if (-not (Test-Path (Join-Path $root "config\llm.local.json")) -and -not $env:LLM_API_KEY) {
    Write-Host "提示：未配置大模型 key，纪要会退回规则版，A/B 对照将失去意义"
}
$reuseMinutes = ($env:MEETING_REUSE_MINUTES -eq "1")
if ($reuseMinutes) {
    Write-Host "复用已保存的 minutes_*.json，不重新请求大模型"
}
$minuteJobs = @()
foreach ($id in @("meeting_01", "meeting_02")) {
    $out = Join-Path $root "outputs\$id"
    $tr = Join-Path $out "transcript_with_speaker.json"
    if (-not (Test-Path -LiteralPath $tr)) { continue }
    foreach ($mode in @("general", "sourced")) {
        $target = "$out\minutes_$mode.json"
        if ($reuseMinutes -and (Test-Path -LiteralPath $target)) { continue }
        & $py minutes.py --transcript $tr --mode api --prompt-mode $mode --output $target
    }
    $minuteJobs += "A-$id=$out\minutes_general.json"
    $minuteJobs += "B-$id=$out\minutes_sourced.json"
}
$tr03 = Join-Path $case03 "transcript_with_speaker.json"
if (Test-Path -LiteralPath $tr03) {
    foreach ($mode in @("general", "sourced")) {
        $target = "$case03\minutes_$mode.json"
        if ($reuseMinutes -and (Test-Path -LiteralPath $target)) { continue }
        & $py minutes.py --transcript $tr03 --mode api --prompt-mode $mode --output $target
    }
    $minuteJobs += "A-meeting_03=$case03\minutes_general.json"
    $minuteJobs += "B-meeting_03=$case03\minutes_sourced.json"
}
if ($minuteJobs.Count -gt 0) {
    & $py minutes_eval.py --ab $minuteJobs
    if ($LASTEXITCODE -ne 0) {
        Write-Host "警告：纪要评价未全部完成（退出码 $LASTEXITCODE），检查 data/ref/minutes_*.json 是否齐全"
    }
}

Write-Host "== figures =="
& $py make_figures.py

Write-Host "Done. Outputs: outputs/meeting_01, outputs/meeting_02, outputs/meeting_03, outputs/figures."
