$ErrorActionPreference = "Stop"
$py = "D:\miniconda3\envs\yolov8\python.exe"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$configPath = Join-Path $root "config\hotwords.json"
$config = Get-Content -LiteralPath $configPath -Raw -Encoding UTF8 | ConvertFrom-Json

foreach ($id in @("meeting_01", "meeting_02")) {
    $out = Join-Path $root "outputs\$id"
    New-Item -ItemType Directory -Force -Path $out | Out-Null
    $entry = $config.$id
    $hotwords = ($entry.hotwords -join ",")
    $terms = ($entry.terms -join ",")

    $confusionPairs = @()
    foreach ($prop in $entry.confusions.PSObject.Properties) {
        $confusionPairs += ($prop.Name + "=" + ($prop.Value -join "|"))
    }
    $confusions = ($confusionPairs -join ",")

    Write-Host "== $id baseline =="
    & $py transcribe.py --audio "data\raw\$id.wav" --model small --language zh --output "$out\transcript.json"
    & $py speaker_attribution.py --transcript "$out\transcript.json" --num-speakers 3 --output "$out\transcript_with_speaker.json" --turns-output "$out\diarization.json"
    & $py minutes.py --transcript "$out\transcript_with_speaker.json" --output "$out\minutes.json"
    & $py evaluate.py --transcript "$out\transcript_with_speaker.json" --reference "data\ref\$id.json" --turns "$out\diarization.json" --output "$out\evaluation.json"

    Write-Host "== $id hotwords =="
    & $py transcribe.py --audio "data\raw\$id.wav" --model small --language zh --hotwords $hotwords --output "$out\transcript_hotword.json"
    & $py speaker_attribution.py --transcript "$out\transcript_hotword.json" --num-speakers 3 --output "$out\transcript_hotword_with_speaker.json" --turns-output "$out\diarization_hotword.json"
    & $py evaluate.py --transcript "$out\transcript_hotword_with_speaker.json" --reference "data\ref\$id.json" --turns "$out\diarization_hotword.json" --output "$out\evaluation_hotword.json"
    & $py hotword_report.py --a "$out\transcript.json" --b "$out\transcript_hotword.json" --reference "data\ref\$id.json" --terms $terms --confusions $confusions --output "$out\hotword_report.json"

    Write-Host "== $id medium =="
    & $py transcribe.py --audio "data\raw\$id.wav" --model medium --language zh --output "$out\transcript_medium.json"
    & $py evaluate.py --transcript "$out\transcript_medium.json" --reference "data\ref\$id.json" --output "$out\evaluation_medium.json"
}

Write-Host "== report =="
& $py build_report.py

Write-Host "Done. Outputs: outputs/meeting_01 and outputs/meeting_02."
