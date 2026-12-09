$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

function Resolve-Python {
    $candidates = @(
        $env:APP_PY,
        $env:MEETING_PY,
        (Join-Path $root ".venv\Scripts\python.exe"),
        $env:LIVE_PY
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
    throw "未找到 Python 解释器。请先创建 .venv，或设置环境变量 APP_PY / MEETING_PY / LIVE_PY。"
}

$py = Resolve-Python
if (-not $env:LIVE_PY) {
    $env:LIVE_PY = $py
}

Write-Host "使用解释器：$py"
Write-Host "会议纪要助手：http://localhost:8501"
Write-Host "侧边栏切换「直播台 / 回听台」。"
Write-Host "采集与识别解释器取环境变量 LIVE_PY（默认与当前 Streamlit 解释器一致）。"
& $py -m streamlit run (Join-Path $root "home.py")
