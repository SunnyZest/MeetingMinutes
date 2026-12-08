$ErrorActionPreference = "Stop"
$py = "D:\Python_\python\python.exe"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

Write-Host "会议纪要助手：http://localhost:8501"
Write-Host "侧边栏切换「直播台 / 回听台」。"
Write-Host "采集与识别由直播台的「开始录音」拉起，解释器取环境变量 LIVE_PY，"
Write-Host "默认 D:\miniconda3\envs\yolov8\python.exe"
& $py -m streamlit run (Join-Path $root "home.py")
