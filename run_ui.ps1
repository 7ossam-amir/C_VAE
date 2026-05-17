$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
Write-Host "Starting CVAE Date Generator UI..."
Write-Host ""
Write-Host "Open this URL in your browser:"
Write-Host "http://127.0.0.1:7860"
Write-Host ""
Write-Host "Keep this window open while using the UI."
Write-Host "Press Ctrl+C here to stop the server."
Write-Host ""

try {
    py -3 -m ui.server --host 127.0.0.1 --port 7860
}
catch {
    & "C:\Users\Hossam\Miniconda3\python.exe" -m ui.server --host 127.0.0.1 --port 7860
}

