$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $Root
try {
    & (Join-Path $Root ".venv\Scripts\pyinstaller.exe") --noconfirm --clean (Join-Path $Root "ENoseSignalLab.spec")
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Host "Build selesai: $Root\dist\ENoseSignalLab\ENoseSignalLab.exe"
} finally {
    Pop-Location
}
