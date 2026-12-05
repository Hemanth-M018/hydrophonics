$ErrorActionPreference = "Stop"

python -m PyInstaller --noconfirm HydroponicMonitor.spec
if ($LASTEXITCODE -ne 0) {
    throw "Desktop packaging failed with exit code $LASTEXITCODE."
}

Write-Host "Desktop application created at dist\HydroponicMonitor\HydroponicMonitor.exe"
