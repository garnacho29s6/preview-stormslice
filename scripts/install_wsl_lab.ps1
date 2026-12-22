# StormSlice-5G Official WSL2 Feature & Runtime Installer (Safe /norestart)
$ErrorActionPreference = "Continue"
$logDir = "d:\01.Hackathon\stormslice-5g\logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$logFile = Join-Path $logDir "wsl_setup.log"

Start-Transcript -Path $logFile -Force | Out-Null
Write-Host "=== [1/4] Enabling Microsoft-Windows-Subsystem-Linux ==="
dism.exe /online /enable-feature /featurename:Microsoft-Windows-Subsystem-Linux /all /norestart
$rc1 = $LASTEXITCODE
Write-Host "DISM_WSL_EXIT=$rc1"

Write-Host "=== [2/4] Enabling VirtualMachinePlatform ==="
dism.exe /online /enable-feature /featurename:VirtualMachinePlatform /all /norestart
$rc2 = $LASTEXITCODE
Write-Host "DISM_VMP_EXIT=$rc2"

Write-Host "=== [3/4] Installing latest Microsoft.WSL via winget ==="
winget install --id Microsoft.WSL --accept-package-agreements --accept-source-agreements --disable-interactivity
$rc3 = $LASTEXITCODE
Write-Host "WINGET_WSL_EXIT=$rc3"

Write-Host "=== [4/4] Checking WSL status ==="
wsl --status
Write-Host "WSL_STATUS_EXIT=$LASTEXITCODE"

if ($rc1 -eq 3010 -or $rc2 -eq 3010) {
    Write-Host "REBOOT_REQUIRED=True"
} else {
    Write-Host "REBOOT_REQUIRED=False"
}
Stop-Transcript | Out-Null
