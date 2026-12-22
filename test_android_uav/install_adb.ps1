<#
.SYNOPSIS
  Tải nhanh Android Platform-Tools chính chủ từ Google (adb.exe ~6 MB) vào test_android_uav\platform-tools\
  để cắm cáp USB điện thoại Android mà không cần cài Android Studio.
#>
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$ZipPath = Join-Path $Root "platform-tools-latest-windows.zip"
$DestDir = Join-Path $Root "platform-tools"

if (Test-Path (Join-Path $DestDir "adb.exe")) {
    Write-Host "[OK] Đã có sẵn adb.exe tại $DestDir" -ForegroundColor Green
    & (Join-Path $DestDir "adb.exe") version
    exit 0
}

Write-Host "[1/2] Đang tải Android Platform-Tools từ Google..." -ForegroundColor Cyan
Invoke-WebRequest -Uri "https://dl.google.com/android/repository/platform-tools-latest-windows.zip" -OutFile $ZipPath

Write-Host "[2/2] Giải nén vào $DestDir..." -ForegroundColor Cyan
Expand-Archive -Path $ZipPath -DestinationPath $Root -Force
Remove-Item $ZipPath -Force

if (Test-Path (Join-Path $DestDir "adb.exe")) {
    Write-Host "[OK] Cài đặt adb.exe thành công! Bây giờ bạn có thể cắm cáp USB Android và chạy: .\start_android_test.ps1 -Usb" -ForegroundColor Green
    & (Join-Path $DestDir "adb.exe") version
}
