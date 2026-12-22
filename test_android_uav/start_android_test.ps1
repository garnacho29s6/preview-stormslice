<#
.SYNOPSIS
  1-Click Launcher cho thư mục kiểm thử Android & Video UAV (StormSlice-5G).
.EXAMPLE
  .\start_android_test.ps1          # Chế độ Wi-Fi / Hotspot (tự bật HTTPS để Android cho quyền Camera + GPS)
  .\start_android_test.ps1 -Usb     # Chế độ cắm cáp USB (tự chạy adb reverse -> http://127.0.0.1:8766/mobile, 0 cảnh báo SSL)
#>
param(
    [switch]$Usb,
    [int]$Port = 8766
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

if ($Usb) {
    $LocalAdb = Join-Path $Root "platform-tools\adb.exe"
    $AdbCmd = if (Test-Path $LocalAdb) { $LocalAdb } elseif (Get-Command adb -ErrorAction SilentlyContinue) { (Get-Command adb).Source } else { $null }

    if (-not $AdbCmd) {
        Write-Host "[!] Chưa tìm thấy adb.exe. Hãy chạy .\install_adb.ps1 để tải nhanh bộ Android Platform-Tools (~6 MB), hoặc chạy chế độ Wi-Fi không cần USB: .\start_android_test.ps1" -ForegroundColor Yellow
        exit 1
    }

    Write-Host "[1/2] Đang dò điện thoại Android qua USB và bật adb reverse tcp:$Port..." -ForegroundColor Cyan
    & $AdbCmd devices -l
    & $AdbCmd reverse "tcp:$Port" "tcp:$Port"
    Write-Host "[2/2] Khởi chạy máy chủ HTTP cho USB ADB (mở trên Android: http://127.0.0.1:$Port/mobile)..." -ForegroundColor Green
    python "$Root\server.py" --host 0.0.0.0 --port $Port
} else {
    Write-Host "[1/1] Khởi chạy máy chủ HTTPS tự ký cho Android Wi-Fi / Hotspot (Camera + GPS + IP thật)..." -ForegroundColor Green
    Write-Host "      Lưu ý: Nếu điện thoại không vào được, hãy đảm bảo cùng mạng Wi-Fi/Hotspot và mở cổng $Port trên Windows Firewall." -ForegroundColor DarkGray
    python "$Root\server.py" --host 0.0.0.0 --port $Port --https
}
