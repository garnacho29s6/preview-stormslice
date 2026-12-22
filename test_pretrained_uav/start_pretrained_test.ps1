param([int]$Port = 8767)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

Write-Host "[1/2] Kiểm tra bộ mô hình mã nguồn mở (VisDrone YOLO26s 1344x768 & SeaDronesSee YOLOv8s 960px)..." -ForegroundColor Cyan
python "$Root\download_models.py"

Write-Host "[2/2] Khởi chạy trang test tại http://127.0.0.1:$Port ..." -ForegroundColor Green
python "$Root\server.py" --port $Port
