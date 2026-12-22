# StormSlice-5G 1-Click Launcher (WSL2 Dockerd + 15-Container Open5GS 5G SA + FastAPI Console)
$env:WSL_UTF8 = "1"
Write-Host "[1/3] Starting Docker daemon inside WSL2 StormSlice5G..."
Start-Process -WindowStyle Hidden wsl.exe -ArgumentList "-d StormSlice5G -u root -- dockerd"
Start-Sleep -Seconds 3

Write-Host "[2/3] Booting & verifying 15-container Open5GS 2.7.2 + UERANSIM 3.2.6 5G SA lab..."
wsl -d StormSlice5G -u root -- python3 /mnt/d/01.Hackathon/stormslice-5g/infra/open5gs-lab/verify_5g_lab.py

Write-Host "[3/3] Starting StormSlice-5G FastAPI Console on http://127.0.0.1:8765 ..."
Set-Location "d:\01.Hackathon\stormslice-5g"
python server.py --port 8765
