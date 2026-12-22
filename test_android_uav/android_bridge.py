"""Android Device Discovery, ADB USB Reverse Bridge, Real Phone IP/GPS/Battery Reader & TLS Helper.

Supports three connection workflows without forcing a single setup:
1. USB Cable + ADB (`adb reverse tcp:8766 tcp:8766`): Android Chrome opens `http://127.0.0.1:8766/mobile`
   with full Camera + GPS Secure Context and zero SSL warning, plus real hardware telemetry via ADB.
2. Wi-Fi / Hotspot LAN + Auto Self-Signed HTTPS (via OpenSSL): Android Chrome opens
   `https://<laptop-lan-ip>:8766/mobile` without needing ADB or any Android app.
3. IP Webcam / RTSP stream directly from phone IP (`http://<phone-ip>:8080/video`).
"""
from __future__ import annotations

import os
import re
import shutil
import socket
import subprocess
from pathlib import Path
from typing import Any

HARNESS_DIR = Path(__file__).resolve().parent
LOCAL_ADB_PATH = HARNESS_DIR / "platform-tools" / "adb.exe"
CERT_DIR = HARNESS_DIR / "certs"


def find_adb_binary() -> str | None:
    """Locate adb.exe in local harness folder, PATH, or common Android SDK directories."""
    if LOCAL_ADB_PATH.is_file():
        return str(LOCAL_ADB_PATH)
    found = shutil.which("adb")
    if found:
        return found
    candidates = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Android" / "Sdk" / "platform-tools" / "adb.exe",
        Path(os.environ.get("USERPROFILE", "")) / "AppData" / "Local" / "Android" / "Sdk" / "platform-tools" / "adb.exe",
        Path("C:/platform-tools/adb.exe"),
        Path("D:/platform-tools/adb.exe"),
    ]
    for p in candidates:
        if p.is_file():
            return str(p)
    return None


def find_openssl_binary() -> str | None:
    found = shutil.which("openssl")
    if found:
        return found
    candidates = [
        Path(r"D:\01\Anaconda\Library\bin\openssl.exe"),
        Path(r"C:\Program Files\Git\usr\bin\openssl.exe"),
        Path(r"C:\Program Files\OpenSSL-Win64\bin\openssl.exe"),
    ]
    for p in candidates:
        if p.is_file():
            return str(p)
    return None


def get_laptop_lan_ips() -> list[str]:
    """Return non-loopback IPv4 addresses on this host, prioritizing Wi-Fi/LAN subnets."""
    ips: list[str] = []
    # Primary outbound interface probe (no packets actually sent)
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            primary = s.getsockname()[0]
            if primary and not primary.startswith("127."):
                ips.append(primary)
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = str(info[4][0])
            if ip and not ip.startswith(("127.", "169.254.")) and ip not in ips:
                ips.append(ip)
    except OSError:
        pass
    return ips or ["127.0.0.1"]


def ensure_self_signed_cert(lan_ips: list[str] | None = None) -> tuple[Path, Path] | None:
    """Generate a self-signed SAN certificate via OpenSSL so Android Chrome allows Camera & GPS over Wi-Fi."""
    openssl = find_openssl_binary()
    if not openssl:
        return None
    CERT_DIR.mkdir(parents=True, exist_ok=True)
    cert_path = CERT_DIR / "stormslice_test_cert.pem"
    key_path = CERT_DIR / "stormslice_test_key.pem"
    cfg_path = CERT_DIR / "openssl_san.cnf"

    ips = lan_ips or get_laptop_lan_ips()
    san_entries = ["DNS:localhost", "IP:127.0.0.1"]
    for ip in ips:
        entry = f"IP:{ip}"
        if entry not in san_entries:
            san_entries.append(entry)

    cfg_text = (
        "[req]\n"
        "default_bits = 2048\n"
        "prompt = no\n"
        "default_md = sha256\n"
        "x509_extensions = v3_req\n"
        "distinguished_name = dn\n\n"
        "[dn]\n"
        "CN = StormSlice-5G Android Field Test\n\n"
        "[v3_req]\n"
        "subjectAltName = " + ", ".join(san_entries) + "\n"
    )
    # Regenerate whenever SAN IP list changes or cert missing
    need_regen = not (cert_path.is_file() and key_path.is_file())
    if not need_regen and cfg_path.is_file():
        if cfg_path.read_text(encoding="utf-8") != cfg_text:
            need_regen = True
    if not need_regen:
        return cert_path, key_path

    cfg_path.write_text(cfg_text, encoding="utf-8")
    res = subprocess.run(
        [
            openssl, "req", "-x509", "-nodes", "-days", "30",
            "-newkey", "rsa:2048",
            "-keyout", str(key_path),
            "-out", str(cert_path),
            "-config", str(cfg_path),
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if res.returncode == 0 and cert_path.is_file() and key_path.is_file():
        return cert_path, key_path
    return None


def _run_adb(args: list[str], serial: str | None = None, timeout: int = 8) -> subprocess.CompletedProcess | None:
    adb = find_adb_binary()
    if not adb:
        return None
    cmd = [adb]
    if serial:
        cmd += ["-s", serial]
    cmd += args
    try:
        return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except Exception:
        return None


def list_adb_devices() -> dict[str, Any]:
    """List USB/wireless ADB Android devices and probe real model, IP, battery, and GPS fix."""
    adb = find_adb_binary()
    if not adb:
        return {
            "adbAvailable": False,
            "adbPath": None,
            "devices": [],
            "hint": "Chưa có adb.exe — có thể chạy qua Wi-Fi HTTPS ngay hoặc chạy install_adb.ps1 để dùng cáp USB.",
        }

    res = _run_adb(["devices", "-l"], timeout=6)
    if res is None or res.returncode != 0:
        return {"adbAvailable": True, "adbPath": adb, "devices": [], "error": res.stderr.strip() if res else "ADB error"}

    devices: list[dict[str, Any]] = []
    for line in res.stdout.splitlines()[1:]:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        serial, state = parts[0], parts[1]
        info: dict[str, Any] = {"serial": serial, "state": state}
        if state == "device":
            info.update(inspect_android_device(serial))
        devices.append(info)

    return {"adbAvailable": True, "adbPath": adb, "devices": devices}


def inspect_android_device(serial: str) -> dict[str, Any]:
    """Read Android model, OS version, real Wi-Fi/cellular IPs, battery %, and last known hardware GPS."""
    model_r = _run_adb(["shell", "getprop", "ro.product.model"], serial=serial)
    brand_r = _run_adb(["shell", "getprop", "ro.product.manufacturer"], serial=serial)
    ver_r = _run_adb(["shell", "getprop", "ro.build.version.release"], serial=serial)
    ip_r = _run_adb(["shell", "ip", "-4", "addr"], serial=serial)
    bat_r = _run_adb(["shell", "dumpsys", "battery"], serial=serial)
    loc_r = _run_adb(["shell", "dumpsys", "location"], serial=serial, timeout=10)

    ips: dict[str, str] = {}
    if ip_r and ip_r.returncode == 0:
        cur_iface = None
        for ln in ip_r.stdout.splitlines():
            m_if = re.match(r"^\d+:\s+([^:@]+)", ln)
            if m_if:
                cur_iface = m_if.group(1).strip()
            m_ip = re.search(r"inet (\d+\.\d+\.\d+\.\d+)/", ln)
            if m_ip and cur_iface and cur_iface != "lo":
                ips[cur_iface] = m_ip.group(1)

    battery_pct = None
    if bat_r and bat_r.returncode == 0:
        m_bat = re.search(r"level:\s*(\d+)", bat_r.stdout)
        if m_bat:
            battery_pct = int(m_bat.group(1))

    # Parse Android dumpsys location last-known GPS fix (e.g. Location[gps 21.028511,105.804817 hAcc=5.0 ...])
    gps_fix = None
    if loc_r and loc_r.returncode == 0:
        m_loc = re.search(
            r"Location\[(?:gps|fused|network)\s+(-?\d+\.\d+),(-?\d+\.\d+)(?:[^\]]*hAcc=(\d+(?:\.\d+)?))?(?:[^\]]*alt=(-?\d+(?:\.\d+)?))?",
            loc_r.stdout,
        )
        if m_loc:
            gps_fix = {
                "lat": float(m_loc.group(1)),
                "lon": float(m_loc.group(2)),
                "accuracyM": float(m_loc.group(3)) if m_loc.group(3) else 10.0,
                "altitudeM": float(m_loc.group(4)) if m_loc.group(4) else None,
                "source": "ADB_DUMPSYS_LOCATION",
            }

    primary_ip = ips.get("wlan0") or next(iter(ips.values()), None)
    return {
        "brand": brand_r.stdout.strip() if brand_r else "",
        "model": model_r.stdout.strip() if model_r else "",
        "androidVersion": ver_r.stdout.strip() if ver_r else "",
        "interfaces": ips,
        "primaryIp": primary_ip,
        "batteryPct": battery_pct,
        "adbGpsFix": gps_fix,
    }


def setup_adb_reverse(port: int = 8766, serial: str | None = None) -> dict[str, Any]:
    """Run `adb reverse tcp:<port> tcp:<port>` so USB-plugged Android opens http://127.0.0.1:<port>/mobile."""
    adb = find_adb_binary()
    if not adb:
        return {"ok": False, "error": "Chưa cài đặt adb.exe"}
    res = _run_adb(["reverse", f"tcp:{port}", f"tcp:{port}"], serial=serial)
    if res and res.returncode == 0:
        return {
            "ok": True,
            "port": port,
            "mobileUsbUrl": f"http://127.0.0.1:{port}/mobile",
            "output": res.stdout.strip() or f"tcp:{port} -> tcp:{port}",
        }
    return {"ok": False, "error": (res.stderr or res.stdout).strip() if res else "ADB reverse failed"}
