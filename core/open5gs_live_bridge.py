"""Live bridge between StormSlice-5G FastAPI/CAMARA QoD controller and real 15-container Open5GS + UERANSIM lab in WSL2.

Executes real commands inside the isolated WSL2 `StormSlice5G` Docker environment:
- Queries all 15 running Open5GS 2.7.2 / UERANSIM 3.2.6 containers and real `uesimtun0` IPv4 PDU IP.
- Applies real Linux kernel `tc netem` + `tbf` profiles onto `uesimtun0` inside `stormslice-ue-sar`
  (including C1..C6, B1 congested, 4G LTE, and Wi-Fi outdoor comparison profiles).
- Runs real `ping`, `iperf3` uplink bandwidth probes, AND exact-size AI payload delivery probes
  traversing the live 5G SA GTP-U tunnel (`UERANSIM UE -> NR gNodeB -> N3 GTP-U -> Open5GS UPF -> MEC`).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from typing import Any

WSL_DISTRO = "StormSlice5G"
MEC_TARGET_IP = "10.33.0.50"

SUPPORTED_TC_MODES = {
    "c1_5g_stable",
    "qod_cband",
    "c2_5g_qod",
    "fallback_700mhz",
    "c3_700mhz_lowbw",
    "c4_lte_4g",
    "lte_4g_congested",
    "c5_extreme_weak",
    "c6_offline",
    "congested",
    "wifi_outdoor_edge",
    "clear",
}


def _wsl_exec(args: list[str], timeout: int = 20) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["WSL_UTF8"] = "1"
    return subprocess.run(
        ["wsl.exe", "-d", WSL_DISTRO, "-u", "root", "-e", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=env,
    )


def _normalize_line_endings_if_needed() -> None:
    """Ensure tc_netem_rain_fade.sh inside WSL mount has Unix LF endings."""
    try:
        _wsl_exec(
            ["sed", "-i", "s/\\r$//", "/mnt/d/01.Hackathon/stormslice-5g/infra/open5gs-lab/tc_netem_rain_fade.sh"],
            timeout=5,
        )
    except Exception:
        pass


def get_live_5g_lab_status() -> dict[str, Any]:
    """Return running 5G SA Core NF containers and active `uesimtun0` PDU session details."""
    try:
        ps = _wsl_exec(["docker", "ps", "--filter", "name=stormslice-", "--format", "{{.Names}}|{{.Status}}"], timeout=10)
        if ps.returncode != 0:
            return {"available": False, "error": ps.stderr.strip() or "WSL Docker daemon not running"}

        containers = []
        for line in ps.stdout.splitlines():
            if "|" in line:
                name, status = line.split("|", 1)
                containers.append({"name": name.strip(), "status": status.strip()})

        tun = _wsl_exec(["docker", "exec", "stormslice-ue-sar", "ip", "-4", "addr", "show", "uesimtun0"], timeout=10)
        m = re.search(r"inet (\d+\.\d+\.\d+\.\d+)/", tun.stdout)
        ue_ip = m.group(1) if m else None

        return {
            "available": bool(ue_ip and len(containers) >= 12),
            "wslDistro": WSL_DISTRO,
            "open5gsVersion": "2.7.2",
            "ueransimVersion": "3.2.6",
            "runningContainers": len(containers),
            "containers": containers,
            "ueSubscriber": "imsi-999700000000114 (PLMN 999-70, 5QI=70, ARP=1)",
            "uePduInterface": "uesimtun0",
            "uePduIp": ue_ip,
            "mecTarget": f"{MEC_TARGET_IP}:5201",
            "supportedProfiles": sorted(SUPPORTED_TC_MODES),
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def apply_live_tc_profile(mode: str = "qod_cband") -> dict[str, Any]:
    """Enforce a live tc netem + tbf profile onto uesimtun0 (used by CAMARA QoD controller)."""
    safe_mode = mode if mode in SUPPORTED_TC_MODES else "qod_cband"
    try:
        _normalize_line_endings_if_needed()
        tc_res = _wsl_exec(
            ["docker", "exec", "stormslice-ue-sar", "/usr/local/bin/tc_netem_rain_fade.sh", safe_mode, "uesimtun0"],
            timeout=8,
        )
        return {
            "enforced": tc_res.returncode == 0,
            "mode": safe_mode,
            "interface": "uesimtun0",
            "output": (tc_res.stdout or tc_res.stderr).strip(),
        }
    except Exception as exc:
        return {"enforced": False, "mode": safe_mode, "error": str(exc)}


def run_live_gtpu_probe(mode: str = "qod_cband", payload_bytes: int | None = None) -> dict[str, Any]:
    """Apply real tc netem profile to uesimtun0 and measure ping + iperf3 (and optional AI payload transfer) over GTP-U."""
    if mode not in SUPPORTED_TC_MODES:
        mode = "qod_cband"

    status = get_live_5g_lab_status()
    if not status.get("available") or not status.get("uePduIp"):
        return {"ok": False, "error": status.get("error", "Open5GS lab uesimtun0 is not ready")}

    ue_ip = str(status["uePduIp"])

    # 1. Apply real Linux kernel tc netem + tbf shaping on uesimtun0
    tc_info = apply_live_tc_profile(mode)

    if mode == "c6_offline":
        return {
            "ok": True,
            "mode": mode,
            "dataPath": f"UERANSIM UE ({ue_ip} uesimtun0) -> BLACKOUT (100% loss, Store-and-Forward active)",
            "tcProfileOutput": tc_info.get("output", ""),
            "realUplinkMbps": 0.0,
            "realRttAvgMs": None,
            "realPacketLossPct": 100.0,
            "runningContainers": status["runningContainers"],
            "ueSubscriber": status["ueSubscriber"],
        }

    # 2. Measure real ICMP RTT & packet loss through UERANSIM -> gNB -> GTP-U -> UPF -> MEC
    ping_res = _wsl_exec(
        ["docker", "exec", "stormslice-ue-sar", "ping", "-I", "uesimtun0", "-c", "5", "-i", "0.25", "-W", "2", MEC_TARGET_IP],
        timeout=15,
    )
    rtt_avg_ms = None
    loss_pct = None
    m_rtt = re.search(r"rtt min/avg/max/mdev = [\d.]+/([\d.]+)/", ping_res.stdout)
    if m_rtt:
        rtt_avg_ms = round(float(m_rtt.group(1)), 2)
    m_loss = re.search(r"(\d+(?:\.\d+)?)% packet loss", ping_res.stdout)
    if m_loss:
        loss_pct = float(m_loss.group(1))

    # 3. Measure real TCP Uplink throughput via iperf3 bound to uesimtun0 PDU IP
    iperf_cmd = (
        ["docker", "exec", "stormslice-ue-sar", "iperf3", "-B", ue_ip, "-c", MEC_TARGET_IP, "-n", str(max(1024, int(payload_bytes))), "-J"]
        if payload_bytes is not None
        else ["docker", "exec", "stormslice-ue-sar", "iperf3", "-B", ue_ip, "-c", MEC_TARGET_IP, "-t", "3", "-J"]
    )
    ipf_res = _wsl_exec(iperf_cmd, timeout=22)
    uplink_mbps = None
    transfer_ms = None
    bytes_sent = None
    retransmits = None
    try:
        j = json.loads(ipf_res.stdout)
        sum_sent = j["end"]["sum_sent"]
        uplink_mbps = round(sum_sent["bits_per_second"] / 1_000_000.0, 2)
        transfer_ms = round(sum_sent.get("seconds", 0.0) * 1000.0, 1)
        bytes_sent = int(sum_sent.get("bytes", 0))
        retransmits = int(sum_sent.get("retransmits", 0))
    except Exception:
        pass

    return {
        "ok": True,
        "mode": mode,
        "dataPath": f"UERANSIM UE ({ue_ip} uesimtun0) -> gNodeB (N3 GTP-U) -> Open5GS UPF (ogstun) -> MEC ({MEC_TARGET_IP})",
        "tcProfileOutput": tc_info.get("output", ""),
        "realUplinkMbps": uplink_mbps,
        "realRttAvgMs": rtt_avg_ms,
        "realPacketLossPct": loss_pct,
        "payloadProbe": (
            {
                "requestedBytes": int(payload_bytes),
                "sentBytes": bytes_sent,
                "transferMs": transfer_ms,
                "retransmits": retransmits,
            }
            if payload_bytes is not None
            else None
        ),
        "runningContainers": status["runningContainers"],
        "ueSubscriber": status["ueSubscriber"],
    }
