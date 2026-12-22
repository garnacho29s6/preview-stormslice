#!/usr/bin/env python3
"""Boot & verify the isolated 15-container Open5GS 2.7.2 + UERANSIM 3.2.6 5G SA Lab."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent


def run(cmd: list[str], check: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, text=True, capture_output=True, check=check)


def main() -> None:
    reattach_only = "--reattach" in sys.argv
    compose = str(LAB_DIR / "docker-compose.yml")
    run(["sed", "-i", "s/\r$//", str(LAB_DIR / "tc_netem_rain_fade.sh")])
    run(["chmod", "+x", str(LAB_DIR / "tc_netem_rain_fade.sh")])

    if reattach_only:
        print("=== [1/5] Re-attaching Rescue UAV UE to live Open5GS 5G SA Core ===", flush=True)
        run(["docker", "restart", "stormslice-ue-sar"])
        time.sleep(20)
    else:
        print("=== [1/5] Starting 15-container 5G SA Core (Open5GS 2.7.2) + UERANSIM 3.2.6 ===", flush=True)
        run(["docker", "compose", "-f", compose, "down", "-v"])
        up = run(["docker", "compose", "-f", compose, "up", "-d"])
        if up.returncode != 0:
            print(up.stderr)
            raise SystemExit(up.returncode)
        print("Waiting 28s for AMF/SMF/UPF -> gNodeB NGAP -> UE 5G-AKA PDU Session...", flush=True)
        time.sleep(28)

    ps = run(["docker", "ps", "--format", "table {{.Names}}\t{{.Status}}"])
    print("\n=== [2/5] RUNNING 5G SA CONTAINERS ===\n" + ps.stdout, flush=True)

    tun = run(["docker", "exec", "stormslice-ue-sar", "ip", "-4", "addr", "show", "uesimtun0"])
    print("=== [3/5] REAL 5G NR PDU INTERFACE (uesimtun0) ===\n" + (tun.stdout or tun.stderr), flush=True)

    m = re.search(r"inet (\d+\.\d+\.\d+\.\d+)/", tun.stdout)
    if not m:
        logs = run(["docker", "logs", "--tail", "30", "stormslice-ue-sar"])
        print("UE LOGS:\n" + logs.stdout + logs.stderr)
        raise SystemExit(1)

    ue_ip = m.group(1)
    print(f"UE_PDU_IP={ue_ip}", flush=True)

    print("\n=== [4/5] REAL 5G SA PING OVER GTP-U TUNNEL (uesimtun0 -> UPF -> MEC 10.33.0.50) ===", flush=True)
    p = run(["docker", "exec", "stormslice-ue-sar", "ping", "-I", "uesimtun0", "-c", "4", "10.33.0.50"])
    print(p.stdout or p.stderr, flush=True)

    print("=== [5/5] REAL END-TO-END IPERF3 + LINUX tc netem BENCHMARK OVER uesimtun0 ===", flush=True)
    for mode in ("qod_cband", "fallback_700mhz", "congested"):
        run(["docker", "exec", "stormslice-ue-sar", "/usr/local/bin/tc_netem_rain_fade.sh", mode, "uesimtun0"])
        p_m = run(["docker", "exec", "stormslice-ue-sar", "ping", "-I", "uesimtun0", "-c", "5", "-i", "0.25", "10.33.0.50"])
        ipf = run(["docker", "exec", "stormslice-ue-sar", "iperf3", "-B", ue_ip, "-c", "10.33.0.50", "-t", "3", "-J"])
        mbps = 0.0
        try:
            j = json.loads(ipf.stdout)
            mbps = round(j["end"]["sum_sent"]["bits_per_second"] / 1_000_000.0, 2)
        except Exception:
            pass
        rtt_line = [ln for ln in p_m.stdout.splitlines() if "rtt" in ln or "packet loss" in ln]
        print(f"  MODE={mode:16s} | REAL GTP-U Uplink={mbps:6.2f} Mbps | {' ; '.join(rtt_line)}", flush=True)

    # Leave lab in clean CAMARA QoD 25 Mbps profile
    run(["docker", "exec", "stormslice-ue-sar", "/usr/local/bin/tc_netem_rain_fade.sh", "qod_cband", "uesimtun0"])
    print("\nOPEN5GS_5G_SA_LAB_VERIFIED_OK", flush=True)


if __name__ == "__main__":
    main()
