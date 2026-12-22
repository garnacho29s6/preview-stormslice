#!/usr/bin/env bash
# Inject reproducible 3GPP / 4G / Wi-Fi storm channel impairments onto UERANSIM virtual interface uesimtun0
# Usage: ./tc_netem_rain_fade.sh <c1_5g_stable|qod_cband|c2_5g_qod|fallback_700mhz|c3_700mhz_lowbw|c4_lte_4g|c5_extreme_weak|c6_offline|congested|wifi_outdoor_edge|clear> [iface]
set -euo pipefail

IFACE="${2:-uesimtun0}"
MODE="${1:-qod_cband}"

tc qdisc del dev "$IFACE" root 2>/dev/null || true

case "$MODE" in
  c1_5g_stable)
    echo "[StormSlice] C1 — 5G SA Stable on $IFACE (40 Mbps, 12ms +-2ms, 0.1% loss)"
    tc qdisc add dev "$IFACE" root handle 1: tbf rate 40mbit burst 512kbit latency 40ms
    tc qdisc add dev "$IFACE" parent 1:1 handle 10: netem delay 12ms 2ms distribution normal loss 0.1%
    ;;
  qod_cband|c2_5g_qod)
    echo "[StormSlice] C2 — CAMARA QoD 5QI=70 C-Band Slice on $IFACE (25 Mbps, 18ms +-2ms, 0.2% loss)"
    tc qdisc add dev "$IFACE" root handle 1: tbf rate 25mbit burst 512kbit latency 50ms
    tc qdisc add dev "$IFACE" parent 1:1 handle 10: netem delay 18ms 2ms distribution normal loss 0.2%
    ;;
  fallback_700mhz|c3_700mhz_lowbw)
    echo "[StormSlice] C3 — 700MHz Band n28 Low-BW Fallback on $IFACE (480 kbps, 44ms +-6ms, 0.6% loss)"
    tc qdisc add dev "$IFACE" root handle 1: tbf rate 480kbit burst 32kbit latency 140ms
    tc qdisc add dev "$IFACE" parent 1:1 handle 10: netem delay 44ms 6ms distribution normal loss 0.6%
    ;;
  c4_lte_4g|lte_4g_congested)
    echo "[StormSlice] C4 — 4G LTE Congested Fallback on $IFACE (320 kbps, 165ms +-45ms, 8% loss)"
    tc qdisc add dev "$IFACE" root handle 1: tbf rate 320kbit burst 24kbit latency 350ms
    tc qdisc add dev "$IFACE" parent 1:1 handle 10: netem delay 165ms 45ms distribution normal loss 8%
    ;;
  c5_extreme_weak)
    echo "[StormSlice] C5 — Extreme Weak Signal on $IFACE (72 kbps, 320ms +-95ms, 24% loss)"
    tc qdisc add dev "$IFACE" root handle 1: tbf rate 72kbit burst 16kbit latency 650ms
    tc qdisc add dev "$IFACE" parent 1:1 handle 10: netem delay 320ms 95ms distribution normal loss 24%
    ;;
  c6_offline)
    echo "[StormSlice] C6 — Disconnected / Deep Valley Blackout on $IFACE (100% loss)"
    tc qdisc add dev "$IFACE" root handle 1: netem loss 100%
    ;;
  congested)
    echo "[StormSlice] B1 — Best-Effort Roaming Congestion on $IFACE (380 kbps, 540ms +-140ms, 26% loss)"
    tc qdisc add dev "$IFACE" root handle 1: tbf rate 380kbit burst 24kbit latency 600ms
    tc qdisc add dev "$IFACE" parent 1:1 handle 10: netem delay 540ms 140ms distribution normal loss 26%
    ;;
  wifi_outdoor_edge)
    echo "[StormSlice] Wi-Fi 6 Outdoor 180m Edge Fade on $IFACE (180 kbps, 340ms +-120ms, 38% loss)"
    tc qdisc add dev "$IFACE" root handle 1: tbf rate 180kbit burst 16kbit latency 650ms
    tc qdisc add dev "$IFACE" parent 1:1 handle 10: netem delay 340ms 120ms distribution normal loss 38%
    ;;
  clear)
    echo "[StormSlice] Cleared traffic control rules on $IFACE"
    ;;
  *)
    echo "Unknown mode: $MODE" >&2
    exit 1
    ;;
esac
