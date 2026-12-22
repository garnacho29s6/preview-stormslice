"""Full-stack verification & Single-Source-of-Truth benchmark suite for StormSlice-5G v2.3.

Verifies and exports reproducible evidence for REV WIC 2026:
1. Real YOLO11n ONNX Runtime + OpenCV Edge Vision AI + ND13 privacy mask + real adaptive WebP ROI (C2/C3/C4)
   and C5 Text-Only Scene Descriptor (<1.2 KB).
2. 30-seed Monte Carlo evaluation across:
   - Classic 4-scenario WIC table (backwards compatible)
   - Experiment 1: C1..C6 6-level network adaptation ladder (7 required metrics)
   - Experiment 2: B1..B4 2x2 Ablation Study (QoD vs AI ROI under identical congestion)
   - Experiment 3: 4G LTE vs 5G SA vs Wi-Fi 6 Outdoor vs StormSlice-5G comparison
3. Live FastAPI/Uvicorn integration across all 3 GSMA CAMARA APIs + /api/simulate + /.
4. Exports submission/benchmark_summary.json (Single Source of Truth read by figures & WIC-02)
   and 4 CSV files under submission/.
"""
from __future__ import annotations

import csv
import json
import socket
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import uvicorn

from app.main import app as fastapi_app
from core.edge_vision_codec import process_edge_vision_pipeline
from core.ffmpeg_codec_bench import run_ffmpeg_codec_benchmark
from core.nr_phy_mac import (
    SimulationInput,
    run_b1_b4_ablation_benchmark,
    run_c1_c6_adaptation_benchmark,
    run_monte_carlo_benchmark,
    run_radio_tech_comparison_benchmark,
    simulate_step,
)

ROOT = Path(__file__).resolve().parent
SUB_DIR = ROOT / "submission"
CSV_OUT = SUB_DIR / "StormSlice5G_Benchmark_WIC2026.csv"
CSV_C1_C6 = SUB_DIR / "StormSlice5G_C1_C6_Adaptation.csv"
CSV_B1_B4 = SUB_DIR / "StormSlice5G_B1_B4_Ablation.csv"
CSV_TECH = SUB_DIR / "StormSlice5G_4G_5G_WiFi_Comparison.csv"
SUMMARY_JSON = SUB_DIR / "benchmark_summary.json"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_all_checks() -> dict[str, Any]:
    # 1. Measure REAL adaptive codec sizes across C2 (Q72), C3 (Q48), C4 (Q30), and C5 (Text-Only)
    vis_c2 = process_edge_vision_pipeline(
        operating_mode="SEMANTIC_700MHZ",
        packet_loss_pct=0.2,
        privacy_mask_enabled=True,
        roi_quality=72,
        roi_max_size=(280, 200),
        adaptive_tier="C2",
    )
    vis_c3 = process_edge_vision_pipeline(
        operating_mode="SEMANTIC_700MHZ",
        packet_loss_pct=0.5,
        privacy_mask_enabled=True,
        roi_quality=48,
        roi_max_size=(200, 150),
        adaptive_tier="C3",
    )
    vis_c4 = process_edge_vision_pipeline(
        operating_mode="C4_4G_ROI_META",
        packet_loss_pct=6.8,
        privacy_mask_enabled=True,
        roi_quality=30,
        roi_max_size=(144, 108),
        adaptive_tier="C4",
    )
    vis_c5 = process_edge_vision_pipeline(
        operating_mode="C5_TEXT_VISUAL",
        packet_loss_pct=14.5,
        privacy_mask_enabled=True,
        adaptive_tier="C5",
        text_only_mode=True,
    )

    assert len(vis_c2["targets"]) >= 3, f"Expected >=3 targets, got {len(vis_c2['targets'])}"
    assert 1.0 < vis_c2["semanticTotalKb"] < 30.0, f"Unexpected WebP burst size: {vis_c2['semanticTotalKb']} KB"
    assert vis_c2["realBandwidthReductionPct"] > 99.0, "Expected >99% wire bandwidth savings"
    assert vis_c3["semanticTotalKb"] < vis_c2["semanticTotalKb"], "C3 Q48 ROI must be smaller than C2 Q72 ROI"
    assert vis_c4["semanticTotalKb"] < vis_c3["semanticTotalKb"], "C4 Q30 ROI must be smaller than C3 Q48 ROI"
    assert vis_c5["textScene"]["wireKb"] < 1.5, f"C5 text scene too large: {vis_c5['textScene']['wireKb']} KB"

    roi_kb_c2 = float(vis_c2["semanticTotalKb"])
    roi_kb_c3 = float(vis_c3["semanticTotalKb"])
    roi_kb_c4 = float(vis_c4["semanticTotalKb"])
    text_kb_c5 = float(vis_c5["textScene"]["wireKb"])

    # 2. Verify all Monte Carlo benchmark suites (30 runs)
    classic_rows = run_monte_carlo_benchmark(runs=30, semantic_payload_kb=roi_kb_c2)
    c1_c6_rows = run_c1_c6_adaptation_benchmark(
        runs=30, roi_kb_c2=roi_kb_c2, roi_kb_c3=roi_kb_c3, roi_kb_c4=roi_kb_c4, text_kb_c5=text_kb_c5
    )
    b1_b4_rows = run_b1_b4_ablation_benchmark(runs=30, roi_kb=roi_kb_c2)
    tech_rows = run_radio_tech_comparison_benchmark(runs=30, roi_kb=roi_kb_c2)
    ffmpeg_bench = run_ffmpeg_codec_benchmark()

    congested, qod, raw_700, semantic_700 = classic_rows
    assert congested["operating_mode"] == "BEST_EFFORT_CONGESTED"
    assert congested["sar_uplink_mbps"] < 3.0
    assert congested["e2e_latency_ms"] > 350.0
    assert qod["operating_mode"] == "FULL_5G_QOD"
    assert qod["sar_uplink_mbps"] >= 23.0
    assert qod["e2e_latency_ms"] < 25.0
    assert qod["citizen_sos_delivery_pct"] >= 99.5
    assert qod["ai_survivor_recall_pct"] >= 95.0
    assert semantic_700["operating_mode"] == "SEMANTIC_700MHZ"
    assert semantic_700["ai_survivor_recall_pct"] >= 93.0
    assert raw_700["ai_survivor_recall_pct"] < 15.0

    # Verify B1..B4 ablation monotonicity: B4 beats B1, B2 (data/PRB), and B3 (latency/deadline/SOS)
    b1, b2, b3, b4 = b1_b4_rows
    assert b4["data_consumption_mb_min"] < b2["data_consumption_mb_min"] * 0.1
    assert b4["e2e_latency_ms"] < b3["e2e_latency_ms"] * 0.1
    assert b4["deadline_success_rate_pct"] > b3["deadline_success_rate_pct"] + 25.0
    assert b4["civilian_sos_delivery_pct"] > b3["civilian_sos_delivery_pct"] + 15.0

    deep = simulate_step(SimulationInput(roaming_ues=300, distance_km=10.6, rain_mm_h=155.0))
    assert deep.operating_mode == "OFFLINE_STORE_FORWARD"

    # 3. Live FastAPI + Uvicorn end-to-end integration check
    port = _free_port()
    config = uvicorn.Config(fastapi_app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base = f"http://127.0.0.1:{port}"
    for _ in range(40):
        try:
            with urllib.request.urlopen(f"{base}/api/health", timeout=1) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(0.1)

    try:
        with urllib.request.urlopen(f"{base}/") as r:
            assert r.status == 200 and "StormSlice-5G" in r.read().decode("utf-8")
        with urllib.request.urlopen(f"{base}/openapi.json") as r:
            schema = json.loads(r.read().decode("utf-8"))
            assert "/qod/v0/sessions" in schema["paths"]
            assert "/location-verification/v1/verify" in schema["paths"]
            assert "/device-status/v0/connectivity" in schema["paths"]

        def post_json(path: str, payload: dict) -> tuple[int, dict]:
            req = urllib.request.Request(
                f"{base}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))

        st, qod_rec = post_json("/qod/v0/sessions", {"qosProfile": "QOS_MISSION_CRITICAL_SAR", "duration": 1800})
        assert st == 201 and qod_rec["3gppCoreBinding"]["5qi"] == 70

        st, loc_rec = post_json("/location-verification/v1/verify", {})
        assert st == 200 and loc_rec["verificationResult"] == "TRUE"

        st, dev_rec = post_json("/device-status/v0/connectivity", {"currentDistanceKm": 7.5, "rainMmH": 135})
        assert st == 200 and dev_rec["activeRadioAccess"] == "5G_NR_SA_BAND_N28_700MHZ"

        st, sim_rec = post_json(
            "/api/simulate",
            {"roaming_ues": 650, "distance_km": 2.1, "rain_mm_h": 85, "qod_enabled": True, "include_vision": True},
        )
        assert st == 200 and sim_rec["metrics"]["operating_mode"] == "FULL_5G_QOD"
        assert sim_rec["vision"]["semanticTotalKb"] > 1.0
    finally:
        server.should_exit = True
        thread.join(timeout=3)

    return {
        "generatedAtUtc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "version": "2.3.0",
        "codecMeasured": {
            "rawStreamMbps": vis_c2["rawStreamMbps"],
            "c2RoiWebpKb": roi_kb_c2,
            "c2PsnrDb": vis_c2["framePsnrDb"],
            "c2BandwidthReductionPct": vis_c2["realBandwidthReductionPct"],
            "c3RoiWebpKb": roi_kb_c3,
            "c3PsnrDb": vis_c3["framePsnrDb"],
            "c4RoiWebpKb": roi_kb_c4,
            "c4PsnrDb": vis_c4["framePsnrDb"],
            "c5TextSceneKb": text_kb_c5,
            "c5TextSceneBytes": vis_c5["textScene"]["wireBytes"],
            "c5BandwidthReductionPct": vis_c5["realBandwidthReductionPct"],
            "yoloInferenceMs": vis_c2["yoloInferenceMs"],
            "targetsDetected": len(vis_c2["targets"]),
        },
        "classicBenchmark": classic_rows,
        "c1C6Adaptation": c1_c6_rows,
        "b1B4Ablation": b1_b4_rows,
        "radioTechComparison": tech_rows,
        "ffmpegCodecBenchmark": ffmpeg_bench,
    }


def export_all(summary: dict[str, Any]) -> None:
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    _write_csv(
        CSV_OUT,
        summary["classicBenchmark"],
        [
            "scenario", "roaming_ues", "distance_km", "rain_mm_h", "active_band",
            "rsrp_cband_dbm", "rsrp_n28_dbm", "sar_prbs_allocated", "total_prbs",
            "cell_prb_util_pct", "sar_uplink_mbps", "sar_uplink_ci95",
            "e2e_latency_ms", "p95_latency_ms", "packet_loss_pct",
            "citizen_sos_delivery_pct", "ai_survivor_recall_pct",
            "deadline_success_rate_pct", "data_consumption_mb_min",
            "semantic_payload_kb", "monte_carlo_runs",
        ],
    )
    _write_csv(
        CSV_C1_C6,
        summary["c1C6Adaptation"],
        [
            "id", "condition", "mode", "uplink_mbps", "uplink_ci95",
            "e2e_latency_ms", "p95_latency_ms", "packet_loss_pct",
            "detection_recall_pct", "deadline_success_rate_pct",
            "civilian_sos_delivery_pct", "data_consumption_mb_min", "payload_kb", "monte_carlo_runs",
        ],
    )
    _write_csv(
        CSV_B1_B4,
        summary["b1B4Ablation"],
        [
            "id", "qod", "ai_roi", "sar_prbs_allocated", "uplink_mbps", "uplink_ci95",
            "e2e_latency_ms", "p95_latency_ms", "packet_loss_pct",
            "detection_recall_pct", "deadline_success_rate_pct",
            "civilian_sos_delivery_pct", "data_consumption_mb_min", "data_saving_vs_b1_pct", "monte_carlo_runs",
        ],
    )
    _write_csv(
        CSV_TECH,
        summary["radioTechComparison"],
        [
            "technology", "distance_km", "uplink_mbps", "e2e_latency_ms", "packet_loss_pct",
            "detection_recall_pct", "deadline_success_rate_pct", "civilian_sos_delivery_pct",
            "data_consumption_mb_min", "coverage_verdict",
        ],
    )
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    summary = run_all_checks()
    export_all(summary)
    c = summary["codecMeasured"]
    print("ALL FULL-STACK SELF-CHECKS PASSED.")
    print(
        f"Adaptive Codec Ladder: Raw={c['rawStreamMbps']} Mbps | "
        f"C2 ROI(Q72)={c['c2RoiWebpKb']} KB (PSNR {c['c2PsnrDb']} dB) | "
        f"C3 ROI(Q48)={c['c3RoiWebpKb']} KB | C4 ROI(Q30)={c['c4RoiWebpKb']} KB | "
        f"C5 Text-Only={c['c5TextSceneKb']} KB ({c['c5TextSceneBytes']} B, -{c['c5BandwidthReductionPct']}%)"
    )
    print("\n--- EXPERIMENT 1: C1..C6 ADAPTATION ---")
    for r in summary["c1C6Adaptation"]:
        print(
            f"- {r['id']} ({r['mode']}): UL={r['uplink_mbps']} Mbps | Lat={r['e2e_latency_ms']} ms | "
            f"Loss={r['packet_loss_pct']}% | Recall={r['detection_recall_pct']}% | "
            f"Deadline={r['deadline_success_rate_pct']}% | SOS={r['civilian_sos_delivery_pct']}% | Data={r['data_consumption_mb_min']} MB/min"
        )
    print("\n--- EXPERIMENT 2: B1..B4 ABLATION (650 UE, 2.1km) ---")
    for r in summary["b1B4Ablation"]:
        print(
            f"- {r['id']} (QoD={r['qod']}, ROI={r['ai_roi']}): PRB={r['sar_prbs_allocated']} | "
            f"UL={r['uplink_mbps']} Mbps | Lat={r['e2e_latency_ms']} ms | Loss={r['packet_loss_pct']}% | "
            f"Recall={r['detection_recall_pct']}% | Deadline={r['deadline_success_rate_pct']}% | "
            f"SOS={r['civilian_sos_delivery_pct']}% | Data={r['data_consumption_mb_min']} MB/min"
        )
    print("\n--- EXPERIMENT 3: 4G vs 5G vs Wi-Fi COMPARISON ---")
    for r in summary["radioTechComparison"]:
        print(
            f"- {r['technology']}: UL={r['uplink_mbps']} Mbps | Lat={r['e2e_latency_ms']} ms | "
            f"Loss={r['packet_loss_pct']}% | Recall={r['detection_recall_pct']}% | Deadline={r['deadline_success_rate_pct']}%"
        )
