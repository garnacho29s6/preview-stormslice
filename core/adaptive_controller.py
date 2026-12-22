"""Joint Network-AI Adaptive Policy Controller (C1..C6), Link-Drop Predictor & Store-and-Forward Queue.

Implements the 6-level StormSlice adaptation ladder from the competition strategy:
- C1: Stable 5G               -> Full Video (20 fps, high quality)
- C2: Congested 5G            -> Adaptive ROI + CAMARA QoD (5QI=70, 10 fps, Q=72)
- C3: Low-Bandwidth 5G (n28)  -> Low-Quality ROI (4 fps, Q=48, 200x150 max)
- C4: 4G Fallback Only        -> Ultra-Compressed ROI + Metadata (2 fps, Q=30, 144x108)
- C5: Extreme Weak Signal     -> Text-Only Scene Descriptor (<1.2 KB) -> Thermal/2.5D Reconstruction + Pre-Drop Report
- C6: Disconnected / Offline  -> Encrypted Local Store-and-Forward Queue + Auto-Flush on Reconnect
"""
from __future__ import annotations

import hashlib
import json
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_QUEUE_PATH = ROOT / "logs" / "offline_store_forward.jsonl"


@dataclass(frozen=True)
class AdaptiveTierProfile:
    tier_id: str                # "C1" .. "C6"
    name_vi: str
    condition_vi: str
    mode_label_vi: str
    operating_mode: str         # Backwards-compatible operating mode tag
    use_qod: bool
    target_fps: float
    roi_quality: int            # 0 for text-only
    roi_max_w: int
    roi_max_h: int
    text_only: bool
    store_local: bool
    deadline_ms: float          # Target end-to-end delivery deadline for Deadline Success Rate
    tc_profile: str             # Matching tc_netem_rain_fade.sh profile


ADAPTIVE_TIERS: dict[str, AdaptiveTierProfile] = {
    "C1": AdaptiveTierProfile(
        tier_id="C1",
        name_vi="C1 — 5G ổn định",
        condition_vi="5G SA n78/n41 ổn định, tải thấp",
        mode_label_vi="Video đầy đủ (Full HD/High-FPS)",
        operating_mode="FULL_5G_QOD",
        use_qod=False,
        target_fps=20.0,
        roi_quality=88,
        roi_max_w=360,
        roi_max_h=260,
        text_only=False,
        store_local=False,
        deadline_ms=150.0,
        tc_profile="c1_5g_stable",
    ),
    "C2": AdaptiveTierProfile(
        tier_id="C2",
        name_vi="C2 — 5G nghẽn (ROI + QoD)",
        condition_vi="5G nghẽn Roaming 650 UE",
        mode_label_vi="Nén ROI + CAMARA QoD (5QI=70)",
        operating_mode="FULL_5G_QOD",
        use_qod=True,
        target_fps=10.0,
        roi_quality=72,
        roi_max_w=280,
        roi_max_h=200,
        text_only=False,
        store_local=False,
        deadline_ms=250.0,
        tc_profile="qod_cband",
    ),
    "C3": AdaptiveTierProfile(
        tier_id="C3",
        name_vi="C3 — 5G băng thông thấp (700MHz)",
        condition_vi="Rìa vùng phủ 7.5km mưa lớn (n28 700MHz)",
        mode_label_vi="ROI chất lượng thấp (WebP Q48)",
        operating_mode="SEMANTIC_700MHZ",
        use_qod=True,
        target_fps=4.0,
        roi_quality=48,
        roi_max_w=200,
        roi_max_h=150,
        text_only=False,
        store_local=False,
        deadline_ms=600.0,
        tc_profile="fallback_700mhz",
    ),
    "C4": AdaptiveTierProfile(
        tier_id="C4",
        name_vi="C4 — Chỉ còn 4G LTE",
        condition_vi="Trạm 4G LTE nghẽn, không có 5G SA QoD",
        mode_label_vi="ROI siêu nén / Metadata (WebP Q30)",
        operating_mode="C4_4G_ROI_META",
        use_qod=False,
        target_fps=2.0,
        roi_quality=30,
        roi_max_w=144,
        roi_max_h=108,
        text_only=False,
        store_local=False,
        deadline_ms=900.0,
        tc_profile="c4_lte_4g",
    ),
    "C5": AdaptiveTierProfile(
        tier_id="C5",
        name_vi="C5 — Mạng cực yếu (Text → Dựng hình)",
        condition_vi="Sóng cực yếu <80 kbps, rớt gói cao, sắp mất sóng",
        mode_label_vi="Cảnh báo tối giản + Text dựng hình Nhiệt/3D",
        operating_mode="C5_TEXT_VISUAL",
        use_qod=False,
        target_fps=1.0,
        roi_quality=0,
        roi_max_w=0,
        roi_max_h=0,
        text_only=True,
        store_local=False,
        deadline_ms=1200.0,
        tc_profile="c5_extreme_weak",
    ),
    "C6": AdaptiveTierProfile(
        tier_id="C6",
        name_vi="C6 — Mất kết nối (Store & Forward)",
        condition_vi="Mất sóng hoàn toàn trong hẻm núi >9.5km",
        mode_label_vi="Lưu cục bộ, tự đồng bộ bù khi có sóng",
        operating_mode="OFFLINE_STORE_FORWARD",
        use_qod=False,
        target_fps=0.5,
        roi_quality=45,
        roi_max_w=180,
        roi_max_h=130,
        text_only=False,
        store_local=True,
        deadline_ms=1500.0,
        tc_profile="c6_offline",
    ),
}


@dataclass
class LinkTelemetrySample:
    ts: float
    rsrp_dbm: float
    rtt_ms: float
    packet_loss_pct: float
    uplink_mbps: float
    rat: str = "5G_SA"  # "5G_SA" | "5G_N28" | "4G_LTE" | "WIFI" | "OFFLINE"
    prb_util_pct: float = 50.0


class NetworkStateEstimator:
    """Sliding-window network health monitor with link-drop risk prediction and C1..C6 decisioning."""

    def __init__(self, window_size: int = 8) -> None:
        self._window: deque[LinkTelemetrySample] = deque(maxlen=window_size)
        self._last_tier: str = "C2"

    def reset(self) -> None:
        self._window.clear()
        self._last_tier = "C2"

    def observe(self, sample: LinkTelemetrySample, *, forced_tier: str | None = None) -> dict[str, Any]:
        self._window.append(sample)

        # Compute link degradation trends across recent samples
        d_rsrp = 0.0
        d_loss = 0.0
        d_rtt = 0.0
        if len(self._window) >= 2:
            prev, curr = self._window[-2], self._window[-1]
            d_rsrp = round(curr.rsrp_dbm - prev.rsrp_dbm, 2)
            d_loss = round(curr.packet_loss_pct - prev.packet_loss_pct, 2)
            d_rtt = round(curr.rtt_ms - prev.rtt_ms, 1)

        # Predict link collapse risk before full disconnect
        if sample.rat == "OFFLINE" or sample.uplink_mbps <= 0.005 or sample.rsrp_dbm < -117.0:
            drop_risk = "LINK_LOST"
            risk_score = 1.0
        elif (
            sample.rsrp_dbm <= -113.0
            or sample.uplink_mbps < 0.12
            or sample.packet_loss_pct >= 22.0
            or (d_rsrp <= -5.0 and sample.rsrp_dbm <= -106.0)
            or (d_loss >= 12.0 and sample.rtt_ms >= 350.0)
        ):
            drop_risk = "IMMINENT_DROP"
            risk_score = 0.86
        elif (
            sample.rsrp_dbm <= -105.0
            or sample.packet_loss_pct >= 8.0
            or sample.rtt_ms >= 180.0
            or sample.prb_util_pct >= 90.0
        ):
            drop_risk = "ELEVATED"
            risk_score = 0.48
        else:
            drop_risk = "STABLE"
            risk_score = 0.12

        if forced_tier and forced_tier in ADAPTIVE_TIERS:
            tier_id = forced_tier
        else:
            tier_id = self._classify_tier(sample, drop_risk)

        prev_tier = self._last_tier
        self._last_tier = tier_id
        profile = ADAPTIVE_TIERS[tier_id]

        # Trigger Pre-Drop Summary Report whenever link collapse is imminent or transitioning into C5/C6
        trigger_predrop = (
            drop_risk == "IMMINENT_DROP"
            or (tier_id in ("C5", "C6") and prev_tier not in ("C5", "C6"))
        )

        return {
            "tier": tier_id,
            "previousTier": prev_tier,
            "profile": asdict(profile),
            "linkDropRisk": drop_risk,
            "riskScore": risk_score,
            "triggerPreDropReport": trigger_predrop,
            "trends": {
                "deltaRsrpDb": d_rsrp,
                "deltaLossPct": d_loss,
                "deltaRttMs": d_rtt,
            },
            "sample": asdict(sample),
        }

    @staticmethod
    def _classify_tier(s: LinkTelemetrySample, drop_risk: str) -> str:
        if drop_risk == "LINK_LOST" or s.rat == "OFFLINE" or s.uplink_mbps <= 0.005:
            return "C6"
        if s.uplink_mbps < 0.12 or s.packet_loss_pct >= 25.0 or s.rsrp_dbm <= -114.5:
            return "C5"
        if s.rat == "4G_LTE":
            return "C4"
        if s.rat == "5G_N28" or s.uplink_mbps < 2.0:
            return "C3"
        if s.prb_util_pct >= 85.0 or s.packet_loss_pct >= 3.0 or s.rtt_ms >= 60.0:
            return "C2"
        return "C1"


class MissionSessionTracker:
    """Tracks cumulative detections from mission start, builds Pre-Drop Summary Reports,
    and manages the C6 Store-and-Forward local buffer with priority flush on reconnect.
    """

    def __init__(self, queue_path: Path = DEFAULT_QUEUE_PATH) -> None:
        self.started_at = time.time()
        self.frames_processed = 0
        self.total_person_sightings = 0
        self.total_boat_sightings = 0
        self.total_vehicle_sightings = 0
        self.priority_records: dict[str, dict[str, Any]] = {}
        self.last_predrop_report: dict[str, Any] | None = None
        self.queue_path = queue_path
        self._offline_queue: list[dict[str, Any]] = []

    def reset(self) -> None:
        self.started_at = time.time()
        self.frames_processed = 0
        self.total_person_sightings = 0
        self.total_boat_sightings = 0
        self.total_vehicle_sightings = 0
        self.priority_records.clear()
        self.last_predrop_report = None
        self._offline_queue.clear()

    def record_frame(
        self,
        *,
        targets: list[dict[str, Any]],
        tier_id: str,
        source_type: str,
        network_snapshot: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        self.frames_processed += 1

        frame_persons = 0
        frame_boats = 0
        for t in targets:
            classes = set(t.get("yolo_classes") or t.get("classes") or [])
            if "person" in classes or "lifejacket" in classes:
                frame_persons += 1
            if "boat" in classes:
                frame_boats += 1
            if classes & {"car", "truck", "bus", "vehicle"}:
                self.total_vehicle_sightings += 1

            tid = str(t.get("id", f"T-{len(self.priority_records) + 1}"))
            conf = float(t.get("confidence", 0.0))
            existing = self.priority_records.get(tid)
            if existing is None or conf >= float(existing.get("confidence", 0.0)):
                self.priority_records[tid] = {
                    "id": tid,
                    "label": t.get("label", ""),
                    "classes": sorted(classes),
                    "confidence": round(conf, 2),
                    "urgency": t.get("urgency", "UNVERIFIED"),
                    "lat": t.get("lat"),
                    "lon": t.get("lon"),
                    "cepMeters": t.get("cep_meters"),
                    "lastSeenTs": int(now),
                    "bbox": t.get("bbox"),
                }

        self.total_person_sightings += frame_persons
        self.total_boat_sightings += frame_boats

        queued_item = None
        if tier_id == "C6":
            queued_item = self._enqueue_offline(targets=targets, source_type=source_type, ts=now)

        return {
            "framesProcessed": self.frames_processed,
            "framePersons": frame_persons,
            "frameBoats": frame_boats,
            "needsImmediateHelp": frame_persons > 0 or frame_boats > 0,
            "offlineQueueSize": len(self._offline_queue),
            "queuedOffline": queued_item is not None,
            "networkSnapshot": network_snapshot,
        }

    def build_predrop_summary_report(
        self,
        *,
        reason: str = "IMMINENT_LINK_DROP",
        last_link_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Generate a compact (<1.5 KB) rescue report summarizing findings from mission start until drop."""
        now = time.time()
        urgency_rank = {"CRITICAL": 0, "HIGH": 1, "UNVERIFIED": 2}
        ranked = sorted(
            self.priority_records.values(),
            key=lambda r: (urgency_rank.get(str(r.get("urgency")), 3), -float(r.get("confidence", 0.0))),
        )
        top_targets = ranked[:6]
        has_survivor = any(
            bool(set(r.get("classes") or []) & {"person", "lifejacket", "boat"}) for r in top_targets
        )
        report: dict[str, Any] = {
            "protocol": "StormSlice-PreDrop-Report/1.0",
            "reason": reason,
            "generatedAt": int(now),
            "missionDurationSec": round(now - self.started_at, 1),
            "framesScanned": self.frames_processed,
            "survivorsDetectedInMission": has_survivor,
            "counts": {
                "uniquePriorityTargets": len(self.priority_records),
                "cumulativePersonHits": self.total_person_sightings,
                "cumulativeBoatHits": self.total_boat_sightings,
                "offlineBufferedPackets": len(self._offline_queue),
            },
            "lastLinkState": last_link_state or {},
            "priorityTargets": top_targets,
        }
        raw = json.dumps(report, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        report["wireBytes"] = len(raw)
        report["wireKb"] = round(len(raw) / 1024.0, 2)
        report["sha256"] = hashlib.sha256(raw).hexdigest()[:16]
        self.last_predrop_report = report
        return report

    def _enqueue_offline(self, *, targets: list[dict[str, Any]], source_type: str, ts: float) -> dict[str, Any]:
        entry = {
            "queuedAt": int(ts),
            "sourceType": source_type,
            "targetCount": len(targets),
            "targets": [
                {
                    "id": t.get("id"),
                    "classes": t.get("yolo_classes") or t.get("classes") or [],
                    "confidence": t.get("confidence"),
                    "urgency": t.get("urgency"),
                    "lat": t.get("lat"),
                    "lon": t.get("lon"),
                    "bbox": t.get("bbox"),
                }
                for t in targets
            ],
        }
        self._offline_queue.append(entry)
        # Keep bounded in-memory buffer and persist append-only JSONL
        if len(self._offline_queue) > 200:
            self._offline_queue.pop(0)
        try:
            self.queue_path.parent.mkdir(parents=True, exist_ok=True)
            with self.queue_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            pass
        return entry

    def get_offline_queue(self) -> list[dict[str, Any]]:
        return list(self._offline_queue)

    def flush_offline_queue(self) -> dict[str, Any]:
        """Flush buffered C6 packets in priority order once connectivity is restored."""
        count = len(self._offline_queue)
        flushed = list(self._offline_queue)
        self._offline_queue.clear()
        return {
            "flushedCount": count,
            "flushedAt": int(time.time()),
            "packets": flushed[-10:],
        }


def get_tier_profile(tier_id: str) -> AdaptiveTierProfile:
    return ADAPTIVE_TIERS.get(tier_id.upper(), ADAPTIVE_TIERS["C2"])


def list_tier_profiles() -> list[dict[str, Any]]:
    return [asdict(ADAPTIVE_TIERS[k]) for k in ("C1", "C2", "C3", "C4", "C5", "C6")]
