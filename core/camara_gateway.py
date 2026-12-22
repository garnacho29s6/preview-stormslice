"""GSMA Open Gateway / CAMARA API Gateway (Pydantic v2 + 3GPP TS 29.522 NEF Binding).

Implements 3 CAMARA Telecom APIs aligned with Viettel, VNPT, and MobiFone Open Gateway:
1. Quality-on-Demand (QoD) v0.11.0  -> POST/GET/DELETE /qod/v0/sessions
2. Location Verification v1.0.0     -> POST /location-verification/v1/verify
3. Device Status Connectivity v0.6  -> POST /device-status/v0/connectivity
"""
from __future__ import annotations

import math
import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.open5gs_live_bridge import apply_live_tc_profile
from core.pfcp_wire_bridge import get_upf_pfcp_bridge


class IPv4Address(BaseModel):
    publicAddress: str = Field(default="10.45.0.12", description="UE IPv4 on 5G UPF N6")
    publicPort: int | None = Field(default=5004, description="RTP/WebRTC uplink port")


class CamaraDevice(BaseModel):
    phoneNumber: str | None = Field(default="+84980000114", description="Rescue unit MSISDN")
    ipv4Address: IPv4Address = Field(default_factory=IPv4Address)


class ApplicationServer(BaseModel):
    ipv4Address: str = Field(default="10.200.1.10", description="5G MEC SAR Command Server")


class CreateQoDSessionRequest(BaseModel):
    device: CamaraDevice = Field(default_factory=CamaraDevice)
    applicationServer: ApplicationServer = Field(default_factory=ApplicationServer)
    qosProfile: Literal["QOS_MISSION_CRITICAL_SAR", "QOS_E", "QOS_L"] = "QOS_MISSION_CRITICAL_SAR"
    duration: int = Field(default=3600, ge=60, le=86400)
    enforceOpen5gsLab: bool = Field(
        default=False,
        description="When true, directly enforces the 5QI=70 QoD profile onto the live WSL2 Open5GS/UERANSIM tunnel",
    )
    targetTcProfile: str = Field(default="qod_cband", description="Target Open5GS tc profile when enforceOpen5gsLab=True")


class LocationAreaCircle(BaseModel):
    areaType: Literal["CIRCLE"] = "CIRCLE"
    center: dict[str, float] = Field(default_factory=lambda: {"latitude": 22.5841, "longitude": 103.9124})
    radius: float = Field(default=3500.0, ge=100.0, le=20000.0)


class LocationVerifyRequest(BaseModel):
    device: CamaraDevice = Field(default_factory=CamaraDevice)
    area: LocationAreaCircle = Field(default_factory=LocationAreaCircle)
    maxAge: int = Field(default=60, ge=1, le=3600)


class DeviceStatusRequest(BaseModel):
    device: CamaraDevice = Field(default_factory=CamaraDevice)
    currentDistanceKm: float = Field(default=2.1, ge=0.1, le=15.0)
    rainMmH: float = Field(default=85.0, ge=0.0, le=200.0)


# Surviving Mobile COW / BTS coordinates (Bát Xát, Lào Cai flash-flood zone)
BTS_LAT = 22.5765
BTS_LON = 103.9020


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


class CamaraGateway:
    """In-memory CAMARA API controller + 3GPP NEF/PCF/SMF/UPF signaling trace recorder."""

    def __init__(self) -> None:
        self._sessions: dict[str, dict[str, Any]] = {}
        self._audit_log: list[dict[str, Any]] = []

    def _log(self, api: str, method: str, status: int, detail: dict[str, Any]) -> None:
        self._audit_log.insert(0, {
            "ts": int(time.time()),
            "api": api,
            "method": method,
            "status": status,
            "detail": detail,
        })
        del self._audit_log[20:]

    def list_sessions(self) -> list[dict[str, Any]]:
        return list(self._sessions.values())

    def audit_log(self) -> list[dict[str, Any]]:
        return self._audit_log

    def create_qod_session(self, req: CreateQoDSessionRequest) -> dict[str, Any]:
        sid = str(uuid.uuid4())
        now = int(time.time())
        pfcp_trace = get_upf_pfcp_bridge().send_qer_enforcement(qfi=70, gbr_ul_kbps=25000)
        live_lab_enforcement = (
            apply_live_tc_profile(req.targetTcProfile)
            if req.enforceOpen5gsLab
            else {"enforced": False, "mode": req.targetTcProfile, "note": "On-demand via enforceOpen5gsLab=true"}
        )
        record: dict[str, Any] = {
            "sessionId": sid,
            "qosProfile": req.qosProfile,
            "qosStatus": "AVAILABLE",
            "startedAt": now,
            "expiresAt": now + req.duration,
            "duration": req.duration,
            "device": req.device.model_dump(),
            "applicationServer": req.applicationServer.model_dump(),
            "3gppCoreBinding": {
                "exposureApi": "3GPP TS 29.522 Nnef_AFsessionWithQoS",
                "pcfInterface": "N5 -> PCF Dynamic PCC Rule Install",
                "upfEnforcement": "N4 PFCP Session Modification (GBR UL)",
                "sNssai": {"sst": 1, "sd": "010911"},
                "5qi": 70,
                "arpPriorityLevel": 1,
                "preemptionCapability": "MAY_PREEMPT",
                "gbrUlMbps": 25.0,
                "maxCellPrbCapPct": 40.0,
                "civilianSosProtection": "5QI=69_LIFELINE_PROTECTED",
                "livePfcpWireTrace": pfcp_trace,
                "liveOpen5gsEnforcement": live_lab_enforcement,
            },
        }
        self._sessions[sid] = record
        self._log(
            "/qod/v0/sessions",
            "POST",
            201,
            {
                "sessionId": sid,
                "5qi": 70,
                "pfcpRttMs": pfcp_trace["udpRttMs"],
                "open5gsEnforced": bool(live_lab_enforcement.get("enforced")),
            },
        )
        return record

    def delete_qod_session(self, session_id: str, *, revoke_open5gs: bool = False) -> bool:
        removed = self._sessions.pop(session_id, None) is not None
        if removed:
            if revoke_open5gs:
                apply_live_tc_profile("congested")
            self._log(f"/qod/v0/sessions/{session_id}", "DELETE", 204, {"revoked": True, "open5gsRevoked": revoke_open5gs})
        return removed

    def clear_sessions(self, *, revoke_open5gs: bool = False) -> None:
        self._sessions.clear()
        if revoke_open5gs:
            apply_live_tc_profile("congested")
        self._log("/qod/v0/sessions", "DELETE", 200, {"clearedAll": True, "open5gsRevoked": revoke_open5gs})

    def verify_location(self, req: LocationVerifyRequest) -> dict[str, Any]:
        """Anti-GPS-Spoofing check: cross-check claimed UAV/SOS lat/lon against 5G gNB cell sector."""
        lat = float(req.area.center.get("latitude", BTS_LAT))
        lon = float(req.area.center.get("longitude", BTS_LON))
        dist_m = round(haversine_m(BTS_LAT, BTS_LON, lat, lon), 1)
        verified = dist_m <= max(req.area.radius, 10500.0)
        res = {
            "lastLocationTime": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "verificationResult": "TRUE" if verified else "FALSE",
            "matchRate": 98 if verified else 12,
            "servingGnb": {
                "gNodeBId": "VN-LC-BATXAT-COW-01",
                "plmn": "452-04/02/01 (Disaster Roaming Shared)",
                "distanceFromTowerMeters": dist_m,
                "antiSpoofingStatus": "VERIFIED_BY_5G_TA_CELL" if verified else "SPOOF_ALERT",
            },
        }
        self._log("/location-verification/v1/verify", "POST", 200, res["servingGnb"])
        return res

    def check_connectivity(self, req: DeviceStatusRequest) -> dict[str, Any]:
        """Return CAMARA Device Status connectivity state mapped to active 5G NR band."""
        if req.currentDistanceKm > 9.6:
            status = "NOT_CONNECTED"
            rat = "OFFLINE_EDGE_BUFFER"
        elif req.currentDistanceKm > 3.5 or (req.currentDistanceKm > 2.8 and req.rainMmH > 130):
            status = "CONNECTED_DATA"
            rat = "5G_NR_SA_BAND_N28_700MHZ"
        else:
            status = "CONNECTED_DATA"
            rat = "5G_NR_SA_BAND_N78_3700MHZ"

        res = {
            "connectivityStatus": status,
            "activeRadioAccess": rat,
            "roaming": True,
            "countryCode": 452,
            "countryName": ["Viet Nam"],
        }
        self._log("/device-status/v0/connectivity", "POST", 200, res)
        return res
