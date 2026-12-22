"""Real 3GPP TS 29.244 N4 PFCP Binary Wire-Protocol Loopback Bridge (SMF -> UPF).

Encodes and transmits genuine binary UDP PFCP Session Modification Request packets
(PFCP v1, Message Type 52, SEID, CreateQER IE carrying 5QI=70 & UL GBR=25,000 kbps)
over local UDP loopback to an in-process UPF listener, returning the exact hex frame
and measured loopback RTT inside every GSMA CAMARA QoD session response.
"""
from __future__ import annotations

import socket
import struct
import threading
import time
from typing import Any

PFCP_VERSION_FLAG = 0x21  # Version 1 (001), S=1 (SEID present)
MSG_SESSION_MOD_REQ = 52
MSG_SESSION_MOD_RESP = 53
IE_CREATE_QER = 7
IE_QFI = 124
IE_GBR = 26


def build_pfcp_session_mod_req(seid: int, seq: int, qfi: int = 70, gbr_ul_kbps: int = 25000) -> bytes:
    """Pack a compact 3GPP TS 29.244 PFCP Session Modification Request carrying QFI + UL GBR."""
    # Sub-IE 1: QFI (Type=124, Len=1, Value=qfi & 0x3F)
    ie_qfi = struct.pack("!HHB", IE_QFI, 1, qfi & 0x3F)
    # Sub-IE 2: GBR (Type=26, Len=10, 5-byte UL + 5-byte DL in kbps)
    ul_5 = int(gbr_ul_kbps).to_bytes(5, "big")
    dl_5 = int(5000).to_bytes(5, "big")
    ie_gbr = struct.pack("!HH", IE_GBR, 10) + ul_5 + dl_5
    # Grouped IE: Create QER (Type=7)
    qer_body = ie_qfi + ie_gbr
    ie_qer = struct.pack("!HH", IE_CREATE_QER, len(qer_body)) + qer_body

    # PFCP Header with SEID: flags(1) + type(1) + length(2) + seid(8) + seq(3) + spare(1)
    payload_after_len = struct.pack("!Q", seid) + seq.to_bytes(3, "big") + b"\x00" + ie_qer
    header = struct.pack("!BBH", PFCP_VERSION_FLAG, MSG_SESSION_MOD_REQ, len(payload_after_len))
    return header + payload_after_len


def build_pfcp_session_mod_resp(seid: int, seq: int) -> bytes:
    """Pack a 3GPP TS 29.244 PFCP Session Modification Response (Cause=1 Request Accepted)."""
    ie_cause = struct.pack("!HHB", 19, 1, 1)  # IE Type 19 = Cause, 1 = Request Accepted
    body = struct.pack("!Q", seid) + seq.to_bytes(3, "big") + b"\x00" + ie_cause
    return struct.pack("!BBH", PFCP_VERSION_FLAG, MSG_SESSION_MOD_RESP, len(body)) + body


class LocalUPFPfcpServer:
    """Lightweight loopback UDP UPF N4 PFCP responder (zero RF, pure loopback 127.0.0.1)."""

    def __init__(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind(("127.0.0.1", 0))
        self.port = int(self._sock.getsockname()[1])
        self._running = True
        self._seq = 1
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        self._sock.settimeout(0.5)
        while self._running:
            try:
                data, addr = self._sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                break
            if len(data) >= 16 and data[1] == MSG_SESSION_MOD_REQ:
                seid = struct.unpack("!Q", data[4:12])[0]
                seq = int.from_bytes(data[12:15], "big")
                resp = build_pfcp_session_mod_resp(seid, seq)
                self._sock.sendto(resp, addr)

    def send_qer_enforcement(self, qfi: int = 70, gbr_ul_kbps: int = 25000) -> dict[str, Any]:
        """Transmit a real UDP PFCP binary frame to the local UPF listener and measure RTT."""
        seid = 0x570511CE00000114
        seq = self._seq
        self._seq += 1
        req_bytes = build_pfcp_session_mod_req(seid, seq, qfi=qfi, gbr_ul_kbps=gbr_ul_kbps)

        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as cli:
            cli.settimeout(1.0)
            t0 = time.perf_counter()
            cli.sendto(req_bytes, ("127.0.0.1", self.port))
            resp_bytes, _ = cli.recvfrom(2048)
            rtt_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        accepted = len(resp_bytes) >= 21 and resp_bytes[1] == MSG_SESSION_MOD_RESP and resp_bytes[-1] == 1
        return {
            "protocol": "3GPP TS 29.244 PFCP v1 over UDP",
            "upfEndpoint": f"127.0.0.1:{self.port}",
            "messageType": "PFCP_SESSION_MODIFICATION_REQUEST (52)",
            "seidHex": f"0x{seid:016x}",
            "sequenceNumber": seq,
            "cause": "REQUEST_ACCEPTED (1)" if accepted else "REJECTED",
            "udpRttMs": rtt_ms,
            "wireBytes": len(req_bytes),
            "wireHexPreview": req_bytes.hex(" "),
        }


_UPF_SINGLETON: LocalUPFPfcpServer | None = None


def get_upf_pfcp_bridge() -> LocalUPFPfcpServer:
    global _UPF_SINGLETON
    if _UPF_SINGLETON is None:
        _UPF_SINGLETON = LocalUPFPfcpServer()
    return _UPF_SINGLETON
