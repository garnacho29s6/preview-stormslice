"""Integration checks for the Full Source bundle (requires project dependencies)."""
import json
from pathlib import Path
from fastapi.testclient import TestClient
from app.main import app
from app.live_routes import engine

ROOT = Path(__file__).resolve().parents[1]


def test_live_and_c5_routes_on_main_app():
    with TestClient(app) as c:
        for path in ("/", "/lab", "/command", "/uav", "/c5/", "/docs",
                     "/command-v4.js", "/uav-v4.css", "/c5/scene.js"):
            assert c.get(path).status_code == 200, path
        assert c.get("/api/live/status").status_code == 200
        for n in (1200, 600, 300, 160):
            raw = (ROOT / f"web/c5/sample-{n}.json").read_bytes()
            assert len(raw) <= n
            response = c.post("/api/scene", content=raw)
            assert response.status_code == 200
            assert response.json()["receivedBytes"] == len(raw)
            assert c.get("/api/scene").json()["packet"] == json.loads(raw)
        assert c.post("/api/scene", content=b"x" * 1201).status_code == 413


def test_lab_network_budget_uses_simulate_snapshot():
    old_profile = engine.profile
    try:
        with TestClient(app) as c:
            response = c.post("/api/simulate", json={"include_vision": False, "forced_tier": "C5"})
            assert response.status_code == 200
            metrics = response.json()["metrics"]
            assert metrics["operating_mode"] == "C5_TEXT_VISUAL"
            n = c.post("/api/live/profile", json={"profile": "lab"}).json()
            assert n["labReady"] is True
            assert n["budgetMbps"] == metrics["sar_uplink_mbps"]
    finally:
        engine.set_profile(old_profile)
