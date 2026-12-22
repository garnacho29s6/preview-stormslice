> Bản Full Source: receiver đã có trong server chính ở `/api/scene`, giao diện `/c5/`. Cổng 8770 dưới đây vẫn chạy độc lập nếu cần. Không còn yêu cầu chạy riêng để thử receiver trên cổng 8765.

# C5 Scene Lab — quick start

Unzip into the latest StormSlice repository root. This v2 ZIP updates the existing standalone C5 lab files from v1; original project engine, app, models and dashboard remain untouched.

## 1. Run the independent receiver

```bash
# Activate the project's existing venv if needed
source .venv312/bin/activate
python scripts/c5_scene_lab.py
```

Open http://127.0.0.1:8770/ on the laptop. Original StormSlice can run simultaneously on port 8765. No new packages if FastAPI and Uvicorn are installed. The lab can also be viewed via the original app at `/c5/` (static sample/import only); the receiver button needs the separate server on 8770.

Try the four view buttons, click an object, and choose a packet budget. Expand the packet panel to see/download raw JSON. Import a standalone SS-TXT-2 JSON packet, a legacy SS-TXT-1 packet, or its `textScene.packet` wrapper.

## 2. Send a real HTTP payload to the receiver

With the lab server running, in a second terminal at the repo root:

```bash
curl -H 'Content-Type: application/json' \
  --data-binary @web/c5/sample-1200.json \
  http://127.0.0.1:8770/api/scene
```

Expected response: `{"ok":true,"seq":1,"receivedBytes":849}`. Click **Nhận từ server** on the web page to receive the current snapshot. Repeat with `sample-300.json` to see a lower-detail scene. The lab polls every 500ms and only updates when a new packet is received; it does not run AI or continuously rebuild identical geometry. This proves the isolated receiver contract, not radio or end-to-end UAV performance.

## 3. Tests

```bash
python -m pytest -q tests/test_semantic_scene_v2.py
```

25 tests cover byte budget, priority, semantic mask conversion, legacy conversion, schema rejection, API receive and static page. Chromium UI tested using inline fixtures because direct browser navigation to localhost was blocked in the build environment. Actual HTTP receiver separately tested using curl. No YOLO/segmentation inference or real network was tested. No full regression suite run (ONNX Runtime unavailable in build environment).

## 4. Standalone lab files only

- `core/semantic_scene_v2.py`: codec, mask adapter, legacy adapter.
- `scripts/c5_scene_lab.py`: standalone local receiver.
- `scripts/c5_sample.py`: fixture generation (synthetic data).
- `web/c5/`: renderer, styles, four fixtures.
- `tests/test_semantic_scene_v2.py`: unit/integration tests.
- `docs/C5_SEMANTIC_STANDARD.md`: protocol and visual specification.

Do not deploy this lab publicly; it lacks authentication, persistence, multi-device isolation and operational validation. Original C5 remains baseline for later integration. GPS, delta streaming and actual model training are not in this release. All four views now retain water-contact state, and the flood summary shows optional depth bins and unknown coverage. Use the supplied synthetic fixture to test; older packets display unknown. Browser check used inline fixtures; backend HTTP contract verified with TestClient.
