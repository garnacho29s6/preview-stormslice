# StormSlice Live UAV v4 — Command Center + GPS hotfix

Apply over Live UAV v3, from project root. Stop server first.

```bash
unzip -o ~/Downloads/StormSlice-Live-UAV-v4.zip -d .
python server.py --host 0.0.0.0 --port 8765 --cert cert.pem --key key.pem
```

Open `/command` on PC and `/uav` on phone. Reload both (Firefox Mac Cmd+Shift+R). Header of the new Command Center reads PROTOTYPE · LAN · V4. Select LAN in Command Center for initial test. Turn GPS on without starting camera; phone should show Server đã nhận when backend ACKs the position. Command Center should show coordinates and GPS cập nhật, even if camera is off. Then start camera. Choose 10/30/60 seconds as appropriate. Turn GPS off to clear shared position.

GPS now opens the existing UAV connection independently of the camera and resends a recent fix on reconnect; it uses an explicit request/ACK and separate budgeted packets, not per-frame transmission. GPS delivery to command is still subject to simulated bandwidth and offline state; during outage only the previous delivered position remains. The server tracks whether a valid GPS fix was received without leaking coordinates through diagnostic status. Existing camera/AI, frame selector, offline event buffer, and lab simulation remain. Mobile appearance unchanged (same CSS bytes); only JS connection/GPS behavior and asset URLs changed. Command CSS and JS have unique v4 names; HTML responses no-store to prevent a mixed-version cache. Map invalidates its dimensions when the layout changes.

If GPS still fails: phone status Đã định vị · chờ kết nối means local fix only, Server đã nhận means backend accepted it. If command says Đang chuyển vị trí, wait for budget or select LAN; verify both URLs point to same server/port. GET /api/live/status exposes gpsReceived/connected/gpsVersion for diagnostics, not the coordinates. GPS is the phone position, not a detected person's position. Use trusted HTTPS and grant location permission on the phone. Only one active UAV connection is supported, close other phone tabs.

Verification: 8 backend tests passed, JS syntax passed. Chromium layout rendered via inline assets at 1440/1024/390 without horizontal overflow; mock geolocation and mocked WebSocket browser test showed GPS-only ACK, display and opt-out. Browser access to localhost blocked by sandbox; real network, real map tiles, phone sensors and ONNX inference not tested here. No changes to Engineering Lab, model, 5G modules, requirements or server.py. Preview shows map fallback because external map library was not loaded in the isolated render.
