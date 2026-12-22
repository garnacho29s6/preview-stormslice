# StormSlice C5 — Semantic Scene Standard v1.1 — Flood Awareness

Status: experimental / P1–P3. Based on `stormslice-5g-main(1).zip` and `TEAM_GUIDE.md`. Existing SS-TXT-1, network engine, and dashboards are unchanged. This document defines a proposed internal protocol, not an industry standard.

## 1. Scope and topology

Camera → existing YOLO-SAR + future semantic segmentation → mask/vector adapter → SS-TXT-2 encoder → constrained link → scene receiver → browser renderer.

This release implements the encoder, canonical mask adapter, validation, independent local receiver, static renderer, and synthetic fixtures. It does not implement AI training, real UAV inference, Open5GS routing, delta updates, or true geographic registration. The independent receiver holds only the last snapshot in RAM. Run it on localhost for trusted testing; no authentication or multi-UAV isolation. Do not expose to public networks.

All object positions and region vertices are normalized **image-plane** coordinates. The 2.5D extrusion is illustrative geometry, not a measured building height or evidence that someone is standing on a roof. No water-depth estimate from RGB or brightness. No real thermal rendering. Aerial and oblique images need camera calibration/pose and terrain before projection to geographic coordinates.

## 2. Canonical visual vocabulary (SSVS v1)

| Terrain ID | Meaning | Color | Shape |
|---|---|---|---|
| 0 | Unknown or uncovered | #263744 | Hatched area |
| 1 | Visible water / inundation | #286D8E | Polygon or grid |
| 2 | Building | #B67C57 | Footprint; schematic extrusion in iso |
| 3 | Road | #89989E | Polygon or grid |
| 4 | Vegetation | #43876D | Region, not invented individual trees |
| 5 | Ground | #ACA58B | Polygon or grid |
| 6 | Flooded road | #4E99B6 | Region |
| 7 | Flooded building | #9F755F | Region / schematic extrusion |

| Object ID class | Meaning | Color | Symbol |
|---|---|---|---|
| 1 | Person | #F4999B | Human pictogram |
| 2 | Boat | #F1C46B | Hull |
| 3 | Vehicle | #BDADE9 | Vehicle pictogram |
| 4 | Hazard | #FFB381 | Warning triangle |

Object colors denote class, not rescue urgency. Confidence is a model output; urgency/status is separate and should originate from verified operator policy. Default 0 (unverified). Do not infer distress from confidence alone. Status codes: 0 unverified, 1 review, 2 high priority, 3 urgent, 4 resolved. UI lists state explicitly.

Relative elevation: ten ordered colors #3A6B66, #4A8172, #6B987C, #91AC83, #B5BD92, #C8B69A, #BBA18B, #C5B4A4, #D5CCBE, #E9E5DC. Values 0–9 represent a relative ordinal field, not meters. `?` is unknown. No elevation layer if missing. Do not derive elevation from image brightness. A monocular depth estimate alone is camera-relative depth, not a geographic elevation field. Water depth (meters) is a separate optional layer `d`; it is not inferred from RGB brightness or ordinal elevation. Use one water color in absence of validated depth. Synthetic depth fixtures are labeled explicitly.

## 3. Wire format SS-TXT-2

Compact ASCII JSON, no whitespace, at most **1,200 UTF-8 bytes** (application payload, excluding TCP/IP/TLS/ACK/retransmissions). Full snapshots only for this release. No raw image, crop, base64 or generated image on the receiver route.

```json
{"v":"SS-TXT-2","s":1,"t":1796550000000,"a":[1280,720],"o":[[1,1,364,220,24,52,94,0]],"n":0,"r":[[2,[300,180,495,170,510,360,315,375]]]}
```

- `v`: version. `s`: snapshot sequence 0..2^31-1. `t`: timestamp milliseconds Unix epoch.
- `a`: source image width,height. Image plane origin top-left; x right, y down; all spatial values quantized to 0..1023.
- `o`: arrays `[id,class,x,y,w,h,confidence_pct,status]`, bbox top-left and size. A person may append ninth field `f` (see section 7); 8-field records remain accepted and mean unknown contact. IDs unique per snapshot; persistent IDs require actual tracking. `n`: count of input objects omitted by budget, NOT detector miss count.
- `r`: ordered list `[class,[x1,y1,x2,y2,...]]`; polygon winding not required, last point implicitly connects to first. Later regions overlay earlier regions. Uncovered areas unknown. Holes are not encoded directly. Polygon representation should be rejected if its raster fidelity is inadequate.
- `g`: alternative to `r`, `[grid_width,grid_height,class_chars]`; one ASCII digit per cell, row-major. Never send both. 0 is unknown. This is JSON encoding, not 3-bit packing yet.
- `z`: optional `[width,height,ordinal_chars]` where chars are 0–9 or `?`. Only send validated relative elevation estimates, not raw intensity. Fixture z is synthetic.
- No GPS in this version. Send separate telemetry later, with timestamps and accuracy. If pose is needed for target projection, timestamp-matched telemetry must not be assumed from an old GPS update.

## 4. Encoder selection policy

1. Reserve header and omitted-count field. Prioritize operator-reviewed urgent/high status, then people with signs of water contact, then people/boats, then model confidence. Add objects while budget permits; omitted count is explicit. This is a simple heuristic, not an optimized scheduler or proof of safety.
2. Append the optional metric depth layer if it fits (after objects, before terrain). Then try vector regions, then grids of decreasing resolution. From a canonical class mask, `from_mask()` uses OpenCV contours + polygon approximation. A vector candidate must reach 0.90 overall raster agreement and 0.65 per-present-class IoU against the **input mask**, not ground truth. If it fails, use grid candidates. The thresholds are preliminary.
3. Append relative elevation only if there is space. Missing terrain/elevation remains unknown.
4. `validate()` checks structure, ranges, unique IDs, byte limit and disallows extra fields. Real-time target scheduling, temporal deltas, keyframe acknowledgements and loss recovery remain later work.

Example fixtures (same synthetic scene):

| Budget | Bytes | Objects | Omitted | Terrain | Elevation |
|---:|---:|---:|---:|---|---|
|1200|849|5|0|11 polygons|synthetic 8×5|
|600|510|5|0|16×9 grid|synthetic 8×5|
|300|299|5|0|none|none|
|160|148|3|2|none|none|

The 1200/600/300 B fixtures include a synthetic 12×7 metric-depth bin grid. The 160 B fixture has only three people; boat and vehicle omitted. At 2 snapshots/s, 849 bytes × 2 × 8 = 13.584 kbps payload. This is a computed illustrative bitrate, not measured network throughput. The receiver measures actual body byte count but not total network overhead.

## 5. Training interface (next phase)

Keep existing YOLO-SAR for objects. Train segmentation to yield integer canonical labels per pixel, mapping the source dataset taxonomy explicitly. Preserve unknown classes as 0. No requirement to train a generative image model. Use `from_mask(mask)` → `encode(..., regions=regions, grids=grids)` with real detector outputs normalized to 0..1023. When comparing models, report per-class IoU against human labels, small-object recall, decoded IoU, omitted-object rate, bytes/frame, actual network overhead, delivery latency, and compute/memory. Evaluate on held-out events/videos to avoid leakage. Segmentation and detection may operate at different rates; track stale results explicitly. Add delta snapshots only after robust full snapshots work.

## 6. Compatibility and safety

SS-TXT-1 can be imported in the lab: only supported person, boat, vehicle boxes are converted; HSV terrain, pseudo-thermal values, old urgency and GPS are discarded. Adapter assumes 1280×720 because SS-TXT-1 lacks image dimensions. Converted IDs are snapshot-local. No claim of AI quality or real deployment. No inference on server: only validation, state and browser rendering. Current renderer uses SVG, does not redraw on an animation loop, and changes views locally. It is not benchmarked for high-frequency large scenes.


## 7. Flood Awareness extension (v1.1)

All four views use one shared per-person state; it remains independent of the YOLO detection score, location, and operator urgency. A person record may append one integer to the eight existing fields: `[id,class,x,y,w,h,confidence_pct,status,f]`. This adds two ASCII bytes to a typical JSON record. Codes:

| f | Meaning |
|---:|---|
| absent / 0 | Unknown, including insufficient visibility |
| 1 | No visible water contact (not a safety guarantee) |
| 2 | Possible water contact, level unknown |
| 3 | Apparent waterline below waist |
| 4 | Apparent waterline waist to chest |
| 5 | Apparent waterline chest or above |

These are ordinal observations, not depth in meters or automatically assigned rescue priority. Bbox overlap is not proof of immersion. `infer_water_contact(mask,bbox,feet_visible=False)` is a preliminary image-plane heuristic returning only 0/1/2. It requires same-frame canonical segmentation and appropriately aligned bounding boxes. It cannot predict levels 3–5. Small/truncated/ambiguous observations should be unknown; boats, roofs, perspective, occlusion and detector errors can confound it. Future work: annotate contact and body waterline, use human instance masks or pose cues and a dedicated classifier, calibrate confidence and test on held-out flood scenes. Do not assign a positive depth from the terrain mask or from bounding-box height alone.

The optional `d:[width,height,level_chars,source]` is a separate image-plane depth grid. ASCII codes: `?` unknown; `0` observed no inundation; `1` (0,0.3] m; `2` (0.3,0.6] m; `3` (0.6,1] m; `4` >1 m. Source 1 declares measurement, 2 declares calibrated estimate, 3 declares synthetic data. Receiver validates syntax but cannot verify measurement provenance. Only send metric bins when a suitable method exists (calibrated depth / terrain and water level, validated references, or measurement). Neither relative camera depth nor water classification establishes metric flood depth. The UI displays the declared source, known-cell coverage and highest received bin, not a maximum over the physical scene. Grid-cell counts are not geographic area. No grid means unknown; missing person state means unknown, not dry. 2.5D building water bands are schematic, not measurements. 

This optional-field extension keeps the `SS-TXT-2` name. Updated receiver accepts v1 packets; **v1 receiver/renderer will reject new fields**. Upgrade lab sender and receiver together. The main C1–C6 dashboard is not modified; integration later must share the schema, status cue, and source metadata in every mode. In offline C6 retain last state with timestamp and mark stale, never assert current water contact. No real AI training or physical flood-depth validation is included.
