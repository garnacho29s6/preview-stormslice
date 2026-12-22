"use strict";

const BTS_LAT = 22.5765;
const BTS_LON = 103.9020;

const state = {
  roaming_ues: 650,
  distance_km: 2.1,
  rain_mm_h: 85,
  qod_enabled: false,
  sync_open5gs: false,
  semantic_fallback_enabled: true,
  privacy_mask_enabled: true,
  carrier_band: "n78_3700",
  view_mode: "rgb", // "rgb" | "thermal" | "c5_thermal" | "c5_iso3d"
  model_profile: "sar_uav_3class",
  forced_tier: null, // null | "C1".."C6"
  input_source: "DEMO", // "DEMO" | "LIVE_CAMERA" | "VIDEO_REPLAY"
  chart_paused: false,
  metrics: null,
  vision: null,
  adaptiveState: null,
  preDropReport: null,
  history: [],
  dispatchedIds: new Set(),
  lastBenchPayload: null,
  activeBenchTab: "c1c6",
  activeCamaraTab: "qod",
  seedTick: 2026,
};

let mapObj = null;
let cbandCircle = null;
let n28Circle = null;
let uavMarker = null;
let linkLine = null;
let survivorLayer = null;

// Live Camera / Video Replay loop handles
let mediaStream = null;
let frameLoopTimer = null;
let frameInFlight = false;
let resetTrackerNextFrame = false;
let reconAnimHandle = null;
let reconPhase = 0;

const els = {
  sliderUes: document.getElementById("sliderUes"),
  sliderDist: document.getElementById("sliderDist"),
  sliderRain: document.getElementById("sliderRain"),
  outUes: document.getElementById("outUes"),
  outDist: document.getElementById("outDist"),
  outRain: document.getElementById("outRain"),
  chkQoD: document.getElementById("chkQoD"),
  chkSyncOpen5gs: document.getElementById("chkSyncOpen5gs"),
  chkSemantic: document.getElementById("chkSemantic"),
  chkPrivacy: document.getElementById("chkPrivacy"),
  modePill: document.getElementById("modePill"),
  wsStatusBadge: document.getElementById("wsStatusBadge"),
  linkRiskBadge: document.getElementById("linkRiskBadge"),
  statusSummary: document.getElementById("statusSummary"),
  offlineCountBadge: document.getElementById("offlineCountBadge"),
  mcsBadge: document.getElementById("mcsBadge"),
  rainLossBadge: document.getElementById("rainLossBadge"),
  hiBandName: document.getElementById("hiBandName"),
  valRsrpC: document.getElementById("valRsrpC"),
  valRsrpN28: document.getElementById("valRsrpN28"),
  barRsrpC: document.getElementById("barRsrpC"),
  barRsrpN28: document.getElementById("barRsrpN28"),
  activeBandLabel: document.getElementById("activeBandLabel"),
  prbCountBadge: document.getElementById("prbCountBadge"),
  prbGrid: document.getElementById("prbGrid"),
  uavRealImg: document.getElementById("uavRealImg"),
  reconCanvas: document.getElementById("reconCanvas"),
  hiddenSourceVideo: document.getElementById("hiddenSourceVideo"),
  hiddenCaptureCanvas: document.getElementById("hiddenCaptureCanvas"),
  visionCodecStats: document.getElementById("visionCodecStats"),
  inputSourceBadge: document.getElementById("inputSourceBadge"),
  sinrBadge: document.getElementById("sinrBadge"),
  kpiUplink: document.getElementById("kpiUplink"),
  kpiUplinkReq: document.getElementById("kpiUplinkReq"),
  kpiLatency: document.getElementById("kpiLatency"),
  kpiP95: document.getElementById("kpiP95"),
  kpiPrb: document.getElementById("kpiPrb"),
  kpiSpectral: document.getElementById("kpiSpectral"),
  kpiLoss: document.getElementById("kpiLoss"),
  kpiSave: document.getElementById("kpiSave"),
  kpiRecall: document.getElementById("kpiRecall"),
  kpiInfer: document.getElementById("kpiInfer"),
  kpiDeadline: document.getElementById("kpiDeadline"),
  kpiTierSub: document.getElementById("kpiTierSub"),
  kpiSos: document.getElementById("kpiSos"),
  kpiData: document.getElementById("kpiData"),
  kpiBurstSub: document.getElementById("kpiBurstSub"),
  realBurstBadge: document.getElementById("realBurstBadge"),
  triageList: document.getElementById("triageList"),
  triageCountBadge: document.getElementById("triageCountBadge"),
  apiConsole: document.getElementById("apiConsole"),
  qodSessionBadge: document.getElementById("qodSessionBadge"),
  historyCanvas: document.getElementById("historyCanvas"),
  linkTrackerBars: document.getElementById("linkTrackerBars"),
  linkIntegrityPct: document.getElementById("linkIntegrityPct"),
  dotUplink: document.getElementById("dotUplink"),
  dotRecall: document.getElementById("dotRecall"),
  appShell: document.getElementById("appShell"),
  btnToggleSidebar: document.getElementById("btnToggleSidebar"),
  dockTabTriage: document.getElementById("dockTabTriage"),
  dockTabProtocol: document.getElementById("dockTabProtocol"),
  dockPanelTriage: document.getElementById("dockPanelTriage"),
  dockPanelProtocol: document.getElementById("dockPanelProtocol"),
  btnToggleChartPause: document.getElementById("btnToggleChartPause"),
  btnViewRgb: document.getElementById("btnViewRgb"),
  btnViewThermal: document.getElementById("btnViewThermal"),
  btnViewC5Thermal: document.getElementById("btnViewC5Thermal"),
  btnViewC53D: document.getElementById("btnViewC53D"),
  btnSrcDemo: document.getElementById("btnSrcDemo"),
  btnSrcLiveCam: document.getElementById("btnSrcLiveCam"),
  btnSrcDemoVideo: document.getElementById("btnSrcDemoVideo"),
  fileUploadVideo: document.getElementById("fileUploadVideo"),
  selAiProfile: document.getElementById("selAiProfile"),
  fileUploadScene: document.getElementById("fileUploadScene"),
  btnDownloadPacket: document.getElementById("btnDownloadPacket"),
  btnPreDropReport: document.getElementById("btnPreDropReport"),
  btnFlushOffline: document.getElementById("btnFlushOffline"),
  btnOpenBenchmark: document.getElementById("btnOpenBenchmark"),
  btnCloseModal: document.getElementById("btnCloseModal"),
  btnExportCsv: document.getElementById("btnExportCsv"),
  benchmarkModal: document.getElementById("benchmarkModal"),
  benchTableBody: document.querySelector("#benchTable tbody"),
  c1c6TableBody: document.querySelector("#c1c6Table tbody"),
  b1b4TableBody: document.querySelector("#b1b4Table tbody"),
  techTableBody: document.querySelector("#techTable tbody"),
  ffmpegTableBody: document.querySelector("#ffmpegTable tbody"),
  tabQoD: document.getElementById("tabQoD"),
  tabLoc: document.getElementById("tabLoc"),
  tabStatus: document.getElementById("tabStatus"),
  tabOpen5gs: document.getElementById("tabOpen5gs"),
  tabPreDrop: document.getElementById("tabPreDrop"),
  tabTextC5: document.getElementById("tabTextC5"),
};

function setKpiTone(el, tone, dotEl = null) {
  if (el) {
    el.classList.remove("good", "warn", "bad");
    if (tone) el.classList.add(tone);
  }
  if (dotEl) {
    dotEl.classList.remove("good", "warn", "bad");
    if (tone) dotEl.classList.add(tone);
  }
}

function setActiveDockTab(tabName) {
  const isProtocol = tabName === "protocol";
  if (els.dockTabTriage) {
    els.dockTabTriage.classList.toggle("active", !isProtocol);
    els.dockTabTriage.setAttribute("aria-selected", !isProtocol ? "true" : "false");
  }
  if (els.dockTabProtocol) {
    els.dockTabProtocol.classList.toggle("active", isProtocol);
    els.dockTabProtocol.setAttribute("aria-selected", isProtocol ? "true" : "false");
  }
  if (els.dockPanelTriage) els.dockPanelTriage.classList.toggle("hidden", isProtocol);
  if (els.dockPanelProtocol) els.dockPanelProtocol.classList.toggle("hidden", !isProtocol);
}

function classifyLinkHealth(m) {
  if (!m) return "warn";
  const loss = Number(m.packet_loss_pct ?? 0);
  const recall = Number(m.ai_survivor_recall_pct ?? 0);
  if (m.operating_mode === "OFFLINE_STORE_FORWARD" || loss > 10 || recall < 55) return "bad";
  if (loss <= 2.5 && recall >= 88 && m.operating_mode !== "C5_TEXT_VISUAL") return "ok";
  return "warn";
}

function renderLinkTracker() {
  if (!els.linkTrackerBars) return;
  const totalSlots = 48;
  const hist = state.history;
  const emptyCount = Math.max(0, totalSlots - hist.length);
  const frag = document.createDocumentFragment();
  for (let i = 0; i < emptyCount; i++) {
    const tick = document.createElement("span");
    tick.className = "tracker-tick";
    frag.appendChild(tick);
  }
  let healthy = 0;
  hist.forEach((pt) => {
    const tick = document.createElement("span");
    const st = pt.status || "ok";
    if (st !== "bad") healthy += 1;
    tick.className = `tracker-tick ${st}`;
    tick.title = `Uplink ${pt.ul.toFixed(1)} Mbps • Trễ ${pt.lat.toFixed(0)} ms`;
    frag.appendChild(tick);
  });
  els.linkTrackerBars.innerHTML = "";
  els.linkTrackerBars.appendChild(frag);
  if (els.linkIntegrityPct && hist.length) {
    const pct = Math.round((healthy / hist.length) * 100);
    els.linkIntegrityPct.textContent = `Ổn định: ${pct}%`;
  }
}

function rsrpToPercent(dbm) {
  return Math.max(4, Math.min(100, ((dbm + 125) / 55) * 100));
}

function destPoint(lat, lon, distKm, bearingDeg = 48) {
  const rad = (bearingDeg * Math.PI) / 180;
  const dLat = (distKm * Math.cos(rad)) / 111.32;
  const dLon = (distKm * Math.sin(rad)) / (111.32 * Math.cos((lat * Math.PI) / 180));
  return [lat + dLat, lon + dLon];
}

function haversineKm(lat1, lon1, lat2, lon2) {
  const R = 6371;
  const dLat = ((lat2 - lat1) * Math.PI) / 180;
  const dLon = ((lon2 - lon1) * Math.PI) / 180;
  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos((lat1 * Math.PI) / 180) * Math.cos((lat2 * Math.PI) / 180) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.sqrt(a));
}

function initTacticalMap() {
  if (typeof L === "undefined") {
    document.getElementById("tacticalMap").innerHTML =
      '<div class="map-offline-fallback">Chế độ bản đồ ngoại tuyến (Bát Xát, Lào Cai 22.5765°N, 103.9020°E)</div>';
    return;
  }

  mapObj = L.map("tacticalMap", { zoomControl: true, attributionControl: false }).setView([BTS_LAT, BTS_LON], 12);
  const esriSat = L.tileLayer(
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    { maxZoom: 18 }
  ).addTo(mapObj);
  const osmMap = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 18 });
  L.control.layers({ "Vệ tinh Lào Cai": esriSat, "Đường sá OSM": osmMap }, null, { position: "bottomleft" }).addTo(mapObj);

  n28Circle = L.circle([BTS_LAT, BTS_LON], {
    radius: 9500,
    color: "#10b981",
    weight: 1.5,
    dashArray: "6 5",
    fillColor: "#10b981",
    fillOpacity: 0.06,
  }).addTo(mapObj);

  cbandCircle = L.circle([BTS_LAT, BTS_LON], {
    radius: 3500,
    color: "#38bdf8",
    weight: 2,
    fillColor: "#38bdf8",
    fillOpacity: 0.12,
  }).addTo(mapObj);

  L.circleMarker([BTS_LAT, BTS_LON], {
    radius: 7,
    color: "#ffffff",
    fillColor: "#38bdf8",
    fillOpacity: 1,
    weight: 2,
  })
    .bindTooltip("Trạm BTS / Xe COW 5G SA (Bát Xát)", { direction: "top" })
    .addTo(mapObj);

  const uavPos = destPoint(BTS_LAT, BTS_LON, state.distance_km);
  linkLine = L.polyline([[BTS_LAT, BTS_LON], uavPos], { color: "#ef4444", weight: 2.5 }).addTo(mapObj);

  uavMarker = L.marker(uavPos, {
    draggable: true,
    icon: L.divIcon({
      className: "uav-pin",
      html: '<div class="uav-pin-dot"></div>',
      iconSize: [14, 14],
      iconAnchor: [7, 7],
    }),
  })
    .bindTooltip("UAV Trinh sát (Kéo để đổi cự ly!)", { direction: "top" })
    .addTo(mapObj);

  uavMarker.on("dragend", () => {
    const pos = uavMarker.getLatLng();
    const dKm = Math.max(0.5, Math.min(10.8, haversineKm(BTS_LAT, BTS_LON, pos.lat, pos.lng)));
    state.distance_km = Number(dKm.toFixed(1));
    state.forced_tier = null;
    els.sliderDist.value = state.distance_km;
    refreshSimulation(true);
  });

  survivorLayer = L.layerGroup().addTo(mapObj);
}

function updateTacticalMap(m, targets) {
  if (!mapObj) return;
  const hiBase = state.carrier_band === "n41_2600" ? 4100 : 3550;
  const cbandRadiusM = Math.max(1900, hiBase - state.rain_mm_h * 7.5);
  cbandCircle.setRadius(cbandRadiusM);

  const uavPos = destPoint(BTS_LAT, BTS_LON, state.distance_km);
  uavMarker.setLatLng(uavPos);
  const linkColor =
    m.operating_mode === "FULL_5G_QOD"
      ? "#38bdf8"
      : m.operating_mode === "SEMANTIC_700MHZ"
      ? "#10b981"
      : m.operating_mode === "C5_TEXT_VISUAL"
      ? "#f59e0b"
      : "#ef4444";
  linkLine.setLatLngs([[BTS_LAT, BTS_LON], uavPos]);
  linkLine.setStyle({ color: linkColor });

  survivorLayer.clearLayers();
  (targets || []).forEach((t) => {
    if (!Number.isFinite(t.lat) || !Number.isFinite(t.lon)) return;
    const col = t.urgency === "CRITICAL" ? "#ef4444" : "#f59e0b";
    L.circleMarker([t.lat, t.lon], {
      radius: 5,
      color: col,
      fillColor: col,
      fillOpacity: 0.85,
      weight: 1.5,
    })
      .bindTooltip(`${t.id}: ${t.label}${t.cep_meters ? ` (±${t.cep_meters}m)` : ""}`)
      .addTo(survivorLayer);
    if (Number.isFinite(t.cep_meters) && t.cep_meters > 0) {
      L.circle([t.lat, t.lon], {
        radius: t.cep_meters,
        color: col,
        weight: 1,
        dashArray: "3 3",
        fillOpacity: 0.08,
      }).addTo(survivorLayer);
    }
  });
}

function renderPrbGrid(gridSample, m) {
  els.prbCountBadge.textContent = `SAR: ${m.sar_prbs_allocated} / ${m.total_prbs} PRB`;
  els.prbGrid.innerHTML = "";
  (gridSample || []).forEach((code) => {
    const d = document.createElement("div");
    d.className = `prb-cell c${code}`;
    els.prbGrid.appendChild(d);
  });
}

const reducedMotionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");

function setPressed(el, active) {
  if (!el) return;
  el.classList.toggle("active", Boolean(active));
  el.setAttribute("aria-pressed", active ? "true" : "false");
}

function updateViewCanvasVisibility() {
  const isRecon = state.view_mode === "c5_thermal" || state.view_mode === "c5_iso3d";
  els.uavRealImg.classList.toggle("hidden", isRecon);
  els.reconCanvas.classList.toggle("hidden", !isRecon);

  setPressed(els.btnViewRgb, state.view_mode === "rgb");
  setPressed(els.btnViewThermal, state.view_mode === "thermal");
  setPressed(els.btnViewC5Thermal, state.view_mode === "c5_thermal");
  setPressed(els.btnViewC53D, state.view_mode === "c5_iso3d");

  if (isRecon) {
    if (reducedMotionQuery.matches) {
      if (reconAnimHandle) {
        cancelAnimationFrame(reconAnimHandle);
        reconAnimHandle = null;
      }
      if (state.vision?.textScene && window.StormSliceReconstructor) {
        const mode = state.view_mode === "c5_iso3d" ? "iso3d" : "thermal";
        window.StormSliceReconstructor.render(els.reconCanvas, state.vision.textScene, mode, 0);
      }
    } else if (!reconAnimHandle) {
      const step = () => {
        reconPhase += 0.04;
        if (state.vision?.textScene && window.StormSliceReconstructor) {
          const mode = state.view_mode === "c5_iso3d" ? "iso3d" : "thermal";
          window.StormSliceReconstructor.render(els.reconCanvas, state.vision.textScene, mode, reconPhase);
        }
        reconAnimHandle = requestAnimationFrame(step);
      };
      reconAnimHandle = requestAnimationFrame(step);
    }
  } else if (reconAnimHandle) {
    cancelAnimationFrame(reconAnimHandle);
    reconAnimHandle = null;
  }
}

function renderVisionBlock(v) {
  if (!v) return;
  const mi = v.modelInfo || {};
  const tm = mi.testMetrics || {};
  const aiTag = mi.profileId === "sar_sahi_fusion"
    ? "SAHI Fusion v4 (V4+COCO)"
    : mi.videoDualStream
    ? "Dual V4+COCO+ByteTrack"
    : mi.profileId === "sar_uav_v3"
    ? `YOLO11-SAR v3 (Tiền nhiệm${Number.isFinite(tm.mAP50) ? `, test ${(tm.mAP50 * 100).toFixed(1)}%` : ""})`
    : mi.isCustomSarTrained
    ? `${mi.profileId === "sar_uav_int8" ? "YOLO11s-SAR v4 INT8" : "YOLO11s-SAR v4 768px"}${
        Number.isFinite(tm.mAP50) ? ` (test mAP50 ${(tm.mAP50 * 100).toFixed(1)}%)` : ""
      }`
    : "YOLO11n";

  els.uavRealImg.src = v.frameDataUrl;
  const textKb = v.textScene ? v.textScene.wireKb : "--";
  const maskTxt = v.privacyNd13Applied ? ` • NĐ13(${v.privacyMaskedTargets || 0})` : "";
  els.visionCodecStats.textContent = v.textOnlyMode
    ? `${aiTag}: ${v.yoloInferenceMs}ms | C5 TEXT-ONLY ${textKb}KB (-${v.realBandwidthReductionPct}%)${maskTxt}`
    : `${aiTag}: ${v.yoloInferenceMs}ms • PSNR: ${v.framePsnrDb}dB | ROI(Q${v.roiQuality}) ${v.semanticTotalKb}KB (-${v.realBandwidthReductionPct}%)${maskTxt}`;
  els.realBurstBadge.textContent = v.textOnlyMode ? `${textKb} KB TEXT` : `${v.semanticTotalKb} KB thật`;
  els.kpiInfer.textContent = `Suy luận: ${v.yoloInferenceMs} ms`;
  if (els.kpiBurstSub) {
    els.kpiBurstSub.textContent = v.textOnlyMode ? `Text C5: ${textKb} KB` : `WebP ROI: ${v.semanticTotalKb} KB`;
  }
  updateViewCanvasVisibility();
  if (state.metrics) {
    renderTriageQueue(state.metrics, v.targets);
    updateTacticalMap(state.metrics, v.targets);
  }
}

async function syncQoDSession(enable) {
  if (enable) {
    const targetTc = state.forced_tier === "C3" ? "fallback_700mhz" : "qod_cband";
    const reqBody = {
      device: { phoneNumber: "+84980000114", ipv4Address: { publicAddress: "10.45.0.12", publicPort: 5004 } },
      applicationServer: { ipv4Address: "10.200.1.10" },
      qosProfile: "QOS_MISSION_CRITICAL_SAR",
      duration: 3600,
      enforceOpen5gsLab: state.sync_open5gs,
      targetTcProfile: targetTc,
    };
    const res = await fetch("/qod/v0/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(reqBody),
    });
    const data = await res.json();
    setActiveCamaraTab("qod");
    els.apiConsole.textContent =
      "POST /qod/v0/sessions HTTP/1.1 (GSMA CAMARA v0.11 + PFCP + Open5GS)\n" +
      JSON.stringify(data, null, 2);
  } else {
    await fetch(`/qod/v0/sessions?revoke_open5gs=${state.sync_open5gs ? "true" : "false"}`, { method: "DELETE" });
    els.apiConsole.textContent =
      "DELETE /qod/v0/sessions -> Thu hồi phiên ưu tiên QoD.\n// Quay về lập lịch Best-Effort (5QI=9).";
  }
}

async function runCamaraLocationVerify() {
  const uavPos = destPoint(BTS_LAT, BTS_LON, state.distance_km);
  const body = {
    device: { phoneNumber: "+84980000114", ipv4Address: { publicAddress: "10.45.0.12" } },
    area: { areaType: "CIRCLE", center: { latitude: Number(uavPos[0].toFixed(5)), longitude: Number(uavPos[1].toFixed(5)) }, radius: 10000 },
    maxAge: 60,
  };
  const res = await fetch("/location-verification/v1/verify", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json();
  els.apiConsole.textContent =
    "POST /location-verification/v1/verify (Chống giả mạo GPS)\n" +
    JSON.stringify(data, null, 2);
}

async function runCamaraDeviceStatus() {
  const body = {
    device: { phoneNumber: "+84980000114", ipv4Address: { publicAddress: "10.45.0.12" } },
    currentDistanceKm: state.distance_km,
    rainMmH: state.rain_mm_h,
  };
  const res = await fetch("/device-status/v0/connectivity", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json();
  els.apiConsole.textContent =
    "POST /device-status/v0/connectivity (Theo dõi Handover)\n" +
    JSON.stringify(data, null, 2);
}

function setActiveCamaraTab(name) {
  state.activeCamaraTab = name;
  const map = [
    [els.tabQoD, "qod"],
    [els.tabLoc, "loc"],
    [els.tabStatus, "status"],
    [els.tabOpen5gs, "open5gs"],
    [els.tabPreDrop, "predrop"],
    [els.tabTextC5, "textc5"],
  ];
  map.forEach(([btn, key]) => {
    if (!btn) return;
    const isSel = name === key;
    btn.classList.toggle("active", isSel);
    btn.setAttribute("aria-selected", isSel ? "true" : "false");
  });
}

async function runLiveOpen5gsProbe() {
  const tierMap = {
    C1: "c1_5g_stable",
    C2: "qod_cband",
    C3: "fallback_700mhz",
    C4: "c4_lte_4g",
    C5: "c5_extreme_weak",
    C6: "c6_offline",
  };
  const mode =
    (state.forced_tier && tierMap[state.forced_tier]) ||
    (state.metrics?.operating_mode === "FULL_5G_QOD"
      ? "qod_cband"
      : state.metrics?.operating_mode === "SEMANTIC_700MHZ"
      ? "fallback_700mhz"
      : "congested");
  const payloadBytes =
    state.forced_tier === "C5" && state.vision?.textScene
      ? Math.max(1024, state.vision.textScene.wireBytes)
      : state.vision?.semanticTotalBytes
      ? Math.max(2048, state.vision.semanticTotalBytes)
      : null;

  els.apiConsole.textContent = `// Đang đo thật qua đường hầm GTP-U trên 15 container Open5GS + UERANSIM (profile: ${mode})…`;
  const res = await fetch("/api/open5gs/probe", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mode, payload_bytes: payloadBytes }),
  });
  const data = await res.json();
  els.apiConsole.textContent =
    `LIVE 5G SA LAB — Open5GS 2.7.2 + UERANSIM 3.2.6 (uesimtun0 -> GTP-U -> MEC)\n` +
    JSON.stringify(data, null, 2);
}

function updateTierStrip(activeTier, adaptiveState) {
  document.querySelectorAll(".tier-btn[data-tier]").forEach((btn) => {
    setPressed(btn, btn.dataset.tier === activeTier);
  });
  if (adaptiveState && els.linkRiskBadge) {
    const risk = adaptiveState.linkDropRisk || "STABLE";
    els.linkRiskBadge.textContent = `LINK: ${risk}`;
    els.linkRiskBadge.className = "risk-pill";
    if (risk === "ELEVATED") els.linkRiskBadge.classList.add("elevated");
    else if (risk === "IMMINENT_DROP" || risk === "LINK_LOST") els.linkRiskBadge.classList.add("imminent");
  }
}

async function refreshSimulation(includeVision = true) {
  els.outUes.textContent = `${state.roaming_ues} UE`;
  els.outDist.textContent = `${state.distance_km.toFixed(1)} km`;
  els.outRain.textContent = `${state.rain_mm_h} mm/h`;
  els.hiBandName.textContent = state.carrier_band === "n41_2600" ? "Băng n41 2,6 GHz (Viettel)" : "Băng n78 3,7 GHz (VNPT/MBF)";

  const res = await fetch("/api/simulate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      roaming_ues: state.roaming_ues,
      distance_km: state.distance_km,
      rain_mm_h: state.rain_mm_h,
      qod_enabled: state.qod_enabled,
      semantic_fallback_enabled: state.semantic_fallback_enabled,
      privacy_mask_enabled: state.privacy_mask_enabled,
      carrier_band: state.carrier_band,
      view_mode: state.view_mode === "thermal" ? "thermal" : "rgb",
      model_profile: state.model_profile,
      forced_tier: state.forced_tier,
      include_vision: includeVision && state.input_source === "DEMO",
      seed: state.seedTick,
    }),
  });
  const payload = await res.json();
  const m = payload.metrics;
  state.metrics = m;
  state.adaptiveState = payload.adaptiveState;
  if (payload.preDropReport) state.preDropReport = payload.preDropReport;
  if (payload.vision && state.input_source === "DEMO") state.vision = payload.vision;
  els.qodSessionBadge.textContent = String(payload.activeQoDSessions || 0);
  if (els.offlineCountBadge) els.offlineCountBadge.textContent = String(payload.offlineQueueSize || 0);

  if (!state.chart_paused) {
    state.history.push({ ul: m.sar_uplink_mbps, lat: m.e2e_latency_ms, status: classifyLinkHealth(m) });
    if (state.history.length > 48) state.history.shift();
  }

  // Status banner & C1..C6 bar
  els.modePill.textContent = `${m.adaptive_tier || "C2"} • ${m.operating_mode}`;
  els.modePill.className = "mode-pill";
  if (m.operating_mode === "FULL_5G_QOD" || m.operating_mode === "BEST_EFFORT_NORMAL") els.modePill.classList.add("ok");
  else if (m.operating_mode === "SEMANTIC_700MHZ" || m.operating_mode === "C4_4G_ROI_META") els.modePill.classList.add("warn");
  els.statusSummary.textContent = m.summary_vi;
  updateTierStrip(m.adaptive_tier || "C2", payload.adaptiveState);

  // PHY / Spectrum bars
  els.mcsBadge.textContent = `${m.modulation} • CQI-${m.cqi_index}`;
  els.rainLossBadge.textContent = `Mưa: ${m.rain_loss_cband_db} / ${m.rain_loss_n28_db} dB`;
  els.valRsrpC.textContent = `${m.rsrp_cband_dbm} dBm`;
  els.valRsrpN28.textContent = `${m.rsrp_n28_dbm} dBm`;
  els.barRsrpC.style.transform = `scaleX(${(rsrpToPercent(m.rsrp_cband_dbm) / 100).toFixed(3)})`;
  els.barRsrpC.className = `bar-fill ${m.rsrp_cband_dbm >= -114 ? "cyan" : "dead"}`;
  els.barRsrpN28.style.transform = `scaleX(${(rsrpToPercent(m.rsrp_n28_dbm) / 100).toFixed(3)})`;
  els.barRsrpN28.className = `bar-fill ${m.rsrp_n28_dbm >= -117 ? "emerald" : "dead"}`;
  els.activeBandLabel.textContent = m.active_band;
  els.sinrBadge.textContent = `SINR: ${m.sinr_db} dB`;

  renderPrbGrid(m.prb_grid_sample, m);
  if (state.vision) renderVisionBlock(state.vision);

  // 8 KPI cards (covering all 7 required metrics + PRB)
  const ulTone = m.sar_uplink_mbps >= m.required_uplink_mbps * 0.85 ? "good" : m.sar_uplink_mbps > 0 ? "warn" : "bad";
  els.kpiUplink.textContent = `${m.sar_uplink_mbps.toFixed(2)} Mbps`;
  els.kpiUplinkReq.textContent = `Yêu cầu: ${m.required_uplink_mbps.toFixed(2)} Mbps`;
  setKpiTone(els.kpiUplink, ulTone, els.dotUplink);

  els.kpiLatency.textContent = `${m.e2e_latency_ms.toFixed(1)} ms`;
  els.kpiP95.textContent = `P95: ${m.p95_latency_ms.toFixed(1)} ms`;
  setKpiTone(els.kpiLatency, m.e2e_latency_ms <= 50 ? "good" : m.e2e_latency_ms <= 220 ? "warn" : "bad");

  els.kpiPrb.textContent = `${m.cell_prb_util_pct.toFixed(1)}%`;
  els.kpiSpectral.textContent = `${m.spectral_eff_bps_hz} bps/Hz`;
  setKpiTone(els.kpiPrb, m.cell_prb_util_pct < 86 ? "good" : m.cell_prb_util_pct < 95 ? "warn" : "bad");

  els.kpiLoss.textContent = `${m.packet_loss_pct.toFixed(2)}%`;
  els.kpiSave.textContent = `Tiết kiệm: ${m.bandwidth_saving_pct}%`;
  setKpiTone(els.kpiLoss, m.packet_loss_pct <= 2 ? "good" : m.packet_loss_pct <= 10 ? "warn" : "bad");

  const recTone = m.ai_survivor_recall_pct >= 88 ? "good" : m.ai_survivor_recall_pct >= 60 ? "warn" : "bad";
  els.kpiRecall.textContent = `${m.ai_survivor_recall_pct.toFixed(1)}%`;
  setKpiTone(els.kpiRecall, recTone, els.dotRecall);

  const ddl = Number(m.deadline_success_rate_pct ?? 0);
  els.kpiDeadline.textContent = `${ddl.toFixed(1)}%`;
  els.kpiTierSub.textContent = m.adaptive_tier || "C2";
  setKpiTone(els.kpiDeadline, ddl >= 90 ? "good" : ddl >= 60 ? "warn" : "bad");

  els.kpiSos.textContent = `${m.citizen_sos_delivery_pct.toFixed(2)}%`;
  setKpiTone(els.kpiSos, m.citizen_sos_delivery_pct >= 98 ? "good" : m.citizen_sos_delivery_pct >= 85 ? "warn" : "bad");

  const dataMb = Number(m.data_consumption_mb_min ?? 0);
  els.kpiData.textContent = `${dataMb.toFixed(2)} MB/p`;
  setKpiTone(els.kpiData, dataMb <= 10 ? "good" : dataMb <= 60 ? "warn" : "bad");

  if (state.activeCamaraTab === "predrop" && state.preDropReport) {
    els.apiConsole.textContent = "PRE-DROP SUMMARY REPORT (Tự động chốt khi tín hiệu yếu)\n" + JSON.stringify(state.preDropReport, null, 2);
  } else if (state.activeCamaraTab === "textc5" && state.vision?.textScene) {
    els.apiConsole.textContent =
      `C5 TEXT-ONLY SCENE PACKET (${state.vision.textScene.wireBytes} bytes = ${state.vision.textScene.wireKb} KB)\n` +
      state.vision.textScene.wireText;
  }

  renderLinkTracker();
  drawHistoryChart();
}

function renderTriageQueue(m, targets) {
  const degraded = m.ai_survivor_recall_pct < 45 && m.operating_mode !== "C5_TEXT_VISUAL";
  els.triageList.innerHTML = "";
  if (els.triageCountBadge) els.triageCountBadge.textContent = String((targets || []).length);

  if (!targets || !targets.length) {
    els.triageList.innerHTML = '<div class="triage-card triage-empty">Chưa phát hiện người hoặc xuồng trong khung hình hiện tại.</div>';
    return;
  }

  targets.forEach((t, idx) => {
    const hasPosition = Number.isFinite(t.lat) && Number.isFinite(t.lon);
    const cepTxt = Number.isFinite(t.cep_meters) ? ` (±${t.cep_meters}m)` : "";
    const position = hasPosition ? `${t.lat}°N, ${t.lon}°E${cepTxt}` : "Chế độ Pixel-only (Chưa có telemetry UAV)";
    const missed = degraded && idx > 0;
    const isDispatched = state.dispatchedIds.has(t.id);
    const card = document.createElement("div");
    card.className = "triage-card";
    const kb = ((t.roi_webp_bytes || 0) / 1024).toFixed(2);
    const modeTxt =
      m.operating_mode === "C5_TEXT_VISUAL"
        ? "Chỉ truyền TEXT (<1KB) -> Dựng hình Nhiệt/3D"
        : m.operating_mode === "SEMANTIC_700MHZ" || m.operating_mode === "C4_4G_ROI_META"
        ? `WebP ROI ${kb} KB (${m.adaptive_tier || "C3"})`
        : m.operating_mode === "OFFLINE_STORE_FORWARD"
        ? `Lưu đệm cục bộ C6 (${kb} KB)`
        : missed
        ? "MẤT GÓI — VỠ HÌNH I-FRAME"
        : `HD/QoD • ROI ${kb} KB`;

    const thumbHtml = t.roi_data_url
      ? `<img class="roi-thumb ${missed ? "corrupt" : ""}" src="${t.roi_data_url}" width="78" height="58" loading="lazy" alt="Ảnh cắt WebP mục tiêu ${t.id}" />`
      : `<div class="roi-thumb roi-thumb-text" aria-label="Chế độ chỉ gửi văn bản">TEXT<br/>ONLY</div>`;

    card.innerHTML = `
      <div class="triage-row">
        ${thumbHtml}
        <div class="triage-info">
          <div class="triage-top">
            <span class="triage-id">${t.id} • ${missed ? "Bỏ sót (Nghẽn)" : t.label}</span>
            <span class="urg-badge ${t.urgency === "CRITICAL" ? "critical" : "high"}">${t.urgency}</span>
          </div>
          <div class="triage-meta">
            ${position} • AI: ${Math.round(t.confidence * 100)}%<br/>
            ${modeTxt}
          </div>
        </div>
      </div>
    `;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `dispatch-btn ${isDispatched ? "dispatched" : ""}`;
    btn.disabled = missed || !hasPosition;
    btn.textContent = !hasPosition
      ? "Chờ xác minh hiện trường (Human-in-the-Loop)"
      : missed
      ? "Không đủ hình ảnh xác thực để điều xuồng"
      : isDispatched
      ? "Đã phê duyệt — Đội xuồng CNCH #02 đang xuất phát"
      : "Chỉ huy phê duyệt: Điều xuồng cứu nạn";
    btn.addEventListener("click", () => {
      state.dispatchedIds.add(t.id);
      renderTriageQueue(state.metrics, state.vision.targets);
    });
    card.appendChild(btn);
    els.triageList.appendChild(card);
  });
}

function drawHistoryChart() {
  const canvas = els.historyCanvas;
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  const padL = 42;
  const padR = 46;
  const padT = 14;
  const padB = 18;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  ctx.fillStyle = "#070a0d";
  ctx.fillRect(0, 0, W, H);

  // Horizontal grid + Y-axis scale ticks (Left: Mbps, Right: ms)
  ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
  ctx.lineWidth = 1;
  ctx.font = '500 10px "IBM Plex Mono", Consolas, monospace';
  const ticks = [
    { frac: 0, mbps: "32M", ms: "850ms" },
    { frac: 0.5, mbps: "16M", ms: "425ms" },
    { frac: 1, mbps: "0M", ms: "0ms" },
  ];
  ticks.forEach((tk) => {
    const gy = Math.round(padT + tk.frac * plotH) + 0.5;
    ctx.beginPath();
    ctx.moveTo(padL, gy);
    ctx.lineTo(W - padR, gy);
    ctx.stroke();

    ctx.fillStyle = "#7dd3fc";
    ctx.textAlign = "right";
    ctx.fillText(tk.mbps, padL - 6, gy + 3);

    ctx.fillStyle = "#fda4af";
    ctx.textAlign = "left";
    ctx.fillText(tk.ms, W - padR + 6, gy + 3);
  });

  if (state.history.length < 2) return;
  const stepX = plotW / 47;

  // Uplink SAR (Mbps) — solid line + subtle area fill
  const ulPoints = state.history.map((pt, i) => ({
    x: padL + i * stepX,
    y: padT + (1 - Math.min(1, pt.ul / 32)) * plotH,
  }));
  const areaGrad = ctx.createLinearGradient(0, padT, 0, padT + plotH);
  areaGrad.addColorStop(0, "rgba(56, 189, 248, 0.24)");
  areaGrad.addColorStop(1, "rgba(56, 189, 248, 0.0)");

  ctx.beginPath();
  ctx.moveTo(ulPoints[0].x, padT + plotH);
  ulPoints.forEach((p) => ctx.lineTo(p.x, p.y));
  ctx.lineTo(ulPoints[ulPoints.length - 1].x, padT + plotH);
  ctx.closePath();
  ctx.fillStyle = areaGrad;
  ctx.fill();

  ctx.beginPath();
  ctx.setLineDash([]);
  ctx.strokeStyle = "#38bdf8";
  ctx.lineWidth = 2.2;
  ulPoints.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
  ctx.stroke();

  // E2E Latency (ms) — dashed line (distinct without color alone)
  const latPoints = state.history.map((pt, i) => ({
    x: padL + i * stepX,
    y: padT + (1 - Math.min(1, pt.lat / 850)) * plotH,
  }));
  ctx.beginPath();
  ctx.setLineDash([6, 4]);
  ctx.strokeStyle = "#f43f5e";
  ctx.lineWidth = 2;
  latPoints.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x, p.y) : ctx.lineTo(p.x, p.y)));
  ctx.stroke();
  ctx.setLineDash([]);

  // Current terminal markers + readout
  const lastUl = ulPoints[ulPoints.length - 1];
  const lastLat = latPoints[latPoints.length - 1];
  ctx.fillStyle = "#38bdf8";
  ctx.beginPath();
  ctx.arc(lastUl.x, lastUl.y, 3.5, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = "#f43f5e";
  ctx.beginPath();
  ctx.rect(lastLat.x - 3, lastLat.y - 3, 6, 6);
  ctx.fill();
}

// ==================== UNIFIED LIVE CAMERA & VIDEO REPLAY PIPELINE ====================

function stopMediaLoop() {
  if (frameLoopTimer) {
    clearInterval(frameLoopTimer);
    frameLoopTimer = null;
  }
  if (mediaStream) {
    mediaStream.getTracks().forEach((t) => t.stop());
    mediaStream = null;
  }
  els.hiddenSourceVideo.pause();
  els.hiddenSourceVideo.srcObject = null;
  els.hiddenSourceVideo.removeAttribute("src");
  frameInFlight = false;
}

function setSourceButtons(activeId, badgeText) {
  [els.btnSrcDemo, els.btnSrcLiveCam, els.btnSrcDemoVideo].forEach((b) => setPressed(b, false));
  if (activeId && els[activeId]) setPressed(els[activeId], true);
  if (els.inputSourceBadge) els.inputSourceBadge.textContent = badgeText;
}

async function pumpVideoFrameToEdgeAi(sourceKind) {
  if (frameInFlight) return;
  const vid = els.hiddenSourceVideo;
  if (!vid.videoWidth || !vid.videoHeight) return;

  frameInFlight = true;
  try {
    const cap = els.hiddenCaptureCanvas;
    const targetW = Math.min(vid.videoWidth, 960);
    cap.width = targetW;
    cap.height = Math.max(240, Math.round((vid.videoHeight / vid.videoWidth) * targetW));
    const ctx = cap.getContext("2d");
    ctx.drawImage(vid, 0, 0, cap.width, cap.height);
    const dataUrl = cap.toDataURL("image/jpeg", 0.88);
    const shouldReset = resetTrackerNextFrame;
    resetTrackerNextFrame = false;

    const tier = state.forced_tier || state.metrics?.adaptive_tier || "C2";
    const res = await fetch("/api/vision/frame", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        imageDataUrl: dataUrl,
        source_kind: sourceKind,
        tier_id: tier,
        operating_mode: state.metrics ? state.metrics.operating_mode : "FULL_5G_QOD",
        packet_loss_pct: state.metrics ? state.metrics.packet_loss_pct : 0.2,
        privacy_mask_enabled: state.privacy_mask_enabled,
        view_mode: state.view_mode === "thermal" ? "thermal" : "rgb",
        model_profile: state.model_profile,
        reset_tracker: shouldReset,
      }),
    });
    if (res.ok) {
      const data = await res.json();
      state.vision = data.vision;
      if (data.preDropReport) state.preDropReport = data.preDropReport;
      if (els.offlineCountBadge) els.offlineCountBadge.textContent = String(data.offlineQueueSize || 0);
      renderVisionBlock(state.vision);
    }
  } catch (err) {
    console.warn("Live frame error:", err);
  } finally {
    frameInFlight = false;
  }
}

async function startLiveCamera() {
  stopMediaLoop();
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    els.apiConsole.textContent = "// Trình duyệt không hỗ trợ getUserMedia (Camera trực tiếp). Hãy dùng localhost hoặc HTTPS.";
    return;
  }
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 960 }, height: { ideal: 540 } },
      audio: false,
    });
    els.hiddenSourceVideo.srcObject = mediaStream;
    await els.hiddenSourceVideo.play();
    state.input_source = "LIVE_CAMERA";
    resetTrackerNextFrame = true;
    setSourceButtons("btnSrcLiveCam", "NGUỒN: CAMERA TRỰC TIẾP");
    frameLoopTimer = setInterval(() => pumpVideoFrameToEdgeAi("LIVE_CAMERA"), 450);
  } catch (err) {
    els.apiConsole.textContent = `// Không mở được Camera trực tiếp (${err.message}).\n// Cách khắc phục: cấp quyền Camera trên thanh địa chỉ trình duyệt hoặc mở qua http://127.0.0.1:8000 / HTTPS.`;
  }
}

async function startVideoReplay(videoUrl, label) {
  stopMediaLoop();
  try {
    els.hiddenSourceVideo.src = videoUrl;
    els.hiddenSourceVideo.loop = true;
    await els.hiddenSourceVideo.play();
    state.input_source = "VIDEO_REPLAY";
    resetTrackerNextFrame = true;
    setSourceButtons("btnSrcDemoVideo", `NGUỒN: ${label}`);
    frameLoopTimer = setInterval(() => pumpVideoFrameToEdgeAi("VIDEO_REPLAY"), 420);
  } catch (err) {
    els.apiConsole.textContent = `// Không phát được video UAV (${err.message}).\n// Cách khắc phục: chọn tệp .mp4 mã hóa H.264 hoặc thử nút "Video UAV mẫu".`;
  }
}

function switchBackToDemoScene() {
  stopMediaLoop();
  state.input_source = "DEMO";
  setSourceButtons("btnSrcDemo", "NGUỒN: DEMO LŨ");
  refreshSimulation(true);
}

// ==================== PRESETS & C1..C6 TIER SWITCHING ====================

async function applyPreset(presetKey, btnEl) {
  const res = await fetch("/api/presets");
  const data = await res.json();
  const p = data.presets[presetKey];
  if (!p) return;

  try {
    const u = new URL(window.location.href);
    u.searchParams.set("preset", presetKey);
    window.history.replaceState(null, "", u.toString());
  } catch {
    /* ignore history errors */
  }

  document.querySelectorAll(".preset-btn[data-preset]").forEach((b) => setPressed(b, false));
  if (btnEl) setPressed(btnEl, true);

  const qodChanged = state.qod_enabled !== p.qod_enabled;
  state.roaming_ues = p.roaming_ues;
  state.distance_km = p.distance_km;
  state.rain_mm_h = p.rain_mm_h;
  state.qod_enabled = p.qod_enabled;
  state.semantic_fallback_enabled = p.semantic_fallback_enabled;
  state.privacy_mask_enabled = p.privacy_mask_enabled;
  state.forced_tier = p.forced_tier || null;

  els.sliderUes.value = state.roaming_ues;
  els.sliderDist.value = state.distance_km;
  els.sliderRain.value = state.rain_mm_h;
  els.chkQoD.checked = state.qod_enabled;
  els.chkSemantic.checked = state.semantic_fallback_enabled;
  els.chkPrivacy.checked = state.privacy_mask_enabled;

  if (state.forced_tier === "C5") {
    state.view_mode = "c5_thermal";
  } else if (state.view_mode === "c5_thermal" || state.view_mode === "c5_iso3d") {
    state.view_mode = "rgb";
  }
  updateViewCanvasVisibility();

  if (qodChanged) await syncQoDSession(state.qod_enabled);
  await refreshSimulation(true);
}

async function applyTier(tierId) {
  const mapPreset = {
    C1: "c1_stable",
    C2: "c2_congested_qod",
    C3: "c3_low_bw",
    C4: "c4_4g_only",
    C5: "c5_extreme_weak",
    C6: "c6_offline",
  };
  const key = mapPreset[tierId];
  if (!key) return;
  await applyPreset(key, null);
  if (tierId === "C5") {
    setActiveCamaraTab("textc5");
  } else if (tierId === "C6") {
    setActiveCamaraTab("predrop");
  }
}

// ==================== BENCHMARK MODAL (4 TABS) ====================

function setActiveBenchTab(tabKey) {
  state.activeBenchTab = tabKey;
  document.querySelectorAll(".bench-tabs [data-btab]").forEach((b) => {
    const isSel = b.dataset.btab === tabKey;
    b.classList.toggle("active", isSel);
    b.setAttribute("aria-selected", isSel ? "true" : "false");
  });
  ["c1c6", "b1b4", "tech", "classic"].forEach((k) => {
    const panel = document.getElementById(`btab-${k}`);
    if (panel) panel.classList.toggle("hidden", k !== tabKey);
  });
}

function closeBenchmarkModal() {
  els.benchmarkModal.classList.add("hidden");
  if (els.btnOpenBenchmark) els.btnOpenBenchmark.focus();
}

async function openBenchmarkModal() {
  const origLabel = els.btnOpenBenchmark ? els.btnOpenBenchmark.innerHTML : "";
  if (els.btnOpenBenchmark) {
    els.btnOpenBenchmark.disabled = true;
    els.btnOpenBenchmark.textContent = "Đang tải đối chứng…";
  }
  try {
    const [res, ffRes] = await Promise.all([
      fetch("/api/benchmark?runs=30"),
      fetch("/api/ffmpeg/benchmark"),
    ]);
    if (!res.ok || !ffRes.ok) throw new Error("Máy chủ trả về lỗi khi chạy đối chứng");
    const data = await res.json();
    const ffData = await ffRes.json();
    state.lastBenchPayload = data;

    // Tab 1: C1..C6 Adaptation
    els.c1c6TableBody.innerHTML = "";
    (data.c1C6 || []).forEach((r) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><strong>${r.id}</strong></td>
        <td>${r.condition}</td>
        <td>${r.mode}</td>
        <td><strong>${r.uplink_mbps} Mbps</strong></td>
        <td>${r.e2e_latency_ms} / ${r.p95_latency_ms} ms</td>
        <td>${r.packet_loss_pct}%</td>
        <td><strong>${r.detection_recall_pct}%</strong></td>
        <td><strong>${r.deadline_success_rate_pct}%</strong></td>
        <td>${r.civilian_sos_delivery_pct}%</td>
        <td><strong>${r.data_consumption_mb_min}</strong></td>
      `;
      els.c1c6TableBody.appendChild(tr);
    });

    // Tab 2: B1..B4 Ablation
    els.b1b4TableBody.innerHTML = "";
    (data.b1B4 || []).forEach((r) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><strong>${r.id}</strong></td>
        <td>${r.qod}</td>
        <td>${r.ai_roi}</td>
        <td>${r.sar_prbs_allocated}/273</td>
        <td><strong>${r.uplink_mbps} Mbps</strong></td>
        <td>${r.e2e_latency_ms} / ${r.p95_latency_ms} ms</td>
        <td>${r.packet_loss_pct}%</td>
        <td><strong>${r.detection_recall_pct}%</strong></td>
        <td><strong>${r.deadline_success_rate_pct}%</strong></td>
        <td>${r.civilian_sos_delivery_pct}%</td>
        <td><strong>${r.data_consumption_mb_min}</strong> (-${r.data_saving_vs_b1_pct}%)</td>
      `;
      els.b1b4TableBody.appendChild(tr);
    });

    // Tab 3: 4G vs 5G vs Wi-Fi
    els.techTableBody.innerHTML = "";
    (data.radioTech || []).forEach((r) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><strong>${r.technology}</strong></td>
        <td>${r.distance_km} km</td>
        <td><strong>${r.uplink_mbps} Mbps</strong></td>
        <td>${r.e2e_latency_ms} ms</td>
        <td>${r.packet_loss_pct}%</td>
        <td><strong>${r.detection_recall_pct}%</strong></td>
        <td><strong>${r.deadline_success_rate_pct}%</strong></td>
        <td>${r.civilian_sos_delivery_pct}%</td>
        <td>${r.coverage_verdict}</td>
      `;
      els.techTableBody.appendChild(tr);
    });

    // Tab 4: Classic 4-scenario + FFmpeg
    els.benchTableBody.innerHTML = "";
    (data.benchmark || []).forEach((row) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><strong>${row.scenario}</strong></td>
        <td>${row.active_band}</td>
        <td>${row.sar_prbs_allocated}/${row.total_prbs}</td>
        <td><strong>${row.sar_uplink_mbps} ± ${row.sar_uplink_ci95} Mbps</strong></td>
        <td>${row.e2e_latency_ms} / P95 ${row.p95_latency_ms} ms</td>
        <td>${row.packet_loss_pct}%</td>
        <td>${row.citizen_sos_delivery_pct}%</td>
        <td><strong>${row.ai_survivor_recall_pct}%</strong></td>
      `;
      els.benchTableBody.appendChild(tr);
    });

    if (els.ffmpegTableBody && ffData.rows) {
      els.ffmpegTableBody.innerHTML = "";
      ffData.rows.forEach((r) => {
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td><strong>${r.pipeline}</strong></td>
          <td>${r.resolution}</td>
          <td>${r.measuredKbps} kbps</td>
          <td><strong>${r.psnrDb} dB</strong></td>
          <td><strong>${r.yoloDetections} / ${r.yoloRefDetections} (YOLO11n ONNX)</strong></td>
        `;
        els.ffmpegTableBody.appendChild(tr);
      });
    }

    setActiveBenchTab(state.activeBenchTab);
    els.benchmarkModal.classList.remove("hidden");
    if (els.btnCloseModal) els.btnCloseModal.focus();
  } catch (err) {
    els.apiConsole.textContent = `// Không tải được bảng đối chứng (${err.message}). Hãy kiểm tra máy chủ FastAPI rồi thử lại.`;
  } finally {
    if (els.btnOpenBenchmark) {
      els.btnOpenBenchmark.disabled = false;
      els.btnOpenBenchmark.innerHTML = origLabel;
    }
  }
}

function downloadBenchmarkCsv() {
  if (!state.lastBenchPayload) return;
  const tabMap = {
    c1c6: [state.lastBenchPayload.c1C6 || [], "StormSlice5G_C1_C6_Adaptation.csv"],
    b1b4: [state.lastBenchPayload.b1B4 || [], "StormSlice5G_B1_B4_Ablation.csv"],
    tech: [state.lastBenchPayload.radioTech || [], "StormSlice5G_4G_5G_WiFi_Comparison.csv"],
    classic: [state.lastBenchPayload.benchmark || [], "StormSlice5G_MonteCarlo30_WIC2026.csv"],
  };
  const [rows, filename] = tabMap[state.activeBenchTab] || tabMap.c1c6;
  if (!rows.length) return;
  const cols = Object.keys(rows[0]);
  const lines = [cols.join(",")];
  rows.forEach((r) => {
    lines.push(cols.map((c) => `"${String(r[c] ?? "").replace(/"/g, '""')}"`).join(","));
  });
  const blob = new Blob(["\uFEFF" + lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
}

function downloadRealSemanticPacket() {
  if (!state.vision) return;
  const pkt = state.vision.textOnlyMode
    ? {
        mode: "C5_TEXT_ONLY",
        textScene: state.vision.textScene,
        preDropReport: state.preDropReport,
      }
    : {
        envelope: state.vision.wireEnvelope,
        realMeasuredWireBytes: state.vision.semanticTotalBytes,
        realBandwidthReductionPct: state.vision.realBandwidthReductionPct,
        textScene: state.vision.textScene,
        roiWebpCrops: state.vision.targets.map((t) => ({
          id: t.id,
          webpBytes: t.roi_webp_bytes,
          dataUrl: t.roi_data_url,
        })),
      };
  const blob = new Blob([JSON.stringify(pkt, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `StormSlice_Packet_${state.vision.semanticTotalKb}KB.json`;
  a.click();
}

// ==================== EVENT BINDINGS ====================

document.querySelectorAll(".preset-btn[data-preset]").forEach((btn) => {
  btn.addEventListener("click", () => applyPreset(btn.dataset.preset, btn));
});
document.querySelectorAll(".tier-btn[data-tier]").forEach((btn) => {
  btn.addEventListener("click", () => applyTier(btn.dataset.tier));
});
document.querySelectorAll(".bench-tabs [data-btab]").forEach((btn) => {
  btn.addEventListener("click", () => setActiveBenchTab(btn.dataset.btab));
});
document.querySelectorAll(".seg-btn[data-band]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".seg-btn[data-band]").forEach((b) => {
      b.classList.remove("active");
      b.setAttribute("aria-checked", "false");
    });
    btn.classList.add("active");
    btn.setAttribute("aria-checked", "true");
    state.carrier_band = btn.dataset.band;
    refreshSimulation(true);
  });
});

if (els.btnToggleChartPause) {
  els.btnToggleChartPause.addEventListener("click", () => {
    state.chart_paused = !state.chart_paused;
    setPressed(els.btnToggleChartPause, state.chart_paused);
    els.btnToggleChartPause.textContent = state.chart_paused ? "Tiếp tục" : "Tạm dừng";
  });
}

let sliderTimer = null;
function scheduleRefresh() {
  state.forced_tier = null;
  clearTimeout(sliderTimer);
  sliderTimer = setTimeout(() => refreshSimulation(true), 120);
}

els.sliderUes.addEventListener("input", () => {
  state.roaming_ues = Number(els.sliderUes.value);
  els.outUes.textContent = `${state.roaming_ues} UE`;
  scheduleRefresh();
});
els.sliderDist.addEventListener("input", () => {
  state.distance_km = Number(els.sliderDist.value);
  els.outDist.textContent = `${state.distance_km.toFixed(1)} km`;
  scheduleRefresh();
});
els.sliderRain.addEventListener("input", () => {
  state.rain_mm_h = Number(els.sliderRain.value);
  els.outRain.textContent = `${state.rain_mm_h} mm/h`;
  scheduleRefresh();
});

els.chkQoD.addEventListener("change", async () => {
  state.qod_enabled = els.chkQoD.checked;
  state.forced_tier = null;
  await syncQoDSession(state.qod_enabled);
  await refreshSimulation(true);
});
if (els.chkSyncOpen5gs) {
  els.chkSyncOpen5gs.addEventListener("change", () => {
    state.sync_open5gs = els.chkSyncOpen5gs.checked;
  });
}
els.chkSemantic.addEventListener("change", () => {
  state.semantic_fallback_enabled = els.chkSemantic.checked;
  refreshSimulation(true);
});
els.chkPrivacy.addEventListener("change", () => {
  state.privacy_mask_enabled = els.chkPrivacy.checked;
  refreshSimulation(true);
});

els.btnViewRgb.addEventListener("click", () => {
  state.view_mode = "rgb";
  updateViewCanvasVisibility();
  refreshSimulation(true);
});
els.btnViewThermal.addEventListener("click", () => {
  state.view_mode = "thermal";
  updateViewCanvasVisibility();
  refreshSimulation(true);
});
els.btnViewC5Thermal.addEventListener("click", () => {
  state.view_mode = "c5_thermal";
  updateViewCanvasVisibility();
});
els.btnViewC53D.addEventListener("click", () => {
  state.view_mode = "c5_iso3d";
  updateViewCanvasVisibility();
});

els.btnSrcDemo.addEventListener("click", switchBackToDemoScene);
els.btnSrcLiveCam.addEventListener("click", startLiveCamera);
els.btnSrcDemoVideo.addEventListener("click", () => startVideoReplay("/api/demo-video", "VIDEO UAV MẪU"));
els.fileUploadVideo.addEventListener("change", (ev) => {
  const file = ev.target.files?.[0];
  if (!file) return;
  const url = URL.createObjectURL(file);
  startVideoReplay(url, `Video: ${file.name.slice(0, 18)}`);
  ev.target.value = "";
});

if (els.selAiProfile) {
  els.selAiProfile.addEventListener("change", () => {
    state.model_profile = els.selAiProfile.value;
    refreshSimulation(true);
  });
}

els.fileUploadScene.addEventListener("change", (ev) => {
  const file = ev.target.files?.[0];
  if (!file) return;
  stopMediaLoop();
  state.input_source = "DEMO";
  // Auto-switch to SAHI Fusion on uploaded real flood photos for maximum small-person & boat recall
  if (state.model_profile === "default" && els.selAiProfile) {
    state.model_profile = "sar_sahi_fusion";
    els.selAiProfile.value = "sar_sahi_fusion";
  }
  setSourceButtons("btnSrcDemo", `NGUỒN: ${file.name.slice(0, 18)}`);
  const reader = new FileReader();
  reader.onload = async () => {
    const response = await fetch("/api/vision/upload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        filename: file.name,
        imageDataUrl: reader.result,
        operating_mode: state.metrics ? state.metrics.operating_mode : "FULL_5G_QOD",
        packet_loss_pct: state.metrics ? state.metrics.packet_loss_pct : 0.2,
        privacy_mask_enabled: state.privacy_mask_enabled,
        view_mode: state.view_mode === "thermal" ? "thermal" : "rgb",
        model_profile: state.model_profile,
      }),
    });
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      els.apiConsole.textContent = error.detail || "Không thể tải ảnh UAV lên";
      return;
    }
    await refreshSimulation(true);
  };
  reader.readAsDataURL(file);
  ev.target.value = "";
});

els.btnPreDropReport.addEventListener("click", async () => {
  const res = await fetch("/api/mission/predrop-report", { method: "POST" });
  const data = await res.json();
  state.preDropReport = data.report;
  setActiveDockTab("protocol");
  setActiveCamaraTab("predrop");
  els.apiConsole.textContent =
    `PRE-DROP EMERGENCY SUMMARY REPORT (${data.report.wireBytes} B = ${data.report.wireKb} KB)\n` +
    JSON.stringify(data.report, null, 2);
});

els.btnFlushOffline.addEventListener("click", async () => {
  const res = await fetch("/api/mission/flush-offline", { method: "POST" });
  const data = await res.json();
  if (els.offlineCountBadge) els.offlineCountBadge.textContent = "0";
  setActiveDockTab("protocol");
  setActiveCamaraTab("predrop");
  els.apiConsole.textContent =
    `C6 STORE-AND-FORWARD SYNC COMPLETED (${data.flushedCount} gói đã đồng bộ bù)\n` +
    JSON.stringify(data, null, 2);
});

if (els.btnToggleSidebar && els.appShell) {
  els.btnToggleSidebar.addEventListener("click", () => {
    const collapsed = els.appShell.classList.toggle("sidebar-collapsed");
    els.btnToggleSidebar.setAttribute("aria-expanded", collapsed ? "false" : "true");
    setTimeout(() => {
      if (mapObj) mapObj.invalidateSize();
    }, 160);
  });
}
if (els.dockTabTriage) {
  els.dockTabTriage.addEventListener("click", () => setActiveDockTab("triage"));
}
if (els.dockTabProtocol) {
  els.dockTabProtocol.addEventListener("click", () => setActiveDockTab("protocol"));
}

els.tabQoD.addEventListener("click", async () => {
  setActiveCamaraTab("qod");
  const res = await fetch("/qod/v0/sessions");
  const data = await res.json();
  els.apiConsole.textContent = "GET /qod/v0/sessions (Phiên đang hoạt động)\n" + JSON.stringify(data, null, 2);
});
els.tabLoc.addEventListener("click", () => {
  setActiveCamaraTab("loc");
  runCamaraLocationVerify();
});
els.tabStatus.addEventListener("click", () => {
  setActiveCamaraTab("status");
  runCamaraDeviceStatus();
});
if (els.tabOpen5gs) {
  els.tabOpen5gs.addEventListener("click", () => {
    setActiveCamaraTab("open5gs");
    runLiveOpen5gsProbe();
  });
}
if (els.tabPreDrop) {
  els.tabPreDrop.addEventListener("click", async () => {
    setActiveCamaraTab("predrop");
    if (!state.preDropReport) {
      const res = await fetch("/api/mission/predrop-report", { method: "POST" });
      const data = await res.json();
      state.preDropReport = data.report;
    }
    els.apiConsole.textContent =
      `PRE-DROP EMERGENCY SUMMARY REPORT (${state.preDropReport.wireBytes} B = ${state.preDropReport.wireKb} KB)\n` +
      JSON.stringify(state.preDropReport, null, 2);
  });
}
if (els.tabTextC5) {
  els.tabTextC5.addEventListener("click", () => {
    setActiveCamaraTab("textc5");
    if (state.vision?.textScene) {
      els.apiConsole.textContent =
        `C5 TEXT-ONLY SCENE PACKET (${state.vision.textScene.wireBytes} B = ${state.vision.textScene.wireKb} KB)\n` +
        state.vision.textScene.wireText;
    }
  });
}

els.btnDownloadPacket.addEventListener("click", downloadRealSemanticPacket);
els.btnOpenBenchmark.addEventListener("click", openBenchmarkModal);
els.btnCloseModal.addEventListener("click", closeBenchmarkModal);
els.benchmarkModal.addEventListener("click", (ev) => {
  if (ev.target === els.benchmarkModal) closeBenchmarkModal();
});
document.addEventListener("keydown", (ev) => {
  if (ev.key === "Escape" && !els.benchmarkModal.classList.contains("hidden")) {
    closeBenchmarkModal();
  }
});
els.btnExportCsv.addEventListener("click", downloadBenchmarkCsv);

// Real full-duplex WebSocket (/ws/telemetry)
let telemetryWs = null;
function pushParamsToWs() {
  if (telemetryWs && telemetryWs.readyState === WebSocket.OPEN) {
    telemetryWs.send(JSON.stringify({
      roaming_ues: state.roaming_ues,
      distance_km: state.distance_km,
      rain_mm_h: state.rain_mm_h,
      qod_enabled: state.qod_enabled,
      semantic_fallback_enabled: state.semantic_fallback_enabled,
      privacy_mask_enabled: state.privacy_mask_enabled,
      carrier_band: state.carrier_band,
    }));
  }
}

function connectTelemetryWebSocket() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  telemetryWs = new WebSocket(`${proto}//${location.host}/ws/telemetry`);
  telemetryWs.onopen = () => {
    if (els.wsStatusBadge) {
      els.wsStatusBadge.textContent = "WS LIVE • 3GPP+YOLO11";
      els.wsStatusBadge.classList.remove("reconnecting");
      els.wsStatusBadge.classList.add("live");
    }
    pushParamsToWs();
  };
  telemetryWs.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === "telemetry" && msg.metrics && !state.forced_tier) {
      const m = msg.metrics;
      if (!state.chart_paused) {
        state.history.push({ ul: m.sar_uplink_mbps, lat: m.e2e_latency_ms, status: classifyLinkHealth(m) });
        if (state.history.length > 48) state.history.shift();
        renderLinkTracker();
        drawHistoryChart();
      }
      renderPrbGrid(m.prb_grid_sample, m);
      els.kpiUplink.textContent = `${m.sar_uplink_mbps.toFixed(2)} Mbps`;
      els.kpiLatency.textContent = `${m.e2e_latency_ms.toFixed(1)} ms`;
      els.kpiP95.textContent = `P95: ${m.p95_latency_ms.toFixed(1)} ms`;
    }
  };
  telemetryWs.onclose = () => {
    if (els.wsStatusBadge) {
      els.wsStatusBadge.textContent = "WS RECONNECTING…";
      els.wsStatusBadge.classList.remove("live");
      els.wsStatusBadge.classList.add("reconnecting");
    }
    setTimeout(connectTelemetryWebSocket, 2500);
  };
}

const _origRefresh = refreshSimulation;
refreshSimulation = async function wrappedRefresh(includeVision = true) {
  pushParamsToWs();
  return _origRefresh(includeVision);
};

async function syncAvailableAiProfiles() {
  if (!els.selAiProfile) return;
  try {
    const res = await fetch("/api/health");
    if (!res.ok) return;
    const health = await res.json();
    const list = health.availableModelProfiles || [];
    const availMap = Object.fromEntries(list.map((p) => [p.id, p]));
    Array.from(els.selAiProfile.options).forEach((opt) => {
      const info = availMap[opt.value];
      if (info && !info.available) {
        opt.hidden = true;
        opt.disabled = true;
      }
    });
    const preferred = availMap.sar_uav_3class?.available
      ? "sar_uav_3class"
      : (availMap.sar_uav_v3?.available ? "sar_uav_v3" : "default");
    state.model_profile = preferred;
    els.selAiProfile.value = preferred;
  } catch {
    state.model_profile = "sar_uav_3class";
  }
}

function bindArrowKeyGroup(containerSelector, itemSelector) {
  const container = document.querySelector(containerSelector);
  if (!container) return;
  container.addEventListener("keydown", (ev) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(ev.key)) return;
    const items = Array.from(container.querySelectorAll(itemSelector));
    const idx = items.indexOf(document.activeElement);
    if (idx === -1 || !items.length) return;
    ev.preventDefault();
    let next = idx;
    if (ev.key === "ArrowRight") next = (idx + 1) % items.length;
    else if (ev.key === "ArrowLeft") next = (idx - 1 + items.length) % items.length;
    else if (ev.key === "Home") next = 0;
    else if (ev.key === "End") next = items.length - 1;
    items[next].focus();
    items[next].click();
  });
}

bindArrowKeyGroup(".band-toggle", '[role="radio"]');
bindArrowKeyGroup(".dock-tabs", '[role="tab"]');
bindArrowKeyGroup(".camara-tabs", '[role="tab"]');
bindArrowKeyGroup(".bench-tabs", '[role="tab"]');

initTacticalMap();
syncAvailableAiProfiles().finally(() => {
  const params = new URLSearchParams(window.location.search);
  const urlPreset = params.get("preset");
  if (urlPreset) {
    const matchBtn = document.querySelector(`.preset-btn[data-preset="${CSS.escape(urlPreset)}"]`);
    applyPreset(urlPreset, matchBtn);
  } else {
    refreshSimulation(true);
  }
  connectTelemetryWebSocket();
});
