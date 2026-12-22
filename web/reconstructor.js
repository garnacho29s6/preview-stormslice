"use strict";

/**
 * StormSlice-5G C5 Ultra-Low-Bandwidth Text -> Visual Reconstructor.
 * Renders a <1.2 KB pure-text scene descriptor (`SS-TXT-1`) into either:
 *   1. "thermal" : Smooth FLIR Inferno thermal scan video reconstruction
 *   2. "iso3d"   : Isometric 2.5D/3D tactical flood terrain & elevated survivor beacons
 */
(function (global) {
  const BASE36 = "0123456789abcdefghijklmnopqrstuvwxyz";

  // 16-stop FLIR Inferno-inspired RGB LUT
  const INFERNO_STOPS = [
    [6, 5, 22],
    [24, 12, 54],
    [55, 16, 95],
    [90, 22, 110],
    [125, 32, 108],
    [160, 44, 96],
    [194, 62, 76],
    [222, 86, 52],
    [242, 118, 28],
    [252, 156, 16],
    [252, 196, 44],
    [248, 232, 112],
    [252, 252, 185],
  ];

  function infernoColor(norm01) {
    const t = Math.max(0, Math.min(1, norm01)) * (INFERNO_STOPS.length - 1);
    const i0 = Math.floor(t);
    const i1 = Math.min(INFERNO_STOPS.length - 1, i0 + 1);
    const f = t - i0;
    const c0 = INFERNO_STOPS[i0];
    const c1 = INFERNO_STOPS[i1];
    return [
      Math.round(c0[0] + (c1[0] - c0[0]) * f),
      Math.round(c0[1] + (c1[1] - c0[1]) * f),
      Math.round(c0[2] + (c1[2] - c0[2]) * f),
    ];
  }

  function decodeThermalGrid(thmStr, gw, gh) {
    const out = new Float32Array(gw * gh);
    for (let i = 0; i < gw * gh; i++) {
      const ch = thmStr[i] || "0";
      const idx = BASE36.indexOf(ch);
      out[i] = (idx >= 0 ? idx : 0) / 35.0;
    }
    return out;
  }

  function sampleBilinear(grid, gw, gh, u, v) {
    const x = Math.max(0, Math.min(gw - 1.001, u * (gw - 1)));
    const y = Math.max(0, Math.min(gh - 1.001, v * (gh - 1)));
    const x0 = Math.floor(x);
    const y0 = Math.floor(y);
    const x1 = Math.min(gw - 1, x0 + 1);
    const y1 = Math.min(gh - 1, y0 + 1);
    const fx = x - x0;
    const fy = y - y0;
    const v00 = grid[y0 * gw + x0];
    const v10 = grid[y0 * gw + x1];
    const v01 = grid[y1 * gw + x0];
    const v11 = grid[y1 * gw + x1];
    return (v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy;
  }

  function classNameVi(code) {
    if (code === "P") return "NGƯỜI CẦN CỨU";
    if (code === "B") return "XUỒNG / THUYỀN";
    if (code === "V") return "PHƯƠNG TIỆN";
    if (code === "L") return "SẠT LỞ";
    return "MỤC TIÊU";
  }

  function renderThermalReconstruction(canvas, textScene, phase) {
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;
    const pkt = textScene.packet;
    const [gw, gh] = pkt.g || [16, 9];
    const grid = decodeThermalGrid(pkt.thm || "", gw, gh);

    // Render smooth interpolated thermal field via downscaled ImageData (fast)
    const sw = 160;
    const sh = 90;
    const off = document.createElement("canvas");
    off.width = sw;
    off.height = sh;
    const octx = off.getContext("2d");
    const imgData = octx.createImageData(sw, sh);
    const data = imgData.data;

    for (let y = 0; y < sh; y++) {
      const v = y / (sh - 1);
      for (let x = 0; x < sw; x++) {
        const u = x / (sw - 1);
        const val = sampleBilinear(grid, gw, gh, u, v);
        const [r, g, b] = infernoColor(val);
        const idx = (y * sw + x) * 4;
        data[idx] = r;
        data[idx + 1] = g;
        data[idx + 2] = b;
        data[idx + 3] = 255;
      }
    }
    octx.putImageData(imgData, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(off, 0, 0, W, H);

    // Subtle FLIR scanline & reticle grid
    ctx.strokeStyle = "rgba(255, 255, 255, 0.08)";
    ctx.lineWidth = 1;
    for (let gx = 1; gx < 8; gx++) {
      const x = (W / 8) * gx;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, H);
      ctx.stroke();
    }
    for (let gy = 1; gy < 5; gy++) {
      const y = (H / 5) * gy;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(W, y);
      ctx.stroke();
    }

    // Animated radar sweep bar
    const sweepY = ((phase * 38) % (H + 40)) - 20;
    const grad = ctx.createLinearGradient(0, sweepY - 14, 0, sweepY + 14);
    grad.addColorStop(0, "rgba(253, 224, 71, 0)");
    grad.addColorStop(0.5, "rgba(253, 224, 71, 0.22)");
    grad.addColorStop(1, "rgba(253, 224, 71, 0)");
    ctx.fillStyle = grad;
    ctx.fillRect(0, sweepY - 14, W, 28);

    // Draw reconstructed glowing silhouettes + target boxes
    const pulse = 0.8 + 0.2 * Math.sin(phase * 4.5);
    (pkt.obj || []).forEach((o) => {
      const [id, cls, nx, ny, nw, nh, conf, urg] = o;
      const x = nx * W;
      const y = ny * H;
      const bw = Math.max(26, nw * W);
      const bh = Math.max(26, nh * H);
      const cx = x + bw * 0.5;
      const cy = y + bh * 0.5;

      // Glowing thermal signature
      const rad = Math.max(bw, bh) * 0.62 * pulse;
      const glow = ctx.createRadialGradient(cx, cy, 2, cx, cy, rad);
      if (cls === "P") {
        glow.addColorStop(0, "rgba(255, 255, 225, 0.96)");
        glow.addColorStop(0.45, "rgba(252, 165, 26, 0.72)");
        glow.addColorStop(1, "rgba(239, 68, 68, 0)");
      } else if (cls === "B") {
        glow.addColorStop(0, "rgba(224, 242, 254, 0.92)");
        glow.addColorStop(0.5, "rgba(56, 189, 248, 0.62)");
        glow.addColorStop(1, "rgba(56, 189, 248, 0)");
      } else {
        glow.addColorStop(0, "rgba(254, 240, 138, 0.75)");
        glow.addColorStop(1, "rgba(245, 158, 11, 0)");
      }
      ctx.fillStyle = glow;
      ctx.beginPath();
      ctx.arc(cx, cy, rad, 0, Math.PI * 2);
      ctx.fill();

      // Target box & label
      const boxCol = urg === "C" || cls === "P" ? "#fde047" : "#38bdf8";
      ctx.strokeStyle = boxCol;
      ctx.lineWidth = 2;
      ctx.strokeRect(x, y, bw, bh);

      const tag = `${id} ${classNameVi(cls)} ${conf}%`;
      ctx.font = "bold 11px JetBrains Mono, monospace";
      const tw = ctx.measureText(tag).width + 10;
      ctx.fillStyle = "rgba(8, 12, 21, 0.88)";
      ctx.fillRect(x, Math.max(0, y - 18), tw, 17);
      ctx.fillStyle = boxCol;
      ctx.fillText(tag, x + 5, Math.max(13, y - 5));
    });

    // Top-left HUD badge
    ctx.fillStyle = "rgba(8, 12, 21, 0.85)";
    ctx.fillRect(10, 10, 385, 24);
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 1;
    ctx.strokeRect(10, 10, 385, 24);
    ctx.fillStyle = "#fcd34d";
    ctx.font = "bold 11px JetBrains Mono, monospace";
    ctx.fillText(
      `C5 TEXT→THERMAL • ${textScene.wireBytes} B (${textScene.wireKb} KB) • ${(pkt.obj || []).length} MỤC TIÊU`,
      18,
      26
    );
  }

  function renderIso3DReconstruction(canvas, textScene, phase) {
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;
    const pkt = textScene.packet;
    const [gw, gh] = pkt.g || [16, 9];
    const ter = pkt.ter || "";
    const grid = decodeThermalGrid(pkt.thm || "", gw, gh);

    // Deep night tactical background
    const bg = ctx.createLinearGradient(0, 0, 0, H);
    bg.addColorStop(0, "#050a14");
    bg.addColorStop(1, "#0d1b2f");
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, W, H);

    // Isometric projection parameters
    const tileW = Math.min(W / (gw + gh + 2) * 1.65, 38);
    const tileH = tileW * 0.48;
    const originX = W * 0.44;
    const originY = H * 0.21;

    function isoProject(gx, gy, elev) {
      const sx = originX + (gx - gy) * (tileW * 0.5);
      const sy = originY + (gx + gy) * (tileH * 0.5) - elev;
      return [sx, sy];
    }

    function drawPrism(gx, gy, elev, topCol, leftCol, rightCol) {
      const [tx, ty] = isoProject(gx, gy, elev);
      const hw = tileW * 0.49;
      const hh = tileH * 0.49;

      // Top face
      ctx.beginPath();
      ctx.moveTo(tx, ty - hh);
      ctx.lineTo(tx + hw, ty);
      ctx.lineTo(tx, ty + hh);
      ctx.lineTo(tx - hw, ty);
      ctx.closePath();
      ctx.fillStyle = topCol;
      ctx.fill();
      ctx.strokeStyle = "rgba(15, 23, 42, 0.55)";
      ctx.lineWidth = 0.7;
      ctx.stroke();

      if (elev > 1) {
        // Left face
        ctx.beginPath();
        ctx.moveTo(tx - hw, ty);
        ctx.lineTo(tx, ty + hh);
        ctx.lineTo(tx, ty + hh + elev);
        ctx.lineTo(tx - hw, ty + elev);
        ctx.closePath();
        ctx.fillStyle = leftCol;
        ctx.fill();

        // Right face
        ctx.beginPath();
        ctx.moveTo(tx + hw, ty);
        ctx.lineTo(tx, ty + hh);
        ctx.lineTo(tx, ty + hh + elev);
        ctx.lineTo(tx + hw, ty + elev);
        ctx.closePath();
        ctx.fillStyle = rightCol;
        ctx.fill();
      }
    }

    // Painter's algorithm back-to-front
    for (let gy = 0; gy < gh; gy++) {
      for (let gx = 0; gx < gw; gx++) {
        const idx = gy * gw + gx;
        const tCh = ter[idx] || "W";
        const heat = grid[idx] || 0;
        const wave = Math.sin(phase * 2.2 + gx * 0.5 + gy * 0.4) * 1.4;

        if (tCh === "H") {
          drawPrism(gx, gy, 16 + heat * 16, "#f59e0b", "#b45309", "#d97706");
        } else if (tCh === "R") {
          drawPrism(gx, gy, 12 + heat * 10, "#94a3b8", "#475569", "#64748b");
        } else if (tCh === "V") {
          drawPrism(gx, gy, 8 + heat * 8, "#059669", "#064e3b", "#047857");
        } else {
          // Floodwater surface
          drawPrism(gx, gy, Math.max(0, 2 + wave), "#0c4a6e", "#082f49", "#075985");
        }
      }
    }

    // Draw elevated 3D rescue beacons above each YOLO object
    const bob = Math.sin(phase * 4.0) * 4;
    (pkt.obj || []).forEach((o) => {
      const [id, cls, nx, ny, nw, nh, conf] = o;
      const gx = (nx + nw * 0.5) * (gw - 1);
      const gy = (ny + nh * 0.5) * (gh - 1);
      const [bx, by] = isoProject(gx, gy, 16);
      const pinTopY = by - 36 + bob;
      const col = cls === "P" ? "#ef4444" : cls === "B" ? "#38bdf8" : "#f59e0b";

      // Vertical glowing tether
      ctx.strokeStyle = col;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(bx, by);
      ctx.lineTo(bx, pinTopY);
      ctx.stroke();

      // Ground ripple ring
      ctx.strokeStyle = col;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.ellipse(bx, by, 14 + Math.abs(bob), 6 + Math.abs(bob) * 0.4, 0, 0, Math.PI * 2);
      ctx.stroke();

      // Beacon orb
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.arc(bx, pinTopY, 6.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.5;
      ctx.stroke();

      // Floating callout pill
      const label = `${id} [${cls}] ${conf}%`;
      ctx.font = "bold 10.5px JetBrains Mono, monospace";
      const tw = ctx.measureText(label).width + 10;
      ctx.fillStyle = "rgba(8, 12, 21, 0.9)";
      ctx.fillRect(bx - tw * 0.5, pinTopY - 25, tw, 16);
      ctx.strokeStyle = col;
      ctx.lineWidth = 1;
      ctx.strokeRect(bx - tw * 0.5, pinTopY - 25, tw, 16);
      ctx.fillStyle = "#f8fafc";
      ctx.fillText(label, bx - tw * 0.5 + 5, pinTopY - 13);
    });

    // HUD title + legend
    ctx.fillStyle = "rgba(8, 12, 21, 0.85)";
    ctx.fillRect(10, 10, 415, 24);
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 1;
    ctx.strokeRect(10, 10, 415, 24);
    ctx.fillStyle = "#7dd3fc";
    ctx.font = "bold 11px JetBrains Mono, monospace";
    ctx.fillText(
      `C5 TEXT→3D ISOMETRIC • ${textScene.wireBytes} B (${textScene.wireKb} KB) • TÁI TẠO KHÔNG CẦN ẢNH`,
      18,
      26
    );
  }

  global.StormSliceReconstructor = {
    render(canvas, textScene, mode, phase) {
      if (!canvas || !textScene || !textScene.packet) return;
      if (mode === "iso3d") {
        renderIso3DReconstruction(canvas, textScene, phase || 0);
      } else {
        renderThermalReconstruction(canvas, textScene, phase || 0);
      }
    },
  };
})(window);
