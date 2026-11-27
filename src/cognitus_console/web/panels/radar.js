// Top-down map (render.radar): range rings to the far end of the depth range, the camera's field of view, and every
// confirmed object with depth at its distance and bearing (srm-v3: horizontal range about the gravity vertical);
// referenced objects in AMBER with a ring.
// Redrawn only when the frame or the attention changes.

import { COLOURS, font } from "../theme.js";
import { fitCanvas, textWidth, overlaps, attention } from "./draw.js";

export const deps = ["frame", "state", "speech", "meta"];

let canvas = null;
let layout = "robot";

export function mount(el, ctx) {
  layout = ctx.layout;
  const title = document.createElement("div");
  title.className = "panel-title";
  title.textContent = "TOP-DOWN · METRIC POSITIONS";
  canvas = document.createElement("canvas");
  canvas.className = "fill";
  el.append(canvas, title);
}

export function update(store) {
  const { ctx, w, h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  const meta = store.meta;
  const robot = layout === "robot";
  const top = robot ? 34 : 56;
  const range = meta && meta.depth_range_m ? meta.depth_range_m[1] : 5.0;
  const half = ((meta && meta.camera && meta.camera.hfov_half_deg) || 32) * Math.PI / 180;
  const ox = w / 2, oy = h - (robot ? 14 : 22);
  const scale = (h - top) / range;
  const small = robot ? 11 : 15;
  const ringStep = range > 8 ? 2 : 1;

  // rings and field of view
  ctx.lineWidth = 1;
  ctx.strokeStyle = COLOURS.LINE;
  ctx.font = font(400, small);
  ctx.fillStyle = COLOURS.RADAR_TEXT;
  ctx.textBaseline = "top";
  for (let r = ringStep; r <= range + 1e-6; r += ringStep) {
    const rr = r * scale;
    ctx.beginPath();
    ctx.arc(ox, oy, rr, -Math.PI / 2 - half, -Math.PI / 2 + half);
    ctx.stroke();
    const tx = ox - rr * Math.sin(half) - (robot ? 26 : 34);
    const ty = oy - rr * Math.cos(half) - (robot ? 7 : 10);
    ctx.fillText(`${r} m`, tx, ty);
  }
  ctx.beginPath();
  for (const s of [-1, 1]) {
    ctx.moveTo(ox, oy);
    ctx.lineTo(ox + s * range * scale * Math.sin(half), oy - range * scale * Math.cos(half));
  }
  ctx.stroke();
  // the robot
  const tri = robot ? 0.7 : 1;
  ctx.fillStyle = COLOURS.TEXT;
  ctx.beginPath();
  ctx.moveTo(ox, oy - 10 * tri);
  ctx.lineTo(ox - 8 * tri, oy + 6 * tri);
  ctx.lineTo(ox + 8 * tri, oy + 6 * tri);
  ctx.closePath();
  ctx.fill();

  const frame = store.frame;
  if (!frame) return;
  const refs = new Set(attention(store));
  // the plan view: how far (srm-v3's horizontal range) and in which direction (its bearing about the vertical)
  const objs = (frame.objects || []).filter((o) => o.has_depth && Number.isFinite(o.distance_m)
    && Number.isFinite(o.bearing_deg))
    .sort((a, b) => ((refs.has(a.name) ? 0 : 1) - (refs.has(b.name) ? 0 : 1)) || (a.distance_m - b.distance_m));
  const fLabel = font(400, small);
  const placed = [];
  const k = robot ? 0.75 : 1;
  for (const o of objs) {
    const b = (o.bearing_deg * Math.PI) / 180;
    const px = ox + o.distance_m * Math.sin(b) * scale, py = oy - o.distance_m * Math.cos(b) * scale;
    if (py < top - 6 || px < 0 || px > w) continue;        // beyond the drawn range
    const isHot = refs.has(o.name);
    const r = (isHot ? 8 : 6) * k;
    if (isHot) {
      ctx.strokeStyle = COLOURS.AMBER;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(px, py, 15 * k, 0, 2 * Math.PI);
      ctx.stroke();
    }
    ctx.fillStyle = isHot ? COLOURS.AMBER : COLOURS.CYAN;
    ctx.beginPath();
    ctx.arc(px, py, r, 0, 2 * Math.PI);
    ctx.fill();
    const tw = textWidth(ctx, o.label, fLabel);
    const lx = px + (isHot ? 19 : 12) * k;          // clear of the attention ring
    const box = [lx - 1 * k, py - 10 * k, lx + 3 * k + tw, py + 9 * k];
    if (!overlaps(box, placed)) {
      placed.push(box);
      ctx.font = fLabel;
      ctx.textBaseline = "middle";
      ctx.fillStyle = isHot ? COLOURS.AMBER : COLOURS.TEXT;
      ctx.fillText(o.label, lx, py);
    }
  }
}
