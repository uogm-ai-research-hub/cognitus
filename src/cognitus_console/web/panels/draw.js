// Canvas helpers shared by the panels: the drawing primitives of tools/studio/render.py.

import { COLOURS, font } from "../theme.js";

// Size a canvas to its CSS box × devicePixelRatio; returns the CSS size and whether it changed.
export function fitCanvas(canvas) {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const dpr = window.devicePixelRatio || 1;
  const bw = Math.max(1, Math.round(w * dpr)), bh = Math.max(1, Math.round(h * dpr));
  const changed = canvas.width !== bw || canvas.height !== bh;
  if (changed) {
    canvas.width = bw;
    canvas.height = bh;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h, changed };
}

// Text widths are cached per font: labels repeat from frame to frame.
const widths = new Map();
export function textWidth(ctx, text, fnt) {
  const key = fnt + "\u0000" + text;
  let w = widths.get(key);
  if (w === undefined) {
    if (widths.size > 2000) widths.clear();
    ctx.font = fnt;
    w = ctx.measureText(text).width;
    widths.set(key, w);
  }
  return w;
}

export function roundRectPath(ctx, x, y, w, h, r) {
  const rr = Math.max(0, Math.min(r, w / 2, h / 2));
  ctx.beginPath();
  ctx.moveTo(x + rr, y);
  ctx.arcTo(x + w, y, x + w, y + h, rr);
  ctx.arcTo(x + w, y + h, x, y + h, rr);
  ctx.arcTo(x, y + h, x, y, rr);
  ctx.arcTo(x, y, x + w, y, rr);
  ctx.closePath();
}

// A rounded chip with text; (x, y) top-left; returns [w, h].  `size` is the font size in px.
export function chip(ctx, x, y, text, { weight = 600, size = 15, mono = false, fg = COLOURS.TEXT, bg = null,
  padX = 10, padY = 5, radius = 7, dashed = null } = {}) {
  const fnt = font(weight, size, mono);
  const w = textWidth(ctx, text, fnt) + 2 * padX;
  const h = Math.round(size * 1.05) + 2 * padY;
  roundRectPath(ctx, x, y, w, h, radius);
  if (bg) {
    ctx.fillStyle = bg;
    ctx.fill();
  }
  if (dashed) {
    ctx.save();
    ctx.setLineDash([4, 3]);
    ctx.lineWidth = 1;
    ctx.strokeStyle = dashed;
    ctx.stroke();
    ctx.restore();
  }
  ctx.font = fnt;
  ctx.fillStyle = fg;
  ctx.textBaseline = "middle";
  ctx.fillText(text, x + padX, y + h / 2 + 0.5);
  return [w, h];
}

// Corner brackets of a box (render.brackets): frac of the side, capped.
export function brackets(ctx, x0, y0, x1, y1, colour, width = 3, frac = 0.22, cap = 26) {
  const L = Math.max(4, Math.min(cap, (x1 - x0) * frac, (y1 - y0) * frac));
  ctx.strokeStyle = colour;
  ctx.lineWidth = width;
  ctx.lineCap = "square";
  ctx.beginPath();
  for (const [cx, cy, dx, dy] of [[x0, y0, 1, 1], [x1, y0, -1, 1], [x0, y1, 1, -1], [x1, y1, -1, -1]]) {
    ctx.moveTo(cx + dx * L, cy);
    ctx.lineTo(cx, cy);
    ctx.lineTo(cx, cy + dy * L);
  }
  ctx.stroke();
}

export function dashedRect(ctx, x0, y0, x1, y1, colour, width = 3, dash = 12) {
  ctx.save();
  ctx.setLineDash([dash, dash]);
  ctx.strokeStyle = colour;
  ctx.lineWidth = width;
  ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
  ctx.restore();
}

// Load `url` into `img`; resolves when the picture is loaded (load/error events: img.decode() can stall when the
// element is not rendered).
export function whenLoaded(img, url) {
  return new Promise((resolve, reject) => {
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = url;
  });
}

export function overlaps(a, list) {
  return list.some((q) => a[0] < q[2] && q[0] < a[2] && a[1] < q[3] && q[1] < a[3]);
}

// Milliseconds of wall time until session time `tTarget` (null when the clock is not running).
export function msUntil(store, now, tTarget) {
  const speed = (store.meta && store.meta.speed) || 1;
  const dt = tTarget - store.clockT(now);
  return Math.max(0, (dt / speed) * 1000);
}

// Whether session time advances: a replay waits for Activate.
export function clockRunning(store) {
  return !!store.meta && (store.meta.mode !== "replay" || store.activated);
}

// The names the robot is attending to, state refs first (gaze/highlight order), then the speech's.
export function attention(store) {
  const out = [];
  const add = (names) => { for (const n of names || []) if (!out.includes(n)) out.push(n); };
  add(store.state && store.state.refs);
  add(store.speech && store.speech.refs);
  return out;
}

// Colour with alpha from a #rrggbb string.
export function rgba(hex, a) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}

// Graph pixel frame of a frame message (bbox/contour coordinates): never assume image size = graph size.
export function graphSize(store) {
  const f = store.frame;
  if (f && f.image && f.image.size) return f.image.size;
  if (store.meta && store.meta.camera && store.meta.camera.size) return store.meta.camera.size;
  return [640, 480];
}
