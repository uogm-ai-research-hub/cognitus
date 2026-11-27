// Camera view (render.camera_overlay + found_overlay): the picture the scene graph was computed on, with per
// confirmed object the mask tint (contour), corner brackets and a "label  1.4 m" chip; the objects the robot is
// talking about in AMBER with a 1.6 Hz glow; a line and relation chip between two referenced objects; the object a
// search found, in the live view or as an inset of the view it was seen in.
//
// The live robot streams the picture at the camera's rate (meta.capabilities.stream: /media/camera.mjpg, MJPEG):
// the picture flows on its own and the overlay is the newest scene graph's, drawn as it arrives; while the base moves
// (motion message) no overlay is drawn, since a graph measured before the move no longer lies on the picture, and the
// first graph after it brings it back; the stream is open only while the panel is shown and a graph is there to draw.  A replay shows each graph on the picture it was computed on instead: double-buffered, a new image
// is loaded off-screen and swapped in together with the overlay of its own graph, so the outlines always match the
// picture.  The overlay canvas is redrawn only when its data changes; the glow pulse only changes the opacity of a
// separate canvas (≤ 10 fps, only while something is hot).

import { COLOURS, RELATION_CHIP, font, objectName } from "../theme.js";
import {
  fitCanvas, textWidth, roundRectPath, chip, brackets, dashedRect, overlaps, msUntil, clockRunning, attention,
  rgba, graphSize, whenLoaded,
} from "./draw.js";

export const deps = ["frame", "state", "speech", "search", "meta", "motion"];

const STUDIO_W = 1152;          // camera panel width of the studio video: the reference for sizes
const STREAM_URL = "/media/camera.mjpg";
// a 1x1 transparent GIF: an <img> given it drops its stream's connection, so the server stops taking pictures
const NO_STREAM = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7";
let root = null;
let ctx0 = null;
let imgs = [];                  // [front, back]
let overlay = null;
let glow = null;
let shownFrame = null;          // the frame whose picture is on screen
let shownUrl = null;
let pendingFrame = null;
let pendingUrl = null;
let loadToken = 0;
let hot = false;                // something is highlighted (pulse runs)
let lastStore = null;
let searchKey = "";
let streamFor = null;           // the hello (meta) the open stream belongs to; null: no stream open
let movedAt = null;             // the newest graph when the base last moved: its overlay no longer lies on the picture
const insetCache = { url: null, img: null, ready: false };

export function mount(el, ctx) {
  root = el;
  ctx0 = ctx;
  for (let i = 0; i < 2; i += 1) {
    const img = document.createElement("img");
    img.className = "fill";
    img.alt = "";
    img.decoding = "async";
    img.draggable = false;
    img.style.visibility = "hidden";
    el.appendChild(img);
    imgs.push(img);
  }
  glow = document.createElement("canvas");
  glow.className = "fill";
  glow.style.opacity = "0";
  glow.style.willChange = "opacity";        // the 1.6 Hz pulse is a compositor opacity change, not a repaint
  el.appendChild(glow);
  overlay = document.createElement("canvas");
  overlay.className = "fill";
  el.appendChild(overlay);
}

export function update(store) {
  lastStore = store;
  const frame = store.frame;
  if (streams(store)) {
    openStream(frame ? store.meta : null);
    const moving = !!(store.motion && store.motion.moving);
    if (moving) movedAt = frame;                // this graph and the ones before it were measured before the move
    shownFrame = frame && !moving && frame !== movedAt ? frame : null;
    draw(store);
    return;
  }
  openStream(null);
  const url = frame && frame.image && frame.image.rgb ? ctx0.asset(frame.image.rgb) : null;
  if (!frame) {
    shownFrame = null;
    for (const img of imgs) img.style.visibility = "hidden";
    shownUrl = null;
  } else if (url && url !== shownUrl) {
    if (url !== pendingUrl) load(url, frame);
    else pendingFrame = frame;
    return;                      // the overlay is drawn when the picture is ready
  } else {
    shownFrame = frame;          // same picture (or none): the overlay follows the graph at once
  }
  draw(store);
}

function streams(store) {
  return !!(store.meta && store.meta.capabilities && store.meta.capabilities.stream);
}

// The stream for ``meta`` (opened again after a new hello: the server may have restarted), or none (null).
function openStream(meta) {
  const img = imgs[0];
  if (meta && meta !== streamFor) {
    loadToken += 1;                              // a picture still loading for a replay is not swapped in
    pendingUrl = pendingFrame = shownUrl = null;
    img.src = `${ctx0.asset(STREAM_URL)}?t=${Date.now()}`;
    img.style.visibility = "visible";
    imgs[1].style.visibility = "hidden";
  } else if (!meta && streamFor) {
    img.src = NO_STREAM;
    img.style.visibility = "hidden";
  }
  streamFor = meta;
}

// The panel is no longer shown (app.js): its stream closes.
export function hidden() {
  openStream(null);
}

function load(url, frame) {
  pendingUrl = url;
  pendingFrame = frame;
  const token = ++loadToken;
  const back = imgs[1];
  const done = () => {
    if (token !== loadToken) return;          // a newer picture superseded this one
    imgs = [back, imgs[0]];
    back.style.visibility = "visible";
    imgs[1].style.visibility = "hidden";
    shownUrl = url;
    shownFrame = pendingFrame;
    pendingUrl = null;
    pendingFrame = null;
    if (lastStore) draw(lastStore);
  };
  whenLoaded(back, url).then(done, () => {
    if (token !== loadToken) return;
    // the picture could not be loaded: keep the last one, show the new graph over it
    shownFrame = pendingFrame;
    pendingUrl = null;
    pendingFrame = null;
    if (lastStore) draw(lastStore);
  });
}

function scaleOf(w) {
  const k = w / STUDIO_W;
  return { k, u: Math.max(k, 0.68) };          // geometry scale; text scale (readable on the 7" screen)
}

function draw(store) {
  const { ctx, w, h } = fitCanvas(overlay);
  ctx.clearRect(0, 0, w, h);
  const g = fitCanvas(glow);
  g.ctx.clearRect(0, 0, g.w, g.h);
  const frame = shownFrame;
  const now = performance.now();
  const refs = attention(store);
  const objects = frame ? frame.objects || [] : [];
  const hotNames = new Set(refs.filter((n) => objects.some((o) => o.name === n)));
  hot = hotNames.size > 0;
  if (frame) drawObjects(ctx, g.ctx, w, h, store, frame, objects, hotNames, refs);
  drawSearch(ctx, w, h, store, now);
  glow.style.opacity = hot ? String(pulseOpacity(store, now)) : "0";
}

function box(o, sx, sy) {
  return [o.bbox[0] * sx, o.bbox[1] * sy, o.bbox[2] * sx, o.bbox[3] * sy];
}

function contourPath(ctx, contour, sx, sy) {
  ctx.beginPath();
  ctx.moveTo(contour[0] * sx, contour[1] * sy);
  for (let i = 2; i + 1 < contour.length; i += 2) ctx.lineTo(contour[i] * sx, contour[i + 1] * sy);
  ctx.closePath();
}

function drawObjects(ctx, gctx, w, h, store, frame, objects, hotNames, refs) {
  const [gw, gh] = graphSize(store);
  const sx = w / gw, sy = h / gh;
  const { k, u } = scaleOf(w);

  // mask tint first, under every bracket and label
  for (const o of objects) {
    const c = o.contour || [];
    if (c.length < 6) continue;
    const isHot = hotNames.has(o.name);
    const colour = isHot ? COLOURS.AMBER : (o.has_depth ? COLOURS.CYAN : COLOURS.GREY);
    contourPath(ctx, c, sx, sy);
    ctx.fillStyle = rgba(colour, isHot ? 0.22 : 0.16);
    ctx.fill();
    ctx.lineWidth = 1.5;
    ctx.lineJoin = "round";
    ctx.strokeStyle = rgba(colour, 0.6);
    ctx.stroke();
  }

  // glow of the referenced objects (render: rounded outline, width 10, blur 9)
  if (hotNames.size) {
    gctx.save();
    const blur = Math.max(4, 9 * k);
    if ("filter" in gctx) gctx.filter = `blur(${blur}px)`;
    else {
      gctx.shadowColor = COLOURS.AMBER;
      gctx.shadowBlur = 2 * blur;
    }
    gctx.strokeStyle = COLOURS.AMBER;
    gctx.lineWidth = Math.max(5, 10 * k);
    for (const o of objects) {
      if (!hotNames.has(o.name)) continue;
      const [x0, y0, x1, y1] = box(o, sx, sy);
      roundRectPath(gctx, x0, y0, x1 - x0, y1 - y0, 10 * k);
      gctx.stroke();
    }
    gctx.restore();
  }

  // brackets and label chips, referenced objects first (they get the free spots)
  const labelSize = Math.round(19 * u);
  const chipH = Math.round(28 * u);
  const fLabel = font(600, labelSize);
  const fDist = font(400, labelSize);
  const placed = [];
  const order = objects.slice().sort((a, b) => (hotNames.has(b.name) ? 1 : 0) - (hotNames.has(a.name) ? 1 : 0));
  for (const o of order) {
    const isHot = hotNames.has(o.name);
    const colour = isHot ? COLOURS.AMBER : (o.has_depth ? COLOURS.CYAN : COLOURS.GREY);
    const b = box(o, sx, sy);
    brackets(ctx, b[0], b[1], b[2], b[3], colour, Math.max(2, (isHot ? 4 : 3) * k), 0.22, 26 * Math.max(k, 0.6));
    const label = objectName(o);
    const dist = o.has_depth && Number.isFinite(o.distance_m) ? `${o.distance_m.toFixed(1)} m` : "no depth";
    const lw = textWidth(ctx, label, fLabel);
    const dw = textWidth(ctx, dist, fDist);
    const cw = lw + dw + 30 * u;
    let px = b[0];
    let py = b[1] - 34 * u;
    if (py < 6) py = b[1] + 6;
    px = Math.max(4, Math.min(px, w - cw - 4));
    let rect = [px, py, px + cw, py + chipH];
    while (overlaps(rect, placed)) {
      py += chipH + 3 * u;
      rect = [px, py, px + cw, py + chipH];
    }
    if (py > h - chipH - 6) continue;           // no free spot: the brackets alone mark it
    placed.push(rect);
    roundRectPath(ctx, px, py, cw, chipH, 8 * u);
    ctx.fillStyle = isHot ? COLOURS.CHIP_HOT : COLOURS.CHIP_LABEL;
    ctx.fill();
    ctx.textBaseline = "middle";
    ctx.font = fLabel;
    ctx.fillStyle = isHot ? COLOURS.AMBER : COLOURS.TEXT;
    ctx.fillText(label, px + 10 * u, py + chipH / 2 + 0.5);
    ctx.font = fDist;
    ctx.fillStyle = colour;
    ctx.fillText(dist, px + 20 * u + lw, py + chipH / 2 + 0.5);
  }

  // two referenced objects: the line between them and their relation
  const byName = new Map(objects.map((o) => [o.name, o]));
  const pair = refs.filter((n) => byName.has(n)).slice(0, 2).map((n) => byName.get(n));
  if (pair.length === 2) {
    const [a, bo] = pair;
    const ba = box(a, sx, sy), bb = box(bo, sx, sy);
    const ca = [(ba[0] + ba[2]) / 2, (ba[1] + ba[3]) / 2];
    const cb = [(bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2];
    ctx.strokeStyle = COLOURS.AMBER;
    ctx.lineWidth = Math.max(2, 3 * k);
    ctx.beginPath();
    ctx.moveTo(ca[0], ca[1]);
    ctx.lineTo(cb[0], cb[1]);
    ctx.stroke();
    ctx.fillStyle = COLOURS.AMBER;
    for (const c of [ca, cb]) {
      ctx.beginPath();
      ctx.arc(c[0], c[1], Math.max(4, 7 * k), 0, 2 * Math.PI);
      ctx.fill();
    }
    const key = [a.name, bo.name].sort().join("|");
    const label = frame.pairs ? frame.pairs[key] : null;
    let text = label ? (RELATION_CHIP[label] || "") : "";
    // the engine's measured value of that relation (the gap between the surfaces, the difference of ranges), or none
    const row = (frame.stable || []).find((r) => r.label === label
      && [r.a_name, r.b_name].sort().join("|") === key);
    if (text && row && Number.isFinite(row.value_m)) text = `${text} · ${row.value_m.toFixed(1)} m`;
    if (text) {
      const tw = textWidth(ctx, text, fLabel);
      const mx = (ca[0] + cb[0]) / 2, my = (ca[1] + cb[1]) / 2;
      chip(ctx, mx - tw / 2 - 12 * u, my - 17 * u, text, { weight: 600, size: labelSize, fg: COLOURS.INK_AMBER,
        bg: COLOURS.AMBER, padX: 12 * u, padY: 6 * u, radius: 7 * u });
    }
  }
}

function activeHit(store) {
  const s = store.search;
  return s && s.found && s.found.length ? s.found[0] : null;
}

function hitText(hit) {
  const dist = Number.isFinite(hit.distance_m) ? ` · ${hit.distance_m.toFixed(1)} m` : "";
  return `found: ${hit.query}${dist}`;
}

function drawSearch(ctx, w, h, store, now) {
  const hit = activeHit(store);
  searchKey = "";
  if (!hit) return;
  const [gw, gh] = graphSize(store);
  const { k, u } = scaleOf(w);
  const age = store.clockT(now) - hit.captured;
  const size = Math.round(19 * u);
  const text = hitText(hit);
  if (age < 1.5) {
    searchKey = "live";
    const sx = w / gw, sy = h / gh;
    const b = hit.bbox;
    dashedRect(ctx, b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy, COLOURS.AMBER, Math.max(2, 4 * k), 12 * Math.max(k, 0.5));
    chip(ctx, b[0] * sx, Math.max(6, b[1] * sy - 36 * u), text, { weight: 600, size, fg: COLOURS.INK_AMBER,
      bg: COLOURS.AMBER, padX: 10 * u, padY: 5 * u, radius: 7 * u });
    return;
  }
  if (!hit.image) return;                         // live: no view to show the hit in
  const url = ctx0.asset(hit.image);
  if (insetCache.url !== url) {
    insetCache.url = url;
    insetCache.ready = false;
    const img = new Image();
    img.decoding = "async";
    img.onload = () => {
      if (insetCache.url !== url) return;
      insetCache.ready = true;
      if (lastStore) draw(lastStore);
    };
    img.src = url;
    insetCache.img = img;
  }
  const seen = Math.round(age);
  searchKey = `inset|${seen}|${insetCache.ready}`;
  if (!insetCache.ready) return;
  const iw = Math.round(384 * Math.max(k, 0.5)), ih = Math.round(288 * Math.max(k, 0.5));
  const x = w - iw - 18 * k, y = 18 * k;
  const small = Math.round(15 * u);
  roundRectPath(ctx, x - 4, y - 4, iw + 8, ih + 12 + small * 1.6, 12 * k);
  ctx.fillStyle = COLOURS.BG;
  ctx.fill();
  ctx.save();
  roundRectPath(ctx, x, y, iw, ih, 10 * k);
  ctx.clip();
  ctx.drawImage(insetCache.img, x, y, iw, ih);
  ctx.restore();
  const b = hit.bbox, isx = iw / gw, isy = ih / gh;
  dashedRect(ctx, x + b[0] * isx, y + b[1] * isy, x + b[2] * isx, y + b[3] * isy, COLOURS.AMBER, Math.max(2, 3 * k),
    10 * Math.max(k, 0.5));
  ctx.font = font(400, small);
  ctx.fillStyle = COLOURS.AMBER;
  ctx.textBaseline = "top";
  ctx.fillText(`${text}  ·  seen ${seen} s ago`, x + 6, y + ih + 8, iw - 8);
}

function pulseOpacity(store, now) {
  const t = store.clockT(now);
  const pulse = 0.5 + 0.5 * Math.sin(2 * Math.PI * 1.6 * (clockRunning(store) ? t : now / 1000));
  return (150 + 80 * pulse) / 255;
}

export function animate(store, now) {
  let next = null;
  if (hot) {
    glow.style.opacity = String(pulseOpacity(store, now));
    next = 100;
  }
  const hit = activeHit(store);
  if (hit && clockRunning(store)) {
    const age = store.clockT(now) - hit.captured;
    const want = age < 1.5 ? "live" : (hit.image ? `inset|${Math.round(age)}|${insetCache.ready}` : "");
    if (want !== searchKey) draw(store);
    if (age < 1.5 || hit.image) {
      // next change: the switch from the live box to the inset, then each change of the rounded age
      const target = age < 1.5 ? hit.captured + 1.5 : hit.captured + Math.round(age) + 0.5;
      const ms = msUntil(store, now, target) + 5;
      next = next === null ? ms : Math.min(next, ms);
    }
  }
  return next;
}
