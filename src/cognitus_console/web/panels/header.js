// Header (render.header): COGNITUS wordmark, tagline, scene title, source chip, session clock, link status.
// The video layout runs the clock at ≤ 10 fps while the session plays; the robot layout shows no running clock, but
// a red "● REC m:ss" badge (1 Hz) whenever the recorder writes a full session (store.recording, the Record toggle).

import { clockRunning } from "./draw.js";

export const deps = ["meta", "connected", "activated", "recording"];

let els = null;
let layout = "robot";
let lastClock = "";
let lastRec = "";

export function mount(el, ctx) {
  layout = ctx.layout;
  el.innerHTML = `
    <div class="brand-group">
      <span class="wordmark">COGNITUS</span>
      <span class="tagline">modular cognitive platform</span>
    </div>
    <div class="right-group">
      <span class="title"></span>
      <span class="source"></span>
      <span class="rec" hidden><span class="rec-dot"></span><span class="rec-text">REC</span></span>
      <span class="link" title="reconnecting"></span><span class="link-text">reconnecting</span>
      <span class="clock"></span>
    </div>`;
  els = {
    title: el.querySelector(".title"),
    source: el.querySelector(".source"),
    clock: el.querySelector(".clock"),
    rec: el.querySelector(".rec"),
    recText: el.querySelector(".rec-text"),
  };
  // the robot layout carries the scene title on the left, next to the wordmark
  if (layout === "robot") el.querySelector(".brand-group").appendChild(els.title);
}

function sourceText(meta) {
  if (!meta) return "";
  if (layout === "robot") {      // short form: "replay 0.5×" / "playback 0.5×" (a recorded scene) / "live camera"
    const parts = (meta.source || "").split("·");
    return parts.length > 1 ? parts[parts.length - 1].trim() : (meta.source || meta.mode);
  }
  return meta.source || "";
}

export function update(store, now) {
  const meta = store.meta;
  els.title.textContent = meta ? (meta.title || meta.scene || "") : "";
  const src = sourceText(meta);
  els.source.textContent = src;
  // while recording (always the live camera) the REC badge takes the source chip's place
  els.source.style.display = src && !recording(store) ? "" : "none";
  drawClock(store, now);
  drawRec(store);
}

// Recording (robot layout): shown while the recorder says so, with the time since it started.
function recording(store) {
  return layout === "robot" && !!store.recording && !!store.recording.recording;
}

function drawRec(store) {
  const on = recording(store);
  els.rec.hidden = !on;
  if (!on) {
    lastRec = "";
    return;
  }
  const since = store.recording.since;
  let text = "REC";
  if (Number.isFinite(since)) {
    const s = Math.max(0, Math.floor(Date.now() / 1000 - since));
    text = `REC ${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
  }
  if (text !== lastRec) {
    lastRec = text;
    els.recText.textContent = text;
  }
}

// Session seconds shown: a finished replay stops at its length.
function shownTime(store, now) {
  const t = store.clockT(now);
  const end = store.meta && store.meta.duration_s;
  return Number.isFinite(end) ? Math.min(t, end) : t;
}

function drawClock(store, now) {
  if (layout !== "video") return;
  const t = shownTime(store, now);
  const text = `t ${t.toFixed(1).padStart(5, " ")} s`;
  if (text !== lastClock) {
    lastClock = text;
    els.clock.textContent = text;
  }
}

export function animate(store, now) {
  if (recording(store)) {
    drawRec(store);
    return 1000 - (Date.now() % 1000) + 5;
  }
  if (layout !== "video" || !clockRunning(store)) return null;
  drawClock(store, now);
  const end = store.meta.duration_s;
  return Number.isFinite(end) && store.clockT(now) >= end ? null : 100;
}
