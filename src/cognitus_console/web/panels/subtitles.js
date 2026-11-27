// Subtitles (render.subtitles): the person's question and the robot's answer typed word by word in step with the
// speech, the thinking line with animated dots, the "observing" idle line, and the info line
// "kind · thought 1.8 s · model · cloud" (or "on the robot": where the language model ran, live from its state,
// in a replay from the recorded mode; nothing when it is not known).  The DOM changes only when the shown text changes (≤ 10 fps).

import { font } from "../theme.js";
import { textWidth } from "./draw.js";

export const deps = ["speech", "question", "state", "meta"];

const BUSY = new Set(["thinking", "searching", "listening", "found", "unsure"]);
let els = null;
let layout = "robot";
let measure = null;
let lastKey = "";

export function mount(el, ctx) {
  layout = ctx.layout;
  el.innerHTML = `<div class="line"></div>`;
  els = { line: el.querySelector(".line"), el };
  measure = document.createElement("canvas").getContext("2d");
}

function escape(text) {
  return String(text).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

// What the band shows at session time t.
function content(store, t) {
  const sp = store.speech, q = store.question;
  let event = null, tag = "";
  if (sp && t >= sp.t && (!q || sp.t >= q.t)) {
    event = sp;
    tag = "robot";
  } else if (q && t >= q.t) {
    event = q;
    tag = "person";
  }
  if (event) {
    const progress = Math.min(1, (t - event.t) / Math.max(0.4, 0.85 * (event.duration || 0)));
    const words = String(event.text || "").split(/\s+/).filter(Boolean);
    const n = Math.max(1, Math.ceil(words.length * Math.max(0, progress)));
    return { kind: "event", event, tag, shown: words.slice(0, n).join(" "), done: n >= words.length,
      nextAt: event.t + Math.max(0.4, 0.85 * (event.duration || 0)) * (n / Math.max(1, words.length)) };
  }
  const st = store.state || {};
  if (BUSY.has(st.state)) {
    const animated = st.state === "thinking" || st.state === "searching" || st.state === "listening";
    const dots = animated ? ".".repeat(1 + (Math.floor(t * 3) % 3)) : "";
    return { kind: "busy", text: `${st.detail || st.state}${dots}`, animated };
  }
  // idle: the idle detail ("observing"); speaking before its speech message arrives: the state itself
  return { kind: "idle", text: st.state && st.state !== "idle" ? (st.detail || st.state) : (st.detail || "observing") };
}

function info(store, event) {
  if (event.type === "question") return "spoken question";
  const thought = Number.isFinite(event.latency_s) && event.latency_s > 0;
  // introduction and onboarding sentences are mostly templates: a model is named only when it phrased the sentence
  const scripted = (event.kind === "introduction" || event.kind === "onboarding") && !thought;
  const model = scripted ? "" : (event.model || (store.llm && store.llm.model) || (store.meta && store.meta.llm) || "");
  const parts = [event.kind];
  if (thought) parts.push(`thought ${event.latency_s.toFixed(1)} s`);
  if (model) {
    parts.push(model);
    const mode = (store.llm && store.llm.mode) || (store.meta && store.meta.llm_mode);
    if (mode === "cloud") parts.push("cloud");
    else if (mode === "local") parts.push("on the robot");
  }
  return parts.join(" · ");
}

function render(store, now) {
  const t = store.clockT(now);
  const c = content(store, t);
  let key;
  if (c.kind === "event") key = `e|${c.tag}|${c.event.t}|${c.shown}`;
  else key = `${c.kind}|${c.text}`;
  if (key === lastKey) return c;
  lastKey = key;
  if (c.kind === "event") {
    const avail = els.line.clientWidth - (layout === "video" ? 140 + 330 : 110);   // minus tag (and info line)
    const big = layout === "video" ? 30 : 20;
    const fits = textWidth(measure, c.shown, font(500, big)) <= Math.max(200, avail);
    const tagText = c.tag === "robot" ? "COGNITUS" : "PERSON";
    els.line.className = "line";
    els.line.innerHTML =
      `<span class="tag ${c.tag}">${tagText}</span>` +
      `<span class="text${fits ? "" : " small"}"><span>${escape(c.shown)}</span></span>` +
      `<span class="info">${escape(info(store, c.event))}</span>`;
  } else if (c.kind === "busy") {
    els.line.className = "line";
    els.line.innerHTML = `<span class="tag robot">COGNITUS</span><span class="text thinking small">` +
      `<span>${escape(c.text)}</span></span>`;
  } else {
    els.line.className = "line idle-line";
    els.line.innerHTML = `<span class="idle-dot"></span><span class="idle-text">${escape(c.text)}</span>`;
  }
  return c;
}

export function update(store, now) {
  lastKey = "";
  render(store, now);
}

export function animate(store, now) {
  if (!store.meta || (store.meta.mode === "replay" && !store.activated)) return null;
  const c = render(store, now);
  const speed = store.meta.speed || 1;
  if (c.kind === "event" && !c.done) {
    return Math.max(100, ((c.nextAt - store.clockT(now)) / speed) * 1000 + 5);
  }
  const sp = store.speech;
  if (sp && store.clockT(now) < sp.t) return Math.max(100, ((sp.t - store.clockT(now)) / speed) * 1000);
  if (c.kind === "busy" && c.animated) return 1000 / 3 / speed;
  return null;
}
