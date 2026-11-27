// Title card (render.title_card), video layout only: scene title, one line on what runs, authors and the university
// logo for the first 3.2 s of the session; opaque until 2.2 s, then a 1 s fade (a CSS opacity transition).

import { msUntil, clockRunning } from "./draw.js";

export const deps = ["meta", "activated"];

// what runs where, by the recorded language model's mode (nothing assumed when the recording does not say)
const SUB = {
  cloud: "A real RGB-D recording. Detection, depth-aware relations and speech run live on the robot; a cloud language model phrases the answers.",
  local: "A real RGB-D recording. Detection, depth-aware relations, the language model and speech all run live on the robot.",
  "": "A real RGB-D recording. Detection, depth-aware relations and speech run live on the robot.",
};
let root = null;
let els = null;
let phase = "";

export function mount(el, ctx) {
  el.innerHTML = `
    <div class="tc">
      <div class="tc-title"></div>
      <div class="tc-sub"></div>
      <div class="tc-authors"></div>
      <img class="tc-logo" alt="" draggable="false">
    </div>`;
  root = el.querySelector(".tc");          // the container stays shown; the card inside fades and hides
  els = {
    title: el.querySelector(".tc-title"),
    sub: el.querySelector(".tc-sub"),
    authors: el.querySelector(".tc-authors"),
    logo: el.querySelector(".tc-logo"),
    asset: ctx.asset,
  };
  root.classList.add("gone");
}

function setPhase(p) {
  if (p === phase) return;
  phase = p;
  root.classList.toggle("gone", p === "gone");
  root.classList.toggle("fading", p === "fading");
}

function phaseAt(store, now) {
  const meta = store.meta;
  if (!meta || meta.mode !== "replay") return "gone";
  const t = store.clockT(now);
  if (t >= 3.2) return "gone";
  return t >= 2.2 ? "fading" : "shown";
}

export function update(store, now) {
  const meta = store.meta;
  if (meta) {
    els.title.textContent = meta.title || meta.scene || "";
    els.sub.textContent = meta.mode === "replay" ? (SUB[meta.llm_mode] || SUB[""]) : "";
    const credits = meta.credits || {};
    els.authors.textContent = credits.authors || "";
    if (credits.logo) els.logo.src = els.asset(credits.logo);
    els.logo.style.display = credits.logo ? "" : "none";
  }
  const p = phaseAt(store, now);
  if (p === "shown" && phase !== "shown") {
    // back to opaque at once (new epoch): no transition into view
    root.style.transition = "none";
    setPhase(p);
    void root.offsetWidth;
    root.style.transition = "";
    return;
  }
  setPhase(p);
}

export function animate(store, now) {
  if (!clockRunning(store)) return null;
  const p = phaseAt(store, now);
  setPhase(p);
  if (p === "shown") return msUntil(store, now, 2.2);
  if (p === "fading") return msUntil(store, now, 3.2);
  return null;
}
