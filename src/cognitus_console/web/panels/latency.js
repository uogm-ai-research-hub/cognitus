// Per-frame cost (render.cost_panel): median of the last 15 graphs per stage, as sent in frame.timing_ms.
// Video: the studio panel; robot: a compact "detect · relations" strip inside the header.

import { millis } from "../theme.js";

export const deps = ["frame", "meta"];

const ROWS = [["detect", "Open-vocab detection"], ["depth", "3D geometry"], ["relations", "Relations"]];
let els = null;
let lastKey = null;

export function mount(el) {
  el.innerHTML = `
    <div class="panel-title">PER FRAME · MEDIAN</div>
    <div class="rows">${ROWS.map(([key, name]) => `
      <div class="row"><div class="name">${name}</div><div class="value ${key === "detect" ? "" : "cyan"}"
        data-key="${key}">--</div></div>`).join("")}
    </div>
    <div class="engine"><div class="engine-name"></div><div>spatial relations</div></div>
    <div class="compact">
      <span>detect <span class="v detect" data-compact="detect">--</span></span>
      <span>relations <span class="v" data-compact="relations">--</span></span>
    </div>`;
  els = {
    values: Object.fromEntries(ROWS.map(([key]) => [key, el.querySelector(`[data-key="${key}"]`)])),
    compact: {
      detect: el.querySelector('[data-compact="detect"]'),
      relations: el.querySelector('[data-compact="relations"]'),
    },
    engine: el.querySelector(".engine-name"),
  };
}

export function update(store) {
  const timing = (store.frame && store.frame.timing_ms) || {};
  const engine = (store.frame && store.frame.engine) || (store.meta && store.meta.engine) || "";
  const key = JSON.stringify(timing) + engine;
  if (key === lastKey) return;
  lastKey = key;
  for (const [k] of ROWS) els.values[k].textContent = millis(timing[k]);
  for (const k of ["detect", "relations"]) els.compact[k].textContent = millis(timing[k]);
  els.engine.textContent = engine ? `${engine.toUpperCase()} engine` : "";
}
