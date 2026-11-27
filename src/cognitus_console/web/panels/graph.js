// Scene graph (render.graph_panel): the stable, informative relations the brain knows (frame.stable), then up to two
// inferred support edges when there is room.  Measured depth relations: solid CYAN chip and CYAN value; measured 2D
// relations: solid slate chip; inferred support: dashed GREY chip "PROBABLY ON", muted; undecided edges appear only
// as a count in the header, never as a relation.

import { RELATION_CHIP, DEPTH_RELATIONS, inferredChip, holderText } from "../theme.js";

export const deps = ["frame"];

let els = null;
let layout = "robot";
let lastKey = null;

export function mount(el, ctx) {
  layout = ctx.layout;
  el.innerHTML = `
    <div class="panel-title">${ctx.layout === "robot" ? "SCENE GRAPH" : "SCENE GRAPH · STABLE RELATIONS"}</div>
    <div class="counts"><span class="count-text"></span><span class="undecided" hidden></span></div>
    <div class="rows"></div>`;
  els = {
    counts: el.querySelector(".count-text"),
    undecided: el.querySelector(".undecided"),
    rows: el.querySelector(".rows"),
    el,
  };
}

function escape(text) {
  return String(text).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

function capacity() {
  const rowH = layout === "robot" ? 28 : 32;
  return Math.max(1, Math.floor(els.rows.clientHeight / rowH) || (layout === "robot" ? 8 : 6));
}

export function update(store) {
  const f = store.frame;
  const stable = f ? f.stable || [] : [];
  const inferred = [];
  if (f) {
    for (const o of f.objects || []) {
      const s = o.support;
      if (!s || s.measured !== false) continue;
      const chip = inferredChip(s.type);
      const holder = holderText(s);
      if (chip && holder) inferred.push({ a: o.label, chip, b: holder, evidence: s.evidence });
    }
  }
  const counts = f && f.counts ? f.counts : null;
  const key = JSON.stringify([stable, inferred, counts]);
  if (key === lastKey) return;
  lastKey = key;

  if (counts) {
    els.counts.textContent = `${counts.objects} objects · ${counts.decided} measured`;
    els.counts.title = "objects and measured edges of this frame";
    if (counts.undecided > 0) {
      els.undecided.textContent = `? ${counts.undecided} undecided`;
      els.undecided.title = "edges the engine could not decide; never shown or spoken as facts";
      els.undecided.hidden = false;
    } else {
      els.undecided.hidden = true;
    }
  } else {
    els.counts.textContent = "";
    els.undecided.hidden = true;
  }

  const cap = capacity();
  const rows = [];
  for (const r of stable.slice(0, cap)) {
    const depth = DEPTH_RELATIONS.has(r.label);
    const cls = depth ? "depth" : "flat";
    const value = r.value_m === null || r.value_m === undefined ? ""
      : `<span class="value ${cls}">${r.value_m.toFixed(2)} m</span>`;
    rows.push(`<div class="row measured"><span class="a">${escape(r.a)}</span>` +
      `<span class="rel ${cls}">${escape(RELATION_CHIP[r.label] || r.label.toUpperCase())}</span>` +
      `<span class="b">${escape(r.b)}</span>${value}</div>`);
  }
  for (const r of inferred.slice(0, Math.min(2, cap - rows.length))) {
    rows.push(`<div class="row inferred" title="support inferred (${escape(r.evidence || "prior")}), not measured">` +
      `<span class="a">${escape(r.a)}</span><span class="rel">${escape(r.chip)}</span>` +
      `<span class="b">${escape(r.b)}</span><span class="value">inferred</span></div>`);
  }
  if (!rows.length) rows.push(`<div class="empty">${f ? "no stable relations yet" : "waiting for the first scene"}</div>`);
  els.rows.innerHTML = rows.join("");
}
