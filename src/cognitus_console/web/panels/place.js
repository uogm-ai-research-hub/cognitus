// Place estimate (memory.place): "looks like a kitchen 74 %" — a classification, styled as a guess, never as a
// measurement.  Hidden while no place is named.

export const deps = ["frame"];

let chip = null;
let lastKey = null;

export function mount(el) {
  chip = document.createElement("div");
  chip.className = "place-chip";
  chip.style.display = "none";
  el.appendChild(chip);
}

function article(word) {
  return /^[aeiou]/i.test(word) ? "an" : "a";
}

function escape(text) {
  return String(text).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

export function update(store) {
  const place = store.frame ? store.frame.place : null;
  const key = place ? `${place.label}|${place.certainty}|${(place.alternatives || []).join(",")}` : "";
  if (key === lastKey) return;
  lastKey = key;
  if (!place || !place.label) {
    chip.style.display = "none";
    return;
  }
  const pct = Number.isFinite(place.certainty) ? `${Math.round(place.certainty * 100)} %` : "";
  const alts = (place.alternatives || []).slice(0, 2);
  chip.innerHTML =
    `<span class="guess">looks like ${article(place.label)} <b>${escape(place.label)}</b></span>` +
    (pct ? `<span class="certainty">${pct}</span>` : "") +
    (alts.length ? `<span class="alternatives">or ${alts.map(escape).join(" or ")}</span>` : "");
  chip.title = "place estimate (classification, not a measurement)";
  chip.style.display = "";
}
