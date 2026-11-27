// COGNITUS Console brand: the colours, fonts and relation names of the studio videos (tools/studio/render.py).
// Read-only for every module; styles.css mirrors the colours as CSS variables.

export const COLOURS = Object.freeze({
  BG: "#090c14",
  PANEL: "#111621",
  LINE: "#262e3e",
  TEXT: "#ecf0f6",
  MUTED: "#8b96aa",
  CYAN: "#3dd6f5",
  AMBER: "#ffb547",
  GREY: "#96a0af",
  CHIP_HEADER: "#181e2c",   // header source chip
  CHIP_LABEL: "#0a0e16",    // object label chip
  CHIP_HOT: "#281e0a",      // label chip of a referenced object
  CHIP_2D: "#343c4e",       // measured 2D relation chip
  SUBS: "#0e121c",          // subtitle band
  INK_AMBER: "#140e00",     // text on an AMBER chip
  INK_CYAN: "#06141a",      // text on a CYAN chip
  RADAR_TEXT: "#5a6478",    // radar ring labels
  NO_READING: "#0e1016",    // depth pixel without a reading
  WHITE: "#ffffff",
});

export const FONTS = Object.freeze({
  SANS: "Inter, sans-serif",
  MONO: "'JetBrains Mono', monospace",
});

// Canvas font string, e.g. font(600, 19) or font(500, 17, true) for the mono face.
export function font(weight, size, mono = false) {
  return `${weight} ${size}px ${mono ? FONTS.MONO : FONTS.SANS}`;
}

export const RELATION_CHIP = Object.freeze({
  on: "ON", attached_to: "ATTACHED TO", occludes: "HIDES", in_front_of: "IN FRONT OF", behind: "BEHIND",
  near_three_d: "NEAR (3D)", near: "NEAR", left_of: "LEFT OF", right_of: "RIGHT OF",
  above: "ABOVE", below: "BELOW",
  coplanar: "SAME SURFACE", occluded_by: "HIDDEN BY", overlap: "OVERLAPS IN VIEW",
});

export const DEPTH_RELATIONS = Object.freeze(new Set(
  ["on", "attached_to", "occludes", "in_front_of", "behind", "near_three_d", "near"]));

// srm-v3 support types (support_forest.TYPES) as relation chips; "ground" is the floor itself and has no chip.
export const SUPPORT_CHIP = Object.freeze({ below: "ON", behind: "ATTACHED TO" });

// Below this share of the tracked evidence an object's name is shown with its runner-up, as the brain says it
// ("could also be a mug"; cognitus_cognition brain certain_share).
const LABEL_SURE = 0.6;

// The name of an object as the camera view labels it: "cup", or "cup or mug" while the tracker is not sure.
export function objectName(o) {
  const alts = o.label_alternatives || [];
  const unsure = alts.length > 0 && Number.isFinite(o.label_certainty) && o.label_certainty < LABEL_SURE;
  return unsure ? `${o.label} or ${alts[0]}` : o.label;
}

// Chip text of an inferred support edge (measured: false) — never styled like a measurement.
export function inferredChip(type) {
  const chip = SUPPORT_CHIP[type];
  return chip ? `PROBABLY ${chip}` : null;
}

// Name of a support holder for display: the confirmed object's label, else what kind of holder it is.
export function holderText(support) {
  if (!support) return null;
  if (support.holder_label) return support.holder_label;
  return { floor: "the floor", surface: "a surface", hidden: "the hidden floor" }[support.holder_kind] || null;
}

// Per-stage cost as the studio prints it: whole ms from 10 ms, else one decimal.
export function millis(v) {
  if (v === null || v === undefined || !Number.isFinite(v)) return "--";
  return v >= 10 ? `${Math.round(v)} ms` : `${v.toFixed(1)} ms`;
}

// Shortest decimal form of a number ("0.5", "5", "3").
export function short(v) {
  return Number.isFinite(v) ? String(Math.round(v * 100) / 100) : "--";
}
