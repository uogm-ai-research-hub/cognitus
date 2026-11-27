// COGNITUS Console: the start screen.
//
// Full-screen COGNITUS wordmark, the university's logo fixed at the top centre, one large "Activate" button on a still
// background (nothing is redrawn while the screen waits: the robot's browser draws on the CPU).
// Pressing Activate sends {type: "activate"} (the robot plays its activation sound); the screen fades out only when
// the server confirms (store.activated), so a reload after activation skips it.  A faint welcome sound
// plays once when the screen appears (when the browser allows sound before a touch).

import { welcome as welcomeSound } from "./sound.js";

export const deps = ["activated", "meta", "connected"];

const FADE_MS = 650;
const NO_ANSWER_MS = 8000;

const S = {
  el: null, ctx: null, ui: null,
  pending: false, pendingTimer: null, readyShown: false, hidden: false, fadeTimer: null,
  welcomed: false,
};

export function mount(el, ctx) {
  S.el = el;
  S.ctx = ctx;
  if (ctx.layout !== "robot") return;     // the video layout never shows the start screen
  el.innerHTML = `
    <div class="cg-start" role="dialog" aria-modal="true" aria-label="Start COGNITUS">
      <div class="cg-start__body">
        <svg class="cg-start__sleep" viewBox="0 0 400 260" aria-hidden="true">
          <rect x="82" y="104" width="96" height="10" rx="5"/>
          <rect x="222" y="104" width="96" height="10" rx="5"/>
          <rect x="171" y="210" width="58" height="7" rx="3.5"/>
        </svg>
        <div class="cg-start__wordmark">COGNITUS</div>
        <div class="cg-start__tagline">modular cognitive platform</div>
        <div class="cg-start__scene"></div>
        <button class="cg-start__activate" type="button" disabled>
          <span class="cg-start__label">Activate</span>
          <span class="cg-start__progress" aria-hidden="true"><span></span></span>
        </button>
        <div class="cg-start__status" aria-live="polite">connecting to the robot</div>
      </div>
      <div class="cg-start__credits">
        <img class="cg-start__logo" alt="" hidden>
        <span class="cg-start__affiliation"></span>
      </div>
    </div>`;
  const q = (sel) => el.querySelector(sel);
  S.ui = {
    screen: q(".cg-start"),
    button: q(".cg-start__activate"),
    label: q(".cg-start__label"),
    status: q(".cg-start__status"),
    scene: q(".cg-start__scene"),
    logo: q(".cg-start__logo"),
    affiliation: q(".cg-start__affiliation"),
  };
  // the logo is the university's identity mark (it carries the name); the affiliation text stands in when it is missing
  S.ui.logo.addEventListener("error", () => {
    S.ui.logo.hidden = true;
    S.ui.affiliation.hidden = false;
  });
  S.ui.logo.addEventListener("load", () => {
    S.ui.logo.hidden = false;
    S.ui.affiliation.hidden = true;
  });
  S.ui.button.addEventListener("click", press);
}

export function update(store) {
  if (!S.ui) return;
  const ui = S.ui;
  const meta = store.meta;

  if (meta) {
    const credits = meta.credits || {};
    const logo = S.ctx.asset(credits.logo || "/brand/logo.png");
    if (ui.logo.getAttribute("src") !== logo) ui.logo.setAttribute("src", logo);
    ui.affiliation.textContent = credits.affiliation || "";
    ui.logo.alt = credits.affiliation || "";
    ui.scene.textContent = meta.mode === "live" ? "live camera"
      : [meta.title, meta.source].filter(Boolean).join("  ·  ");
  }

  if (store.activated) {
    clearPending();
    hide(S.pending || S.readyShown);
    return;
  }
  show();

  const ready = store.connected && !!meta;
  ui.button.disabled = !ready || S.pending;
  if (S.pending) return;
  ui.label.textContent = "Activate";
  if (!store.connected) ui.status.textContent = "connecting to the robot";
  else if (!meta) ui.status.textContent = "waiting for the robot";
  else ui.status.textContent = meta.mode === "live" ? "ready" : "ready · recorded scene";
  if (ready) S.readyShown = true;
  if (ready && !S.welcomed) {
    S.welcomed = true;
    welcomeSound();
  }
}

function press() {
  if (S.pending || S.ui.button.disabled) return;
  if (!S.ctx.send({ type: "activate" })) {
    S.ui.status.textContent = "not connected — try again";
    return;
  }
  S.pending = true;
  S.ui.button.disabled = true;
  S.ui.screen.classList.add("is-pending");
  S.ui.label.textContent = "Activating";
  S.ui.status.textContent = "waking up";
  S.pendingTimer = setTimeout(() => {
    clearPending();
    S.ui.button.disabled = false;
    S.ui.label.textContent = "Activate";
    S.ui.status.textContent = "no answer from the robot — try again";
  }, NO_ANSWER_MS);
}

function clearPending() {
  if (S.pendingTimer !== null) clearTimeout(S.pendingTimer);
  S.pendingTimer = null;
  S.pending = false;
  S.ui.screen.classList.remove("is-pending");
}

// Fade out when the activation happened in front of the viewer; disappear at once after a reload.
function hide(fade) {
  if (S.hidden) return;
  S.hidden = true;
  const screen = S.ui.screen;
  if (!fade) {
    screen.classList.add("is-gone");
    return;
  }
  screen.classList.add("is-leaving");
  S.fadeTimer = setTimeout(() => {
    S.fadeTimer = null;
    if (S.hidden) screen.classList.add("is-gone");
  }, FADE_MS);
}

// A new replay epoch (or a server restart) may report "not activated" again: the start screen returns.
function show() {
  if (!S.hidden) return;
  S.hidden = false;
  S.readyShown = false;
  if (S.fadeTimer !== null) clearTimeout(S.fadeTimer);
  S.fadeTimer = null;
  S.ui.screen.classList.remove("is-leaving", "is-gone");
  S.welcomed = false;
}
