// COGNITUS Console: touch controls of the robot screen.
//
// Ask (a tap to talk: the robot opens the conversation as "Hey Kogi" alone does; shown when
// meta.capabilities.ask while nothing moves, enabled while the robot is awake; a halo while the conversation is open),
// the face <-> panels view toggle, the Scenes button
// (the source selector, view "scenes") and the System button (the hardware report, view "system"; each pressed again
// goes back) — app.js applies a view on the server's echo — the Sleep button (back to the start screen: the robot goes
// quiet until Activate; shown when meta.capabilities.sleep) and the STOP button, shown while
// meta.capabilities.stop (the motion governor runs; app.js then widens the band for it, body[data-stop]).  The Scenes
// button carries a red dot while the Record toggle (in the scenes view) has a recording running.  Robot layout only.

export const deps = ["meta", "connected", "view", "conversation", "activated", "library", "player", "recording",
  "onboarding", "reply"];
const REFUSED_MS = 3000;      // a refused tap on Ask says so on the button this long
const SIDE_VIEWS = ["scenes", "system"];      // views a button opens and, pressed again, leaves

const ICONS = {
  mic: `<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="3" width="6" height="11" rx="3"/>
        <path d="M5.5 11a6.5 6.5 0 0 0 13 0M12 17.5V21M8.5 21h7"/></svg>`,
  panels: `<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="4" width="11" height="9" rx="1.5"/>
           <rect x="16" y="4" width="5" height="4" rx="1"/><rect x="16" y="10" width="5" height="10" rx="1"/>
           <rect x="3" y="15" width="11" height="5" rx="1.5"/></svg>`,
  face: `<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="5" y="6" width="5" height="7" rx="2"/>
         <rect x="14" y="6" width="5" height="7" rx="2"/><path d="M9 17.5h6"/></svg>`,
  scenes: `<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="5" width="18" height="12" rx="2"/>
           <path d="M10 9l4.5 2.5L10 14z"/><path d="M7 20.5h10"/></svg>`,
  sleep: `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3v8"/>
          <path d="M6.8 6.6a7.5 7.5 0 1 0 10.4 0"/></svg>`,
  system: `<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="2"/>
           <rect x="9.5" y="9.5" width="5" height="5" rx="1"/>
           <path d="M9 3v3M15 3v3M9 18v3M15 18v3M3 9h3M3 15h3M18 9h3M18 15h3"/></svg>`,
};

const S = { el: null, ctx: null, ui: null, stopSentAt: 0, askTimer: null, view: "face", viewPending: null,
  pendingButton: null, before: "face" };     // before: the view the Scenes and System buttons go back to

export function mount(el, ctx) {
  S.el = el;
  S.ctx = ctx;
  if (ctx.layout !== "robot") return;
  el.innerHTML = `
    <div class="cg-controls">
      <button class="cg-ctl cg-ctl--ask" type="button" hidden disabled aria-label="Tap to talk">
        ${ICONS.mic}<span class="cg-ctl__label">Ask</span>
      </button>
      <button class="cg-ctl cg-ctl--view" type="button" aria-label="Show the panels">
        <span class="cg-ctl__icon">${ICONS.panels}</span><span class="cg-ctl__label">Panels</span>
      </button>
      <button class="cg-ctl cg-ctl--scenes" type="button" aria-label="Choose a scene" aria-pressed="false">
        ${ICONS.scenes}<span class="cg-ctl__label">Scenes</span>
      </button>
      <button class="cg-ctl cg-ctl--system" type="button" aria-label="Show the robot's hardware" aria-pressed="false">
        ${ICONS.system}<span class="cg-ctl__label">System</span>
      </button>
      <button class="cg-ctl cg-ctl--sleep" type="button" hidden aria-label="Put the robot to sleep">
        ${ICONS.sleep}<span class="cg-ctl__label">Sleep</span>
      </button>
      <button class="cg-ctl cg-ctl--stop" type="button" hidden aria-label="Stop the robot">
        <span class="cg-ctl__label">STOP</span>
      </button>
    </div>`;
  const q = (sel) => el.querySelector(sel);
  S.ui = {
    ask: q(".cg-ctl--ask"),
    askLabel: q(".cg-ctl--ask .cg-ctl__label"),
    view: q(".cg-ctl--view"),
    viewIcon: q(".cg-ctl--view .cg-ctl__icon"),
    viewLabel: q(".cg-ctl--view .cg-ctl__label"),
    scenes: q(".cg-ctl--scenes"),
    system: q(".cg-ctl--system"),
    sleep: q(".cg-ctl--sleep"),
    stop: q(".cg-ctl--stop"),
  };
  S.ui.sleep.addEventListener("click", () => {
    if (!S.ui.sleep.disabled) S.ctx.send({ type: "deactivate" });
  });

  // Ask: a tap opens the conversation (the robot answers that it listens)
  S.ui.ask.addEventListener("click", () => {
    if (!S.ui.ask.disabled) S.ctx.send({ type: "ask" });
  });

  // view toggle (from the scenes view it goes to the view the toggle names) and the Scenes button
  S.ui.view.addEventListener("click", () => requestView(S.ui.view, S.ui.view.dataset.target));
  for (const name of SIDE_VIEWS) {
    S.ui[name].addEventListener("click", () => {
      const shown = S.viewPending || S.view;
      requestView(S.ui[name], shown === name ? S.before : name);
    });
  }

  // STOP: acts on press, not on release; a keyboard press arrives as a click with detail 0
  const stop = S.ui.stop;
  stop.addEventListener("pointerdown", (ev) => {
    if (ev.button > 0) return;
    sendStop();
  });
  stop.addEventListener("click", (ev) => {
    if (ev.detail === 0 || performance.now() - S.stopSentAt > 600) sendStop();
  });
}

function requestView(button, next) {
  if (!S.ctx.send({ type: "view", view: next })) return;
  S.viewPending = next;
  S.pendingButton = button;
  button.classList.add("is-pending");
  setTimeout(() => {          // no echo from the server: give the button back
    if (S.viewPending !== next) return;
    S.viewPending = null;
    button.classList.remove("is-pending");
  }, 3000);
}

export function update(store) {
  if (!S.ui) return;
  const ui = S.ui;
  const caps = (store.meta && store.meta.capabilities) || {};
  const online = !!store.connected;

  // Ask: while nothing moves (STOP takes its place), enabled while the robot is awake and not introducing itself or
  // asking its onboarding question (its card takes the answer); a refusal says so on the button for a moment
  const phase = store.onboarding && store.onboarding.phase;
  ui.ask.hidden = !caps.ask || !!caps.stop;
  ui.ask.disabled = !(online && store.activated) || phase === "introducing" || phase === "onboarding";
  ui.ask.classList.toggle("is-listening", !!(store.conversation && store.conversation.awake));
  const reply = store.reply;
  const refused = !!(reply && reply.command === "ask" && reply.error && performance.now() - reply.receivedAt < REFUSED_MS);
  ui.askLabel.textContent = refused ? "Not now" : "Ask";
  ui.ask.title = refused ? reply.error : "";
  if (refused) {
    clearTimeout(S.askTimer);
    S.askTimer = setTimeout(() => { ui.askLabel.textContent = "Ask"; ui.ask.title = ""; },
      REFUSED_MS - (performance.now() - reply.receivedAt));
  }

  // view toggle: shows the view it switches to
  S.view = ["panels", ...SIDE_VIEWS].includes(store.view) ? store.view : "face";
  if (!SIDE_VIEWS.includes(S.view)) S.before = S.view;
  if (S.viewPending === S.view || !online) S.viewPending = null;
  for (const button of [ui.view, ui.scenes, ui.system]) {
    button.classList.toggle("is-pending", S.viewPending !== null && S.pendingButton === button);
  }
  ui.view.disabled = !online;
  const base = SIDE_VIEWS.includes(S.view) ? S.before : S.view;   // from a side view it shows the other main view
  const target = base === "face" ? "panels" : "face";
  if (ui.view.dataset.target !== target) {
    ui.view.dataset.target = target;
    ui.viewIcon.innerHTML = ICONS[target];
    ui.viewLabel.textContent = target === "panels" ? "Panels" : "Face";
    ui.view.setAttribute("aria-label", target === "panels" ? "Show the panels" : "Show the face");
  }

  // Scenes: the selector, once the robot has something to choose from
  const inScenes = S.view === "scenes";
  ui.scenes.disabled = !online || !(store.library || store.player);
  ui.scenes.setAttribute("aria-pressed", String(inScenes));
  ui.scenes.classList.toggle("is-on", inScenes);
  ui.scenes.setAttribute("aria-label", inScenes ? "Back from the scenes" : "Choose a scene");
  // the Record toggle lives in the scenes view: a red dot on its button while a recording runs
  ui.scenes.classList.toggle("is-recording", !!(store.recording && store.recording.recording));

  // System: the hardware report (or that discovery has not reported yet)
  const inSystem = S.view === "system";
  ui.system.disabled = !online;
  ui.system.setAttribute("aria-pressed", String(inSystem));
  ui.system.classList.toggle("is-on", inSystem);
  ui.system.setAttribute("aria-label", inSystem ? "Back from the hardware report" : "Show the robot's hardware");

  // Sleep: back to the start screen
  ui.sleep.hidden = !caps.sleep;
  ui.sleep.disabled = !online || !store.activated;

  // STOP: while motion runs
  ui.stop.hidden = !caps.stop;
  ui.stop.disabled = !online;
}

function sendStop() {
  S.stopSentAt = performance.now();
  S.ctx.send({ type: "stop" });
}
