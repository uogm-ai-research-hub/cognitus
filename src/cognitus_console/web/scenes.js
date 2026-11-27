// COGNITUS Console: the source selector of the robot screen, view "scenes".
//
// Live: the recorded scenes on the robot (store.library, kind "scenes") as touch cards, the transport of the dataset
// player (play / pause, stop, loop) and the input switch "Recorded scenes" | "Live camera" (enabled while the robot's
// camera can be started, otherwise disabled with the server's reason; the camera runs only while it is the input, so
// "Camera starting…" shows until its first frames, and a failed start shows why).  Replay: the recorded sessions next to the
// one being replayed (kind "sessions"), same transport, no input switch.  Robot layout only.
//
// Live, at the end of the transport: the Record toggle (off by default).  While the live camera is the input it asks
// the recorder for a full session with images ({type: "record", on}); its state follows the recorder's answer
// (store.recording), never the local tap.  The header shows "● REC m:ss" while it runs, in every view.  Below the
// transport: the space the recordings take and the free space, why the last recording stopped by itself (the
// time limit, the disk), and Delete recordings (a second tap within 4 s confirms; {type: "delete_recordings"}).
// Recordings are never deleted automatically; below the recorder's free-space floor Record is disabled and says why.

export const deps = ["library", "player", "notice", "connected", "recording"];

const PENDING_MS = 4000;      // a command without an answer gives its button back after this
const NOTICE_MS = 4500;       // a refused command stays readable this long
const CONFIRM_MS = 4000;      // a destructive button waits this long for its confirming second tap

const ICONS = {
  play: `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5.5v13l10.5-6.5z"/></svg>`,
  pause: `<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="6.5" y="5.5" width="4" height="13" rx="1"/>
          <rect x="13.5" y="5.5" width="4" height="13" rx="1"/></svg>`,
  stop: `<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="6.5" y="6.5" width="11" height="11" rx="1.5"/></svg>`,
  loop: `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M17 3.5l3 3-3 3M20 6.5H8.5a4.5 4.5 0 0 0-4.5 4.5v.5
         M7 20.5l-3-3 3-3M4 17.5h11.5a4.5 4.5 0 0 0 4.5-4.5v-.5"/></svg>`,
  scenes: `<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="5" width="18" height="12" rx="2"/>
           <path d="M10 9l4.5 2.5L10 14z"/><path d="M7 20.5h10"/></svg>`,
  camera: `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3.5 8.5a2 2 0 0 1 2-2h2l1.5-2h6l1.5 2h2a2 2 0 0 1 2 2v9
           a2 2 0 0 1-2 2h-13a2 2 0 0 1-2-2z"/><circle cx="12" cy="13" r="3.5"/></svg>`,
};

const S = { el: null, ctx: null, ui: null, itemsKey: "", pending: null, pendingTimer: null, sentAt: 0,
  recordingSeen: null,        // the recording message a pending Record tap waits to see replaced
  armedUntil: 0, armTimer: null, store: null };

export function mount(el, ctx) {
  S.el = el;
  S.ctx = ctx;
  if (ctx.layout !== "robot") return;
  el.innerHTML = `
    <div class="sc">
      <div class="sc-head">
        <div class="panel-title sc-title">Scenes</div>
        <div class="sc-count"></div>
        <div class="sc-reason" aria-live="polite"></div>
        <div class="sc-inputs" role="group" aria-label="Input">
          <button class="sc-input sc-input--dataset" type="button">${ICONS.scenes}<span>Recorded scenes</span></button>
          <button class="sc-input sc-input--camera" type="button">${ICONS.camera}<span>Live camera</span></button>
        </div>
      </div>
      <div class="sc-transport">
        <button class="sc-btn sc-btn--play" type="button" aria-label="Play">${ICONS.play}</button>
        <button class="sc-btn sc-btn--stop" type="button" aria-label="Stop">${ICONS.stop}</button>
        <button class="sc-btn sc-btn--loop" type="button" aria-label="Loop" aria-pressed="false">${ICONS.loop}</button>
        <div class="sc-now">
          <div class="sc-now__line"><span class="sc-now__title"></span><span class="sc-now__state"></span></div>
          <div class="sc-progress"><div class="sc-progress__bar"></div></div>
        </div>
        <div class="sc-time mono"></div>
        <button class="sc-rec" type="button" aria-pressed="false" hidden>
          <span class="sc-rec__dot" aria-hidden="true"></span><span class="sc-rec__label">Record</span>
        </button>
      </div>
      <div class="sc-records" hidden>
        <span class="sc-records__space"></span>
        <span class="sc-records__why"></span>
        <button class="sc-records__delete" type="button">Delete recordings</button>
      </div>
      <div class="sc-grid" role="list"></div>
      <div class="sc-empty"></div>
      <div class="sc-notice" role="status" hidden></div>
    </div>`;
  const q = (sel) => el.querySelector(sel);
  S.ui = {
    title: q(".sc-title"), count: q(".sc-count"), inputs: q(".sc-inputs"),
    dataset: q(".sc-input--dataset"), camera: q(".sc-input--camera"), reason: q(".sc-reason"),
    play: q(".sc-btn--play"), stop: q(".sc-btn--stop"), loop: q(".sc-btn--loop"),
    nowTitle: q(".sc-now__title"), nowState: q(".sc-now__state"), bar: q(".sc-progress__bar"),
    time: q(".sc-time"), rec: q(".sc-rec"), recLabel: q(".sc-rec__label"), grid: q(".sc-grid"), empty: q(".sc-empty"), notice: q(".sc-notice"),
    records: q(".sc-records"), space: q(".sc-records__space"), why: q(".sc-records__why"),
    del: q(".sc-records__delete"),
  };
  S.ui.dataset.addEventListener("click", () => send({ type: "source", kind: "dataset" }, "dataset"));
  S.ui.camera.addEventListener("click", () => send({ type: "source", kind: "camera" }, "camera"));
  S.ui.play.addEventListener("click", () => {
    const playing = S.ui.play.dataset.action === "pause";
    send({ type: "scene", action: playing ? "pause" : "play" }, "play");
  });
  S.ui.stop.addEventListener("click", () => send({ type: "scene", action: "stop" }, "stop"));
  S.ui.loop.addEventListener("click", () => {
    send({ type: "scene", action: "loop", on: S.ui.loop.getAttribute("aria-pressed") !== "true" }, "loop");
  });
  S.ui.rec.addEventListener("click", () => {
    send({ type: "record", on: S.ui.rec.getAttribute("aria-pressed") !== "true" }, "record");
  });
  S.ui.del.addEventListener("click", () => {
    if (performance.now() < S.armedUntil) {
      S.armedUntil = 0;
      send({ type: "delete_recordings" }, "delete");
    } else {
      S.armedUntil = performance.now() + CONFIRM_MS;
      clearTimeout(S.armTimer);
      S.armTimer = setTimeout(() => { if (S.store) update(S.store, performance.now()); }, CONFIRM_MS + 50);
    }
    if (S.store) update(S.store, performance.now());
  });
  S.ui.grid.addEventListener("click", (ev) => {
    const card = ev.target.closest(".sc-card");
    if (card && !card.disabled) send({ type: "scene", action: "load", id: card.dataset.id }, `load:${card.dataset.id}`);
  });
}

function send(msg, what) {
  if (!S.ctx.send(msg)) return;
  S.pending = what;
  S.sentAt = performance.now();
  clearTimeout(S.pendingTimer);
  S.pendingTimer = setTimeout(() => {
    S.pending = null;
    S.el.querySelectorAll(".is-pending").forEach((n) => n.classList.remove("is-pending"));
  }, PENDING_MS);
  const target = what.startsWith("load:") ? S.ui.grid.querySelector(`[data-id="${CSS.escape(what.slice(5))}"]`)
    : { dataset: S.ui.dataset, camera: S.ui.camera, play: S.ui.play, stop: S.ui.stop, loop: S.ui.loop,
      record: S.ui.rec, delete: S.ui.del }[what];
  if (target) target.classList.add("is-pending");
}

function gigabytes(bytes) {
  const gb = bytes / 1e9;
  return `${gb < 10 && Math.round(gb * 10) % 10 ? gb.toFixed(1) : Math.round(gb)} GB`;
}

function minutes(s) {
  if (!Number.isFinite(s)) return "–:––";
  const t = Math.max(0, Math.round(s));
  return `${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}`;
}

// Where the scene is now: the last position the server sent, carried forward while it plays.
function position(store, now) {
  const p = store.player;
  if (!p) return 0;
  let t = p.position_s || 0;
  if (p.state === "playing" && typeof p.receivedAt === "number") {
    const rate = p.source === "replay" ? ((store.meta && store.meta.speed) || 1) : 1;
    t += ((now - p.receivedAt) / 1000) * rate;
  }
  return Number.isFinite(p.duration_s) ? Math.min(t, p.duration_s) : t;
}

function renderCards(library) {
  const items = (library && library.items) || [];
  const key = items.map((i) => `${i.id}|${i.title}|${i.duration_s}`).join(";");
  if (key === S.itemsKey) return;
  S.itemsKey = key;
  S.ui.grid.textContent = "";
  for (const item of items) {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "sc-card";
    card.dataset.id = item.id;
    card.setAttribute("role", "listitem");
    const thumb = document.createElement("div");
    thumb.className = "sc-card__thumb";
    const img = document.createElement("img");
    img.alt = "";
    img.loading = "lazy";
    img.decoding = "async";
    img.addEventListener("error", () => thumb.classList.add("is-missing"));
    img.src = S.ctx.asset(item.thumbnail);
    const badge = document.createElement("span");
    badge.className = "sc-card__badge";
    thumb.append(img, badge);
    const title = document.createElement("div");
    title.className = "sc-card__title";
    title.textContent = item.title || item.id;
    const meta = document.createElement("div");
    meta.className = "sc-card__meta";
    meta.textContent = [item.room, Number.isFinite(item.duration_s) ? minutes(item.duration_s) : null]
      .filter(Boolean).join("  ·  ");
    card.append(thumb, title, meta);
    S.ui.grid.appendChild(card);
  }
}

export function update(store, now) {
  if (!S.ui) return;
  S.store = store;
  const ui = S.ui;
  const library = store.library;
  const player = store.player;
  const online = !!store.connected;
  const replay = (player && player.source === "replay") || (library && library.kind === "sessions");

  if (S.pending && player && player.receivedAt > S.sentAt) S.pending = null;
  if ((S.pending === "record" || S.pending === "delete") && store.recording && store.recording !== S.recordingSeen) {
    S.pending = null;
  }
  S.recordingSeen = store.recording;
  if (!S.pending) S.el.querySelectorAll(".is-pending").forEach((n) => n.classList.remove("is-pending"));

  // heading and input switch
  ui.title.textContent = replay ? "Recorded sessions" : "Scenes";
  const n = library ? library.items.length : 0;
  ui.count.textContent = library ? `${n} ${replay ? (n === 1 ? "session" : "sessions") : (n === 1 ? "scene" : "scenes")}` : "";
  ui.inputs.hidden = !!replay;
  const input = player && player.source;
  const live = (player && player.live) || { available: false, reason: null, state: null };
  ui.dataset.classList.toggle("is-active", input === "dataset");
  ui.camera.classList.toggle("is-active", input === "camera");
  ui.dataset.disabled = !online || !player;
  ui.camera.disabled = !online || !live.available;
  // the camera runs only while it is the input: say so while it starts, and why it stopped when it failed
  ui.reason.textContent = replay ? ""
    : !live.available ? (live.reason || "")
    : live.state === "starting" ? "Camera starting…"
    : live.state === "failed" ? `Camera failed: ${live.reason || "unknown"}` : "";
  ui.reason.hidden = !!replay;

  // transport
  const loaded = !!(player && player.scene);
  const state = (player && player.state) || "stopped";
  const playing = state === "playing";
  ui.play.dataset.action = playing ? "pause" : "play";
  ui.play.innerHTML = playing ? ICONS.pause : ICONS.play;
  ui.play.setAttribute("aria-label", playing ? "Pause" : "Play");
  ui.play.disabled = !online || !loaded;
  ui.stop.disabled = !online || !loaded || state === "stopped";
  ui.loop.disabled = !online || !player;
  ui.loop.setAttribute("aria-pressed", String(!!(player && player.loop)));
  ui.loop.classList.toggle("is-on", !!(player && player.loop));
  ui.nowTitle.textContent = loaded ? (player.title || player.scene) : (replay ? "No session" : "No scene chosen");
  ui.nowState.textContent = loaded ? (input === "camera" && !replay ? "not shown (live camera)" : state) : "";
  ui.nowState.dataset.state = state;
  drawProgress(store, now);

  // Record: live only; on while the recorder says so; can be started only from the live camera, with enough space
  const rec = store.recording || {};
  const recOn = !!rec.recording;
  const space = rec.space || null;
  const full = !!space && Number.isFinite(space.free_bytes) && Number.isFinite(space.min_free_bytes)
    && space.free_bytes < space.min_free_bytes;
  ui.rec.hidden = !!replay;
  ui.rec.disabled = !online || (!recOn && (input !== "camera" || full));
  ui.rec.setAttribute("aria-pressed", String(recOn));
  ui.rec.classList.toggle("is-on", recOn);
  ui.recLabel.textContent = recOn ? "Stop recording" : "Record";
  ui.rec.title = recOn ? "" : full ? `less than ${gigabytes(space.min_free_bytes)} free: delete recordings to record`
    : input !== "camera" ? "switch to the live camera to record" : "";

  // the recordings on the disk, the free space, why the last recording stopped, and their delete button
  ui.records.hidden = !!replay || !space;
  if (space) {
    const n = space.recordings || 0;
    ui.space.textContent = `${n} ${n === 1 ? "recording" : "recordings"} · ${gigabytes(space.used_bytes || 0)}`
      + `  ·  ${gigabytes(space.free_bytes || 0)} free`;
    ui.why.textContent = full ? `Less than ${gigabytes(space.min_free_bytes)} free: delete recordings to record`
      : rec.stopped && !recOn ? `Recording stopped: ${rec.stopped}` : "";
    const armed = now < S.armedUntil;
    ui.del.disabled = !online || n === 0 || (recOn && n === 1);
    ui.del.classList.toggle("is-armed", armed && !ui.del.disabled);
    ui.del.textContent = armed && !ui.del.disabled
      ? `Tap again to delete ${n === 1 ? "it" : `all ${n}`}` : "Delete recordings";
  }

  // cards
  renderCards(library);
  for (const card of ui.grid.children) {
    const current = loaded && card.dataset.id === player.scene && input !== "camera";
    card.classList.toggle("is-current", current);
    card.classList.toggle("is-playing", current && playing);
    card.querySelector(".sc-card__badge").textContent = current ? (playing ? "playing" : state) : "";
    card.disabled = !online;
  }
  ui.empty.hidden = n > 0;
  ui.empty.textContent = !library ? "Waiting for the robot's library"
    : (replay ? "No recorded sessions here" : "No recorded scenes on this robot (install the demo data)");

  // a refused command
  const notice = store.notice;
  const showNotice = notice && now - notice.receivedAt < NOTICE_MS;
  ui.notice.hidden = !showNotice;
  if (showNotice) ui.notice.textContent = notice.message;
}

function drawProgress(store, now) {
  const p = store.player;
  const t = position(store, now);
  const d = p && Number.isFinite(p.duration_s) ? p.duration_s : null;
  S.ui.bar.style.transform = `scaleX(${d ? Math.min(1, t / d) : 0})`;
  S.ui.time.textContent = p && p.scene ? `${minutes(t)} / ${minutes(d)}` : "";
}

export function animate(store, now) {
  if (!S.ui) return null;
  let next = null;
  if (!S.ui.notice.hidden) {          // until the notice has been read
    update(store, now);
    if (!S.ui.notice.hidden) next = 250;
  }
  if (store.player && store.player.state === "playing") {
    drawProgress(store, now);
    next = 250;
  }
  return next;
}
