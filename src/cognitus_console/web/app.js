// COGNITUS Console front end: WebSocket client, store, layout/view switching and the redraw scheduler.
// Messages: cognitus_console/state.py.  Modules never import this file.

const PANELS = ["header", "place", "latency", "camera", "depth", "radar", "graph", "subtitles", "titlecard"];
const OWN = { face: "face", controls: "controls", start: "start", scenes: "scenes", system: "system",
  onboarding: "onboarding" };                                                           // module file -> container id
const FACE_MIN_MS = 1000 / 24;     // face animation cap
const PANEL_MIN_MS = 100;          // panel animation cap (10 fps)
const BACKOFF_S = [1, 2, 5];
const SPEECH_TAIL = 0.6;

const params = new URLSearchParams(location.search);
const LAYOUT = params.get("layout") === "video" ? "video" : "robot";
const STAGE = LAYOUT === "video" ? [1920, 1080] : [1024, 600];
const SLICES = ["meta", "activated", "frame", "state", "speech", "question", "search", "view", "connected",
  "library", "player", "notice", "reply", "platform", "onboarding", "recording", "conversation", "camera", "llm",
  "motion"];
const VIEWS = ["face", "panels", "scenes", "system"];
// An explicit ?view= sets this client's view and keeps it across hello (so a LAN viewer or a capture can choose);
// a toggle (`view` message) still applies.  Without it the client follows the robot screen's view from hello.
const VIEW_PINNED = params.has("view");
const IDLE_STATE = Object.freeze({ type: "state", state: "idle", detail: "observing", refs: [], tone: null });

// ------------------------------------------------------------------ store
const clock = { t: 0, at: 0 };      // last session time received and its arrival (performance.now ms)

const store = {
  meta: null,
  activated: false,
  frame: null,
  state: IDLE_STATE,
  speech: null,
  question: null,
  search: null,
  view: VIEWS.includes(params.get("view")) ? params.get("view") : "face",
  layout: LAYOUT,
  connected: false,
  library: null,     // the selector's library (survives an epoch: it is not part of the session)
  player: null,      // the selector's player status, with receivedAt (performance.now ms)
  notice: null,      // the last refused command {message, receivedAt}
  reply: null,       // the server's last answer to this client's command {command, error, receivedAt} (error null: done)
  platform: null,    // the hardware discovery report (platform message; survives an epoch)
  onboarding: null,  // the onboarding question card (onboarding message; survives an epoch)
  recording: null,   // the recorder's state (recording message; survives an epoch)
  conversation: null, // whether a person is talking to the robot, and its wake phrase (survives an epoch)
  camera: null,      // the camera mount and checks (camera message; survives an epoch)
  llm: null,         // the language model's mode and state, never its key (llm message; survives an epoch)
  motion: null,      // whether the base moves now (motion message, live with stage 3; survives an epoch)
  version: Object.fromEntries(SLICES.map((s) => [s, 0])),
  clockT(now) {
    const m = this.meta;
    if (!m || (m.mode === "replay" && !this.activated)) return clock.t;
    return clock.t + ((now - clock.at) / 1000) * (typeof m.speed === "number" ? m.speed : 1);   // 0 = paused
  },
};

let epoch = null;
// The first hello on a (re)connected socket replaces the whole store: the server sends its snapshot right after it,
// and a restarted server starts again at epoch 0 with a new clock, so stale events must not survive the reconnect.
let freshSocket = true;

function bump(slice) { store.version[slice] += 1; }

function set(slice, value) {
  store[slice] = value;
  bump(slice);
}

// Session time follows the newest message.  Older messages (the snapshot a late client receives) do not pull the
// clock back; a small backward step corrects drift.  hello and activated always re-anchor.
function anchorClock(t, force = false) {
  if (typeof t !== "number" || !Number.isFinite(t)) return;
  const now = performance.now();
  if (!force && t < store.clockT(now) - 0.25) return;
  clock.t = t;
  clock.at = now;
}

function clearStore() {
  set("frame", null);
  set("state", IDLE_STATE);
  set("speech", null);
  set("question", null);
  set("search", null);
}

// Session time at which an active event leaves the store.
function expiry(slice) {
  const e = store[slice];
  if (!e) return Infinity;
  if (slice === "speech") return e.t + (e.duration || 0) + SPEECH_TAIL;
  if (slice === "question") return e.t + Math.max(e.duration || 0, 2.5) + SPEECH_TAIL;
  if (slice === "search") return typeof e.until === "number" ? e.until : e.t + 4;
  return Infinity;
}

function onMessage(msg) {
  if (!msg || typeof msg.type !== "string") return;
  switch (msg.type) {
    case "hello":
      if (freshSocket || epoch !== msg.epoch) {
        if (freshSocket) {               // a (re)connected server re-sends what outlives an epoch in its snapshot
          set("platform", null);
          set("onboarding", null);
          set("recording", null);
          set("conversation", null);
          set("camera", null);
          set("llm", null);
          set("motion", null);
        }
        freshSocket = false;
        epoch = msg.epoch;
        clearStore();
      }
      set("meta", msg);
      anchorClock(msg.t, true);
      if (store.activated !== !!msg.activated) set("activated", !!msg.activated);
      if (!VIEW_PINNED && msg.view && msg.view !== store.view) setView(msg.view);
      break;
    case "frame":
      anchorClock(msg.t);
      set("frame", msg);
      break;
    case "state":
      anchorClock(msg.t);
      set("state", msg);
      break;
    case "speech":
      anchorClock(msg.t);
      set("speech", msg);
      break;
    case "question":
      anchorClock(msg.t);
      set("question", msg);
      break;
    case "search":
      anchorClock(msg.t);
      set("search", msg);
      break;
    case "view":
      setView(msg.view);
      break;
    case "activated":
      anchorClock(msg.t, true);
      if (!store.activated) set("activated", true);
      break;
    case "deactivated":
      anchorClock(msg.t, true);
      if (store.activated) set("activated", false);
      break;
    case "library":
      set("library", msg);
      break;
    case "player":
      set("player", Object.assign(msg, { receivedAt: performance.now() }));
      break;
    case "platform":
      set("platform", msg);
      break;
    case "onboarding":
      set("onboarding", msg);
      break;
    case "recording":
      set("recording", msg);
      break;
    case "conversation":
      set("conversation", msg);
      break;
    case "camera":
      set("camera", msg);
      break;
    case "llm":
      set("llm", msg);
      break;
    case "motion":
      set("motion", msg);
      break;
    case "error":
      console.warn("console server:", msg.message);
      set("notice", { message: msg.message, receivedAt: performance.now() });
      if (msg.command) set("reply", { command: msg.command, error: msg.message, receivedAt: performance.now() });
      break;
    case "done":
      set("reply", { command: msg.command, error: null, receivedAt: performance.now() });
      break;
    default:
      return;
  }
  schedule();
}

// ------------------------------------------------------------------ layout and view
function applyBody() {
  const b = document.body.dataset;
  b.layout = LAYOUT;
  b.view = store.view;
  b.activated = String(store.activated);
  b.connected = String(store.connected);
  b.onboarding = String(onboardingShown());
  b.stop = String(!!(store.meta && store.meta.capabilities && store.meta.capabilities.stop));   // the band holds STOP
}

// The question card is up while the robot waits for an onboarding answer (robot layout only).
function onboardingShown() {
  const o = store.onboarding;
  return LAYOUT === "robot" && !!store.activated && !!o && o.phase === "onboarding" && !!o.question;
}

function setView(view) {
  if (LAYOUT === "video" || !VIEWS.includes(view)) return;
  if (store.view !== view) set("view", view);
}

function fitStage() {
  const stage = document.getElementById("stage");
  const scale = Math.min(window.innerWidth / STAGE[0], window.innerHeight / STAGE[1]) || 1;
  const s = Math.abs(scale - 1) < 0.002 ? 1 : scale;
  stage.style.setProperty("--scale", String(s));
  stage.style.setProperty("--offset-x", `${Math.max(0, (window.innerWidth - STAGE[0] * s) / 2)}px`);
  stage.style.setProperty("--offset-y", `${Math.max(0, (window.innerHeight - STAGE[1] * s) / 2)}px`);
}

// ------------------------------------------------------------------ modules and scheduler
const modules = [];        // {name, mod, el, seen: {slice: version}, visible, forced, due, minMs}
let visibilityKey = "";
let watchSent = "";        // the pictures this client last told the server it shows (sent again on reconnect)
let rafPending = false;
let timer = null;

function visibleNow(entry) {
  if (entry.name === "start") return LAYOUT === "robot";    // the start screen fades itself out
  const cs = getComputedStyle(entry.el);
  return cs.display !== "none" && cs.visibility !== "hidden";
}

function refreshVisibility() {
  const key = `${store.view}|${store.activated}|${onboardingShown()}`;
  if (key === visibilityKey) return;
  visibilityKey = key;
  for (const m of modules) {
    const v = visibleNow(m);
    if (v && !m.visible) m.forced = true;     // shown again: one update
    if (!v && m.visible && typeof m.mod.hidden === "function") {
      try {
        m.mod.hidden();                       // hidden: a module lets go of what it holds open (the camera stream)
      } catch (err) {
        console.error(`${m.name}.hidden`, err);
      }
    }
    m.visible = v;
  }
}

// The server takes camera pictures only while some browser shows them: say which this one shows (a camera view on
// the live stream needs no picture per graph).
function reportWatch() {
  if (!store.connected) return;
  const shown = (name) => modules.some((m) => m.name === name && m.visible);
  const streamed = !!(store.meta && store.meta.capabilities && store.meta.capabilities.stream);
  const rgb = shown("camera") && !streamed;
  const depth = shown("depth");
  const key = `${rgb}|${depth}`;
  if (key !== watchSent && send({ type: "watch", rgb, depth })) watchSent = key;
}

function schedule() {
  if (rafPending) return;
  rafPending = true;
  requestAnimationFrame(pass);
}

function changed(m) {
  for (const d of m.deps) if (m.seen[d] !== store.version[d]) return true;
  return false;
}

function pass(now) {
  rafPending = false;
  if (timer !== null) {
    clearTimeout(timer);
    timer = null;
  }
  // events whose time is over leave the store
  const t = store.clockT(now);
  for (const slice of ["speech", "question", "search"]) {
    if (store[slice] && t >= expiry(slice)) set(slice, null);
  }
  applyBody();
  refreshVisibility();
  reportWatch();

  let next = Infinity;
  for (const m of modules) {
    if (!m.visible) continue;
    if (m.forced || changed(m)) {
      m.forced = false;
      for (const d of m.deps) m.seen[d] = store.version[d];
      try {
        m.mod.update(store, now);
      } catch (err) {
        console.error(`${m.name}.update`, err);
      }
      m.due = now;                   // a data change re-plans the module's animation
    }
    if (typeof m.mod.animate !== "function" || m.due === null) continue;
    if (now >= m.due - 1) {
      let ms = null;
      try {
        ms = m.mod.animate(store, now);
      } catch (err) {
        console.error(`${m.name}.animate`, err);
      }
      m.due = ms === null || ms === undefined || !Number.isFinite(ms) ? null : now + Math.max(m.minMs, ms);
    }
    if (m.due !== null) next = Math.min(next, m.due - now);
  }
  // the next expiry of an active event (a one-shot timer, only while something is shown)
  const speed = (store.meta && store.meta.speed) || 1;
  for (const slice of ["speech", "question", "search"]) {
    const e = expiry(slice);
    if (e !== Infinity && (store.meta && (store.meta.mode !== "replay" || store.activated))) {
      next = Math.min(next, Math.max(PANEL_MIN_MS, ((e - t) / speed) * 1000));
    }
  }
  if (next !== Infinity) timer = setTimeout(schedule, Math.max(0, next));
}

function forceAll() {
  for (const m of modules) m.forced = true;
  schedule();
}

// ------------------------------------------------------------------ WebSocket
let socket = null;
let attempt = 0;

function send(msg) {
  if (socket && socket.readyState === WebSocket.OPEN) {
    socket.send(JSON.stringify(msg));
    return true;
  }
  return false;
}

function connect() {
  const url = `${location.protocol === "https:" ? "wss:" : "ws:"}//${location.host}/ws`;
  socket = new WebSocket(url);
  socket.onopen = () => {
    attempt = 0;
    freshSocket = true;
    watchSent = "";
    set("connected", true);
    schedule();
  };
  socket.onmessage = (ev) => {
    let msg;
    try {
      msg = JSON.parse(ev.data);
    } catch (err) {
      console.warn("bad message", err);
      return;
    }
    onMessage(msg);
  };
  socket.onclose = () => {
    if (store.connected) set("connected", false);
    schedule();
    const delay = BACKOFF_S[Math.min(attempt, BACKOFF_S.length - 1)];
    attempt += 1;
    setTimeout(connect, delay * 1000);
  };
  socket.onerror = () => { /* onclose follows and reconnects */ };
}

// ------------------------------------------------------------------ start
async function loadFonts() {
  if (!document.fonts || !document.fonts.load) return;
  const faces = ["400 16px Inter", "500 16px Inter", "600 16px Inter", "700 16px Inter",
    "400 16px 'JetBrains Mono'", "500 16px 'JetBrains Mono'"];
  const timeout = new Promise((resolve) => setTimeout(resolve, 3000));
  await Promise.race([Promise.all(faces.map((f) => document.fonts.load(f).catch(() => null))), timeout]);
}

async function main() {
  applyBody();
  fitStage();
  const ctx = {
    layout: LAYOUT,
    send,
    asset: (path) => (path ? new URL(path, location.origin).href : path),
  };
  const specs = PANELS.map((n) => ({ name: n, file: `./panels/${n}.js`, id: n, minMs: PANEL_MIN_MS }))
    .concat(Object.keys(OWN).map((n) => ({ name: n, file: `./${n}.js`, id: OWN[n],
      minMs: n === "face" ? FACE_MIN_MS : PANEL_MIN_MS })));
  await loadFonts();
  const loaded = await Promise.allSettled(specs.map((s) => import(s.file)));
  loaded.forEach((res, i) => {
    const s = specs[i];
    if (res.status !== "fulfilled") {
      console.error(`module ${s.file} failed to load`, res.reason);
      return;
    }
    const el = document.getElementById(s.id);
    const mod = res.value;
    try {
      mod.mount(el, ctx);
    } catch (err) {
      console.error(`${s.name}.mount`, err);
      return;
    }
    modules.push({ name: s.name, mod, el, deps: Array.isArray(mod.deps) ? mod.deps : [], seen: {},
      visible: false, forced: true, due: null, minMs: s.minMs });
  });
  visibilityKey = "";
  window.addEventListener("resize", () => {
    fitStage();
    forceAll();
  });
  connect();
  schedule();
}

main();
