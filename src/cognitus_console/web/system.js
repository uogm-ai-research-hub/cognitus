// COGNITUS Console: the System view of the robot screen (view "system").
//
// The hardware discovery report (store.platform.report, schema cognitus.platform/1 of cognitus_platform) as the robot
// found itself: what it can do (the capability lines), the sensor profile it chose and why, the compute module, the
// cameras, sound, screen, lidar and drive base, and the findings that need attention (AMBER).  Every field is
// optional: what the report does not carry is shown as "—".  Text only through textContent.  The Desktop button
// (when meta.capabilities.desktop: the robot's kiosk is installed) sends {"type": "screen", "target": "desktop"}: the
// desktop opens in place of the kiosk, and its COGNITUS Console launcher comes back.  Forget everything (live only;
// a second tap within 4 s confirms) sends {"type": "forget"}: the robot deletes every memory it keeps of what it saw,
// heard and said.  The Camera mount tile (store.camera: perception's mount, the registration's checks) shows how
// the camera sits (measured from the floor, set by hand, or still assumed) and the camera checks; live, "Measure from
// the floor" sends {"type": "mount", "action": "measure"} and the steppers set a mount by hand (no keyboard on the
// robot's screen): {"type": "mount", "action": "set", "pitch_deg", "roll_deg", "height_m"}.  The Language model
// tile (store.llm; live only) shows whether the robot thinks on board (Ollama) or in the cloud (Google Gemini), the
// model answering and whether it is ready; the two chips send {"type": "llm", "mode": "local" | "cloud"}.  The cloud
// needs a Google API key: a browser on the network gives it ({"type": "llm", "mode": "cloud", "api_key"}; the key is
// never shown again), while the robot's own screen (opened on localhost), which has no keyboard, says where to give
// it.  A refusal of a command given here (the server's `error` naming it) shows in the notice line under the head;
// Forget everything says "Forgotten", and the key field empties, only once the robot confirmed (`done`).  The
// report's tiles are built when the report changes, the mount tile when the camera's state does, and the Language
// model tile once; a redraw never takes a tile that stays out of the page, so a key being typed keeps its focus.
// Robot layout only.

export const deps = ["platform", "meta", "connected", "camera", "llm", "reply"];

const DASH = "—";
const CAPABILITY_NAMES = { compute: "Compute", eyes: "Eyes", voice: "Voice", screen: "Screen", lidar: "Lidar",
  wheels: "Wheels" };
const PROFILE_SOURCES = { discovered: "found on this robot", override: "set by the stored override" };

const CONFIRM_MS = 4000;      // Forget everything waits this long for its confirming second tap
const DONE_MS = 3000;         // and then says it is done this long
const NOTICE_MS = 4500;       // a refused command stays readable this long (as in the Scenes view)
const REPLY_MS = 5000;        // a command the server has not answered by then is given up
const COMMANDS = ["forget", "llm", "mount", "screen"];     // the commands given from this view

const STEPS = { pitch_deg: 0.5, roll_deg: 0.5, height_m: 0.01 };   // one tap of a mount stepper

const S = { el: null, ctx: null, ui: null, armedUntil: 0, doneUntil: 0, forgetSentAt: 0, notice: null, timer: null,
  store: null, manual: null, manualFor: null, llm: null, replySeen: null, mountReply: null, report: null, tiles: null,
  mountTile: null, mountKey: [] };

// the robot's own screen opens the Console on this machine (the kiosk); a browser on the network by the robot's address
const ON_ROBOT_SCREEN = ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname);

// ------------------------------------------------------------------ DOM helpers
function h(tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text !== undefined && text !== null) el.textContent = String(text);
  return el;
}

// Puts `nodes` into `parent` in this order without taking out a node that stays (a focused field keeps its focus).
function place(parent, nodes) {
  const keep = new Set(nodes);
  for (const child of [...parent.children]) if (!keep.has(child)) child.remove();
  nodes.forEach((node, i) => {
    const at = parent.children[i];
    if (at !== node) parent.insertBefore(node, at || null);
  });
}

function present(v) {
  return v !== undefined && v !== null && v !== "" && !(Array.isArray(v) && v.length === 0);
}

function show(v, fallback = DASH) {
  return present(v) ? String(v) : fallback;
}

function size(pair) {
  return Array.isArray(pair) && pair.length === 2 ? `${pair[0]}×${pair[1]}` : null;
}

function range(pair, unit = "m") {
  return Array.isArray(pair) && pair.length === 2 ? `${pair[0]}–${pair[1]} ${unit}` : null;
}

// A tile: title, then rows of [label, value, tone] (tone "amber" | "cyan" | "muted" | undefined).
function tile(title, rows, extraClass = "") {
  const el = h("div", `sy-tile ${extraClass}`.trim());
  el.appendChild(h("div", "sy-tile__title", title));
  const list = h("dl", "sy-rows");
  for (const [label, value, tone] of rows) {
    const row = h("div", "sy-row");
    row.appendChild(h("dt", "sy-row__label", label));
    const dd = h("dd", `sy-row__value${tone ? ` is-${tone}` : ""}`, show(value));
    if (!present(value)) dd.classList.add("is-missing");
    row.appendChild(dd);
    list.appendChild(row);
  }
  el.appendChild(list);
  return el;
}

// ------------------------------------------------------------------ sections
function computeTile(c) {
  c = c || {};
  const j = c.jetson || {};
  const sw = c.software || {};
  const gpu = (c.accelerators || []).find((a) => a && a.kind === "gpu");
  const others = (c.accelerators || []).filter((a) => a && a.kind !== "gpu").map((a) => a.name || a.kind);
  const cpu = present(c.cpu) || present(c.cpu_cores)
    ? [c.cpu, present(c.cpu_cores) ? `${c.cpu_cores} cores` : null].filter(present).join(" · ") : null;
  return tile("Compute", [
    ["module", j.module || c.model],
    ["cpu", cpu],
    ["memory", present(c.memory_gib) ? `${c.memory_gib} GiB` : null],
    ["gpu", gpu ? [gpu.name, present(gpu.cuda_cores) ? `${gpu.cuda_cores} CUDA cores` : null].filter(present)
      .join(" · ") : null],
    ...(others.length ? [["also", others.join(", ")]] : []),
    ["jetpack", present(j.jetpack) ? `${j.jetpack}${present(j.l4t) ? ` (L4T ${j.l4t})` : ""}` : null],
    ["power mode", j.power_mode],
    ["software", [sw.os, present(sw.cuda) ? `CUDA ${sw.cuda}` : null, present(sw.tensorrt) ? `TensorRT ${sw.tensorrt}`
      : null].filter(present).join(" · ")],
  ], "sy-tile--wide");
}

function profileTile(p) {
  p = p || {};
  const name = p.name;
  return tile("Sensor profile", [
    ["profile", name || "none (recorded scenes only)", name ? "cyan" : "amber"],
    ["chosen", PROFILE_SOURCES[p.source] || p.source],
    ["why", p.reason],
    ["depth trusted", range(p.depth_range_m)],
  ]);
}

function cameraRows(cameras) {
  if (!Array.isArray(cameras) || !cameras.length) return [["camera", null]];
  const rows = [];
  for (const cam of cameras) {
    const what = [cam.unit || cam.model || cam.name, present(cam.usb_id) ? `USB ${cam.usb_id}` : null]
      .filter(present).join(" · ");
    rows.push([cam.role || "camera", what]);
    const i = cam.intrinsics;
    if (i && present(i.width)) {
      rows.push(["", `${i.width}×${i.height}${present(i.fx) ? ` · f ${Number(i.fx).toFixed(1)} px` : ""}`, "muted"]);
    }
    if (cam.registration) rows.push(["", cam.registration, "muted"]);
  }
  return rows;
}

function audioRows(a) {
  a = a || {};
  const names = (list) => (Array.isArray(list) ? list.map((d) => d && d.name).filter(present).join(", ") : null);
  return [["microphone", names(a.microphones) || "none found", names(a.microphones) ? undefined : "amber"],
    ["speaker", names(a.speakers) || "none found", names(a.speakers) ? undefined : "amber"]];
}

function screenRows(displays) {
  if (!Array.isArray(displays) || !displays.length) return [["screen", "none found", "muted"]];
  const rows = [];
  for (const d of displays) {
    const now = size(d.resolution);
    const native = size(d.native);
    const off = now && native && now !== native;
    rows.push([d.output || "screen", now ? `${now}${off ? ` (panel ${native})` : ""}` : native, off ? "amber" : undefined]);
    rows.push(["touch", d.touch || "no", d.touch ? undefined : "muted"]);
  }
  return rows;
}

function lidarRows(lidars) {
  if (!Array.isArray(lidars) || !lidars.length) return [["lidar", "none found", "muted"]];
  const rows = [];
  for (const l of lidars) {
    rows.push(["lidar", l.name], ["port", l.port || l.device],
      ["range", [range(l.range_m), present(l.scan_hz) ? `${l.scan_hz} Hz` : null].filter(present).join(" · ")]);
  }
  return rows;
}

function baseRows(report) {
  const b = report.drive_base;
  if (!b) return [["drive base", "none found", "muted"]];
  const rows = [["base", b.name], ["port", b.port || b.driver]];
  rows.push(["wheels", b.driver_running ? "driver running · no motion is commanded" :
    "driver not started · wheels kept still", "cyan"]);
  if (report.imu) rows.push(["imu", `${report.imu.name || "IMU"}${report.imu.driver_running ? "" : " · not read"}`, "muted"]);
  if (report.battery) {
    const level = present(report.battery.level) ? `${report.battery.level}` : "level not read";
    rows.push(["battery", `${report.battery.name || "battery"} · ${level}`, "muted"]);
  }
  return rows;
}

// ------------------------------------------------------------------ the camera mount
function degrees(v, positive, negative) {
  if (typeof v !== "number") return null;
  const side = Math.abs(v) < 0.05 ? "" : ` ${v > 0 ? positive : negative}`;
  return `${Math.abs(v).toFixed(1)}°${side}`;
}

function mountRows(m, c) {
  const rows = [];
  if (!m || m.state === "none") {
    rows.push(["mount", "the camera is not the input", "muted"]);
  } else {
    const state = m.state === "measuring"
      ? [`measuring from the floor… ${(m.progress || [0])[0]}/${(m.progress || [0, 0])[1]} (keep me still)`, "cyan"]
      : m.state === "contradicted" ? ["the floor disagrees: measure again (no driving forward meanwhile)", "amber"]
      : m.source === "floor" ? ["measured from the floor", "cyan"]
        : m.source === "manual" ? ["set by hand", undefined] : ["assumed level, not measured yet", "amber"];
    rows.push(["mount", ...state]);
    rows.push(["pitch", degrees(m.pitch_deg, "down", "up")]);
    rows.push(["roll", degrees(m.roll_deg, "right side up", "left side up")]);
    if (typeof m.base_tilt_deg === "number" && m.base_tilt_deg >= 0.2) {   // the IMU: the base leans, not the camera
      rows.push(["base tilt", `${m.base_tilt_deg.toFixed(1)}° from where it was measured (followed)`, "muted"]);
    }
    rows.push(["height", typeof m.height_m === "number" ? `${(m.height_m * 100).toFixed(1)} cm above the floor`
      : null]);
    if (Array.isArray(m.noise) && m.noise.length === 2) {
      const [a, b] = m.noise;
      rows.push(["depth noise", `${((a + b) * 1000).toFixed(0)} mm at 1 m · ${((a + 9 * b) * 1000).toFixed(0)} mm at 3 m`,
        "muted"]);
    }
    if (m.measured_at > 0) {
      rows.push(["since", new Date(m.measured_at * 1000).toLocaleString([], { dateStyle: "short",
        timeStyle: "short" }), "muted"]);
    }
    if (m.warning) rows.push(["warning", m.warning, "amber"]);
  }
  if (c) {
    for (const e of c.errors || []) rows.push(["calibration", e, "amber"]);
    for (const w of [...(c.calibration_warnings || []), ...(c.warnings || [])]) rows.push(["check", w, "amber"]);
    const shifts = Object.values(c.alignment_px || {}).filter((v) => Array.isArray(v));
    if (shifts.length) {
      const worst = Math.max(...shifts.map(([dx, dy]) => Math.max(Math.abs(dx), Math.abs(dy))));
      rows.push(["colour/depth", worst < 3 ? `aligned (${shifts.length} of 4 quadrants checked)`
        : `${worst} px apart`, worst < 3 ? "cyan" : "amber"]);
    }
    if (c.time_offset_ms) rows.push(["pair timing", `${c.time_offset_ms.p95} ms apart (p95)`, "muted"]);
  }
  return rows;
}

function stepper(key, label, unit, digits) {
  const box = h("div", "sy-step");
  box.appendChild(h("span", "sy-step__label", label));
  const minus = h("button", "sy-step__btn", "−");
  const value = h("span", "sy-step__value mono", `${S.manual[key].toFixed(digits)} ${unit}`);
  const plus = h("button", "sy-step__btn", "+");
  for (const [btn, sign] of [[minus, -1], [plus, 1]]) {
    btn.type = "button";
    btn.addEventListener("click", () => {
      S.manual[key] = Math.round((S.manual[key] + sign * STEPS[key]) * 1000) / 1000;
      value.textContent = `${S.manual[key].toFixed(digits)} ${unit}`;
    });
  }
  box.append(minus, value, plus);
  return box;
}

function cameraMountTile(camera, live) {
  const m = camera && camera.mount;
  const el = tile("Camera mount", mountRows(m, camera && camera.check), "sy-tile--wide");
  if (!live || !m || m.state === "none") return el;
  const key = `${m.source}|${m.measured_at}`;
  if (!S.manual || S.manualFor !== key) {          // the steppers start from the mount in use, on the base
    const on = m.measured || m;
    S.manual = { pitch_deg: on.pitch_deg || 0, roll_deg: on.roll_deg || 0, height_m: m.height_m || 0.2 };
    S.manualFor = key;
  }
  const controls = h("div", "sy-mount");
  const measure = h("button", "sy-mount__btn", m.state === "measuring" ? "Measuring…" : "Measure from the floor");
  measure.type = "button";
  measure.disabled = m.state === "measuring" || !(S.store && S.store.connected);
  measure.addEventListener("click", () => {
    if (S.ctx.send({ type: "mount", action: "measure" })) measure.disabled = true;
  });
  const use = h("button", "sy-mount__btn", "Use these values");
  use.type = "button";
  use.disabled = !(S.store && S.store.connected);
  use.addEventListener("click", () => S.ctx.send({ type: "mount", action: "set", ...S.manual }));
  controls.append(measure, stepper("pitch_deg", "pitch", "°", 1), stepper("roll_deg", "roll", "°", 1),
    stepper("height_m", "height", "m", 2), use);
  el.appendChild(controls);
  return el;
}

// ------------------------------------------------------------------ language model
function llmTile() {
  const el = h("div", "sy-tile sy-tile--wide sy-llm");
  el.appendChild(h("div", "sy-tile__title", "Language model"));
  const status = h("div", "sy-row");
  const label = h("span", "sy-row__label", "now");
  const value = h("span", "sy-row__value");
  status.append(label, value);
  const chips = h("div", "sy-llm__modes");
  const local = h("button", "sy-llm__mode", "On the robot");
  const cloud = h("button", "sy-llm__mode", "Cloud (Gemini)");
  for (const [btn, mode] of [[local, "local"], [cloud, "cloud"]]) {
    btn.type = "button";
    btn.addEventListener("click", () => S.ctx.send({ type: "llm", mode }));
  }
  chips.append(local, cloud);
  const keyRow = h("div", "sy-llm__key");
  const hint = h("div", "sy-llm__hint");
  const input = h("input", "sy-llm__input");
  input.type = "password";
  input.autocomplete = "off";
  input.spellcheck = false;
  input.placeholder = "Google API key";
  const save = h("button", "sy-llm__save", "Save key and use the cloud");
  save.type = "button";
  save.addEventListener("click", () => {
    const key = input.value.trim();
    if (key && S.ctx.send({ type: "llm", mode: "cloud", api_key: key })) S.llm.keySent = true;  // emptied once kept
  });
  if (ON_ROBOT_SCREEN) keyRow.append(hint);
  else keyRow.append(input, save, hint);
  el.append(status, chips, keyRow);
  return { el, value, local, cloud, input, save, hint, keySent: false };
}

function showLlm(store) {
  if (!S.llm) S.llm = llmTile();
  const ui = S.llm;
  const m = store.llm;
  const connected = !!store.connected;
  const mode = m ? m.mode : null;
  ui.local.classList.toggle("is-on", mode === "local");
  ui.cloud.classList.toggle("is-on", mode === "cloud");
  ui.local.disabled = !connected || mode === "local";
  ui.cloud.disabled = !connected || mode === "cloud" || !(m && m.key_set);
  if (!m) {
    ui.value.textContent = DASH;
  } else {
    const where = m.mode === "cloud" ? "in the cloud (Google Gemini)" : "on the robot";
    const model = m.model ? ` · ${m.model}` : "";
    ui.value.textContent = m.error ? `${where}${model} · ${m.error}` : `${where}${model} · ${m.ready ? "ready" : "starting"}`;
    ui.value.classList.toggle("is-amber", !!m.error);
  }
  ui.save.disabled = !connected;
  const address = `http://${location.hostname === "localhost" ? "<robot address>" : location.host}`;
  ui.hint.textContent = ON_ROBOT_SCREEN
    ? (m && m.key_set ? "A Google API key is kept on the robot." : `To use the cloud, give a Google API key from a browser on the network (the robot's address, port ${location.port || 8080}).`)
    : (m && m.key_set ? "A key is kept on the robot; a new one replaces it." : `The key is kept only on the robot (${address}).`);
  return ui.el;
}

// ------------------------------------------------------------------ module API
export function mount(el, ctx) {
  S.el = el;
  S.ctx = ctx;
  if (ctx.layout !== "robot") return;
  el.innerHTML = `
    <div class="sy">
      <div class="sy-head">
        <span class="panel-title">System</span>
        <span class="sy-robot"></span>
        <span class="sy-chip"></span>
        <span class="sy-time mono"></span>
        <button class="sy-forget" type="button" hidden>Forget everything</button>
        <button class="sy-desktop" type="button" hidden aria-label="Open the desktop">Desktop</button>
      </div>
      <div class="sy-notice" role="status" hidden></div>
      <div class="sy-body"></div>
    </div>`;
  S.ui = { robot: el.querySelector(".sy-robot"), chip: el.querySelector(".sy-chip"),
    time: el.querySelector(".sy-time"), body: el.querySelector(".sy-body"), desktop: el.querySelector(".sy-desktop"),
    forget: el.querySelector(".sy-forget"), notice: el.querySelector(".sy-notice") };
  S.ui.forget.addEventListener("click", () => {
    const now = performance.now();
    if (now < S.armedUntil) {
      S.armedUntil = 0;
      if (S.ctx.send({ type: "forget" })) S.forgetSentAt = now;     // "Forgotten" when the robot confirms
    } else {
      S.armedUntil = now + CONFIRM_MS;
    }
    rearm();
  });
  S.ui.desktop.addEventListener("click", () => {
    if (!S.ctx.send({ type: "screen", target: "desktop" })) return;
    S.ui.desktop.disabled = true;
    S.ui.desktop.textContent = "Opening the desktop…";
  });
}

// The server's answer to a command given here: a refusal shows in the notice line; Forget says it is done and the
// key field empties only once the robot confirmed.
function takeReply(store) {
  const r = store.reply;
  if (!r || r.receivedAt === S.replySeen || !COMMANDS.includes(r.command)) return;
  S.replySeen = r.receivedAt;
  const now = performance.now();
  if (r.error && now - r.receivedAt < NOTICE_MS) S.notice = { message: r.error, until: r.receivedAt + NOTICE_MS };
  if (r.command === "forget") {
    S.forgetSentAt = 0;
    if (!r.error) S.doneUntil = now + DONE_MS;
  }
  if (r.command === "llm" && S.llm) {
    if (!r.error && S.llm.keySent) S.llm.input.value = "";
    S.llm.keySent = false;
  }
  if (r.command === "mount") S.mountReply = r.receivedAt;    // the mount tile gives its buttons back
  if (r.command === "screen") {          // answered: a browser on the network stays, and gets the button back
    S.ui.desktop.disabled = false;
    S.ui.desktop.textContent = "Desktop";
  }
}

// Shows the timed states (Forget's confirmation, waiting and done, the notice) and wakes at the next change.
function rearm() {
  clearTimeout(S.timer);
  const now = performance.now();
  if (S.forgetSentAt && now - S.forgetSentAt >= REPLY_MS) {
    S.forgetSentAt = 0;
    S.notice = { message: "the robot did not answer: nothing is known to be forgotten", until: now + NOTICE_MS };
  }
  const times = [S.armedUntil, S.doneUntil, S.notice ? S.notice.until : 0, S.forgetSentAt ? S.forgetSentAt + REPLY_MS
    : 0].filter((t) => t > now);
  if (times.length) S.timer = setTimeout(rearm, Math.min(...times) - now + 50);
  showForget(now);
  const shown = !!S.notice && now < S.notice.until;
  S.ui.notice.hidden = !shown;
  if (shown) S.ui.notice.textContent = S.notice.message;
}

function showForget(now) {
  const ui = S.ui;
  const live = !!(S.store && S.store.meta && S.store.meta.mode === "live");
  const waiting = S.forgetSentAt > 0;
  ui.forget.hidden = !live;
  ui.forget.disabled = !(S.store && S.store.connected) || waiting || now < S.doneUntil;
  ui.forget.classList.toggle("is-armed", now < S.armedUntil);
  ui.forget.textContent = now < S.doneUntil ? "Forgotten" : waiting ? "Forgetting…"
    : now < S.armedUntil ? "Tap again to forget everything" : "Forget everything";
}

// The tiles of a hardware report (built again only when the report changes): those before the live tiles and after.
function reportTiles(report) {
  const caps = h("div", "sy-tile sy-tile--full sy-caps");
  caps.appendChild(h("div", "sy-tile__title", "What I can do"));
  const list = Array.isArray(report.capabilities) ? report.capabilities : [];
  if (!list.length) caps.appendChild(h("div", "sy-row__value is-missing", DASH));
  for (const c of list) {
    const row = h("div", "sy-cap");
    row.appendChild(h("span", "sy-cap__id", CAPABILITY_NAMES[c.id] || c.id || DASH));
    row.appendChild(h("span", "sy-cap__label", show(c.label)));
    caps.appendChild(row);
  }

  const notes = h("div", "sy-tile sy-tile--full sy-notes");
  notes.appendChild(h("div", "sy-tile__title", "Needs attention"));
  const found = Array.isArray(report.notes) ? report.notes.filter(present) : [];
  if (!found.length) notes.appendChild(h("div", "sy-note is-clear", "nothing: every part answered as expected"));
  for (const n of found) notes.appendChild(h("div", "sy-note", n));

  return {
    first: found.length ? [notes, caps] : [caps],        // findings first: they need attention
    rest: [
      profileTile(report.profile),
      computeTile(report.compute),
      tile("Cameras", cameraRows(report.cameras), "sy-tile--wide"),
      tile("Sound", audioRows(report.audio)),
      tile("Screen", screenRows(report.displays)),
      tile("Lidar", lidarRows(report.lidar)),
      tile("Drive base", baseRows(report)),
      ...(found.length ? [] : [notes]),
    ],
  };
}

export function update(store) {
  if (!S.ui) return;
  S.store = store;
  takeReply(store);
  rearm();
  const ui = S.ui;
  const canSwitch = !!(store.meta && store.meta.capabilities && store.meta.capabilities.desktop);
  ui.desktop.hidden = !canSwitch;
  if (!store.connected) {                 // a new connection gives the button back
    ui.desktop.disabled = false;
    ui.desktop.textContent = "Desktop";
  }
  const report = store.platform && store.platform.report;
  const live = !!(store.meta && store.meta.mode === "live");
  if (!report || typeof report !== "object") {
    ui.robot.textContent = "";
    ui.chip.textContent = "";
    ui.chip.hidden = true;
    ui.time.textContent = "";
    S.report = null;
    place(ui.body, [h("div", "sy-empty", live
      ? "Waiting for the hardware report of the robot (/cognitus/platform)…"
      : "This recording carries no hardware report.")]);
    return;
  }

  const robot = (report.robot && report.robot.model) || DASH;
  ui.robot.textContent = report.host ? `${robot} · ${report.host}` : robot;
  const profile = (report.profile && report.profile.name) || null;
  ui.chip.hidden = false;
  ui.chip.textContent = profile ? `PROFILE ${profile}` : "NO LIVE PROFILE";
  ui.chip.classList.toggle("is-amber", !profile);
  ui.time.textContent = typeof report.time === "string" ? `checked ${report.time.replace("T", " ").slice(0, 16)}` : "";

  if (S.report !== report) {
    S.report = report;
    S.tiles = reportTiles(report);
  }
  const mountKey = [store.camera, !!store.connected, live, S.mountReply];
  if (!S.mountTile || mountKey.some((v, i) => v !== S.mountKey[i])) {
    S.mountTile = cameraMountTile(store.camera, live);
    S.mountKey = mountKey;
  }
  place(ui.body, [...S.tiles.first, ...(live ? [showLlm(store)] : []), S.mountTile, ...S.tiles.rest]);
}
