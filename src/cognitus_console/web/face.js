// COGNITUS Console: the robot's animated face.
//
// One inline SVG (viewBox 0 0 400 260): two eyes (rounded rects with pupils) clipped by eyelids, brows, a mouth bar
// that lights up and moves while the robot speaks, a listening glow and a found-it sparkle.  Everything is computed
// from the store (state, speech, frame); the face does no perception and no audio analysis.  Motion runs only while
// something moves, at most 24 fps; at rest the only scheduled work is the next blink or idle look-around.
// Behind the face a still aura (two soft glows and a ring), brighter while a person is talking to the robot.  Under
// the face a caption says how to wake the robot
// ("Say “Hey Kogi” to talk to me") or that it is listening.

export const deps = ["state", "speech", "frame", "activated", "conversation", "onboarding", "view"];

const SVG_NS = "http://www.w3.org/2000/svg";
const FRAME_MS = 42;         // 24 fps cap while something moves
const SCAN_MS = 50;          // searching: eyes scan left <-> right
const PULSE_MS = 125;        // thinking: slow pulse (a 4 px swing needs no more)
const BLINK_MS = 120;
const SPARKLE_MS = 600;
const GAZE_TAU = 50;         // ms; the gaze covers 95 % of its way in 150 ms
const EXPR_TAU = 85;         // ms; an expression change settles in ~250 ms
const EPS = 0.004;

const EYE = { w: 96, h: 112, rx: 34 };
const EYES = [{ x: 130, y: 112 }, { x: 270, y: 112 }];
const BROW_Y = 30;
const MOUTH = { x: 200, y: 214, open: 26 };
const PUPIL = { r: 21, dx: 21, dy: 24 };

// Expression targets.  lidT*: share of the eye hidden by the upper lid (left, right); lidB: lower (happy) lid;
// brow*: opacity, offset and tilt; tilt: head tilt (deg); glow: listening halo; tint: GREY (unsure); mouth*: width,
// curve (+ smile), rotation, offset; light: AMBER mouth light.
const BASE = {
  lidT0: 0.07, lidT1: 0.07, lidB: 0, scale: 1, browO: 0, browY0: 0, browY1: 0, browR0: 0, browR1: 0, tilt: 0,
  glow: 0, tint: 0, mouthW: 58, mouthC: 2, mouthR: 0, mouthX: 0, light: 0,
};
const EXPRESSIONS = {
  idle: {},
  listening: { lidT0: 0, lidT1: 0, scale: 1.12, browO: 0.75, browY0: -10, browY1: -10, browR0: 0, browR1: 0,
    tilt: 5, glow: 1, mouthW: 40, mouthC: 0 },
  thinking: { lidT0: 0.2, lidT1: 0.2, lidB: 0.04, browO: 0.65, browY0: -7, browY1: -2, browR0: -8, browR1: 3,
    tilt: -3, mouthW: 36, mouthC: -1, mouthR: -4, mouthX: 10 },
  searching: { lidT0: 0.1, lidT1: 0.1, browO: 0.45, browY0: -4, browY1: -4, mouthW: 44, mouthC: 0 },
  speaking: { lidT0: 0.03, lidT1: 0.03, scale: 1.04, browO: 0.3, browY0: -3, browY1: -3, mouthW: 64, mouthC: 3,
    light: 1 },
  unsure: { lidT0: 0.38, lidT1: 0.28, lidB: 0.03, scale: 0.96, browO: 1, browY0: 3, browY1: -16, browR0: 8,
    browR1: -14, tilt: -4, tint: 0.85, mouthW: 44, mouthC: -6, mouthR: -8, mouthX: -6 },
  found: { lidT0: 0, lidT1: 0, lidB: 0.18, scale: 1.12, browO: 0.8, browY0: -12, browY1: -12, browR0: -5,
    browR1: 5, mouthW: 78, mouthC: 11, light: 0.7 },
};
const KEYS = Object.keys(BASE);

const S = {
  el: null, root: null, parts: null, wrap: null, caption: null, captionText: null,
  eyeExpr: "idle", speaking: false, target: { ...BASE }, cur: { ...BASE },
  gaze: { x: 0, y: 0 }, gazeTarget: null, lookTarget: { x: 0, y: 0 }, lookAt: null, thinkSide: 1,
  blinkAt: null, sparkleAt: null, mouthOpen: 0,
  speechKey: null, timeline: null, segIndex: 0,
  wasActivated: false, last: null,
};

// ------------------------------------------------------------------ mount

export function mount(el) {
  S.el = el;
  const eye = (i) => `
      <g class="cgf-eye" data-i="${i}">
        <clipPath id="cgf-lid-${i}" clipPathUnits="userSpaceOnUse"><path class="cgf-lid"/></clipPath>
        <g clip-path="url(#cgf-lid-${i})">
          <rect class="cgf-ball" x="${-EYE.w / 2}" y="${-EYE.h / 2}" width="${EYE.w}" height="${EYE.h}"
                rx="${EYE.rx}"/>
          <rect class="cgf-tint" x="${-EYE.w / 2}" y="${-EYE.h / 2}" width="${EYE.w}" height="${EYE.h}"
                rx="${EYE.rx}" opacity="0"/>
          <g class="cgf-pupil"><circle class="cgf-iris" r="${PUPIL.r}"/><circle class="cgf-hi" cx="7" cy="-8" r="5.5"/></g>
        </g>
      </g>
      <rect class="cgf-brow" data-i="${i}" x="-32" y="-4.5" width="64" height="9" rx="4.5" opacity="0"/>`;
  const star = "M0,-12 Q2,-2 12,0 Q2,2 0,12 Q-2,2 -12,0 Q-2,-2 0,-12 Z";
  el.innerHTML = `
    <div class="cg-face-wrap">
      <div class="cgf-aura" aria-hidden="true">
        <div class="cgf-aura__glow cgf-aura__glow--a"></div>
        <div class="cgf-aura__glow cgf-aura__glow--b"></div>
        <svg class="cgf-aura__ring" viewBox="-100 -100 200 200">
          <circle r="92"/><circle class="cgf-aura__arc" r="92"/><circle class="cgf-aura__inner" r="78"/>
        </svg>
      </div>
      <svg class="cg-face" viewBox="0 0 400 260" preserveAspectRatio="xMidYMid meet" role="img"
           aria-label="COGNITUS face" data-expr="idle" xmlns="${SVG_NS}">
        <defs>
          <radialGradient id="cgf-glow-cyan"><stop offset="0" class="cgf-stop-cyan" stop-opacity="0.34"/>
            <stop offset="1" class="cgf-stop-cyan" stop-opacity="0"/></radialGradient>
          <radialGradient id="cgf-glow-amber"><stop offset="0" class="cgf-stop-amber" stop-opacity="0.45"/>
            <stop offset="1" class="cgf-stop-amber" stop-opacity="0"/></radialGradient>
        </defs>
        <g class="cgf-head">
          <ellipse class="cgf-glow" cx="200" cy="118" rx="196" ry="118" fill="url(#cgf-glow-cyan)" opacity="0"/>
          ${eye(0)}${eye(1)}
          <ellipse class="cgf-mouth-glow" cx="${MOUTH.x}" cy="${MOUTH.y}" rx="74" ry="28" fill="url(#cgf-glow-amber)"
                   opacity="0"/>
          <g class="cgf-mouth-g">
            <path class="cgf-mouth"/>
            <path class="cgf-mouth-light" opacity="0"/>
          </g>
          <path class="cgf-spark" d="${star}" opacity="0"/>
          <path class="cgf-spark" d="${star}" opacity="0"/>
        </g>
      </svg>
      <div class="cgf-caption" hidden><span class="cgf-caption__dot"></span><span class="cgf-caption__text"></span></div>
    </div>`;
  const root = el.querySelector("svg.cg-face");
  const all = (sel) => Array.from(root.querySelectorAll(sel));
  S.root = root;
  S.wrap = el.querySelector(".cg-face-wrap");
  S.caption = el.querySelector(".cgf-caption");
  S.captionText = el.querySelector(".cgf-caption__text");
  S.parts = {
    head: root.querySelector(".cgf-head"),
    eyes: all(".cgf-eye"),
    lids: all(".cgf-lid"),
    tints: all(".cgf-tint"),
    pupils: all(".cgf-pupil"),
    brows: all(".cgf-brow"),
    glow: root.querySelector(".cgf-glow"),
    mouthG: root.querySelector(".cgf-mouth-g"),
    mouth: root.querySelector(".cgf-mouth"),
    mouthLight: root.querySelector(".cgf-mouth-light"),
    mouthGlow: root.querySelector(".cgf-mouth-glow"),
    sparks: all(".cgf-spark"),
  };
  S.cur = { ...BASE, lidT0: 0.92, lidT1: 0.92 };   // asleep until Activate
  render(0, -1);
}

// ------------------------------------------------------------------ update (data changed)

export function update(store, now) {
  if (!S.root) return;
  const st = (store.state && store.state.state) || "idle";
  const tone = store.state && store.state.tone;
  const speaking = st === "speaking";
  const eyeExpr = speaking ? (tone === "found" || tone === "unsure" ? tone : "speaking")
    : (EXPRESSIONS[st] ? st : "idle");

  if (eyeExpr !== S.eyeExpr) {
    if (eyeExpr === "found") S.sparkleAt = now;
    if (eyeExpr === "thinking") S.thinkSide = Math.random() < 0.5 ? -1 : 1;
    if (eyeExpr === "idle") S.lookAt = now + rand(1500, 3000);
    S.eyeExpr = eyeExpr;
  }
  S.speaking = speaking;
  S.target = { ...BASE, ...EXPRESSIONS[eyeExpr] };
  if (speaking) S.target.light = 1;
  setAttr(S.root, "data-expr", eyeExpr);
  caption(store);

  // gaze: the first referenced object visible in the frame; a found search hit; else the expression's own gaze
  S.gazeTarget = refGaze(store) || foundGaze(store, st);

  // speech timeline (word gaps and syllables from the text; no audio analysis)
  const sp = store.speech;
  const key = sp ? `${sp.t}|${sp.text}` : null;
  if (key !== S.speechKey) {
    S.speechKey = key;
    S.timeline = sp ? buildTimeline(sp.text, sp.duration) : null;
    S.segIndex = 0;
  }

  // the face comes alive on Activate: eyes open from closed
  if (store.activated && !S.wasActivated) {
    S.cur.lidT0 = 0.92;
    S.cur.lidT1 = 0.92;
    S.gaze = { x: 0, y: 0 };
    S.blinkAt = now + rand(2500, 6000);
    S.last = null;
  }
  S.wasActivated = !!store.activated;
}

// How to wake the robot, or that it is listening; nothing before Activate, during onboarding or without a microphone
// conversation (replay).
function caption(store) {
  const conv = store.conversation;
  const asking = store.onboarding && store.onboarding.phase === "onboarding";
  const shown = !!store.activated && !!conv && !!conv.wake_phrase && !asking;
  const awake = shown && conv.awake;
  S.caption.hidden = !shown;
  setAttr(S.wrap, "data-conv", awake ? "awake" : "asleep");
  if (!shown) return;
  const text = awake ? "I'm listening" : `Say “${conv.wake_phrase}” to talk to me`;
  if (S.captionText.textContent !== text) S.captionText.textContent = text;
}

// ------------------------------------------------------------------ animate (time passes)

export function animate(store, now) {
  if (!S.root || !store.activated) {
    S.last = null;
    return null;
  }
  const dt = S.last === null ? 1e4 : Math.min(250, Math.max(0, now - S.last));
  S.last = now;
  let wait = Infinity;     // ms until the next scheduled event
  let tick = Infinity;     // frame interval while something moves

  // blink: every 2.5–6 s, 120 ms; now and then a double blink
  if (S.blinkAt === null) S.blinkAt = now + rand(2500, 6000);
  let blink = 0;
  if (now >= S.blinkAt) {
    const p = (now - S.blinkAt) / BLINK_MS;
    if (p >= 1) {
      S.blinkAt = now + (Math.random() < 0.12 ? 160 : rand(2500, 6000));
    } else {
      blink = p < 0.4 ? p / 0.4 : p < 0.55 ? 1 : 1 - (p - 0.55) / 0.45;
      tick = FRAME_MS;
    }
  }
  wait = Math.min(wait, S.blinkAt - now);

  // gaze target
  const expr = S.eyeExpr;
  let goal = S.gazeTarget;
  if (!goal) {
    if (expr === "searching") {
      goal = { x: 0.85 * Math.sin((2 * Math.PI * now) / 1700), y: 0.12 };
      tick = Math.min(tick, SCAN_MS);
    } else if (expr === "thinking") {
      goal = { x: 0.55 * S.thinkSide, y: -0.7 };
    } else if (expr === "unsure") {
      goal = { x: -0.3, y: 0.25 };
    } else if (expr === "idle") {
      if (S.lookAt === null) S.lookAt = now + rand(3000, 6000);
      if (now >= S.lookAt) {
        S.lookTarget = Math.random() < 0.4 ? { x: 0, y: 0 } : { x: rand(-0.6, 0.6), y: rand(-0.3, 0.3) };
        S.lookAt = now + rand(3000, 6000);
      }
      wait = Math.min(wait, S.lookAt - now);
      goal = S.lookTarget;
    } else {
      goal = { x: 0, y: 0 };
    }
  }
  const ag = 1 - Math.exp(-dt / GAZE_TAU);
  S.gaze.x += (goal.x - S.gaze.x) * ag;
  S.gaze.y += (goal.y - S.gaze.y) * ag;
  if (Math.abs(goal.x - S.gaze.x) > EPS || Math.abs(goal.y - S.gaze.y) > EPS) tick = Math.min(tick, FRAME_MS);
  else S.gaze = { x: goal.x, y: goal.y };

  // expression parameters
  const ae = 1 - Math.exp(-dt / EXPR_TAU);
  let easing = false;
  for (const k of KEYS) {
    const d = S.target[k] - S.cur[k];
    if (Math.abs(d) > EPS * (Math.abs(S.target[k]) > 2 ? 20 : 1)) {
      S.cur[k] += d * ae;
      easing = true;
    } else {
      S.cur[k] = S.target[k];
    }
  }
  if (easing) tick = Math.min(tick, FRAME_MS);

  // continuous expression motion (the large gradients stay still: repainting them is the costly part of a frame)
  let pulse = 1;
  if (expr === "thinking") {
    pulse = 1 + 0.035 * Math.sin((2 * Math.PI * 0.7 * now) / 1000);
    tick = Math.min(tick, PULSE_MS);
  }

  // mouth: syllable envelope while the speech plays, then it eases shut (null = no speech drives it)
  const target = S.speaking || S.timeline ? mouthEnvelope(store, now) : null;
  if (target === null) {
    S.mouthOpen += (0 - S.mouthOpen) * ae;
  } else {
    S.mouthOpen = target;
    tick = Math.min(tick, FRAME_MS);      // a speech is playing: keep ticking through the word gaps
  }
  if (S.mouthOpen < 0.01) S.mouthOpen = 0;
  else tick = Math.min(tick, FRAME_MS);

  // found-it sparkle (0.6 s)
  let spark = -1;
  if (S.sparkleAt !== null) {
    spark = (now - S.sparkleAt) / SPARKLE_MS;
    if (spark >= 1) {
      S.sparkleAt = null;
      spark = -1;
    } else {
      tick = Math.min(tick, FRAME_MS);
    }
  }

  render(blink, spark, pulse);
  const next = Math.min(tick, Math.max(FRAME_MS, wait));
  return Number.isFinite(next) ? Math.max(FRAME_MS, next) : null;
}

// ------------------------------------------------------------------ drawing

function render(blink, spark, pulse = 1) {
  const c = S.cur;
  const P = S.parts;
  const gx = S.gaze.x;
  const gy = S.gaze.y;
  setAttr(P.head, "transform", `rotate(${f1(c.tilt)} 200 130)`);
  setAttr(P.glow, "opacity", f2(c.glow));

  for (let i = 0; i < 2; i++) {
    const e = EYES[i];
    const sc = c.scale * pulse;
    setAttr(P.eyes[i], "transform",
      `translate(${f1(e.x + gx * 10)} ${f1(e.y + gy * 7)}) scale(${f3(sc)} ${f3(sc)})`);
    setAttr(P.lids[i], "d", lidPath(i === 0 ? c.lidT0 : c.lidT1, c.lidB, blink));
    setAttr(P.tints[i], "opacity", f2(c.tint));
    setAttr(P.pupils[i], "transform", `translate(${f1(gx * PUPIL.dx)} ${f1(gy * PUPIL.dy)})`);
    const by = BROW_Y + (i === 0 ? c.browY0 : c.browY1) - (c.scale - 1) * EYE.h * 0.5 + gy * 4;
    setAttr(P.brows[i], "transform",
      `translate(${f1(e.x + gx * 6)} ${f1(by)}) rotate(${f1(i === 0 ? c.browR0 : c.browR1)})`);
    setAttr(P.brows[i], "opacity", f2(c.browO));
  }

  const open = S.mouthOpen;
  const d = mouthPath(c.mouthW - open * 12, open * MOUTH.open, c.mouthC);
  setAttr(P.mouthG, "transform",
    `translate(${f1(MOUTH.x + c.mouthX + gx * 6)} ${f1(MOUTH.y + gy * 3)}) rotate(${f1(c.mouthR)})`);
  setAttr(P.mouth, "d", d);
  setAttr(P.mouthLight, "d", d);
  setAttr(P.mouthLight, "opacity", f2(c.light));
  setAttr(P.mouthGlow, "opacity", f2(c.light * 0.6));

  const places = [{ x: 330, y: 50, s: 1.1 }, { x: 72, y: 64, s: 0.75 }];
  for (let i = 0; i < 2; i++) {
    if (spark < 0) {
      setAttr(P.sparks[i], "opacity", "0");
      continue;
    }
    const p = Math.min(1, Math.max(0, spark - i * 0.12) / 0.88);
    const s = Math.sin(Math.PI * p) * places[i].s;
    setAttr(P.sparks[i], "transform",
      `translate(${places[i].x} ${places[i].y}) rotate(${f1(90 * p)}) scale(${f3(s)})`);
    setAttr(P.sparks[i], "opacity", f2(Math.sin(Math.PI * p)));
  }
}

// The visible window of an eye: upper lid at `top`, lower lid curving up by `bottom` (happy eyes); a blink drops the
// upper lid to the lower one.
function lidPath(top, bottom, blink) {
  const h = EYE.h;
  const x0 = -EYE.w / 2 - 4;
  const x1 = EYE.w / 2 + 4;
  const yb = h / 2 + 2;
  const ym = yb - bottom * h * 1.4;
  let yt = -h / 2 - 2 + top * h;
  const close = Math.min(ym, yb) - 5;
  yt += (close - yt) * blink;
  return `M${f1(x0)} ${f1(yt)}L${f1(x1)} ${f1(yt)}L${f1(x1)} ${f1(yb)}Q0 ${f1(2 * ym - yb)} ${f1(x0)} ${f1(yb)}Z`;
}

// A bar with rounded ends (stroke) that opens into a mouth; corners at -c (c > 0 smiles).
function mouthPath(w, h, c) {
  const top = -h * 0.35;
  const bottom = h * 0.65;
  const x = w / 2;
  return `M${f1(-x)} ${f1(-c)}Q0 ${f1(2 * top + c)} ${f1(x)} ${f1(-c)}Q0 ${f1(2 * bottom + c)} ${f1(-x)} ${f1(-c)}Z`;
}

// ------------------------------------------------------------------ gaze

function refGaze(store) {
  const frame = store.frame;
  if (!frame || !Array.isArray(frame.objects)) return null;
  const st = store.state || {};
  const refs = st.refs && st.refs.length ? st.refs : (store.speech && store.speech.refs) || [];
  for (const name of refs) {
    const o = frame.objects.find((obj) => obj.name === name);
    if (o) {
      const g = gazeFor(o, store.meta);
      if (g) return g;
    }
  }
  return null;
}

function foundGaze(store, st) {
  if (st !== "found" && !(st === "speaking" && store.state.tone === "found")) return null;
  const hit = store.search && Array.isArray(store.search.found) ? store.search.found[0] : null;
  return hit ? gazeFor(hit, store.meta) : null;
}

// Horizontal: bearing over the camera's half field of view; vertical: elevation over the vertical half field of view
// (+ = down, as the camera's y axis).
function gazeFor(o, meta) {
  const cam = (meta && meta.camera) || {};
  const hh = num(cam.hfov_half_deg) || 32;
  const vh = num(cam.fy) && num(cam.cy) ? deg(Math.atan2(cam.cy, cam.fy)) : 25;
  let b = num(o.bearing_deg);
  const box = Array.isArray(o.bbox) && o.bbox.length === 4 ? o.bbox : null;
  if (b === null && box && num(cam.fx)) b = deg(Math.atan2((box[0] + box[2]) / 2 - cam.cx, cam.fx));
  if (b === null) return null;
  let y = 0;
  const p = o.position_m;
  const dist = num(o.distance_m);
  if (Array.isArray(p) && num(p[1]) !== null && dist) y = deg(Math.asin(clamp(p[1] / dist, -1, 1))) / vh;
  else if (box && num(cam.fy)) y = deg(Math.atan2((box[1] + box[3]) / 2 - cam.cy, cam.fy)) / vh;
  return { x: clamp(b / hh, -1, 1), y: clamp(y, -1, 1) };
}

// ------------------------------------------------------------------ mouth envelope

// Words get time in proportion to their syllables, pauses after them in proportion to punctuation; everything is
// scaled to the speech duration.  Inside a word the mouth opens 6–8 times a second.
function buildTimeline(text, duration) {
  const words = String(text || "").trim().split(/\s+/).filter(Boolean);
  if (!words.length) return null;
  const units = [];
  let total = 0;
  for (const w of words) {
    const letters = w.toLowerCase().replace(/[^a-z0-9]/g, "");
    const digits = letters.replace(/[^0-9]/g, "").length;
    let syl = (letters.match(/[aeiouy]+/g) || []).length;
    if (digits) syl += Math.ceil(digits * 1.5);
    if (!syl) syl = Math.max(1, Math.ceil(letters.length / 2));
    const pause = /[.!?]$/.test(w) ? 2 : /[,;:]$/.test(w) ? 1.2 : 0.35;
    units.push({ syl, pause, amp: 0.68 + 0.32 * hash(w) });
    total += syl + pause;
  }
  const dur = num(duration) && duration > 0 ? duration : total / 6.5;
  const k = dur / total;
  const segs = [];
  let t = 0;
  for (const u of units) {
    const wd = u.syl * k;
    let bumps = Math.max(1, Math.round(wd * 7));
    const lo = Math.ceil(wd * 6);
    const hi = Math.floor(wd * 8);
    if (lo <= hi) bumps = clamp(bumps, lo, hi);
    segs.push({ t0: t, t1: t + wd, bumps, amp: u.amp });
    t += wd + u.pause * k;
  }
  return { segs, dur };
}

// Mouth opening in [0, 1], or null when the speech is over (the mouth then eases shut).
function mouthEnvelope(store, now) {
  const sp = store.speech;
  const t = typeof store.clockT === "function" ? store.clockT(now) : now / 1000;
  if (sp && S.timeline) {
    const rel = t - sp.t;
    if (rel < 0 || rel > S.timeline.dur) return null;
    const segs = S.timeline.segs;
    let i = S.segIndex < segs.length && segs[S.segIndex].t0 <= rel ? S.segIndex : 0;
    while (i < segs.length - 1 && segs[i].t1 < rel && segs[i + 1].t0 <= rel) i += 1;
    S.segIndex = i;
    const s = segs[i];
    if (rel < s.t0 || rel > s.t1) return 0;
    const f = (rel - s.t0) / (s.t1 - s.t0);
    return s.amp * Math.pow(Math.sin(Math.PI * s.bumps * f), 2);
  }
  if (!S.speaking) return null;
  // speaking without a speech message (live, before the audio record): a generic 7 Hz pattern with word gaps
  const gate = hash(String(Math.floor(t * 2.6))) > 0.22 ? 1 : 0;
  return gate * 0.8 * Math.pow(Math.sin(Math.PI * 7 * t), 2);
}

// ------------------------------------------------------------------ helpers

function setAttr(node, name, value) {
  const cache = node.__cgf || (node.__cgf = {});
  if (cache[name] === value) return;
  cache[name] = value;
  node.setAttribute(name, value);
}

function num(v) {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function deg(rad) {
  return (rad * 180) / Math.PI;
}

function rand(lo, hi) {
  return lo + Math.random() * (hi - lo);
}

function hash(s) {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return ((h >>> 0) % 1000) / 1000;
}

function f1(v) {
  return String(Math.round(v * 10) / 10);
}

function f2(v) {
  return String(Math.round(v * 100) / 100);
}

function f3(v) {
  return String(Math.round(v * 1000) / 1000);
}
