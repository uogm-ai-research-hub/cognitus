// COGNITUS Console: the start screen's welcome sound, synthesised with Web Audio (no audio files).
//
// welcome(): a soft, short chord when the start screen appears (heard faintly, gone after ~5 s).  The activation
// sound is the robot's own (cognitus_voice.chime, played by the TTS node at once; this browser needs seconds to open
// a sound stream).  The sound ends by itself and stops every node it started; the audio context is then suspended, so no sound stream stays open.
// A browser that blocks audio before a touch simply stays silent.

let ctx = null;
let out = null;      // master: a gentle limiter, so overlapping voices never clip
let wet = null;      // shared reverb send
let quietAt = 0;     // context time after which nothing sounds any more
let sleepTimer = null;

function context() {
  if (ctx) return ctx;
  const AC = window.AudioContext || window.webkitAudioContext;
  if (!AC) return null;
  ctx = new AC();
  const limiter = ctx.createDynamicsCompressor();
  limiter.threshold.value = -10;
  limiter.knee.value = 8;
  limiter.ratio.value = 6;
  limiter.attack.value = 0.005;
  limiter.release.value = 0.25;
  out = ctx.createGain();
  out.gain.value = 0.9;
  out.connect(limiter);
  limiter.connect(ctx.destination);
  wet = reverb(ctx, 2.6);
  wet.connect(out);
  return ctx;
}

// A small hall from decaying noise: soft, wide, cheap.
function reverb(ac, seconds) {
  const len = Math.floor(ac.sampleRate * seconds);
  const ir = ac.createBuffer(2, len, ac.sampleRate);
  for (let ch = 0; ch < 2; ch += 1) {
    const d = ir.getChannelData(ch);
    for (let i = 0; i < len; i += 1) d[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / len, 3.2);
  }
  const conv = ac.createConvolver();
  conv.buffer = ir;
  const gain = ac.createGain();
  gain.gain.value = 0.55;
  conv.connect(gain);
  return Object.assign(gain, { input: conv });
}

// A voice: oscillators into an envelope, to the output and the reverb; stopped after its release.
function voice(ac, { freqs, type = "sine", t0, attack, hold, release, peak, detune = 0, cutoff = 0, send = 0.5 }) {
  const env = ac.createGain();
  env.gain.setValueAtTime(0.0001, t0);
  env.gain.exponentialRampToValueAtTime(peak, t0 + attack);
  env.gain.setValueAtTime(peak, t0 + attack + hold);
  env.gain.exponentialRampToValueAtTime(0.0001, t0 + attack + hold + release);
  let tone = env;
  if (cutoff) {
    const lp = ac.createBiquadFilter();
    lp.type = "lowpass";
    lp.frequency.value = cutoff;
    env.connect(lp);
    tone = lp;
  }
  tone.connect(out);
  const s = ac.createGain();
  s.gain.value = send;
  tone.connect(s);
  s.connect(wet.input);
  const end = t0 + attack + hold + release + 0.05;
  freqs.forEach((f, k) => {
    const o = ac.createOscillator();
    o.type = type;
    o.frequency.value = f;
    o.detune.value = (k % 2 ? 1 : -1) * detune;
    o.connect(env);
    o.start(t0);
    o.stop(end);
  });
}

function ready() {
  const ac = context();
  if (!ac) return null;
  if (ac.state === "suspended") ac.resume().catch(() => {});
  return ac;
}

// Suspend the context once the last sound (with its reverb tail) has died away.
function sleepAfter(seconds) {
  quietAt = Math.max(quietAt, ctx.currentTime + seconds + 3);
  schedule();
}

function schedule() {
  if (sleepTimer !== null) clearTimeout(sleepTimer);
  sleepTimer = setTimeout(() => {
    sleepTimer = null;
    if (ctx.state !== "running") return;          // blocked or already asleep: nothing to wait for
    if (ctx.currentTime >= quietAt - 0.1) ctx.suspend().catch(() => {});
    else schedule();
  }, Math.max(100, (quietAt - ctx.currentTime) * 1000));
}

// Pitches stay above ~200 Hz: the robot's small speaker does not play deep notes.

// The start screen appears: a soft, warm E-major chord that swells in and fades away (~5 s).
export function welcome() {
  const ac = ready();
  if (!ac) return;
  const t = ac.currentTime + 0.05;
  voice(ac, { freqs: [329.63, 415.3, 493.88], type: "triangle", t0: t, attack: 1.2, hold: 0.8, release: 2.4,
    peak: 0.07, detune: 5, cutoff: 2400, send: 0.7 });
  voice(ac, { freqs: [987.77], t0: t + 0.7, attack: 0.02, hold: 0.05, release: 2.2, peak: 0.07, send: 1 });
  voice(ac, { freqs: [1318.51], t0: t + 1.05, attack: 0.02, hold: 0.05, release: 2.0, peak: 0.05, send: 1 });
  sleepAfter(4.6);
}
