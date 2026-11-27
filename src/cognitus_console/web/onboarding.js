// COGNITUS Console: the onboarding question card of the robot screen.
//
// While the robot waits for the onboarding answer (store.onboarding.phase "onboarding" with a question that has been
// spoken: what to keep an eye out for), app.js sets body[data-onboarding="true"] and this card shows the question
// and an input by question.input: "multi" (toggle chips over a scrolling list, and Done; nothing chosen = "nothing";
// a browser on the network also gets a field to add a name, the robot's own screen has no keyboard) or "yes_no" (two
// large buttons, confirming what was heard).  Every card has Skip.
// Answers go to the brain as {type: "answer", step, value}; the card waits (pending) until the next state arrives.
// The person can always answer by voice instead.  Text only through textContent.  Robot layout only.

export const deps = ["onboarding", "connected"];

const PENDING_MS = 4000;       // an answer without a new state gives the card back after this

// the robot's own screen opens the Console on this machine (the kiosk); a browser on the network by the robot's address
const ON_ROBOT_SCREEN = ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname);

const S = { el: null, ctx: null, ui: null, key: "", pending: false, pendingTimer: null, chosen: new Set(),
  extra: [] };

function h(tag, cls, text) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text !== undefined && text !== null) el.textContent = String(text);
  return el;
}

function button(cls, text, onClick) {
  const b = h("button", cls, text);
  b.type = "button";
  b.addEventListener("click", () => {
    if (!b.disabled && !S.pending) onClick(b);
  });
  return b;
}

export function mount(el, ctx) {
  S.el = el;
  S.ctx = ctx;
  if (ctx.layout !== "robot") return;
  el.innerHTML = `
    <div class="ob" role="dialog" aria-label="Keeping an eye out">
      <div class="ob-head">
        <span class="panel-title">Keeping an eye out</span>
      </div>
      <div class="ob-question" aria-live="polite"></div>
      <div class="ob-input"></div>
      <div class="ob-foot">
        <span class="ob-hint">or answer by voice</span>
      </div>
    </div>`;
  S.ui = { question: el.querySelector(".ob-question"), input: el.querySelector(".ob-input"),
    foot: el.querySelector(".ob-foot"), hint: el.querySelector(".ob-hint") };
}

function send(step, value) {
  if (S.pending || !S.ctx.send({ type: "answer", step, value })) return;
  setPending(true);
  clearTimeout(S.pendingTimer);
  S.pendingTimer = setTimeout(() => setPending(false), PENDING_MS);
}

function setPending(on) {
  S.pending = on;
  if (S.el) S.el.classList.toggle("is-pending", on);
}

function multi(step, options) {
  const box = h("div", "ob-multi");
  const wrap = h("div", "ob-chips ob-chips--scroll");
  const done = button("ob-btn ob-btn--primary ob-done", "", () => send(step, [...S.chosen]));
  const label = () => {
    done.textContent = S.chosen.size ? `Done · ${S.chosen.size}` : "Nothing in particular";
  };
  const addChip = (name, on) => {
    const chip = button("ob-chip ob-chip--toggle", name, () => {
      if (S.chosen.has(name)) S.chosen.delete(name);
      else S.chosen.add(name);
      chip.classList.toggle("is-on", S.chosen.has(name));
      chip.setAttribute("aria-pressed", String(S.chosen.has(name)));
      label();
    });
    chip.setAttribute("aria-pressed", String(!!on));
    chip.classList.toggle("is-on", !!on);
    return chip;
  };
  for (const name of [...S.extra, ...options]) wrap.appendChild(addChip(name, S.chosen.has(name)));

  const add = h("div", "ob-text ob-text--add");
  const field = h("input", "ob-field");
  field.type = "text";
  field.placeholder = "another object";
  field.autocomplete = "off";
  field.maxLength = 60;
  const plus = button("ob-btn", "Add", () => {
    const name = field.value.trim().toLowerCase();
    if (!name) return;
    field.value = "";
    if (!S.chosen.has(name)) {
      S.chosen.add(name);
      if (!options.includes(name)) {
        S.extra.unshift(name);
        wrap.prepend(addChip(name, true));
      } else {
        const existing = [...wrap.children].find((c) => c.textContent === name);
        if (existing) {
          existing.classList.add("is-on");
          existing.setAttribute("aria-pressed", "true");
        }
      }
    }
    label();
  });
  field.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter") plus.click();
  });
  add.append(field, plus);
  label();
  if (ON_ROBOT_SCREEN) box.append(wrap);
  else box.append(add, wrap);
  return { box, done };
}

function render(o) {
  const ui = S.ui;
  const q = o.question;
  const tries = q.attempt > 1 ? `  ·  try ${q.attempt} of ${q.max_attempts}` : "";
  ui.question.replaceChildren(h("span", "ob-question__text", q.text || ""));
  if (tries) ui.question.appendChild(h("span", "ob-question__try", tries));

  ui.input.replaceChildren();
  ui.foot.replaceChildren(ui.hint);
  const options = Array.isArray(q.options) ? q.options.filter((v) => typeof v === "string" && v) : [];
  const step = q.step;
  let primary = null;
  if (q.input === "yes_no") {
    const row = h("div", "ob-yesno");
    row.append(button("ob-big ob-big--yes", "Yes", () => send(step, "yes")),
      button("ob-big ob-big--no", "No", () => send(step, "no")));
    ui.input.appendChild(row);
  } else {                    // "multi"
    const m = multi(step, options);
    ui.input.appendChild(m.box);
    primary = m.done;
  }
  ui.foot.appendChild(button("ob-btn ob-btn--skip", "Skip", () => send(step, "skip")));
  if (primary) ui.foot.appendChild(primary);
}

export function update(store) {
  if (!S.ui) return;
  const o = store.onboarding;
  const q = o && o.question;
  if (!o || o.phase !== "onboarding" || !q) {
    S.key = "";
    setPending(false);
    return;
  }
  const key = [q.step, q.kind, q.attempt, q.text, q.input].join("|");
  if (key !== S.key) {                         // a new question: a fresh card (a refused answer keeps the old one)
    if (q.step !== (S.key.split("|")[0] || null)) {
      S.chosen = new Set();
      S.extra = [];
    }
    S.key = key;
    clearTimeout(S.pendingTimer);
    setPending(false);
    render(o);
  }
  S.el.classList.toggle("is-offline", !store.connected);
}
