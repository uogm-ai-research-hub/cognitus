// Depth view (render.depth_panel): the colourised depth image of the frame (server-side, TURBO, near = red), white
// brackets of the confirmed objects, the sensor chip and the colour bar with the depth range.

import { COLOURS, short } from "../theme.js";
import { fitCanvas, brackets, graphSize, whenLoaded } from "./draw.js";

export const deps = ["frame", "meta"];

let ctx0 = null;
let imgs = [];                  // [front, back]: a new picture loads into the back one, then they swap
let overlay = null;
let els = null;
let shownFrame = null;
let shownUrl = null;
let token = 0;
let lastStore = null;

export function mount(el, ctx) {
  ctx0 = ctx;
  for (let i = 0; i < 2; i += 1) {
    const img = document.createElement("img");
    img.className = "fill";
    img.alt = "";
    img.draggable = false;
    img.style.visibility = "hidden";
    imgs.push(img);
  }
  overlay = document.createElement("canvas");
  overlay.className = "fill";
  const caption = document.createElement("div");
  caption.className = "depth-caption";
  const bar = document.createElement("div");
  bar.className = "depth-bar";
  bar.innerHTML = `<span class="near"></span><span class="far"></span><img alt="" src="${ctx.asset("/media/depthbar.png")}">`;
  el.append(imgs[0], imgs[1], overlay, caption, bar);
  els = { caption, near: bar.querySelector(".near"), far: bar.querySelector(".far") };
}

export function update(store) {
  lastStore = store;
  const meta = store.meta;
  const sensor = meta && meta.sensor;
  els.caption.textContent = sensor ? `DEPTH  ·  ${sensor}` : "DEPTH";
  const range = (meta && meta.depth_range_m) || [0.5, 5.0];
  els.near.textContent = `${short(range[0])} m`;
  els.far.textContent = `${short(range[1])} m`;

  const frame = store.frame;
  const url = frame && frame.image && frame.image.depth ? ctx0.asset(frame.image.depth) : null;
  if (!url) {
    shownFrame = frame;
    if (!frame) {
      for (const img of imgs) img.style.visibility = "hidden";
      shownUrl = null;
    }
    draw(store);
    return;
  }
  if (url === shownUrl) {
    shownFrame = frame;
    draw(store);
    return;
  }
  const mine = ++token;
  const back = imgs[1];
  const show = () => {
    if (mine !== token) return;
    imgs = [back, imgs[0]];
    back.style.visibility = "visible";
    imgs[1].style.visibility = "hidden";
    shownUrl = url;
    shownFrame = frame;
    draw(lastStore);
  };
  whenLoaded(back, url).then(show, () => {
    if (mine !== token) return;
    shownFrame = frame;
    draw(lastStore);
  });
}

function draw(store) {
  const { ctx, w, h } = fitCanvas(overlay);
  ctx.clearRect(0, 0, w, h);
  if (!shownFrame) return;
  const [gw, gh] = graphSize(store);
  const sx = w / gw, sy = h / gh;
  for (const o of shownFrame.objects || []) {
    const b = o.bbox;
    brackets(ctx, b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy, COLOURS.WHITE, 2, 0.22, 14);
  }
}
