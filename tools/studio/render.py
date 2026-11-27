"""Render a COGNITUS session into a 1080p demo video.

Everything on screen comes from the session log: the camera frames the robot
saw, the scene graphs perception published, and the sentences the brain spoke
(with the objects each sentence was about).  Nothing is re-computed except the
stable-relation list, which is rebuilt with the same ``SceneMemory`` the brain
uses, so the panel shows what the brain knew at that instant.

Layout (1920x1080):

    header   | COGNITUS wordmark, scene, source, clock
    left     | camera view with object brackets, distances, and the objects the
             | robot is talking about highlighted and connected
    right    | depth map + per-frame cost | top-down metric map | stable relations
    bottom   | subtitles, typed in sync with the audio

A session recorded on the robot keeps the text and timing of what the robot said, not its sound (the speaker
played it): those sentences are synthesised again with the robot's voice (``--voice``, ``--effect``: the Piper
voice and effect it spoke with), each at the moment it was said.
"""

from __future__ import annotations

import argparse
import bisect
import math
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.signal import resample_poly

from brand import AMBER, AUTHORS, BG, CYAN, GREY, LINE, MUTED, PANEL, TEXT, font, paste_logo
from cognitus_sim.session import first_answers, read_session
from cognitus_spatial import LATEST, SceneMemory, frame_from_dict
from cognitus_spatial.language import select_relations

W, H, FPS = 1920, 1080, 30
VOICE = Path(__file__).resolve().parents[2] / "models" / "piper" / "en_US-ryan-medium.onnx"   # the robot's voice

# where the language model ran, by the session's recorded mode (an older session that does not say: nothing)
WHERE = {"cloud": " · cloud", "local": " · on the robot"}
TITLE_SUB = {
    "cloud": "A real RGB-D recording. Detection, depth-aware relations and speech run live on the robot; "
             "a cloud language model phrases the answers.",
    "local": "A real RGB-D recording. Detection, depth-aware relations, the language model and speech all run "
             "live on the robot.",
    "": "A real RGB-D recording. Detection, depth-aware relations and speech run live on the robot.",
}

CAM = (32, 92, 1152, 864)          # x, y, w, h
DEPTH = (1216, 92, 448, 336)
COST = (1680, 92, 208, 336)
RADAR = (1216, 444, 672, 252)
GRAPH = (1216, 712, 672, 244)
SUBS = (32, 972, 1856, 84)

RELATION_CHIP = {
    "on": "ON", "attached_to": "ATTACHED TO", "occludes": "HIDES", "in_front_of": "IN FRONT OF", "behind": "BEHIND",
    "near_three_d": "NEAR (3D)", "near": "NEAR", "left_of": "LEFT OF", "right_of": "RIGHT OF",
    "above": "ABOVE", "below": "BELOW",
}
DEPTH_RELATIONS = {"on", "attached_to", "occludes", "in_front_of", "behind", "near_three_d", "near"}


@dataclass
class Snapshot:
    t: float
    frame: int
    objects: list            # confirmed SceneObjects of that graph
    relations: list          # (a_name, label, b_name, value) stable, informative
    pair_relations: dict     # frozenset(names) -> stable depth relation between the two
    timing: dict             # per-stage cost, median of the last 15 frames
    n_objects: int
    n_relations: int         # decided (measured) edges of the frame; undecided srm-v3 edges are not counted


# --------------------------------------------------------------------- data
def build_snapshots(graphs: List[dict]) -> List[Snapshot]:
    memory = SceneMemory()
    snaps = []
    recent: Dict[str, List[float]] = {}
    for g in graphs:
        frame = frame_from_dict(g)
        memory.update(frame)
        rels = []
        for a, label, b, _ in select_relations(memory, limit=6):
            value = None
            if a.has_position and b.has_position and label in DEPTH_RELATIONS:
                value = (float(np.linalg.norm(a.position - b.position)) if label in ("near_three_d", "near")
                         else abs(a.distance - b.distance))
            rels.append((a.label, label, b.label, value))
        pairs = {}
        for a, label, b, _ in memory.stable_relations():
            if label in DEPTH_RELATIONS:
                pairs.setdefault(frozenset((a.name, b.name)), label)
        for key, value in g.get("timing_ms", {}).items():
            recent.setdefault(key, []).append(value)
            recent[key] = recent[key][-15:]
        cost = {key: float(np.median(values)) for key, values in recent.items()}
        decided = sum(e.attributes.get("state") != "unknown" for e in frame.relations)
        snaps.append(Snapshot(g["t"], g["frame"], [o for o in frame.objects if o.confirmed], rels, pairs,
                              cost, len(frame.objects), decided))
    return snaps


def latest(times: List[float], t: float) -> int:
    return bisect.bisect_right(times, t) - 1


# ----------------------------------------------------------------- drawing
def rounded_panel(draw: ImageDraw.ImageDraw, box, fill=PANEL, radius=14, outline=LINE):
    x, y, w, h = box
    draw.rounded_rectangle((x, y, x + w, y + h), radius, fill=fill, outline=outline, width=1)


def chip(draw, xy, text, fnt, fg, bg, pad=(10, 5), radius=7):
    x, y = xy
    l, t, r, b = draw.textbbox((0, 0), text, font=fnt)
    w, h = r - l + 2 * pad[0], b - t + 2 * pad[1]
    draw.rounded_rectangle((x, y, x + w, y + h), radius, fill=bg)
    draw.text((x + pad[0] - l, y + pad[1] - t), text, font=fnt, fill=fg)
    return w, h


def brackets(draw, box, colour, width=3, frac=0.22, cap=26):
    x0, y0, x1, y1 = box
    L = max(8, min(cap, (x1 - x0) * frac, (y1 - y0) * frac))
    for (cx, cy, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        draw.line((cx, cy, cx + dx * L, cy), fill=colour, width=width)
        draw.line((cx, cy, cx, cy + dy * L), fill=colour, width=width)


def dashed_rect(draw, box, colour, width=3, dash=12):
    x0, y0, x1, y1 = box
    for (ax, ay, bx, by) in ((x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)):
        length = math.hypot(bx - ax, by - ay)
        n = max(1, int(length // (2 * dash)))
        for i in range(n):
            f0, f1 = (2 * i) * dash / length, min(1.0, (2 * i + 1) * dash / length)
            draw.line((ax + (bx - ax) * f0, ay + (by - ay) * f0, ax + (bx - ax) * f1, ay + (by - ay) * f1),
                      fill=colour, width=width)


def enhance(bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def depth_colour(depth_mm: np.ndarray, size) -> np.ndarray:
    d = depth_mm.astype(np.float32) / 1000.0
    norm = np.clip((d - 0.5) / 4.5, 0, 1)
    col = cv2.applyColorMap((255 * (1 - norm)).astype(np.uint8), cv2.COLORMAP_TURBO)
    col[d <= 0] = (14, 16, 22)
    return cv2.resize(col, size, interpolation=cv2.INTER_AREA)


def paste_rounded(canvas: Image.Image, img: Image.Image, xy, radius=14):
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, img.size[0] - 1, img.size[1] - 1), radius, fill=255)
    canvas.paste(img, xy, mask)


class Renderer:
    def __init__(self, session_dir: Path, scene_title: str):
        data = read_session(session_dir)
        self.meta = data["meta"]
        self.root = session_dir
        self.seq = _local(Path(self.meta["sequence"]), session_dir)
        self.frames = data["frames"]
        self.frame_times = [f["t"] for f in self.frames]
        self.snaps = build_snapshots(data["graphs"])
        self.snap_times = [s.t for s in self.snaps]
        self.speech = data["speech"]
        self.questions = data["questions"]
        self.answers = first_answers(self.speech, self.questions)     # each question's first answer, or None
        self.searches = data["searches"]
        self.duration = self.meta.get("duration_s") or (self.frame_times[-1] if self.frame_times else 0.0)
        tail = max([s["t"] + s["duration"] for s in self.speech] + [0.0])
        self.duration = max(self.duration, tail + 0.8)
        self.title = self.meta.get("title", scene_title)
        K = np.array(self.meta["camera_matrix"])
        self.hfov = math.degrees(math.atan2(K[0, 2], K[0, 0]))
        self.f = {k: font(*v) for k, v in {
            "brand": ("Inter-Bold", 30), "tag": ("Inter-Regular", 19), "title": ("Inter-SemiBold", 22),
            "label": ("Inter-SemiBold", 19), "dist": ("Inter-Regular", 19), "panel": ("Inter-SemiBold", 15),
            "small": ("Inter-Regular", 15), "mono": ("JetBrainsMono-Medium", 17), "sub": ("Inter-Medium", 30), "sub2": ("Inter-Medium", 24),
            "subtag": ("Inter-Bold", 15), "big": ("Inter-Bold", 64), "bigsub": ("Inter-Regular", 26),
            "cost": ("JetBrainsMono-Medium", 26), "rel": ("Inter-Medium", 19), "relchip": ("Inter-Bold", 13),
        }.items()}

    # -- timeline lookups
    def active(self, events: List[dict], t: float, tail: float = 0.6) -> Optional[dict]:
        for e in events:
            if e["t"] <= t < e["t"] + e["duration"] + tail:
                return e
        return None

    def noticed(self, t: float) -> Optional[dict]:
        """The utterance whose objects the robot is attending to: from the moment it decided to speak."""
        for e in self.speech:
            start = e.get("t_request") if e.get("t_request") is not None else e["t"]
            if start <= t < e["t"] + e["duration"] + 0.6:
                return e
        return None

    def thinking(self, t: float) -> Optional[str]:
        """What the robot is doing between a question and its answer."""
        for q, answer in zip(self.questions, self.answers):
            end = q["t"] + q["duration"]
            if answer and end <= t < answer["t"]:
                search = next((s for s in self.searches if end - 0.5 <= s["t"] <= answer["t"]), None)
                if search and t >= search["t"] - 0.2:
                    return f"searching my last {search['frames_searched']} views for '{', '.join(search['queries'])}'"
                return "thinking"
        return None

    def search_hit(self, t: float) -> Optional[dict]:
        """A found object to show, from its search until the end of the answer that used it."""
        for s in self.searches:
            answer = next((e for e in self.speech if e["t"] >= s["t"] and e["kind"] == "answer"), None)
            until = answer["t"] + answer["duration"] + 0.6 if answer else s["t"] + 4.0
            if s["found"] and s["t"] <= t < until:
                return s["found"][0]
        return None

    def frame_at(self, i: int):
        """Video frame ``i``: its time, the camera picture to show and the newest scene graph by then.  Once there is
        a graph its own picture is shown (its boxes, labels and distances were measured on it, as the Console replay
        shows them), not the newest picture published, which perception is still measuring; before it, the newest."""
        t = i / FPS
        si = latest(self.snap_times, t)
        if si >= 0:
            return t, self.snaps[si].frame, self.snaps[si]
        return t, self.frames[max(latest(self.frame_times, t), 0)]["frame"], None

    # -- one frame
    def render(self, i: int) -> bytes:
        t, k, snap = self.frame_at(i)
        canvas = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(canvas)
        speech = self.active(self.speech, t)
        question = self.active(self.questions, t)
        attention = self.noticed(t)
        refs = set(attention["refs"]) if attention else set()
        hit = self.search_hit(t)

        self.header(draw, t)
        bgr = cv2.imread(str(self.seq / "rgb" / f"{k:06d}.jpg"))
        depth = cv2.imread(str(self.seq / "depth" / f"{k:06d}.png"), cv2.IMREAD_UNCHANGED)
        cam = cv2.resize(enhance(bgr), (CAM[2], CAM[3]), interpolation=cv2.INTER_LINEAR)
        paste_rounded(canvas, Image.fromarray(cam[:, :, ::-1]), (CAM[0], CAM[1]))
        draw.rounded_rectangle((CAM[0], CAM[1], CAM[0] + CAM[2], CAM[1] + CAM[3]), 14, outline=LINE, width=1)
        if snap:
            canvas = self.camera_overlay(canvas, snap, refs, attention, t)
            draw = ImageDraw.Draw(canvas)
        if hit:
            self.found_overlay(canvas, draw, hit, t)
        self.depth_panel(canvas, draw, depth, snap)
        self.cost_panel(draw, snap)
        self.radar(draw, snap, refs)
        self.graph_panel(draw, snap)
        self.subtitles(draw, t, speech, question, self.thinking(t))
        if t < 3.2:
            canvas = self.title_card(canvas, t)
        return canvas.tobytes()

    def header(self, draw, t):
        draw.text((34, 30), "COGNITUS", font=self.f["brand"], fill=TEXT)
        draw.text((208, 38), "modular cognitive platform", font=self.f["tag"], fill=MUTED)
        right = W - 32
        clock = f"t {t:5.1f} s"
        cw = draw.textlength(clock, font=self.f["mono"])
        draw.text((right - cw, 38), clock, font=self.f["mono"], fill=MUTED)
        source = f"NYU Depth V2 raw · replay {self.meta['playback_rate']:g}×"
        sw = draw.textlength(source, font=self.f["small"]) + 20
        chip(draw, (right - cw - 24 - sw, 34), source, self.f["small"], MUTED, (24, 30, 44))
        tw = draw.textlength(self.title, font=self.f["title"])
        draw.text((right - cw - 48 - sw - tw, 34), self.title, font=self.f["title"], fill=TEXT)

    def _scale(self, bbox, panel, src=(640, 480)):
        x, y, w, h = panel
        sx, sy = w / src[0], h / src[1]
        return (x + bbox[0] * sx, y + bbox[1] * sy, x + bbox[2] * sx, y + bbox[3] * sy)

    def camera_overlay(self, canvas, snap, refs, speech, t):
        glow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        gdraw = ImageDraw.Draw(glow)
        draw = ImageDraw.Draw(canvas)
        by_name = {o.name: o for o in snap.objects}
        pulse = 0.5 + 0.5 * math.sin(2 * math.pi * 1.6 * t)
        for o in snap.objects:
            box = self._scale(o.bbox, CAM)
            if o.name in refs:
                gdraw.rounded_rectangle(box, 10, outline=AMBER + (int(150 + 80 * pulse),), width=10)
        if refs:
            glow = glow.filter(ImageFilter.GaussianBlur(9))
            canvas = Image.alpha_composite(canvas.convert("RGBA"), glow).convert("RGB")
            draw = ImageDraw.Draw(canvas)
        placed = []
        for o in sorted(snap.objects, key=lambda o: o.name not in refs):
            box = self._scale(o.bbox, CAM)
            hot = o.name in refs
            colour = AMBER if hot else (CYAN if o.has_depth else GREY)
            brackets(draw, box, colour, width=4 if hot else 3)
            label = o.label
            dist = f"{o.distance:.1f} m" if o.has_depth else "no depth"
            lw = draw.textlength(label, font=self.f["label"])
            dw = draw.textlength(dist, font=self.f["dist"])
            px, py = box[0], box[1] - 34
            if py < CAM[1] + 6:
                py = box[1] + 6
            px = min(px, CAM[0] + CAM[2] - lw - dw - 34)
            rect = (px, py, px + lw + dw + 30, py + 28)
            while any(rect[0] < q[2] and q[0] < rect[2] and rect[1] < q[3] and q[1] < rect[3] for q in placed):
                py += 31
                rect = (px, py, px + lw + dw + 30, py + 28)
            if py > CAM[1] + CAM[3] - 34:
                continue                       # no free spot: the brackets alone mark it
            placed.append(rect)
            draw.rounded_rectangle((px, py, px + lw + dw + 30, py + 28), 8,
                                   fill=(40, 30, 10) if hot else (10, 14, 22))
            draw.text((px + 10, py + 3), label, font=self.f["label"], fill=AMBER if hot else TEXT)
            draw.text((px + 20 + lw, py + 3), dist, font=self.f["dist"], fill=AMBER if hot else colour)
        hot = [by_name[n] for n in (speech["refs"] if speech else []) if n in by_name]
        if len(hot) >= 2:
            a, b = hot[0], hot[1]
            ba, bb = self._scale(a.bbox, CAM), self._scale(b.bbox, CAM)
            ca = ((ba[0] + ba[2]) / 2, (ba[1] + ba[3]) / 2)
            cb = ((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2)
            draw.line((ca, cb), fill=AMBER, width=3)
            for c in (ca, cb):
                draw.ellipse((c[0] - 7, c[1] - 7, c[0] + 7, c[1] + 7), fill=AMBER)
            label = snap.pair_relations.get(frozenset((a.name, b.name)))
            text = RELATION_CHIP.get(label, "")
            if a.has_depth and b.has_depth:
                gap = float(np.linalg.norm(a.position - b.position))
                text = f"{text} · {gap:.1f} m apart" if text else f"{gap:.1f} m apart"
            if text:
                mx, my = (ca[0] + cb[0]) / 2, (ca[1] + cb[1]) / 2
                tw = draw.textlength(text, font=self.f["label"])
                chip(draw, (mx - tw / 2 - 12, my - 17), text, self.f["label"], (20, 14, 0), AMBER, pad=(12, 6))
        return canvas

    def found_overlay(self, canvas, draw, hit, t):
        """The object a search found: in the live view if it is current, else as an inset of that view."""
        dist = f" · {hit['distance']:.1f} m" if hit["distance"] is not None else ""
        text = f"found: {hit['query']}{dist}"
        age = t - hit["captured"]
        if age < 1.5:
            box = self._scale(hit["bbox"], CAM)
            dashed_rect(draw, box, AMBER, 4)
            chip(draw, (box[0], max(CAM[1] + 6, box[1] - 36)), text, self.f["label"], (20, 14, 0), AMBER)
            return
        fi = latest(self.frame_times, hit["captured"])
        k = self.frames[max(fi, 0)]["frame"]
        inset_w, inset_h = 384, 288
        img = cv2.resize(enhance(cv2.imread(str(self.seq / "rgb" / f"{k:06d}.jpg"))), (inset_w, inset_h))
        x, y = CAM[0] + CAM[2] - inset_w - 18, CAM[1] + 18
        draw.rounded_rectangle((x - 4, y - 4, x + inset_w + 4, y + inset_h + 40), 12, fill=(9, 12, 20))
        paste_rounded(canvas, Image.fromarray(img[:, :, ::-1]), (x, y), radius=10)
        b = hit["bbox"]
        sx, sy = inset_w / 640, inset_h / 480
        dashed_rect(draw, (x + b[0] * sx, y + b[1] * sy, x + b[2] * sx, y + b[3] * sy), AMBER, 3)
        draw.text((x + 6, y + inset_h + 8), f"{text}  ·  seen {age:.0f} s ago", font=self.f["small"], fill=AMBER)

    def depth_panel(self, canvas, draw, depth, snap):
        x, y, w, h = DEPTH
        col = depth_colour(depth, (w, h))
        paste_rounded(canvas, Image.fromarray(col[:, :, ::-1]), (x, y))
        draw.rounded_rectangle((x, y, x + w, y + h), 14, outline=LINE, width=1)
        if snap:
            for o in snap.objects:
                brackets(draw, self._scale(o.bbox, DEPTH), (255, 255, 255), width=2, cap=14)
        sensor = self.meta.get("sensor")
        caption = f"DEPTH  ·  {sensor}" if sensor else "DEPTH"
        chip(draw, (x + 12, y + 12), caption, self.f["panel"], TEXT, (9, 12, 20))
        bar_y = y + h - 22
        for i in range(160):
            v = 1 - i / 159
            c = cv2.applyColorMap(np.array([[int(255 * v)]], np.uint8), cv2.COLORMAP_TURBO)[0, 0]
            draw.line((x + 14 + i, bar_y, x + 14 + i, bar_y + 8), fill=(int(c[2]), int(c[1]), int(c[0])))
        draw.text((x + 14, bar_y - 18), "0.5 m", font=self.f["small"], fill=TEXT)
        draw.text((x + 140, bar_y - 18), "5 m", font=self.f["small"], fill=TEXT)

    def cost_panel(self, draw, snap):
        x, y, w, h = COST
        rounded_panel(draw, COST)
        draw.text((x + 16, y + 14), "PER FRAME · MEDIAN", font=self.f["panel"], fill=MUTED)
        rows = (("detect", "Open-vocab detection"), ("depth", "3D geometry"), ("relations", "Relations"))
        for n, (key, name) in enumerate(rows):
            v = snap.timing.get(key) if snap else None
            yy = y + 48 + n * 84
            draw.text((x + 16, yy), name, font=self.f["small"], fill=MUTED)
            text = "--" if v is None else (f"{v:.0f} ms" if v >= 10 else f"{v:.1f} ms")
            draw.text((x + 16, yy + 22), text, font=self.f["cost"], fill=CYAN if key != "detect" else TEXT)
        engine = self.meta.get("relation_engine") or LATEST
        draw.text((x + 16, y + h - 52), f"{engine.upper()} engine", font=self.f["small"], fill=CYAN)
        draw.text((x + 16, y + h - 32), "spatial relations", font=self.f["small"], fill=CYAN)

    def radar(self, draw, snap, refs):
        x, y, w, h = RADAR
        rounded_panel(draw, RADAR)
        draw.text((x + 16, y + 14), "TOP-DOWN · METRIC POSITIONS", font=self.f["panel"], fill=MUTED)
        ox, oy = x + w / 2, y + h - 22
        scale = (h - 56) / 5.0
        half = math.radians(self.hfov)
        for r in range(1, 6):
            rr = r * scale
            draw.arc((ox - rr, oy - rr, ox + rr, oy + rr), 270 - math.degrees(half), 270 + math.degrees(half),
                     fill=LINE, width=1)
            draw.text((ox - rr * math.sin(half) - 34, oy - rr * math.cos(half) - 10), f"{r} m",
                      font=self.f["small"], fill=(90, 100, 120))
        for s in (-1, 1):
            draw.line((ox, oy, ox + s * 5 * scale * math.sin(half), oy - 5 * scale * math.cos(half)), fill=LINE)
        draw.polygon(((ox, oy - 10), (ox - 8, oy + 6), (ox + 8, oy + 6)), fill=TEXT)
        if not snap:
            return
        placed = []
        for o in sorted(snap.objects, key=lambda o: (o.name not in refs, o.distance)):
            if not o.has_depth:
                continue
            px, py = ox + o.position[0] * scale, oy - o.position[2] * scale
            hot = o.name in refs
            r = 8 if hot else 6
            if hot:
                draw.ellipse((px - 15, py - 15, px + 15, py + 15), outline=AMBER, width=2)
            draw.ellipse((px - r, py - r, px + r, py + r), fill=AMBER if hot else CYAN)
            tw = draw.textlength(o.label, font=self.f["small"])
            box = (px + 11, py - 10, px + 15 + tw, py + 9)
            if not any(box[0] < q[2] and q[0] < box[2] and box[1] < q[3] and q[1] < box[3] for q in placed):
                placed.append(box)
                draw.text((px + 12, py - 10), o.label, font=self.f["small"], fill=AMBER if hot else TEXT)

    def graph_panel(self, draw, snap):
        x, y, w, h = GRAPH
        rounded_panel(draw, GRAPH)
        draw.text((x + 16, y + 14), "SCENE GRAPH · STABLE RELATIONS", font=self.f["panel"], fill=MUTED)
        if snap:
            counts = f"{snap.n_objects} objects · {snap.n_relations} measured edges this frame"
            cw = draw.textlength(counts, font=self.f["small"])
            draw.text((x + w - 16 - cw, y + 14), counts, font=self.f["small"], fill=MUTED)
        rows = snap.relations if snap else []
        for n, (a, label, b, value) in enumerate(rows):
            yy = y + 46 + n * 32
            depth = label in DEPTH_RELATIONS
            draw.text((x + 16, yy), a, font=self.f["rel"], fill=TEXT)
            ax = x + 26 + draw.textlength(a, font=self.f["rel"])
            cwid, _ = chip(draw, (ax, yy + 2), RELATION_CHIP[label], self.f["relchip"],
                           (6, 20, 26) if depth else TEXT, CYAN if depth else (52, 60, 78), pad=(8, 5), radius=6)
            draw.text((ax + cwid + 10, yy), b, font=self.f["rel"], fill=TEXT)
            if value is not None:
                v = f"{value:.2f} m"
                vw = draw.textlength(v, font=self.f["mono"])
                draw.text((x + w - 16 - vw, yy + 2), v, font=self.f["mono"], fill=CYAN if depth else MUTED)

    def subtitles(self, draw, t, speech, question, thinking):
        x, y, w, h = SUBS
        rounded_panel(draw, SUBS, fill=(14, 18, 28))
        event, tag, colour = None, "", TEXT
        if speech and (not question or speech["t"] >= question["t"]):
            event, tag, colour = speech, "COGNITUS", AMBER
        elif question:
            event, tag, colour = question, "PERSON", TEXT
        if event is None and thinking:
            tw, _ = chip(draw, (x + 20, y + h / 2 - 14), "COGNITUS", self.f["subtag"], (20, 14, 0), AMBER,
                         pad=(10, 7))
            dots = "." * (1 + int(t * 3) % 3)
            draw.text((x + tw + 40, y + h / 2 - 17), f"{thinking}{dots}", font=self.f["sub2"], fill=MUTED)
            return
        if event is None:
            draw.ellipse((x + 22, y + h / 2 - 5, x + 32, y + h / 2 + 5), fill=CYAN)
            draw.text((x + 44, y + h / 2 - 11), "observing", font=self.f["small"], fill=MUTED)
            return
        tw, _ = chip(draw, (x + 20, y + h / 2 - 14), tag, self.f["subtag"], (20, 14, 0) if tag == "COGNITUS"
                     else BG, colour, pad=(10, 7))
        progress = min(1.0, (t - event["t"]) / max(0.4, 0.85 * event["duration"]))
        words = event["text"].split()
        shown = " ".join(words[: max(1, math.ceil(len(words) * progress))])
        max_w = w - tw - 330
        fnt = self.f["sub"]
        lines = [shown]
        if draw.textlength(shown, font=fnt) > max_w:
            fnt = self.f["sub2"]
            lines, line = [], ""
            for word in shown.split():
                trial = f"{line} {word}".strip()
                if draw.textlength(trial, font=fnt) > max_w and line:
                    lines.append(line)
                    line = word
                else:
                    line = trial
            lines.append(line)
            lines = lines[-2:]
        line_h = 30 if len(lines) > 1 else 0
        for n, line in enumerate(lines):
            draw.text((x + tw + 40, y + h / 2 - 19 - line_h / 2 + n * line_h + (4 if line_h else 0)), line,
                      font=fnt, fill=TEXT)
        if tag == "COGNITUS":
            model = event.get("model") or ""
            if model:
                where = WHERE.get(self.meta.get("llm_mode") or "", "")         # the recorded mode, never a guess
                thought = f" · thought {event['latency_s']:.1f} s" if event["latency_s"] > 0 else ""   # a first
                info = f"{event['kind']}{thought} · {model}{where}"            # sentence is said before the reply ends
            else:                                        # worded by the brain itself (a verdict, a place guess)
                info = f"{event['kind']} · from the measurements"
        else:
            info = "spoken question"
        iw = draw.textlength(info, font=self.f["small"])
        draw.text((x + w - 20 - iw, y + h / 2 - 9), info, font=self.f["small"], fill=MUTED)

    def title_card(self, canvas, t):
        alpha = 1.0 if t < 2.2 else max(0.0, 1 - (t - 2.2) / 1.0)
        card = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(card)
        tw = d.textlength(self.title, font=self.f["big"])
        d.text(((W - tw) / 2, H / 2 - 80), self.title, font=self.f["big"], fill=TEXT)
        sub = TITLE_SUB.get(self.meta.get("llm_mode") or "", TITLE_SUB[""])
        sw = d.textlength(sub, font=self.f["bigsub"])
        d.text(((W - sw) / 2, H / 2 + 10), sub, font=self.f["bigsub"], fill=MUTED)
        aw = d.textlength(AUTHORS, font=self.f["title"])
        d.text(((W - aw) / 2, H - 250), AUTHORS, font=self.f["title"], fill=TEXT)
        paste_logo(card, (W / 2, H - 200), 140, centred=True)
        return Image.blend(canvas, card, alpha)

    # -- audio
    def audio_track(self, out: Path, rate: int = 48000, voice=None) -> None:
        """The session's sound: the questions and the robot's sentences, each at its time (a sentence recorded
        without its sound synthesised again by ``voice``)."""
        n = int((self.duration + 0.5) * rate)
        track = np.zeros(n, np.float32)
        for e in self.speech + self.questions:
            if e.get("wav"):
                with wave.open(str(self.root / e["wav"]), "rb") as wav:
                    src_rate = wav.getframerate()
                    x = np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype(np.float32) / 32767
            elif e in self.speech and e.get("text") and voice is not None:
                said = voice.synthesize(e["text"])
                x, src_rate = said.samples.astype(np.float32), said.sample_rate
            else:
                continue
            g = math.gcd(rate, src_rate)
            x = resample_poly(x, rate // g, src_rate // g).astype(np.float32)
            s = int(e["t"] * rate)
            track[s: s + len(x)] += x[: max(0, n - s)] * (0.95 if e in self.speech else 0.85)
        pcm = (np.clip(track, -1, 1) * 32767).astype("<i2")
        with wave.open(str(out), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            wav.writeframes(pcm.tobytes())


def _local(path: Path, session_dir: Path) -> Path:
    """Map a path recorded inside the container (/workspace/...) to the repository checkout."""
    if path.exists() or not str(path).startswith("/workspace/"):
        return path
    return session_dir.resolve().parents[1] / path.relative_to("/workspace")


_R: Optional[Renderer] = None


def _init(session_dir, title):
    global _R
    _R = Renderer(Path(session_dir), title)


def _frame(i):
    return _R.render(i)


def render(session_dir: Path, out: Path, title: str = "", workers: int = 12, limit_s: Optional[float] = None,
           voice_path: Path = VOICE, effect: str = "subtle") -> Path:
    probe = Renderer(session_dir, title)
    total = int((limit_s or probe.duration) * FPS)
    out.parent.mkdir(parents=True, exist_ok=True)
    scratch = tempfile.TemporaryDirectory()          # session logs stay read-only
    audio = Path(scratch.name) / "mix.wav"
    voice = None
    if any(not e.get("wav") for e in probe.speech):  # recorded on the robot: its sentences without their sound
        from cognitus_voice.speech import Speaker
        voice = Speaker(str(voice_path), effect)
    probe.audio_track(audio, voice=voice)
    if voice is not None:
        voice.close()
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", str(audio), "-map", "0:v",
                           "-map", "1:a", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest",
                           "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    # frames are rendered in windows of a few per worker: a 1080p frame is 6 MB, and frames rendered faster than the
    # encoder takes them would pile up (the robot's memory, shared with the stack, ran out at 3.4 GB)
    window = 4 * workers
    with Pool(workers, initializer=_init, initargs=(str(session_dir), title)) as pool:
        for start in range(0, total, window):
            for buf in pool.imap(_frame, range(start, min(total, start + window))):
                ff.stdin.write(buf)
    ff.stdin.close()
    ff.wait()
    scratch.cleanup()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("session", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title", default="", help="defaults to the scenario title in the session")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=float, default=None, help="render only the first N seconds")
    ap.add_argument("--voice", type=Path, default=VOICE, help="the Piper voice for sentences recorded without sound")
    ap.add_argument("--effect", default="subtle", help="the robot effect of that voice (none, subtle, classic)")
    args = ap.parse_args()
    print(render(args.session, args.out, args.title, args.workers, args.limit, args.voice, args.effect))


if __name__ == "__main__":
    main()
