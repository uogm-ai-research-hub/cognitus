"""Promotional stills built from real frames of the rendered demos.

    python tools/studio/promo.py --demo media/demos/<scene>.mp4 --at <seconds> --out media/promo

Writes ``cover.png`` (1920x1080), ``social.png`` (1280x640, the GitHub
preview size), ``how_it_works.png`` and ``architecture.png``.  The pictures
inside come from a demo video, so they show actual output of the system.
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path
from typing import List, Tuple

from PIL import Image, ImageDraw

from brand import AMBER, AUTHORS, BG, CYAN, LINE, MUTED, PANEL, TEXT, font, paste_logo

# Regions of the 1920x1080 studio layout (see render.py).
CAMERA = (32, 92, 1184, 956)
DEPTH = (1216, 92, 1664, 428)
RADAR = (1216, 444, 1888, 696)
GRAPH = (1216, 712, 1888, 956)
SUBTITLE = (32, 972, 1888, 1056)


def grab(video: Path, at: float) -> Image.Image:
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "f.png"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{at}", "-i", str(video), "-frames:v", "1",
                        str(png)], check=True)
        return Image.open(png).convert("RGB")


def chip(d: ImageDraw.ImageDraw, xy: Tuple[float, float], text: str, fnt, fg, bg, pad=(16, 9)) -> float:
    l, t, r, b = d.textbbox((0, 0), text, font=fnt)
    w, h = r - l + 2 * pad[0], b - t + 2 * pad[1]
    d.rounded_rectangle((xy[0], xy[1], xy[0] + w, xy[1] + h), 10, fill=bg)
    d.text((xy[0] + pad[0] - l, xy[1] + pad[1] - t), text, font=fnt, fill=fg)
    return w


def cover(frame: Image.Image, size: Tuple[int, int]) -> Image.Image:
    w, h = size
    cam = frame.crop(CAMERA).resize((int(h * 1152 / 864), h))
    img = Image.new("RGB", size, BG)
    img.paste(cam, (w - cam.width, 0))
    shade = Image.new("L", size, 0)
    sd = ImageDraw.Draw(shade)
    solid, fade = 0.50 * w, 0.14 * w           # text side fully solid, then a soft edge into the image
    for x in range(w):
        sd.line((x, 0, x, h), fill=int(255 * max(0.0, min(1.0, (solid + fade - x) / fade))))
    img = Image.composite(Image.new("RGB", size, BG), img, shade)
    d = ImageDraw.Draw(img)
    s = h / 1080
    d.text((90 * s, 300 * s), "COGNITUS", font=font("Inter-Bold", int(120 * s)), fill=TEXT)
    d.text((96 * s, 450 * s), "A modular cognitive platform for robots", font=font("Inter-Regular", int(44 * s)),
           fill=TEXT)
    d.text((96 * s, 510 * s), "and autonomous systems on the edge.", font=font("Inter-Regular", int(44 * s)), fill=AMBER)
    x = 96 * s
    for text in ("perceive", "understand space", "remember", "converse", "act"):
        x += chip(d, (x, 620 * s), text, font("Inter-SemiBold", int(26 * s)), (6, 20, 26), CYAN) + 14 * s
    d.text((96 * s, 700 * s), "AgileX LIMO Pro · Jetson Orin Nano · ROS 2 · only text leaves the robot",
           font=font("Inter-Medium", int(26 * s)), fill=MUTED)
    d.text((96 * s, 840 * s), AUTHORS, font=font("Inter-SemiBold", int(28 * s)), fill=TEXT)
    paste_logo(img, (60 * s, 880 * s), int(150 * s))
    return img


def wrap(d: ImageDraw.ImageDraw, text: str, fnt, width: float) -> List[str]:
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if d.textlength(trial, font=fnt) > width and line:
            lines.append(line)
            line = word
        else:
            line = trial
    return lines + [line]


def how_it_works(frame: Image.Image) -> Image.Image:
    steps: List[Tuple[str, str, List[str], Tuple[int, int, int, int]]] = [
        ("1  SEE", "RGB-D camera and an open-vocabulary detector",
         ["thousands of object names, no word list", "TensorRT engine on the Orin GPU"], (32, 92, 1184, 956)),
        ("2  MEASURE", "Spatial relationship modelling (SRM v4)",
         ["3D position, floor and walls", "relations only where measured"], (1216, 92, 1888, 956)),
        ("3  REMEMBER", "Scene and episodic memory",
         ["stable identities and relations", "what was seen, where, and when"], (1216, 444, 1888, 696)),
        ("4  CONVERSE", "Voice on the robot, a language model in the cloud or on board",
         ["answers, searches, acts on requests", "every fact measured, never guessed"], (32, 560, 1888, 1056)),
    ]
    W, H = 2400, 1040
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((80, 60), "How COGNITUS works", font=font("Inter-Bold", 64), fill=TEXT)
    d.text((82, 150), "Every sentence the robot says is built from measurements of the scene.",
           font=font("Inter-Regular", 32), fill=MUTED)
    pw, gap, top = 520, 50, 240
    title_font, line_font = font("Inter-SemiBold", 28), font("Inter-Regular", 25)
    for n, (kicker, title, lines, region) in enumerate(steps):
        x = 80 + n * (pw + gap)
        d.rounded_rectangle((x, top, x + pw, H - 60), 22, fill=PANEL, outline=LINE)
        thumb = frame.crop(region)
        thumb.thumbnail((pw - 40, 330))
        img.paste(thumb, (x + (pw - thumb.width) // 2, top + 24 + (330 - thumb.height) // 2))
        y = top + 380
        d.text((x + 28, y), kicker, font=font("Inter-Bold", 26), fill=AMBER)
        y += 44
        for line in wrap(d, title, title_font, pw - 56):
            d.text((x + 28, y), line, font=title_font, fill=TEXT)
            y += 38
        y += 16
        for line in lines:
            d.text((x + 28, y), line, font=line_font, fill=CYAN if n == 1 else MUTED)
            y += 36
        if n < 3:
            ax = x + pw + 8
            d.polygon(((ax, top + 340), (ax + 34, top + 360), (ax, top + 380)), fill=AMBER)
    return img


def architecture() -> Image.Image:
    W, H = 2400, 1300
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    big, small = font("Inter-Bold", 30), font("Inter-Regular", 22)
    d.text((80, 50), "COGNITUS platform", font=font("Inter-Bold", 60), fill=TEXT)
    d.text((82, 130), "Versioned modules behind typed ROS 2 interfaces. The same nodes run on the robot and "
                      "in simulation.", font=font("Inter-Regular", 30), fill=MUTED)

    def box(x, y, w, h, title, version, lines, accent=TEXT, dashed=False):
        if dashed:
            for i in range(0, w, 24):
                d.line((x + i, y, x + min(i + 12, w), y), fill=LINE, width=2)
                d.line((x + i, y + h, x + min(i + 12, w), y + h), fill=LINE, width=2)
            for i in range(0, h, 24):
                d.line((x, y + i, x, y + min(i + 12, h)), fill=LINE, width=2)
                d.line((x + w, y + i, x + w, y + min(i + 12, h)), fill=LINE, width=2)
        else:
            d.rounded_rectangle((x, y, x + w, y + h), 18, fill=PANEL, outline=LINE, width=2)
        d.text((x + 24, y + 20), title, font=big, fill=accent)
        if version:
            vw = d.textlength(version, font=font("Inter-SemiBold", 20)) + 20
            chip(d, (x + w - vw - 20, y + 22), version, font("Inter-SemiBold", 20), BG, accent, pad=(10, 5))
        for k, line in enumerate(lines):
            d.text((x + 24, y + 70 + k * 32), line, font=small, fill=MUTED)

    def arrow(x0, y0, x1, y1, label=""):
        d.line((x0, y0, x1, y1), fill=AMBER, width=4)
        if abs(x1 - x0) >= abs(y1 - y0):
            s_ = 1 if x1 > x0 else -1
            d.polygon(((x1, y1), (x1 - 16 * s_, y1 - 9), (x1 - 16 * s_, y1 + 9)), fill=AMBER)
        else:
            s_ = 1 if y1 > y0 else -1
            d.polygon(((x1, y1), (x1 - 9, y1 - 16 * s_), (x1 + 9, y1 - 16 * s_)), fill=AMBER)
        if label:
            d.text(((x0 + x1) / 2 - d.textlength(label, font=small) / 2, min(y0, y1) - 34), label,
                   font=small, fill=TEXT)

    row = 230
    box(80, row, 330, 220, "Camera", "", ["robot: ORBBEC Dabai", "PC: recorded RGB-D", "same ROS 2 topics"])
    box(500, row, 470, 300, "Spatial perception", "SRM v4", ["open-vocabulary detection", "3D position, structure layer",
                                                             "measured relations, tracking",
                                                             "baselines: srm-v1 · srm-v2 · srm-v3"],
        accent=CYAN)
    box(1060, row, 400, 300, "Memory", "v3", ["scene memory", "object map of each place", "episodic log (SQLite)",
                                              "names: naming-v2"])
    box(1550, row, 400, 300, "Cognition", "v2", ["answers: answer-v2", "the model picks tools", "a gate in code checks",
                                                 "every call"], accent=AMBER)
    box(2040, row, 280, 300, "Voice", "v1", ["Piper TTS", "Whisper STT", "speaker, mic"])
    arrow(410, row + 110, 500, row + 110, "RGB-D")
    arrow(970, row + 110, 1060, row + 110, "scene graph")
    arrow(1460, row + 110, 1550, row + 110, "facts")
    arrow(1950, row + 110, 2040, row + 110, "speech")

    low = 640
    box(500, low, 470, 190, "Grounded search", "v1", ["find any named object", "in recent views, measured"], accent=CYAN)
    box(1060, low, 400, 190, "Language model", "", ["cloud (Gemini) or local (Qwen3)", "text only, measured facts"])
    box(1550, low, 400, 190, "Motion", "v2", ["Nav2, safety chain, exploring", "go to named objects"])
    arrow(735, row + 300, 735, low, "")
    arrow(1750, row + 300, 1750, low, "")                # requests pass the gate in code, never the model alone
    d.line((1600, row + 300, 1600, low - 40, 1260, low - 40), fill=AMBER, width=4)
    arrow(1260, low - 40, 1260, low, "")

    box(80, 900, 2240, 170, "Simulation and evaluation", "v1", ["virtual camera from recorded RGB-D · scenario "
        "people · session logs · offline replay · video studio · selectable module versions as baselines"])
    d.text((80, 1140), "Perception, memory, speech and motion run on the robot (AgileX LIMO Pro, Jetson Orin Nano 8 GB, "
                       "ROS 2); only text reaches the language model.",
           font=font("Inter-SemiBold", 28), fill=TEXT)
    d.text((80, 1190), "Each module version is defined by a documented method; new modules join through the same "
                       "interfaces.", font=font("Inter-Regular", 26), fill=MUTED)
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--demo", type=Path, required=True)
    ap.add_argument("--at", type=float, required=True, help="time of the demo frame to use")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frame = grab(args.demo, args.at)
    cover(frame, (1920, 1080)).save(args.out / "cover.png")
    cover(frame, (1280, 640)).save(args.out / "social.png")
    how_it_works(frame).save(args.out / "how_it_works.png")
    architecture().save(args.out / "architecture.png")
    print(args.out)


if __name__ == "__main__":
    main()
