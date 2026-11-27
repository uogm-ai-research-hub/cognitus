"""Cut the rendered scene demos into one showcase video.

    PYTHONPATH=src/cognitus_sim python tools/studio/showcase.py --plan tools/studio/showcase.yaml \
        --out media/cognitus_showcase.mp4

The plan lists title cards and clips.  A clip is a time range of a rendered
scene demo, given either explicitly or as "the moment of utterance n" of the
scene's session, so every spoken line in the showcase is a line the system
produced in that run.  Title cards carry text only; nothing is put in the
robot's mouth.  Cards marked ``credits`` carry the authors and the
university logo.  A quiet ambient bed, synthesised here, runs under the whole
cut and dips while anyone speaks.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import List

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

from brand import AUTHORS, paste_logo
from cognitus_sim.session import answered_question

W, H, FPS, RATE = 1920, 1080, 30, 48000
FONTS = Path(__file__).parent / "fonts"
BG = (9, 12, 20)
TEXT = (236, 240, 246)
MUTED = (139, 150, 170)
CYAN = (61, 214, 245)
AMBER = (255, 181, 71)


def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / f"{name}.ttf"), size)


def run(cmd: List[str]) -> None:
    subprocess.run(cmd, check=True)


# ------------------------------------------------------------------ cards
def card_image(item: dict) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    kicker, title, lines = item.get("kicker", ""), item.get("title", ""), item.get("lines", [])
    big, mid, small = font("Inter-Bold", 76), font("Inter-Regular", 34), font("Inter-SemiBold", 24)
    y = H / 2 - 60 - 24 * len(lines)
    if kicker:
        kw = d.textlength(kicker.upper(), font=small)
        d.text(((W - kw) / 2, y - 70), kicker.upper(), font=small, fill=AMBER)
    tw = d.textlength(title, font=big)
    d.text(((W - tw) / 2, y), title, font=big, fill=TEXT)
    for n, line in enumerate(lines):
        lw = d.textlength(line, font=mid)
        d.text(((W - lw) / 2, y + 120 + n * 52), line, font=mid, fill=CYAN if line.startswith("·") else MUTED)
    if item.get("credits"):
        names = font("Inter-SemiBold", 34)
        nw = d.textlength(AUTHORS, font=names)
        d.text(((W - nw) / 2, H - 300), AUTHORS, font=names, fill=TEXT)
        paste_logo(img, (W / 2, H - 240), 160, centred=True)
    return img


def card_clip(item: dict, out: Path) -> None:
    png = out.with_suffix(".png")
    card_image(item).save(png)
    dur = float(item.get("duration", 4.0))
    run(["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-t", f"{dur}", "-i", str(png),
         "-f", "lavfi", "-t", f"{dur}", "-i", f"anullsrc=r={RATE}:cl=mono",
         "-vf", f"fps={FPS},format=yuv420p,fade=in:0:12,fade=out:st={dur - 0.4}:d=0.4",
         "-c:v", "libx264", "-crf", "18", "-c:a", "aac", "-shortest", str(out)])


# ------------------------------------------------------------------ clips
def moment(session: Path, index: int, kind: str, pad: float) -> tuple:
    """Time range covering utterance ``index`` of ``kind`` (and the question it answers)."""
    speech = [json.loads(l) for l in (session / "speech.jsonl").read_text().splitlines() if l.strip()]
    chosen = [s for s in speech if kind in ("any", s["kind"])][index]
    start = chosen.get("t_request") or chosen["t"]
    if chosen["kind"] == "answer":
        questions = [json.loads(l) for l in (session / "questions.jsonl").read_text().splitlines() if l.strip()]
        q = answered_question(chosen, questions)
        if q:
            start = q["t"]
    return max(0.0, start - pad), chosen["t"] + chosen["duration"] + pad


def scene_clip(item: dict, out: Path) -> None:
    demo = Path(item["demo"])
    if "moment" in item:
        start, end = moment(Path(item["session"]), int(item["moment"]), item.get("kind", "any"),
                            float(item.get("pad", 0.6)))
    else:
        start, end = float(item["start"]), float(item["end"])
    dur = end - start
    run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(demo),
         "-vf", f"fps={FPS},format=yuv420p,fade=in:0:8,fade=out:st={dur - 0.3:.3f}:d=0.3",
         "-af", f"afade=in:d=0.15,afade=out:st={dur - 0.3:.3f}:d=0.3,aresample={RATE}",
         "-ac", "1", "-c:v", "libx264", "-crf", "18", "-c:a", "aac", str(out)])


# ------------------------------------------------------------------ music
def ambient_bed(seconds: float, voice: np.ndarray) -> np.ndarray:
    """A slow four-chord pad, ducked under speech."""
    t = np.arange(int(seconds * RATE)) / RATE
    chords = [(220.0, 261.63, 329.63, 392.0), (174.61, 220.0, 261.63, 329.63),
              (196.0, 246.94, 293.66, 392.0), (164.81, 196.0, 246.94, 329.63)]
    bar = 6.0
    out = np.zeros_like(t)
    for i, chord in enumerate(chords * int(math.ceil(seconds / bar / len(chords)) + 1)):
        s0 = i * bar
        if s0 > seconds:
            break
        mask = (t >= s0) & (t < s0 + bar + 2.0)
        tt = t[mask] - s0
        env = np.minimum(1.0, tt / 2.0) * np.exp(-np.maximum(0.0, tt - bar) / 0.8)
        for f in chord:
            out[mask] += env * (np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(2 * np.pi * 2 * f * tt + 0.7))
    out /= np.max(np.abs(out)) or 1.0
    level = np.convolve(np.abs(voice), np.ones(RATE // 5) / (RATE // 5), mode="same")
    duck = np.where(level > 0.01, 0.35, 1.0)
    duck = np.convolve(duck, np.ones(RATE // 2) / (RATE // 2), mode="same")
    return (0.07 * out * duck).astype(np.float32)


def read_mono(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32767.0


def write_mono(path: Path, x: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def build(plan: dict, out: Path) -> Path:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        parts = []
        for n, item in enumerate(plan["sequence"]):
            part = tmp / f"part_{n:02d}.mp4"
            (card_clip if item["type"] == "card" else scene_clip)(item, part)
            parts.append(part)
        listing = tmp / "parts.txt"
        listing.write_text("".join(f"file '{p}'\n" for p in parts))
        joined = tmp / "joined.mp4"
        run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
             "-c", "copy", str(joined)])
        voice_wav = tmp / "voice.wav"
        run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(joined), "-ac", "1", "-ar", str(RATE), str(voice_wav)])
        voice = read_mono(voice_wav)
        mix = voice + ambient_bed(len(voice) / RATE, voice)[: len(voice)]
        mix_wav = tmp / "mix.wav"
        write_mono(mix_wav, mix / max(1.0, float(np.max(np.abs(mix)))))
        out.parent.mkdir(parents=True, exist_ok=True)
        run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(joined), "-i", str(mix_wav), "-map", "0:v",
             "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(out)])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    print(build(yaml.safe_load(args.plan.read_text()), args.out))


if __name__ == "__main__":
    main()
