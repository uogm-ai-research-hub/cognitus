"""The episode frames of AbstainEQA's EM-EQA items as the benchmark gives them, checked against its frame indices, and
kept as the answering models receive them (experiment E1 of ``papers/04-measurement-grounded-abstention``).

    python3 tools/answerability/openeqa_frames.py extract <scannet root> <QA dir> <frames dir> [--workers 32]
    python3 tools/answerability/openeqa_frames.py check <QA dir> <frames dir> [--scannet <root>] [--out check.json]
    python3 tools/answerability/openeqa_frames.py sent <QA dir> <frames dir> <out dir> [--workers 32]

**ScanNet: what OpenEQA writes** (github.com/facebookresearch/open-eqa, ``data/scannet/extract-frames.py`` and
``data/scannet/SensorData.py``, read 2026-11-16; AbstainEQA's ``data/Frames/scannet`` at commit b970eb9 is a
byte-identical copy).  Every ScanNet episode of the release, ``scannet-v0/<nnn>-scannet-<scene>``, gets the folder
``<frames dir>/scannet-v0/<nnn>-scannet-<scene>/``; the scene is the part of the folder name after its last ``-``, its
recording ``<scannet root>/scans/<scene>/<scene>.sens`` (or ``scans_test``).  The first ``--max-num-frames`` (600)
colour frames of the recording, every frame with no skip, are written as ``<index:06d>-rgb.png``: each frame's JPEG
blob decoded by ``imageio.imread`` (Pillow) at the recorded 1296 x 968, written losslessly; a file that exists is
skipped.  This is OpenEQA's ``--rgb-only`` mode (62 GB by its README), the frames the answering models read
(``vlm_answer.py``); depth and poses are read from the recordings themselves by the perception harness
(``tools/scenes/scannet_sens.py``).  Here the blob is decoded and written by Pillow directly (the library ``imageio``
calls), each file under a temporary name then renamed, so an interrupted run never leaves a truncated frame for a
rerun to skip.

**HM3D.**  OpenEQA renders its HM3D episodes with habitat-sim from one stored agent state per frame
(``data/hm3d/extract-frames.py``), and the frames are named ``<index:05d>-rgb.png`` under ``hm3d-v0/``; they are placed
in ``<frames dir>`` from outside this module.

**The check.**  The items' ``frame_list`` (AbstainEQA's README: indices of frames among the extracted RGB frames of the
episode; the frames annotators marked as holding the evidence or the reason to abstain) must point inside the episode's
frames.  Per episode: the frames are numbered 0, 1, 2 ... without a gap, a ScanNet episode holds the smaller of 600 and
its recording's frame count, and the largest index in any item's ``frame_list`` is below the number of frames.

**The frames as sent.**  ``sent`` keeps, per episode, every frame a model is given (the 20 that ``vlm_answer.uniform``
samples for an OpenAI-compatible server and the 15 it samples for Gemini) and every frame an item's ``frame_list``
names, each exactly as ``vlm_answer.png`` encodes it (512 pixels on the longer side, PNG), so that a later pass with
images needs neither the datasets nor this machine.  ``index.json`` beside them gives each episode's frame count and
the frames each back end samples.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scenes"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scannet_sens import JPEG, _read, header, read_header  # noqa: E402
from vlm_answer import Gemini, OpenAICompatible, episode_frames, png, uniform  # noqa: E402

MAX_FRAMES = 600                                  # extract-frames.py --max-num-frames default
SCANNET = "scannet-v0/"                           # the ScanNet episodes' folder in the release
SETS = ("unanswerable", "answerable")


def episodes(qa: Path, source: Optional[str] = None) -> Dict[str, List[List[int]]]:
    """The release's episodes (both sets; those whose folder starts with ``source``) with each item's
    ``frame_list``."""
    out: Dict[str, List[List[int]]] = {}
    for s in SETS:
        for item in json.loads((qa / f"emeqa_{s}.json").read_text()):
            if source is None or item["episode_history"].startswith(source):
                out.setdefault(item["episode_history"], []).append(item["frame_list"])
    return dict(sorted(out.items()))


def scene_of(episode: str) -> str:
    """``scannet-v0/002-scannet-scene0709_00`` -> ``scene0709_00`` (extract-frames.py, ``get_folder_to_scene``)."""
    return episode.split("/")[-1].split("-")[-1]


def recording(root: Path, scene: str) -> Path:
    """The scene's ``.sens`` (extract-frames.py, ``get_scene_path``); a file still being downloaded is not one."""
    for folder in ("scans", "scans_test"):
        path = root / folder / scene / f"{scene}.sens"
        if path.exists() and not path.with_name(path.name + ".part").exists():
            return path
    raise FileNotFoundError(f"{scene}: no complete .sens under {root}")


def extract(sens: Path, folder: Path, max_frames: int = MAX_FRAMES) -> int:
    """Write the recording's first ``max_frames`` colour frames into ``folder``; the number of frames it holds."""
    folder.mkdir(parents=True, exist_ok=True)
    with open(sens, "rb") as f:
        h = read_header(f)
        if h.colour_codec != JPEG:
            raise ValueError(f"{sens}: colour codec {h.colour_codec}")
        count = min(max_frames, h.frames)
        for index in range(count):
            f.seek(16 * 4 + 2 * 8, 1)                      # camera_to_world, the two time stamps
            colour_bytes, depth_bytes = _read(f, "<2Q")
            out = folder / f"{index:06d}-rgb.png"
            if out.exists():
                f.seek(colour_bytes + depth_bytes, 1)
                continue
            blob = f.read(colour_bytes)
            f.seek(depth_bytes, 1)
            tmp = out.with_name(out.name + ".tmp")
            with Image.open(BytesIO(blob)) as image:
                image.save(tmp, format="PNG")
            os.replace(tmp, out)
    return count


def _extract_one(job) -> tuple:
    root, frames, episode = job
    try:
        return episode, extract(recording(root, scene_of(episode)), frames / episode), None
    except Exception as exc:          # a missing or truncated recording: reported, the other episodes go on
        return episode, None, f"{type(exc).__name__}: {exc}"


def check(qa: Path, frames: Path, scannet: Optional[Path] = None) -> dict:
    """Per episode: the frames found, whether they are numbered without a gap, the count a ScanNet recording gives,
    the largest index the items use and how many items point past the frames."""
    rows, problems = {}, []
    for episode, lists in episodes(qa).items():
        folder = frames / episode
        names = sorted(p.name for p in folder.glob("*-rgb.png")) if folder.is_dir() else []
        row = {"frames": len(names), "gapless": [int(n.split("-")[0]) for n in names] == list(range(len(names))),
               "largest_index": max(max(f) for f in lists),
               "items_past_end": sum(max(f) >= len(names) for f in lists)}
        if scannet is not None and episode.startswith(SCANNET):
            try:
                row["recording_frames"] = header(recording(scannet, scene_of(episode))).frames
            except FileNotFoundError:
                row["recording_frames"] = None
            row["complete"] = row["recording_frames"] is not None and row["gapless"] and (
                len(names) == min(MAX_FRAMES, row["recording_frames"]))
        else:
            row["complete"] = bool(names) and row["gapless"]
        rows[episode] = row
        if not row["complete"] or row["items_past_end"]:
            problems.append(episode)
    return {"episodes": len(rows), "complete": sum(r["complete"] for r in rows.values()),
            "items_past_end": sum(r["items_past_end"] for r in rows.values()), "problems": problems, "rows": rows}


def _send_one(job) -> tuple:
    frames, out, episode, lists = job
    folder = frames / episode
    if not folder.is_dir():
        return episode, None
    names = episode_frames(str(folder))
    sampled = {backend.__name__: [names[i] for i in uniform(len(names), backend.num_frames)]
               for backend in (OpenAICompatible, Gemini)}
    wanted = {n for chosen in sampled.values() for n in chosen} | {names[i] for f in lists for i in f
                                                                   if i < len(names)}
    (out / episode).mkdir(parents=True, exist_ok=True)
    for name in sorted(wanted):
        target = out / episode / name
        if not target.exists():
            tmp = target.with_name(name + ".tmp")
            try:
                tmp.write_bytes(png(str(folder / name)))
            except OSError as exc:        # an unreadable frame: reported, the other episodes go on
                return episode, {"error": f"{name}: {exc}"}
            os.replace(tmp, target)
    return episode, {"frames": len(names), "sampled": sampled, "kept": len(wanted)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    e = sub.add_parser("extract", help="ScanNet episodes from their recordings")
    e.add_argument("scannet", type=Path, help="ScanNet root holding scans/<scene>/<scene>.sens")
    c = sub.add_parser("check")
    s = sub.add_parser("sent", help="the frames as the models receive them")
    for p in (e, c, s):
        p.add_argument("qa", type=Path, help="folder with emeqa_unanswerable.json and emeqa_answerable.json")
        p.add_argument("frames", type=Path, help="the frames' root (episode folders scannet-v0/..., hm3d-v0/...)")
    s.add_argument("out", type=Path)
    for p in (e, s):
        p.add_argument("--workers", type=int, default=32)
    c.add_argument("--scannet", type=Path, default=None)
    c.add_argument("--out", type=Path, default=None, help="where to write the per-episode JSON")
    args = ap.parse_args(argv)
    if args.command == "extract":
        jobs = [(args.scannet, args.frames, e) for e in episodes(args.qa, SCANNET)]
        failed = 0
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for episode, count, error in pool.map(_extract_one, jobs):
                failed += error is not None
                print(f"{episode}: {count} frames" if error is None else f"{episode}: FAILED {error}", flush=True)
        print(f"{len(jobs) - failed} of {len(jobs)} episodes extracted")
    elif args.command == "sent":
        jobs = [(args.frames, args.out, e, lists) for e, lists in episodes(args.qa).items()]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            index = {e: row for e, row in pool.map(_send_one, jobs) if row is not None}
        for episode in [e for e, row in index.items() if "error" in row]:
            print(f"{episode}: FAILED {index.pop(episode)['error']}", flush=True)
        (args.out / "index.json").write_text(json.dumps(index, indent=1) + "\n")
        print(f"{len(index)} of {len(jobs)} episodes, {sum(r['kept'] for r in index.values())} frames in {args.out}")
    else:
        result = check(args.qa, args.frames, args.scannet)
        for episode in result["problems"]:
            print(episode, result["rows"][episode])
        print(f"{result['complete']} of {result['episodes']} episodes complete; "
              f"{result['items_past_end']} items index past the episode's frames")
        if args.out:
            args.out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
