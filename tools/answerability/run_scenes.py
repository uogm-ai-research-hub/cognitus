"""Recorded RGB-D scenes through the robot's perception chain, each left as a scene state (part P2 of
``papers/04-measurement-grounded-abstention``).  Heavy: run it on the robot.

    python tools/answerability/run_scenes.py <nyu|arkitscenes|scannet|hm3d> <out dir> <scene dir>... --profile P
        --colour-table w2c.txt [--every-s 0.3] [--max-frames N] [--colour-root <dir>] [--models models]
        [--config <perception.yaml>]

Every scene is read by its dataset's reader (``tools/scenes``; a ScanNet scene is its folder, holding
``<scene>.sens``; an HM3D episode is its folder of depth and poses, its colour frames under ``--colour-root``), one
frame every ``--every-s`` seconds of recording (0.3 s: about the robot's perception rate),
among the recording's frames numbered below ``--max-frames`` when it is given (an OpenEQA ScanNet episode is the first
600 frames of its recording: github.com/facebookresearch/open-eqa, ``data/scannet/extract-frames.py``,
``--max-num-frames``, every frame), and goes through :class:`scene.SceneBuilder`: the detector, relation
engine and tracker configured as the robot's perception is, from its own configuration file (``--config``, the
container's ``/models`` read from ``--models``), with the sensor profile ``--profile``
(``cognitus_spatial.profiles``); the keyframes of the robot's named search are recorded at its spacing
(``search.every_s`` of the same file).  What the object map holds at the end, with those keyframes
(:func:`scene.scene_state`), is written to
``<out dir>/<scene>.json`` with the run's settings and its time, and the detector's labels to ``labels.txt``; a scene
already written is skipped, so a stopped run goes on where it stopped.  Questions are decided over these files
without running perception again.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(REPO / "tools" / "scenes"))
from cognitus_spatial.colour_names import ColourNames  # noqa: E402
from scene import SceneBuilder, scene_state  # noqa: E402


def reader(dataset: str, colour_root: Optional[Path] = None):
    if dataset == "nyu":
        from rgbd import nyu_frames
        return nyu_frames
    if dataset == "arkitscenes":
        from arkitscenes import frames
        return frames
    if dataset == "scannet":
        from scannet_sens import frames as sens_frames
        return lambda scene_dir, every_s: sens_frames(scene_dir / f"{scene_dir.name}.sens", every_s)
    if dataset == "hm3d":
        from hm3d import frames as episode_frames
        if colour_root is None:
            raise ValueError("an HM3D episode's colour frames are read from --colour-root")
        return lambda scene_dir, every_s: episode_frames(scene_dir, colour_root, every_s)
    raise ValueError(f"no reader for {dataset!r}")


def perception(config: Path, models: Path, profile: str):
    """``(detector, relation engine, tracking limits)`` as the robot's perception is configured: its own configuration
    file ``config``, the container's ``/models`` read from ``models``, the sensor profile ``profile``."""
    from cognitus_spatial import Detector, engine
    from cognitus_spatial.profiles import tracking

    cfg = yaml.safe_load(config.read_text())["perception"]["ros__parameters"]
    model = str(cfg["detector"]["model"]).replace("/models", str(models), 1)
    detector = Detector(model, confidence=cfg["detector"]["confidence"], image_size=cfg["detector"]["image_size"],
                        device=cfg["detector"]["device"])
    return detector, engine(cfg["relation_engine"]), tracking(profile, **cfg["tracker"])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset", choices=("nyu", "arkitscenes", "scannet", "hm3d"))
    ap.add_argument("out", type=Path)
    ap.add_argument("scenes", nargs="+", type=Path)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--colour-table", type=Path, required=True)
    ap.add_argument("--every-s", type=float, default=0.3)
    ap.add_argument("--max-frames", type=int, help="only the recording's frames numbered below this")
    ap.add_argument("--colour-root", type=Path, help="HM3D: OpenEQA's released colour frames, a folder per episode")
    ap.add_argument("--models", type=Path, default=REPO / "models")
    ap.add_argument("--config", type=Path, default=REPO / "src/cognitus_perception/config/perception.yaml")
    args = ap.parse_args(argv)

    detector, relation_engine, track_config = perception(args.config, args.models, args.profile)
    keyframe_s = yaml.safe_load(args.config.read_text())["perception"]["ros__parameters"]["search"]["every_s"]
    names = ColourNames.read(args.colour_table)
    frames = reader(args.dataset, args.colour_root)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "labels.txt").write_text("\n".join(detector.labels) + "\n")     # what the questions are matched to
    for scene_dir in args.scenes:
        path = args.out / f"{scene_dir.name}.json"
        if path.exists():
            continue
        started = time.perf_counter()
        built = SceneBuilder(relation_engine.pipeline(args.profile, detector), track_config, names,
                             place=scene_dir.name, keyframe_s=keyframe_s)
        for frame in frames(scene_dir, args.every_s):
            if args.max_frames is not None and frame.index >= args.max_frames:
                break
            built.add(frame)
        state = scene_state(built)
        state.update(scene=scene_dir.name, dataset=args.dataset, profile=args.profile, engine=relation_engine.name,
                     detector=Path(detector.engine_path or detector.model_path).name, every_s=args.every_s,
                     seconds=round(time.perf_counter() - started, 1))
        if args.max_frames is not None:
            state["max_frames"] = args.max_frames
        path.write_text(json.dumps(state, indent=1) + "\n")
        print(f"{scene_dir.name}: {state['frames']} frames, {len(state['objects'])} objects, "
              f"{len(state['held'])} relations held, {state['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
