"""ScanNet scans through the robot's detector, perception chain and tracker, every detection written with the depth
quality flag the product gives it and the track the robot's tracker puts it in: the detections that ``run_oracle.py``
reads (experiment E1 of ``papers/05-hierarchical-object-naming``) and the tracks of experiment E2.
Heavy: run it on a GPU machine.

    python tools/track_naming/detect_scannet.py <out dir> <scene dir>... [--stride 10] [--top 5]
        [--profile scannet_structure] [--workers 1] [--models models] [--config perception.yaml]

**The frames.**  Each scene folder holds ScanNet's ``<scene>.sens``; it is read by ``tools/scenes/scannet_sens.py``
(colour at 1296 x 968, depth registered to it in metres) at frames 0, ``--stride``, 2 ``--stride`` ...  The stride is
10 (3 Hz at ScanNet's 30 Hz), every 10th frame as Open-YOLO 3D runs ScanNet200 (arXiv 2406.02548, Section 4.1).  A
scene whose ``.sens`` is still downloading (a ``<scene>.sens.part`` beside it, or no ``.sens``) is left for a later
run.

**The chain.**  The detector, relation engine and sensor profile are configured as the robot's perception is, from its
own configuration file (``--config``, the container's ``/models`` read from ``--models``; ``run_scenes.perception``):
prompt-free YOLOE-26s at confidence 0.25 and image size 640, srm-v4, and the profile ``scannet_structure``
(``cognitus_spatial.profiles``: the Structure Sensor's depth trusted from 0.3 to 3.5 m).  Each frame goes through
``SpatialPipeline.process`` with the camera's own matrix, then through the robot's tracker
(``cognitus_spatial.tracking.ObjectTracker``, with the limits of the same configuration file) moved by the camera's
image motion (``ego_motion.ImageShift``), as the robot's perception runs a recorded scene (``perception_node``: a
fresh tracker and image motion for each new scene, ``_clear``; ``tracker.update(frame, ego.update(bgr))`` after the
pipeline, ``_on_rgbd``).  The frames' stamps are the frame numbers over ScanNet's 30 Hz.  The pipeline itself keeps
nothing from one frame to the next (the intrinsics are set from each frame, the gravity is estimated from each
frame's depth), so one pipeline per worker serves every scene; the tracker and the image motion are built per
scene.

**What is written.**  ``<out dir>/<scene>.jsonl``, one line per object the pipeline keeps in a frame (names that are not
objects routed out, an object found twice kept once, masks left empty dropped: ``SceneFrame.detections``), in the
format ``run_oracle.py`` reads: ``frame`` (the recording's frame number), ``label``, ``confidence``, ``bbox`` (x0, y0,
x1, y1 in the colour image's pixels), ``q`` (the object's depth quality flag from the pipeline: ``KNOWN``, ``NOISY`` or
``UNKNOWN``), ``mask`` (a compressed COCO run-length encoding, ``pycocotools.mask.encode``) and ``scores``, the
detector's ``--top`` best classes for the box with their scores (:class:`TopClasses`); then ``track``, the tracker's
id for the object, and ``track_label``, the name the tracker gives the track once it has confirmed it (its committed
label, :class:`~cognitus_spatial.tracking.LabelBelief`; ``null`` before); then what else the tracker reads from the
object, so that it can be replayed without the pipeline: ``position`` (its centroid in the camera's optical frame,
``SceneObject.position``) and ``size_m`` (its metric width and height), ``null`` where not measured.  Beside it,
``<scene>.frames.json``: the image ``size`` and, for every frame read (``frames``), the camera's image motion since
the previous one (``shift``, pixels).  ``run_oracle`` passes the lines through the same front end again
(``detection.relation_objects``), which leaves them as they are.  A scene is written to ``<scene>.jsonl.part`` and
renamed when complete, so a stopped run goes on where it stopped; ``<out dir>/settings.json`` records the run's
settings.  ``--workers`` runs that many scenes at once, each worker with its own detector on the GPU (the product's
detector takes one image per call) and ``--threads`` CPU threads.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
STRIDE = 10                      # every 10th frame (Open-YOLO 3D's protocol on ScanNet200)
TOP = 5                          # classes kept per box


class TopClasses:
    """The detector's best classes for each box it returns, read from the same forward pass.

    The product's :class:`~cognitus_spatial.detection.Detector` keeps each box's best class.  The prompt-free YOLOE-26s
    runs through ultralytics' non-maximum suppression (8.4, ``utils/nms.non_max_suppression``, called by
    ``models/yolo/detect/predict.DetectionPredictor.postprocess``; the model's head is not end-to-end): over the
    anchors' sigmoid class scores, each anchor's best class and score, class-agnostic suppression (the product predicts
    with ``agnostic_nms``), the kept boxes in descending order of score; the segmentation predictor then drops boxes
    whose mask came out empty.  Within the process, this class has the suppression also return the anchors it kept
    (its own ``return_idxs``, which changes nothing else) and keeps each kept anchor's ``k`` best class scores;
    :meth:`of` matches the detector's boxes to those anchors in order by class and score, which are the same numbers.
    The detector's own call is left unchanged."""

    def __init__(self, detector, k: int = TOP):
        from ultralytics.utils import nms

        detector.load()
        self.names = detector._model.names
        self.k = int(k)
        self.rows: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None
        original = nms.non_max_suppression

        def capture(prediction, *args, **kwargs):
            if kwargs.get("end2end"):
                raise RuntimeError("an end-to-end head gives no class scores per box")
            asked = kwargs.get("return_idxs", False)
            output, kept = original(prediction, *args, **{**kwargs, "return_idxs": True})
            scores = prediction[0] if isinstance(prediction, (list, tuple)) else prediction
            nc = kwargs.get("nc") or scores.shape[1] - 4
            per_box = scores[0, 4:4 + nc][:, kept[0].long()].T                 # boxes x classes
            best, classes = per_box.topk(min(self.k, nc), dim=-1)
            self.rows = (output[0][:, 4].float().cpu().numpy(), output[0][:, 5].long().cpu().numpy(),
                         best.float().cpu().numpy(), classes.long().cpu().numpy())
            return (output, kept) if asked else output

        nms.non_max_suppression = capture

    def of(self, detections: Sequence) -> List[List[Tuple[str, float]]]:
        """``[[label, score], ...]`` for each of the detections the last call of the detector returned."""
        if not detections:
            return []
        if self.rows is None:
            raise RuntimeError("the detector ran without passing the suppression")
        conf, labels, best, classes = self.rows
        out, row = [], 0
        for d in detections:
            while row < len(conf) and not (self.names[int(labels[row])] == d.label
                                           and float(conf[row]) == d.confidence):
                row += 1
            if row == len(conf):
                raise RuntimeError(f"no selected anchor carries {d.label} at {d.confidence}")
            out.append([(str(self.names[int(c)]), float(s)) for c, s in zip(classes[row], best[row])])
            row += 1
        return out


class Detections:
    """The detector's boxes as the pipeline asks for them, each with its best classes (:class:`TopClasses`)."""

    def __init__(self, detector, k: int = TOP):
        self.detector = detector
        self.top = TopClasses(detector, k)
        self.scores: Dict[Tuple[str, Tuple[float, ...]], List[Tuple[str, float]]] = {}

    def __call__(self, bgr: np.ndarray) -> list:
        found = self.detector(bgr)
        self.scores = {(d.label, d.bbox): s for d, s in zip(found, self.top.of(found))}
        return found

    def __getattr__(self, name):
        return getattr(self.detector, name)


def encode_mask(mask: np.ndarray) -> dict:
    """A boolean mask as a compressed COCO run-length encoding (``{"size": [h, w], "counts": str}``)."""
    from pycocotools import mask as coco

    rle = coco.encode(np.asfortranarray(mask.astype(np.uint8)))
    return {"size": [int(v) for v in rle["size"]], "counts": rle["counts"].decode("ascii")}


def _finite(values: Sequence[float]) -> List[Optional[float]]:
    return [float(v) if np.isfinite(v) else None for v in values]


def detection_line(frame: int, label: str, confidence: float, bbox: Sequence[float], quality: str, mask: np.ndarray,
                   scores: Sequence[Tuple[str, float]], track: int, track_label: Optional[str],
                   position: Sequence[float], size: Sequence[float]) -> dict:
    """One line of a scene's detections file (module description)."""
    return {"frame": int(frame), "label": label, "confidence": float(confidence),
            "bbox": [float(v) for v in bbox], "q": quality, "mask": encode_mask(mask),
            "scores": [[str(a), float(b)] for a, b in scores], "track": int(track), "track_label": track_label,
            "position": _finite(position), "size_m": _finite(size)}


def frame_lines(pipeline, source: Detections, tracker, shift: Tuple[float, float], f) -> List[dict]:
    """The lines of one recorded frame (:class:`rgbd.RGBDFrame`) through the pipeline and the scene's tracker, moved
    by the camera's image motion ``shift`` since the previous frame."""
    pipeline.set_intrinsics(f.camera_matrix)
    frame = pipeline.process(f.bgr, f.depth_m, stamp=f.stamp)
    tracker.update(frame, shift)
    return [detection_line(f.index, d.label, d.confidence, d.bbox, obj.features.q.value, d.mask,
                           source.scores[(d.label, d.bbox)], obj.track_id, obj.label if obj.confirmed else None,
                           obj.position, obj.size_m)
            for obj, d in zip(frame.objects, frame.detections)]


def ready(scene_dir: Path) -> bool:
    """Whether the scene's recording has finished downloading."""
    sens = scene_dir / f"{scene_dir.name}.sens"
    return sens.exists() and not sens.with_name(sens.name + ".part").exists()


# ---------------------------------------------------------------------------------------------- the run
_worker: dict = {}


def _start(config: Path, models: Path, profile: str, top: int, threads: int) -> None:
    """A worker's detector and pipeline, built once, and the tracker's limits."""
    import cv2
    import torch
    sys.path.insert(0, str(REPO / "tools" / "answerability"))
    from run_scenes import perception                    # puts tools/scenes on the path: scannet_sens reads the .sens
    from scannet_sens import frames

    from cognitus_spatial.ego_motion import ImageShift
    from cognitus_spatial.tracking import ObjectTracker

    torch.set_num_threads(threads)
    cv2.setNumThreads(threads)
    detector, relation_engine, tracking = perception(config, models, profile)
    source = Detections(detector, top)
    _worker.update(pipeline=relation_engine.pipeline(profile, source), source=source, frames=frames,
                   tracker=lambda: ObjectTracker(tracking), ego=ImageShift)


def _scene(job: Tuple[Path, Path, int]) -> str:
    scene_dir, out, stride = job
    started = time.perf_counter()
    part = out / f"{scene_dir.name}.jsonl.part"
    lines = 0
    tracker, ego = _worker["tracker"](), _worker["ego"]()          # a new scene: a fresh tracker and image motion
    shifts: Dict[int, Tuple[float, float]] = {}
    size = None
    with open(part, "w") as f:
        for frame in _worker["frames"](scene_dir / f"{scene_dir.name}.sens", stride=stride):
            shifts[frame.index] = ego.update(frame.bgr)
            size = frame.bgr.shape[1::-1]
            for line in frame_lines(_worker["pipeline"], _worker["source"], tracker, shifts[frame.index], frame):
                f.write(json.dumps(line) + "\n")
                lines += 1
    (out / f"{scene_dir.name}.frames.json").write_text(json.dumps(
        {"size": [int(v) for v in size], "frames": list(shifts), "shift": [list(s) for s in shifts.values()]}))
    part.rename(out / f"{scene_dir.name}.jsonl")
    count = len(shifts)
    seconds = time.perf_counter() - started
    return f"{scene_dir.name}: {count} frames, {lines} detections, {seconds:.0f} s ({count / seconds:.1f} frames/s)"


def settings(a: argparse.Namespace) -> dict:
    """The run's settings as the robot's configuration gives them."""
    import torch
    import ultralytics
    import yaml

    cfg = yaml.safe_load(a.config.read_text())["perception"]["ros__parameters"]
    return {"detector": cfg["detector"], "relation_engine": cfg["relation_engine"], "tracker": cfg["tracker"],
            "profile": a.profile, "stride": a.stride, "top": a.top, "ultralytics": ultralytics.__version__,
            "torch": torch.__version__, "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}


def parse(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("out", type=Path)
    p.add_argument("scenes", nargs="+", type=Path)
    p.add_argument("--stride", type=int, default=STRIDE)
    p.add_argument("--top", type=int, default=TOP, help="the detector's best classes kept per box")
    p.add_argument("--profile", default="scannet_structure")
    p.add_argument("--workers", type=int, default=1, help="scenes run at once, each with its own detector")
    p.add_argument("--threads", type=int, default=2, help="CPU threads of PyTorch and OpenCV per worker")
    p.add_argument("--models", type=Path, default=REPO / "models")
    p.add_argument("--config", type=Path, default=REPO / "src/cognitus_perception/config/perception.yaml")
    return p.parse_args(argv)


def main(argv: Optional[Iterable[str]] = None) -> None:
    a = parse(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "settings.json").write_text(json.dumps(settings(a), indent=1) + "\n")
    todo = [s for s in a.scenes if not (a.out / f"{s.name}.jsonl").exists()]
    waiting = [s.name for s in todo if not ready(s)]
    todo = [s for s in todo if ready(s)]
    print(f"{len(a.scenes) - len(todo) - len(waiting)} scenes done, {len(todo)} to run, {len(waiting)} still "
          f"downloading", flush=True)
    init = (a.config, a.models, a.profile, a.top, a.threads)
    jobs = [(s, a.out, a.stride) for s in todo]
    if a.workers == 1:
        _start(*init)
        for job in jobs:
            print(_scene(job), flush=True)
        return
    with mp.get_context("spawn").Pool(a.workers, initializer=_start, initargs=init) as pool:
        for message in pool.imap_unordered(_scene, jobs):
            print(message, flush=True)


if __name__ == "__main__":
    main()
