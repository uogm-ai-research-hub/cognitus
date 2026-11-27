"""Detection front end: one BGR frame in, a list of labelled boxes (with instance masks) out.

This is the only stage of the perception chain that runs a neural network.
Nothing downstream depends on which detector produced a box, so the module
only normalises the ``ultralytics`` output onto :class:`Detection`.

Model families, through the same call:

* **YOLOE prompt-free** (``yoloe-26s-seg-pf.pt``): instance masks for the
  4,585 object names built into the model, no word list to choose.  COGNITUS
  perceives with it continuously, so nothing in view is invisible to the
  robot for lack of a word;
* **YOLOE with text prompts** (``yoloe-*-seg.pt``): the same masks for
  names given at run time (a named search matches names to the prompt-free
  labels instead, :class:`~cognitus_spatial.grounding.ObjectFinder`);
* YOLO-World (boxes, open vocabulary) and closed-vocabulary YOLO (COCO):
  the detectors of the srm-v1 / srm-v2 baselines.

On the robot a fixed-name model runs as its TensorRT engine
(``<model stem>_fp16.engine`` next to the weights, built by
``tools/detector/build_detector_engine.py``), used whenever the file exists.  A
text-prompt model always runs its PyTorch weights: an engine would freeze its
vocabulary.
"""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def _non_objects() -> Dict[str, str]:
    path = Path(__file__).with_name("data") / "non_object_names.tsv"
    rows = (line.split("\t") for line in path.read_text().splitlines() if line and not line.startswith("#"))
    return {name.strip().lower(): category.strip() for name, category in rows}


# Names a detector may output that are not objects of the scene graph, with where they go (see the data file):
# place / place_generic (a room or a kind of place: logged as context; the room estimate comes from the objects, see
# place.py), structure (measured by the structure layer), material, abstract, image, part (context only).
NON_OBJECTS: Dict[str, str] = _non_objects()


def non_object_category(label: str) -> Optional[str]:
    """The category of a name that is not an object, or ``None`` for an object."""
    return NON_OBJECTS.get(label.strip().lower())


def _return_freed_heap() -> None:
    """Give memory that was freed back to the operating system.

    glibc keeps freed heap pages for reuse; after the MobileCLIP text encoder (a 0.6 GB TorchScript file read for one
    call) that is about 0.65 GB of resident memory the robot never uses again (measured on the LIMO Pro).
    """
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):   # not glibc: nothing to do
        pass


@dataclass(frozen=True)
class Detection:
    """A labelled axis-aligned box, ``(x_min, y_min, x_max, y_max)`` in pixels, with the instance mask (boolean,
    image size) when the detector has a segmentation head."""

    label: str
    confidence: float
    bbox: Tuple[float, float, float, float]
    mask: Optional[np.ndarray] = field(default=None, compare=False, repr=False)


# Two detections of one object: the smaller mask lies at least this much inside the larger.  On the demo scenes
# (813 frames, 2026-10-08) masks of the same kind or of a part and its whole either barely touch (two chairs side
# by side) or overlap 60-100 % (one table found as "kitchen table" and "table top"); objects of other kinds, which
# are never merged, overlap for real (a pillow on a couch).
SAME_OBJECT_OVERLAP = 0.6


def one_per_object(detections: Sequence[Detection], min_overlap: float = SAME_OBJECT_OVERLAP) -> List[Detection]:
    """The detections with each object found twice in one frame kept once: two masks of the same kind ("cocktail
    table" and "coffee table") or of a part and its whole ("table top" and "kitchen table", "lamp shade" and "lamp",
    see ``vocabulary.py``) that overlap by ``min_overlap`` of the smaller one.  The larger mask stays (the whole, for
    a part), with the higher confidence of the two.  A detection without a mask is kept as it is; the order of the
    detections is kept."""
    from .vocabulary import vocabulary

    v = vocabulary()
    areas = [float(d.mask.sum()) if d.mask is not None else 0.0 for d in detections]
    kept: List[int] = []
    merged: Dict[int, float] = {}                 # kept index -> its confidence after the merges
    for i in sorted(range(len(detections)), key=lambda k: -areas[k]):
        d = detections[i]
        into = None
        if d.mask is not None and areas[i] > 0:
            for k in kept:
                big = detections[k]
                if big.mask is None or not _boxes_meet(d.bbox, big.bbox):
                    continue
                if not (v.same_kind(d.label, big.label) or v.part_of(d.label, big.label)):
                    continue
                if _inside(d, big) >= min_overlap * areas[i]:
                    into = k
                    break
        if into is None:
            kept.append(i)
            merged[i] = d.confidence
        else:
            merged[into] = max(merged[into], d.confidence)
    out = []
    for i in sorted(kept):
        d = detections[i]
        out.append(d if merged[i] == d.confidence else Detection(d.label, merged[i], d.bbox, d.mask))
    return out


def relation_objects(detections: Sequence[Detection]) -> List[Detection]:
    """What the product's pipeline hands a relation engine from the detector: the names that are not objects routed
    out (:func:`non_object_category`), then each object found twice in the frame kept once (:func:`one_per_object`).
    The offline measurements of the engines read their stored detections through it."""
    return one_per_object([d for d in detections if non_object_category(d.label) is None])


def _boxes_meet(a: Tuple[float, ...], b: Tuple[float, ...]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _inside(small: Detection, big: Detection) -> float:
    """Pixels of ``small``'s mask that are also ``big``'s, counted in the boxes' common window only."""
    h, w = small.mask.shape[:2]
    x0 = max(0, int(max(small.bbox[0], big.bbox[0])))
    y0 = max(0, int(max(small.bbox[1], big.bbox[1])))
    x1 = min(w, int(np.ceil(min(small.bbox[2], big.bbox[2]))) + 1)
    y1 = min(h, int(np.ceil(min(small.bbox[3], big.bbox[3]))) + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float(np.count_nonzero(small.mask[y0:y1, x0:x1] & big.mask[y0:y1, x0:x1]))


class Detector:
    """Lazy-loading wrapper around an ``ultralytics`` model (its TensorRT engine when one was built, see above)."""

    def __init__(self, model: str = "yoloe-26s-seg-pf.pt", vocabulary: Optional[Sequence[str]] = None,
                 confidence: float = 0.2, iou: float = 0.5, image_size: int = 640,
                 device: str = "auto", max_detections: int = 40):
        self.model_path = model
        engine = os.path.splitext(model)[0] + "_fp16.engine"
        self.engine_path = engine if not self._takes_names(model) and os.path.exists(engine) else None
        self.vocabulary = list(vocabulary) if vocabulary else None
        self.confidence = float(confidence)
        self.iou = float(iou)
        self.image_size = int(image_size)
        self.device = device
        self.max_detections = int(max_detections)
        self._model = None
        self._embedding = {}         # YOLOE text prompts: phrase -> its text embedding, computed once

    @staticmethod
    def _takes_names(model: str) -> bool:
        name = os.path.basename(model).lower()
        return ("world" in name or "yoloe" in name) and "-pf" not in name

    @property
    def is_open_vocabulary(self) -> bool:
        """Whether names can be given at run time (YOLO-World, YOLOE with text prompts; not prompt-free YOLOE)."""
        return self._takes_names(self.model_path)

    @property
    def labels(self) -> List[str]:
        """Every name the detector can output."""
        self.load()
        names = self._model.names   # read once: before its first prediction an exported model loads itself for it
        return [str(names[k]) for k in sorted(names)]

    @property
    def has_masks(self) -> bool:
        """Whether the model returns instance masks (a ``-seg`` model)."""
        return "seg" in self.model_path.lower()

    def extend_vocabulary(self, phrases: Sequence[str]) -> List[str]:
        """Add object phrases to an open-vocabulary model; returns the ones that were new.

        Only the new phrases are embedded, and the phrases stay in the
        vocabulary afterwards.
        """
        if not self.is_open_vocabulary:
            raise ValueError(f"{self.model_path} has a fixed label set")
        new = [p for p in phrases if p not in (self.vocabulary or [])]
        if new:
            self.vocabulary = (self.vocabulary or []) + new
            if self._model is not None:
                self._set_classes()
        return new

    def _set_classes(self) -> None:
        """Give the model its vocabulary.  YOLOE: phrases not embedded yet go through the MobileCLIP text encoder,
        which is loaded for that call only (≈ 0.6 GB, handed back to the system afterwards); YOLO-World: its CLIP text
        encoder is dropped after use."""
        if "yoloe" in self.model_path.lower():
            import torch

            missing = [p for p in self.vocabulary if p not in self._embedding]
            if missing:
                # ultralytics looks the text encoder (mobileclip_blt.ts) up in the working directory: it is kept next
                # to the model so the robot needs no network (the node is single-threaded while it changes directory)
                cwd = os.getcwd()
                os.chdir(os.path.dirname(os.path.abspath(self.model_path)))
                try:
                    pe = self._model.get_text_pe(missing)
                finally:
                    os.chdir(cwd)
                self._embedding.update({p: pe[:, i:i + 1] for i, p in enumerate(missing)})
                _return_freed_heap()
            self._model.set_classes(self.vocabulary, torch.cat([self._embedding[p] for p in self.vocabulary], dim=1))
            return
        self._model.set_classes(self.vocabulary)
        if hasattr(self._model.model, "clip_model"):
            del self._model.model.clip_model

    def load(self) -> None:
        if self._model is not None:
            return
        from ultralytics import YOLO

        if self.device == "auto":
            import torch
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if self.engine_path:
            self._model = YOLO(self.engine_path, task="segment" if self.has_masks else "detect")
            return
        self._model = YOLO(self.model_path)
        if self.is_open_vocabulary and self.vocabulary:
            self._set_classes()

    @property
    def backend(self) -> str:
        return "tensorrt" if self.engine_path else "pytorch"

    def __call__(self, bgr: np.ndarray) -> List[Detection]:
        self.load()
        half = self.engine_path is None and str(self.device).startswith("cuda")
        result = self._model.predict(bgr, conf=self.confidence, iou=self.iou, imgsz=self.image_size,
                                     device=self.device, max_det=self.max_detections, half=half,
                                     agnostic_nms=True, retina_masks=self.has_masks, verbose=False)[0]
        names = result.names
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        masks = [None] * len(xyxy)
        if result.masks is not None:
            masks = list((result.masks.data > 0.5).cpu().numpy())     # thresholded where the masks are (GPU)
        return [Detection(str(names[c]), float(p), tuple(float(v) for v in b), m)
                for b, p, c, m in zip(xyxy, conf, cls, masks)]
