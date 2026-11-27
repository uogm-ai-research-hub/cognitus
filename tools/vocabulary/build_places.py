"""Count which kinds of object the robot's detector reports in which kind of room, on NYU Depth V2's labelled set.

    python tools/vocabulary/build_places.py --nyu nyu_depth_v2_labeled.mat [--detector models/yolo/yoloe-26s-seg-pf.pt]

Run on the robot (it runs the detector over 1,449 frames).  Every frame goes through the robot's own front end: the
prompt-free detector at the perception threshold, the non-object routing, an object found twice kept once, and the
kind (the name said for a label, ``vocabulary.py``).  The room is NYU's own scene type of the frame.  Written to
``src/cognitus_spatial/cognitus_spatial/data/place_objects.tsv``: one row per frame, scene, room and the kinds seen,
from which ``place.py`` estimates the room from the objects in view; the scene is kept so that a room estimate can be
evaluated without the frames of the scene it is tested on.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "src" / "cognitus_spatial" / "cognitus_spatial" / "data" / "place_objects.tsv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--nyu", required=True, type=Path, help="nyu_depth_v2_labeled.mat")
    ap.add_argument("--detector", default=str(REPO / "models" / "yolo" / "yoloe-26s-seg-pf.pt"))
    ap.add_argument("--confidence", type=float, default=0.25, help="the perception node's threshold")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()

    import h5py
    from cognitus_spatial import Detector
    from cognitus_spatial.detection import non_object_category, one_per_object
    from cognitus_spatial.vocabulary import vocabulary

    kind = vocabulary().spoken
    detector = Detector(a.detector, confidence=a.confidence)
    f = h5py.File(a.nyu, "r")
    text = lambda ref: "".join(map(chr, f[ref][:].ravel()))           # noqa: E731
    scenes = [text(r) for r in f["scenes"][0]]
    rooms = [text(r) for r in f["sceneTypes"][0]]
    rows = []
    for k in range(f["images"].shape[0]):
        rgb = np.array(f["images"][k]).transpose(2, 1, 0)
        detections = [d for d in detector(np.ascontiguousarray(rgb[:, :, ::-1]))
                      if non_object_category(d.label) is None]
        kinds = sorted({kind(d.label) for d in one_per_object(detections)})
        rows.append(f"{scenes[k]}\t{rooms[k]}\t{'|'.join(kinds)}\n")
        if k % 200 == 0:
            print(f"{k} / {len(rooms)}", flush=True)
    header = (f"# Kinds of object the robot's detector reports per frame of NYU Depth V2's labelled set, written by\n"
              f"# tools/vocabulary/build_places.py: nyu_depth_v2_labeled.mat sha256 {sha256(a.nyu)}, detector "
              f"{Path(a.detector).name} at confidence {a.confidence}.\n# scene\troom (NYU scene type)\tkinds seen\n")
    a.out.write_text(header + "".join(rows))
    print(f"{len(rows)} frames written to {a.out}")


if __name__ == "__main__":
    main()
