"""srm-v4 against srm-v3 on the same frames: which decisions flip, and which change of srm-v4 flips them.

    python tools/srm_v4/compare.py fixture [--samples 20]
    python tools/srm_v4/compare.py detect <sequence dir> [...] --out <output_dir> [--every 1.0]
    python tools/srm_v4/compare.py frames <output_dir> --profile nyu_kinect [--changes ...] [--out report.json]

``fixture`` reads the srm-v3 parity frames (NYU Depth V2 with YOLOE-11s-seg masks; seconds, any machine).
``detect`` runs the product detector over sequences (a NYU Depth V2 raw scene converted by
``cognitus_sim.nyu_raw``, or the ``sequence`` folder of a Console recording from the robot's camera) every
``--every`` seconds of scene time and keeps every detection (heavy: on the robot); ``frames`` compares the engines on what ``detect`` kept, read through
the product's input stage (:func:`cognitus_spatial.detection.relation_objects`).  A recording's frames
are judged with the camera mount the robot measured with (its session meta's ``camera_mount``: the up direction and
the camera's height, as perception applies them), not the profile's assumed level mount.

For every frame: srm-v3, srm-v4 with every change, and srm-v3 plus one change at a time (``srm4.Options``), so
each flip is attributed to the change behind it.  Per run and label: facts gained (became TRUE), facts lost (TRUE
before), decisions that became UNKNOWN and UNKNOWNs resolved; the support edges whose deciding test changed (e.g.
``beneath -> floor``); the measured floor contacts by the objects' range (beyond 1.2 m the robot's grazing view
used to lose them); the flips among the relations the robot speaks (``memory.SALIENT_RELATIONS``); and a sample
of flipped pairs with the objects' names and the measured values, for a person to look at.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
SPOKEN = ("on", "attached_to", "occludes", "in_front_of", "behind", "near")


def fixture_frames() -> Iterator[Tuple[str, np.ndarray, np.ndarray, List[np.ndarray], list, List[str], tuple]]:
    sys.path.insert(0, str(REPO / "src/cognitus_spatial/test"))
    from test_srm_v3_parity import REFERENCE, frame_inputs
    for k in range(len(REFERENCE["frames"])):
        rec, depth, K, masks = frame_inputs(k)
        names = [f"object{i}" for i in range(len(masks))]
        yield f"fixture/{k}", depth, K, masks, rec["boxes"], names, ("nyu_kinect", {})


def detect(sequences: List[Path], out: Path, every_s: float, detector_path: str, confidence: float) -> None:
    import cv2

    from cognitus_spatial import INDOOR_VOCABULARY, Detector
    detector = Detector(detector_path, vocabulary=list(INDOOR_VOCABULARY), confidence=confidence)
    out.mkdir(parents=True, exist_ok=True)
    for seq in sequences:
        meta = json.loads((seq / "meta.json").read_text())
        name = seq.parent.name if seq.name == "sequence" else seq.name
        session = seq.parent / "meta.json"                # a recording's: the mount the robot measured with
        mount = (json.loads(session.read_text()).get("camera_mount") if seq.name == "sequence" and session.is_file()
                 else None) or {}
        mount = [mount[k] for k in ("pitch_deg", "roll_deg", "height_m")] if all(
            isinstance(mount.get(k), (int, float)) for k in ("pitch_deg", "roll_deg", "height_m")) else []
        due, kept = -1.0, 0
        for k, t in enumerate(meta["timestamps_s"]):
            if t < due:
                continue
            due = t + every_s
            bgr = cv2.imread(str(seq / "rgb" / f"{k:06d}.jpg"))
            raw = cv2.imread(str(seq / "depth" / f"{k:06d}.png"), cv2.IMREAD_UNCHANGED)
            if bgr is None or raw is None:
                continue
            dets = [d for d in detector(bgr) if d.mask is not None and d.mask.any()]
            np.savez_compressed(out / f"{name}_{k:06d}.npz", depth_mm=raw, K=np.array(meta["camera_matrix"]),
                                masks=np.array([np.packbits(d.mask) for d in dets]).reshape(len(dets), -1),
                                boxes=np.array([d.bbox for d in dets], float).reshape(-1, 4),
                                labels=np.array([d.label for d in dets]), conf=np.array([d.confidence for d in dets]),
                                shape=np.array(bgr.shape[:2]), sensor=np.array(meta.get("sensor") or ""), mount=np.array(mount, float))
            kept += 1
        print(f"{name}: {kept} frames", flush=True)


def stored_frames(folder: Path, profile: Optional[str]):
    from cognitus_spatial.detection import Detection, relation_objects
    from cognitus_spatial.gravity import mount_up
    from cognitus_spatial.mount import H0_MARGIN
    from cognitus_spatial.pipeline import depth_to_metres
    for path in sorted(folder.glob("*.npz")):
        f = np.load(path)
        if "conf" not in f.files:
            raise SystemExit(f"{path}: stored without confidences, which the input stage needs: run detect again")
        H, W = (int(v) for v in f["shape"])
        found = relation_objects([Detection(str(label), float(c), tuple(float(v) for v in box),
                                            np.unpackbits(m)[:H * W].reshape(H, W).astype(bool))
                                  for label, c, box, m in zip(f["labels"], f["conf"], f["boxes"], f["masks"])])
        sensor = str(f["sensor"])
        chosen = profile or ("limo_dabai" if "dabai" in sensor.lower() else "nyu_kinect")
        mount = f["mount"] if "mount" in f.files else np.zeros(0)
        overrides = {"mount_up": tuple(float(v) for v in mount_up(mount[0], mount[1])),
                     "camera_height_min": float(mount[2]) - H0_MARGIN} if len(mount) == 3 else {}
        yield path.stem, depth_to_metres(f["depth_mm"]), f["K"], [d.mask for d in found], \
            [list(d.bbox) for d in found], [d.label for d in found], (chosen, overrides)


def summarise(before, after, names: List[str], frame: str, samples: list) -> Dict[str, Dict[str, int]]:
    """Per label: gained / lost / unknown / resolved between two scenes; flipped pairs into ``samples``."""
    from cognitus_spatial.physical_relations import LABELS, SYMMETRIC, TRUE, UNKNOWN
    out: Dict[str, Dict[str, int]] = {}
    for label in LABELS:
        b, a = before.relations.state[label], after.relations.state[label]
        changed = np.argwhere(b != a)
        if label in SYMMETRIC:
            changed = changed[changed[:, 0] < changed[:, 1]]
        if not len(changed):
            continue
        c = Counter()
        for i, j in changed:
            sb, sa = int(b[i, j]), int(a[i, j])
            c["gained" if sa == TRUE else "lost" if sb == TRUE else "unknown" if sa == UNKNOWN else "resolved"] += 1
            samples.append({"frame": frame, "label": label, "a": names[i], "b": names[j], "before": sb, "after": sa,
                            "value_before": _round(before.relations.value[label][i, j]),
                            "value_after": _round(after.relations.value[label][i, j])})
        out[label] = dict(c)
    return out


def _round(v: float) -> Optional[float]:
    return round(float(v), 3) if np.isfinite(v) else None


def edge_changes(before, after) -> Counter:
    c = Counter()
    if before.forest is None or after.forest is None:
        return c
    for k in sorted(set(before.forest.edges) | set(after.forest.edges)):
        eb, ea = before.forest.edges.get(k), after.forest.edges.get(k)
        if eb is None or ea is None or (eb.holder, eb.type, eb.path) != (ea.holder, ea.type, ea.path):
            c[f"{eb.path if eb else '-'} -> {ea.path if ea else '-'}"] += 1
    return c


RANGE_BINS = ((0.0, 1.2, "< 1.2 m"), (1.2, 2.0, "1.2-2 m"), (2.0, float("inf"), ">= 2 m"))


def floor_contacts(scene) -> Counter:
    """Objects whose floor contact was measured (support test ground_contact), by their horizontal range."""
    c = Counter()
    if scene.forest is None:
        return c
    for i, o in enumerate(scene.objects):
        e = scene.forest.edges.get(i + 1)
        if o is None or e is None or e.path != "ground_contact" or not len(o.hrng):
            continue
        r = float(np.median(o.hrng))
        c[next(name for lo, hi, name in RANGE_BINS if lo <= r < hi)] += 1
    return c


def compare(frames, changes: List[str], n_samples: int) -> dict:
    from cognitus_spatial import srm3, srm4
    from cognitus_spatial.profiles import physical
    runs = {"srm-v4": srm4.Options()}
    base = srm4.Options.srm_v3()
    for change in changes:
        runs[f"+{change}"] = base.only(change, "core" if change == "points" else True)
    totals = {name: defaultdict(Counter) for name in runs}
    edges = {name: Counter() for name in runs}
    contacts = {name: Counter() for name in ["srm-v3", *runs]}
    samples: List[dict] = []
    timing = defaultdict(list)
    n = 0
    for frame, depth, K, masks, boxes, names, (profile, overrides) in frames:
        config = physical(profile, **overrides)
        t = time.perf_counter()
        v3 = srm3.analyse(depth, K, masks, boxes, config)
        timing["srm-v3"].append(time.perf_counter() - t)
        contacts["srm-v3"].update(floor_contacts(v3))
        for name, options in runs.items():
            t = time.perf_counter()
            scene = srm4.analyse(depth, K, masks, boxes, config, options=options)
            timing[name].append(time.perf_counter() - t)
            contacts[name].update(floor_contacts(scene))
            for label, c in summarise(v3, scene, names, frame, samples if name == "srm-v4" else []).items():
                totals[name][label].update(c)
            edges[name].update(edge_changes(v3, scene))
        n += 1
        print(f"{frame}: {len(masks)} objects", flush=True)
    random.Random(0).shuffle(samples)
    report = {"frames": n, "runs": {}}
    for name in runs:
        labels = {label: dict(c) for label, c in sorted(totals[name].items())}
        spoken = Counter()
        for label in SPOKEN:
            spoken.update(totals[name].get(label, Counter()))
        report["runs"][name] = {"labels": labels, "spoken": dict(spoken), "edges": dict(edges[name]),
                                "floor_contacts": dict(contacts[name]),
                                "ms_p50": round(1e3 * float(np.median(timing[name])), 1) if timing[name] else None}
    report["srm-v3_floor_contacts"] = dict(contacts["srm-v3"])
    report["srm-v3_ms_p50"] = round(1e3 * float(np.median(timing["srm-v3"])), 1) if timing["srm-v3"] else None
    report["samples"] = samples[:n_samples]
    return report


def print_report(report: dict) -> None:
    print(f"\n{report['frames']} frames; srm-v3 p50 {report['srm-v3_ms_p50']} ms; measured floor contacts "
          f"{report['srm-v3_floor_contacts'] or '-'}")
    for name, r in report["runs"].items():
        flips = sum(sum(c.values()) for c in r["labels"].values())
        print(f"{name}: {flips} decisions flip ({r['ms_p50']} ms p50); spoken {r['spoken'] or '-'}; "
              f"support edges {r['edges'] or '-'}; floor contacts {r['floor_contacts'] or '-'}")
        for label, c in r["labels"].items():
            print(f"    {label}: {c}")


def main() -> int:
    from cognitus_spatial.srm4 import CHANGES
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("mode", choices=("fixture", "detect", "frames"))
    ap.add_argument("paths", nargs="*", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--every", type=float, default=1.0, help="detect: seconds of scene time between frames")
    ap.add_argument("--detector", default=str(REPO / "models/yolo/yoloe-26s-seg-pf.pt"))
    ap.add_argument("--confidence", type=float, default=0.25)
    ap.add_argument("--profile", default=None, help="frames: sensor profile (default: from the recording's sensor)")
    ap.add_argument("--changes", nargs="*", default=list(CHANGES), help="the changes measured one at a time")
    ap.add_argument("--samples", type=int, default=40, help="flipped pairs listed for review")
    a = ap.parse_args()
    if a.mode == "detect":
        if not a.paths or a.out is None:
            ap.error("detect needs sequence folders and --out")
        detect(a.paths, a.out, a.every, a.detector, a.confidence)
        return 0
    if a.mode == "fixture":
        frames = fixture_frames()
    else:
        if len(a.paths) != 1:
            ap.error("frames needs the folder written by detect")
        frames = stored_frames(a.paths[0], a.profile)
    report = compare(frames, a.changes, a.samples)
    print_report(report)
    if a.out:
        a.out.write_text(json.dumps(report, indent=1))
        print(f"written: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
