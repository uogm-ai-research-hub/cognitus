"""The colour check (``cognitus_spatial.colour_names``) measured on the eBay colour-naming set of van de Weijer et al. (IEEE TIP 2009),
and its two thresholds chosen there.

    python tools/answerability/colour_eval.py <w2c.txt> <ebay dir> [--out report.json]

The set (``lear.inrialpes.fr/people/vandeweijer/color_names.html``, ``ebay_data.tar``) holds photographs of cars,
dresses, pottery and shoes, 12 per class and basic colour, named by their sellers, each with a hand-made mask of the
part that has the named colour; the authors keep images 1 to 10 for testing and 11 and 12 for validation.  Every
image's colour is read over its mask as an object's is (``ColourNames.shares``), and each of the eleven basic colour
words is checked against it: the true word should hold, the ten others should fail or stay undecided.

The thresholds are chosen on the validation images alone, by two rules fixed before the test images are read:
``hold``, the smallest of a grid at which at least 95 % of the held words are true (a held colour says the
description fits); ``fail``, the largest of a grid at which at least 99 % of the failed words are false (a failed
colour makes the robot correct the person, the costlier error).  The test images then give, with 95 % Wilson
intervals: the share of true words held, of held words true, of false words failed, of failed words false, and the
accuracy of the most probable term (the table's own reading, comparable with the authors' report).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cognitus_spatial.colour_names import NAMES, ColourNames, check  # noqa: E402

CLASSES = ("cars", "dresses", "pot_glass", "shoes")
TEST, VALIDATION = range(1, 11), range(11, 13)
HOLD_GRID = tuple(round(0.20 + 0.05 * k, 2) for k in range(13))       # 0.20 .. 0.80
FAIL_GRID = (0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25)
HOLD_PRECISION, FAIL_PRECISION = 0.95, 0.99


def wilson(k: int, n: int) -> Tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    z, p = 1.96, k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(centre - half, 4), round(centre + half, 4))


def read_set(names: ColourNames, folder: Path) -> List[dict]:
    """Every image of the set: class, true colour, index and its colour shares."""
    out = []
    for cls in CLASSES:
        for colour in NAMES:
            for i in range(1, 13):
                image = cv2.imread(str(folder / cls / colour / f"{i:03d}.jpg"))
                mask = cv2.imread(str(folder / cls / colour / f"{i:03d}_MASK.png"), cv2.IMREAD_GRAYSCALE)
                if image is None or mask is None:
                    raise FileNotFoundError(f"{cls}/{colour}/{i:03d}")
                m = mask > 127
                ys, xs = np.nonzero(m)
                shares = names.shares(image, m, (xs.min(), ys.min(), xs.max(), ys.max())) if len(xs) else []
                out.append({"class": cls, "colour": colour, "index": i, "shares": np.asarray(shares)})
    return out


def score(images: List[dict], hold: float, fail: float) -> Dict[str, int]:
    c = {"true": 0, "true_held": 0, "held": 0, "false": 0, "false_failed": 0, "failed": 0, "unread": 0}
    for im in images:
        if len(im["shares"]) != len(NAMES):
            c["unread"] += 1
            continue
        for word in NAMES:
            value = check(im["shares"], word, hold, fail)
            right = word == im["colour"]
            c["true" if right else "false"] += 1
            c["held"] += value is True
            c["failed"] += value is False
            c["true_held"] += right and value is True
            c["false_failed"] += (not right) and value is False
    return c


def choose(validation: List[dict]) -> Tuple[float, float]:
    hold = next((h for h in HOLD_GRID if _ratio(score(validation, h, 0.0), "true_held", "held") >= HOLD_PRECISION),
                HOLD_GRID[-1])
    fails = [f for f in FAIL_GRID if _ratio(score(validation, hold, f), "false_failed", "failed") >= FAIL_PRECISION]
    return hold, (max(fails) if fails else 0.0)


def _ratio(c: Dict[str, int], k: str, n: str) -> float:
    return c[k] / c[n] if c[n] else 1.0


def summary(c: Dict[str, int]) -> dict:
    out = dict(c)
    for name, k, n in (("true held", "true_held", "true"), ("held true", "true_held", "held"),
                       ("false failed", "false_failed", "false"), ("failed false", "false_failed", "failed")):
        out[name] = {"rate": round(c[k] / c[n], 4) if c[n] else None, "ci95": wilson(c[k], c[n]), "n": c[n]}
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("table", type=Path)
    ap.add_argument("ebay", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    images = read_set(ColourNames.read(args.table), args.ebay)
    validation = [im for im in images if im["index"] in VALIDATION]
    test = [im for im in images if im["index"] in TEST]
    hold, fail = choose(validation)
    read = [im for im in test if len(im["shares"]) == len(NAMES)]
    top = sum(NAMES[int(np.argmax(im["shares"]))] == im["colour"] for im in read)
    result = {"hold": hold, "fail": fail, "validation_images": len(validation), "test_images": len(test),
              "test": summary(score(test, hold, fail)),
              "per_class": {cls: summary(score([im for im in test if im["class"] == cls], hold, fail))
                            for cls in CLASSES},
              "argmax_accuracy": {"rate": round(top / len(read), 4), "ci95": wilson(top, len(read)), "n": len(read)}}
    print(f"thresholds from validation: hold {hold}, fail {fail}")
    for name in ("true held", "held true", "false failed", "failed false"):
        r = result["test"][name]
        print(f"  {name:13s} {r['rate']:.3f}  [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]  n={r['n']}")
    a = result["argmax_accuracy"]
    print(f"  most probable term right {a['rate']:.3f} [{a['ci95'][0]:.3f}, {a['ci95'][1]:.3f}] n={a['n']}")
    for cls in CLASSES:
        r = result["per_class"][cls]
        print(f"  {cls:10s} true held {r['true held']['rate']}, held true {r['held true']['rate']}, "
              f"false failed {r['false failed']['rate']}, failed false {r['failed false']['rate']}")
    if args.out:
        args.out.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
