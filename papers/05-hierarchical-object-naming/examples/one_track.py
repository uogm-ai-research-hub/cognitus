"""One object followed by the robot, frame by frame: what the detector said, how the pooled evidence stood against the
threshold, and what the robot said (the track of Figs. 1 and 2, read from ``figures/track_naming.json``).

    python papers/05-hierarchical-object-naming/examples/one_track.py [<track_naming.json>]

Standard library only.  The stored output is ``one_track.txt`` beside this script.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def word(sense: str | None) -> str:
    return "-" if sense is None else sense.split(".")[0].replace("_", " ")


def main(argv: list[str]) -> None:
    path = Path(argv[0]) if argv else HERE.parent / "figures/track_naming.json"
    rec = json.loads(path.read_text())
    lam = rec["threshold"]["value"]
    print(f"Scene {rec['scene']}, tracker id {rec['track']}; truth: {word(rec['truth'])} (NYU label at the labelled "
          f"frame).")
    print(f"Threshold {lam} (calibrated on ScanNet with the robot's tracker, alpha {rec['threshold']['alpha']}, "
          f"delta {rec['threshold']['delta']}); prior {rec['prior']}; half-life {rec['half_life_s']} s.\n")
    print(f"{'t (s)':>6}  {'detector label (confidence)':<34} {'best label share':<26} {'robot says':<12} outcome")
    for f in rec["frames"]:
        labels = ", ".join(f"{s['label']} ({s['confidence']:.2f})" for s in f["sightings"]) or "-"
        bits = rec["bits"]
        leaf = max((n for n in f["shares"] if n in bits), key=lambda n: (f["shares"][n], bits[n]), default=None)
        share = f"{word(leaf)} {f['shares'][leaf]:.3f}" if leaf else "-"
        print(f"{f['t']:6.1f}  {labels:<34} {share:<26} {word(f['said']):<12} {f['outcome']}")
    p = rec["pooling"]
    print(f"\nAt {p['t']:.1f} s the robot first names the object (pooled evidence E = {p['total']:.2f}):")
    print(f"  {'category':<26} {'bits':>6} {'share':>7}  status")
    for row in p["rows"]:
        print(f"  {row['word']:<26} {row['bits']:6.2f} {row['share']:7.3f}  {row['status']}")


if __name__ == "__main__":
    main(sys.argv[1:])
