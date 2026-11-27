"""One NYU Depth V2 test frame through the support forest of srm-v4: the holder of every object, the test that decided
it, whether that test measured the support or a prior inferred it, and the human label's verdict; then the relations
left UNKNOWN because a holder was only inferred.  The frame is panel (a) of Fig. S1, read from
``figures/e8_support_examples.json``.

    python papers/03-selective-relation-extraction/examples/one_frame.py [<frame> [<e8_support_examples.json>]]

Standard library only.  The stored output is ``one_frame.txt`` beside this script.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SYMMETRIC = {"near", "coplanar", "overlap"}          # stored once per unordered pair


def main(argv: list[str]) -> None:
    frame = argv[0] if argv else "557"
    path = Path(argv[1]) if len(argv) > 1 else HERE.parent / "figures/e8_support_examples.json"
    rec = json.loads(path.read_text())["frames"][frame]
    print(f"NYU Depth V2 test frame {frame} ({rec['scene']}): srm-v4 on the hand-drawn object masks, raw depth.\n")
    print("Support edges (object -> holder, type; deciding test, provenance; human support label):")
    for e in rec["edges"]:
        provenance = "measured" if e["measured"] else "inferred"
        print(f"  {e['object']} -> {e['holder']}, {e['type']}; {e['test']}, {provenance}; "
              f"{'agrees' if e['agrees'] else 'disagrees'}")
    unknown = rec["unknown"]
    counts = ", ".join(f"{label} {n}" for label, n in Counter(u[2] for u in unknown).items())
    print(f"\nOrdered object pairs left UNKNOWN: {len(unknown)} ({counts}).\n")
    edge = next(e for e in rec["edges"] if not e["measured"])
    name = edge["object"]
    print(f"The {name}'s holder is the {edge['holder']}, chosen by the {edge['test']} test: inferred (the human label "
          f"{'agrees' if edge['agrees'] else 'disagrees'}).")
    print("Its contact relations are therefore not stated:")
    mine = [u for u in unknown if u[0] == name or (u[1] == name and u[2] in SYMMETRIC)]
    for label, n in Counter(u[2] for u in mine).items():
        print(f"  {label}({name}, j): UNKNOWN for {n} objects j")
    first = mine[0]
    print(f"For example, {first[2]}({first[0]}, {first[1]}) is UNKNOWN, not FALSE: no test measured what the {name} "
          f"rests on.")


if __name__ == "__main__":
    main(sys.argv[1:])
