"""Count which kinds of object stand on which, from the human support labels of NYU Depth V2's labelled set.

    python tools/vocabulary/build_supports.py --nyu nyu_depth_v2_labeled.mat --support support_labels.mat

Run on the robot.  For every frame whose support list fits its instances (every floor row on a floor), each object
class is turned into its kind through the object vocabulary (the class name looked up as a person's word; classes
the vocabulary cannot place are left out), and written to ``tools/srm_v4/data/support_kinds.tsv``: the scene, the
kinds present, and every "kind on kind" (support from below; ``floor`` for the floor) the annotators drew.
``tools/srm_v4/support_prior.py`` reads it to tell a measured support that people never see (a chair on a table) from
one they do (a cup on a table), a contestant of the srm-v4 measurement the product does not use.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Optional

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "tools" / "srm_v4" / "data" / "support_kinds.tsv"
STRUCTURE = {"wall", "floor", "ceiling"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--nyu", required=True, type=Path, help="nyu_depth_v2_labeled.mat")
    ap.add_argument("--support", required=True, type=Path, help="support_labels.mat (Silberman et al., ECCV 2012)")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()

    import h5py
    from scipy.io import loadmat
    from cognitus_spatial.vocabulary import KIND, SAME, vocabulary

    v = vocabulary()
    labels = sorted(v.entries)
    cache = {}

    def kind_of(name: str) -> Optional[str]:
        """The kind a class name of the data names (``None``: the vocabulary cannot place it)."""
        if name not in cache:
            hits = v.match(name, labels) or []
            strong = [label for label, how in hits if how in (SAME, KIND)]
            cache[name] = v.spoken(strong[0]) if strong else None
        return cache[name]

    f = h5py.File(a.nyu, "r")
    text = lambda ref: "".join(map(chr, f[ref][:].ravel()))           # noqa: E731
    names = [text(r) for r in f["names"][0]]
    scenes = [text(r) for r in f["scenes"][0]]
    cells = loadmat(a.support)["supportLabels"]
    rows, used = [], 0
    for k in range(len(scenes)):
        lab = np.array(f["labels"][k]).T.astype(np.int64)
        ins = np.array(f["instances"][k]).T.astype(np.int64)
        pairs = np.unique(np.stack([lab.ravel(), ins.ravel()], axis=1), axis=0)
        pairs = pairs[pairs.sum(axis=1) != 0]                           # the toolbox's instance order
        inst = [names[c - 1] if c > 0 else "" for c, _ in pairs]
        sup = np.asarray(cells[k, 0], np.int64).reshape(-1, 3)
        if len(sup) and (sup[:, 0].max() > len(inst) or sup[:, 1].max() > len(inst)):
            continue
        if not all(inst[s - 1] == "floor" for s, _, t in sup if t == 0):
            continue
        used += 1
        present = sorted({kd for n in inst if n and n not in STRUCTURE for kd in [kind_of(n)] if kd})
        on = []
        for s, t, typ in sup:
            if typ != 1 or s < 1 or inst[s - 1] in STRUCTURE:
                continue                                                # support from below only
            a_kind = kind_of(inst[s - 1])
            b_kind = "floor" if t == 0 or inst[t - 1] == "floor" else kind_of(inst[t - 1])
            if a_kind and b_kind and a_kind != b_kind:
                on.append(f"{a_kind}>{b_kind}")
        rows.append(f"{scenes[k]}\t{'|'.join(present)}\t{'|'.join(sorted(set(on)))}\n")
    header = (f"# Kinds present and kinds standing on kinds per frame of NYU Depth V2's labelled set (human support "
              f"labels,\n# support from below), written by tools/vocabulary/build_supports.py: nyu_depth_v2_labeled.mat "
              f"sha256 {sha256(a.nyu)},\n# support_labels.mat sha256 {sha256(a.support)}; {used} consistent frames.\n"
              f"# scene\tkinds present\tA>B: an A stands on a B\n")
    a.out.write_text(header + "".join(rows))
    print(f"{used} consistent frames of {len(scenes)}; {len(cache)} class names, "
          f"{sum(1 for kd in cache.values() if kd)} placed by the vocabulary")


if __name__ == "__main__":
    main()
