"""Reference decisions of the frozen SRM v3 prototypes, composed as srm-v3 composes them.

The physical reasoning layer of COGNITUS (``cognitus_spatial.srm3``) is a port of frozen research prototypes.
This script runs those prototypes, unchanged, on NYU Depth V2 TRAIN frames with YOLOE-11s-seg masks and writes
what they decide; the parity test (``src/cognitus_spatial/test/test_srm_v3_parity.py``) checks that the port
decides the same.  Composition:

* gravity: ``gravity_frozen.estimate_up_g1``;
* object points: ``rel_lib.Scene`` + ``rel_lib.make_object`` per mask;
* region map: masks on the grid, overlaps to the smallest box (``physlib.resolve_ownership``), structure surfaces
  (``physlib.structure`` with walls) of which at most half is owned by objects, as new regions;
* support forest: ``bench_final.evidence`` + ``final_rule.final_predictions`` on that region map;
* relations: ``rel_lib.relations`` with the forest's measured support from below as the holder of each object;
* occlusion: ``occ_lib.boundary_votes`` (snap + shadow walk) for every ordered pair of nearby masks.

Inputs are stored with the reference so the test needs nothing else: the depth on the method's stride-2 grid in
millimetres (the full-resolution depth is that grid repeated 2 x 2), and the masks as packed bits.

The prototypes: extract the archive of srm-v3's frozen prototypes (srm_v3_frozen_prototypes.tar.zst, not part of this
repository) and pass its phys_redesign_2026-10-05/team as --team.

usage (on the robot, the prototypes' environment):
  python reference.py --team <.../phys_redesign_2026-10-05/team> --nyu <nyu_depth_v2_labeled.mat>
                      --detections <dir of frame_XXXX.npz> --frames 6,7,11 --out <fixture dir>
  python reference.py ... --scan 40 --out <dir>      # reference decisions of the first 40 frames, for selection
"""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time

import numpy as np

STRUCTURE_NAMES = {"wall", "floor", "ceiling"}
FROZEN = {
    "physics/physlib.py": "f4b22e9c83297a6248d573d44d26fa99892167b90fbc16607c2f3fc403b5d891",
    "physics/robust.py": "3400287140f966fb0e1ea56c5431f93601f9b43a54ccf028fcf5641a964a428a",
    "physics/forest.py": "5f50051699810fd262462d8b4bef870a2171d1dd160fe392b2e964eeb9d58afc",
    "physics/rules.py": "2613fceeaf04eecda2c4b6cce5bf235640fb50604eafef75b011f5e331fa557d",
    "physics/rules3.py": "40f9e8478aeac89710e39d3c1bec96cbce1b46b37ed01c3b5aa44cda2de9c334",
    "physics/rules4.py": "1de9e5c6dcd59486480c3139a79f2e8e371b2c16a2da6f1ac69e035829ec7699",
    "physics/final_rule.py": "75b79990dcb20e6992493de046bcaed1dd6e2a4bf4187ec1ac6937b84a266ef8",
    "physics/bench_final.py": "166d94abd75788ac645fcd3e43ba7f3cc5588b64b399825b5194ed40f3cf0a34",
    "physics/phys3.py": "c82cb968effc900208a8ffd4cbc275d2eca13765c0ec2f0bb28478135b628a51",
    "physics/gravity_frozen.py": "048519faf5450168e325e36235c4d3d1022c9d6ab6f473a9812fcec1c2d00158",
    "relations/rel_lib.py": "3f9bb2139288128f9c47ef97ccf999d563f11b736db0851ac6e7067c629a19b4",
}


def load_prototypes(team):
    """Import the frozen modules from ``team`` (their absolute container paths are redirected there)."""
    for rel, digest in FROZEN.items():
        got = hashlib.sha256(open(os.path.join(team, rel), "rb").read()).hexdigest()
        if got != digest:
            raise SystemExit(f"{rel} is not the frozen file ({got})")
    occ = os.path.join(team, "vision/occ/occ_lib.py")
    for p in (os.path.join(team, "vision/occ"), os.path.join(team, "relations"), os.path.join(team, "physics")):
        sys.path.insert(0, p)
    original = importlib.util.spec_from_file_location

    def redirected(name, location=None, *a, **kw):
        if location is not None and str(location).startswith("/scratch/team"):
            location = team + str(location)[len("/scratch/team"):]
        return original(name, location, *a, **kw)

    importlib.util.spec_from_file_location = redirected
    import bench_final
    import final_rule
    import gravity_frozen
    import occ_lib
    import physlib
    import rel_lib
    print("occ_lib", hashlib.sha256(open(occ, "rb").read()).hexdigest(), flush=True)
    return dict(BF=bench_final, final=final_rule.final_predictions, g1=gravity_frozen.estimate_up_g1, OL=occ_lib,
                PL=physlib, RL=rel_lib)


def detections(path, H=480, W=640):
    """YOLOE detections of one frame: (box, mask, score, name), structure names left out."""
    z = np.load(path)
    out = []
    for b, s, name, bits in zip(z["boxes"], z["scores"], z["names"], z["masks"]):
        if str(name) in STRUCTURE_NAMES:
            continue
        m = np.unpackbits(bits)[:H * W].reshape(H, W).astype(bool)
        if m.any():
            out.append(([float(v) for v in b], m, float(s), str(name)))
    return out


def reference(M, depth, K, dets):
    """Every decision of the frozen prototypes on one frame."""
    PL, RL, OL, BF = M["PL"], M["RL"], M["OL"], M["BF"]
    masks = [d[1] for d in dets]
    boxes = [d[0] for d in dets]
    t0 = time.perf_counter()
    up = M["g1"](depth, K)
    rec = dict(up=None if up is None else [float(v) for v in up], n_objects=len(masks))
    if up is None:
        return rec
    up = np.asarray(up, float) / np.linalg.norm(up)
    sc = RL.Scene(depth, K, up)
    objs = [RL.make_object(sc, m) for m in masks]
    n = sc.n
    rec["n_points"] = [None if o is None else int(len(o["P"])) for o in objs]
    rec["near_set"] = [None if o is None else int(len(o["S"])) for o in objs]
    own = PL.resolve_ownership([m[sc.gv, sc.gu] for m in masks], boxes)
    lab = np.zeros(sc.ok.shape, np.int64)
    for i, m in enumerate(own):
        lab[m] = i + 1
    seg, segs, _ = PL.structure(sc.X, n, sc.ok, sc.u, with_walls=True)
    rec["structure"] = [[sg["type"], int(sg["size"])] for sg in segs]
    owned = lab > 0
    nid = len(masks)
    nodes = []
    for s in range(len(segs)):
        m = seg == s
        if (m & owned).sum() > 0.5 * m.sum():
            continue
        nid += 1
        lab[m & ~owned] = nid
        nodes.append(s)
    rec["surface_nodes"] = nodes
    rec["region_sizes"] = np.bincount(lab.ravel(), minlength=nid + 1)[1:].tolist()
    BF.K = K
    ks = list(range(1, nid + 1))
    ev = BF.evidence(ks, [""] * nid, sc.X, n, sc.ok, lab, up, sc.Zg)
    fin = M["final"](ev)
    rec["ground"] = ev[ks[0]]["ground"] if ks else []
    rec["forest"] = {str(k): [int(v[0][0]), int(v[0][1]), v[1]] for k, v in fin.items()}
    hold = []
    for i in range(len(masks)):
        (s, t), path = fin[i + 1]
        hold.append(("obj", s - 1) if path in ("ground_contact", "contact") and 1 <= s <= len(masks) else None)
    R, nd = RL.relations(objs, hold)
    rec["relations"] = {k: sorted([list(p) for p in R[k]]) for k in ("left_of", "above", "in_front_of", "near")}
    rec["near_distance"] = {f"{i},{j}": float(d) for (i, j), d in nd.items()}
    fr = OL.Frame(depth)
    mb = [mask_box(m) for m in masks]
    occ = {}
    for i in range(len(masks)):
        for j in range(len(masks)):
            if i != j and boxes_near(mb[i], mb[j], OL.G_GAP + 1):
                v, _ = OL.boundary_votes(fr, masks[i], masks[j], walk=OL.L_SHADOW, snap=OL.R_SNAP)
                occ[f"{i},{j}"] = [int(len(v)), int((v > 0).sum()), int((v < 0).sum())]
    rec["occlusion"] = occ
    rec["seconds"] = time.perf_counter() - t0
    return rec


def mask_box(m):
    ys, xs = np.nonzero(m)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def boxes_near(a, b, gap):
    return not (a[2] + gap < b[0] or b[2] + gap < a[0] or a[3] + gap < b[1] or b[3] + gap < a[1])


def nyu_K():
    return np.array([[5.1885790117450188e02, 0, 3.2558244941119034e02],
                     [0, 5.1946961112127485e02, 2.5373616633400465e02], [0, 0, 1.0]])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--team", required=True)
    ap.add_argument("--nyu", required=True)
    ap.add_argument("--detections", required=True)
    ap.add_argument("--frames", default="")
    ap.add_argument("--scan", type=int, default=0, help="reference of the first N frames with detections")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import h5py
    M = load_prototypes(a.team)
    f = h5py.File(a.nyu, "r")
    K = nyu_K()
    available = sorted(int(n[6:10]) for n in os.listdir(a.detections) if n.startswith("frame_"))
    frames = [int(v) for v in a.frames.split(",") if v] or available[:a.scan]
    os.makedirs(a.out, exist_ok=True)
    depth_mm, bits, meta = [], [], []
    for fi in frames:
        grid_mm = np.round(np.array(f["depths"][fi]).T[::2, ::2] * 1000.0).astype(np.uint16)
        depth = (np.repeat(np.repeat(grid_mm, 2, 0), 2, 1).astype(np.float32) / np.float32(1000.0))
        depth[depth <= 0] = np.nan
        dets = detections(os.path.join(a.detections, f"frame_{fi:04d}.npz"))
        rec = reference(M, depth, K, dets)
        rec.update(frame=fi, boxes=[d[0] for d in dets], names=[d[3] for d in dets],
                   first_mask=len(bits))
        bits.extend(np.packbits(d[1].ravel()) for d in dets)
        depth_mm.append(grid_mm)
        meta.append(rec)
        paths = {}
        for v in rec.get("forest", {}).values():
            paths[v[2]] = paths.get(v[2], 0) + 1
        print(fi, len(dets), "objects", f"{rec.get('seconds', 0):.2f} s", paths, flush=True)
    np.savez_compressed(os.path.join(a.out, "frames.npz"), depth_grid_mm=np.stack(depth_mm),
                        masks=np.stack(bits) if bits else np.zeros((0, 38400), np.uint8))
    with open(os.path.join(a.out, "reference.json"), "w") as fo:
        json.dump(dict(K=K.tolist(), shape=[480, 640], frames=meta,
                       generated=time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                       platform=dict(numpy=np.__version__, python=sys.version.split()[0])), fo)


if __name__ == "__main__":
    main()
