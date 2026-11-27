"""Build the TensorRT FP16 engine of a detector on the robot (an engine is specific to the GPU and TensorRT version).

COGNITUS perceives continuously with the prompt-free YOLOE model, whose 4,585 names are built in, so its engine needs
no word list:

    YOLO_CONFIG_DIR=... python tools/detector/build_detector_engine.py models/yolo/yoloe-26s-seg-pf.pt

It writes ``<model stem>_fp16.engine`` next to the weights (whole: written beside it and moved into place, so a failed
build leaves the old engine serving).  The ONNX export runs in ultralytics; the engine is then
built by TensorRT's ``trtexec`` in a separate process, so the PyTorch model is not held in memory while TensorRT
searches its tactics (on the 8 GB Orin Nano that search otherwise runs out of memory and skips tactics).  The engine
file carries the ultralytics header (4-byte length + JSON metadata: names, task, image size) so ``YOLO(engine)``
loads it.  The installer runs it (``make engine`` rebuilds through the installer) and records the platform and the
weights the engine was built for, so a later install keeps it; an engine built by calling this script directly is
built again at the next install.
"""

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

TRTEXEC = "/usr/src/tensorrt/bin/trtexec"


def export_onnx(weights: Path, image_size: int) -> Path:
    from ultralytics import YOLO

    return Path(YOLO(str(weights)).export(format="onnx", imgsz=image_size, simplify=True))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("weights", type=Path)
    ap.add_argument("--image-size", type=int, default=640)
    ap.add_argument("--workspace-mib", type=int, default=2048)
    a = ap.parse_args()
    import onnx

    weights = a.weights.resolve()
    onnx_path = export_onnx(weights, a.image_size)
    metadata = {p.key: p.value for p in onnx.load(str(onnx_path), load_external_data=False).metadata_props}
    target = weights.with_name(f"{weights.stem}_fp16.engine")
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "plan.engine"
        subprocess.run([TRTEXEC, f"--onnx={onnx_path}", f"--saveEngine={raw}", "--fp16",
                        f"--memPoolSize=workspace:{a.workspace_mib}"], check=True, stdout=subprocess.DEVNULL)
        meta = json.dumps(metadata).encode()
        part = target.with_name(target.name + ".part")     # the old engine serves until the new one is whole
        with open(part, "wb") as out:
            out.write(len(meta).to_bytes(4, byteorder="little", signed=True))
            out.write(meta)
            out.write(raw.read_bytes())
        os.replace(part, target)
    onnx_path.unlink()
    print(f"{target} ({len(metadata.get('names', ''))} bytes of names, task {metadata.get('task')})")


if __name__ == "__main__":
    main()
