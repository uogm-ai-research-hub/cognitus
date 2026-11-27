"""The warm-up scene compiles every kernel a physical engine calls on real frames, in a fresh process (as the
perception node needs): after :func:`warm_up`, the srm-v3 parity frames compile nothing new."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent

PROBE = """
import sys
sys.path.insert(0, {tests!r})
from numba.core.registry import CPUDispatcher
from cognitus_spatial import kernels, kernels4
from cognitus_spatial.detection import Detection
from cognitus_spatial.engines import engine
from cognitus_spatial.warmup import warm_up
from test_srm_v3_parity import REFERENCE, frame_inputs

def compiled():
    return {{f"{{m.__name__}}.{{n}}": len(f.signatures) for m in (kernels, kernels4)
            for n, f in vars(m).items() if isinstance(f, CPUDispatcher)}}

warm_up({name!r})
before = compiled()
for i in range(len(REFERENCE["frames"])):
    rec, depth, K, masks = frame_inputs(i)
    pipeline = engine({name!r}).pipeline("nyu_kinect", intrinsics=(K[0, 0], K[1, 1], K[0, 2], K[1, 2]))
    pipeline.process(None, depth, detections=[Detection("object", 0.9, tuple(map(float, b)), m)
                                              for b, m in zip(rec["boxes"], masks)])
after = compiled()
print(json.dumps({{"warm": sum(1 for v in before.values() if v),
                  "new": sorted(n for n in after if after[n] > before[n])}}))
"""


@pytest.mark.parametrize("name", ["srm-v3", "srm-v4"])
def test_warm_up_compiles_every_kernel_the_engine_calls(name):
    probe = "import json\n" + PROBE.format(tests=str(TESTS), name=name)
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    result = json.loads(out.stdout.splitlines()[-1])
    assert result["warm"] and not result["new"], result["new"]
