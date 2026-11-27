"""Which kinds of object people see standing on which: knowledge that may hold back a measured support, never make one.

``data/support_kinds.tsv`` (``tools/vocabulary/build_supports.py``) lists, for every consistent frame of NYU Depth V2's
labelled set, the kinds present and every "A stands on B" the annotators drew (support from below).  A pair of kinds
that appear together in at least ``min_together`` frames while the A is drawn on the B in fewer than ``max_rate`` of
them (a chair on a table: 3 of 317 frames, a couch on a table: 10 of 171) is held back.  A pair the data has too few
frames of, and anything on the floor, is left as measured.  A rate, not "never": the labels carry some index noise (a
few chairs drawn on pens), while the pairs people do see stand far above it (a cup on a table 28 %, a pillow on a
couch 63 %, a lamp on a table 22 %).

Measured as the contestant ``srm-v4/core+kinds`` of ``measure.py`` (a measured holder of a kind held back becomes
undecided): on NYU's support labels it held back right holders about as often as wrong ones, so the product does not
use it and it lives here, with the measurement.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Dict, Optional, Tuple

DATA = Path(__file__).with_name("data") / "support_kinds.tsv"
MIN_TOGETHER = 20          # frames with both kinds before their rate counts
MAX_RATE = 0.1             # an A drawn on a B in fewer of their frames together than this is held back


class SupportPrior:
    def __init__(self, frames, min_together: int = MIN_TOGETHER, max_rate: float = MAX_RATE):
        self.frames = list(frames)              # (scene, frozenset of kinds present, frozenset of (a, b) supports)
        self.min_together = min_together
        self.max_rate = max_rate
        self._cache: Dict[str, Tuple[Dict[Tuple[str, str], int], Dict[str, set]]] = {}

    @classmethod
    def read(cls, path: Path = DATA, min_together: int = MIN_TOGETHER, max_rate: float = MAX_RATE) -> "SupportPrior":
        frames = []
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip() and not line.startswith("#"):
                    scene, present, on = (line.split("\t") + ["", "", ""])[:3]
                    pairs = frozenset(tuple(p.split(">", 1)) for p in on.split("|") if ">" in p)
                    frames.append((scene, frozenset(k for k in present.split("|") if k), pairs))
        return cls(frames, min_together, max_rate)

    def _counts(self, exclude_scene: str):
        if exclude_scene not in self._cache:
            stem = exclude_scene.rstrip("abcdefghijklmnopqrstuvwxyz")
            on: Dict[Tuple[str, str], int] = {}
            frames_of: Dict[str, set] = {}
            for k, (scene, present, pairs) in enumerate(self.frames):
                if exclude_scene and scene.startswith(stem):
                    continue
                for kind in present:
                    frames_of.setdefault(kind, set()).add(k)
                for pair in pairs:
                    on[pair] = on.get(pair, 0) + 1
            self._cache[exclude_scene] = (on, frames_of)
        return self._cache[exclude_scene]

    def withheld(self, a_kind: str, b_kind: str, exclude_scene: str = "") -> bool:
        """Whether "an ``a_kind`` on a ``b_kind``" is held back: drawn in fewer than ``max_rate`` of at least
        ``min_together`` frames the two kinds share (a frame's own recording left out with ``exclude_scene``, for
        measurement)."""
        if b_kind == "floor" or a_kind == b_kind:
            return False
        on, frames_of = self._counts(exclude_scene)
        together = len(frames_of.get(a_kind, set()) & frames_of.get(b_kind, set()))
        return together >= self.min_together and on.get((a_kind, b_kind), 0) < self.max_rate * together


_LOCK = threading.Lock()
_SHARED: Optional[SupportPrior] = None


def support_prior() -> SupportPrior:
    """The support statistics, read once per process."""
    global _SHARED
    with _LOCK:
        if _SHARED is None:
            _SHARED = SupportPrior.read()
        return _SHARED
