"""The three configurations the paper compares, built on the platform's engines.

* ``full``: srm-v2, the depth-aware method (:mod:`cognitus_spatial.depth_features`,
  :mod:`cognitus_spatial.relations`).
* ``median``: srm-v2 with the depth band of every descriptor collapsed to its median, so the band rules become
  median rules and the dispersion gate never fires.
* ``depth_off``: srm-v1, the same pair loop with the depth stage switched off (every object without usable depth).

Every run uses the trusted depth range of the paper's protocol, 0.30 to 3.00 m, and starts from the default
thresholds of Table 2 (:class:`cognitus_spatial.config.SpatialConfig`); a calibrated threshold file
replaces the six fitted ones.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from cognitus_spatial.config import SpatialConfig
from cognitus_spatial.depth_features import DepthFeatureExtractor, DepthFeatures, QualityFlag
from cognitus_spatial.engines import engine

FULL, MEDIAN, DEPTH_OFF = "full", "median", "depth_off"
VARIANTS = (FULL, MEDIAN, DEPTH_OFF)
ENGINE = {FULL: "srm-v2", MEDIAN: "srm-v2", DEPTH_OFF: "srm-v1"}

# The six thresholds the calibration fits; the image-plane thresholds stay at their defaults.
FITTED = ("tau_d", "lambda_3d", "epsilon_d", "epsilon_on", "rho_min", "sigma_max")
DEPTH_RANGE = (0.30, 3.00)
# The sensor profile whose working range is the protocol's depth range; its thresholds are replaced below.
PROFILE = "limo_dabai"


@dataclass
class EvalConfig(SpatialConfig):
    """The engine's configuration plus the switch of the median variant."""

    median_band: bool = False


def config_for(variant: str, thresholds: Optional[Mapping[str, float]] = None) -> EvalConfig:
    """The configuration of ``variant`` at the default thresholds, with ``thresholds`` (the fitted ones) applied."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    defaults = SpatialConfig()
    chosen: Dict[str, float] = {k: float(getattr(defaults, k)) for k in FITTED}
    chosen.update({k: float(v) for k, v in (thresholds or {}).items() if k in FITTED})
    base = engine(ENGINE[variant]).configure(PROFILE, d_min=DEPTH_RANGE[0], d_max=DEPTH_RANGE[1], **chosen)
    return EvalConfig(**{f.name: getattr(base, f.name) for f in fields(SpatialConfig)}, median_band=variant == MEDIAN)


def collapse_band(f: DepthFeatures) -> DepthFeatures:
    """The median variant's descriptor: near and far edge at the median, so the dispersion is zero."""
    if f.q is QualityFlag.UNKNOWN:
        return f
    return replace(f, d_p10=f.d_p50, d_p90=f.d_p50, sigma=0.0, q=QualityFlag.KNOWN)


def extract(config: SpatialConfig, depth: np.ndarray, boxes: Sequence) -> List[DepthFeatures]:
    """The descriptors of ``boxes`` under ``config``: the platform's extractor, then the median collapse if set."""
    features = DepthFeatureExtractor(config).extract_batch(depth, list(boxes))
    if getattr(config, "median_band", False):
        return [collapse_band(f) for f in features]
    return features
