"""Tests for :mod:`cognitus_spatial.depth_features`: the depth band (near edge, median, far edge) of each detection."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cognitus_spatial.config import SpatialConfig
from cognitus_spatial.depth_features import (
    DepthFeatureExtractor,
    DepthFeatures,
    QualityFlag,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _uniform_depth_patch(value: float, shape=(60, 60)) -> np.ndarray:
    """Return a uniform-depth patch for predictable percentile statistics."""
    return np.full(shape, value, dtype=np.float64)


def _config_with_intrinsics(**overrides) -> SpatialConfig:
    """Construct a config with explicit intrinsics so back-projection is deterministic."""
    cfg = SpatialConfig(intrinsics=(500.0, 500.0, 320.0, 240.0))
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


# ---------------------------------------------------------------------------
# Percentile triple
# ---------------------------------------------------------------------------

def test_percentile_triple_uniform_patch() -> None:
    """A uniform patch yields p10 == p50 == p90 == constant."""
    cfg = _config_with_intrinsics()
    extractor = DepthFeatureExtractor(cfg)
    depth = np.zeros((100, 100), dtype=np.float64)
    depth[20:80, 20:80] = 1.0
    features = extractor.extract(depth, bbox=(20, 20, 80, 80))
    assert features.q is QualityFlag.KNOWN
    assert features.d_p10 == pytest.approx(1.0)
    assert features.d_p50 == pytest.approx(1.0)
    assert features.d_p90 == pytest.approx(1.0)
    assert features.sigma == pytest.approx(0.0)
    assert features.rho == pytest.approx(1.0)


def test_percentile_triple_known_values() -> None:
    """Linear ramp ``[0.5, 1.5]`` yields p50 ≈ 1.0 and sigma == 0.4 m."""
    cfg = _config_with_intrinsics()
    extractor = DepthFeatureExtractor(cfg)
    depth = np.zeros((40, 40), dtype=np.float64)
    # Inside the bbox (5..35, 5..35) a 30x30 region of values 0.5..1.5.
    ramp = np.linspace(0.5, 1.5, 30 * 30).reshape(30, 30)
    depth[5:35, 5:35] = ramp
    features = extractor.extract(depth, bbox=(5, 5, 35, 35))
    # NumPy's default percentile uses linear interpolation.
    expected_p10, expected_p50, expected_p90 = np.percentile(
        ramp.ravel(), [10, 50, 90]
    )
    assert features.d_p10 == pytest.approx(expected_p10, rel=1e-6)
    assert features.d_p50 == pytest.approx(expected_p50, rel=1e-6)
    assert features.d_p90 == pytest.approx(expected_p90, rel=1e-6)
    expected_sigma = 0.5 * (expected_p90 - expected_p10)
    assert features.sigma == pytest.approx(expected_sigma, rel=1e-6)


# ---------------------------------------------------------------------------
# Reliability state: KNOWN, NOISY or UNKNOWN
# ---------------------------------------------------------------------------

def test_quality_flag_known() -> None:
    """High rho + low sigma => KNOWN."""
    cfg = _config_with_intrinsics(sigma_max=0.30, rho_min=0.40)
    extractor = DepthFeatureExtractor(cfg)
    depth = _uniform_depth_patch(1.20, (50, 50))
    features = extractor.extract(depth, bbox=(0, 0, 50, 50))
    assert features.q is QualityFlag.KNOWN
    assert features.rho == pytest.approx(1.0)


def test_quality_flag_noisy_high_sigma() -> None:
    """High rho but sigma > sigma_max => NOISY."""
    cfg = _config_with_intrinsics(sigma_max=0.10, rho_min=0.40)
    extractor = DepthFeatureExtractor(cfg)
    # Spread the depth over a wide range so sigma > sigma_max.
    rng = np.random.default_rng(seed=1)
    depth = rng.uniform(0.5, 2.5, size=(50, 50)).astype(np.float64)
    features = extractor.extract(depth, bbox=(0, 0, 50, 50))
    assert features.rho > cfg.rho_min
    assert features.sigma > cfg.sigma_max
    assert features.q is QualityFlag.NOISY


def test_quality_flag_unknown_low_rho() -> None:
    """Sparse valid pixels (rho < rho_min) => UNKNOWN."""
    cfg = _config_with_intrinsics(rho_min=0.40)
    extractor = DepthFeatureExtractor(cfg)
    # 50x50 patch but only 100 valid pixels -> rho = 100 / 2500 = 0.04.
    depth = np.full((50, 50), np.nan, dtype=np.float64)
    rng = np.random.default_rng(seed=2)
    idxs = rng.choice(2500, size=100, replace=False)
    flat = depth.ravel()
    flat[idxs] = 1.0
    depth = flat.reshape(50, 50)
    features = extractor.extract(depth, bbox=(0, 0, 50, 50))
    assert features.rho < cfg.rho_min
    assert features.q is QualityFlag.UNKNOWN
    assert math.isnan(features.d_p50)
    # 3D centroid is NaN-tagged.
    assert all(math.isnan(v) for v in features.p_3d.tolist())


def test_quality_flag_threshold_boundary_rho() -> None:
    """Set the patch so rho equals exactly rho_min => still KNOWN (per Eq. 4.9)."""
    cfg = _config_with_intrinsics(rho_min=0.40, sigma_max=0.30)
    extractor = DepthFeatureExtractor(cfg)
    depth = np.full((50, 50), np.nan, dtype=np.float64)
    # Fill exactly 40 % of the patch with 1.0 (1000 of 2500 pixels).
    flat = depth.ravel()
    flat[:1000] = 1.0
    depth = flat.reshape(50, 50)
    features = extractor.extract(depth, bbox=(0, 0, 50, 50))
    assert features.rho == pytest.approx(0.40)
    assert features.q is QualityFlag.KNOWN


def test_quality_flag_minimum_pixels_guard() -> None:
    """Fewer than 10 valid pixels => UNKNOWN even if rho is tiny but non-zero."""
    cfg = _config_with_intrinsics(rho_min=0.0)  # would otherwise pass rho check
    extractor = DepthFeatureExtractor(cfg)
    depth = np.full((50, 50), np.nan, dtype=np.float64)
    flat = depth.ravel()
    flat[:5] = 1.0
    depth = flat.reshape(50, 50)
    features = extractor.extract(depth, bbox=(0, 0, 50, 50))
    assert features.q is QualityFlag.UNKNOWN


# ---------------------------------------------------------------------------
# rho on sparse valid set
# ---------------------------------------------------------------------------

def test_rho_for_known_sparse_set() -> None:
    """Rho should equal valid-fraction exactly for a known sparse mask."""
    cfg = _config_with_intrinsics(rho_min=0.30)
    extractor = DepthFeatureExtractor(cfg)
    depth = np.full((50, 50), np.nan, dtype=np.float64)
    # 1500 of 2500 pixels valid => rho = 0.6.
    flat = depth.ravel()
    flat[:1500] = 1.0
    depth = flat.reshape(50, 50)
    features = extractor.extract(depth, bbox=(0, 0, 50, 50))
    assert features.rho == pytest.approx(0.60)
    assert features.q is QualityFlag.KNOWN


# ---------------------------------------------------------------------------
# Out-of-range filtering
# ---------------------------------------------------------------------------

def test_out_of_range_pixels_are_filtered() -> None:
    """Pixels outside ``[d_min, d_max]`` are excluded from the percentile set."""
    cfg = _config_with_intrinsics(d_min=0.30, d_max=3.00)
    extractor = DepthFeatureExtractor(cfg)
    depth = np.zeros((50, 50), dtype=np.float64)
    depth[:25, :] = 0.10  # too close: filtered
    depth[25:, :] = 4.50  # too far: filtered
    features = extractor.extract(depth, bbox=(0, 0, 50, 50))
    assert features.q is QualityFlag.UNKNOWN
    assert features.rho == pytest.approx(0.0)


def test_partial_in_range_pixels() -> None:
    """In-range pixels are kept; out-of-range ones excluded; rho reflects the fraction."""
    cfg = _config_with_intrinsics(d_min=0.30, d_max=3.00, rho_min=0.30)
    extractor = DepthFeatureExtractor(cfg)
    depth = np.full((50, 50), 5.0, dtype=np.float64)  # all OOR
    depth[10:30, 10:30] = 1.20  # 20x20=400 valid
    features = extractor.extract(depth, bbox=(0, 0, 50, 50))
    assert features.rho == pytest.approx(400.0 / 2500.0)
    # Below rho_min -> UNKNOWN.
    assert features.q is QualityFlag.UNKNOWN

    # Now narrow the bbox so the in-range fraction is large.
    features2 = extractor.extract(depth, bbox=(10, 10, 30, 30))
    assert features2.q is QualityFlag.KNOWN
    assert features2.d_p50 == pytest.approx(1.20)
    assert features2.sigma == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Batch extraction
# ---------------------------------------------------------------------------

def test_batch_extract_returns_one_per_bbox() -> None:
    cfg = _config_with_intrinsics()
    extractor = DepthFeatureExtractor(cfg)
    depth = np.full((100, 100), 1.0, dtype=np.float64)
    bboxes = [(10, 10, 30, 30), (40, 40, 60, 60), (70, 70, 90, 90)]
    feats = extractor.extract_batch(depth, bboxes)
    assert len(feats) == 3
    for f in feats:
        assert isinstance(f, DepthFeatures)
        assert f.q is QualityFlag.KNOWN


# ---------------------------------------------------------------------------
# Pickling
# ---------------------------------------------------------------------------

def test_depth_features_picklable() -> None:
    import pickle
    cfg = _config_with_intrinsics()
    extractor = DepthFeatureExtractor(cfg)
    depth = np.full((50, 50), 1.5, dtype=np.float64)
    f = extractor.extract(depth, bbox=(0, 0, 50, 50))
    blob = pickle.dumps(f)
    f2 = pickle.loads(blob)
    assert f2.d_p50 == pytest.approx(1.5)
    assert f2.q is QualityFlag.KNOWN


# ---------------------------------------------------------------------------
# Back-projected 3D centroid finite-ness
# ---------------------------------------------------------------------------

def test_back_projected_centroid_finite_when_known() -> None:
    cfg = _config_with_intrinsics()
    extractor = DepthFeatureExtractor(cfg)
    depth = np.full((100, 100), 1.5, dtype=np.float64)
    f = extractor.extract(depth, bbox=(20, 20, 80, 80))
    assert all(np.isfinite(f.p_3d))
    # Z must equal d_p50 (Eq. 4.8).
    assert f.p_3d[2] == pytest.approx(1.5)
