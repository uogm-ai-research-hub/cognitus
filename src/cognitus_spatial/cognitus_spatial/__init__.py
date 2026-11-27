"""Spatial perception core of COGNITUS: versioned spatial relationship modelling engines.

The relation engines (``engines.py``) are the module's versions: ``srm-v1``
(2D boxes), ``srm-v2`` (depth-aware boxes), ``srm-v3`` (physical relations on
instance masks, the frozen baseline) and ``srm-v4`` (srm-v3 slope-aware, the
default).  The tracker's naming engines (``tracking.py``) version the name said
for an object: ``naming-v1`` (per-track label vote, baseline) and ``naming-v2``
(hierarchical naming with a guaranteed error rate, the default).

ROS-independent: everything here runs on plain NumPy arrays so the same code
serves the ROS 2 perception node, offline tools and the unit tests.
"""

__version__ = "4.0.0"

# Names are imported on first use (PEP 562): a node that needs only the word list or a profile does not load numba,
# OpenCV and the relation engines (about 0.1 GB per process on the robot).
_WHERE = {
    "SpatialConfig": "config",
    "ENGINES": "engines", "LATEST": "engines", "RelationEngine": "engines", "engine": "engines",
    "INDOOR_VOCABULARY": "vocabulary",
    "Found": "grounding", "KeyframeBuffer": "grounding", "ObjectFinder": "grounding", "SearchResult": "grounding",
    "search_record": "grounding",
    "DepthFeatureExtractor": "depth_features", "DepthFeatures": "depth_features", "QualityFlag": "depth_features",
    "Detection": "detection", "Detector": "detection",
    "ObjectRecord": "memory", "SceneEvent": "memory", "SceneMemory": "memory",
    "SceneFrame": "pipeline", "SceneObject": "pipeline", "SpatialPipeline": "pipeline", "depth_to_metres": "pipeline",
    "frame_from_dict": "pipeline",
    "ALL_PREDICATE_LABELS": "relations", "RelationEdge": "relations", "compute_relations": "relations",
    "ObjectTracker": "tracking", "TrackingConfig": "tracking",
    "LATEST_NAMING": "tracking", "NAMING_ENGINES": "tracking", "NamingEngine": "tracking", "naming_engine": "tracking",
}


def __getattr__(name):
    if name not in _WHERE:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module
    value = getattr(import_module(f".{_WHERE[name]}", __name__), name)
    globals()[name] = value
    return value


__all__ = [
    "ALL_PREDICATE_LABELS", "ENGINES", "INDOOR_VOCABULARY", "LATEST", "RelationEngine", "engine",
    "DepthFeatureExtractor", "Found", "KeyframeBuffer", "ObjectFinder", "SearchResult", "DepthFeatures", "Detection",
    "Detector",
    "ObjectRecord", "ObjectTracker", "QualityFlag", "TrackingConfig", "RelationEdge", "SceneEvent", "SceneFrame",
    "SceneMemory", "SceneObject", "SpatialConfig", "SpatialPipeline", "compute_relations",
    "depth_to_metres", "frame_from_dict", "search_record",
    "LATEST_NAMING", "NAMING_ENGINES", "NamingEngine", "naming_engine",
]
