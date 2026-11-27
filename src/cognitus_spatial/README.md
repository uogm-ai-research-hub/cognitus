# cognitus_spatial

The spatial perception core of COGNITUS, with no ROS dependency (package version 4.0.0). Its versioned engines are
the relation engines (`relation_engine`, `engines.py`) and the naming engines (`naming_engine`, `tracking.py`).

| Module | What it does |
|---|---|
| `engines.py` | the versioned relation engines: `srm-v4` (srm-v3 with slope-aware depth tests and measured support, default), `srm-v3` (physical relations on instance masks, frozen baseline), `srm-v2` (depth-aware boxes) and `srm-v1` (2D boxes) as baselines |
| `srm4.py`, `geometry4.py`, `forest4.py`, `relations4.py`, `kernels4.py` | srm-v4: slope-aware depth tests, an object's own depth layer as its points, one floor-refined gravity, ground root by plane consensus, support and occlusion tests that tell a contact or an occluder from a visibility cut; every change switchable (`srm4.Options`) |
| `srm3.py` | srm-v3 for one frame, staged and timed: gravity → grid → object points → structure → regions → support forest → occlusion → relations |
| `gravity.py`, `scene_geometry.py` | gravity (camera mount, or estimated from depth); back-projection, normals, the structure layer (floor, levels, walls), object points, region map |
| `support_forest.py`, `occlusion.py`, `physical_relations.py` | one holder per object with measured or inferred provenance; boundary depth test; the thirteen relations, each TRUE / FALSE / UNKNOWN |
| `kernels.py` | numba-compiled kernels of the srm-v3 layer (numba is a hard dependency) |
| `depth_features.py`, `back_projection.py`, `relations.py` | box depth descriptor (p10/p50/p90, dispersion, valid ratio, KNOWN/NOISY/UNKNOWN), 3D centroid and the box predicates of srm-v1 / srm-v2 |
| `config.py`, `profiles.py` | thresholds and sensor profiles (`limo_dabai`, `nyu_kinect`): trusted depth range, gravity source, floor height bound, depth-noise and motion bounds for tracking |
| `detection.py` | ultralytics wrapper: YOLOE prompt-free (continuous perception; its TensorRT engine `<stem>_fp16.engine` when it exists), YOLOE text prompts (search by name), YOLO-World / YOLO for the baselines; non-object names routed by `data/non_object_names.tsv` |
| `pipeline.py`, `compact.py` | detector + relation engine for one RGB-D frame → `SceneFrame` (objects, relations, support edges, gravity source, context tags, stage times); the edges a physical engine's frame need not carry, and their rebuild |
| `mount.py`, `ego_motion.py`, `depth_view.py` | the camera mount measured from the floor and the sensor's depth noise law; the camera's own image motion between frames; the coarse depth view that tells an object not seen from one that could not be seen |
| `tracking.py` | stable object identities across frames, label belief with alternatives, physical gating, re-acquisition; the versioned naming engines: `naming-v2` (hierarchical naming with a guaranteed error rate, default) and `naming-v1` (per-track label vote, baseline) |
| `track_naming.py` | naming-v2: the name as specific in the WordNet hierarchy as the track's evidence supports, at a risk certified by calibration |
| `appearance.py`, `colour_names.py` | an object's colour and size for telling one from another of its kind; its colour in basic colour names, and a colour word checked against it |
| `memory.py`, `evidence.py`, `place.py`, `object_map.py`, `object_store.py` | scene memory (what is in view, what was seen, which relations are stable: margin-weighted evidence over time, with hysteresis and viewpoint caps; UNKNOWN adds nothing) and the place estimate ("looks like a kitchen"); the objects of a place kept in its map across visits, on disk |
| `language.py` | deterministic fact text for the language model; only measured facts are phrased |
| `grounding.py`, `naming.py`, `vocabulary.py` | keyframe buffer and search by name, measured by the active relation engine; a person's name for an object matched to the detector's label; the indoor words and the detector's vocabulary |
| `warmup.py` | compiles the numba kernels before anything else claims the address space (Jetson) |

```python
from cognitus_spatial import Detector, ObjectTracker, depth_to_metres, engine
from cognitus_spatial.profiles import tracking

pipeline = engine("srm-v4").pipeline("limo_dabai", Detector("yoloe-26s-seg-pf.pt"))
pipeline.set_intrinsics(camera_info.k)
tracker = ObjectTracker(tracking("limo_dabai"))
frame = tracker.update(pipeline.process(bgr, depth_to_metres(depth_mm)))
```

Every change to the srm-v3 layer is checked against the parity fixture (`test/test_srm_v3_parity.py`). Methods of the
engines: [papers/](../../papers/) (srm-v1: 01-real-time-spatial-relations, srm-v2: 02-depth-aware-spatial-relations,
srm-v4 with srm-v3 as its base configuration: 03-selective-relation-extraction; naming-v2:
05-hierarchical-object-naming); srm-v3's stages are specified in the module docstrings. Module overview: [docs/MODULES.md](../../docs/MODULES.md#1-spatial-perception).
Tests: `make test`.
