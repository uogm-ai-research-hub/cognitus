# A Real-time Spatial Relationship Modelling Framework for Autonomous Systems on Edge Devices

<p align="center">
  <img src="media/banner.png" width="100%" alt="Paper 01: under 3 ms of spatial reasoning per frame with each of six detectors, at most 0.26 % of a frame's time spent on the relations and the scene graph, relation recall 0.86 to 0.88 on 1,000 COCO images">
</p>

**Naveed Islam and Erhan Arslan** (University of Greater Manchester), **Ahmed Nait Chabane** (CESI Engineering
School), **Jawad Khan** (Gachon University). Manuscript, 2026.
In COGNITUS: the relation engine `srm-v1`, the first baseline of the series.

> An object detector says what is in a frame and where; it does not say how the objects are arranged. The framework
> adds two light geometric stages after any detector: spatial reasoning turns each ordered pair of boxes into
> explicit relations (left of, right of, above, below, near, overlap, on) by fixed rules on centroids, distances,
> IoU and edge contact, and scene representation stores them as a scene graph. Both stages are deterministic, need
> no training, and cost a small fraction of the detector's time, so the framework runs on an edge device.

<p align="center">
  <img src="media/rules.png" width="100%" alt="The seven relations drawn on two example boxes: left of and right of by the centroid gap, above and below, near by the centroid distance, overlap by IoU, and on by a small vertical gap with a shared width">
</p>
<p align="center"><sub>The seven rules on two example boxes, with the default thresholds of the platform's
<code>SpatialConfig</code> (the paper's values). The boxes are drawn for illustration.</sub></p>

## How it works

```mermaid
flowchart LR
    A["RGB frame"] --> B["Object detector<br/>YOLOv8, SSD300 or Faster R-CNN"]
    B --> C["Boxes, classes,<br/>confidences"]
    C --> D["Spatial reasoning<br/>7 fixed rules on every ordered pair"]
    D --> E["Scene graph<br/>objects as nodes, relations as edges"]
    E --> F["The robot's behaviour"]
```

## Results

<p align="center">
  <img src="media/cost.png" width="78%" alt="Time per frame on a log scale: the relations and the scene graph take 0.29 to 5.52 ms with each detector, detection takes 225 to 3,165 ms">
</p>

| Detector | Frame rate | Relation precision | Relation recall | Relation F1 | Relations and scene graph |
|---|---|---|---|---|---|
| YOLOv8n | 4.9 | 0.355 | 0.866 | 0.504 | 0.37 ms |
| YOLOv8s | 2.4 | 0.313 | 0.870 | 0.460 | 1.18 ms |
| YOLOv8m | 1.5 | 0.298 | 0.868 | 0.444 | 1.93 ms |
| YOLOv8l | 2.5 | 0.306 | 0.871 | 0.452 | 1.12 ms |
| Faster R-CNN | 0.7 | 0.065 | 0.861 | 0.121 | 5.52 ms |
| SSD300 | 4.7 | **0.459** | **0.878** | **0.603** | 0.29 ms |

Frame rate and the relation scores: 1,000 COCO val2017 images, the relations from each detector's boxes against the
relations from the annotated boxes (`results/coco_evaluation/model_comparison.csv`, Table 1). Time of the two
geometric stages: the benchmark run (`results/performance/model_benchmark.csv`, Fig. 3).
[media/SOURCES.md](media/SOURCES.md) names the key of each number on the images.

## Try it

```bash
papers/01-real-time-spatial-relations/reproduce.sh numbers     # a CPU, no dataset needed
papers/01-real-time-spatial-relations/reproduce.sh parity      # srm-v1 against the original implementation
```

The first recomputes every derived number from the stored counts and ends with
`Every derived number agrees with the stored counts and tables.`; the second compares every relation the original
implementation produced on 200 scenes with the platform's engine. On the robot the engine is chosen by the
perception parameter `relation_engine` (`srm-v1` here; the default is `srm-v4`, paper 03).

## Contents

| Path | What it holds |
|---|---|
| `reproduce.sh` | the stored numbers recomputed (`numbers`), and the engine against the original implementation (`parity`) |
| `results/` | the stored outputs every number of the paper is read from, with `SHA256SUMS` ([results/README.md](results/README.md)) |
| `figures/` | three charts drawn by the original implementation from the stored tables |
| `media/` | the images of this page, drawn by `python tools/studio/paper_pages 01` ([media/SOURCES.md](media/SOURCES.md)) |
| `data/` | the script that fetches COCO val2017 and the detector weights, and their hashes |

## Method to code

The method is platform code (`src/cognitus_spatial/cognitus_spatial`); `srm-v1` is the configuration with the depth
stage switched off (`engines.py`: `engine("srm-v1")`, `depth_disabled=True`), so every relation is decided in the
image plane.

| Paper | Code |
|---|---|
| Framework: perception, spatial reasoning, scene representation (Fig. 1) | `engines.py` (`srm-v1`), `pipeline.py` (`SpatialPipeline`) |
| Visual perception: frame, detections, class, confidence and box (Eqs. (1) to (3), Algorithm 1) | `detection.py`: `Detector`, `Detection` (the robot's detector; the study ran the six detectors below through their own libraries) |
| Width, height and centroid of a box (Eqs. (4), (5)) | `relations.py`: `_bbox_centroid_2d` |
| The relation function (Eq. (6)) and Algorithm 2 | `relations.py`: `compute_relations` |
| Horizontal and vertical relations, tolerances `tau_x`, `tau_y` | `relations.left_of`, `right_of`, `above`, `below` |
| Near: centroid distance below `lambda` (Eq. (7)) | `relations._euclidean_2d`, `near_refined` |
| Overlap: IoU above `eta` (Eq. (8)) | `relations._iou_2d`, `overlap_refined` |
| On: vertical contact within `epsilon` and horizontal overlap above `delta` | `relations._horizontal_overlap`, `on_2d`, `on_refined` |
| Thresholds and their defaults (30 px, 30 px, 200 px, 0.1, 20 px, 10 px) | `config.py`: `SpatialConfig.tau_x`, `tau_y`, `lambda_near`, `eta_iou`, `epsilon_contact`, `delta_overlap` |
| Scene graph `G_t = (V_t, E_t)`: objects as nodes, relations as edges | `relations.RelationEdge`, `pipeline.SceneFrame` |

**Provenance.** The stored results come from the original implementation of the study; its evaluation code is not
available. The platform's engine `srm-v1` reproduces the original implementation relation for relation:
`src/cognitus_spatial/test/test_srm_v1_parity.py` compares every relation the original implementation produced on
200 scenes (`test/data/srm_v1_reference.json`) with the engine's output (`reproduce.sh parity`).

## Paper to results

| In the paper | Stored in `results/` | Figure here |
|---|---|---|
| Table 1: detection time, frame rate, precision, recall, F1 per detector | `coco_evaluation/model_comparison.csv`, from `coco_evaluation/full_results.json` | `figures/speed_vs_accuracy.png` (frame rate against F1) |
| Fig. 2: F1 per detector and relation | `coco_evaluation/per_relation_<detector>.csv` (F1) | `figures/f1_heatmap.png` |
| Fig. 3: time per module and detector | `performance/model_benchmark.csv` | |
| Fig. 6 (a) relations and (b) processing time against the number of objects | `performance/complexity_scaling.csv` | `figures/complexity_scaling.png` (with the scene-graph size) |
| Discussion: recall per detector, the cost of the geometric stages | `coco_evaluation/full_results.json`, `performance/model_benchmark.csv` | |
| Figs. 7 and 8: the outputs on single images | not stored: qualitative illustrations | |
| Table 2: four sequences on the Jetson Nano | not stored: see Data | |

The three charts were drawn by the original implementation from the stored tables; each value in them is a value of
the table named beside it.

## Reproducing

**The stored numbers** (a CPU, Python 3, no dataset):

```bash
papers/01-real-time-spatial-relations/reproduce.sh numbers
```

It checks `results/SHA256SUMS` and recomputes every derived number from the stored counts: precision, recall and F1
per relation and overall (from the summed TP, FP and FN), the match rate (matched share of the 5,169 annotated
objects), the frame rate (1000 over the mean detection time in milliseconds), the pair counts n(n-1) and time totals
of the scaling run, and the agreement of each table with its raw file.

**The engine against the original implementation** (pytest, and the platform's dependencies):

```bash
papers/01-real-time-spatial-relations/reproduce.sh parity
```

**The evaluation's inputs.** `data/fetch_coco.sh` fetches COCO val2017 and the instance annotations from
cocodataset.org and the six detectors' weights from their publishers, and checks them against `data/inputs.sha256`
and the image count and size. The study's protocol: the val2017 images with 2 to 15 annotated objects, 1,000 of them
(5,169 objects); YOLOv8n, s, m and l (Ultralytics), Faster R-CNN with a ResNet-50 FPN backbone and SSD300 with a
VGG-16 backbone (torchvision, COCO weights), inference only, confidence 0.5; the relations of Algorithm 2 on
the annotated boxes as the reference and on each detector's boxes as the prediction, detections matched to annotated
objects at IoU 0.5, each relation type counted as TP, FP or FN.

## Data

| Dataset | Use | Terms, and what is here |
|---|---|---|
| COCO val2017 ([cocodataset.org](https://cocodataset.org/)) | 1,000 images with 2 to 15 objects, and their instance boxes | images under their Flickr licences, annotations CC BY 4.0; fetched by `data/fetch_coco.sh`, not in this repository |
| YOLOv8 weights ([Ultralytics](https://github.com/ultralytics/assets)) | four detectors | AGPL-3.0; hashes in `data/inputs.sha256` |
| torchvision COCO weights ([download.pytorch.org](https://download.pytorch.org/models/)) | Faster R-CNN and SSD300 | BSD-3-Clause; hashes in `data/inputs.sha256` |
| Video sequences (Table 2) | YOLOv8n with TensorRT on the robot's Jetson Nano: warehouse, cafe and hospital (90 frames each), home (297 frames) | third-party clips, not distributed here; the table reports the timing of that run |

## Citation

```bibtex
@unpublished{islam2026realtime,
  author = {Naveed Islam and Erhan Arslan and Ahmed Nait Chabane and Jawad Khan},
  title  = {A Real-time Spatial Relationship Modelling Framework for Autonomous Systems on Edge Devices},
  note   = {Manuscript},
  year   = {2026}
}
```
