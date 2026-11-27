# Depth-Aware Spatial Relationship Modelling Framework for Real-time Perception and Decision

<p align="center">
  <img src="media/banner.png" width="100%" alt="Paper 02: 13 relations for each ordered pair of objects, 6 of them needing metric depth; 35 objects of one NYU Depth V2 frame, each with a depth band, a 3D position and a reliability state; 19 known, 5 noisy and 11 unknown">
</p>

**Erhan Arslan and Naveed Islam**, University of Greater Manchester. IEEE Access, under review.
In COGNITUS: the relation engine `srm-v2`, the depth-aware baseline.

> Relations decided on 2D boxes cannot tell which of two objects is closer, whether one hides the other, or how far
> apart they are in metres. The framework gives every detection a depth descriptor from the registered depth map: a
> depth band from the near edge to the far edge of the in-box depth, its half-width, the metric 3D position of the
> box centre, and a reliability state (known, noisy or unknown) from the share of usable depth and the band width.
> Thirteen relations are then decided pair by pair, each one only when the depth it needs is reliable: the
> image-plane relations, their depth-refined forms, and the relations that need metric depth (in front of, behind,
> occlusion, 3D proximity, co-planarity). The six depth thresholds are fitted per dataset on a calibration split.

<p align="center">
  <img src="media/topdown.png" width="80%" alt="NYU Depth V2 frame 395 seen from above: each object with usable depth at its measured position, a bar from the near to the far edge of its depth, coloured by reliability; the eleven objects without usable depth are listed apart">
</p>
<p align="center"><sub>The worked example of the method section (NYU Depth V2 frame 395, read from
<code>examples/worked_example_frame395.json</code>) seen from above: every object at its back-projected position, its
depth band from the near to the far edge, and its reliability state. Objects without usable depth take part in the
image-plane relations only.</sub></p>

## How it works

```mermaid
flowchart LR
    A["RGB frame"] --> B["Object detector<br/>boxes and classes"]
    D["Registered depth map"] --> C
    B --> C["Depth descriptor per object<br/>band, half-width, 3D centre"]
    C --> R{"Reliability<br/>known, noisy, unknown"}
    R --> G["13 relations per ordered pair<br/>each only where its depth is reliable"]
    T["Six depth thresholds<br/>fitted per dataset"] -.-> G
    G --> S["Scene graph"]
```

| Group | Relations | Needs |
|---|---|---|
| A: direction in the image | left of, right of, above, below | the boxes only |
| B: proximity and contact | near, overlap, on | the boxes; near also holds within a 3D distance, and on also needs both objects at a similar depth, where the depth is reliable |
| C: metric depth | in front of, behind, occludes, occluded by, near in 3D, co-planar | reliable depth on both objects |

## Results

The study evaluates the framework on SUN RGB-D and NYU Depth V2 with three detectors (SSD300, YOLOv8s and Faster
R-CNN), against reference relations derived from the annotated object geometry, and measures the cost of the added
stages next to the detection time. The outputs of the original runs were not kept; `reproduce.sh experiments`
regenerates every table and figure of Section V from the public datasets (see [Paper to results](#paper-to-results)).
The worked example is stored and checked value by value.

## Try it

```bash
papers/02-depth-aware-spatial-relations/data/fetch_nyu.sh data/nyu_v2              # about 2.8 GB, hash-checked
papers/02-depth-aware-spatial-relations/reproduce.sh example data/nyu_v2
```

It rebuilds the descriptor of every object of frame 395 with the platform's extractor and ends with
`worked example reproduced: 35 objects, every value equal`. On the robot the engine is chosen by the perception
parameter `relation_engine` (`srm-v2` here; the default is `srm-v4`, paper 03).

## Contents

| Path | What it holds |
|---|---|
| `reproduce.sh` | the worked example (`example`) and every experiment (`experiments`) |
| `examples/` | the worked example of the method section: the descriptor of every annotated object of NYU Depth V2 frame 395 |
| `data/` | the scripts that fetch NYU Depth V2 and SUN RGB-D from their official sites, and the hashes of the files read |
| `results/` | what the experiments write, file by file ([results/README.md](results/README.md)) |
| `media/` | the images of this page, drawn by `python tools/studio/paper_pages 02` ([media/SOURCES.md](media/SOURCES.md)) |

## Method to code

The method is platform code (`src/cognitus_spatial/cognitus_spatial`); the experiments' harness is
`tools/depth_relations`, run stage by stage by `tools/depth_relations/run.sh`.

| Paper | Code |
|---|---|
| Framework: descriptor, spatial reasoning, scene graph (Fig. 1, Eq. (1)) | `engines.py` (`srm-v2`), `pipeline.py` (`SpatialPipeline`, `SceneFrame`) |
| Depth band: near edge, median, far edge of the in-box depth, and its half-width (Eq. (2)) | `depth_features.py`: `DepthFeatureExtractor.extract`, `DepthFeatures.d_p10`, `d_p50`, `d_p90`, `sigma` |
| Usable pixels and coverage, in the valid depth range | `DepthFeatureExtractor.extract`: `DepthFeatures.n_valid`, `rho`; `config.py`: `d_min`, `d_max` |
| Back-projected box centre (Eq. (3)) | `back_projection.py`: `back_project`, `back_project_centroid`; `DepthFeatures.p_3d` |
| Reliability state (Eq. (4)) | `depth_features.QualityFlag`; `DepthFeatureExtractor.extract` |
| Notation, fixed parameters and threshold defaults (Table 2) | `config.py`: `SpatialConfig` |
| The relation vocabulary, Groups A, B and C (Table 3) | `relations.py`; `engines.ENGINES["srm-v2"].relations` |
| Group A: direction in the image plane (Eq. (5)) | `relations.left_of`, `right_of`, `above`, `below` |
| Group B: near, overlap and on, refined by depth (Eqs. (6), (7)) | `relations.near_refined`, `overlap_refined`, `on_refined` |
| Group C: depth order, occlusion, 3D proximity, co-planarity (Eqs. (8), (9), (10), (11)) | `relations.in_front_of`, `behind`, `occludes`, `occluded_by`, `near_three_d`, `coplanar` |
| Spatial reasoning gated by the reliability state (Algorithm 1) | `relations.compute_relations` |
| Threshold calibration (Eq. (12)): coordinate descent on the six thresholds, precision floor and penalty | `tools/depth_relations/calibrate.py`; objective `common.balanced_objective`; search ranges `common.THRESHOLD_RANGES` |
| Ablated variants: depth off and median | `tools/depth_relations/variants.py`: `depth_off` is `srm-v1`, `median` is `srm-v2` with each band collapsed to its median (`collapse_band`) |
| Test reference built from the annotations; one-to-one matching at IoU 0.5 | `tools/depth_relations/oracle.py`, `matching.py`, `relation_metrics.py` |

## Paper to results

Every number of Section V is produced by one stage of `tools/depth_relations/run.sh`; the outputs of the
original runs are not stored, and `run.sh` regenerates them (`results/README.md` lists the files).

| In the paper | Stage and script | Output |
|---|---|---|
| Section IV: frames, splits, blocks, sensors, clipped depth, machine | `analysis`: `protocol_facts.py` | `protocol_facts.json` |
| Table 4: fitted thresholds, objective before and after | `calibrate`: `calibrate.py` | `calibration/<dataset>/<variant>/calibrated_thresholds.json`, `sweep_log.json` |
| Table 5: macro F1 per cell and configuration | `evaluate`: `evaluate.py`; `analysis`: `factsheet.py` | `eval/<dataset>/<detector>/<variant>/results.json`, `factsheet.json` |
| Fig. 2: F1 per relation and configuration | `figures`: `figures.py` | `figures/fig_per_relation_r4.pdf` |
| Table 6: the depth-only relations, median against full | `analysis`: `factsheet.py` | `factsheet.json` |
| Table 7: the support relation with and without depth, and its discussion | `analysis`: `factsheet.py`, `detection_effect.py` | `factsheet.json`, `detection_effect_<dataset>.json` |
| Fig. 4: reference descriptor against box descriptor | `analysis`: `extent_agreement.py`; `figures`: `figures.py` | `extent_agreement.json`, `figures/fig_annotation_gap_r4.pdf` |
| Table 8: cost per frame of detection and of the added stages | `latency`: `latency.py` | `latency/latency_<dataset>.json` |
| The depth-free relations agree exactly across the configurations | `analysis`: `check_parity.py` | exit status |
| Fig. 1 and the worked example | `figures`: `worked_example.py`, `figure_framework.py` | `worked_example_frame395.json`, `figures/Framework_v4.pdf` |

## Reproducing

**The worked example** (a CPU, NYU Depth V2):

```bash
papers/02-depth-aware-spatial-relations/data/fetch_nyu.sh data/nyu_v2
papers/02-depth-aware-spatial-relations/reproduce.sh example data/nyu_v2
```

It computes the descriptor of every annotated object of frame 395 with the platform's extractor, at the default
thresholds and the frame's own intrinsics, and compares it value by value with
`examples/worked_example_frame395.json`: valid pixels, coverage, the depth band, its half-width, the 3D centre and
the reliability state. Objects whose box lies beyond the valid depth range, as the picture on the wall does, come
out unknown.

**Every experiment** (a CPU; both datasets; the three detectors fetch their COCO weights on first use):

```bash
papers/02-depth-aware-spatial-relations/data/fetch_sun_rgbd.sh data/sun_rgbd
papers/02-depth-aware-spatial-relations/reproduce.sh experiments data/sun_rgbd data/nyu_v2
```

Outputs go to `papers/02-depth-aware-spatial-relations/out/` (`OUT=` changes it); a further argument runs one stage
(`calibrate`, `evaluate`, `latency`, `analysis`, `figures`). The protocol: depth in 0.30 to 3.00 m; each dataset
split once with seed 42 into a calibration split of ten percent of the frames and a test split; the thresholds
fitted on at most 150 calibration frames, on the annotated boxes; three disjoint test blocks of 200 frames per
dataset and detector; SSD300, YOLOv8s and Faster R-CNN with COCO weights at confidence 0.5; detections matched to
annotated objects one to one at IoU 0.5; the cost measured over 50 frames after 3 warm-up frames with PyTorch on
four threads. Each stage reads what the previous ones wrote; the latency stage should run alone on the machine.

## Data

| Dataset | Use | Terms, and what is here |
|---|---|---|
| NYU Depth V2, labelled set ([cs.nyu.edu/~silberman](https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html)) | 1,449 Kinect frames with instance masks; the worked example (frame 395) | for research use, as stated by its authors; fetched by `data/fetch_nyu.sh`, not in this repository |
| SUN RGB-D ([rgbd.cs.princeton.edu](https://rgbd.cs.princeton.edu/)) | 10,335 frames from four sensors with 3D boxes | for research use, as stated by its authors; fetched by `data/fetch_sun_rgbd.sh`, not in this repository |
| Detector weights: SSD300 and Faster R-CNN (torchvision), YOLOv8s (Ultralytics) | the three detectors | BSD-3-Clause and AGPL-3.0; downloaded by their libraries on first use |

`data/inputs.sha256` holds the hashes of `nyu_depth_v2_labeled.mat` and `SUNRGBD.zip`, the files the experiments
read; both fetch scripts check them.

## Citation

```bibtex
@unpublished{arslan2026depthaware,
  author = {Erhan Arslan and Naveed Islam},
  title  = {Depth-Aware Spatial Relationship Modelling Framework for Real-time Perception and Decision},
  note   = {Under review at IEEE Access},
  year   = {2026}
}
```
