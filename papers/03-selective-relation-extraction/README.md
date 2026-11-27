# Measured or Unknown: Selective Extraction of Spatial Relations between Objects from a Single RGB-D Image

<p align="center">
  <img src="media/banner.png" width="100%" alt="Paper 03: 94.8 to 98.1 % of the direction and distance questions of two public benchmarks answered right with no training; 88.7 % of support holders right on the floor regions of NYU Depth V2; 3.8 scene graphs per second on the robot">
</p>

**Erhan Arslan and Naveed Islam**, University of Greater Manchester. Manuscript, 2026.
In COGNITUS: the relation engine `srm-v4`, the default (its base configuration is `srm-v3`).

> A robot that describes a room from one RGB-D image should state a relation between two objects only where its
> sensor measured it. The method reads every relation as TRUE, FALSE or UNKNOWN: it back-projects the depth image,
> finds gravity and the room's structure surfaces, builds the points of every object from its own depth layer, and
> decides what holds up every object with a support forest whose edges record whether a test measured the support or
> a prior inferred it. Thirteen relations follow from that geometry, with a contact tolerance taken from the
> sensor's noise law; a relation the depth cannot settle, or one that rests on an inferred support edge, is UNKNOWN
> rather than FALSE. No stage is trained except the detector.

<p align="center">
  <img src="media/scene.png" width="100%" alt="One NYU Depth V2 frame: the support forest with an arrow from each object to its holder, measured edges solid and inferred edges dashed; the on(i, j) matrix, TRUE only for the pillow on the couch and the magazine on the cocktail table, UNKNOWN across the rows of the objects whose holder was inferred; and the 1,716 relation states of the frame: 146 TRUE, 1,244 FALSE, 326 UNKNOWN">
</p>
<p align="center"><sub>The output of <code>srm-v4</code> on one NYU Depth V2 frame (the record behind Fig. 1,
<code>figures/e9_scene_overview.json</code>; no image is shown): every holder is measured or inferred, and "on" is
stated only where the depth showed the contact.</sub></p>

## How it works

```mermaid
flowchart LR
    A["RGB-D image"] --> B["Detector: object masks<br/>(the only learned stage)"]
    A --> C["Depth only: points, gravity,<br/>structure surfaces"]
    B --> D["Regions and each object's points<br/>from its own depth layer"]
    C --> D
    D --> E["Support forest: measured tests first,<br/>priors last; every edge measured or inferred"]
    D --> F["13 relations, each TRUE, FALSE or UNKNOWN,<br/>within the sensor's noise tolerance"]
    E --> F
    F --> G["Scene graph"]
```

The depth-only stages run while the detector processes the colour image (Fig. 2); `on` and `attached to` are stated
only along measured support edges.

## Results

<p align="center">
  <img src="media/risk.png" width="88%" alt="Holders right against the share of regions given a holder, adding the support forest's tests in order: measured tests first reach 88.7 % on the floor regions and 69.8 % over 58.8 % of the regions; the priors bring every region to 62.4 %; srm-v3 lies below and the box rule reaches 33.6 %">
</p>

| What is measured | srm-v4 | Where |
|---|---|---|
| Direction and distance questions of CV-Bench and SpatialRGPT-Bench, on SUN RGB-D and Hypersim frames, no training | **94.8 % to 98.1 %** answered right | Table IV |
| Support holders on NYU Depth V2 (454 test frames, 8,348 regions): floor regions and objects seen standing on it (21.8 %) | **88.7 %** right | Fig. 4, Table V |
| ... every region decided by a measured test (58.8 %) | 69.8 % right | Fig. 4, Table V |
| ... every region, the priors included | 62.4 % right (the box rule of `srm-v1`: 33.6 %) | Fig. 4, Table V |
| Occlusions stated on NYUv2-OR's human contours (654 test frames, detector masks) | **83.8 %** agree with the human labels | Table VI |
| One scene graph on the robot's Jetson Orin Nano at 15 W, detector included (200 frames) | 263 ms median, **3.8 per second** | Section IV-F |

Every number comes from `results/` (`e2_benchmarks_all.json`, `e1_support_final_test454.json`,
`e3_occlusion_test654.json`, `e7_latency_nyu.json`); [media/SOURCES.md](media/SOURCES.md) names the key of each
number on the images.

## Try it

```bash
papers/03-selective-relation-extraction/reproduce.sh numbers      # a CPU, no dataset needed
python papers/03-selective-relation-extraction/examples/one_frame.py
```

The first recomputes every table and figure of the paper from the stored per-frame records and ends with
`Level 1 reproduced: every output equals the stored one.`; the second walks one test frame through the support
forest ([examples/one_frame.txt](examples/one_frame.txt)). `srm-v4` is the robot's default relation engine
(perception parameter `relation_engine`).

## Contents

| Path | What it holds |
|---|---|
| `reproduce.sh` | the reproduction levels below |
| `results/` | the stored outputs every number of the paper comes from, the per-frame records they are scored from, the tables, and `SHA256SUMS` ([results/README.md](results/README.md)) |
| `figures/` | the LaTeX of Figs. 1, 2, 3 and 4, and the records Figs. 1 and S1 are drawn from |
| `examples/` | one NYU Depth V2 frame through the support forest, from the stored record (`one_frame.py`, its output `one_frame.txt`) |
| `data/` | fetch scripts for the public inputs, their hashes, the frame lists and the detector settings |
| `media/` | the images of this page, drawn by `python tools/studio/paper_pages 03` ([media/SOURCES.md](media/SOURCES.md)) |

## Method to code

The method is part of the platform (`src/cognitus_spatial/cognitus_spatial`); the experiments' harness is
`tools/relation_extraction`, on the NYU Depth V2 reader and matcher of `tools/srm_v4/measure.py`.

| Paper | Code |
|---|---|
| The pipeline (Section III, Fig. 2) | `srm4.analyse`: gravity, grid, structure, regions, forest, objects, occlusion, relations, in that order |
| Three-valued decisions (Section III-A, Eq. (1)) | `physical_relations.py`: `TRUE`, `FALSE`, `UNKNOWN`, `Relations.state` |
| Sensor tolerance: noise law and pair tolerance (Section III-B, Eqs. (2), (3)) | `srm3.PhysicalConfig.noise` (a, b) = (0.0011, 0.0016); `relations4.compute_relations4` (`eps`) and `kernels4.boundary_counts4`, `Options.noise_eps` |
| Points, gravity, structure surfaces, planarity (Section III-C, Eq. (4)) | `scene_geometry.back_project`, `gravity.estimate_up`, `scene_geometry.structure`; `geometry4.normals4`, `kernels4.grid_normals4` (`Options.slope_normals`, `edge_band`); floor-refined up (`floor_up`) |
| Regions and the points of an object (Section III-D, Fig. 3) | `geometry4.region_map4`, `ground_plane_regions4` (`ground_consensus`), `object_points4`, `kernels4.depth_layers4` (`points`, `slope_cores`) |
| Support forest with provenance (Section III-E, Table I, Eq. (5)) | `support_forest.support_forest` with `forest4.Solver4`: `decide` (the ordered tests ground, ground_contact, contact, surrounded, attached, then large, beneath, floor, cycle_broken), `cover` and `kernels4.cover4`; `Options.robust_base`, `slope_visibility`, `physical_tops`, `centroid_contact`, `surround_depth`, `beneath_not_occluder` |
| The thirteen relations (Section III-F, Table II) | `relations4.compute_relations4` on `physical_relations.compute_relations` (`Options.bearing_extents`, `on_above`, `same_surface`); occlusion by `srm4.boundary_votes` on `occlusion.py` (`overlap_unknown`) |
| Constants (Table S1, supplementary Section S2) | module constants of the files above; the sensor's in `srm3.PhysicalConfig` and `profiles.py` (`nyu_kinect`) |
| Reading the support and occlusion labels (supplementary Section S3) | `tools/srm_v4/measure.py` (`support_rows`, `consistent`, `match`); `tools/relation_extraction/occlusion.py` |
| E1, E4: support against human labels, and the ablation | `tools/relation_extraction/support.py` |
| E2: SpatialRGPT-Bench and CV-Bench 3-D | `tools/relation_extraction/benchmarks.py`, Hypersim frames by `hypersim.py` |
| E3: occlusion order against NYUv2-OR | `tools/relation_extraction/occlusion.py` |
| E7: latency on the robot | `tools/relation_extraction/latency.py` |
| Detections of the stored frames | `tools/relation_extraction/detect.py` |
| Tables from the results | `tools/relation_extraction/report.py` |
| Figs. 1, S1 | `tools/relation_extraction/figure_scene.py`, `figure_support.py` |

Every change of srm-v4 over srm-v3 is a field of `srm4.Options` and can be switched off on its own; the ablation
(Table S4) switches each off in turn. Its rows name the changes as follows: robust lowest height
`robust_base`, own depth layer `points`, bottom edge along inverse depth `slope_visibility`, ground plane with most
points `ground_consensus`, layers joined along inverse depth `slope_cores`, no normal near a depth edge `edge_band`,
planarity gate `slope_normals`, gravity refined by the ground `floor_up`, beneath not the occluder
`beneath_not_occluder`, surrounded depth window `surround_depth`, physical tops `physical_tops`, probe over the
outline `centroid_contact`. The occlusion table's "base noise model" row is srm-v4 with `noise_eps` off.

**Version.** The perception node runs the engine chosen by `relation_engine` (`cognitus_perception/config/perception.yaml`;
`engines.ENGINES`, `engines.LATEST`): `srm-v4` is this paper's method and the default. `srm-v3`, its base
configuration, is frozen; `srm-v1` (the "box rule" of the latency table) and `srm-v2` (the "box rule with depth")
are the earlier engines of the series. All three are kept as selectable baselines.

**srm-v3 parity.** `srm-v3` decides exactly as the frozen prototypes of the method:
`src/cognitus_spatial/test/test_srm_v3_parity.py` pins, on ten NYU Depth V2 training frames, its gravity, object
points, structure layer, region map, every support edge (holder, type and deciding test), the TRUE pairs of four
relations, the occlusion votes and where it abstains. `src/cognitus_spatial/test/test_srm_v4.py` checks that srm-v4
with every change off (`Options.srm_v3()`) decides as srm-v3 on the same frames.

## Paper to results

| In the paper | Stored in `results/` | Made by |
|---|---|---|
| Table IV, and S2 (the base configuration) | `e2_benchmarks_all.json`; per question `e2_geometry.jsonl.xz` | `benchmarks.py geometry`, `score` |
| Table V, and S3 (the drawn-object setting) | `e1_support_final_test454.json`; per frame `e1_frames/` | `support.py run --verified`, `score` |
| Fig. 4 (Section IV-D) | `e1_support_final_test454.json` (`paths`), its cumulative columns in `tables.md` (E5) | `report.py`; the coordinates are copied into `figures/risk.tex` |
| Table S4 | `e4_support_ablation_test454.json`; per frame `e4_frames/` | `support.py run --verified --ablate`, `score` |
| Table VI, and S5 (the hand-drawn object masks) | `e3_occlusion_test654.json` | `occlusion.py run --ablate`, `score` |
| Section IV-F, Table S7 | `e7_latency_nyu.json` | `latency.py` on the robot |
| Fig. S1 | `figures/e8_support_examples.json` | `figure_support.py --frames 557 1146 966` |
| Fig. 1 | `figures/e9_scene_overview.json` | `figure_scene.py run`, `draw` |
| Table III | which human evidence scores which relation | (no computation) |
| Table S6 | published results of other methods, quoted from their papers | (no computation) |

`results/tables.md` holds every table of the paper as `report.py` writes it from the five summaries; the keys of each
file are in [results/README.md](results/README.md).

## Reproducing

Python 3.10 or later with NumPy, SciPy, h5py, OpenCV and Numba (the platform's `cognitus_spatial` and the harness
import them), and `xz` and `sha256sum`. Every command runs from the repository root and writes to
`papers/03-selective-relation-extraction/out/`.

**Level 1: every number from the stored results** (a CPU, no dataset).

```bash
papers/03-selective-relation-extraction/reproduce.sh numbers
```

It checks `results/SHA256SUMS`, writes the tables from the five summaries with `report.py` and compares them with
`results/tables.md` byte for byte, rescores E1 and E4 from the per-frame records with `support.py score` and compares
each with the stored summary field by field, checks every coordinate of `figures/risk.tex` against the cumulative
columns of the tables, and reruns the example. With the two benchmarks' answer files it also rescores E2 from the
stored geometry records:

```bash
papers/03-selective-relation-extraction/data/fetch_benchmarks.sh questions --questions
papers/03-selective-relation-extraction/reproduce.sh numbers questions
```

**Level 2: the experiments again from the datasets** (a CPU; the four shards run in parallel). It needs the public
inputs (`data/`) and the detections of level 3:

```bash
D=papers/03-selective-relation-extraction/data
$D/fetch_nyu.sh nyu NYUv2_OR.zip or
$D/fetch_benchmarks.sh bench
papers/03-selective-relation-extraction/reproduce.sh nyu nyu or dets/nyu
papers/03-selective-relation-extraction/reproduce.sh benchmarks bench dets/bench
```

The first runs E1, E4 and E3 in four shards each, as the paper's runs were made, scores the shards in shard order
(the bootstrap intervals depend on the order of the frames; the values do not), redraws the record of Fig.
S1, and compares every output with the stored one, field by field except the commit; the second
does the same for E2. `NYUv2_OR.zip` is downloaded by hand from the link in the P2ORM repository; the script checks
its hash before it unpacks it.

**Level 3: detection** (a GPU). It needs the detector weights (`models/`, as for the robot;
`data/detection_settings.json`):

```bash
papers/03-selective-relation-extraction/reproduce.sh detect nyu bench dets/nyu dets/bench
```

It runs the detector over the 1,449 frames of the NYU labelled set and over the 554 benchmark frames
(`data/bench_images.txt`, which it also rebuilds from the questions and compares).

**Fig. 1** (a GPU) runs on frame 400 of the NYU Depth V2 raw scene reception_room_0003, converted with the
platform's reader (`data/frames.txt`):

```bash
papers/03-selective-relation-extraction/reproduce.sh overview <sequences>/reception_room_0003
```

**Latency** (E7) needs the robot's computer: a Jetson Orin Nano 8 GB in its 15 W power mode with the detector's
TensorRT engine built (`scripts/install.sh`). `reproduce.sh latency nyu` measures it and prints it next to the stored
values; timings are not expected to match to the millisecond, so it reports rather than compares.

### What can differ

The paper's detections were made with the detector's TensorRT FP16 engine on the robot. The PyTorch weights
(`yoloe-26s-seg-pf.pt`) on another GPU give masks that can differ in a few pixels, and a mask that crosses the match
threshold or a contact tolerance can move a decision; levels 1 and 2 on the stored detections are unaffected.

The stored runs record `"commit": "unknown"`: they were made before the code was moved into this repository, and the
harness and engine have been reorganised since. The paper's numbers are reproduced by the levels above on this
repository's code, which is what `reproduce.sh` compares against the stored files.

## Data

| Dataset | Use | Terms, and what is here |
|---|---|---|
| NYU Depth V2 labelled set, official split and support labels ([cs.nyu.edu/~silberman](https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html)) | E1, E4, E7, E8: 654 test frames, 454 of them index-verified | fetched from the official server by `data/fetch_nyu.sh` (`tools/srm_v4/measure.py fetch`); not in this repository |
| NYU Depth V2 raw scene reception_room_0003 | Fig. 1 | fetched from the official site; converted by `cognitus_sim.nyu_raw` |
| NYUv2-OR occlusion contours (P2ORM) | E3: 654 test frames | downloaded by hand from the P2ORM repository's link, under its terms; checked by hash |
| SUN RGB-D ([rgbd.cs.princeton.edu](https://rgbd.cs.princeton.edu/)) | E2: frames of both benchmarks | fetched from the official site by `data/fetch_benchmarks.sh`; not in this repository |
| SpatialRGPT-Bench ([a8cheng/SpatialRGPT-Bench](https://huggingface.co/datasets/a8cheng/SpatialRGPT-Bench)) | E2: relation questions | fetched from its Hugging Face repository |
| CV-Bench ([nyu-visionx/CV-Bench](https://huggingface.co/datasets/nyu-visionx/CV-Bench)) | E2: 3-D Depth and Distance questions | fetched from its Hugging Face repository |
| Hypersim ([apple/ml-hypersim](https://github.com/apple/ml-hypersim)) | E2: frames of both benchmarks | only the frames the questions use, from Apple's official archives (`tools/relation_extraction/hypersim.py fetch`) |

`data/inputs.sha256` holds the hashes of the input files the paper's runs read; `data/frames.txt` the frames of every
experiment (`data/support_frames_test454.txt`, `data/bench_images.txt`); `data/detection_settings.json` the
detector and its settings. No file of any dataset is in this repository, and no image drawn from one: the figures
built on dataset images are redrawn by the commands above.

## Citation

```bibtex
@unpublished{arslan2026selective,
  author = {Erhan Arslan and Naveed Islam},
  title  = {Measured or Unknown: Selective Extraction of Spatial Relations between Objects from a Single {RGB-D} Image},
  note   = {Manuscript},
  year   = {2026}
}
```
