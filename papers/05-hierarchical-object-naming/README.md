# Risk-Controlled Hierarchical Object Naming for Trustworthy Open-Vocabulary Perception

<p align="center">
  <img src="media/banner.png" width="100%" alt="Paper 05: 65 % of objects named on 100 unseen ScanNet scenes, 10.1 % named wrongly on average against a declared 10 %, 3.5x fewer wrong names than the detector on the robot">
</p>

**Erhan Arslan, Naveed Islam, William Puech and Mansoor Ihsan**, Historic Environment Scotland, University of Greater
Manchester and University of Montpellier. Manuscript, 2026.
In COGNITUS: the naming engine `naming-v2`, the default.

> Over a few seconds a detector may call the same chair a chair, a throne and a couch. The robot does not repeat
> any single frame: it pools everything the detector said about the object into the categories of the WordNet
> hierarchy and says the most specific name the evidence supports, "chair" when the labels agree, "furniture" when
> they agree only at that level, and nothing before that. How much agreement is enough is calibrated on 200 scenes,
> so that the expected share of wrongly named objects in a new scene stays at or below a chosen rate (10 %) with a
> chosen confidence (90 %).

<p align="center">
  <img src="media/track.png" width="92%" alt="One chair over 12 seconds: the detector's label flips between chair, throne, couch, swivel chair and infant bed, while the robot stays silent until the evidence for chair passes the calibrated threshold and then keeps saying chair">
</p>
<p align="center"><sub>One chair in a robot recording (NYU Depth V2, <code>furniture_store_0001a</code>), read from
<code>figures/track_naming.json</code>: the detector's label changes from frame to frame; the robot waits until the
pooled evidence for "chair" passes the calibrated threshold, says it once and keeps it.</sub></p>

## How it works

```mermaid
flowchart LR
    A["RGB-D frames"] --> B["Open-vocabulary detector<br/>one label per frame"]
    B --> C["Tracker<br/>one track per object"]
    C --> D["Fading evidence<br/>half-life 4 s"]
    D --> E["Pooled into the WordNet<br/>categories above each label"]
    E --> F{"Most specific category<br/>whose share passes<br/>the threshold?"}
    F -- "yes" --> G["Say its name once<br/>chair, furniture, ..."]
    F -- "not yet" --> H["Stay silent"]
    K["Learn-then-Test<br/>on 200 calibration scenes"] -. "sets the threshold" .-> F
```

The rule commits to its first name: once it names an object, it says the same name for the rest of the track, so
whether a name is wrong is decided at a single moment, and a person who was told "chair" is never told "furniture"
later.

## Results

<p align="center">
  <img src="media/curves.png" width="72%" alt="Objects named wrongly against objects named on 100 unseen ScanNet scenes: the proposed rule names more objects than every compared method at the same error rate">
</p>

| Setting (test scenes never used for calibration) | Objects named | Named wrongly | The detector's own labels |
|---|---|---|---|
| E1: 100 ScanNet scenes, ground-truth tracks | **65.2 %** (1,216 of 1,864) | 10.1 % per scene on average | 10.0 % named at the same rate |
| E2: the same scenes, the robot's own tracker | **56.1 %** | 8.5 % per scene on average | 8.8 % named at the same rate |
| On the robot: 29 NYU Depth V2 recordings, another camera | **49 %** (490 of 999) | 137 wrong names | 477 wrong names |

Every number comes from `results/` (`runs/final_e1_wsr.json`, `runs/final_e2_wsr.json`,
`robot_nyu/scenes/summary.json`); [media/SOURCES.md](media/SOURCES.md) names the key of each number on the images.

## Try it

```bash
papers/05-hierarchical-object-naming/reproduce.sh numbers     # about 15 s on a CPU, no dataset needed
python papers/05-hierarchical-object-naming/examples/one_track.py
```

The first recomputes every number and figure of the paper from the stored results and ends with
`Level 1 reproduced: every output equals the stored one.`; the second prints the chair above frame by frame
([examples/one_track.txt](examples/one_track.txt)). On the robot the engine is chosen by the perception parameter
`naming_engine` (`naming-v2`, the default, or the earlier `naming-v1`).

## Contents

| Path | What it holds |
|---|---|
| `reproduce.sh` | the three reproduction levels below |
| `results/` | the stored outputs every number of the paper comes from, with `SHA256SUMS` ([results/README.md](results/README.md)) |
| `figures/` | the LaTeX of Figs. 1 to 3, and the records Figs. 1 and 2 are drawn from |
| `examples/` | one tracked object, frame by frame, from the stored record (`one_track.py`, its output `one_track.txt`) |
| `data/` | scene lists, detector settings, input hashes, and the scripts that fetch and lay out the public inputs |
| `media/` | the images of this page, drawn from `results/` and `figures/` by `python tools/studio/paper_pages 05` ([media/SOURCES.md](media/SOURCES.md)) |

## Method to code

The rule is part of the platform (`src/cognitus_spatial`); the experiments' harness is `tools/track_naming`, and the
figures are drawn by `tools/figures`.

| Paper | Code |
|---|---|
| Evidence of a track, fading (Section III-B, Eq. (4)) | `cognitus_spatial/tracking.py`: `TrackName`, `LabelBelief`; `TrackingConfig.label_half_life_s` (4 s). Harness: `tools/track_naming/evidence.py` |
| Pooling into the WordNet categories, information content (Section III-C, Eqs. (5), (6)) | `cognitus_spatial/track_naming.py`: `Tree`, `Tree.pool`, `category_tree`, `MIN_INFORMATION` (one bit) |
| The decision: smoothed share, most specific passing category, commitment (Section III-D, Eqs. (7) to (9)) | `track_naming.most_specific`, `tracking.TrackName.decide`; `TrackingConfig.min_evidence` (prior, 1.5) and `name_share` (threshold, 0.78). Harness: `tools/track_naming/decision.py` |
| The word said for a category | `track_naming.said_word`, `track_naming.lemma` |
| The naming loss (Section III-E) | `tools/track_naming/loss.py` |
| Calibration: Learn-then-Test, betting and Hoeffding-Bentkus p-values (Section III-F, Eqs. (11), (12)); the thresholds without a guarantee of the component breakdown (Section IV-F) | `tools/track_naming/calibrate.py` |
| Compared methods and ablations (Section IV-B) | `tools/track_naming/baselines.py`, `decision.py` |
| Metrics (Section IV-C) | `tools/track_naming/metrics.py`, `paper_numbers.py` |
| ScanNet v2 as distributed, oracle tracks | `tools/track_naming/scannet.py` |
| E1 (ground-truth tracks) and E2 (the robot's tracker) | `tools/track_naming/run_oracle.py`, inputs by `detect_scannet.py` |
| Human validation of the loss (Section IV-H) | `tools/track_naming/name_judge.py` |
| On-robot evaluation on NYU Depth V2 (Section IV-I) | `tools/track_naming/nyu_pilot.py` |
| Figures | `tools/figures/track_naming_curves.py`, `tools/figures/track_naming_figures.py`, `tools/figures/track_naming_robot_frames.py` |

**Version.** The tracker names its tracks with the engine chosen by `naming_engine` (`TrackingConfig`, and the
perception parameter of the same name): `naming-v2` is this paper's rule and the default; `naming-v1` is the earlier
per-track label vote, kept as a selectable baseline. The detector, depth chain and relation engine of every run here
are the platform's, configured as on the robot (`data/detection_settings.json`: prompt-free YOLOE-26s, confidence
0.25, image size 640, relation engine `srm-v4`, tracker `min_hits` 3 and `max_age_s` 2.0).

## Paper to results

| In the paper | Stored in `results/` | Made by |
|---|---|---|
| Table I, E1 and E2, the rule and every compared method at its calibrated point | `runs/final_e{1,2}_wsr.json` (`methods.<m>.calibrated`, `methods.<m>.test`) | `run_oracle.py` |
| Its Valid column (100 splits of the calibration scenes) | `calibration_checks/check_e{1,2}_wsr.json` | `run_oracle.py` without `--calibration-scenes` |
| Home-risk intervals, named counts, first names, lowest-risk segments | `runs/paper_numbers.json` | `paper_numbers.py` from the runs and their names files |
| Table II, components (track evidence alone, with commitment, with the hierarchy, both) | `runs/final_e{1,2}_wsr.json`, Valid from `calibration_checks/check_e{1,2}_wsr.json` | `run_oracle.py` |
| Table II, the threshold: no calibration, plug-in, Hoeffding-Bentkus | `ablation/final_e{1,2}_{none,empirical}.json`, `runs/final_e{1,2}_hb.json`; Valid from `ablation/check_e{1,2}_{none,empirical}.json`, `calibration_checks/check_e{1,2}.json` | `run_oracle.py --bound none`, `empirical`, `hb` |
| Fig. 4 | `runs/final_e1_wsr.json` (`methods.<m>.curve`) | `track_naming_curves.py` |
| Table III | `sensitivity/e7_*.json`, Valid from `sensitivity/validity/check_e7_*.json` | `run_oracle.py` with one setting changed |
| Section IV-H | `human_check/score.json` (pass `judge_a`) | `name_judge.py` |
| Table IV | `robot_nyu/scenes/summary.json`, one file per scene beside it | `nyu_pilot.py` on the robot |
| Fig. 3 | `figures/track_naming.json` | `track_naming_figures.py replay`, `draw` on the robot |
| Fig. 1 | `figures/robot_frames.json`, from `robot_nyu/scenes/` | `track_naming_robot_frames.py draw` on the robot |

## Reproducing

Python 3.10 or later with NumPy, SciPy, OpenCV and Numba (the platform's `cognitus_spatial` imports them), and `xz`
and `sha256sum`. Every command runs from the repository root and writes to `papers/05-hierarchical-object-naming/out/`.

**Level 1: every number and figure from the stored results** (a CPU, no dataset).

```bash
papers/05-hierarchical-object-naming/reproduce.sh numbers
```

It checks `results/SHA256SUMS`, recomputes `paper_numbers.json` from the four runs and their names files (the script
first checks that the counts and risks it recomputes equal those the runs store), scores the two judge passes of the
human check, redraws the three figures' LaTeX, reruns the example, and compares each output with the stored one byte
for byte.

**Level 2: calibration and test again** (a CPU; `JOBS=8` runs eight runs at a time). It needs, per scene set, the
detections and the ScanNet annotation files:

```bash
D=papers/05-hierarchical-object-naming/data
$D/prepare_scannet.sh <scannet>/scans <scannet>/scannetv2-labels.combined.tsv $D/test_scenes.txt inputs/test
$D/prepare_scannet.sh <scannet>/scans <scannet>/scannetv2-labels.combined.tsv $D/calibration_scenes.txt inputs/calibration
$D/fetch_scannet200_ids.sh inputs/test/scannet200 && $D/fetch_scannet200_ids.sh inputs/calibration/scannet200
papers/05-hierarchical-object-naming/reproduce.sh runs inputs/test inputs/calibration
```

It checks the inputs against `data/test_inputs.sha256` and `data/calibration_inputs.sha256`, runs the 32 runs of
the paper (E1 and E2 under both bounds, the eight sensitivity rows and their validity, the four calibration checks,
the eight runs of the component breakdown's thresholds without a guarantee)
and compares each new run with the stored one, field by field. The detections are the platform's detector run on the
ScanNet frames (level 3).

**Level 3: detection** (a GPU). It needs ScanNet's `.sens` files of
the scenes and the detector weights (`models/`, as for the robot):

```bash
papers/05-hierarchical-object-naming/reproduce.sh detect <scannet>/scans $D/test_scenes.txt inputs/test
papers/05-hierarchical-object-naming/reproduce.sh detect <scannet>/scans $D/calibration_scenes.txt inputs/calibration
```

**On the robot** (Section IV-I, Table IV, Figs. 1 and 3). The 29 NYU Depth V2
raw scenes of `data/nyu_scenes.txt` are converted with the platform's reader, one archive per scene type of the NYU
raw dataset (`python -m cognitus_sim.nyu_raw <archive>.zip --scene <scene> --fps 0 --out data/sequences_full`), and
run through the robot's TensorRT detector, perception chain and tracker with the threshold of `final_e2_wsr.json`:

```bash
python tools/track_naming/nyu_pilot.py <out> data/sequences_full/* --labelled nyu_depth_v2_labeled.mat \
    --calibration papers/05-hierarchical-object-naming/results/runs/final_e2_wsr.json
```

Fig. 3 is drawn from that run by `tools/figures/track_naming_figures.py` (`replay`, then `draw`); the fixed
selection criteria of the drawn track are in `figures/track_naming.json` (`criteria`). Fig. 1 is drawn from the stored rows of the run
by `tools/figures/track_naming_robot_frames.py draw` with the labelled set; its frame criteria are in
`figures/robot_frames.json` (`criteria`).

## Data

| Dataset | Use | Terms, and what is here |
|---|---|---|
| ScanNet v2 ([scan-net.org](http://www.scan-net.org/)) | 200 train scans calibrate, 100 val scans test | ScanNet Terms of Use: no ScanNet file is in this repository. Here: the scene lists, the input hashes and our outputs |
| ScanNet200 class ids | the evaluated classes | fetched from the ScanNet repository at a pinned commit by `data/fetch_scannet200_ids.sh` |
| NYU Depth V2 ([cs.nyu.edu/~silberman](https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html)) | 29 raw scenes and the labelled set, on the robot | fetched from the official site; not in this repository |
| WordNet 3.0, LVIS v1 categories | the category tree | built into the platform's vocabulary (`src/cognitus_spatial/cognitus_spatial/data/`) |

## Human check of the loss

A judge model (Claude Opus 5.5) read 300 first names said by the rule, 150 specific and 150 general, in two blind
passes, each with 10 % of the items repeated; it never saw the loss's verdict (`results/human_check/`). One of the
authors then checked all 300 items one by one and confirmed the first pass without a change, so the paper reports
that pass.

## Citation

```bibtex
@unpublished{arslan2026naming,
  author = {Erhan Arslan and Naveed Islam and William Puech and Mansoor Ihsan},
  title  = {Risk-Controlled Hierarchical Object Naming for Trustworthy Open-Vocabulary Perception},
  note   = {Manuscript},
  year   = {2026}
}
```
