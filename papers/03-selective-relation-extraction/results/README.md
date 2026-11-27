# Stored results

Every number of the paper is read from these files (`../README.md`, "Paper to results"). `SHA256SUMS` lists every
file here except this one, and the two figure records in `../figures/` (`sha256sum -c SHA256SUMS` from this folder).
The files are the harness's outputs as written, with paths removed. The tools named are in
`tools/relation_extraction/`; `<nyu>`, `<or>`, `<bench>` and `<dets>` are the input folders of `../data/`.

| File | Written by | Feeds |
|---|---|---|
| `e1_support_final_test454.json` | `support.py run --split test --verified` in four shards (`--shard i/4`), then `support.py score` of the four shard files in shard order | Tables V, S3; Fig. 4 |
| `e1_frames/test_{0..3}.jsonl.xz` | the four shard files of E1 (`support.py run`), xz-compressed | `e1_support_final_test454.json` |
| `e4_support_ablation_test454.json` | `support.py run --split test --verified --ablate --settings every/raw detector/raw` in four shards, then `support.py score` | Table S4 |
| `e4_frames/abl_{0..3}.jsonl.xz` | the four shard files of E4, xz-compressed | `e4_support_ablation_test454.json` |
| `e3_occlusion_test654.json` | `occlusion.py run --ablate` in four shards, then `occlusion.py score` | Tables VI, S5 |
| `e2_benchmarks_all.json` | `benchmarks.py geometry`, then `benchmarks.py score` | Tables IV, S2 |
| `e2_geometry.jsonl.xz` | `benchmarks.py geometry`: what srm-v4 and srm-v3 measured for every benchmark question, xz-compressed | `e2_benchmarks_all.json` |
| `e7_latency_nyu.json` | `latency.py --frames 200` on the robot (Jetson Orin Nano 8 GB, 15 W) | Section IV-F, Table S7 |
| `tables.md` | `report.py results/ --out tables.md` from the five summaries above | every table, in one file |
| `../figures/e8_support_examples.json` | `figure_support.py --frames 557 1146 966` | Fig. S1 |
| `../figures/e9_scene_overview.json` | `figure_scene.py run`, then `draw` on frame 400 of reception_room_0003 | Fig. 1 |

## Keys of the summaries

- **E1, E4** (`rates`): `<regions>/<depth>/<engine>/<scope>`. Regions: `every` (every labelled region, structure
  included, as Silberman et al. score), `drawn` (the hand-drawn object masks), `detector` (the detector's masks
  matched to labelled instances). Depth: `raw` (the sensor's depth, holes left) or `filled` (the labelled set's
  inpainted depth). Engine: `srm-v1` to `srm-v4`; in E4, `srm-v4-<change>` is srm-v4 with that one change of
  `srm4.Options` switched off. Scope: `all` (every edge) or `measured` (only edges whose deciding test measured the
  support; the rest count as not stated). Each rate holds `rows`, `decided`, and `accuracy` (right holder),
  `accuracy_type` (right holder and type), `coverage` and `precision`, each as `[value, low, high]` with a 95 %
  bootstrap interval over frames (2,000 resamples, seed 0). `paired` holds the paired bootstrap differences
  (`srm-v4-minus-<other>`); `paths` (E1) the counts per deciding test, from which `tables.md` builds the
  cumulative columns of Fig. 4.
- **E3** (`rates`): `<regions>/<depth>/<engine>` with `precision`, `recall`, `f1` (`[value, low, high]`),
  `positives`, `negatives`, `left_out`, `unknown_on_positives` and `coverage`. UNKNOWN counts as not stated.
- **E2** (`rates`): `<benchmark>/<source>/<regions>/<depth>/<engine>/<category>`. Benchmark: `srgpt`
  (SpatialRGPT-Bench) or `cvb` (CV-Bench 3-D); source: `sun` (SUN RGB-D) or `hypersim`; regions: `given` (the
  benchmark's regions) or `detector` (the detector's mask matched to each region, the given region where none
  matches); depth: `measured` or `filled`. Each holds `n`, `forced` (the medians of the measured quantities compared
  on every question), `selective` (the relation states, among the decided questions), `coverage`, and for the
  detector setting `detector_covered` and `forced_on_covered`; intervals are Wilson 95 % intervals.
- **E7** (`engines.<engine>`): p50 and p95 in ms over the 200 frames of the end-to-end time (`wall`), the detector
  (`detect`), the depth stage and the relation engine with its stages, on all frames (`all`) and on the frames with at
  most 15 objects; `backend` is the detector's (`tensorrt`). The paper's "box rule" is srm-v1 and "box rule with
  depth" srm-v2.

## Per-frame records

A line of `e1_frames/` and `e4_frames/` is one NYU Depth V2 test frame: `frame` (0-based index into the labelled
set), `scene`, `instances_supported`, and `results.<regions>/<depth>.<engine>/<scope>`, the counts `support.py score`
sums: `rows`, `decided`, `right`, `right_type`, and per deciding test `<test>|rows`, `<test>|right`,
`<test>|right_type`. The intervals depend on the order of the frames, so the shard files are scored in shard order
(`test_0` to `test_3`).

A line of `e2_geometry.jsonl` is one benchmark question: `bench`, `id`, `cat`, `source`, `img` (the frame, relative
to the benchmark folder), `sensor`, `covered` (every region matched by a detection), and per
`<regions>/<depth>/<engine>` the two objects' measured quantities (`obj`: pixel, number of points, bearing, median
height, range and depth) and the relation states between them (`states`). `benchmarks.py score` reads it with the
benchmarks' answer files.

`reproduce.sh numbers` rescores E1 and E4 from these records and compares the result with the stored summaries; with
the two answer files it rescores E2 too.
