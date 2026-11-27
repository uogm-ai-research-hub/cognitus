# Results

The outputs of the original runs are not available; `../reproduce.sh experiments` regenerates every one of them with
`tools/depth_relations/run.sh`, into `../out/` (or `OUT`). The files, by stage, and what each feeds in the paper:

| File under `out/` | Stage | Content | In the paper |
|---|---|---|---|
| `calibration/<dataset>/<variant>/calibrated_thresholds.json` | `calibrate` | the six fitted thresholds of the full and median configurations, and the objective at the defaults and after the search | Table 4 |
| `calibration/<dataset>/<variant>/sweep_log.json` | `calibrate` | every value tried by the coordinate descent, with its objective | Table 4 (pinned values) |
| `eval/<dataset>/<detector>/<variant>/results.json` | `evaluate` | the thresholds used, per test block and relation the TP, FP and FN counts and the per-frame counts, and their summaries across the blocks | Tables 5, 6, 7; Fig. 2 |
| `factsheet.json` | `analysis` | per cell and relation, F1 mean and standard deviation over the blocks, reference instances per block, the difference to depth off | Tables 5, 6, 7 |
| `detection_effect_<dataset>.json` | `analysis` | for detections matched to annotated objects, the gap between the median depth in the detected box and the reference median, beside the fitted `epsilon_on` | the discussion of Table 7 |
| `extent_agreement.json` | `analysis` | per dataset, the gap between the reference descriptor and the box descriptor of the same annotated object, by box size | Fig. 4 |
| `latency/latency_<dataset>.json` | `latency` | per detector, the median cost per frame of detection, descriptor, pair loop and graph construction, with each frame's object count | Table 8 |
| `protocol_facts.json` | `analysis` | frame counts, split and block sizes, the sensor mix of SUN RGB-D, the depth clipped by the valid range, the machine | Section IV |
| `worked_example_frame395.json` | `figures` | the descriptors of frame 395 (stored in `../examples/`) | Section III, Fig. 1 |
| `figures/fig_per_relation_r4.pdf` | `figures` | F1 per relation and configuration | Fig. 2 |
| `figures/fig_annotation_gap_r4.pdf` | `figures` | the descriptor gap, with the depth margin fitted on SUN RGB-D | Fig. 4 |
| `figures/Framework_v4.pdf`, `.png` | `figures` | the framework on frame 395 | Fig. 1 |

`<dataset>` is `sun_rgbd` or `nyu_v2`, `<detector>` is `ssd300`, `yolov8s` or `faster_rcnn` (the calibration runs
on the annotated boxes), and `<variant>` is `full`, `median` or `depth_off`.
