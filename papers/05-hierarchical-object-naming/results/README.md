# Stored results

Every number of the paper is read from or recomputed from these files (`../README.md`, "Paper to results").
`SHA256SUMS` lists every file here except this one (`sha256sum -c SHA256SUMS` from this folder).

| Folder | Files |
|---|---|
| `runs/` | The final runs: every method calibrated once on the 200 calibration scenes and tested once on the 100 test scenes. `final_e1_*.json`: E1, ScanNet's annotated instances as tracks; `final_e2_*.json`: E2, the tracks of the robot's tracker; `wsr` the paper's bound (the betting bound of Waudby-Smith and Ramdas), `hb` its ablation (Hoeffding-Bentkus). `*.names.jsonl.xz`: per test track and method, the name said at each decision frame at the calibrated point. `paper_numbers.json`: the numbers the paper derives from them. |
| `sensitivity/` | `e7_*.json`: the E1 run of the paper's rule with one setting changed (alpha 0.05 and 0.2, delta 0.05 and 0.2, half-life 2 s and 8 s, a finer name counted right, ScanNet's own WordNet keys as the truth). `validity/check_e7_*.json`: the same settings on 100 random splits of the calibration scenes, for the Valid column. |
| `ablation/` | The thresholds of the component breakdown that carry no guarantee, for the paper's rule and every method: `final_e{1,2}_none.json` (no calibration, the most lenient point of each grid), `final_e{1,2}_empirical.json` (the plug-in threshold: the most lenient point whose mean risk over the calibration scenes is at most alpha), each calibrated on the 200 calibration scenes and tested on the 100 test scenes; `check_e{1,2}_{none,empirical}.json`: the same on 100 random splits of the calibration scenes, for the Valid column. |
| `calibration_checks/` | The main settings on 100 random splits of the calibration scenes: `check_e{1,2}_wsr.json` (betting bound), `check_e{1,2}.json` (Hoeffding-Bentkus). |
| `human_check/` | The judge model's check of 300 first names (E5): `items.jsonl` (what the judge was shown: the annotated label and the word said), `wordnet_key.jsonl` (the truth sense and the loss's verdict, never shown to the judge), `export.json`, `batches.json`, `calls.jsonl` and `batches/` (the blind batches and their instructions), `outputs/` (the judge's answers as returned), `judgements.jsonl` and `collect.json` (the answers parsed), `score.json` (both passes against the loss). |
| `robot_nyu/scenes/` | The on-robot evaluation: one file per NYU Depth V2 scene (every labelled object, its track and the names said) and `summary.json` (Table III). |

## Run files

A run file (`run_oracle.py`) holds `settings` (its command line), `counts` and `calibration_counts`, the scene lists,
and per method its threshold grid, the calibrated point (`calibrated`), the results on the test scenes at that point
(`test`: risk over tracks and per scene, coverage, named share, delay, finer names), the risk-coverage curve on the
test tracks (`curve`) and its area, and paired bootstrap intervals by scene of the rule minus each method. A
calibration check also holds per method `validity`: over its 100 splits, the share on which the declared rate held
(`valid_share`), the mean test risk and the mean coverage.

A names line is `{"method", "track", "truth", "frames", "names"}`: the track (`<scene>/<instance>` in E1,
`<scene>/t<tracker id>` in E2), its truth sense, its decision frames and the sense said at each (`null` for silence).

## Folders in the settings

The runs were made on rented cloud machines. Their input and output folders in `settings` are written as
placeholders:

| Placeholder | Folder |
|---|---|
| `<test_inputs>` | the test scenes' inputs: `detections/`, `scannet_annotations/`, `scannet200/` (`../data/prepare_scannet.sh`) |
| `<calibration_inputs>` | the same for the calibration scenes |
| `<outputs>`, `<calibration_outputs>` | where the runs were written |

The input files themselves are checked by hash: `../data/test_inputs.sha256` and `../data/calibration_inputs.sha256`.
