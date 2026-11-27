# Tools

Offline programs around the platform: the experiment harnesses of the papers, the measurement tools of the relation
engines, the builders of the platform's data, and the demo and video studio. The platform itself is in `src/`; each
paper's README in `papers/` says which of these folders reproduce it and how.

| Folder | What it holds | Used by |
|---|---|---|
| `depth_relations/` | The experiments of the depth-aware paper: threshold calibration, evaluation over three detectors and three configurations, latency, the measured setup facts, the worked example and the figures (`run.sh`) | `papers/02-depth-aware-spatial-relations` |
| `relation_extraction/` | The experiments of the selective relation extraction paper: support (E1), external benchmarks (E2), occlusion order (E3), figures (E8, E9), latency on the robot (E7), the tables (`report.py`) | `papers/03-selective-relation-extraction` |
| `answerability/` | The experiments of the measurement-grounded abstention paper: the perception harness over recorded scans, the decision rule, the language-model and VLM runs, the derived numbers | `papers/04-measurement-grounded-abstention` |
| `track_naming/` | The experiments of the hierarchical object naming paper: evidence, decision, loss, calibration, compared methods, ScanNet runs (E1, E2), the human check (E5), the robot run on NYU Depth V2 | `papers/05-hierarchical-object-naming` |
| `figures/` | The papers' figures drawn from real measured scenes and stored results | papers 04 and 05 |
| `scenes/` | Readers of recorded RGB-D datasets (ScanNet `.sens`, OpenEQA HM3D, ARKitScenes) as one kind of frame | the harnesses above |
| `srm_v3/`, `srm_v4/` | Measurement of the relation engines: srm-v3's frozen reference and latency; srm-v4 against srm-v3 and on NYU Depth V2's labelled frames | engine development (`src/cognitus_spatial/engines.py`) |
| `vocabulary/` | Builders of the platform's object vocabulary and its place and support counts (`src/cognitus_spatial/cognitus_spatial/data/`) | the platform's data |
| `detector/` | The TensorRT FP16 engine of the detector, built on the robot | `scripts/install.sh`, `make engine` |
| `studio/` | Demo videos and promotional stills rendered from session logs, the images of the papers' READMEs drawn from their stored results (`paper_pages/`), and the scene probe that scenario authors use | `make studio`, `media/promo/`, `papers/*/media/`, `src/cognitus_sim/scenarios/` |

The harnesses of papers 04 and 05, the scene readers, the figures and the srm-v4 measurement keep their tests beside
their code (`test_*.py`; `make test` runs them on the robot); the harnesses of papers 02 and 03 are checked by their
papers' reproduction scripts (the worked example value by value, every table recomputed from the stored records). The
harnesses find the platform through `PYTHONPATH=src/cognitus_spatial` and each other through their folder names, so
the folders keep these names.
