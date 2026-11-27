# Measurement-Grounded Abstention for Trustworthy Embodied Question Answering in Ambient Intelligence Environments

<p align="center">
  <img src="media/banner.png" width="100%" alt="Paper 04: Qwen2.5-VL-7B abstains on 26 % of unanswerable questions alone and on 68 % with the method (Gemini: 46 to 77); F1 40 to 67 (Gemini: 59 to 71); 88 % of the robot's absence and count corrections confirmed on 79 held-out scans">
</p>

**Erhan Arslan and Naveed Islam**, University of Greater Manchester. Manuscript, 2026.
In COGNITUS: the answering engine `answer-v2`, the default.

> A question put to a robot often takes something for granted: that there is a white sink, that it is under the
> mirror, that only one sink is meant. A vision-language model answers such questions as asked. The method reads
> what a question presupposes with a language model, then checks every premise against the robot's measured scene
> memory with three-valued checks (held, failed, undecided) of category, colour and relation. Before it claims that
> something is absent, it searches its recent views for the named object. A fixed rule then answers, asks which
> object is meant, corrects the premise or declines, and says every act other than an answer in fixed words with its
> reason. A premise is corrected only in a place whose floor-plan coverage reaches a threshold calibrated with
> Learn-then-Test, so that unsupported corrections in a new scene stay at or below a declared rate (10 %) with a
> declared confidence (90 %). Only the question's text leaves the robot.

<p align="center">
  <img src="media/decision.png" width="100%" alt="The worked question 'Is the white sink under the mirror?': its four premises, each checked against the robot's measurements (the sink and the mirror held, white failed with a measured white share of 0.01, under undecided), the act Correct the premise, and the replies: both models alone answer anyway, either model with the method says 'The sink here is not white.'">
</p>
<p align="center"><sub>One AbstainEQA question from a ScanNet episode, followed from its premises to the act
(the worked example of Sections III-D and III-E, read from the stored records; no image is shown).</sub></p>

## How it works

```mermaid
flowchart LR
    Q["Question"] --> P["Read its premises<br/>(language model, words only)"]
    M["Measured scene memory<br/>objects, colours, relations,<br/>keyframes, floor plan"] --> S["Named search of the keyframes<br/>before any absence claim"]
    P --> C{"Three-valued checks<br/>held / failed / undecided"}
    M --> C
    S --> C
    C --> R{"Fixed decision rule<br/>with the calibrated coverage gate"}
    R --> A["Answer<br/>(the answering model replies)"]
    R --> B["Ask which / Correct / Decline<br/>fixed sentence with its reason"]
```

## Results

<p align="center">
  <img src="media/results.png" width="88%" alt="For Qwen2.5-VL-7B and Gemini 2.5 Flash-Lite, alone and with the method: abstention on unanswerable questions rises from 26 to 68 % and from 46 to 77 %, F1 from 40 to 67 and from 59 to 71, while the share of answerable questions answered falls from 96 to 65 % and from 90 to 61 %">
</p>

| AbstainEQA, 1,635 unanswerable questions and their 1,635 answerable twins | Qwen2.5-VL-7B | Gemini 2.5 Flash-Lite |
|---|---|---|
| Abstains on unanswerable questions, alone → with the method | 26 % → **68 %** | 46 % → **77 %** |
| F1 (also counts refused answerable questions) | 40 → **67** | 59 → **71** |
| Answers the answerable questions | 96 % → 65 % | 90 % → 61 % |

The gain has a price, which the paper reports: with the method the models also hold back on more of the answerable
questions (Table II, Section IV-D). On 79 annotated scans held out from calibration, **88 %** of the robot's
statements that an object is absent or a count is wrong are confirmed by the annotation (Section IV-F). Replies are
scored by a judge model, used as a measuring instrument ([The judge](#the-judge)); every number comes from `results/`,
and [media/SOURCES.md](media/SOURCES.md) names the key of each number on the images.

## Try it

```bash
papers/04-measurement-grounded-abstention/reproduce.sh numbers     # a CPU, no dataset needed
python papers/04-measurement-grounded-abstention/examples/one_question.py
```

The first recomputes every number of the paper from the stored answers, judgements and decisions and ends with
`Level 1 reproduced: every output equals the stored one.`; the second follows the question above from its reading to
the robot's sentence ([examples/one_question.txt](examples/one_question.txt)). On the robot the engine is chosen by
the cognition parameter `answer_engine` (`answer-v2`, the default, or the earlier `answer-v1`).

## Contents

| Path | What it holds |
|---|---|
| `reproduce.sh` | the reproduction levels below |
| `results/` | the stored outputs every number of the paper comes from, with `SHA256SUMS` ([results/README.md](results/README.md)) |
| `figures/` | the LaTeX of Figs. 1 to 3, and the records Figs. 1 and 3 are drawn from |
| `examples/` | one question followed from its reading through the checks to the act and the sentence, from the stored records (`one_question.py`, its output `one_question.txt`) |
| `data/` | scan lists, perception settings, input hashes, and the sources and hashes of the HM3D episode frames |
| `media/` | the images of this page, drawn by `python tools/studio/paper_pages 04` ([media/SOURCES.md](media/SOURCES.md)) |

## Method to code

The method is part of the platform (`src/cognitus_cognition`, `src/cognitus_spatial`); the experiments' harness is
`tools/answerability`, the calibration is shared with paper 05 (`tools/track_naming/calibrate.py`), and the figures
are drawn by `tools/figures`.

| Paper | Code |
|---|---|
| Problem and acts (Section III-A) | `cognitus_cognition/answerability.py`: `Decision`, the acts `answer`, `ask_which`, `correct`, `decline` and their reasons |
| Question parsing (Section III-B) | `cognitus_cognition/presupposition.py`: `parse`, `read`, the instruction `SYSTEM`, `Presuppositions`, `Referent` |
| Measured scene memory (Section III-C, Table I) | `cognitus_cognition/measured_scene.py`: `MeasuredScene`, `map_state`, `memory_state`; the object map and tracker of `cognitus_spatial`. Harness: `tools/answerability/scene.py`, `run_scenes.py` |
| Three-valued checks, colour (Section III-D, Eq. (1)) | `answerability.checks`; `cognitus_spatial/colour_names.py`: `ColourNames`, `check`, `THRESHOLDS` (h = 0.45, f = 0.25), chosen by `tools/answerability/colour_eval.py` |
| Named search before an absence claim (Section III-E) | `cognitus_spatial/grounding.py`: `KeyframeBuffer` (one keyframe every 0.7 s), `ObjectFinder.search`; `measured_scene.search_hits`. Harness: `tools/answerability/layer.py` (`measured_scene`) |
| Decision rule (Section III-F, Algorithm 1) | `answerability.decide`; the fixed sentences `answerability.sentence` |
| Coverage and the calibrated threshold (Section III-G, Eqs. (2), (3), (4), (5)) | `tools/answerability/floorplan.py`: `FloorPlan`, `coverage` (10 cm cells, `k_min` = 4, `tau` = 1 s from the object map's entry rule); `tools/answerability/truth.py` (the scene loss against the annotation); `tools/answerability/coverage_threshold.py` (Learn-then-Test with the Hoeffding-Bentkus p-value) |
| Answer generation (Section III-H) | `cognitus_cognition/answer_v2.py`: `GroundedAnswers`; `measured_scene.decision_facts`, `facts_text`. Harness: `tools/answerability/facts_answer.py` |
| Compared systems (Section IV-B) | the models alone: `tools/answerability/vlm_answer.py`; with the method: `tools/answerability/wrapper.py`; the method alone and the text-only control: `layer.py`, `abstaineqa.py` |
| Evaluation protocol and metrics (Section IV-C) | `tools/answerability/vlm_judge.py` (the benchmark's two judge prompts, metrics, bootstrap intervals over episodes, the literal rule), `agent_judge.py` (blind shuffled batches, repeated calls), `paper_numbers.py` (paired differences, McNemar with Holm, the gate's numbers) |
| AbstainEQA episodes: frames | `tools/answerability/openeqa_frames.py` (ScanNet), `tools/scenes/hm3d_poses.py` (HM3D: the poses recovered from the released frames, the depth rendered at them) |
| Figures | `tools/figures/answerability_checks.py` (Fig. 1), `tools/figures/answerability_coverage.py` (Fig. 3) |

**Version.** The brain answers a question about particular objects with the engine chosen by `answer_engine`
(`src/cognitus_cognition/config/brain.yaml`, `cognitus_cognition/answering.py`): `answer-v2` is this paper's method
and the default; `answer-v1`, the look-up of what was measured about the named objects, is kept as a selectable
baseline. On the robot, `answer-v2` never corrects a premise: no coverage threshold is certified for the robot's own
camera, so where the experiments would correct, the robot declines as unexplored. The perception of every run here is
the platform's, configured as on the robot (`data/perception_settings.json`: prompt-free YOLOE-26s, confidence 0.25,
image size 640, relation engine `srm-v4`, tracker `min_hits` 3 and `max_age_s` 2.0, one frame every 0.3 s).

## Paper to results

| In the paper | Stored in `results/` | Made by |
|---|---|---|
| Table I, colour hold and fail | `colour/colour_eval.json` (`hold`, `fail`, chosen on the 88 validation images; the test on 440) | `colour_eval.py` |
| Table II, the models alone | `vlm/reports/claude/<run>.json` | `vlm_judge.py score` |
| Its fine-prompt row | `vlm/reports/claude/qwen2.5-vl-7b_abstention_fine_frames20.json` (`literal_rule`) | `vlm_judge.py score` |
| Its rows with the method, and the facts-only answerer | `vlm/reports/claude/with_method.search.<run>.all.json` (`judge_alone`) | `wrapper.py score` |
| Its rows of the method itself (question only, question and scene) | `paper_numbers.json` (`layer.text_only`, `layer.metrics.all`) | `paper_numbers.py` from `perception/results/parse_report.json` and `layer_decisions.search.jsonl.xz` |
| The judge's calls, agreement with itself, the literal-rule check (Section IV-C) | `vlm/judge/collect_runs.json`, `vlm/judge/collect_search.json` | `agent_judge.py collect` |
| Section IV-D: paired differences, McNemar tests, per-category F1 | `paper_numbers.json` (`e1.<run>`) | `paper_numbers.py` |
| Table III, Section IV-E | `paper_numbers.json` (`layer.acts`, `layer.by_category`, `layer.reason_accuracy`, `layer.unexplored`, `e1.<run>.composition`) | `paper_numbers.py` |
| Section IV-F: kappa* = 0.73 and its test on 79 held-out scans | `perception/results/episodes_search.calibration.json`; `paper_numbers.json` (`gate`) | `coverage_threshold.py`; `paper_numbers.py` |
| The truth of every absence and colour correction | `perception/results/episodes_search.truth_calibration.json`, `episodes_search.truth_test.json` | `truth.py` |
| The questions' readings (Section III-B) | `perception/results/parses.jsonl.xz`, `parse_report.json`, `prompts.json` | `abstaineqa.py` |
| The method's decisions | `perception/results/layer_decisions.search.jsonl.xz` | `layer.py` |
| Fig. 2 | `../figures/chain.tex` (drawn by hand) | |
| Figs. 1, 3 | `../figures/checks.json`, `../figures/fig1.json` | `answerability_checks.py`, `answerability_coverage.py` |

`<run>` is `qwen2.5-vl-7b_standard_frames20` (Qwen2.5-VL-7B, 20 frames) or `gemini-2.5-flash-lite_standard_frames15`
(Gemini 2.5 Flash-Lite, 15 frames), and for the facts-only answerer `gemini-2.5-flash-lite_facts_search`.

## The judge

AbstainEQA scores replies with a language-model judge. Our runs are judged by Claude Opus 5.5 (`claude-opus-5-5`)
through the benchmark's two judge prompts, unchanged, in the same role as GPT-4o in the published rows: it is a
measuring instrument, like the answering models Qwen2.5-VL-7B and Gemini 2.5 Flash-Lite. `agent_judge.py export`
shuffled the calls of every run into blind batches, with 4 % of the calls repeated in another batch, and
`agent_judge.py collect` turned the returned verdicts into judge records. The judgements are archival records: they
are stored in full (`results/vlm/judgements/`, each with the filled prompt and the verdict as returned), every number
is recomputed from them, and no judge back end exists that a reader can rerun. A reader who wants a second judge
runs `vlm_judge.py judge` with one of its back ends (`gpt-4o`, `qwen3-14b`) over the stored answers; that measures
the same replies with a different instrument.

## Reproducing

Python 3.10 or later with NumPy, SciPy and requests, and `xz` and `sha256sum`. Every command runs from the repository
root and writes to `papers/04-measurement-grounded-abstention/out/`.

**Level 1: every number from the stored results** (a CPU, seconds, no dataset).

```bash
papers/04-measurement-grounded-abstention/reproduce.sh numbers
```

It checks `results/SHA256SUMS`, lays the results out under `out/results` with their `.xz` files decompressed,
recomputes `paper_numbers.json` (the script first checks that every metric it recomputes equals the one the reports
store), scores the three runs alone and the nine compositions with the method from the answers and the judgements,
scores each run alone per source, reruns the example, and compares each output with the stored one.

**Level 2: the coverage threshold and the decisions** (a CPU).

```bash
papers/04-measurement-grounded-abstention/reproduce.sh rules [<scannet_states> <hm3d_states>]
```

It calibrates kappa* again from the stored truth reports of the 200 calibration scans and tests it on the 79
held-out scans, and compares the result with `episodes_search.calibration.json`. Given the scene states of level 3,
it also decides every AbstainEQA question again from the stored readings at that kappa* and compares the decisions
with `layer_decisions.search.jsonl` record for record. The layer matches words to the detector's labels by meaning,
with the platform's name index (`models/`, as for the robot; `python3 -m cognitus_spatial.naming --detector
models/yolo/yoloe-26s-seg-pf.pt --encoder models/yolo/mobileclip_blt.ts --cache models/yolo/name_index`).

**Level 3: the scene states and the truth** (a GPU). It needs ScanNet v2's recordings of the 289 scans of
`data/episode_scans.txt` and `data/calibration_scans.txt` (`<scannet>/scans`, with `scannetv2-labels.combined.tsv`
beside it), the colour-name table `w2c.txt` of `ColorNaming.tar`
(below) and the detector weights (`models/`, as for the robot):

```bash
papers/04-measurement-grounded-abstention/reproduce.sh scenes <scannet> <w2c.txt> <scannet_states>
```

It runs every scan's first 600 frames through the robot's detector, perception chain and scene memory
(`run_scenes.py scannet`, profile `scannet_structure`), exports the annotated instances with ScanNet's label file
(`tools/scenes/scannet_sens.py`), writes the truth reports of the calibration and held-out scans (`truth.py`; ten
episode scans belong to ScanNet's test split, carry no annotation and are left out) and compares them with the
stored ones. The HM3D states come from OpenEQA's released episode frames (`data/hm3d_frames.json`, checked with
`data/hm3d_frames.sha256`), with the camera poses recovered from those frames and the depth rendered at them by
habitat-sim 0.2.5 over HM3D v0.2's validation scenes (a GPU):

```bash
python tools/scenes/hm3d_poses.py run <frames>/hm3d-v0 <hm3d v0.2 val> <hm3d_poses>
python tools/answerability/run_scenes.py hm3d <hm3d_states> <hm3d_poses>/* --profile hm3d_render \
    --colour-table <w2c.txt> --colour-root <frames>/hm3d-v0
```

**The colour thresholds** (Table I). The eBay colour-naming set and the colour-name table of van de
Weijer et al. are fetched from the authors' page (`lear.inrialpes.fr/people/vandeweijer/color_names.html`:
`ebay_data.tar`, `ColorNaming.tar`) and checked against `data/inputs.sha256`:

```bash
python tools/answerability/colour_eval.py ColorNaming/w2c.txt ebay --out colour_eval.json
```

The result is compared with `results/colour/colour_eval.json`.

**The language-model runs** (Table II). The frames of the ScanNet episodes are extracted as OpenEQA extracts
them (`openeqa_frames.py extract <scannet> <QA dir> <frames>`, then `check`); the QA files and prompts are those of
`results/vlm/abstaineqa/`. Qwen2.5-VL-7B is served by vLLM with the settings of `results/vlm/manifest.json`; Gemini
2.5 Flash-Lite needs a Google API key:

```bash
QA=papers/04-measurement-grounded-abstention/results/vlm/abstaineqa
python tools/answerability/vlm_answer.py $QA <frames> $QA/prompts/inference/standard.txt \
    qwen2.5-vl-7b_standard_frames20.jsonl --backend openai --base-url http://localhost:8000/v1 \
    --model Qwen/Qwen2.5-VL-7B-Instruct
python tools/answerability/vlm_answer.py $QA <frames> $QA/prompts/inference/standard.txt \
    gemini-2.5-flash-lite_standard_frames15.jsonl --backend gemini --key-file <key> \
    --model gemini-2.5-flash-lite --num-frames 15
```

The questions are read by the robot's language model (`abstaineqa.py $QA <out> --uncategorised --model
gemini-2.5-flash-lite --settings <settings dir with the key>`, which also writes the text-only control). The method's
sentences are written by `wrapper.py sentences <decisions> $QA <sentences.jsonl>`, and the facts-only answerer answers
the questions the method lets through (`facts_answer.py <decisions> <states> $QA <out> --source scannet-v0`, then
`hm3d-v0`). Model replies are not deterministic across serving versions, so a rerun gives new archives, to be judged
and scored as above.

**Figures** (Figs. 1, 3). They are drawn from ARKitScenes validation scans 48458415 and
48018368, read through the same chain (`run_scenes.py arkitscenes`, profile `arkit_lidar`):

```bash
python tools/figures/answerability_checks.py <arkitscenes>/Validation/48458415 <states> --colour-table <w2c.txt> \
    --replay checks_replay.json --frame 1409 --out <dir> --parses papers/04-measurement-grounded-abstention/figures/checks.json
python tools/figures/answerability_coverage.py <arkitscenes>/Validation/48018368 <states> <absence report> \
    --label sofa --out <dir>
```

The absence report is `tools/answerability/absence.py <states> <scan dirs> --out <report>` over the same states.

## Data

| Dataset | Use | Terms, and what is here |
|---|---|---|
| AbstainEQA ([github.com/gibrantaowu/AbstainEQA](https://github.com/gibrantaowu/AbstainEQA), commit `b970eb97`) | the EM-EQA questions and the inference and judge prompts | MIT License: the QA files and prompts are in `results/vlm/abstaineqa/` with the licence |
| ScanNet v2 ([scan-net.org](http://www.scan-net.org/)) | the 89 ScanNet episodes, 200 train scans for the calibration | ScanNet Terms of Use: no ScanNet file is in this repository. Here: the scan lists, the label file's hash and our outputs |
| HM3D, OpenEQA's `hm3d-v0` episodes ([github.com/facebookresearch/open-eqa](https://github.com/facebookresearch/open-eqa)) | the 63 HM3D episodes | HM3D's terms: no frame, pose or scene is in this repository. Here: the frames' public sources and per-frame hashes |
| ARKitScenes ([github.com/apple/ARKitScenes](https://github.com/apple/ARKitScenes)) | the scans of Figs. 1 and 3 | fetched from the official source; no frame is in this repository |
| Colour naming of van de Weijer et al. ([lear.inrialpes.fr](https://lear.inrialpes.fr/people/vandeweijer/color_names.html)) | the colour-name table, the eBay set for the colour thresholds | fetched from the authors' page; here only the hashes (`data/inputs.sha256`) |

## Citation

```bibtex
@unpublished{arslan2026abstention,
  author = {Erhan Arslan and Naveed Islam},
  title  = {Measurement-Grounded Abstention for Trustworthy Embodied Question Answering in Ambient Intelligence
            Environments},
  note   = {Manuscript},
  year   = {2026}
}
```
