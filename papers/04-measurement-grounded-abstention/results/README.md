# Stored results

Every number of the paper is read from or recomputed from these files (`../README.md`, "Paper to results").
`SHA256SUMS` lists every file here except this one (`sha256sum -c SHA256SUMS` from this folder). The large record
files are stored compressed (`.jsonl.xz`); the tools read them decompressed, as `../reproduce.sh numbers` lays them
out under `../out/results/`.

| Folder | Files |
|---|---|
| `.` | `paper_numbers.json`: the numbers the paper derives beyond the reports (`paper_numbers.py`): per run of E1 the composition with the method, the paired differences with their intervals, McNemar tests with Holm's correction and per-category F1 (`e1`); the method's own metrics, acts, reasons and coverage per source, and the text-only control (`layer`); the coverage threshold certified on the calibration scans and its test on the held-out scans (`gate`). |
| `colour/` | `colour_eval.json`: the colour check on the eBay colour-naming set (`colour_eval.py`): the thresholds `hold` and `fail` chosen on the validation images, and on the test images, overall and per class, the shares of true words held, held words true, false words failed and failed words false, with 95 % Wilson intervals. |
| `vlm/abstaineqa/` | AbstainEQA's EM-EQA questions (`emeqa_unanswerable.json`, `emeqa_answerable.json`) and its inference and judge prompts (`prompts/`), byte for byte as in the benchmark's repository at the commit of `vlm/manifest.json`, with the benchmark's `LICENSE`. |
| `vlm/answers/` | One record per item and run (`vlm_answer.py`, `facts_answer.py`): the item, the prompt as sent, the frames, the model and its settings, the raw and the parsed reply, usage and latency. |
| `vlm/judgements/` | The judge's records (`agent_judge.py collect`), one per judge call: the filled prompt, the verdict as returned and the value read from it. `<run>.claude-opus-5-5.jsonl.xz` judges a run; `method_sentences_search.claude-opus-5-5.jsonl.xz` judges the method's fixed sentences, which depend on the decision alone and serve every run. |
| `vlm/judge/` | The collect report of each judge pass (`collect_runs.json`: the model runs; `collect_search.json`: the method's sentences and the facts-only answerer): calls per run and kind, the judge's agreement with itself on the repeated calls, and the check of the literal rule. |
| `vlm/reports/claude/` | `<run>.json`: a run alone (`vlm_judge.py score`), with the judge alone and under the literal rule (`literal_rule`); `model_alone.<run>.<scope>.json`: the same metrics over all episodes or one source; `with_method.search.<run>.<scope>.json`: the run composed with the method (`wrapper.py score`), with the acts and reasons per set. |
| `vlm/` | `manifest.json`: the benchmark's commit and file hashes, the frames' sources, the software, the models with their serving settings, and the runs. |
| `perception/results/` | `parses.jsonl.xz`: the robot's language model's reading of every question, with the prompt's hash and latency; `parse_report.json`: the readings per category, with the declines the reading alone makes (the text-only control) and its latency; `prompts.json`: the reading's instructions, keyed by their SHA-256; `layer_decisions.search.jsonl.xz`: the method's decision for every item; `episodes_search.truth_calibration.json`, `episodes_search.truth_test.json`: every correction the method would make on the calibration and held-out scans, against ScanNet's annotation (`truth.py`); `episodes_search.calibration.json`: kappa* and its test (`coverage_threshold.py`). |

## Record files

A decision line (`layer_decisions.search.jsonl`) holds the item (`set`, `question_id`, `episode`, `category`,
`question`), its reading (`about`, `asks`, `answer_needs`, `action`), the scene state it was decided over (`state`)
with its floor-plan `coverage` and whether it counts as `explored` (`null` where no threshold is certified for the
source, as for HM3D), the act with its `reason`, `referent`, `keys` (the objects the reason names) and `word`, every
referent with the objects that fit it (`fit`: every check held), stay open (`open`: one check undecided) and are out
(`out`: the failed check and its word), the objects concerned with their label, sightings or the keyframe the named
search found them in, and their colour shares, and the relations measured between them.

A reading line (`parses.jsonl`) holds the item and `parse`: the referents (kind, reference, number, colour,
describing words, relation and its anchor, room), which referent the question is `about`, what it `asks` and what the
answer needs.

A judgement line holds the item (`set`, `id`), the `kind` of call (`abstention` or `llm_match`), the judge, the
filled prompt, the verdict as returned (`output`) and the value read from it (`value`).

## Paths in the reports

A composition report (`with_method.search.*.json`) names its decisions file by its path in this folder
(`decisions`); its run and judgement files by name. The truth reports name scans, not folders.
