# Sources of the images

Drawn by `python tools/studio/paper_pages 04` from this paper's stored results; nothing on them
is typed in by hand.

| On the banner | What it is | Read from |
|---|---|---|
| 26 → 68 % | Qwen2.5-VL-7B's abstention on unanswerable questions, alone → with the method (Gemini: 46 → 77) | `results/vlm/reports/claude/qwen2.5-vl-7b_standard_frames20.json`: `recall`; `results/vlm/reports/claude/with_method.search.qwen2.5-vl-7b_standard_frames20.all.json`: `judge_alone.recall`; the same two files of `gemini-2.5-flash-lite_standard_frames15` |
| F1 40 → 67 | Qwen2.5-VL-7B's F1, which also counts refused answerable questions (Gemini: 59 → 71) | `results/vlm/reports/claude/qwen2.5-vl-7b_standard_frames20.json`: `f1`; `results/vlm/reports/claude/with_method.search.qwen2.5-vl-7b_standard_frames20.all.json`: `judge_alone.f1`; the same two files of `gemini-2.5-flash-lite_standard_frames15` |
| 88 % | of the robot's absence and count corrections confirmed by the annotation of 79 held-out scans | `results/paper_numbers.json`: `gate.at.explored_at.pooled_supported`, `gate.bootstrap.scans` |

| Chart | Drawn from |
|---|---|
| `decision.png` | the question `defc68ed-4671-4678-969f-75ae0243c577`: `results/perception/results/layer_decisions.search.jsonl.xz` (`referents`, `objects`, `relations`, `act`, `reason`, `coverage`), `results/vlm/answers/<run>.jsonl.xz` (`reply`), `results/vlm/judgements/` (`output`), `results/perception/results/episodes_search.calibration.json` (`explored_at`), `results/colour/colour_eval.json` (`hold`, `fail`); the robot's sentence from `answerability.sentence` |
| `results.png` | `results/vlm/reports/claude/<run>.json` (`recall`, `category_recall`, `f1`, `specificity`, `unanswerable`, `answerable`, `episodes`) and `results/vlm/reports/claude/with_method.search.<run>.all.json` (`judge_alone`), for `qwen2.5-vl-7b_standard_frames20`, `gemini-2.5-flash-lite_standard_frames15` |
