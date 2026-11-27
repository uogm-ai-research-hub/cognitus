# Sources of the images

Drawn by `python tools/studio/paper_pages 01` from this paper's stored results; nothing on them
is typed in by hand.

| On the banner | What it is | Read from |
|---|---|---|
| < 3 ms | of spatial reasoning per frame with each of six detectors; detection takes 225 to 3,165 ms | `results/performance/model_benchmark.csv`: `Reasoning (ms)`, `Detection (ms)` |
| 0.26 % | of a frame's time at most goes to the relations and the scene graph | `results/performance/model_benchmark.csv`: (`Reasoning (ms)` + `Representation (ms)`) / `Total (ms)`, the largest of the six detectors |
| 0.86 to 0.88 | recall of the relations from each detector's boxes against COCO's annotated boxes, 1,000 images | `results/coco_evaluation/model_comparison.csv`: `Recall` |

| Chart | Drawn from |
|---|---|
| `rules.png` | the thresholds of `src/cognitus_spatial/cognitus_spatial/config.py` (`SpatialConfig`); the boxes are drawn for illustration |
| `cost.png` | `results/performance/model_benchmark.csv`: `Detection (ms)`, `Reasoning (ms)`, `Representation (ms)` |
