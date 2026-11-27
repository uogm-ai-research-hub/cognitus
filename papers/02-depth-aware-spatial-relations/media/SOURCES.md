# Sources of the images

Drawn by `python tools/studio/paper_pages 02` from this paper's stored results; nothing on them
is typed in by hand.

| On the banner | What it is | Read from |
|---|---|---|
| 13 | relations for each ordered pair of objects; 6 of them need metric depth | `src/cognitus_spatial/cognitus_spatial/engines.py`: `ENGINES["srm-v2"].relations` against `ENGINES["srm-v1"].relations` |
| 35 | objects of one NYU Depth V2 frame, each with a depth band, a 3D position and a reliability state | `examples/worked_example_frame395.json`: `objects` |
| 19 · 5 · 11 | objects with known, noisy and unknown depth: depth relations only where the depth is reliable | `examples/worked_example_frame395.json`: `objects[].quality` |

| Chart | Drawn from |
|---|---|
| `topdown.png` | `examples/worked_example_frame395.json`: `objects[].centroid_3d`, `d_p10`, `d_p50`, `d_p90`, `quality` |
