# Sources of the images

Drawn by `python tools/studio/paper_pages 03` from this paper's stored results; nothing on them
is typed in by hand.

| On the banner | What it is | Read from |
|---|---|---|
| 94.8 to 98.1 % | of the direction and distance questions of two public benchmarks answered right, with no training | `results/e2_benchmarks_all.json`: `rates.<benchmark>/<source>/given/measured/srm-v4/all.forced` over the four benchmark and source pairs (lowest, highest) |
| 88.7 % | of support holders right on the 22 % of NYU Depth V2 regions that are floor or seen standing on it | `results/e1_support_final_test454.json`: `paths.every/raw/srm-v4.ground` and `.ground_contact` (`right` / `rows`; share: their `rows` over all tests' `rows`) |
| 3.8 / s | scene graphs from one RGB-D image on the robot's Jetson Orin Nano at 15 W, detector included | `results/e7_latency_nyu.json`: `engines.srm-v4.all.wall.p50` (ms), `power_mode` |

| Chart | Drawn from |
|---|---|
| `scene.png` | `figures/e9_scene_overview.json`: `source`, `names`, `edges` (`holder`, `test`, `measured`), `relations.on` and the twelve other `relations.<label>` |
| `risk.png` | `results/e1_support_final_test454.json`: `paths.<regions>/raw/<engine>` (`rows`, `right` per test), `rates.<regions>/raw/srm-v1/all.accuracy` (box rule); regions every and detector, engines srm-v4 and srm-v3 |
