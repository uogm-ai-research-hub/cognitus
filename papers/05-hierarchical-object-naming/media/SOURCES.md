# Sources of the images

Drawn by `python tools/studio/paper_pages 05` from this paper's stored results; nothing on them
is typed in by hand.

| On the banner | What it is | Read from |
|---|---|---|
| 65 % | of the objects named on 100 unseen ScanNet scenes; the detector's own labels name 10 % at that rate | `results/runs/final_e1_wsr.json`: `methods.ours.test.tracks_named`, `methods.frame_argmax.test.tracks_named` |
| 10.1 % | of a scene's objects named wrongly on average; declared: 10 % at 90 % confidence | `results/runs/final_e1_wsr.json`: `methods.ours.test.home_risk`, `settings.alpha`, `settings.delta` |
| 3.5x | fewer wrong names than the detector on the robot: 137 against 477 | `results/robot_nyu/scenes/summary.json`: `all.names.category.wrong.k`, `all.names.frame.wrong.k` |

| Chart | Drawn from |
|---|---|
| `track.png` | `figures/track_naming.json`: `frames`, `colours`, `threshold`, `said` |
| `curves.png` | `results/runs/final_e1_wsr.json`: `methods.<m>.curve`, `methods.<m>.calibrated`, `settings.alpha` |
