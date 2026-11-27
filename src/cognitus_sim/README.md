# cognitus_sim

Simulation and evaluation tooling (package version 1.0.0). Recorded NYU Depth V2 raw scenes replayed through the
full chain are the reproducible demo mode, on the robot itself as well as on a PC.

| | |
|---|---|
| `nyu_raw.py` (`nyu_raw_convert`) | NYU Depth V2 raw → registered RGB-D sequences (local zip or remote range requests) |
| `player_node.py` (`dataset_player`) | the dataset player: the library of recorded scenes on this machine, played as if they came from the camera (`/cognitus/dataset/*` topics; load, play, pause, stop, loop on `/cognitus/dataset/command`) |
| `library.py`, `playback.py` | the scene library (scenarios whose sequence is present) and the player's state machine, ROS-free and unit-tested |
| `scenario_node.py` | a simulated person who asks the loaded scene's questions out loud, taking turns |
| `recorder_node.py` | writes runs: one session in simulation; on the robot the rules below |
| `runs.py`, `live_log.py` | which run goes where (ROS-free, unit-tested), and the light record of live runs with its retention |
| `session.py` | the session log format: scene graphs with relations, support edges, gravity source and context tags; speech, questions, searches, audio |
| `replay.py` | the same chain without ROS (`make replay`), recording the same session format |
| `scenarios/*.yaml` | scene, sequence, playback rate and questions (seven scenes; `dining_room_0003` and `furniture_store_0001a` held out for evaluation) |

Sessions are what the demo videos are made from: `tools/studio` renders them today (`make studio`), and the COGNITUS
Console (robot screen and video front end) takes over that role.

## What the robot keeps
The recorder runs with the stack on the robot (`limo_pro.launch.py`, `record:=true`):

| Run | Kept in | Content |
|---|---|---|
| recorded scene (dataset input) | `<data_dir>/sessions/<scene>/` | one session per scene: a run is written to `.<scene>.partial` and replaces the scene's previous session when it reaches its end; a run stopped before its end is kept only when the scene has no session yet (`complete` false in its meta); a run cut short (another scene loaded, the input switched, a shutdown) is dropped, so a half session never replaces a good one; no pictures are copied (the frames come from the scene files) |
| live camera | `<data_dir>/live/<YYYYmmdd-HHMMSS>/` | a light record per Activate and per switch to the camera after it, in chunks (a new folder at midnight and every 20 MB): a sparse scene summary (written only when the stable facts change, at most once a second), the questions taken and the text of what was said and searched; no pictures or sound; pruned every hour: records older than 30 days or beyond 200 MB in total are deleted, oldest first, never the newest |
| live camera, Record on | `<data_dir>/sessions/live-<YYYYmmdd-HHMMSS>/` | the Console's Record toggle (off by default): a full session with the camera images (colour JPEG at the scene-graph rate, depth PNG) in its own `sequence/` folder, so the Console replays it like a scene and a live demo can become a video; at most 30 minutes, not started with less than 5 GB free and closed cleanly when the space falls below that or the disk fails; never deleted automatically (the Console shows the space and deletes them on request) |

Session files reach the disk at least every 5 s; a reader skips a last line torn by a power cut.

Session meta records the scene, the input, the relation engine, the detector, the language model and the hardware
report the run was made on (`/cognitus/platform`). The brain's episodic memory is kept separately, as before. The
recorder latches what it is writing on `/cognitus/recorder/state`.
