# cognitus_console

The COGNITUS Console (package version 1.0.0): the robot's screen and the front end of the demo videos. One small
aiohttp server feeds one web app from either a recorded session (replay) or the running ROS 2 stack (live); both send
the same WebSocket messages. The Console does no perception: every object, relation, support edge, place estimate,
sentence and search it shows comes from the stack. The messages are built in `cognitus_console/state.py`.

| | |
|---|---|
| `cognitus_console/server.py` (`console`) | the server: front end, fonts and logo, camera and depth images as URLs, the WebSocket hub; command line for replay |
| `cognitus_console/replay.py` | a session folder played on its own clock, starting on Activate (or `--autostart`), optionally looping; the sessions next to it are its library (play, pause, stop, loop, load another) |
| `cognitus_console/live_node.py` (`console_live`) | ROS 2 node `console`: follows the scene graphs, speech, questions and searches of the running stack; the source selector drives the dataset player and perception's input |
| `cognitus_console/state.py` | the messages, the per-frame derivations of the studio (stable relations, place, cost medians), the robot state and the live source selector |
| `web/` | the front end: plain ES modules, HTML and CSS, no build step, no network access |
| `test/` | unit tests on a ten-frame kitchen fixture (`test/data/kitchen_fixture`) |

## Run
```bash
# replay a session on http://<host>:8080/ (robot screen: ?layout=robot, 1024x600; video capture: ?layout=video, 1920x1080)
PYTHONPATH=src/cognitus_spatial:src/cognitus_sim:src/cognitus_console \
  python -m cognitus_console.server sessions/<session> --loop

# follow the running stack (after colcon build of cognitus_msgs and cognitus_console)
ros2 run cognitus_console console_live --ros-args -p port:=8080
```
Replay options: `--speed`, `--loop`, `--autostart`, `--audio` (the browser plays the recorded speech), `--sessions`
(the recorded sessions offered on the robot screen; default the session's parent folder), `--host`, `--port`,
`--root` (the checkout holding `tools/studio/fonts` and `media/brand`). Live parameters: `host`, `port`, `root`,
`camera_info_topic`, `depth_range_m`, `max_image_hz`, `title`, `sensor`, `detector`, `settings_dir`
(`cognitus_console/live_node.py`).

## Screen
- **Robot layout** (1024x600 touchscreen): a start screen with Activate; then the face view (animated face, subtitles)
  or the panel view (camera with outlines and distances, top-down map, scene graph, subtitles), or the scenes view
  (the source selector: recorded scenes as cards with picture, room type and length; play / pause, stop, loop; the
  switch to the live camera, enabled when the robot's camera can be started, which then starts it; the Record toggle for a full live session with
  images, with the space the recordings take and a button that deletes them), or the system view (the hardware the
  robot discovered: capabilities, sensor profile, compute, cameras, sound, screen, lidar, drive base, findings; and
  Forget everything, which deletes the robot's memories); touch buttons for the view switch, the scenes, the system and
  sleep, and Ask: a tap opens the conversation as "Hey Kogi" does (the person talks to the robot by voice). After Activate the robot introduces itself; its onboarding question (what to keep an eye out for) appears
  as a touch card (answer by voice or by touch). A red "REC" badge shows while a recording runs. While motion runs a large STOP button joins the band.
- **Video layout** (1920x1080): the panels of the studio videos at their exact positions, the face small next to the
  subtitles, and the title card.
- Measured facts, inferred support (`PROBABLY ON`, dashed) and undecided edges (`? N undecided`, a count only) look
  different; the place estimate reads as a guess ("looks like a kitchen 74 %").

## Tests
```bash
PYTHONPATH=src/cognitus_spatial:src/cognitus_sim:src/cognitus_console python -m pytest -q src/cognitus_console/test
```
