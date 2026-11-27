# Architecture

COGNITUS is a modular cognitive platform for robots and autonomous systems
that run on the edge. Its modules (spatial perception, grounded object
search, scene and episodic memory, cognition and grounded dialogue, voice,
motion and navigation, simulation and evaluation) are separate ROS 2 packages that talk
only through typed topics and services defined in `cognitus_msgs`. Each module
evolves in versions, and a newer version can replace an older one without
touching the rest, because the interfaces stay the same.

The modules running today turn an RGB-D camera stream into spoken, grounded
descriptions of a room, answers to questions about it and validated motion,
on the robot; only the language model runs in the cloud by default, and only
text reaches it. This document describes how they are composed, the data that flows
between them, and the decisions behind them. The module contracts and version
histories are in [MODULES.md](MODULES.md); the research behind the modules in
[papers/](../papers/); running the platform on the LIMO Pro in
[DEPLOYMENT.md](DEPLOYMENT.md).

## The chain in one picture

```
      two inputs, chosen at run time (/cognitus/input/select)
┌──────────────────────────────────────────┐
│ ORBBEC Dabai (robot, live camera)        │──►/camera/color/image_raw, /camera/depth/image_raw, …/camera_info
│ dataset_player (recorded NYU scenes)     │──►/cognitus/dataset/color/image_raw, …/depth/image_raw, …/camera_info
└──────────────────────────────────────────┘   bgr8; 16UC1 mm, registered to colour
                     │
                     ▼
┌─────────────────────────── cognitus_perception ──────────────────────────────┐
│ YOLOE-26s-seg-pf, prompt-free: instance masks for 4,585 names, no word list  │
│   (TensorRT FP16 engine on the robot); places, floor, walls, materials       │
│   → context tags                                                             │
│ cognitus_spatial, relation engine srm-v4 (parameter relation_engine):        │
│   gravity → object points → structure layer (floor, walls, table tops)       │
│   → support forest (measured or inferred) → boundary occlusion test          │
│   → 13 relations, each TRUE / FALSE / UNKNOWN                                │
│ tracker  →  stable identities, label belief with alternatives (kettle#1)     │
│ keyframe buffer + names matched to labels (MobileCLIP) → /cognitus/find_objects │──► /cognitus/scene_graph
└──────────────────────────────────────────────────────────────────────────────┘
                     │                                   ▲ find_objects
                     ▼                                   │
┌─────────────────────────── cognitus_cognition (brain) ───────────────────────┐
│ scene memory: what is in view, what was seen, which relations are stable,    │
│   where the robot appears to be ("looks like a kitchen")                     │
│ episodic memory: SQLite + FTS5 log of everything seen and said               │
│ object map of the place (with the motion stack): its objects across visits,  │
│   anchored to RTAB-Map's graph, found gone only on depth evidence            │
│ policy (quiet by default): greeting → one overview → watch list, changes     │
│ conversation (Brain v2): the language model chooses among the robot's tools  │──► /cognitus/utterance
│   → gate in code → the tools decide the facts (memory, search) → the model   │──► /cognitus/motion/plan
│   phrases them; motion commands validated against what was measured          │
│ turn-taking: never over a person, never about what has left the view         │
└──────────────────────────────────────────────────────────────────────────────┘
      ▲ /cognitus/question     ▲ /cognitus/person_speaking        │
      │                        │                                   ▼
┌─────────────── cognitus_voice ───────────────┐      language model: Google Gemini
│ stt: echo-cancelled microphone → voice       │      (cloud, the default) or Ollama
│   activity → noise suppression →             │      qwen3:1.7b (local)
│   faster-whisper (GPU); a "stop" model on    │──► /cognitus/motion/stop
│   the stream                                 │
│ tts: Piper + robot voice effect              │──► speaker, /cognitus/speaking
└──────────────────────────────────────────────┘
```

The COGNITUS Console, the robot's screen, shows this chain as it runs: the
camera view with masks and distances, a top-down radar, the measured
relations, the spoken text and an animated face. It reads the same stream in
two ways, live from the running stack or replayed from a recorded session.
The camera picture streams at the source's own rate as MJPEG
(`/media/camera.mjpg`, encoded once for every browser) with the newest
detections drawn over it, and without the overlay while the base moves. The
server answers only requests made to the robot's own names, and its
WebSocket, which drives the robot, only pages it served itself.

## Packages

Which module each package belongs to, and the version it currently
implements, is listed in [MODULES.md](MODULES.md).

| Package | Kind | Role |
|---|---|---|
| `cognitus_spatial` | pure Python | The perception core: versioned relation engines (`engines.py`: `srm-v1`, `srm-v2`, `srm-v3`, `srm-v4`; the physical layer of srm-v3 in `srm3.py`, `gravity.py`, `scene_geometry.py`, `support_forest.py`, `occlusion.py`, `physical_relations.py`, compiled kernels in `kernels.py`; srm-v4's changes in `srm4.py`, `geometry4.py`, `forest4.py`, `relations4.py`, `kernels4.py`), detector wrapper with non-object routing, tracker, scene memory, place estimate, the object map of a place and its SQLite store (`object_map.py`, `object_store.py`, with `appearance.py` for an object's colour and size and `depth_view.py` for the coarse depth view), fact generation, search by name. No ROS dependency, unit-tested. |
| `cognitus_msgs` | ROS interfaces | `SceneGraph`, `ObjectObservation`, `SpatialRelation`, `SupportEdge`, `ContextTag`, `FoundObject`, `Utterance`, `SpeechAudio`, `SceneReset`, `DatasetFrame`, `Place`, services `FindObjects`, `SelectInput`, `DatasetCommand`, `PlaceCommand`. |
| `cognitus_perception` | ROS node | `perception_node`: synchronised RGB-D in, scene graph out, search service; input (camera or dataset) switched at run time. |
| `cognitus_cognition` | ROS node + core | `brain_node` around the ROS-free `Brain`; Brain v2, the conversation (`agent.py`: the turn's loop; `capabilities.py`: tools and the gate; `skills.py`: the robot's tools; `verify.py`: the reply check; `trace.py`: per-turn traces); `EpisodicMemory`; it holds the object map of the place it is in (loaded per place, `map_graph.py`: RTAB-Map's node poses for its anchors; `object_facts.py`: what is said from it); `OllamaClient` and `GeminiClient` with `llm_settings` (the mode and the cloud's key); `hearing.py` (misheard names). |
| `cognitus_voice` | ROS nodes | `tts_node` (Piper), `stt_node` (faster-whisper; `vad.py` voice activity, `cleaner.py` noise suppression and gain, `wakeword.py` the "stop" model, `pulse.py` the echo-cancelled devices). |
| `cognitus_platform` | ROS node | `platform_node`: hardware discovery, the report latched on `/cognitus/platform` and the camera's sensor profile chosen from it. |
| `cognitus_sim` | ROS nodes + tools | `dataset_player` (library of recorded scenes played as a camera: load, play, pause, stop, loop), `scenario_node` (simulated person), `recorder_node` (session log), `nyu_raw_convert`, ROS-free `replay`. |
| `cognitus_integration` | launch | `cognitus_core.launch.py` (identical everywhere), `sim.launch.py`, `limo_pro.launch.py`. |
| `cognitus_console` | web app | COGNITUS Console (robot screen and video front end): served on the robot, shown fullscreen on its screen, viewable from any browser on the LAN; live and replay sources. In development. |

`cognitus_motion` (stage 3) moves the robot on the standard ROS 2 navigation
stack: RTAB-Map keeps a map per place in one database and recognises the
place the robot is in (the place manager turns its maps into the robot's
places, which the brain files its memories under); activated in a new place,
or one not explored to its end, the robot explores it on its own (views chosen by what its camera has not seen);
spoken commands come first, "stop" before everything. The language model asks for one of the fixed commands (one
tool per command) and the brain validates it against the scene memory; the mission manager runs it
through Nav2 (planner and controller per drive: a car-like base plans its
U-turns); every velocity passes Nav2's Collision Monitor and then the motion
governor, the only node the base driver listens to (activation, stop latch,
watchdogs, base state, limits). The package knows robots only through
profiles (outline, drives and limits, vendor drivers, sensor places)
([MODULES.md, module 6](MODULES.md#6-motion-and-navigation)).

## Topics and services

| Name | Type | From → to |
|---|---|---|
| `/camera/color/image_raw` | `sensor_msgs/Image` | camera → perception, console (input `camera`) |
| `/camera/depth/image_raw` | `sensor_msgs/Image` (16UC1, mm) | camera → perception, console |
| `/camera/color/camera_info` | `sensor_msgs/CameraInfo` | camera → perception (intrinsics), camera supervisor (frames arrive) |
| `/camera/color/preview` | `sensor_msgs/Image` | depth registration → console: the rectified colour at the camera's rate for the camera view, published only while someone subscribes |
| `/cognitus/dataset/preview` | `cognitus_msgs/DatasetFrame` | dataset player → console: every frame of the playing scene as it falls due (numbers only; the pictures are read from disk), published only while someone subscribes |
| `/cognitus/camera/state` | `std_msgs/String` (JSON, latched) | camera supervisor (the camera runs only while it is the input) → console |
| `/cognitus/dataset/color/image_raw`, `…/depth/image_raw`, `…/color/camera_info` | as the camera's | dataset player → perception, console (input `dataset`) |
| `/cognitus/dataset/command` | `cognitus_msgs/srv/DatasetCommand` | console → dataset player (load, play, pause, stop, loop) |
| `/cognitus/dataset/library`, `/cognitus/dataset/status` | `std_msgs/String` (JSON, latched) | dataset player → console, scenario |
| `/cognitus/input/select` | `cognitus_msgs/srv/SelectInput` | console, brain (Activate with the wheels on: the camera) → perception |
| `/cognitus/input/active` | `std_msgs/String` (JSON, latched) | perception → console, dataset player, camera supervisor, brain, mission manager (moves only with the camera as input) |
| `/cognitus/scene/reset` | `cognitus_msgs/SceneReset` | perception (input switched), dataset player (a run starts) → perception, brain, console |
| `/cognitus/scene_graph` | `cognitus_msgs/SceneGraph` | perception → brain, recorder, console, mission manager (a measured frame: a look waits for one, the seen map takes it in) |
| `/cognitus/perception/color`, `/cognitus/perception/depth` | `sensor_msgs/Image` | perception → console (camera panel open), recorder (Record on): the pair each graph was computed from, published only while someone listens |
| `/cognitus/perception/ready` | `std_msgs/Empty` | perception → depth registration (the next pair may come), brain (perception takes frames: it sees): a frame is done (processed, skipped while turning, or failed) |
| `/cognitus/robot/active` | `std_msgs/Bool` (latched) | brain → governor, mission manager, speech recognition, recorder, console: awake (the screen's Activate or "Hey Kogi") .. Sleep (the button or a request; false after a start); waking lifts an earlier stop |
| `/cognitus/motion/plan`, `/cognitus/motion/state` | `std_msgs/String` (JSON) | brain → mission manager and governor (a validated plan with when the person asked: plans asked at one moment are one request run in order, a newer request replaces it, a plan asked after the latest stop lifts it and one asked before it is refused); mission manager → brain, place manager (latched, stamped: idle, running, exploring at each change; done, failed with the reason, explored with whether to its end) |
| `/cognitus/motion/cmd` | `geometry_msgs/Twist` | Nav2 (controller via the velocity smoother, behaviours), mission manager (its turns on the spot, look-arounds and sweeps, an approach's crawl; only while Nav2 is quiet) → collision monitor |
| `/cognitus/motion/request` | `geometry_msgs/Twist` | collision monitor → motion governor: what the obstacle zones let through |
| `/cognitus/motion/stop` | `std_msgs/Bool` (true only) | speech recognition, the stop model and the brain ("Kogi, stop"), console (STOP), place manager (lifted) → governor (latch), mission manager (cancels, pauses exploring): latched until a request asked after it |
| `/cognitus/motion/governor` | `std_msgs/String` (JSON, latched) | governor → brain, console, speech recognition: enabled, active, latched, why it holds the robot still |
| `/cognitus/base/cmd_vel` | `geometry_msgs/Twist` | governor → base driver (its velocity input, remapped): the only velocity the wheels get |
| `/cognitus/base/state` | `std_msgs/String` (JSON) | base adapter → governor, mission manager, navigation supervisor: drive, commanded, fault, battery |
| `/cognitus/navigation/state` | `std_msgs/String` (JSON, latched) | navigation supervisor → mission manager: Nav2 starting / ready / stopping / stopped / failed for the base's drive |
| `/cognitus/navigation/fault` | `std_msgs/String` (JSON) | mission manager → navigation supervisor: Nav2 reported two goals in a row reached where the robot is not (Nav2 is restarted) |
| `/scan_filtered`, `/cognitus/depth/points`, `/cognitus/drop/points` | `sensor_msgs/LaserScan`, `PointCloud2` | sensing → costmaps, collision monitor, governor (arrival watched: forward motion needs the depth cloud and the drop check), RTAB-Map (the scan) |
| `/cognitus/drop/checking` | `std_msgs/Bool` (latched, on change) | drop detector → mission manager: the drop check runs (exploring starts only while it does) |
| `/map`, `/rtabmap/mapData`, `/rtabmap/mapGraph` | `nav_msgs/OccupancyGrid` (latched), `rtabmap_msgs/MapData`, `MapGraph` | RTAB-Map → global costmap and mission manager (the map: what the camera has seen of it, views, frontiers), place manager (new nodes and their maps), brain (every node's pose: the object map's anchors) |
| `/global_costmap/costmap` | `nav_msgs/OccupancyGrid` (latched) | Nav2's global costmap → mission manager: its lethal cells (what only the depth camera sees, a drop's keepout) are no views and are not passed; a turn on the spot is refused with one inside the circle it sweeps |
| `/cognitus/imu/throttled` | `sensor_msgs/Imu` | the IMU thinned to 20 Hz (topic_tools) → place manager (lifted, set down) |
| `/cognitus/place` | `cognitus_msgs/Place` (latched) | place manager → brain (memory site, the object map it holds), mission manager, drop detector, console: finding out / known / new / carried, the place's id and name, explored, places found to be it |
| `/cognitus/place/command` | `cognitus_msgs/srv/PlaceCommand` | console, tools → place manager: rename a place, forget every place |
| `/cognitus/place/forgotten` | `std_msgs/Empty` | place manager → brain: every place was forgotten (their object maps go with them) |
| `/cognitus/drop/keepout`, `/cognitus/drop/filter_info` | `nav_msgs/OccupancyGrid`, `nav2_msgs/CostmapFilterInfo` (latched) | drop detector → both costmaps' keepout filter: the edges of drops seen during the run, remembered in the map |
| `/cognitus/scene/view` | `std_msgs/String` (JSON, latched) | brain → console, recorder: the scene memory (objects in view, stable relations, place) |
| `/cognitus/sim/frame` | `cognitus_msgs/DatasetFrame` | dataset player → console, recorder: the stamp, scene and frame number of each published pair |
| `/cognitus/find_objects` | `cognitus_msgs/srv/FindObjects` | brain → perception |
| `/cognitus/names/preload` | `std_msgs/Empty` | brain → perception: the language model is asked what a question is about, a search may follow (load the name encoder meanwhile) |
| `/cognitus/searches` | `std_msgs/String` (JSON) | perception → recorder |
| `/cognitus/question` | `std_msgs/String` | stt (or `ros2 topic pub`) → brain |
| `/cognitus/heard` | `std_msgs/String` | stt → brain: what the microphone heard (the brain takes it once addressed) |
| `/cognitus/heard/timing` | `std_msgs/String` (JSON) | stt → brain: when that sentence ended and was read (the turn's latency by stage) |
| `/cognitus/speech/stop` | `std_msgs/Empty` | stt, console → tts, brain: a person cut the robot short (the wake phrase or "stop" over its voice, a tap on Ask while it speaks) |
| `/cognitus/console/ask` | `std_msgs/Empty` | console → brain: the screen's tap to talk (the conversation opens as with "Hey Kogi" alone) |
| `/cognitus/conversation` | `std_msgs/String` (JSON, latched) | brain → stt: whether a person is talking to the robot (every word decoded fully) |
| `/cognitus/settings/llm`, `/cognitus/llm/state` | `std_msgs/String` (JSON, latched) | console → brain: the language model's mode; brain → console: mode, model, ready, error (never the key) |
| `/cognitus/asked` | `std_msgs/String` | brain → console, recorder (every question taken, as understood) |
| `/cognitus/person_speaking` | `std_msgs/Bool` | stt / scenario → brain |
| `/cognitus/utterance` | `cognitus_msgs/Utterance` | brain → tts, recorder |
| `/cognitus/speaking` | `std_msgs/Bool` (latched; quiet from the speech node's start) | tts → brain, stt, scenario, console, recorder |
| `/cognitus/speech_audio` | `cognitus_msgs/SpeechAudio` | tts → recorder, console, brain (a sentence, or a part of it, starts to sound; it names its whole sentence) |
| `/cognitus/speaker/sounding` | `cognitus_msgs/SpeechAudio` | tts → stt (whatever the loudspeaker plays, as it starts, with its length: a sentence's part, the activation sound, a simulated question) |
| `/cognitus/platform` | `std_msgs/String` (JSON `cognitus.platform/1`, latched) | platform → perception (camera sensor profile), brain (can it hear and be answered), console (System view), recorder (session meta) |
| `/cognitus/console/activate` | `std_msgs/Empty` | console → brain (introduction, onboarding), speech (the chime), mission manager (only this starts exploring of the robot's own) |
| `/cognitus/onboarding/state` | `std_msgs/String` (JSON, latched) | brain → console (the question card) |
| `/cognitus/onboarding/answer` | `std_msgs/String` (JSON `{"step", "value"}`) | console → brain (touch answers) |
| `/cognitus/console/record` | `std_msgs/Bool` (latched) | console → recorder (the Record toggle) |
| `/cognitus/console/delete_recordings` | `std_msgs/Empty` | console → recorder (delete the recordings) |
| `/cognitus/console/forget` | `std_msgs/Empty` | console → brain (delete every episodic memory and the object maps) |
| `/cognitus/recorder/state` | `std_msgs/String` (JSON, latched) | recorder → console |

A `SceneGraph` carries, for one frame: the engine that produced it; every
object with its tracked identity, label belief, depth descriptor and 3D
position; the typed relations, each with the measurement that decided it and
an `unknown` flag where the sensor could not decide; with srm-v3 and srm-v4, one
`SupportEdge` per object (what holds it, how, and whether that was measured
or inferred, with its evidence), the source of gravity (`mount`, `depth` or
`none`); the `ContextTag`s (detections that are not objects: places, floor and
walls, materials and other tags, with confidence and image coverage); and the
time each stage took. srm-v3 and srm-v4 decide every ordered pair, so their
message leaves out the edges a reader rebuilds from the rest (the mirror labels
such as `right_of`, and the UNKNOWN support rows of objects whose support was
not measured); `msg_to_frame` restores them, so every consumer and every
session log sees the full graph.

Typing a question works on the robot and in simulation alike:

```bash
ros2 topic pub --once /cognitus/question std_msgs/String "data: 'What is on the table?'"
```

## Design decisions

**Versioned modules behind stable interfaces.** A module is replaced, not
patched into its neighbours: consumers see only `cognitus_msgs`. The spatial
perception module shows the pattern. Its relation engine is chosen with the
perception node parameter `relation_engine`: `srm-v4` by default (physical
relations on instance masks, slope-aware), `srm-v3` (the frozen physical
engine every srm-v4 change is measured against), `srm-v2` (depth-aware
relations on boxes) and `srm-v1` (the 2D original) as baselines. All of them produce the same scene-graph types, every `SceneGraph`
names the engine that produced it, and
the session's `meta.json` records it. Downstream modules work unchanged with
any of them. Components defined by a method inside a module follow the same
pattern: the name said for a tracked object (`naming_engine`: `naming-v2` by
default, `naming-v1` as the baseline) and the answering of a question about
particular objects (`answer_engine`: `answer-v2` by default, `answer-v1` as
the baseline), both recorded in the session's `meta.json`. The policy is in
[MODULES.md](MODULES.md#versioning-policy).

**Measure first, then speak.** srm-v4, like srm-v3, decides every relation as TRUE, FALSE
or UNKNOWN. UNKNOWN relations stay in the scene graph, so a consumer can see
what the sensor could not decide, but scene memory never counts them as evidence and
the robot never voices them. Support (`on`, `attached_to`, `coplanar`) is
read only from support edges that were measured, by depth or by an image
test; an edge inferred from a prior or a default is published with its
provenance and never stated as a fact.

**One perception codebase, two sources.** The simulator is a camera, not a
mock of the stack. `dataset_player` publishes recorded NYU Depth V2 raw
sequences (registered to the colour camera with the official toolbox's
calibration, see `cognitus_sim/nyu_raw.py`) with the Dabai's message types on
its own topics, and perception reads either input, switched at run time from
the COGNITUS Console without a restart; `cognitus_core.launch.py` is the same
file on both. A new scene or input is a new world: `/cognitus/scene/reset`
starts tracks, keyframes, scene memory and the conversation again. The per-sensor settings
live in the sensor profile (`profiles.py`): the trusted depth range
(`limo_dabai` 0.3–3 m; `nyu_kinect` all the depth the recording provides
for srm-v3, 0.5–5 m for the box descriptor of the baselines), where gravity comes from (the robot's fixed camera
mount, or estimated from the depth of a hand-held recording), how far below
the camera the floor lies, and the depth-noise model used by the tracker.
Recorded NYU scenes replayed on the robot are the main, reproducible demo
mode; the robot's own camera is the live mode.

**Nothing is specific to a room.** No object, room or scene is named in the
code. The prompt-free detector perceives the thousands of names it was
trained with, so nothing in view is invisible to the robot for lack of a
word; thresholds belong to the sensor profile; the brain's policy is a set of
rules about events and turn-taking. The scenario files in
`cognitus_sim/scenarios/` only play the person in the room for a recorded
sequence; on the robot, questions come from the microphone.

**The language model chooses and phrases; code decides and acts.** In the
robot's conversation (Brain v2, `brain: v2`) the language model reads each
request with the robot's context (its state, the running mission, the
measured scene) and the last turns, and answers with a reply or with calls to
the tools offered now: `look_up_objects`, `describe_view`, `recall`,
`where_am_i`, one tool per motion command, `stop` and `end_conversation`
(`skills.py`; the motion tools only while the governor runs enabled,
navigation is ready and the robot is activated). Every call passes a gate in
code before it runs (`capabilities.Gate`: a tool offered now, its arguments
against its JSON schema, and a spoken "yes" first for exploring, going back to
where it started, and going to something out of view or farther than 3 m).
The tools decide existence, counts, relations, distances and positions in
code from memory and search (`Brain.lookup`) and the model phrases what they
return; what code decides in words (a motion plan's sentence, a goodbye) is
said as it is. Before a sentence is said, every distance it states is
checked against what was measured, and one that was not measured is not
said. A turn takes at most three model steps, the last offering no tools; a
stop heard while the model decides voids that turn's motion. Every turn is
traced (`trace.py`: each model step, gate decision and tool result with its
time, and the latency from the end of speech to the first sound by stage).
Only text reaches the model: the person's words and the measured facts, never
a camera image. In the cloud mode `gemini-2.5-flash-lite` answers first (the
fastest), `gemini-3.1-flash-lite` takes a request the first cannot answer for
a passing reason, and a request is given up after 10 s. The rule-based
conversation (`brain: rules`) stays selectable: there every distance,
direction and relation is computed before the model is called, and decisions
a small model gets wrong are made in code (whether an object exists, which
objects a question is about, whether a narration is still true when it is
ready).

**One detector, one text encoder.** Continuous perception runs YOLOE-26s-seg-pf,
prompt-free: instance masks for 4,585 built-in names, on the robot as a
TensorRT FP16 engine built on the target by
`tools/detector/build_detector_engine.py`. When a person
asks for something by name, the name is looked up in the object vocabulary
(`vocabulary.py`: every detector label with its WordNet category and the name
the robot says for it, so "table" names a "cocktail table" and "sofa" the
"couch"; built offline by `tools/vocabulary/`) and otherwise matched by meaning to one of the
detector's labels (`naming.py`: YOLOE's MobileCLIP text encoder, nearest
neighbour among the labels and the LVIS reference names, no threshold; its
label embeddings cached at install, the encoder itself loaded only for a
phrase not embedded before, in the background as soon as the brain asks the
language model what a question is about), and the last ~20 s of keyframes are
searched for that label, newest first. A keyframe is the scene frame of that
view: with srm-v3 or srm-v4 the found object is one of its objects, already measured and
related with all of them, so the answer carries the same measured relations
as live perception without reasoning about the view again (the box engines
keep the received depth image and measure the found box on it). If the object
was not found, the brain watches for it and announces it when it appears.

**Non-object names are routed, not discarded.** A prompt-free detector also
names things that are not objects. Each such name is routed by a reviewed
table (`cognitus_spatial/data/non_object_names.tsv`): places ("kitchen",
"hospital room") feed the robot's estimate of where it is, voted over time
with hysteresis and spoken only as "this looks like a kitchen", because it is
a classification, not a measurement; floor, walls and ceiling are left to the
structure layer, which measures them; materials, abstract and image terms and
body parts are kept as context tags in the log. Every context tag is
published with its category, confidence and image coverage.

**No vector database.** The scene graph is already structured; questions
about where things are have exact answers. Memory is a SQLite file with a
label index, used for questions about named objects, and an FTS5 full-text
index, used when a question names none; matching what a person says to what
the detector calls things is done by the parse step, a sound-and-spelling
match that maps misheard names ("trashkin") to the names the detector uses,
preferring objects that were actually seen, and a match by meaning ("sofa" is
the detector's "couch") that the search returns and the brain keeps.

**Where embeddings and vector search would help.** Exact, structured
queries stay the default; embeddings earn their place only where meaning has
to be compared rather than looked up. Four places are identified, none of
which needs a separate vector database service:

| Use | What it replaces or adds | Embedding | When it pays off |
|---|---|---|---|
| Matching a spoken phrase to the detector's labels | a hand-written synonym table: "coffee maker", "sofa", "telly" map to the detector's "coffee machine", "couch", "television" without a list | YOLOE's MobileCLIP text embeddings of the labels and of the 1,203 LVIS reference categories, nearest neighbour without a threshold (`naming.py`) | in use for words the object vocabulary does not know: named search matches each name, and the brain keeps the match for its memory of what it saw |
| Re-identifying an object after the camera turned away | label-only re-acquisition: two chairs of the same kind can swap identities | appearance embedding of the object crop (CLIP image encoder), stored with the track | with room-anchored memory, when objects must keep identities across rooms and visits |
| Episodic memory over days and sessions | label and ranked full-text lookup over the sessions of one place within two days | text embeddings of episodes; `sqlite-vec` in the same SQLite file | once memory spans weeks and many thousands of episodes |
| Searching past views by description | re-running the detector over recent keyframes | image embeddings of keyframes, queried with a text embedding | when the keyframe history grows from seconds to hours |

Embeddings are not used for spatial questions: where an object is, what is
next to it and which is closer are answered by measurement, and a
similarity score would only add wrong matches ("kettle" is close to
"teapot" but is not the same object).

**Turn-taking.** The brain does not start while a person is speaking
(`/cognitus/person_speaking`), a narration that would start after a person
has begun talking is discarded, and an answer that is ready while a person is
talking waits until they finish. On the robot `scripts/run_stack.sh` loads
PulseAudio's WebRTC echo canceller between the screen's speakers and the USB
microphone, so the speech recogniser listens while the robot speaks: the wake
phrase or "stop" over its voice cuts its sentence (`/cognitus/speech/stop`),
anything else heard over its voice is not taken. Without the canceller the
recogniser does not listen while the robot speaks (`/cognitus/speaking`).
While the robot may move, or speaks with its voice cancelled, a small "stop"
model hears the word on the microphone stream and latches the governor's stop
without waiting for the transcript.

**Fault tolerance.** A search that does not return or a speech error is
logged and abandoned rather than retried or left hanging. A language model
that cannot be reached is said aloud, never met with silence, and is
connected again in the background; while it is not ready a person is
answered at once in fixed words. Stopping never needs it. The robot keeps
perceiving and talking.

## Infrastructure

| | PC simulation | LIMO Pro |
|---|---|---|
| Host | x86-64, CPU only | Jetson Orin Nano 8 GB, JetPack 6.2.1 (L4T R36.4.4, Ubuntu 22.04, Python 3.10) |
| How COGNITUS runs | `make sim`: one Docker image (`docker/Dockerfile`, ROS 2 Humble, CPU PyTorch); `make replay`: the same chain without ROS in a Python virtual environment | natively, no containers: a Python virtual environment with NVIDIA's PyTorch on top of JetPack's TensorRT and OpenCV and the system's ROS 2 Humble, all set up by `scripts/install.sh` and started as services; the Console on the robot screen in a `cog` kiosk |
| Detector | PyTorch | TensorRT FP16 engine (built on the robot, once per platform and weights) |
| Relation engine | srm-v4 on the CPU (numba-compiled kernels) | srm-v4 on the CPU (numba-compiled kernels) |
| Language model | Ollama, `qwen3:1.7b` (local mode) | Google Gemini by default (`gemini-2.5-flash-lite`, then `gemini-3.1-flash-lite`; text only); Ollama with `qwen3:1.7b` on the robot when local is chosen in the Console's settings |
| Speech recognition | faster-whisper `small.en` on the CPU | faster-whisper `small.en`, float16 on the GPU (CTranslate2 built with CUDA by the installer) |
| ROS 2 transport | Fast DDS profile `deploy/fastdds.xml`: UDP on 127.0.0.1 only, `ROS_LOCALHOST_ONLY=1` | the same: ROS stays on the robot (camera pairs through a 32 MB shared-memory segment); the Console is reached over HTTP |
| Camera | `dataset_player` | the dataset player's recorded NYU scenes, chosen on the robot screen (demo mode); the ORBBEC Dabai live, with depth registered to the colour image in software from the camera's factory calibration; the camera runs only while it is the input |
| Audio | written to the session folder | screen speakers (HDMI) and USB microphone, through PulseAudio's WebRTC echo canceller |

On the robot, the detector and speech recognition share the GPU while the
relation engine, the brain and speech synthesis run on the CPU cores.
`limo_pro.launch.py` starts the whole stack, or either half (`perception`,
`brain_voice`), with the robot's model and data folders (`models_dir`,
`data_dir`); every COGNITUS process keeps the ultralytics settings in the
installation's own folder (`YOLO_CONFIG_DIR`). `make robot-doctor` checks the
models, the language model as its mode needs, the camera topics, perception,
the services and the audio devices with the echo canceller and speech
recognition on the GPU. The relation engine's reasoning runs on the CPU
cores, its depth-only stages on a worker thread while the detector runs as a
TensorRT FP16 engine on the GPU.

## Session logs, the studio and the Console

Every replay, through the ROS 2 graph (`sim.launch.py`) or without ROS
(`make replay`), writes a session folder (`cognitus_sim/session.py`):
camera frame times, every scene graph (objects, relations, support edges,
gravity source, context tags, stage times), every search, every question and
utterance with its audio. Everything shown in a demo is read from that log,
so a video shows what the system did, at the time it did it. Demo and
presentation videos are produced from recorded NYU scenes replayed on the
robot and recorded as sessions; `tools/studio` renders them today
(`make studio`), and the COGNITUS Console takes over that role by replaying a
session in a headless browser and capturing it, so the robot's screen and
the videos come from one implementation of every panel.
