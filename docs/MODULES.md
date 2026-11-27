# Module registry

COGNITUS is built from modules. Each module has one job, a stable interface
to the rest of the platform, and a version history of its own. A version can
be backed by its own research paper or technical report, and new modules are
added as the platform grows. This page lists every module, what defines its
current version, and where it goes next.

How the modules connect at run time is described in
[ARCHITECTURE.md](ARCHITECTURE.md); the research behind them in
[papers/](../papers/); the planned capabilities in
[ROADMAP.md](ROADMAP.md).

## Overview

| # | Module | Packages | Version | Defined by | Research lineage | Status |
|---|---|---|---|---|---|---|
| 1 | Spatial perception | `cognitus_spatial`, `cognitus_perception` | **v4** | relation engine `srm-v4` | SRM v1 → SRM v2 → SRM v3 → SRM v4 | released; `srm-v1`, `srm-v2`, `srm-v3` selectable as baselines |
| 2 | Grounded object search | `cognitus_spatial` (`grounding.py`, `naming.py`), `cognitus_perception` | v1 | keyframe search for names matched to the detector's labels by meaning, measured by the relation engine | platform engineering | released |
| 3 | Scene and episodic memory | `cognitus_spatial` (`tracking.py`, `memory.py`, `place.py`, `object_map.py`, `object_store.py`), `cognitus_cognition` (`episodic.py`) | **v3** | identity with label belief, physical gating, relation voting, place estimate, the object map of each place (anchored to RTAB-Map's graph, kept across visits, gone only on depth evidence), SQLite + FTS5 log; naming engine `naming-v2` | platform engineering; naming-v2: paper 05 | released; the object map runs with the motion stack; `naming-v1` selectable |
| 4 | Cognition and grounded dialogue | `cognitus_cognition` | **v2** | Brain v2 (`brain: v2`): the language model chooses among the robot's declared tools through a gate in code; facts decided in code; answering engine `answer-v2` | platform engineering; answer-v2: paper 04 | released; v1 (`brain: rules`) and `answer-v1` selectable |
| 5 | Voice | `cognitus_voice` | v1 | Piper TTS + faster-whisper STT | platform engineering | released |
| 6 | Motion and navigation | `cognitus_motion` | v2 | robot profiles, sensing, Nav2 per drive, collision monitor, motion governor (the only path to the wheels), missions and exploring by what the camera has not seen, fixed spoken command set | planned research line | on the robot; motion trials in progress |
| 7 | Simulation and evaluation | `cognitus_sim`, `tools/studio` | v1 | NYU raw converter, virtual camera, session format | platform engineering | released |
| 8 | COGNITUS Console (robot screen and video front end) | `cognitus_console` | not yet versioned | one web app for the robot's screen and the demo videos | platform engineering | in development |

Shared infrastructure: `cognitus_msgs` (the typed interfaces between modules),
`cognitus_integration` (launch files that compose the modules for the
robot and for simulation) and `cognitus_platform` (hardware discovery: the
report on `/cognitus/platform` and the camera's sensor profile chosen from it).

---

## 1. Spatial perception

**Purpose.** Turn a registered RGB-D stream into a typed scene graph: every
detected object with a measured distance, a 3D position and a depth
reliability state, what physically holds it, and the spatial relations
between every pair of objects, each decided or explicitly left undecided.

**Packages.** `cognitus_spatial` (ROS-free core: detection wrapper, relation
engines, the physical reasoning layer, pipeline, sensor profiles;
unit-tested) and `cognitus_perception` (the `perception_node` ROS 2 node; on
the robot also `registration_node`, the Dabai's depth registered to colour in
software, and `camera_supervisor`, which runs the camera only while it is the
input and latches its state on `/cognitus/camera/state`).

**Interfaces.**

| Direction | Name | Type |
|---|---|---|
| in | `/camera/color/image_raw` | `sensor_msgs/Image` (bgr8 or rgb8) |
| in | `/camera/depth/image_raw` | `sensor_msgs/Image` (16UC1 mm or 32FC1 m, registered to colour) |
| in | `/camera/color/camera_info` | `sensor_msgs/CameraInfo` |
| in (input `dataset`) | `/cognitus/dataset/color/image_raw`, `…/depth/image_raw`, `…/color/camera_info` | the same types, from the dataset player |
| service | `/cognitus/input/select` | `cognitus_msgs/srv/SelectInput`: `camera` or `dataset`, at run time, no restart |
| out | `/cognitus/input/active` | `std_msgs/String` (JSON, latched): input, topics, sensor profile, trusted depth range |
| in / out | `/cognitus/scene/reset` | `cognitus_msgs/SceneReset`: a new world (another input, another scene) clears tracks and keyframes |
| out | `/cognitus/scene_graph` | `cognitus_msgs/SceneGraph`: `ObjectObservation[]`, `SpatialRelation[]` (with `unknown`; srm-v3 / srm-v4 leave out the edges `msg_to_frame` rebuilds), `SupportEdge[]` `support`, `ContextTag[]` `context`, `gravity`, `engine`, per-stage cost |
| out | `/cognitus/perception/color`, `/cognitus/perception/depth` | `sensor_msgs/Image`: the pair each scene graph was computed from, published just before it and only while someone listens (the Console's camera panel, a recording) |
| out (optional) | `/cognitus/perception/debug_image` | `sensor_msgs/Image` |
| parameter | `relation_engine` | `srm-v4` (default), `srm-v3` (frozen baseline), `srm-v2` or `srm-v1` |
| parameter | `input`, `camera.*`, `dataset.*` | the input at start; each input's topics and `spatial_profile` (the camera's: empty = the profile hardware discovery chose on `/cognitus/platform`, else `limo_dabai`; `nyu_kinect` for the NYU scenes) |
| parameter | `detector.model` | prompt-free YOLOE (`yoloe-26s-seg-pf.pt`; its TensorRT engine is used when it exists) |

**Current version: v4**, defined by the relation engine `srm-v4`: the stages
of `srm-v3` (physical spatial relationship modelling) below, with the changes
listed for v4 in the version history. It reasons on the detector's instance
masks and the depth image, in stages:

- *gravity*: from the sensor profile's camera mount on the robot, or
  estimated from the depth of a hand-held recording;
- *object points*: each mask's depth pixels, back-projected to a 3D point
  set with a distance, a 3D position and a reliability state;
- *structure layer*: horizontal levels (floor, table tops, shelves) and
  vertical planes (walls, cabinet fronts) found in the depth, as surfaces;
- *support forest*: one holder for every object (another object, a surface,
  the floor) and how it is held (resting from below, or hanging on or fixed
  into a surface behind it), each edge marked as measured (depth or image
  test) or inferred (prior or default);
- *boundary occlusion test*: depth votes along the boundary two masks share;
- *relations*: thirteen labels (left of, right of, above, below, in front
  of, behind, near, on, attached to, coplanar, occludes, occluded by,
  overlap), each TRUE, FALSE or UNKNOWN. UNKNOWN is reported wherever the
  sensor did not measure the relation; `on`, `attached_to` and `coplanar`
  come only from measured support edges.

`srm-v3` reproduces the reference prototypes of its method decision for
decision; a parity fixture (`test_srm_v3_parity.py`) pins it, and every
optimisation is checked against it. Every change of `srm-v4` is measured
against `srm-v3` on the same frames and kept only when it is no worse. The
reasoning layer of both is compiled with numba and runs on the CPU.

*Detection.* Continuous perception runs YOLOE-26s-seg-pf, prompt-free:
instance masks for 4,585 built-in names with no word list to choose, on the
robot as a TensorRT FP16 engine built on the target
(`tools/detector/build_detector_engine.py`). Names that are not objects are
routed by a reviewed table (`data/non_object_names.tsv`) into context tags:
places feed the place estimate (module 3), floor, walls and ceiling are left
to the structure layer, materials and other tags are logged.

**Version history.**

| Version | Engine | What it does | Reference |
|---|---|---|---|
| v1 | `srm-v1` | Seven relations on 2D boxes (left/right of, above, below, near, overlap, on), decided in the image plane. Reproduces the original SRM v1 implementation exactly: a randomised check over 2,000 scenes (122,430 relations) found no differences, and a golden test (`test_srm_v1_parity.py`, 200 scenes, 10,232 relations) pins it. | N. Islam, E. Arslan, A. Nait Chabane, et al., *A Real-time Spatial Relationship Modelling Framework for Autonomous Systems on Edge Devices* (manuscript under review) |
| v2 | `srm-v2` | Adds the depth descriptor, reliability flag and 3D position; refines *near* and *on* with depth; adds in front of, behind, occludes, occluded by, near in 3D, same depth. | E. Arslan, N. Islam, *Depth-Aware Spatial Relationship Modelling Framework for Real-time Perception and Decision* (manuscript in preparation) |
| v3 | `srm-v3` | Physical relations on instance masks: gravity, structure surfaces, a support forest with measured or inferred provenance, a boundary occlusion test; thirteen relations, each TRUE, FALSE or UNKNOWN. | Base configuration of srm-v4 (frozen baseline) |
| v4 (default) | `srm-v4` | srm-v3 with slope-aware depth tests (grazing floors), an object's own depth layer as its points (no mask bleed), the floor-refined gravity for the support decisions and the relations, the ground root by plane consensus, support tests that tell a contact from an occlusion cut, left/right from both ends of the bearing intervals, "on" implying "above", tolerances following a depth noise law, coplanar as "on the same surface". Measured against srm-v3 on the same frames: more support relations decided, and more of them right, on NYU Depth V2's human support labels; the other relations as consistent. | *Measured or Unknown: Selective Extraction of Spatial Relations between Objects from a Single RGB-D Image* |

All four engines produce the same scene-graph types and run with the same
detector inputs, so their outputs on the same recording are directly
comparable; `srm-v3` and `srm-v4` need a detector with a segmentation head.

**Research lineage.** Spatial relationship modelling (SRM): srm-v1 is the method of
[papers/01-real-time-spatial-relations](../papers/01-real-time-spatial-relations/), srm-v2 of
[papers/02-depth-aware-spatial-relations](../papers/02-depth-aware-spatial-relations/) and srm-v4 of
[papers/03-selective-relation-extraction](../papers/03-selective-relation-extraction/), with srm-v3 as its base
configuration; the stages of srm-v3 are specified in the docstrings of `srm3.py` and the
modules it composes.

**Next version.** Live robot frames through the same engine, with the
remaining reasoning cost moved where it pays (GPU); sensor profiles for
further RGB-D and stereo cameras, including a sunlight-capable depth camera
for outdoor use; a further SRM engine added next to `srm-v1`, `srm-v2`, `srm-v3` and
`srm-v4`. Capability milestones:
[ROADMAP.md](ROADMAP.md#spatial-perception).

---

## 2. Grounded object search

**Purpose.** Find an object a person names in the last seconds of
perception, and measure it with the active relation engine.

**Packages.** `cognitus_spatial` (`grounding.py`: `KeyframeBuffer`,
`ObjectFinder`; `vocabulary.py`: the object vocabulary, the category of every
detector label and the name said for it; `naming.py`: names matched to the
detector's labels through the vocabulary, by meaning for words it does not
know) and `cognitus_perception` (serves the search).

**Interfaces.**

| Direction | Name | Type |
|---|---|---|
| service | `/cognitus/find_objects` | `cognitus_msgs/srv/FindObjects` (queries in; `FoundObject[]` found and similar, the label each query's name means, frames searched, time taken) |
| out | `/cognitus/searches` | `std_msgs/String` (JSON record of each search, for the session log) |
| parameter | `search.text_encoder`, `search.name_index` | YOLOE's MobileCLIP text encoder (`mobileclip_blt.ts`) and its cached embeddings (`name_index/`, built by `scripts/install.sh`) |

**Current version: v1.** The perception node keeps 20 s of keyframes (one
every 0.7 s), each the scene frame of that view (the prompt-free detections'
labels, confidences and boxes, the objects and their relations; no picture and
no masks); the box engines also keep the received depth image (16-bit). A
search matches each queried name by meaning to one of the detector's labels
(YOLOE's MobileCLIP text encoder, needed only for a phrase that is neither a
label, a reference name nor embedded before; loaded in the background when the
brain asks the language model what a question is about,
`/cognitus/names/preload`, and released after the search; the labels'
embeddings are cached at install) and searches the keyframes newest first for
that label. With srm-v3 or srm-v4 the found object is one of the view's objects, already
measured and related with all of them by the relation engine, so the answer
carries measured support and relations without reasoning about the view again.
If nothing matched, the result lists what similar things the search did see.

**Version history.** v1 is the first version; its search moved from
YOLO-World to YOLOE text prompts with spatial perception v3, and then to
matching names to the prompt-free detector's labels (no second detector).

**Research lineage.** Platform engineering; it serves the grounded-dialogue
research line.

**Next version.** v2: search over room-anchored memory rather than recent
views only, and past views searchable by description. Milestones:
[ROADMAP.md](ROADMAP.md#grounded-object-search).

---

## 3. Scene and episodic memory

**Purpose.** Give objects stable identities across frames, keep only
relations that hold over time, estimate where the robot is, keep the objects
of every place the robot knows in that place's map across visits, and
remember what was seen, said and asked.

**Packages.** `cognitus_spatial` (`tracking.py`: `ObjectTracker` and the
naming engines; `track_naming.py`: naming-v2; `memory.py`: `SceneMemory`; `place.py`: `PlaceEstimate`; `object_map.py`:
`ObjectMap`, the objects of one place; `object_store.py`: `ObjectStore`,
their SQLite file; `appearance.py`: an object's colour and size;
`depth_view.py`: the coarse depth view) and `cognitus_cognition`
(`episodic.py`: `EpisodicMemory`; the brain holds the object map of the
place it is in, `map_graph.py` reads RTAB-Map's node poses for its anchors,
`object_facts.py` says what the map knows).

**Interfaces.** The tracker runs inside the perception node, so identities
reach every consumer through `ObjectObservation` (`track_id`; `name` such as
`chair#2`, which follows the label; `label_alternatives`, `label_certainty`;
`confirmed`). Scene memory, the object map and episodic memory are libraries
used by the cognition module; episodic memory persists to a SQLite file
(`episodic_db`, by default `<data_dir>/cognitus/episodes.sqlite`), the object
maps of every place to another (`object_db`, by default
`<data_dir>/cognitus/objects.sqlite`). The object map follows the place
manager's `/cognitus/place` and RTAB-Map's `/rtabmap/mapGraph`, and is
cleared when every place is forgotten (`/cognitus/place/forgotten`) and by
the Console's "forget everything". Each forgetting is counted in the file and
published latched (`/cognitus/memory/forgotten`): the place manager then
leaves no place explored, so the next Activate explores again. The perception
node's `naming_engine` parameter chooses the name said for a track
(`naming-v2` by default, `naming-v1` as the baseline); under naming-v1 the
kinds an object could also be reach the brain as `name_alternatives`.

**Current version: v3.**
- *Identity separate from label:* the track id is the object's identity; its
  label is a belief. Every detection adds evidence for its label, weighted by
  detector confidence, depth quality and whether the box is cut by the image
  border. Fading evidence decides the label, with hysteresis (a challenger
  must out-weigh the committed label by 1.5x); all the evidence gathered gives
  the alternatives and the certainty. A relabelled object keeps its identity,
  history and relation evidence; its name follows the label (`kettle#1`), the
  old name stays an alias.
- *Physical gating:* a match is refused when the measured centroid moved
  further than the camera's motion, the sensor's depth noise and the object's
  extent allow, with separate bounds along the line of sight (translation
  only) and across it (translation and rotation), or when the metric size of
  a full view changed by more than 2x (a box cut by the image border or by
  another detection shows only part of its object and is never vetoed on
  size). Motion bounds and the depth-noise model (`a + b z^2`) come from the
  sensor profile.
- *Camera motion:* every prediction moves with the camera's own image
  motion, so a turn of the camera keeps identities: estimated by phase
  correlation on a small grey image for recorded scenes (about 2 ms), from
  the robot's pose once it moves. All track-to-detection scores of a frame
  are computed at once, and the tracker's time is logged.
- *Confirmation by evidence:* a track is confirmed after 3 matches and 1.5
  confident, measured sightings' worth of evidence, so faint, depth-less
  detections have to persist; 2 s survival unmatched; re-acquisition of a
  recently lost identity of the same label within 6 s.
- *Scene memory:* an object stays visible through a missed detection, for
  2.5 frame intervals and at least 1 s, whatever the frame rate; what the
  robot saw is kept as spans in view, opened when an object appears or
  returns and closed after 8 s out of view, so detector flicker writes
  nothing. A relation is stated once enough evidence is behind it
  (`evidence.py`): every frame with both objects in view adds the engine's
  measured margin over its threshold (TRUE) or takes one vote away (FALSE),
  at most one vote per second, fading with a 6-s half-life and capped per
  viewpoint; an UNKNOWN decision adds nothing. Separate entry and exit levels
  keep a borderline relation from flickering; relations that depend on the
  viewer (left of, in front of, occludes, overlap) start again when the camera
  moves or an end leaves the view, while what holds an object persists; a
  persistent jump of the measured value (moved, another object) starts the
  evidence again; events
  for objects appearing, returning, leaving view and being relabelled,
  salient relations becoming stable and the place changing; objects out of
  view for 120 s are forgotten.
- *Counting:* records of one label seen in the same frames are certainly
  different objects; two that never shared a frame may be one object whose
  track broke. Spoken counts are the objects in view now that were seen
  together ("I can see one chair right now"); an earlier sighting is added
  only when the question asks about others or the room.
- *Place estimate:* the detector's place tags ("kitchen", "hospital room")
  are voted over time with fading evidence and hysteresis, generic ones
  ("home interior") weighted down; the result is a classification of what
  the camera sees, stated as "looks like", with its certainty and
  alternatives.
- *Object map of each place* (with the motion stack, on the robot's own
  camera, once the place manager knows the place): every object seen in a
  place is kept in that place's map across visits, people and animals
  excepted. Each record is anchored to the RTAB-Map graph node nearest the
  camera that measured it, so a loop closure, or a new map joined to the
  place's older one, moves it with the graph. Position and looks decide which
  object a detection is: within the 99 % gate of their uncertainties (the
  camera's depth noise at its range, the bearing, the map pose, the object's
  size), with a colour (hue histogram) and a height alike; the detector's
  name only votes, so an object the detector calls by two names stays one
  record, said by the name it was given most, and two objects detected in one
  frame are never merged. A new object enters the map after four sightings
  over at least a second; a detector's passing mistake is forgotten within
  five seconds, unsaid. Only the depth camera can show that an object left:
  its place in view and seen through (or another object, new since, detected
  in its place), never a missed detection; what depth cannot vouch for, such
  as an object flat on a surface, is never said to be gone. A record found
  gone was *replaced* when another of its kind stands in its place, *moved*
  when the one look-alike of its kind appeared elsewhere within 30 minutes,
  and is *back* when seen at its place again. Gone, moved and replaced are
  said once for objects seen at least five times; these and an object back
  are kept in the episodic memory. What holds each object and the
  viewer-independent relations the evidence makes stable are kept with when
  they were last confirmed. An object out of view is answered from the map
  ("last seen yesterday at 3:20 pm, on the dining table") and can be gone
  to; one found gone is said to be gone. Changed records are written every
  two seconds; an object gone for 30 days is deleted.
- *Episodic memory:* a SQLite log of what was in view and for how long, of
  stable relations and of what was said and asked, with exact label lookup
  and a stemmed, ranked FTS5 full-text index; no vector database.
  Answers recall every session of the same place (for the live camera the
  place the place manager names, or the configured `site` without the motion
  stack; each recorded scene on its own) from the last two days, with
  when it was ("two minutes ago", "yesterday at 3:20 pm" when the clock is
  synchronised); older memories are deleted hourly, a size cap backs this up,
  and the Console can delete everything at once. Writes are batched, a busy
  disk skips a write and a damaged file is set aside, so the brain never stops
  over its memory.

**Version history.**
- v1: majority-vote label fixed into the name at confirmation; confirmation
  after 3 matches; visibility per frame.
- v2: identity separate from a weighted, fading label belief with
  alternatives; physical gating by motion, depth noise and metric size;
  evidence-based confirmation; visibility grace. On seven recorded scenes it
  removes every mismatch between remembered and current labels, and cuts
  memory records by a third, sub-second records by 59% and spurious
  "left view" events by 84%. With spatial perception v3 it gained
  three-valued relation voting and the place estimate; later, compensation
  of the camera's motion, separate line-of-sight bounds, frame-rate
  visibility, spans in view and counting by co-visibility.
- v3: the object map of each place: objects anchored to RTAB-Map's graph and
  kept across visits in their own SQLite file; identity from position, colour
  and height, with the detector's name as a vote; a tentative stage before a
  record enters the map; gone only on depth evidence, replaced, moved and
  back; what holds each object and its viewer-independent relations kept over
  time; the episodic memory filed under the place the place manager names.

The name said for a track is versioned on its own (`naming_engine`):

| Engine | What it does | Reference |
|---|---|---|
| `naming-v1` | the track's label belief: the committed label is the name, the other likely kinds what it could also be | platform engineering (baseline) |
| `naming-v2` (default) | the most specific WordNet category the track's pooled labels support, at an error rate certified by calibration, said once and kept | [papers/05-hierarchical-object-naming](../papers/05-hierarchical-object-naming/) |

**Research lineage.** Expected to become its own research line
(room-anchored and long-term spatial memory).

**Next version.** v4: rooms within a place, with the place estimate matched
to the room names people give the robot; relations tracked as events and
summarised; people as first-class objects. Milestones:
[ROADMAP.md](ROADMAP.md#scene-and-episodic-memory).

---

## 4. Cognition and grounded dialogue

**Purpose.** Understand what a person asks, decide what the robot says and
does about it and when, answer from measurements, and keep facts and actions
in code: the language model chooses among declared tools and phrases what
they return.

**Package.** `cognitus_cognition` (`brain.py`: the ROS-free `Brain`;
`brain_node.py`; Brain v2: `agent.py` the turn's loop, `capabilities.py`
tools and the gate, `skills.py` the robot's tools, `verify.py` the reply
check, `trace.py` per-turn traces; `conversation.py`: the wake phrase and the
reflex stop; `onboarding.py`: activation and onboarding;
`hearing.py`: misheard names; `llm_client.py`: the Ollama and Gemini
clients with tool calling; `llm_settings.py`: the mode and the cloud's key;
`map_graph.py`: RTAB-Map's node poses for the object map; the answering
engines: `answering.py` the registry, `answer_v1.py` and `answer_v2.py`, with
answer-v2's `presupposition.py`, `answerability.py` and `measured_scene.py`).

**Interfaces.**

| Direction | Name | Type |
|---|---|---|
| in | `/cognitus/scene_graph` | `cognitus_msgs/SceneGraph` |
| in | `/cognitus/question` | `std_msgs/String` |
| in | `/cognitus/heard`, `/cognitus/heard/timing` | `std_msgs/String` (what the microphone heard, taken once addressed; JSON: when it ended and was read) |
| in | `/cognitus/speaking`, `/cognitus/person_speaking` | `std_msgs/Bool` |
| in | `/cognitus/speech/stop` | `std_msgs/Empty` (a person cut the robot short: the rest of the reply is not said) |
| in | `/cognitus/motion/governor`, `/cognitus/navigation/state`, `/cognitus/motion/state` | `std_msgs/String` (JSON: motion may run, navigation is ready, the mission manager's command under way or how it ended) |
| out | `/cognitus/motion/plan`, `/cognitus/motion/stop`, `/cognitus/robot/active` | `std_msgs/String` (JSON: a validated plan), `std_msgs/Bool` (stop; Activate .. Sleep, latched) |
| out | `/cognitus/conversation` | `std_msgs/String` (JSON, latched: whether a person is talking to the robot) |
| parameter | `brain` | `v2` (the language model with the robot's tools; `brain.yaml`) or `rules` (v1) |
| parameter | `answer_engine` | `answer-v2` (measurement-grounded abstention, default) or `answer-v1` (look-up baseline) |
| in | `/cognitus/platform`, `/cognitus/input/active` | `std_msgs/String` (JSON, latched) |
| in | `/cognitus/console/activate` | `std_msgs/Empty` |
| in | `/cognitus/console/ask` | `std_msgs/Empty` (the screen's tap to talk: the conversation opens as with the wake phrase) |
| in | `/cognitus/onboarding/answer` | `std_msgs/String` (JSON, touch answers) |
| parameter | `robot_profile` | the robot's profile (`cognitus_motion`): its outline, so motion commands keep their distances from its front |
| out | `/cognitus/onboarding/state` | `std_msgs/String` (JSON, latched: the pending question) |
| parameter | `site`, `profile_dir` | the site's profile (`<data_dir>/cognitus/profiles/<site>.json`) |
| client | `/cognitus/find_objects` | `cognitus_msgs/srv/FindObjects` |
| out | `/cognitus/utterance` | `cognitus_msgs/Utterance` (kind, text, question, referenced objects, model, latency) |
| out | `/cognitus/asked` | `std_msgs/String` (every question taken, typed or heard after the wake phrase, as understood) |
| out | `/cognitus/scene/view` | `std_msgs/String` (JSON, latched: the scene memory for the Console and the live record, when its facts change and once a second) |
| out | `/cognitus/names/preload` | `std_msgs/Empty` (the language model is asked what a question is about: perception loads its name encoder) |
| in | `/cognitus/settings/llm` | `std_msgs/String` (JSON, latched: the mode chosen in the Console, `local` or `cloud`) |
| out | `/cognitus/llm/state` | `std_msgs/String` (JSON, latched: mode, model, ready, error; never the key) |
| parameter | `settings_dir` | the mode (`llm.json`) and the cloud's key (`secrets/google_api_key`, private) |
| HTTP | Ollama (local mode) | local language model server; `llm_model` default `qwen3:1.7b`; never loaded in cloud mode |
| HTTPS | Google Gemini API (cloud mode, the default) | `gemini-2.5-flash-lite` first, `gemini-3.1-flash-lite` for a request the first cannot answer for a passing reason; a request given up after 10 s; text only, never a camera image |
| file | `<data_dir>/cognitus/traces/` | Brain v2's traces: one JSON line per turn, one file per day, kept 14 days |

**Current version: v2** (Brain v2).
- *Understanding:* every sentence said to the robot after the wake phrase (or
  typed) is a turn. The language model gets the robot's context (the time, whether it can
  move, the mission under way, a recorded scene or its own camera, the place,
  the measured scene), the last four turns as said and the tools offered now,
  and answers with a reply, a short question back when the request is
  unclear, or tool calls. "Stop" in a transcript stops all motion before the
  model sees the turn.
- *Tools* (`skills.py`): `look_up_objects`, `describe_view`, `recall`,
  `where_am_i`, one tool per motion command (`turn`, `turn_toward`,
  `approach`, `go_to`, `back_off`, `look_around`, `explore`, `return_home`),
  `stop`, `end_conversation`. The set is fixed; the motion tools are offered
  only while the governor runs enabled, navigation is ready and the robot is
  activated, so the model never sees a motion it cannot ask for.
- *Gate* (`capabilities.Gate`): every call is checked before it runs: a tool
  offered now, its arguments against its JSON schema, and a spoken "yes"
  first for exploring, going back to where it started, and going to something
  out of view or farther than 3 m. A refused call goes back to the model with
  its reason. Motion commands are then validated against what was measured
  (`Brain.plan_motion`) before the mission manager gets a plan.
- *Facts in code:* `look_up_objects` runs memory, search and the verdicts of
  `Brain.lookup` (existence, counts, relations, comparisons, positions); the
  model only phrases what the tools return, and words decided in code (a
  motion plan's sentence, "Stopping.", a goodbye) are said as they are.
- *Reply check* (`verify.py`): every distance a sentence states must be one
  the robot measured before the sentence is said. An unsupported first
  sentence makes the model answer once more, a later one is dropped, and with
  nothing left a fixed sentence is said. Objects a reply names that nothing
  measured are noted in the trace.
- *Bounded turns:* at most three model steps, the last offering no tools; a
  stop heard while the model decides voids that turn's motion and any action
  waiting for a yes.
- *Waking and sleeping by voice:* "Hey Kogi" wakes a sleeping robot (no
  introduction; the screen's Activate alone starts exploring of its own); a
  request to sleep is a tool, and the robot sleeps once its reply is said;
  asleep, only the wake phrase is listened for and nothing else is kept.
- *Spoken failure:* a model that cannot be reached is said aloud, in the words
  of the mode in use, and connected again in the background; while it is not
  ready a person is answered at once in fixed words and the turn dropped; a
  fault in the turn's own code is said as such; a stop said meanwhile is
  answered "Stopping." (the stop itself never waits for the model).
- *Traces:* each turn's model steps, gate decisions and tool results with
  their times, and its latency from the end of speech to the first sound by
  stage (the voice-activity pause, recognition, waiting, the model to the
  first sentence, synthesis), also as one log line per turn.
- *Mission reports:* the mission manager's reports (exploring started or
  ended, a command done or failed with its reason) are spoken by the node
  outside the model, and the model's context carries the mission under way.

Shared by v1 and v2:
- *Narration policy:* quiet by default (the robot and the simulation): a
  greeting and one overview after it, then only what is watched for, the place
  estimate (said as "this looks like a kitchen") and changes of the objects it
  knows; ``narration: full`` adds an overview of each new view, the salient
  relations within it and idle remarks; nothing is narrated twice.
- *Measure first, then speak:* only TRUE relations are voiced; support is
  voiced only from measured support edges; an inferred support edge or an
  UNKNOWN relation is never stated.
- *Name matching:* a misheard object name in the transcript ("trashkin") is
  matched to the closest name the detector uses, by sound skeleton and
  spelling, with objects actually seen preferred (`hearing.py`).
- *Grounded Q&A:* every distance, direction and relation is computed before
  the model is called. A question about particular objects is answered by the
  selected answering engine, in both brains (in v2 as the `look_up_objects`
  tool): `answer-v2` has the model read what the question takes for granted,
  searches the recent views for what memory does not hold, checks every
  premise against the measurements and answers, asks which one or declines
  in fixed words; `answer-v1` finds the objects named (a parse, checked
  against the question's own words) → memory → search → answer.
- *Code-decided verdicts:* for existence and counting questions the code
  decides the answer from memory and search; the model only phrases it.
- *Measured values only:* distances are the relation engine's horizontal range, directions
  its bearing about the gravity vertical, heights are above the measured
  floor ("at table height"); numbers between objects are the relation
  engine's own values; comparisons are made only between objects measured at
  the same time, "about the same" within the noise band; an object out of
  view is told with when it was last seen.
- *Voice guards:* "attached to" only with depth evidence; "on" held back when
  the holder's top is above the camera and hedged when the holder hides the
  object; no left/right between stacked objects or objects on one holder;
  "on the floor" only when asked where something is and the contact is
  measured. The relations themselves stay as measured (the Console shows
  them).
- *Speed:* the answer prompt carries only the facts the question needs, every
  prompt opens with the same persona so the model's prefix cache is reused,
  and answers are spoken from their first sentence while the rest is
  generated. The language model loads after perception at start.
- *Camera silence:* live, after 3 s without a view the robot says so, answers
  that it cannot see, and volunteers nothing until views come back.
- *Watch list:* an object asked about but not found is watched for 90 s and
  announced if it appears.
- *Turn-taking:* never starts over a person, discards narration whose objects
  have left the view.
- *Activation and onboarding:* on Activate the robot introduces itself
  shortly ("Hi, I'm Kogi!", then how to talk to it); on
  the live camera it then asks one question, what to
  keep an eye out for, confirming the answer and accepting touch answers from
  the Console; with recorded scenes only a short introduction is spoken and the
  question follows the first switch to the camera. It asks nothing about the
  person or the room: the robot cannot tell who is in front of it. The answer
  joins the vocabulary, the facts of answers (told, not measured) and a
  permanent watch for those objects.

**Version history.**
- v1 (`brain: rules`): the kind of each sentence decided by rules, a parse
  call for the objects of a question, measured facts phrased by the model.
  Selectable until the live trial of v2; the ROS-free replay (`make replay`)
  runs it.
- v2 (`brain: v2`, default): the language model understands each request and
  chooses among the robot's declared tools through a gate in code, with the
  facts decided in code, physical actions confirmed first, a reply check,
  conversation history, spoken failure and per-turn traces.

The answering of a question about particular objects is versioned on its own
(`answer_engine`), and both brains use the selected engine:

| Engine | What it does | Reference |
|---|---|---|
| `answer-v1` | looks up what was measured about the objects named and lets the model phrase it, with counts, relations and comparisons decided in code | platform engineering (baseline) |
| `answer-v2` (default) | measurement-grounded abstention: every premise checked against the measurements; answer, ask which one, or decline in fixed words | [papers/04-measurement-grounded-abstention](../papers/04-measurement-grounded-abstention/) |

**Research lineage.** Expected to become its own research line (verified
spatial grounding of language).

**Next version.** Spatial-language goals resolved against measured relations
("the chair behind the table"), and the tools offered from the hardware the
robot discovers. Milestones:
[ROADMAP.md](ROADMAP.md#cognition-and-grounded-dialogue).

---

## 5. Voice

**Purpose.** Speak the robot's utterances and hear people's questions,
offline.

**Package.** `cognitus_voice` (`speech.py`, `tts_node.py`, `stt_node.py`).

**Interfaces.**

| Direction | Name | Type |
|---|---|---|
| in (tts) | `/cognitus/utterance` | `cognitus_msgs/Utterance` |
| out (tts) | `/cognitus/speaking` | `std_msgs/Bool` |
| out (tts) | `/cognitus/speech_audio` | `cognitus_msgs/SpeechAudio` |
| out (tts) | `/cognitus/speaker/sounding` | `cognitus_msgs/SpeechAudio` (whatever the loudspeaker plays: a sentence's part, the activation sound, a simulated question) |
| in (tts) | `/cognitus/speech/stop` | `std_msgs/Empty` (a person cut in: the sentence and the queue are dropped) |
| in (stt) | microphone, or `/cognitus/question_audio` in simulation | audio / `std_msgs/String` (WAV path) |
| in (stt) | `/cognitus/conversation`, `/cognitus/onboarding/state` | `std_msgs/String` (JSON, latched: when every word matters) |
| in (stt) | `/cognitus/speaking`, `/cognitus/speaker/sounding`, `/cognitus/motion/governor`, `/cognitus/robot/active` | the robot holds the floor, its loudspeaker plays, motion may run, the robot is activated |
| out (stt) | `/cognitus/question`, `/cognitus/person_speaking` | `std_msgs/String`, `std_msgs/Bool` |
| out (stt) | `/cognitus/heard`, `/cognitus/heard/timing` | `std_msgs/String` (the sentence; JSON: when it ended and was read) |
| out (stt) | `/cognitus/speech/stop`, `/cognitus/motion/stop` | `std_msgs/Empty`, `std_msgs/Bool` (cut-in; "stop" while moving) |

**Current version: v1.**
- *Text-to-speech:* Piper (`en_US-ryan-medium` by default) with a
  configurable robot voice effect (`none`, `subtle`, `classic`); synthesis
  runs one sentence ahead of playback, so no silence falls inside a reply;
  sentences in fixed words are synthesised once and kept, the wake and
  goodbye replies prepared while idle.
- *Speech recognition:* faster-whisper (`small.en`, float16 on the GPU), biased
  towards common indoor object names with hotwords so they come out as the
  detector spells them; full decoding only inside a conversation, during
  onboarding and for simulated questions, otherwise a light decoding for the
  wake phrase first; utterances older than 10 s are dropped.
- *Voice activity detection:* the speech-band level against the tracked noise floor (tuned by `vad_margin_db` and
  `vad_min_level`); the brain answers only after the wake phrase "Hey Kogi".
- *Echo cancellation and barge-in:* PulseAudio's WebRTC echo canceller between the robot's speaker and microphone;
  the robot listens while it speaks, and the wake phrase or "stop" over its voice cuts its sentence (without the
  canceller, listening pauses while the robot speaks). If the canceller goes, both nodes fall back to the devices it
  wrapped.
- *Stop word:* a small "stop" model on the microphone stream (`models/wakeword/stop.onnx` on openWakeWord's runtime
  and feature models, CPU only), run while the robot may move or speaks with its voice cancelled, stops the wheels as
  the word ends, next to the "stop" in every transcript.
- *Noise:* WebRTC noise suppression and automatic gain on each utterance before recognition (`noise_suppression`,
  `auto_gain_dbfs`).

**Version history.** v1 is the first version.

**Research lineage.** Platform engineering.

**Next version.** v2: field validation of recognition, turn-taking and
barge-in on the robot's own microphone and speaker in real rooms. Milestones:
[ROADMAP.md](ROADMAP.md#voice).

---

## 6. Motion and navigation

**Purpose.** Move safely in a home: explore a place on its own once a person
has activated the robot, map it with the objects seen on it, and carry out
spoken commands, which come before exploring; "stop" comes before everything.

**Architecture.** The standard ROS 2 navigation stack, configured for the
robot by a profile, with COGNITUS's own safety and mission layers around it:

- *Robot profile* (`config/robots/<robot>/profile.yaml`, `robot.py`): outline
  and height, the drives the base can be in with their limits and turning
  radius, how a person switches the drive, the vendor drivers, where the lidar
  and camera sit, the depth camera's range and view. A vendor's base status
  becomes one base state through an adapter (`adapters/`). A URDF is made
  from the profile (`description.py`). Nothing else in the package names a
  robot; the AgileX LIMO Pro is the shipped profile.
- *Sensing*: the lidar without the robot's own body (`laser_filters`), the
  depth camera as a decimated point cloud (`image_proc`, `depth_image_proc`),
  and a drop detector that turns the edge of a step down into obstacle points
  and remembers the edges in the map for the run, given to the costmaps as a
  Nav2 keepout filter (`drops.py`).
- *Pose, maps and places*: an EKF on wheel odometry and the IMU; RTAB-Map on
  the lidar and the registered camera, one database holding a map per place
  (`mapping.py`, `config/rtabmap.yaml`); the place manager (`places.py`,
  `place_node.py`) turns RTAB-Map's maps into the robot's places: a fresh map
  is recognised as a known place or becomes a new one, a new place found to be
  a known one merges into it, and a robot lifted and carried holds its wheels
  and finds its place again where it is set down.
- *Navigation* (`navigation.py`, `config/nav2/`): costmaps with the lidar, a
  3D voxel layer, the remembered drops and unknown space tracked; per drive,
  Smac state lattice (the robot's real outline checked along every path) and
  Regulated Pure Pursuit rotating onto the path for a base that turns in place, Smac Hybrid-A* (Reeds-Shepp, only through space a sensor has
  seen) and Regulated Pure Pursuit reversing for one steered like a car, so
  U-turns and three-point turns are planned; behaviour trees per drive. The
  navigation supervisor starts Nav2 for the drive the base reports and again
  when it changes; the container is given the parameter file, which the
  costmaps inside it read.
- *Safety chain*: every velocity passes Nav2's Collision Monitor (stop,
  slowdown and approach zones from the outline, on the live lidar, depth and
  drop points) and then the governor (`governor.py`), the only publisher to
  the base: activation, the stop latch, watchdogs on the sensors, base faults
  and drive, speed caps and ramps.
- *Missions* (`missions.py`, `mission_node.py`, `coverage.py`,
  `frontiers.py`): a person's commands through Nav2's actions and turns on
  the spot; exploring by what the camera has not seen yet (next-best views);
  stop over a person's command over exploring; a new place, or one not explored to its
  end, is explored after an Activate, and exploring ends back at the start.
- *Processes*: the C++ parts as components of three multi-threaded
  containers, the governor alone, the helper nodes in one single-threaded
  Python process; all of it the systemd user unit `cognitus-motion.service`,
  started and stopped with `scripts/motion.sh`.
- *Commands* (`commands.py`): stop, turn (180 degrees is a U-turn), turn
  toward X, approach X (down to a couple of centimetres, never close to a
  person), go to X, back off, look around, explore, return home; validated
  against the scene memory and the robot's place in the map.

Running it on the robot: [DEPLOYMENT.md](DEPLOYMENT.md).

**Interfaces.** `/cognitus/base/cmd_vel` (only the governor publishes it; the
base driver's velocity input is remapped to it), `/cognitus/motion/cmd`
(every velocity source: Nav2, its behaviours, a mission's crawl) →
Collision Monitor → `/cognitus/motion/request` → governor;
`/cognitus/motion/plan` (the brain's validated plan),
`/cognitus/motion/stop` ("Kogi, stop", the Console's STOP),
`/cognitus/robot/active` (latched by the brain: awake .. asleep),
`/cognitus/console/activate` (the screen's Activate: the only one that starts exploring),
`/cognitus/motion/state`, `/cognitus/motion/governor`,
`/cognitus/navigation/state`, `/cognitus/base/state` (latched or JSON
states), `/scan_filtered`, `/cognitus/depth/points`, `/cognitus/drop/points`,
`/cognitus/drop/keepout` and `/cognitus/drop/filter_info` (the remembered
drops, latched), `/cognitus/drop/checking`, `/map`, `/cognitus/place`
(`cognitus_msgs/Place`, latched) and `/cognitus/place/command`
(`cognitus_msgs/PlaceCommand`); the robot's sensors on `/odom`, `/imu`,
`/scan` (a driver that publishes elsewhere is remapped in its profile).

**Current version: v2.** The architecture above, running on the robot.

**Research lineage.** Planned research line (room-anchored relations for
language-directed navigation).

**Next version.** Rooms and a map view on the robot's screen: the place's
map with the robot, its rooms, the objects of the object map (module 3) and
the drops.
Milestones:
[ROADMAP.md](ROADMAP.md#behaviours-and-navigation).

---

## 7. Simulation and evaluation

**Purpose.** Run the complete stack on real RGB-D recordings, record every
run, and turn recordings into evidence: replays, comparisons and videos.

**Packages.** `cognitus_sim` (`nyu_raw.py`, `player_node.py`,
`scenario_node.py`, `recorder_node.py`, `session.py`, `replay.py`) and
`tools/studio` (`render.py`, `showcase.py`, `promo.py`).

**Interfaces.**

| Component | Publishes / reads |
|---|---|
| `dataset_player` (recorded scenes as a camera) | the dataset topics of module 1, `/cognitus/dataset/library` and `/cognitus/dataset/status` (JSON, latched), `/cognitus/scene/reset` when a run starts, `/cognitus/sim/frame` (`DatasetFrame`: stamp, scene, frame number), `/cognitus/sim/done`; serves `/cognitus/dataset/command` (load, play, pause, stop, loop); wakes only when a frame, the end or the status is due; with `max_rate_hz` (perception's rate) it decodes and sends only the frames perception will process |
| `scenario_node` (simulated person) | follows `/cognitus/dataset/status`; publishes `/cognitus/question_audio`, `/cognitus/person_speaking`, `/cognitus/sim/question`; each question synthesised once per voice and wording and kept in `audio_dir` |
| `recorder_node` | subscribes to scene graphs, searches, questions, transcripts, utterances, speech audio and the hardware report; in simulation writes one session folder; on the robot keeps one session per dataset scene (`<data_dir>/sessions/<scene>/`, replaced by each complete run), a light record of every live run without pictures or sound (`<data_dir>/live/`, in chunks, pruned hourly after 30 days or beyond 200 MB), and a full session with pictures while the Console's Record toggle is on (`<data_dir>/sessions/live-<time>/`; at most 30 minutes, a 5 GB free-space floor, never deleted automatically); latches `/cognitus/recorder/state` with the space the recordings take |
| session folder | `meta.json`, `frames.jsonl`, `graphs.jsonl`, `speech.jsonl`, `questions.jsonl`, `transcripts.jsonl`, `searches.jsonl`, `audio/` |

**Current version: v1.**
- *NYU Depth V2 raw converter:* a NumPy/OpenCV transcription of the official
  toolbox; pairs colour and depth by time, undistorts, converts Kinect
  disparity to metres and registers depth to the colour camera; reads scenes
  from local or remote zip archives with range requests.
- *Dataset player:* the library of scenarios whose sequence is on the
  machine; a chosen scene is played with the Dabai's message types and its
  recorded timing, paused, stopped or looped from the Console, and perception
  reads it as its `dataset` input, so the core launch is identical in
  simulation and on the robot. Recorded NYU scenes played on the robot are
  the main, reproducible demo mode.
- *Scenario person:* asks the loaded scene's questions with a human voice,
  politely timed on the scene's playback clock.
- *Session recorder and offline replay:* the same session format from a
  replay through the ROS 2 graph or a ROS-free discrete-event replay; every scene graph is logged
  with its objects, relations, support edges, gravity source and context
  tags; `meta.json` records the models, the sensor and the relation engine
  used.
- *Studio:* renders a session into a 1080p video in which everything on
  screen is read from the log, until the COGNITUS Console takes over video
  production (module 8).

Seven NYU Depth V2 raw scenes have scenarios today (`src/cognitus_sim/scenarios/`);
`dining_room_0003` and `furniture_store_0001a` are held out for evaluation.

**Version history.** v1 is the first version.

**Research lineage.** Platform engineering; it provides the evaluation
infrastructure for every research line.

**Next version.** v2: side-by-side evaluation of module versions on the same
recordings, and recording and replay of sessions captured with the robot's
own camera. Milestones: [ROADMAP.md](ROADMAP.md#simulation-and-evaluation).

---

## 8. COGNITUS Console

**Purpose.** One visual front end for the robot's screen and for the demo
and presentation videos.

**Package.** `cognitus_console` (a web app served on the robot).

**What it shows.** The camera view with detection brackets, instance masks,
labels and distances (live, the camera picture at the source's own rate as
MJPEG, `/media/camera.mjpg`, with the newest detections drawn over it and no
overlay while the base moves); a top-down radar of the objects around the robot; the
measured relations, with undecided ones visibly distinct; the person's
question and the robot's answer as subtitles; a friendly animated face whose
expression follows the robot's state (idle, listening, thinking, speaking,
unsure, found it). The person talks to the robot by voice ("Hey Kogi"), or taps
Ask where the room is too loud for the wake phrase; touch controls switch between
the face and the full panel view, choose what the robot
sees, show its hardware, put it to sleep, and stop it while it may move (a large
STOP button), next to the "Activate" button of the start screen.

**Sources.** Live, from the running stack, and replay, from a recorded
session log at its own timing; the same interface for both. On the live
stack the robot screen's selector offers the recorded scenes on the robot
(library cards with picture, room type and length; play, pause, stop, loop)
and the switch to the robot's own camera, enabled once the camera publishes;
in replay it offers the recorded sessions for video production.

**Status.** In development. It runs fullscreen on the robot's 7" screen
(1024 × 600) and is viewable from any browser on the LAN; it answers only
requests made to the robot's own names, and its WebSocket only pages it
served itself. Once it draws every
panel, the demo videos are produced from it, by replaying a session in a
headless browser at 1080p and capturing it, and it replaces the studio
renderer in that same change. Milestones:
[ROADMAP.md](ROADMAP.md#platform-milestones).

---

## Versioning policy

1. **A module version is identified by its behaviour-defining component.**
   For spatial perception this is the relation engine (`srm-v1`, `srm-v2`,
   `srm-v3`, `srm-v4`); for other modules it is the component that decides
   their output (for example the conversation in cognition, the `brain`
   parameter: `v2` or `rules`). A component inside a module that a method
   defines is versioned the same way: the naming engines (`naming_engine`)
   and the answering engines (`answer_engine`). A change that alters what a
   module produces for the same input is a new version; a refactor, a fix or
   a performance improvement is not.
2. **Versions stay selectable as baselines when practical.** A new version is
   added next to its predecessors, not in place of them, so it can be compared
   with them on the same recordings (`relation_engine` is the model).
3. **Interfaces in `cognitus_msgs` are the stable contract.** Modules talk only
   through these typed topics and services, which is what lets one module be
   replaced by a newer version without touching the others. Interface changes
   are additive wherever possible.
4. **Each version records the reference that defines it**: a paper, a
   manuscript or a technical report (the `reference` field of each engine:
   `engines.py`, the naming engines in `tracking.py`, `answering.py`).
5. **Sessions and logs record which versions produced them.** A scene graph
   carries the engine that produced it (`SceneGraph.engine`), and a session's
   `meta.json` records the relation, naming and answering engines and the
   models used, so every
   recording, demo and evaluation can be attributed to exact versions.

**Module versions and package versions.** Module versions describe behaviour;
package versions (`package.xml`, `__version__`) describe released code. The
packages that carry a module's defining component follow its major version.
Current package versions: `cognitus_spatial` and `cognitus_perception` 4.0.0
(spatial perception v4); `cognitus_cognition` 2.0.0 (cognition v2); `cognitus_msgs` 1.6.0; `cognitus_integration`
1.1.0; `cognitus_voice`, `cognitus_sim`, `cognitus_console` and
`cognitus_platform` 1.0.0; `cognitus_motion` 2.0.0 (motion v2).
