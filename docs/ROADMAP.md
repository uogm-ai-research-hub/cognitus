# Roadmap

COGNITUS is a modular cognitive platform for robots and autonomous systems
that perceive, understand space, remember, converse and act, on the edge; a
cloud service is used only for the language model. Each module evolves in versions, and the platform grows by
adding modules. This page describes where each module stands, the versions and
capabilities planned next, and the milestones that concern the platform as a
whole. It is written for partners, sponsors and teams evaluating COGNITUS for
their own robots or vehicles.

The module contracts and version histories are in [MODULES.md](MODULES.md).

## Where COGNITUS is today

| Module | Version | What it delivers today |
|---|---|---|
| Spatial perception | v4 | A prompt-free detector perceives thousands of object names with no word list, as a TensorRT engine on the Jetson Orin Nano. Every object receives a measured distance, a 3D position and what physically holds it; the floor, walls and table tops are measured as surfaces; thirteen relations between every pair of objects, each decided as true or false, or reported as undecided where the sensor could not measure it. Version 4 refines the physical tests of version 3 (sloped surfaces, contact told from occlusion) and decides more support relations, and more of them right, on NYU Depth V2's human support labels. The earlier engines (v1 on 2D boxes, v2 depth-aware on boxes, v3 the frozen physical engine) stay selectable as baselines. |
| Grounded object search | v1 | Finds an object a person names in the last 20 s of views, the name matched by meaning to the prompt-free detector's labels, and measures it with the relation engine together with everything around it. |
| Scene and episodic memory | v3 | Stable object identities that hold a belief about what each object is, relations stabilised over time from measured decisions only, an estimate of the kind of place the robot is in, and an episodic log of what was seen and said. With its wheels on, the robot keeps the objects of every place it knows in that place's map across visits, notices an object gone, moved or replaced only when its depth camera shows the place empty or taken by another object, and answers where it last saw something. |
| Cognition and grounded dialogue | v2 | A language model (in the cloud by default, text only) understands each request and chooses among the robot's declared tools: looking up objects, describing the view, recalling the past, saying where it is, each motion command, stopping. Code checks every call before it runs and decides every fact (existence, counts, relations, distances, positions); the model only phrases them, physical actions such as exploring are confirmed with the person first, and what is not measured is never stated. The robot also narrates what it sees. |
| Voice | v1 | Offline speech synthesis with a robot voice and speech recognition on the GPU biased towards the objects the robot knows; noise suppression; an echo canceller so the robot listens while it speaks and can be cut short with "Hey Kogi" or "stop"; a "stop" word model while it may move; turn-taking that never talks over a person. |
| Motion and navigation | v2 | Explores a place on its own once activated and carries out a fixed set of spoken commands (turn, turn toward or approach an object, go to it, back off, look around, explore, return home), validated in code against the scene memory, on the standard ROS 2 navigation stack configured from a robot profile; every velocity passes Nav2's Collision Monitor and a motion governor that only lowers it; "Kogi, stop" and the on-screen STOP before everything. Motion trials on the robot in progress. |
| Simulation and evaluation | v1 | The full stack on real RGB-D recordings, replayed on the robot itself as the reproducible demo mode, and a session log of every replay from which the videos are produced. |
| COGNITUS Console | in development | The robot screen and video front end: camera view, radar, relations, subtitles and an animated face, live or from a recorded session. |

The same ROS 2 graph runs on an AgileX LIMO Pro (Jetson Orin Nano, ORBBEC
Dabai) and in simulation on recorded RGB-D sequences, so every capability can
be tested before it reaches hardware. On the robot COGNITUS installs natively
on JetPack 6, with no containers; a cloud service is used only for the
language model (the default; a local model is selectable), and only text
reaches it, never a camera image.

## Design principles that will not change

1. **Measure first, then speak.** Language is generated from measured facts;
   what was inferred rather than measured is never stated as a fact.
2. **Abstain rather than guess.** Every relation is true, false or
   undecided, and uncertainty is carried through every stage.
3. **Detector-agnostic.** Partners can keep their own instance-segmentation
   detectors and their own sensors, described by a sensor profile.
4. **Edge-first.** Perception, memory, speech and motion run on embedded
   hardware; only text reaches a cloud language model, and a local one is
   selectable.
5. **Auditable.** Every spoken claim traces to a logged measurement, and every
   log names the module versions that produced it.
6. **Versioned and comparable.** A new module version is added next to its
   predecessor, so improvements are measured, not asserted.

---

## Module roadmaps

### Spatial perception

- **v1:** relations on 2D boxes; selectable baseline.
- **v2:** depth-aware relations on boxes with abstention; selectable
  baseline.
- **v3:** physical relations on instance masks: gravity, measured
  structure surfaces, a support forest with measured or inferred provenance,
  boundary occlusion, every relation true, false or undecided; prompt-free
  detection as a TensorRT engine on the Jetson; the frozen baseline every
  later engine is measured against.
- **v4 (current):** version 3 with slope-aware depth tests, an object's own
  depth layer as its points, one floor-refined gravity, and support and
  occlusion tests that tell a contact or an occluder from a visibility cut;
  measured against v3 on the same frames.
- **Next:** srm-v4 on the robot's live camera, with the remaining reasoning
  cost moved to the GPU where it pays; then further SRM relation engines,
  each added next to its predecessors and compared with them on the same
  recordings:
  - relations with a stated confidence, not only a decided or undecided
    state;
  - containment (*in*, *inside*), object extent and orientation, so contact
    and alignment are measured for every shape;
  - reachability and free-space relations for manipulation and parking
    ("is there room to place the tray?");
  - explicit tracking of what is hidden and by what.
- **Capability milestones:** hardware discovery that chooses the sensor
  profile (depth range, noise model, camera height) from what is attached;
  sensor profiles for common RGB-D and stereo cameras; outdoor use through a
  sunlight-capable depth camera and its sensor profile (the structured-light
  camera of the LIMO Pro is an indoor sensor); latency, power and accuracy
  measured on the Jetson Orin Nano.

### Grounded object search

- **v1 (current):** search by name over recent views: the name matched by
  meaning to the prompt-free detector's labels, the object measured by the
  relation engine.
- **v2:** search over room-anchored memory as well as recent views ("where
  did you last see my keys?"); past views searchable by description through
  keyframe image embeddings.

### Scene and episodic memory

- **v1:** identities, stable relations, episodic log.
- **v2:** object identity separate from a label belief with alternatives;
  physical gating by motion, depth noise and metric size; relation voting on
  measured decisions only; place estimate.
- **v3 (current): objects anchored in the place's map.** The objects of every
  place the robot knows are kept in that place's map (RTAB-Map, on the lidar
  and the camera) across visits and days, anchored to its pose graph so they
  move with it when a loop closes. An object keeps its identity by position,
  colour and height, the detector's name only a vote; a new one enters the
  map only after several sightings; an object is found gone, moved or
  replaced only when the depth camera shows its place empty or taken by
  another object, never from a missed detection, and each change is said
  once. What holds each object and its viewer-independent relations are kept
  over time, and the robot answers where something is when it is out of
  view, with how long ago, and can go there.
- **v4: memory over time.** Rooms within a place, with the place estimate
  matched to the room names people give the robot; relations tracked as
  events (an object placed, picked up or hidden); people as first-class
  objects (who is near what, who is approaching); event summaries for
  monitoring ("the pallet was moved into the aisle at 14:05"). Episodes get
  text embeddings in a `sqlite-vec` index in the same SQLite file, for
  questions over days ("what did I see near the door yesterday?").

### Cognition and grounded dialogue

- **v1:** narration and grounded question answering by rules; the object
  names in questions matched to the detector's labels by meaning with the name
  matching named search uses (YOLOE's MobileCLIP text embeddings against the
  labels and a broad reference taxonomy, no threshold). Selectable until the
  live trial of v2.
- **v2 (current):** the language model understands each request and chooses
  among the robot's declared tools; a gate in code checks every call, the
  tools decide the facts and the model phrases them; physical actions
  confirmed first; a reply check on stated distances; conversation history;
  a short question back when a request is unclear; spoken failure; per-turn
  traces with latency by stage.
- **Next:** spatial-language requests ("the chair behind the table") resolved
  against measured relations; the tools offered from the hardware the robot
  discovers (a fixed camera has no motion tools, a pan unit adds looking).
- **v3: verified spatial grounding for vision-language models.** A spatial
  fact-checking service: large models propose answers or plans, and COGNITUS
  confirms, corrects or flags each spatial claim against measurements; a
  compact, typed spatial context any language or planning model can consume
  over ROS 2 or HTTP.

### Voice

- **v1 (current):** offline synthesis and recognition (on the GPU), noise
  suppression, echo-cancelled listening with barge-in by the wake phrase or
  "stop", a "stop" word model while the robot may move, turn-taking.
- **v2:** field-validated recognition, turn-taking and barge-in on the robot's
  own microphone and speaker in real rooms.

### Motion and navigation

- **v1:** voice-commanded motion through a custom safety governor (lane
  checks along arcs, a hazard memory); superseded within a day by v2.
- **v2 (current): the standard navigation stack, exploring on its own.**
  Nav2 per drive (Smac state lattice, which checks the robot's real outline,
  and Regulated Pure Pursuit for a base that turns in place; Smac Hybrid-A* with Reeds-Shepp paths for a car-like base, which
  plans its U-turns and three-point turns), costmaps with the lidar, a 3D
  voxel layer from the depth camera and the remembered edges of drops,
  RTAB-Map mapping, exploring by camera coverage after activation; Nav2's
  Collision Monitor and a motion governor (activation, stop latch, sensor
  watchdogs, base state, speed caps) as the only path to the wheels; the
  language model asks for the fixed commands as tools, which code validates
  against the scene memory. Robots are profiles: outline, drives and limits, vendor
  drivers and sensor places.
- **v3: the robot knows its places.** A map per place in one RTAB-Map
  database; at activation, and after being carried, the robot recognises the
  place it is in (or starts a new one), so it can be taken to a new
  environment and still remember the old ones and the objects in them (built;
  the objects with memory v3); go anywhere ("take me to the kettle"),
  spatial-language goals ("the shelf left of the door"), conservative
  behaviour driven by measured visibility.

### Simulation and evaluation

- **v1 (current):** NYU Depth V2 raw replays, on the robot and on a PC;
  session logs; videos rendered from the logs.
- **v2:** side-by-side evaluation of module versions on the same recordings;
  recording and replay of sessions captured with the robot's own camera;
  human-rated evaluation of the robot's descriptions and answers.

---

## Platform milestones

### 1. The complete product on the robot (in progress)

The whole stack runs on the LIMO Pro, with recorded NYU Depth V2 scenes
replayed on the robot as the reproducible demo mode: srm-v4 through
perception, memory, language and dialogue; the COGNITUS Console on the
robot's screen in replay mode; an independent module-by-module review; demo
and presentation videos produced from sessions recorded on the robot.
Installation becomes one command on any robot with the same operating system:
system packages, a pinned Python environment on the vendor's GPU libraries,
every model fetched from its official source and verified, the TensorRT
engine built on the target, the local language model, and autostart of the
stack and the Console; idempotent, logged and removable.

**Value:** a demonstrable, reproducible product on a commercial robot, and a
deployable baseline that integrators can benchmark against their own
requirements.

### 2. The robot knows its body and its people

The robot's own camera and audio through the same chain, with depth
registered to colour and latency measured on live frames. At start-up the
robot discovers its hardware (compute, cameras and depth range, microphone
and speaker, screen) and checks the body its robot profile declares (LiDAR,
drive base, IMU, battery) on the host, and chooses its sensor profile from it, with a stored manual override; an "Activate" button on the
Console brings the face alive and the robot introduces itself by voice;
onboarding asks what to keep an eye out for and stores it for the site.

**Value:** plug-and-play on new robots, and a first-run experience that
explains the robot to the people around it.

### 3. Natural-language tasking

Voice-commanded motion with its safety layer and exploring on its own (motion v2, cognition v2), then go to
named objects and spatial-language goals (motion v3, the next cognition version).

**Value:** natural-language tasking for service, hospitality and assistive
robots.

### 4. Field-ready on embedded hardware

On-robot validation in real homes, offices and labs, with measured latency,
power and accuracy on the Jetson Orin Nano, and human-rated evaluation.

**Value:** a measured, field-tested platform for deployment decisions.

### 5. The robot knows the place

The objects of each place kept in its map across visits (memory v3, on the
robot), then rooms within a place and search over the map (search v2).

**Value:** the robot knows the place, not only the current view.

### 6. Situational awareness over time

Relations as events, people as first-class objects, event summaries
(memory v4).

**Value:** situational awareness for monitoring, logistics and care settings.

### 7. A spatial safety net for foundation models

Verified spatial grounding for vision-language models (cognition v3).

**Value:** foundation models with a measurable, auditable spatial safety net.

### 8. Safety-relevant awareness, indoors and out

Occlusion-aware reasoning and conservative behaviour policies driven by
measured visibility rather than learned confidence (spatial perception,
motion v3); outdoor operation with a sunlight-capable depth camera
through its sensor profile.

**Value:** safety-relevant awareness for mobile robots in shared spaces and a
transferable building block for driver-assistance and autonomous-vehicle
perception.

### 9. Fleets and shared spatial knowledge

Several robots contributing to one shared, room-anchored scene graph, with
lightweight exchange of typed relations instead of raw images for bandwidth-
and privacy-constrained sites.

**Value:** site-wide spatial knowledge for warehouses, hospitals and campuses.

### New modules

The platform is designed to grow by modules. Candidates include manipulation
(grasp and placement planning from measured relations) and multi-robot
coordination; each would join with its own interfaces in `cognitus_msgs`, its
own version history and, where it is research-led, its own research line.

---

## Who it is for

| Sector | What COGNITUS contributes |
|---|---|
| Service and hospitality robots | grounded conversation about the room; go-to-object tasking |
| Assistive and care robots | finding personal items; explaining surroundings to people with low vision |
| Warehouse and logistics AMRs | inventory relations (on shelf, blocking aisle), change events, fleet memory |
| Smart home and consumer robots | camera and microphone stay on the robot (only text leaves it), object memory across days |
| Inspection and security | event logs of what moved, what is hidden, what changed |
| Automotive and autonomous vehicles | interpretable depth-order and occlusion relations as an auditable complement to learned perception |
| Drones and aerial platforms | lightweight relation layer for embedded payloads |

## Working with us

We welcome partners who can provide deployment sites, robot platforms, sensor
hardware or application-specific evaluation, through sponsored research, joint
evaluation studies, or integration of a COGNITUS module into an existing
stack. Background: [MODULES.md](MODULES.md),
[ARCHITECTURE.md](ARCHITECTURE.md) and the
[papers](../papers/). Contact: Erhan Arslan and Naveed
Islam, University of Greater Manchester.

*Versions and milestones are listed in intended order of delivery. Timelines
and scope depend on partner requirements and funding, and later items may
start in parallel where a partner's need justifies it.*
