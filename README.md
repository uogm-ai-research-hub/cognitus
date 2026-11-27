# COGNITUS

**A modular cognitive platform for robots and autonomous systems on the edge.**

COGNITUS gives robots and autonomous systems the abilities they need to work
alongside people: to perceive their surroundings, understand how the things
in them are arranged in space, remember what they have seen, talk about it,
and act on it. Everything runs on the machine itself except the language
model, which runs in the cloud by default (Google Gemini; a local model is
selectable) and receives only text, never a camera image.

Its principle: **a robot says and does only what it can measure.** Spatial
facts come from depth measurements, never from a language model; what the
sensor could not measure is reported as unknown, not guessed.

The platform is built from modules. Each module has one job, a typed
interface to the others, and a version history of its own; a version can be
backed by its own research paper, and new modules join as the platform grows.
Today COGNITUS runs on an AgileX LIMO Pro with a Jetson Orin Nano: it builds a
physical scene graph from an RGB-D camera, tells what it sees and what changes, and answers
questions such as *"Is there a trash can?"*, *"What is on the table?"* or
*"Which is closer, the chair or the fridge?"* from measurements.

![COGNITUS](media/promo/cover.png)

## Modules

| Module | Packages | Version | Research lineage | Status |
|---|---|---|---|---|
| Spatial perception | `cognitus_spatial`, `cognitus_perception` | v4 (`srm-v4`) | Spatial relationship modelling: SRM v1 → SRM v2 → SRM v3 → SRM v4 | default; `srm-v1`, `srm-v2`, `srm-v3` selectable as baselines |
| Grounded object search | `cognitus_spatial`, `cognitus_perception` | v1 | platform engineering | released |
| Scene and episodic memory | `cognitus_spatial`, `cognitus_cognition` | v3; naming `naming-v2` | research line expected; naming-v2: paper 05 | released; `naming-v1` selectable |
| Cognition and grounded dialogue | `cognitus_cognition` | v2 (Brain v2); answering `answer-v2` | research line expected; answer-v2: paper 04 | released; the rule-based v1 (`brain: rules`) and `answer-v1` selectable |
| Voice | `cognitus_voice` | v1 | platform engineering | released |
| COGNITUS Console (robot screen and video front end) | `cognitus_console` | not yet versioned | platform engineering | in development |
| Motion and navigation | `cognitus_motion` | v2 | research line expected | on the robot; motion trials in progress |
| Simulation and evaluation | `cognitus_sim`, `tools/studio` | v1 | platform engineering | released |

Modules talk only through typed ROS 2 topics and services in `cognitus_msgs`,
which is what lets one module move to a newer version without touching the
others. Interfaces, version histories and the versioning policy:
[docs/MODULES.md](docs/MODULES.md).

## What it does

- **Sees everything, not a word list.** Continuous perception runs the
  prompt-free YOLOE-26s-seg detector: instance masks for 4,585 built-in
  names, with no vocabulary to configure. On the robot it runs as a TensorRT
  FP16 engine built on the device.
- **Measures physical relations (SRM v4).** For every object the pixels of its
  instance mask are lifted into 3D with the depth image and aligned with
  gravity. The floor, walls and other large surfaces are measured as a
  structure layer, a support forest records what holds every object (from
  below, or from behind) together with its provenance (*measured* from depth,
  or *inferred* from a prior), and a boundary test decides occlusion. From
  these, thirteen relations between every pair of objects: left of, right of,
  above, below, in front of, behind, near, on, attached to, coplanar,
  occludes, occluded by, overlap. Each relation is **TRUE, FALSE or UNKNOWN**:
  UNKNOWN wherever the sensor did not measure it (too few depth points, a
  hidden base, an inferred support edge).
- **Finds what a person names.** Asked about an object it has not reported,
  it matches the name by meaning to one of the detector's labels ("coffee
  maker" is its "coffee machine") with YOLOE's own text encoder, looks for it
  in its recent views, and measures what it finds with the relation engine
  together with the rest of the frame.
- **Knows roughly where it is.** Place names among the detector's outputs
  ("kitchen", "office") are voted over time into a place estimate, which the
  robot states as what it is: a classification ("this looks like a kitchen"),
  not a measurement.
- **Knows its places.** With its wheels on, it keeps a map of every place it
  works in, recognises a place it knows (at activation and after being
  carried), explores a new one on its own, and files its memories under the
  place they belong to.
- **Remembers.** Objects keep identities across frames, measured relations
  are stabilised over time, and an episodic log records what was seen, where
  and when. With its wheels on, the objects of every place are kept in that
  place's map across visits: the robot tells when one is gone, moved or
  replaced only once its depth camera shows the place empty or taken by
  another object (a missed detection is never enough), and answers where it
  last saw something.
- **Measures first, then speaks.** It greets, gives an overview of each new
  view, then describes how the objects in it relate. Only measured facts are
  spoken: an inferred support or an UNKNOWN relation is never stated, and the
  robot says when it does not know. Existence, counts, relations, distances
  and positions are decided in code; the language model only phrases the
  answer, and a sentence that states a distance the robot did not measure is
  not said.
- **Understands requests and acts on them.** The language model reads each
  request and chooses among the robot's declared tools: look up objects,
  describe the view, recall the past, say where it is, each motion command,
  stop, end the conversation. Code checks every call before it runs;
  exploring, going home and driving to something out of view or farther than
  3 m are confirmed with the person first, and "stop" never waits for the
  model.
- **Takes turns.** It never talks over a person and never describes
  something the camera has already passed. It listens while it speaks (an
  echo canceller takes its own voice out of the microphone), so "Hey Kogi" or
  "stop" cuts it short.

## Demo videos

The demos are made on the robot itself. Recorded RGB-D scenes from
**NYU Depth V2 (raw)** are replayed on the LIMO Pro through the complete
stack, standing in for the robot's own camera, and every run is recorded as a
session: each frame, detection, measurement, search and spoken line, with its
timing. Sessions are rendered into 1080p videos, a showcase and presentation
material by `tools/studio` (`make studio`); the COGNITUS Console takes over
this rendering, so the videos show exactly the panels of the robot's screen.
Scenarios for seven scenes live in
[src/cognitus_sim/scenarios](src/cognitus_sim/scenarios).

## Quick start: simulation on a PC (CPU only)

The full ROS 2 stack in Docker:

```bash
git clone https://github.com/uogm-ai-research-hub/cognitus.git && cd cognitus
make models                          # detectors, voices, speech recognition; pulls the LLM
make build                           # ROS 2 Humble image with CPU PyTorch
make data SCENE=office_kitchen_0002  # fetch and register that NYU Depth V2 raw scene
make sim SCENE=office_kitchen_0002   # run it through the full ROS 2 stack
make studio SCENE=office_kitchen_0002
```

`make sim` starts Ollama and the ROS 2 graph, replays the scene at a quarter
of its recorded speed, lets a simulated person ask the scenario's questions,
and writes a session to `sessions/`; `make studio` renders the newest session
of that scene into a video in `media/demos/` (on the robot, the scene's
session in `data/sessions/`).

Ask your own questions while it runs:

```bash
make ask Q="what is on the table?"
```

The same chain without ROS, for fast iteration, runs from a Python virtual
environment with the packages of [docker/requirements.txt](docker/requirements.txt)
(the language model still comes from the Ollama container):

```bash
make replay SCENE=office_kitchen_0002   # writes a session to sessions/
```

## On the robot (AgileX LIMO Pro)

One command installs everything on the LIMO Pro, or on any robot computer
with the same system (NVIDIA Jetson, JetPack 6, Ubuntu 22.04):

```bash
git clone https://github.com/uogm-ai-research-hub/cognitus.git ~/projects/cognitus
cd ~/projects/cognitus && ./scripts/install.sh
```

The installer checks the platform, adds the missing system packages and
ROS 2 Humble, creates a Python environment on NVIDIA's CUDA build of PyTorch,
builds speech recognition for the GPU, fetches every model from its official
source (sha256 verified), builds the detector's TensorRT engine and the
ORBBEC camera driver, installs Ollama with the local language model, the
motion stack and the ROS 2 workspace, runs the unit tests (a build that fails
them is taken out and the last tested one put back before any service
restarts), and starts the stack with the COGNITUS Console in a kiosk on the
robot's screen (the desktop opens on demand), at every boot from then on. It
skips whatever is already in place, so it is also the update command after
`git pull`; `--dry-run` shows the plan first. The services it starts do not
drive the robot: motion runs only when started (`scripts/motion.sh`), behind
its safety chain. ROS stays on the robot: no machine on the network reaches
its topics.

The steps, the services, the model folder, the camera and every setting:
[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

On the robot's Jetson Orin Nano the detector runs as a TensorRT FP16 engine
and speech recognition in float16 on the GPU; the relation engine's
reasoning runs on the CPU cores as numba-compiled kernels.

## How it is built

**See** (RGB-D camera, prompt-free instance segmentation) → **measure**
(SRM v4: 3D object points, structure layer, support forest, thirteen
TRUE / FALSE / UNKNOWN relations) → **remember** (identities, stable
relations, the object map of each place, episodic log) → **converse** (a
language model, in the cloud by default or on the device, chooses among the
robot's tools and phrases the facts code decided; speech in and out on the
device) → **act** (validated motion commands through Nav2 and the safety
chain).

| Package | Role |
|---|---|
| `cognitus_spatial` | detection wrapper, versioned relation engines (`srm-v1`, `srm-v2`, `srm-v3`, `srm-v4`), sensor profiles, tracking, scene memory, place estimate, the object map of a place and its SQLite store, facts, object search (pure Python, tested) |
| `cognitus_perception` | ROS 2 node: RGB-D in, scene graph out; `relation_engine` parameter; `find_objects` service |
| `cognitus_cognition` | the brain: the conversation (Brain v2: the language model's tools, the gate in code, the reply check, per-turn traces; the rule-based conversation selectable), narration policy, grounded Q&A, episodic memory, holding the object map of the place it is in (loaded per place, re-anchored to RTAB-Map's graph), misheard-name matching, language model clients (Google Gemini in the cloud, Ollama on the device) |
| `cognitus_voice` | Piper text-to-speech with a robot voice, faster-whisper speech recognition on the GPU, noise suppression, a "stop" word model, barge-in over the echo-cancelled microphone |
| `cognitus_platform` | hardware discovery: what the robot is built from, and the camera's sensor profile chosen from it |
| `cognitus_console` | COGNITUS Console: the robot-screen web app (camera overlay, radar, relations, subtitles, face), live and replay |
| `cognitus_sim` | NYU raw converter, virtual camera, scenarios, session recorder, offline replay |
| `cognitus_msgs` | typed messages and services: the contract between modules |
| `cognitus_integration` | launch files: `cognitus_core`, `sim`, `limo_pro` |
| `cognitus_motion` | robot profiles, sensing, RTAB-Map maps per place and the place manager, Nav2 per drive, collision monitor, motion governor, missions and exploring by what the camera has not seen, spoken command set (started on demand: `scripts/motion.sh`) |
| `tools/studio` | renders sessions into demo videos, the showcase and the promo images |

Details and design decisions: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Research programme

Each module version is defined by a documented method, and the methods with a paper behind them are reproducible
from this repository: [papers/](papers/README.md) holds one folder per paper with its method mapped to the code,
the stored results, figures, a worked example and a reproduction script. A newer version becomes the default and the
older ones stay selectable, so every paper runs on the code it describes.

<p align="center">
  <a href="papers/01-real-time-spatial-relations/"><img src="papers/01-real-time-spatial-relations/media/banner.png" width="49%" alt="Paper 01"></a>
  <a href="papers/02-depth-aware-spatial-relations/"><img src="papers/02-depth-aware-spatial-relations/media/banner.png" width="49%" alt="Paper 02"></a>
  <a href="papers/03-selective-relation-extraction/"><img src="papers/03-selective-relation-extraction/media/banner.png" width="49%" alt="Paper 03"></a>
  <a href="papers/04-measurement-grounded-abstention/"><img src="papers/04-measurement-grounded-abstention/media/banner.png" width="49%" alt="Paper 04"></a>
  <a href="papers/05-hierarchical-object-naming/"><img src="papers/05-hierarchical-object-naming/media/banner.png" width="49%" alt="Paper 05"></a>
</p>

| Paper | Module version | Chosen with |
|---|---|---|
| [01](papers/01-real-time-spatial-relations/) Real-time spatial relationship modelling on 2D boxes: seven relations in the image plane | `srm-v1` | `relation_engine` |
| [02](papers/02-depth-aware-spatial-relations/) Depth-aware spatial relationship modelling: a per-object depth descriptor with a reliability flag, metric 3D positions, thirteen relations | `srm-v2` | `relation_engine` |
| [03](papers/03-selective-relation-extraction/) Selective relation extraction from one RGB-D image: gravity, a structure layer, a support forest with measured or inferred provenance, thirteen relations that are TRUE, FALSE or UNKNOWN | `srm-v4` (default), on `srm-v3` | `relation_engine` |
| [04](papers/04-measurement-grounded-abstention/) Measurement-grounded abstention: the premises of a question about objects are checked against what the robot measured, and it answers, asks which one, corrects the premise or declines | `answer-v2` (default) | `answer_engine` |
| [05](papers/05-hierarchical-object-naming/) Hierarchical object naming with a guaranteed error rate: each tracked object named at the most specific WordNet category its pooled labels support, calibrated so that wrong names stay below a declared rate | `naming-v2` (default) | `naming_engine` |

`srm-v3` reproduces the reference implementation of its method decision for decision, pinned by a parity test, and
`srm-v1` reproduces the original implementation relation for relation. Every scene graph and session records the
engines that produced it. Memory, dialogue and navigation are expected to have research lines of their own.

## Repository layout

| Path | Content |
|---|---|
| [`src/`](src/) | the platform: one ROS 2 package per module (table above), each with its README and tests |
| [`papers/`](papers/README.md) | one folder per paper: method to code, stored results, figures, examples, reproduction |
| [`tools/`](tools/README.md) | the papers' experiment harnesses, engine measurements, vocabulary builders, the detector engine builder, the video studio |
| [`docs/`](docs/README.md) | architecture, module registry and versioning policy, deployment, roadmap |
| [`scripts/`](scripts/) | robot installer and uninstaller, health check, stack, motion, kiosk and screen launchers |
| [`deploy/`](deploy/) | what the installer puts on the robot: systemd units, screen settings, the sudo rule for the screen switch, the DDS profile, a patch to AgileX's base driver |
| [`docker/`](docker/), `docker-compose.yml` | the PC simulation's images |
| [`models/`](models/) | `manifest.json`: every model, its official source and sha256 (fetched by `make models` or the installer), and the "stop" word model |
| [`media/`](media/) | the logo and the promotional images (the demo videos are rendered locally into `media/demos/`) |
| `Makefile` | every command: `make help` |

## Roadmap

Each module's next versions and the platform milestones, from the live
camera, hardware discovery and voice onboarding to voice-commanded motion
behind a safety layer: [docs/ROADMAP.md](docs/ROADMAP.md).

## Data

The simulation and the robot's demo mode replay NYU Depth V2 raw scenes
(N. Silberman, D. Hoiem, P. Kohli, R. Fergus, *Indoor Segmentation and
Support Inference from RGBD Images*, ECCV 2012). `cognitus_sim.nyu_raw` reads
a scene straight from the dataset's zip files (locally, or remotely with HTTP
range requests so a 20 GB archive is never downloaded whole), pairs colour
and depth by time, and registers depth to the colour camera with the official
toolbox's calibration. Each scenario file names the archive its scene comes
from.

## Tests

```bash
make test        # relation engines incl. the SRM v1 and SRM v3 parity tests, tracking, memory, search, place, the brain (rules and v2), voice, motion, Console, platform
```

## Citation

If you use COGNITUS, please cite the paper behind the module you use; each paper's README gives its BibTeX entry,
and [CITATION.cff](CITATION.cff) cites the software itself.

COGNITUS is developed by Erhan Arslan and Naveed Islam, University of Greater Manchester.

## Licence

COGNITUS itself is MIT licensed, see [LICENSE](LICENSE). The models and
libraries it runs keep their own licences:

| Component | Used for | Licence |
|---|---|---|
| YOLOE-26s-seg prompt-free / Ultralytics | detection | AGPL-3.0 (Ultralytics offers an enterprise licence for closed products) |
| MobileCLIP text encoder (`mobileclip_blt.ts`) | named search: names matched to the detector's labels | Apple's machine-learning research licence terms |
| Qwen3 1.7B (via Ollama) | the language model in local mode (the PC simulation's) | Apache-2.0 |
| Google Gemini API (`google-genai`) | the language model in cloud mode (the robot's default; text only) | Apache-2.0 SDK; the Gemini API's terms of service |
| Piper and its voices, faster-whisper / Whisper | speech out and in | their own licences |
| openWakeWord runtime and feature models (melspectrogram, Google's speech embedding) | input features of the "stop" word model | Apache-2.0 |
| "stop" word model (`models/wakeword/stop.onnx`) | hearing "stop" while the robot may move or speaks | trained with openWakeWord's negative features (CC BY-NC-SA 4.0): research and demonstration use; a commercial build retrains it on commercially licensed speech |
| `webrtc-noise-gain` (WebRTC audio processing) | noise suppression and gain before speech recognition | Apache-2.0 |
| NYU Depth V2 | recorded scenes | the dataset's terms of use |
