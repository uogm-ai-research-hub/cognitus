# Deploying COGNITUS

COGNITUS runs natively on the AgileX LIMO Pro and in a Docker simulation on
any x86 PC. This guide covers both: the robot first, the PC simulation at the
end.

## On the LIMO Pro

The LIMO Pro carries a Jetson Orin Nano 8 GB, running NVIDIA JetPack 6.2.1
(L4T R36.4.4, Ubuntu 22.04, Python 3.10) with ROS 2 Humble. COGNITUS installs
natively, without containers, with one command:

```bash
git clone https://github.com/uogm-ai-research-hub/cognitus.git ~/projects/cognitus
cd ~/projects/cognitus && ./scripts/install.sh
```

The same command installs COGNITUS on any robot computer with the same
operating system (an NVIDIA Jetson on JetPack 6 / L4T R36, Ubuntu 22.04,
aarch64, with `nvidia-jetpack` installed). When the installer finishes, the
stack runs, the robot's screen shows the COGNITUS Console in a kiosk, and both
start again by themselves at every boot. The desktop is installed but opens
only on demand: the Desktop button of the Console's System view switches to
it, and its COGNITUS Console launcher switches back.

| Part | Runs on | Provided by |
|---|---|---|
| Perception: prompt-free YOLOE detector, SRM v4 relations, tracking, place estimate, named search | GPU (TensorRT FP16) and CPU | the venv and the ROS 2 workspace |
| Brain: the conversation (Brain v2), narration, grounded answers, episodic memory, per-turn traces | CPU | the ROS 2 workspace |
| Voice: faster-whisper recognition, the "stop" word model, noise suppression, Piper speech | recognition on the GPU (float16); the rest on the CPU | the venv (CTranslate2 built with CUDA in `vendor_ws/`) and the Piper binary |
| Language model: Google Gemini (cloud mode, the default) or qwen3:1.7b (local mode) | Google's servers (text only, never a camera image); or the GPU | `google-genai` in the venv; or Ollama |
| COGNITUS Console: the robot screen and the LAN view | CPU; on the screen `cog` (WPE WebKit) drawing on the display | the ROS 2 workspace and Ubuntu's `cog` |

> **Safety.** The services the installer sets up start perception, brain,
> voice and the Console only: no base driver, no navigation and nothing that
> reaches the wheels. The installer also installs the motion stack (Nav2,
> RTAB-Map, the reference robot's base and lidar drivers) as the user
> unit `cognitus-motion.service`, never started at boot: it runs only when
> started (`scripts/motion.sh start`, stopped with `scripts/motion.sh
> stop`), with its governor off unless `--enabled`. Running, every velocity
> passes Nav2's Collision Monitor and the motion governor (activation, stop
> latch, sensor watchdogs, speed caps), nothing moves before a person
> presses Activate on the robot's screen, and "Kogi, stop" or the on-screen
> STOP stop it
> ([MODULES.md, module 6](MODULES.md#6-motion-and-navigation)).

### 1. What the installer does

`scripts/install.sh` (also `make install`) runs as the robot's user and asks
for the sudo password only when a system change is needed. Each step checks
first and skips what is already in place:

| Step | What it ensures |
|---|---|
| Preflight | aarch64, L4T R36 (JetPack 6), Ubuntu 22.04, Python 3.10, `nvidia-jetpack` (CUDA, cuDNN, TensorRT), free disk space (about 10 GB for a first install); it refuses to run while motion runs (`scripts/motion.sh stop` first) |
| System packages | `git`, `curl`, `python3-pip`, `python3-venv`, `libportaudio2` (audio), `libopenblas-dev` (PyTorch), `cog` (the kiosk browser), the camera driver's build libraries |
| NVIDIA cuSPARSELt | 0.6.2.3 from NVIDIA's redistributable (sha256 verified) in `/opt/nvidia/`: NVIDIA's PyTorch for JetPack 6 links against it |
| ROS 2 Humble | `ros-humble-ros-base` and colcon from the official ROS 2 apt source, when `/opt/ros/humble` is missing |
| Network buffers | 4 MB socket buffers for camera frames over DDS (`/etc/sysctl.d/60-cognitus.conf`); the stack runs with the Fast DDS profile `deploy/fastdds.xml` (camera pairs through a 32 MB shared-memory segment; UDP only on 127.0.0.1) and `ROS_LOCALHOST_ONLY=1`, so ROS stays on the robot and no machine on the network reaches its topics |
| Python environment | `venv/` created with `--system-site-packages`; pip 24.2; NVIDIA's PyTorch 2.5 for JetPack 6, torchvision 0.20 built for the GPU, NumPy 1.24 (the C API that PyTorch needs); `requirements-robot.txt` installed under `constraints-robot.txt` (Ultralytics, its thop and CLIP tokenizer, and openWakeWord with `--no-deps`); JetPack's TensorRT and OpenCV come from the system |
| Speech recognition on the GPU | CTranslate2 (the engine under faster-whisper) at its pinned tag, built with CUDA and cuDNN for this GPU in `vendor_ws/ctranslate2` (about 30 minutes, once), its Python package put in the venv in place of PyPI's CPU-only one |
| Models | every file of `models/manifest.json` (group `core`), from its official source, verified by sha256 |
| TensorRT engine | the prompt-free detector's FP16 engine, built on the robot (`tools/detector/build_detector_engine.py`) once per GPU, L4T release, TensorRT version and weights; a stamp next to it records them, so it is never built again for nothing |
| Name index | the embeddings of the detector's labels and the reference names with YOLOE's MobileCLIP text encoder (`models/yolo/name_index/`), built once per weights and encoder, so perception starts without loading the encoder |
| Language model | Ollama from its official install script (JetPack 6 build, system service `ollama`) and `qwen3:1.7b` for local mode (the cloud is the default); a drop-in (`/etc/systemd/system/ollama.service.d/cognitus.conf`) makes the model's runner the first process stopped when memory runs out, allows one loaded model and one request at a time, and turns on flash attention with an 8-bit key/value cache; the brain asks for a 2k context window with thinking off; in cloud mode the local model is never loaded |
| Camera driver | ORBBEC's official ROS 2 wrapper (`OrbbecSDK_ROS2`, tag `v1.5.15`, OrbbecSDK v1 for the Dabai DC1) built in `vendor_ws/`, its ROS 2 dependencies, and ORBBEC's udev rules |
| Motion stack | Nav2, RTAB-Map, robot_localization and the sensing packages from the ROS apt source; the LIMO base driver (patched) and the YDLidar driver at pinned commits, built in `vendor_ws/`; the user in `dialout` for the serial ports. Installed, never started by the installer |
| ROS 2 workspace | `colcon build` of `cognitus_integration`, `cognitus_motion` and `cognitus_console` with their dependencies; the last tested build is kept until the new one passes its tests, and a failed or interrupted build puts it back |
| Unit tests | `make test` on the new build, once per change of the sources, the trial tools, the Makefile, the models or the Python packages; a failing test takes the new build out, puts the last tested one back and stops the install before any service restarts |
| Demo data | with `--with-demo-data`, the recorded NYU Depth V2 raw scenes of the scenarios (see Options) |
| Autostart | systemd user units `cognitus-stack` and `cognitus-console` (enabled, lingering, so they start at boot without a login) and `cognitus-motion` (installed, never enabled); every node of the stack is restarted 10 s after it stops (a crash or an out-of-memory kill), and after a boot the stack waits up to a minute for network time |
| Robot screen | the system unit `cognitus-kiosk` (enabled at boot in place of the desktop): `cog` shows `http://localhost:8080/?layout=robot` fullscreen on the display, with touch; the desktop (`gdm`) starts only on demand, through `scripts/screen.sh` (allowed without a password by `/etc/sudoers.d/cognitus-screen`), and logs in automatically; a system dconf policy keeps the screen from blanking, dimming or locking, and the kiosk turns the screen off after five minutes with the robot asleep (a touch or an activation turns it on) |
| Lean system | background services a robot does not use stay off (Bluetooth, CSI-camera daemon, modem, printing, firmware updater, crash reporting, GPU switching, power profiles), automatic package activity and sleep are masked, the desktop's calendar, mail and indexing helpers stay off, and the serial consoles ask for a password |

A rerun completes or updates what is missing: model files whose sha256
matches and an engine that matches its platform are never fetched or built
again, the Python packages are reinstalled only when the requirement files
change, and the workspace is rebuilt only when the sources change. After
`git pull`, run `./scripts/install.sh` again. Its summary lists what it did;
the full output goes to `install.log`. However an install ends (a failure,
an interruption), the robot is left on its last tested build, and the services
the install stopped (the engine build needs their memory) start again.

| Option | Effect |
|---|---|
| `--dry-run` | check everything and print the plan without changing anything (on a machine that is not a JetPack 6 target, the only mode) |
| `--no-autostart` | leave out the services, the kiosk, the screen settings and the lean-system step |
| `--rebuild-engine` | build the detector's TensorRT engine again although it matches its platform (`make engine`); the old engine serves until the new one replaces it |
| `--with-demo-data` | also fetch the recorded NYU Depth V2 raw scenes of `src/cognitus_sim/scenarios/` from the official NYU server (HTTP range requests; the archives are never downloaded whole) |
| `LLM_MODEL=...` | another Ollama model for the brain |

`scripts/uninstall.sh` (`make uninstall`) stops and removes the services and
the kiosk (the desktop starts at boot again), the screen switch and settings,
linger and the network-buffer setting; `--venv`, `--models` and `--purge` also
remove the Python environment, the downloaded models (what git tracks in
`models/` stays: the manifest and the "stop" model) and the workspace builds.
System packages, ROS 2, cuSPARSELt and Ollama stay installed, and background
services the lean-system step turned off stay off (`systemctl` turns them on).

### 2. Folder layout

Everything COGNITUS creates lives inside the repository and is ignored by
git:

```
~/projects/cognitus/          the repository
├── venv/                     Python environment
├── vendor_ws/                drivers and libraries built by the installer: camera, base and lidar drivers, CTranslate2 with CUDA
├── models/                   model files (models/manifest.json; the "stop" word's model in models/wakeword/, tracked in git)
├── ultralytics_cfg/          Ultralytics settings (YOLO_CONFIG_DIR)
├── data/                     episodic memory, object maps, the language model's mode and key, Brain v2's traces, recorded scenes, the kiosk's browser profile
├── sessions/                 session logs of every run
├── install/, build/, log/    ROS 2 workspace (colcon)
└── install.log               installer output
```

COGNITUS processes set `YOLO_CONFIG_DIR=<repository>/ultralytics_cfg` and
`YOLO_AUTOINSTALL=False`, so Ultralytics neither rewrites the user's global
settings file nor installs packages on its own. ROS 2 nodes run on the
system interpreter and reach the venv's packages through `PYTHONPATH`;
`scripts/run_stack.sh` sets this environment for the services, and every
`make` target sets it as well (on the robot, pass `PY=venv/bin/python`).

#### Model folder

```
models/
├── manifest.json                         every model file: official URL, sha256, size, destination
├── wakeword/stop.onnx                    the "stop" word's classifier (in git)
├── openwakeword/                         openWakeWord's melspectrogram and speech-embedding models (the stop word's input)
├── yolo/
│   ├── yoloe-26s-seg-pf.pt               continuous perception: prompt-free, 4,585 names
│   ├── yoloe-26s-seg-pf_fp16.engine      its TensorRT engine
│   ├── mobileclip_blt.ts                 YOLOE's text encoder: asked names matched to the detector's labels
│   └── name_index/                       its cached embeddings of the labels and reference names (installer)
├── piper/bin/                            Piper speech synthesis (official release 2023.11.14-2)
├── piper/en_US-ryan-medium.onnx (+ .json)        robot voice
├── piper/en_US-amy-medium.onnx (+ .json)         simulated person in replays
└── whisper/small.en/                     speech recognition (CTranslate2; float16 on the GPU)
```

`scripts/download_models.sh` reads the manifest: `--group core` is what the
robot needs (every relation engine, the srm-v1 and srm-v2 baselines included,
runs on the same detector), and `--dry-run` reports what is present. Named search
needs no second model: the names a person uses are matched to the prompt-free
detector's labels with YOLOE's MobileCLIP text encoder. `make engine` rebuilds
the detector's engine on the robot through the installer, which records the
platform and weights it was built for (a later install keeps it).

Speech comes from the official Piper binary, so speech synthesis needs no
Python package.

### 3. Services

| Service | Runs | Logs |
|---|---|---|
| `cognitus-stack` (systemd user unit) | `scripts/run_stack.sh`: the sound devices and the echo canceller (see Sound), then `limo_pro.launch.py` with perception, brain and voice | `journalctl --user-unit cognitus-stack -f` |
| `cognitus-console` (systemd user unit) | `scripts/run_stack.sh console`: the Console server on the live stack, port 8080 | `journalctl --user-unit cognitus-console -f` |
| `cognitus-motion` (systemd user unit, never at boot) | `scripts/run_stack.sh motion`: the motion stack, started and stopped with `scripts/motion.sh` | `journalctl --user-unit cognitus-motion -f` |
| `ollama` (system service) | the local language model server (local mode) | `journalctl -u ollama -f` |
| `cognitus-kiosk` (system unit) | `scripts/kiosk.sh`: `cog` on the robot screen; `scripts/screen.sh desktop` / `console` switches to the desktop and back | `journalctl -u cognitus-kiosk -f` |

```bash
systemctl --user restart cognitus-stack       # after changing a setting
systemctl --user stop cognitus-stack cognitus-console
```

The Console is also reachable from any browser on the same network at
`http://<robot address>:8080/`.

### 4. Camera

The ORBBEC Dabai driver (built by the installer in `vendor_ws/`) runs only
while the live camera is perception's input: the camera supervisor starts it
with the depth registration (`camera_dabai.launch.py`) when the Console
switches to the live camera, and stops both when recorded scenes are chosen,
so their memory stays free for the rest of the stack. Its state is on
`/cognitus/camera/state` (`off`, `starting`, `on`, `failed` with the reason,
or `unavailable` when no driver or depth camera is found). COGNITUS reads:

| Topic | Content |
|---|---|
| `/camera/color/image_raw` | colour image (bgr8 or rgb8) |
| `/camera/depth/image_raw` | depth registered to colour, 16UC1 millimetres or 32FC1 metres |
| `/camera/color/camera_info` | colour intrinsics |

On the LIMO Pro the colour image comes from a separate UVC device, and the
Dabai's hardware registration (`depth_registration:=true`) has no effect, so
depth is registered to colour in software from the camera's factory
calibration (`depth_registration` of `cognitus_perception`, started with the
driver by `camera_dabai.launch.py`), one pair whenever perception is ready for
the next, at most at `perception_rate`. The camera sits about 0.2 m above the
floor; the `limo_dabai` sensor profile trusts depth from 0.3 to 3 m.

Other topic names are passed at start-up, for example
`./scripts/run_stack.sh color_topic:=/my/color`; a camera the host starts
itself is used with `camera_launch:=''`.

### 5. Sound

`scripts/run_stack.sh` pins the voice nodes' devices through PulseAudio
(`PULSE_SINK` / `PULSE_SOURCE`): the robot speaks through the output its
profile says people hear (`speaker:` in `cognitus_motion/config/robots/<robot>/
profile.yaml`; without one, a USB sound device; on the LIMO Pro the screen's HDMI speakers, for which the stack
waits up to a minute at boot while the display brings them up), the same one
the hardware report names as its speaker, and listens on the first USB
microphone. `COGNITUS_AUDIO_SINK` / `COGNITUS_AUDIO_SOURCE` choose other
devices. Between the two it loads PulseAudio's WebRTC echo canceller
(`module-echo-cancel`, devices `kogi_speaker_ec` and `kogi_mic_ec`) and sets
`COGNITUS_ECHO_CANCELLED=1`: the robot listens while it speaks, and the wake
phrase or "stop" over its voice cuts its sentence. Without both devices, or
when the module does not load, the robot does not listen while it speaks; if
the canceller goes while the stack runs (its module unloads with the sound
server or with either device), the voice nodes fall back to the devices it
wrapped. Every utterance passes WebRTC noise suppression and gain before
recognition, and while the robot may move, or speaks with its voice
cancelled, the "stop" model listens to the microphone stream as well. The
stack's log names the speaker, the microphone and whether the echo is
cancelled (`audio: ...`).

### 6. Pre-flight check

```bash
make robot-doctor PY=venv/bin/python
```

It checks the model files (the detector and its engine, the name index, the
Piper binary, speech recognition, the "stop" word's models), the language
model as its mode needs (the cloud's key, or Ollama and its service
settings), swap and available memory, the camera's state (and, while the
camera is on, its three topics, the depth encoding and whether depth arrives
as fast as colour), the frame transport (DDS profile, network buffers), that
perception is publishing scene graphs and at what rate, the services and the
kiosk, and the audio devices with the echo canceller and speech recognition
on the GPU, and names the fix for anything missing.

### 7. Run

Recorded scenes, the main demo mode: NYU Depth V2 raw scenes replayed on the
robot through the complete chain, with a simulated person asking the
scenario's questions. The scenes are fetched once from the official NYU
server (read remotely with HTTP range requests; the archives are never
downloaded whole): `./scripts/install.sh --with-demo-data` fetches the scene
of every scenario, or one by hand:

```bash
PYTHONPATH=src/cognitus_sim venv/bin/python -m cognitus_sim.nyu_raw office_kitchens.zip \
    --scene office_kitchen_0002 --fps 0 --out data/sequences_full
make replay PY=venv/bin/python SCENE=office_kitchen_0002    # session written to sessions/
```

The archive of every scene is named in its scenario file
(`src/cognitus_sim/scenarios/<scene>.yaml`, key `source_zip`). Sessions are
turned into videos with `make studio SCENE=<scene>`.

Live camera: the `cognitus-stack` service runs perception, brain and voice
from boot; the Console's source selector switches perception to the camera
(registered as described under Camera above). To run the stack by hand
instead, stop the service and start it in a shell:

```bash
systemctl --user stop cognitus-stack
./scripts/run_stack.sh                               # limo_pro.launch.py with models_dir and data_dir in the repository
./scripts/run_stack.sh relation_engine:=srm-v2       # any launch argument
make robot-launch PY=venv/bin/python ARGS="relation_engine:=srm-v2"   # the same through make
```

Ask a question by voice, or from another shell on the robot (ROS stays on
the robot: its command line sees the stack with `ROS_LOCALHOST_ONLY=1`):

```bash
export ROS_LOCALHOST_ONLY=1
ros2 topic pub --once /cognitus/question std_msgs/String "data: 'what is on the table?'"
```

### Settings worth knowing

| Setting | Where | Default |
|---|---|---|
| Relation engine (spatial perception version) | `relation_engine:=` launch argument | `srm-v4` (`srm-v3`, `srm-v2`, `srm-v1` as baselines) |
| Continuous-perception detector | `detector:=` launch argument | `<models_dir>/yolo/yoloe-26s-seg-pf.pt` (its `_fp16.engine` when present) |
| Model and data folders | `models_dir:=`, `data_dir:=`; `MODELS=`, `DATA=` for `make` | `./models`, `./data` |
| Episodic memory | `episodic_db:=` | `<data_dir>/cognitus/episodes.sqlite` |
| Object maps of the places | `object_db:=` | `<data_dir>/cognitus/objects.sqlite` (an object found gone is deleted after 30 days) |
| Trusted depth range | the camera's sensor profile: chosen by hardware discovery, or `camera.spatial_profile` in `perception.yaml` / `data/platform_override.yaml` | `limo_dabai`: 0.3–3 m |
| Colour/depth pairing window | `sync_slop_s` in `perception.yaml` | 40 ms |
| Language model | the mode and the cloud's key in the Console's settings (System view, from a browser on the LAN), kept in `<data_dir>/cognitus/llm.json` and `<data_dir>/cognitus/secrets/google_api_key` (0600); `llm_model:=`, `llm_url:=` for local | cloud: `gemini-2.5-flash-lite`, then `gemini-3.1-flash-lite`; local: `qwen3:1.7b` at `http://localhost:11434` |
| Conversation | `brain` in `brain.yaml` | `v2` (the language model with the robot's tools); `rules` for the rule-based conversation |
| Brain v2's traces | `<data_dir>/cognitus/traces/` | one JSON line per turn, one file per day, kept 14 days |
| Speaker / microphone | `COGNITUS_AUDIO_SINK` / `COGNITUS_AUDIO_SOURCE` for `scripts/run_stack.sh`; `output_device` / `input_device` in `voice.yaml` | the screen's speakers (HDMI) and the first USB microphone, through the echo canceller |
| Echo canceller | loaded by `scripts/run_stack.sh` when both devices are there | on (`kogi_speaker_ec`, `kogi_mic_ec`) |
| Speech recognition | `model`, `device`, `compute_type` in `voice.yaml` | `small.en`, on the GPU in float16 |
| Speech detection | the speech-band level against the tracked noise floor: `vad_margin_db`, `vad_min_level`, `vad_silence_s` in `voice.yaml` | 6 dB above the noise floor, never below 0.002 RMS; 0.8 s of quiet ends an utterance |
| Noise suppression and gain | `noise_suppression` (1-4, 0 off) and `auto_gain_dbfs` (0 off) in `voice.yaml` | 2; 6 dB below full scale |
| "Stop" word model | `stop_model`, `stop_features`, `stop_threshold` in `voice.yaml` | `<models_dir>/wakeword` (its `stop.onnx`), `<models_dir>/openwakeword`, 0.5 |
| Wake phrase and conversation window | "Hey Kogi"; `conversation_window_s` in `brain.yaml` | 20 s |
| Robot voice | `voice_model`, `effect` (`none`, `subtle`, `classic`) in `voice.yaml` | `en_US-ryan-medium`, `subtle` |
| Ultralytics settings folder | `YOLO_CONFIG_DIR` | `./ultralytics_cfg` |

Perception logs its frame rate every 10 s; `0.0 Hz: waiting for ...` names
what it is missing (camera info, or a colour/depth pair within the pairing
window).

## Simulation on a PC (Docker, CPU only)

The full ROS 2 stack (ROS 2 Humble, CPU PyTorch) replays recorded NYU Depth V2
raw scenes on any x86 machine with Docker:

```bash
make models                          # model files into ./models; pulls the LLM into the Ollama container
make build                           # the x86 image
make data SCENE=office_kitchen_0002  # fetch and register that scene
make sim SCENE=office_kitchen_0002   # replay it through the full ROS 2 stack; session in sessions/
make studio SCENE=office_kitchen_0002
make ask Q="what is on the table?"   # while a simulation runs
```

`make sim` replays the scene at the scenario's playback rate, lets a
simulated person ask the scenario's questions and writes a session; the
simulation uses all the depth the dataset provides (`nyu_kinect` profile).

The same chain runs without ROS from a Python virtual environment in `.venv`
(the default `PY`) with the packages of `docker/requirements.txt`, using the
Ollama container started by `make models`:

```bash
make replay SCENE=office_kitchen_0002
make test
```
