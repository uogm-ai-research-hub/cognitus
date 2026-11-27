# COGNITUS: common commands.  Run `make` for the list.
#
# Laptop: Docker image (ROS 2 Humble) for the simulation, .venv for the ROS-free replay and the tests.
# LIMO Pro: `make install` (scripts/install.sh) sets up everything natively; commands there use the repository's venv
# (PY=venv/bin/python, docs/DEPLOYMENT.md)

SCENE ?= office_kitchen_0002
COMPOSE := docker compose
PY ?= .venv/bin/python
MODELS ?= $(CURDIR)/models
DATA ?= $(CURDIR)/data
ROS_SETUP ?= /opt/ros/humble/setup.sh
export YOLO_CONFIG_DIR ?= $(CURDIR)/ultralytics_cfg

SRC_PATH := src/cognitus_spatial:src/cognitus_cognition:src/cognitus_voice:src/cognitus_sim:src/cognitus_perception:src/cognitus_console:src/cognitus_platform:src/cognitus_motion
# ROS 2 nodes run on the system interpreter; the venv's packages reach them through PYTHONPATH
ROS_ENV = . $(ROS_SETUP) && . install/setup.sh && \
	export PYTHONPATH="$$($(PY) -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')$${PYTHONPATH:+:$$PYTHONPATH}"

.PHONY: help models build data sim replay studio ask test clean-sessions \
	install uninstall engine robot-launch robot-doctor

# ultralytics keeps its settings in YOLO_CONFIG_DIR only when that folder exists (otherwise it falls back to /tmp)
replay test engine robot-launch: | $(YOLO_CONFIG_DIR)
$(YOLO_CONFIG_DIR):
	mkdir -p $@

help: ## Show this list
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-16s %s\n", $$1, $$2}'

models: ## Download detector, voice and speech-recognition weights; pull the LLM
	./scripts/download_models.sh
	$(COMPOSE) --profile sim up -d ollama
	$(COMPOSE) exec ollama ollama pull $${LLM_MODEL:-qwen3:1.7b}

build: ## Build the x86 CPU image
	$(COMPOSE) --profile sim build cognitus

data: ## Fetch and register the NYU Depth V2 raw scene of SCENE (range requests, no full download)
	$(COMPOSE) --profile sim run --rm --no-deps cognitus data $(SCENE)

sim: ## Replay a recorded scene through the full ROS 2 stack (SCENE=...)
	$(COMPOSE) --profile sim up -d ollama
	$(COMPOSE) --profile sim run --rm cognitus sim $(SCENE)

replay: ## Same chain without ROS, in the venv PY (fast iteration)
	PYTHONPATH=$(SRC_PATH)$${PYTHONPATH:+:$$PYTHONPATH} $(PY) -m cognitus_sim.replay src/cognitus_sim/scenarios/$(SCENE).yaml

studio: ## Render the session of SCENE into media/demos/ (the robot's data/sessions/SCENE, else the newest sessions/SCENE-*)
	PYTHONPATH=$(SRC_PATH)$${PYTHONPATH:+:$$PYTHONPATH} $(PY) tools/studio/render.py \
	  $$(if [ -d data/sessions/$(SCENE) ]; then echo data/sessions/$(SCENE); else ls -td sessions/$(SCENE)-* | head -1; fi) \
	  --out media/demos/$(SCENE).mp4

install: ## LIMO Pro: install or update everything with one command (scripts/install.sh; ARGS="--dry-run" etc.)
	./scripts/install.sh $(ARGS)

uninstall: ## LIMO Pro: remove autostart, linger and settings (ARGS="--venv --models" or "--purge" for more)
	./scripts/uninstall.sh $(ARGS)

engine: ## Rebuild the detector's TensorRT FP16 engine on the robot, through the installer (which records what it is built for)
	./scripts/install.sh --rebuild-engine

robot-launch: ## LIMO Pro, native: the stack by hand, as its service runs it (no motion); extra ARGS="k:=v"
	./scripts/run_stack.sh $(ARGS)

robot-doctor: ## LIMO Pro, native: check models, camera, perception and audio
	$(ROS_ENV) && MODELS=$(MODELS) PY=$(PY) ./scripts/doctor.sh

ask: ## Ask the running robot or simulation a question: make ask Q="what is on the table?"
	$(COMPOSE) --profile sim run --rm --no-deps cognitus bash -lc \
	  "ros2 topic pub --once /cognitus/question std_msgs/String \"data: '$(Q)'\""

# -p no:anyio: anyio (under google-genai) registers a pytest plugin that needs pytest 7, newer than Humble's 6.2.
# TOOL_TESTS: the measurement tools' own tests (the papers' harnesses, dataset readers and figure renderer).
TOOL_TESTS := tools/srm_v4 tools/answerability tools/track_naming tools/scenes tools/figures
test: ## Unit tests of the ROS-independent parts (spatial core, brain, voice, sim, perception, console, platform) and of the measurement tools
	PYTHONPATH=$(SRC_PATH)$${PYTHONPATH:+:$$PYTHONPATH} $(PY) -m pytest -q -p no:anyio src/cognitus_spatial/test src/cognitus_cognition/test src/cognitus_voice/test \
	  src/cognitus_sim/test src/cognitus_perception/test src/cognitus_console/test src/cognitus_platform/test \
	  src/cognitus_motion/test $(TOOL_TESTS)

clean-sessions: ## Delete recorded sessions
	rm -rf sessions/*

.DEFAULT_GOAL := help
