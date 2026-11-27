#!/usr/bin/env bash
# Sources ROS and the workspace, then runs one of:
#   sim <scenario-name> [extra launch args]   replay a recorded scene (PC)
#   data <scenario-name>                      fetch and register that scene's NYU Depth V2 raw data
#   anything else                             executed as given
set -e
for setup in /opt/ros/humble/setup.bash /opt/ros/humble/install/setup.bash; do
    [ -f "$setup" ] && source "$setup" && break
done
source /workspace/install/setup.bash

case "$1" in
  sim)
    scene="$2"; shift 2
    scenario="/workspace/install/cognitus_sim/share/cognitus_sim/scenarios/${scene}.yaml"
    session="/workspace/sessions/${scene}-$(date +%Y%m%d-%H%M%S)"
    status=0
    ros2 launch cognitus_integration sim.launch.py scenario:="$scenario" session:="$session" \
         llm_url:="${LLM_URL:-http://localhost:11434}" llm_model:="${LLM_MODEL:-qwen3:1.7b}" "$@" || status=$?
    chown -R "$(stat -c '%u:%g' /workspace/sessions)" "$session" 2>/dev/null || true   # hand the log to the host user
    exit $status
    ;;
  data)
    scenario="/workspace/install/cognitus_sim/share/cognitus_sim/scenarios/$2.yaml"
    archive=$(python3 -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['source_zip'])" "$scenario")
    python3 -m cognitus_sim.nyu_raw "$archive" --scene "$2" --fps 0 --out /workspace/data/sequences_full
    chown -R "$(stat -c '%u:%g' /workspace/data)" /workspace/data/sequences_full 2>/dev/null || true
    ;;
  *)
    exec "$@"
    ;;
esac
