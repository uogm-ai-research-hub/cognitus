#!/usr/bin/env bash
# First-run check on the robot: is everything COGNITUS needs actually there?
# Prints one line per check and exits non-zero if any required check fails.
#   MODELS   model folder (default /models, the containers' mount; the native install passes its own)
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS="${MODELS:-/models}"
export ROS_LOCALHOST_ONLY=1        # the stack's ROS stays on the robot (deploy/fastdds.xml): the checks look there too
command -v ros2 >/dev/null && ros2 daemon stop >/dev/null 2>&1   # one started with another environment sees nothing
# the checks' ros2 commands start a daemon (about 80 MB): none is left behind
trap 'command -v ros2 >/dev/null && ros2 daemon stop >/dev/null 2>&1' EXIT
fail=0
ok()   { printf "  \033[32mok\033[0m    %s\n" "$1"; }
bad()  { printf "  \033[31mFAIL\033[0m  %s\n" "$1"; fail=1; }
warn() { printf "  \033[33mwarn\033[0m  %s\n" "$1"; }
rate() { timeout 8 ros2 topic hz "$1" 2>/dev/null | grep -m1 "average rate" | awk '{print $3}'; }

echo "models ($MODELS)"
for f in yolo/yoloe-26s-seg-pf.pt yolo/mobileclip_blt.ts piper/en_US-ryan-medium.onnx \
         whisper/small.en/model.bin; do
    [ -s "$MODELS/$f" ] && ok "$f" || bad "$MODELS/$f missing (scripts/download_models.sh)"
done
[ -s "$MODELS/piper/en_US-amy-medium.onnx" ] && ok "piper/en_US-amy-medium.onnx (simulated person of the replays)" \
    || warn "$MODELS/piper/en_US-amy-medium.onnx missing: recorded-scene replays need it (scripts/download_models.sh)"
for f in wakeword/stop.onnx openwakeword/melspectrogram.onnx openwakeword/embedding_model.onnx; do
    [ -s "$MODELS/$f" ] && ok "$f (the stop word)" || warn "$MODELS/$f missing: \"stop\" is heard in transcripts only"
done
[ -x "$MODELS/piper/bin/piper" ] && ok "piper/bin/piper (the voice)" \
    || bad "$MODELS/piper/bin/piper missing: the robot cannot speak (scripts/install.sh unpacks it)"
[ -d "$MODELS/yolo/name_index" ] && ok "yolo/name_index (asked names to the detector's labels)" \
    || warn "no name index: a named search loads the text encoder for every name (scripts/install.sh builds it)"
engine="$MODELS/yolo/yoloe-26s-seg-pf_fp16.engine"
[ -s "$engine" ] && ok "yolo/$(basename "$engine") (TensorRT)" \
    || warn "no TensorRT engine of the prompt-free detector: perception runs it in PyTorch (make engine on the robot)"

echo "language model"
settings="${COGNITUS_SETTINGS:-$REPO/data/cognitus}"
mode=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('mode', 'cloud'))" "$settings/llm.json" \
       2>/dev/null || echo "${LLM_MODE_DEFAULT:-cloud}")
if [ "$mode" = cloud ]; then
    [ -s "$settings/secrets/google_api_key" ] && ok "cloud mode: a Google API key is kept (not shown)" \
        || bad "cloud mode without a Google API key: enter it in the Console's settings"
    "${PY:-python3}" -c "import google.genai" 2>/dev/null && ok "google-genai importable" \
        || bad "google-genai missing (requirements-robot.txt)"
else
    url="${LLM_URL:-http://localhost:11434}"
    if tags=$(curl -fsS "$url/api/tags" 2>/dev/null); then
        echo "$tags" | grep -q "\"${LLM_MODEL:-qwen3:1.7b}\"" && ok "local mode: ${LLM_MODEL:-qwen3:1.7b} served at $url" \
            || bad "${LLM_MODEL:-qwen3:1.7b} not pulled (ollama pull ${LLM_MODEL:-qwen3:1.7b})"
    else
        bad "local mode, no Ollama server at $url"
    fi
fi
if [ "$mode" = local ] && command -v systemctl >/dev/null && systemctl cat ollama >/dev/null 2>&1; then
    env="$(systemctl show ollama -p Environment --value 2>/dev/null)"
    if [ "$(systemctl show ollama -p OOMScoreAdjust --value 2>/dev/null)" != 500 ]; then
        warn "ollama runs without the COGNITUS drop-in (scripts/install.sh installs it)"
    elif [[ "$env" != *OLLAMA_KV_CACHE_TYPE=q8_0* || "$env" != *OLLAMA_FLASH_ATTENTION=1* ]]; then
        warn "ollama runs an older COGNITUS drop-in, without flash attention and the 8-bit cache (scripts/install.sh)"
    else
        ok "ollama: first out-of-memory victim, one model and one request at a time, flash attention, 8-bit cache"
    fi
fi

echo "memory"
swap_mb=$(( $(awk '/^SwapTotal:/ {print $2}' /proc/meminfo) / 1024 ))
if [ "$swap_mb" -gt 0 ]; then
    ok "swap ${swap_mb} MB ($(swapon --noheadings --show=NAME 2>/dev/null | xargs echo))"
else
    warn "no swap or zram: a memory peak goes straight to the out-of-memory killer"
fi
ok "available memory $(( $(awk '/^MemAvailable:/ {print $2}' /proc/meminfo) / 1024 )) MB"

echo "camera (runs only while it is the input; state on /cognitus/camera/state)"
topics=$(timeout 15 ros2 topic list --no-daemon --spin-time 5 2>/dev/null)   # discovery takes a few seconds
# the latched state of the camera supervisor (first message only)
camera=$(timeout 10 ros2 topic echo --qos-durability transient_local --qos-reliability reliable \
    /cognitus/camera/state std_msgs/msg/String 2>/dev/null | awk '/^data:/ {sub(/^data: /, ""); print; exit}')
state=$(echo "$camera" | sed -n 's/.*"state": *"\([a-z]*\)".*/\1/p')
case "$state" in
    on) ok "live camera on" ;;
    off|starting) ok "live camera $state (it starts when the Console switches to the live camera)" ;;
    failed|unavailable) bad "live camera $state: $camera" ;;
    *) warn "no camera state (is the stack running? systemctl --user status cognitus-stack)" ;;
esac
if [ "$state" = on ]; then
    for t in /camera/color/image_raw /camera/depth/image_raw /camera/color/camera_info; do
        echo "$topics" | grep -qx "$t" && ok "$t" || bad "$t not published"
    done
    # first message only; --no-arr leaves the pixel data out
    enc=$(timeout 10 ros2 topic echo --no-arr /camera/depth/image_raw sensor_msgs/msg/Image 2>/dev/null \
          | awk '/^encoding:/ {print $2; exit}')
    case "$enc" in
        16UC1) ok "depth encoding 16UC1 (millimetres)" ;;
        32FC1) ok "depth encoding 32FC1 (metres)" ;;
        *)     warn "depth encoding '$enc' (expected 16UC1 or 32FC1)" ;;
    esac
    # the registered colour and depth streams leave the registration node at the same rate; depth arriving markedly
    # slower here means frames are lost on the way (the shared-memory transport of deploy/fastdds.xml prevents it)
    color_hz=$(rate /camera/color/image_raw); depth_hz=$(rate /camera/depth/image_raw)
    if [ -n "$color_hz" ] && [ -n "$depth_hz" ]; then
        if awk -v c="$color_hz" -v d="$depth_hz" 'BEGIN { exit !(d >= 0.8 * c) }'; then
            ok "colour ${color_hz} Hz, depth ${depth_hz} Hz"
        else
            bad "colour ${color_hz} Hz but depth ${depth_hz} Hz: depth frames are lost between processes"
        fi
    else
        warn "could not measure the camera frame rates"
    fi
fi

echo "transport of camera frames between processes"
[ -s "$REPO/deploy/fastdds.xml" ] && ok "Fast DDS profile deploy/fastdds.xml (exported by scripts/run_stack.sh)" \
    || bad "deploy/fastdds.xml missing: camera frames fall back to fragmented UDP"
for k in rmem_max wmem_max; do
    v=$(cat /proc/sys/net/core/$k 2>/dev/null || echo 0)
    [ "$v" -ge 4194304 ] && ok "net.core.$k = $v" \
        || bad "net.core.$k = $v, below 4194304: frames will be dropped (on the host: sudo sysctl -w net.core.$k=4194304)"
done

echo "perception"
if echo "$topics" | grep -qx /cognitus/scene_graph; then
    graph_hz=$(rate /cognitus/scene_graph)
    timeout 10 ros2 topic echo --no-arr /cognitus/scene_graph cognitus_msgs/msg/SceneGraph 2>/dev/null | grep -q -m1 . \
        && ok "scene graphs are being published${graph_hz:+ ($graph_hz Hz)}" \
        || { input=$(timeout 12 ros2 topic echo --once --qos-durability transient_local --qos-reliability reliable \
                     /cognitus/input/active std_msgs/msg/String 2>/dev/null | grep -o '"input": *"[a-z]*"' | grep -o '[a-z]*"$' | tr -d '"')
             [ "$input" = dataset ] \
                 && warn "no scene graph: no recorded scene is playing (play one from the Console to check perception)" \
                 || bad "/cognitus/scene_graph exists but nothing arrives"; }
else
    bad "/cognitus/scene_graph not published (is perception running? systemctl --user status cognitus-stack)"
fi

echo "services (a service that keeps restarting has a fault to look at: journalctl --user-unit <name>)"
for unit in cognitus-stack cognitus-console; do
    if systemctl --user cat "$unit" >/dev/null 2>&1; then
        state=$(systemctl --user is-active "$unit" 2>/dev/null)
        restarts=$(systemctl --user show "$unit" -p NRestarts --value 2>/dev/null)
        if [ "$state" != active ]; then
            bad "$unit is $state"
        elif [ "${restarts:-0}" -gt 0 ]; then
            warn "$unit restarted $restarts time(s) since it was started"
        else
            ok "$unit running, no restarts"
        fi
        # a node its launch starts again after it died never restarts the unit: its deaths are in the unit's log
        died=$(journalctl --user-unit "$unit" --since "-1 hour" --no-pager -o cat 2>/dev/null \
               | grep -o "\[[A-Za-z0-9_]*-[0-9]*\]: process has died" | sed 's/-[0-9]*\]: .*//; s/^\[//' \
               | sort | uniq -c | sort -rn | awk '{printf "%s%s x%s", sep, $2, $1; sep=", "}')
        [ -z "$died" ] || warn "$unit: nodes died and were started again in the last hour: $died"
    fi
done
if systemctl cat cognitus-kiosk >/dev/null 2>&1; then
    [ "$(systemctl is-active cognitus-kiosk 2>/dev/null)" = active ] && ok "cognitus-kiosk (the robot screen) running" \
        || bad "cognitus-kiosk is $(systemctl is-active cognitus-kiosk 2>/dev/null): the robot screen is blank"
fi

echo "audio"
aplay -l 2>/dev/null | grep -q card && ok "playback device present" || bad "no playback device (/dev/snd mounted?)"
arecord -l 2>/dev/null | grep -q card && ok "capture device present" || warn "no microphone; questions can still be typed: ros2 topic pub --once /cognitus/question std_msgs/String \"data: 'what do you see?'\""
if command -v pactl >/dev/null; then
    pactl list short sources 2>/dev/null | grep -q kogi_mic_ec && ok "echo canceller loaded (kogi_mic_ec)" \
        || warn "no echo canceller: the robot is deaf while it speaks (scripts/run_stack.sh loads it at start)"
fi
"${PY:-python3}" -c "import ctranslate2, sys; sys.exit(0 if ctranslate2.get_cuda_device_count() > 0 else 1)" 2>/dev/null \
    && ok "speech recognition on the GPU (CTranslate2 with CUDA)" \
    || warn "speech recognition runs on the CPU (CTranslate2 without CUDA): about 3 times slower"

exit $fail
