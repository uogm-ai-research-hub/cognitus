#!/usr/bin/env bash
# Start COGNITUS on the robot with the environment of the native install (used by the systemd user units that
# scripts/install.sh sets up, and by hand):
#
#   scripts/run_stack.sh [stack] [launch arguments]   perception, brain and voice (limo_pro.launch.py); no motion
#   scripts/run_stack.sh console                      COGNITUS Console server on the live stack, port 8080
#   scripts/run_stack.sh motion [enabled:=true ...]   stage 3 (motion.launch.py): run by the cognitus-motion user
#                                                     unit, which scripts/motion.sh starts and stops (never at boot)
#
# Environment: ROS 2 Humble, the ORBBEC camera driver (vendor_ws/, built by scripts/install.sh) and the workspace in
# install/, the venv's packages first on PYTHONPATH (ROS 2 nodes run on the system interpreter), Ultralytics confined
# to the repository (YOLO_CONFIG_DIR, no automatic pip installs).
# Only ``motion`` starts the base driver, and it remaps the driver's cmd_vel to the motion governor's output, which
# stays zero unless enabled:=true is given.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROS_SETUP="${ROS_SETUP:-/opt/ros/humble/setup.bash}"
VENDOR_SETUP="${VENDOR_SETUP:-$REPO/vendor_ws/install/setup.bash}"   # the ORBBEC camera driver
LLM_MODEL="${LLM_MODEL:-qwen3:1.7b}"

export COGNITUS_ROOT="$REPO"
export YOLO_CONFIG_DIR="$REPO/ultralytics_cfg"
export YOLO_AUTOINSTALL=False
# camera pairs (1.5 MB) travel between processes: a 32 MB shared-memory segment instead of Fast DDS's default, which
# drops them to fragmented UDP (deploy/fastdds.xml)
export FASTRTPS_DEFAULT_PROFILES_FILE="$REPO/deploy/fastdds.xml"
# ROS stays on the robot (its UDP only on 127.0.0.1, deploy/fastdds.xml): no machine on the network reaches its topics
export ROS_LOCALHOST_ONLY=1
# glibc returns freed large blocks to the system at once instead of keeping its high-water mark (perception's per-frame
# arrays would otherwise hold 30-65 MB more resident memory for good)
export MALLOC_MMAP_THRESHOLD_=262144
export MALLOC_TRIM_THRESHOLD_=262144
mkdir -p "$YOLO_CONFIG_DIR" "$REPO/data"

for required in "$ROS_SETUP" "$REPO/install/setup.bash" "$REPO/venv/bin/python"; do
    [ -e "$required" ] || { echo "missing $required: run ./scripts/install.sh" >&2; exit 1; }
done
set +u  # the ROS setup scripts read unset variables
# shellcheck disable=SC1090
. "$ROS_SETUP"
# shellcheck disable=SC1090
if [ -e "$VENDOR_SETUP" ]; then . "$VENDOR_SETUP"; fi
# shellcheck disable=SC1091
. "$REPO/install/setup.bash"
set -u
venv_site="$("$REPO/venv/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
export PYTHONPATH="$venv_site${PYTHONPATH:+:$PYTHONPATH}"

if [ "${1:-}" = console ]; then
    exec ros2 run cognitus_console console_live --ros-args \
        -p port:="${COGNITUS_CONSOLE_PORT:-8080}" -p root:="$REPO" -p detector:=yoloe-26s-seg-pf \
        -p settings_dir:="$REPO/data/cognitus"
fi
if [ "${1:-}" = motion ]; then
    shift
    # the robot this installation drives: its profile in cognitus_motion/config/robots/ (COGNITUS_ROBOT overrides)
    exec ros2 launch cognitus_motion motion.launch.py robot:="${COGNITUS_ROBOT:-limo_pro}" data_dir:="$REPO/data" "$@"
fi
if [ "${1:-}" = stack ]; then shift; fi
# The clock: the robot's memory answers with clock times ("yesterday at 15:20"), so after a boot the stack waits up to
# a minute for network time; then it starts anyway, and the brain speaks of relative times while the clock is not
# synchronised (cognitus_cognition.clock).  Later starts (a restart, an install) do not wait: a clock not synchronised
# five minutes after the boot will not be in the next minute either.
if command -v timedatectl >/dev/null; then
    synced=no tries=30
    [ "$(cut -d. -f1 /proc/uptime)" -lt 300 ] || tries=1
    for _ in $(seq "$tries"); do
        if [ "$(timedatectl show -p NTPSynchronized --value 2>/dev/null)" = yes ]; then synced=yes; break; fi
        if [ "$tries" -gt 1 ]; then sleep 2; fi
    done
    echo "clock: $(date -Iseconds), network time synchronised: $synced"
fi
# Sound: the voice nodes play and record on the default device, PulseAudio of the user's session (reached through
# XDG_RUNTIME_DIR, which the systemd user instance sets).  PULSE_SINK / PULSE_SOURCE pin them, so a desktop setting
# cannot move the robot's voice: COGNITUS_AUDIO_SINK / COGNITUS_AUDIO_SOURCE when set; otherwise the robot speaks
# through the output its profile says people hear (speaker: screen, the display's HDMI audio, on the LIMO Pro; usb;
# none declared: a USB sound device when there is one, as discovery orders them), the one discovery reports as the
# speaker, and listens on the first USB microphone; otherwise PulseAudio's default.
first_audio() {  # first sink / source (not a monitor) whose PulseAudio name matches $2
    command -v pactl >/dev/null || return 0
    pactl list short "$1" 2>/dev/null | awk -v want="$2" '$2 ~ want && $2 !~ /\.monitor$/ { print $2; exit }' || true
}
ROBOT="${COGNITUS_ROBOT:-limo_pro}"   # the robot this installation drives: its profile in cognitus_motion's robots
speaker_kind="$(python3 -c 'import sys, yaml; print((yaml.safe_load(open(sys.argv[1])) or {}).get("speaker") or "")' \
    "$REPO/install/cognitus_motion/share/cognitus_motion/config/robots/$ROBOT/profile.yaml" 2>/dev/null || true)"
case "$speaker_kind" in screen) speaker_name=hdmi ;; *) speaker_name=usb ;; esac
audio_sink="${COGNITUS_AUDIO_SINK:-$([ -z "$speaker_name" ] || first_audio sinks "$speaker_name")}"
# At boot the screen's audio appears only once the display driver is up (the kiosk loads it), and a PulseAudio that
# started before that has no sink for it: when the screen is the speaker, wait for it (up to a minute), restarting the
# user's sound server
if [ -z "$audio_sink" ] && [ -z "${COGNITUS_AUDIO_SINK:-}" ] && [ "$speaker_kind" = screen ] \
        && command -v pactl >/dev/null; then
    for _ in $(seq 12); do
        grep -qs "monitor_present.*1" /proc/asound/card*/eld* && systemctl --user restart pulseaudio.service && sleep 2
        audio_sink="$(first_audio sinks hdmi)"
        [ -n "$audio_sink" ] && break
        sleep 3
    done
fi
audio_source="${COGNITUS_AUDIO_SOURCE:-$(first_audio sources usb)}"
# Echo cancellation: PulseAudio's WebRTC canceller between the robot's speaker and its
# microphone takes the robot's own voice down by about 23 dB (drift compensation off; with it, 13.7 dB), so the robot
# listens while it speaks and a person can cut in with the wake phrase or "stop".  Loaded once per sound server
# (cognitus_voice.pulse, which the speech node also uses to load it again after it went); the voice nodes then play
# and record through it.  Without both devices, or when it does not load, nothing changes (the robot is deaf while it
# speaks, as before).
if [ -n "$audio_sink" ] && [ -n "$audio_source" ] && command -v pactl >/dev/null; then
    if python3 -m cognitus_voice.pulse load "$audio_source" "$audio_sink"; then
        # the devices it wraps: the voice nodes fall back to them while the canceller is gone (its module unloads with
        # the sound server or with a master device) and use it again once it is back
        export COGNITUS_MIC_MASTER="$audio_source" COGNITUS_SPEAKER_MASTER="$audio_sink"
        audio_source=kogi_mic_ec
        audio_sink=kogi_speaker_ec
        export COGNITUS_ECHO_CANCELLED=1
    fi
fi
if [ -n "$audio_sink" ]; then
    export PULSE_SINK="$audio_sink"
    # the screen's own sounds (the Console's start and activation sounds, played by the kiosk browser) follow the
    # default device: make it the robot's speaker too, and move a sound the browser already plays
    pactl set-default-sink "$audio_sink" 2>/dev/null || true
    for stream in $(pactl list short sink-inputs 2>/dev/null | awk '{ print $1 }'); do
        pactl move-sink-input "$stream" "$audio_sink" 2>/dev/null || true
    done
fi
if [ -n "$audio_source" ]; then export PULSE_SOURCE="$audio_source"; fi
echo "audio: speaker ${PULSE_SINK:-default}, microphone ${PULSE_SOURCE:-default}," \
     "echo cancelled: ${COGNITUS_ECHO_CANCELLED:-0}"
# the Console server runs as its own service (cognitus-console), so the stack does not start a second one
exec ros2 launch cognitus_integration limo_pro.launch.py robot:="$ROBOT" \
    models_dir:="$REPO/models" data_dir:="$REPO/data" dataset_root:="$REPO" console:=false llm_model:="$LLM_MODEL" "$@"
