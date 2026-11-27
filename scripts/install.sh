#!/usr/bin/env bash
# COGNITUS: one-command install on the robot (NVIDIA Jetson, JetPack 6 / L4T R36, Ubuntu 22.04, aarch64; the AgileX
# LIMO Pro is the reference platform):
#
#   git clone https://github.com/uogm-ai-research-hub/cognitus.git ~/projects/cognitus && cd ~/projects/cognitus && ./scripts/install.sh
#
# Installs what is missing, in order: system packages, NVIDIA cuSPARSELt (needed by NVIDIA's PyTorch for JetPack 6),
# ROS 2 Humble, the camera-frame network buffers, the Python environment (venv on NVIDIA's CUDA PyTorch, pinned
# packages), the models (official sources, sha256 verified), the detector's TensorRT engine (built here, once per
# GPU, TensorRT and weights), the name index (asked names to the detector's labels), Ollama and the language
# model, the ORBBEC camera driver, the ROS 2 workspace and its unit tests (a failure stops the install before any
# service restarts), autostart of the stack, and the robot screen: the COGNITUS
# Console in a kiosk (cog) instead of the desktop, which opens on demand; the screen never blanks or sleeps by itself
# (the kiosk turns it off after five minutes with the robot asleep), and background services a robot does not use
# are off.
# Every step checks first and skips what is already in place, so a rerun (for example after `git pull`) only
# completes or updates what is missing; verified models and an existing engine are never fetched or built again.
# Run it as the robot's user; sudo is asked for only when a system change is needed (SUDO_ASKPASS is honoured).
# The robot does not drive: nothing here starts a base, motor or navigation driver or publishes cmd_vel.
#
# Options:
#   --dry-run          check everything and print the plan, change nothing (the only mode on a non-Jetson host)
#   --no-autostart     leave out the services, the kiosk and the screen and system settings
#   --rebuild-engine   build the detector's TensorRT engine again although it matches (the old one serves until the
#                      new one replaces it)
#   --with-demo-data   also fetch the recorded NYU Depth V2 raw scenes of src/cognitus_sim/scenarios/*.yaml from the
#                      official NYU server (HTTP range requests; the archives are never downloaded whole)
#   -h, --help         this text
# Environment: LLM_MODEL (default qwen3:1.7b).  Log: install.log in the repository.
# shellcheck disable=SC2329  # helpers run through act and trap are invoked indirectly
set -Eeuo pipefail
# under pipefail a pipeline ending in "grep -q" fails when grep stops at its first match while the writer still writes
# (SIGPIPE); grep reads all of its input here (its output discarded), so a match is never taken for a miss

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS="$REPO/models"
VENV="$REPO/venv"
PY="$VENV/bin/python"
LOG="$REPO/install.log"
ROS_SETUP=/opt/ros/humble/setup.bash
LLM_MODEL="${LLM_MODEL:-qwen3:1.7b}"
ENGINE_WEIGHTS="$MODELS/yolo/yoloe-26s-seg-pf.pt"
ENGINE="$MODELS/yolo/yoloe-26s-seg-pf_fp16.engine"
TRTEXEC=/usr/src/tensorrt/bin/trtexec
PIP_VERSION=24.2                      # the venv's pip (Ubuntu 22.04's 22.0 cannot read the CLIP package's metadata)
# NVIDIA's PyTorch for JetPack 6.1/6.2 (pinned in constraints-robot.txt); torchvision has no Jetson wheel and is built
TORCH_WHEEL=https://developer.download.nvidia.com/compute/redist/jp/v61/pytorch/torch-2.5.0a0+872d972e41.nv24.08.17622132-cp310-cp310-linux_aarch64.whl
TORCHVISION_TAG=v0.20.0
# NVIDIA cuSPARSELt, which that PyTorch links against and JetPack does not ship (official redistributable, sha256 from
# NVIDIA's redistrib_0.6.2.json)
CUSPARSELT_VERSION=0.6.2.3
CUSPARSELT_URL=https://developer.download.nvidia.com/compute/cusparselt/redist/libcusparse_lt/linux-aarch64/libcusparse_lt-linux-aarch64-$CUSPARSELT_VERSION-archive.tar.xz
CUSPARSELT_SHA256=b081a82a884754fd7ab1f53aa9cd1a943d782b87268c3657991c287af3179811
CUSPARSELT_DIR=/opt/nvidia/cusparselt-$CUSPARSELT_VERSION
# the ORBBEC camera driver (official ROS 2 wrapper, OrbbecSDK v1 line, which drives the Dabai DC1), built in its own
# workspace next to the repository's
ORBBEC_REPO=https://github.com/orbbec/OrbbecSDK_ROS2.git
ORBBEC_TAG=v1.5.15
ORBBEC_WS="$REPO/vendor_ws"
# speech recognition on the GPU: CTranslate2 (the engine under faster-whisper; PyPI's aarch64 wheel is CPU-only) at
# the version requirements-robot.txt pins, built with CUDA and cuDNN for this GPU in vendor_ws/ctranslate2
CT2_REPO=https://github.com/OpenNMT/CTranslate2.git
CT2_TAG=v4.5.0
# stage 3 (motion): the LIMO base driver and the YDLidar driver from their official repositories at pinned commits,
# built in vendor_ws/ next to the camera driver; Nav2, RTAB-Map and robot_localization from the ROS apt source.
# Installing them starts nothing: motion runs only when started (scripts/motion.sh, the cognitus-motion user unit).
LIMO_REPO=https://github.com/agilexrobotics/limo_ros2.git
LIMO_COMMIT=dcc5a8637f83236ed6778af86ad826e46a20cd92                       # branch humble
YDLIDAR_DRIVER_REPO=https://github.com/YDLIDAR/ydlidar_ros2_driver.git
YDLIDAR_DRIVER_COMMIT=4ef70d3f32a85704ade0be54b214f3763b1ab3e8             # branch humble
YDLIDAR_SDK_REPO=https://github.com/YDLIDAR/YDLidar-SDK.git
YDLIDAR_SDK_COMMIT=42a82ed10d2304094c111fc63dee8e4a229b79b7                # master
MOTION_APT=(ros-humble-navigation2 ros-humble-rtabmap-slam ros-humble-rtabmap-sync ros-humble-rtabmap-msgs
            ros-humble-robot-localization
            ros-humble-laser-filters ros-humble-image-proc ros-humble-depth-image-proc ros-humble-topic-tools
            ros-humble-spatio-temporal-voxel-layer
            ros-humble-turtlesim)                       # limo_base's CMakeLists asks for turtlesim (its tf example)
APT_PACKAGES=(git curl python3-pip python3-venv libportaudio2 libopenblas-dev zstd cog libgflags-dev
              nlohmann-json3-dev libgoogle-glog-dev libusb-1.0-0-dev libeigen3-dev libdw-dev
              ffmpeg                                    # the studio's video encoder (make studio, tools/studio)
              python3-scipy)                            # the motion nodes' grid distances (exploring's views)
SYSCTL_FILE=/etc/sysctl.d/60-cognitus.conf
SOCKET_BUFFER=4194304
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
AUTOSTART_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/autostart"
CONSOLE_URL="http://localhost:8080/?layout=robot"
KIOSK_UNIT=/etc/systemd/system/cognitus-kiosk.service
OLLAMA_DROPIN=/etc/systemd/system/ollama.service.d/cognitus.conf
SUDOERS_FILE=/etc/sudoers.d/cognitus-screen
GDM_CONF=/etc/gdm3/custom.conf
DCONF_PROFILE=/etc/dconf/profile/user
DCONF_SETTINGS=/etc/dconf/db/local.d/00-cognitus-screen
DCONF_LOCKS=/etc/dconf/db/local.d/locks/00-cognitus-screen
# background services an Ubuntu desktop starts that the robot does not use (Bluetooth, CSI-camera daemon, modem,
# printing, firmware updater, crash reporting, GPU switching, power profiles: JetPack sets power with nvpmodel)
SYSTEM_SERVICES_OFF=(bluetooth.service nvargus-daemon.service ModemManager.service cups.service cups-browsed.service
                     fwupd.service kerneloops.service whoopsie.service apport.service switcheroo-control.service
                     power-profiles-daemon.service)
# automatic package activity: the robot is updated on purpose, never by itself (an unattended bootloader package
# update can stop a Jetson from booting)
SYSTEM_MASKED=(packagekit.service unattended-upgrades.service apt-daily.timer apt-daily-upgrade.timer motd-news.timer
               sleep.target suspend.target hibernate.target hybrid-sleep.target)
# desktop-session helpers (calendar and mail data, file indexer); they only run while the desktop is open
USER_MASKED=(evolution-source-registry.service evolution-calendar-factory.service evolution-addressbook-factory.service
             tracker-miner-fs-3.service)
DESKTOP_AUTOSTART_OFF=(org.gnome.Evolution-alarm-notify.desktop tracker-miner-fs-3.desktop org.gnome.DejaDup.Monitor.desktop
                       print-applet.desktop spice-vdagent.desktop geoclue-demo-agent.desktop
                       org.gnome.SettingsDaemon.PrintNotifications.desktop org.gnome.SettingsDaemon.Smartcard.desktop
                       org.gnome.SettingsDaemon.Wwan.desktop org.gnome.SettingsDaemon.Wacom.desktop)

# Ultralytics stays inside the repository and never installs packages on its own
export YOLO_CONFIG_DIR="$REPO/ultralytics_cfg"
export YOLO_AUTOINSTALL=False
export PIP_DISABLE_PIP_VERSION_CHECK=1

DRY_RUN=0
AUTOSTART=1
DEMO_DATA=0
REBUILD_ENGINE=0
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY_RUN=1 ;;
        --no-autostart) AUTOSTART=0 ;;
        --with-demo-data) DEMO_DATA=1 ;;
        --rebuild-engine) REBUILD_ENGINE=1 ;;
        -h|--help) sed -n '2,29p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
    esac
    shift
done

# ---------------------------------------------------------------------------------------------------------- output
STEP=""
SUMMARY=()
CHANGED=0            # something the running stack uses was installed or rebuilt: restart its services
KIOSK_CHANGED=0      # a file the kiosk reads from the checkout as it starts changed (runtime_files)
step() { STEP="$1"; printf '\n==> %s\n' "$1"; }
ok()   { printf '    ok     %s\n' "$*"; SUMMARY+=("ok|$STEP|$*"); }
did()  { printf '    done   %s\n' "$*"; SUMMARY+=("done|$STEP|$*"); }
plan() { printf '    plan   %s\n' "$*"; SUMMARY+=("plan|$STEP|$*"); }
warn() { printf '    warn   %s\n' "$*"; SUMMARY+=("warn|$STEP|$*"); }
die()  { printf '    FAIL   %s\n' "$*" >&2; exit 1; }

# However the install ends, the robot is left running tested code: the last tested build (kept by workspace() until
# the new one passes its tests) is put back over an untested one, and the services this install stopped start again.
MAIN_PID=""          # the installer's own process (the ERR trap also runs in subshells, which must change nothing)
STOPPED=()           # units this install stopped (the engine build needs their memory)
restore_tested() {
    [ "${BASHPID:-}" = "$MAIN_PID" ] && [ "$DRY_RUN" = 0 ] || return 0
    if [ -d "$REPO/install.previous" ] && [ ! -f "$REPO/install/.cognitus-tests.sha256" ]; then
        rm -rf "$REPO/install" && mv "$REPO/install.previous" "$REPO/install"
        printf '    the last tested build was put back\n' >&2 || true
    fi
}
resume_services() {
    [ "${BASHPID:-}" = "$MAIN_PID" ] || return 0
    local unit
    for unit in "${STOPPED[@]}"; do
        user_systemctl is-active --quiet "$unit" 2>/dev/null || user_systemctl start "$unit" 2>/dev/null || true
    done
    STOPPED=()
}
on_error() {
    [ "${BASHPID:-}" = "$MAIN_PID" ] || return 0
    trap '' PIPE                     # the log's tee may be gone: no message may stop what follows
    printf '\nFAILED in step "%s" (line %s). Full output: %s\n' "$STEP" "$1" "$LOG" >&2 || true
    restore_tested
    resume_services
}
on_exit() {                          # any other ending that is not a success: a die (exit 1) runs no ERR trap
    [ "$1" = 0 ] || { trap '' PIPE; restore_tested; resume_services; }
}
on_signal() {                        # Ctrl-C or a TERM (an ssh drop's hangup is ignored: the install runs to its end)
    trap '' PIPE
    trap - ERR
    printf '\nINTERRUPTED in step "%s"\n' "$STEP" >&2 || true
    restore_tested
    resume_services
    exit 130
}

# act DESCRIPTION COMMAND...: run a change (in a dry run: list it) and record it
act() {
    local description="$1"; shift
    if [ "$DRY_RUN" = 1 ]; then
        plan "$description"; printf '           would run: %s\n' "$*"
    else
        printf '    $ %s\n' "$*"; "$@"; did "$description"
    fi
}

as_root() {
    if [ "$(id -u)" = 0 ]; then "$@"
    elif [ -n "${SUDO_ASKPASS:-}" ]; then sudo -A "$@"
    elif [ -t 0 ] || sudo -n true 2>/dev/null; then sudo "$@"
    else die "'$*' needs sudo: run the installer from a terminal (or set SUDO_ASKPASS)"; fi
}

sha256_of() { sha256sum "$1" | cut -d' ' -f1; }
# apt_update: refresh the package index; a third-party source the robot vendor added (for example one whose
# signing key has expired) must not stop the install: its packages are not needed, and a package that cannot be
# installed still fails the step that installs it
apt_update() {
    if [ "$DRY_RUN" = 1 ]; then plan "apt index updated"; return; fi
    printf '    $ apt-get update\n'
    if as_root apt-get update; then
        did "apt index updated"
    else
        warn "apt-get update reported errors from other package sources (see the log); continuing with their last index"
    fi
}

apt_installed() { dpkg-query -W -f='${Status}' "$1" 2>/dev/null | grep "install ok installed" >/dev/null; }
user_systemctl() { systemctl --user "$@"; }

# with_ros COMMAND...: run with ROS 2 Humble sourced (its setup scripts read unset variables)
# shellcheck source=/dev/null
with_ros() { ( trap - ERR; set +u; . "$ROS_SETUP"; set -u; "$@" ); }

# --------------------------------------------------------------------------------------------------------- platform
ARCH="$(uname -m)"
L4T="$(sed -n 's/^# R\([0-9]*\) (release), REVISION: \([0-9.]*\),.*/R\1.\2/p' /etc/nv_tegra_release 2>/dev/null || true)"
DEVICE_MODEL="$(tr -d '\0' 2>/dev/null < /proc/device-tree/model || true)"
TENSORRT="$(dpkg-query -W -f='${Version}' tensorrt 2>/dev/null | cut -d- -f1 || true)"
# shellcheck source=/dev/null
OS_ID="$( . /etc/os-release && echo "$ID $VERSION_ID")"
PYTHON_VERSION="$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || echo none)"
CONSOLE=0; [ -f "$REPO/src/cognitus_console/package.xml" ] && CONSOLE=1

preflight() {
    step "preflight"
    [ "$(id -u)" != 0 ] || die "run as the robot's user, not as root (sudo is used where needed)"
    # the install restarts the stack that owns motion's depth camera and builds and tests on the CPU motion needs
    if systemctl --user is-active --quiet cognitus-motion.service 2>/dev/null; then
        if [ "$DRY_RUN" = 1 ]; then warn "motion is running: stop it first (scripts/motion.sh stop)"
        else die "motion is running: stop it first (scripts/motion.sh stop), then install"; fi
    fi
    local target=1
    [ "$ARCH" = aarch64 ] || { target=0; warn "machine $ARCH, expected aarch64"; }
    case "$L4T" in R36.*) ;; *) target=0; warn "L4T '${L4T:-none}', expected R36 (JetPack 6)" ;; esac
    [ "$OS_ID" = "ubuntu 22.04" ] || { target=0; warn "OS '$OS_ID', expected ubuntu 22.04"; }
    [ "$PYTHON_VERSION" = 3.10 ] || { target=0; warn "python3 $PYTHON_VERSION, expected 3.10"; }
    if [ "$target" = 1 ]; then
        ok "$DEVICE_MODEL, L4T $L4T, TensorRT ${TENSORRT:-missing}, $OS_ID, Python $PYTHON_VERSION, $ARCH"
    elif [ "$DRY_RUN" = 1 ]; then
        warn "not a JetPack 6 target: printing the plan only"
    else
        die "COGNITUS installs on JetPack 6 (L4T R36, Ubuntu 22.04, aarch64); use --dry-run to see the plan here"
    fi
    if [ "$target" = 1 ] && ! dpkg-query -W -f='${Status}' nvidia-jetpack 2>/dev/null | grep "install ok installed" >/dev/null; then
        if [ "$DRY_RUN" = 1 ]; then warn "nvidia-jetpack not installed (CUDA, cuDNN, TensorRT): sudo apt install nvidia-jetpack"
        else die "nvidia-jetpack not installed (CUDA, cuDNN, TensorRT): sudo apt install nvidia-jetpack, then rerun"; fi
    fi
    local free_gb
    free_gb=$(( $(df --output=avail -k "$REPO" | tail -1) / 1048576 ))
    if [ "$free_gb" -lt 4 ] && [ "$DRY_RUN" = 0 ]; then
        die "$free_gb GB free in $REPO; a first install needs about 10 GB"
    elif [ "$free_gb" -lt 10 ]; then
        warn "$free_gb GB free in $REPO; a first install needs about 10 GB"
    else
        ok "$free_gb GB free in $REPO"
    fi
}

# ---------------------------------------------------------------------------------------------------------- system
system_packages() {
    step "system packages"
    local missing=() p
    for p in "${APT_PACKAGES[@]}"; do apt_installed "$p" || missing+=("$p"); done
    if [ ${#missing[@]} = 0 ]; then
        ok "${APT_PACKAGES[*]}"
    else
        apt_update
        act "installed ${missing[*]}" as_root env DEBIAN_FRONTEND=noninteractive \
            apt-get install -y --no-install-recommends "${missing[@]}"
    fi
}

cusparselt() {
    step "NVIDIA cuSPARSELt"
    if ldconfig -p | grep "libcusparseLt.so.0 .*$CUSPARSELT_DIR/" >/dev/null; then
        ok "cuSPARSELt $CUSPARSELT_VERSION in $CUSPARSELT_DIR"; return
    fi
    local archive="${TMPDIR:-/tmp}/cusparselt-$CUSPARSELT_VERSION.tar.xz"
    act "cuSPARSELt $CUSPARSELT_VERSION downloaded from NVIDIA" curl -fsSL -o "$archive" "$CUSPARSELT_URL"
    if [ "$DRY_RUN" = 0 ]; then
        [ "$(sha256_of "$archive")" = "$CUSPARSELT_SHA256" ] || { rm -f "$archive"; die "cuSPARSELt archive: sha256 mismatch"; }
        ok "sha256 verified"
    fi
    act "cuSPARSELt unpacked into $CUSPARSELT_DIR and registered with the dynamic linker" as_root sh -c \
        "mkdir -p '$CUSPARSELT_DIR' && tar -xJf '$archive' -C '$CUSPARSELT_DIR' --strip-components=1 \
         && echo '$CUSPARSELT_DIR/lib' > /etc/ld.so.conf.d/cusparselt.conf && ldconfig"
    rm -f "$archive"
}

ros_humble() {
    step "ROS 2 Humble"
    if [ -f "$ROS_SETUP" ] && command -v colcon >/dev/null; then
        ok "/opt/ros/humble and colcon present"; return
    fi
    if ! grep -rqs "packages.ros.org/ros2" /etc/apt/sources.list /etc/apt/sources.list.d/; then
        # the official ROS 2 apt source package (ros-infrastructure/ros-apt-source), as in the ROS 2 install guide
        local release=https://github.com/ros-infrastructure/ros-apt-source/releases version deb
        if [ "$DRY_RUN" = 1 ]; then
            plan "ROS 2 apt source package (latest release of $release) installed"
        else
            version="$(curl -fsSL https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest \
                       | sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p' || true)"
            [ -n "$version" ] || die "could not read the latest release of $release"
            deb="${TMPDIR:-/tmp}/ros2-apt-source_${version}.jammy_all.deb"
            act "ROS 2 apt source package $version downloaded" curl -fsSL -o "$deb" \
                "$release/download/$version/ros2-apt-source_${version}.jammy_all.deb"
            act "ROS 2 apt source installed" as_root apt-get install -y "$deb"
            rm -f "$deb"
        fi
    fi
    apt_update
    act "installed ROS 2 Humble (ros-base) and colcon" as_root env DEBIAN_FRONTEND=noninteractive \
        apt-get install -y ros-humble-ros-base python3-colcon-common-extensions
}

network_buffers() {
    step "network buffers"
    local rmem wmem
    rmem="$(cat /proc/sys/net/core/rmem_max)"; wmem="$(cat /proc/sys/net/core/wmem_max)"
    if [ -f "$SYSCTL_FILE" ] && [ "$rmem" -ge "$SOCKET_BUFFER" ] && [ "$wmem" -ge "$SOCKET_BUFFER" ]; then
        ok "net.core.rmem_max=$rmem, wmem_max=$wmem ($SYSCTL_FILE)"
    else
        act "socket buffers raised to $SOCKET_BUFFER bytes ($SYSCTL_FILE)" as_root sh -c \
            "printf 'net.core.rmem_max=$SOCKET_BUFFER\nnet.core.wmem_max=$SOCKET_BUFFER\n' > $SYSCTL_FILE && sysctl -q -p $SYSCTL_FILE"
    fi
}

# The robot's shell looks where the stack talks (ROS stays on the robot): its ros2 command line
# sees the stack only with ROS_LOCALHOST_ONLY=1, as the stack, the doctor and the simulation run.  A marked block in
# ~/.bashrc, removed by scripts/uninstall.sh.
SHELL_BEGIN="# >>> COGNITUS (scripts/install.sh): ROS stays on the robot (deploy/fastdds.xml) >>>"
SHELL_END="# <<< COGNITUS <<<"
shell_settings() {
    step "the robot's shell"
    if grep -qxF "$SHELL_BEGIN" "$HOME/.bashrc" 2>/dev/null; then
        ok "ROS_LOCALHOST_ONLY=1 in ~/.bashrc"
    else
        act "ROS_LOCALHOST_ONLY=1 for the robot's shell (~/.bashrc)" sh -c \
            "printf '\n%s\nexport ROS_LOCALHOST_ONLY=1\n%s\n' '$SHELL_BEGIN' '$SHELL_END' >> '$HOME/.bashrc'"
    fi
}

# ---------------------------------------------------------------------------------------------------------- python
python_env() {
    step "Python venv"
    if [ -x "$PY" ]; then
        ok "$VENV (system site packages: JetPack's TensorRT and OpenCV, Ubuntu's SciPy)"
    else
        act "venv created at $VENV" python3 -m venv --system-site-packages "$VENV"
    fi
    if [ "$DRY_RUN" = 1 ] && [ ! -x "$PY" ]; then
        plan "NVIDIA PyTorch, torchvision, requirements-robot.txt under constraints-robot.txt"
        return
    fi
    mkdir -p "$YOLO_CONFIG_DIR"
    "$PY" -m pip --version >/dev/null 2>&1 || die "no pip in $VENV (the system package python3-venv provides it)"
    if [ "$("$PY" -m pip --version | awk '{print $2}')" = "$PIP_VERSION" ]; then
        ok "pip $PIP_VERSION"
    else
        act "pip $PIP_VERSION in the venv" "$PY" -m pip install --quiet "pip==$PIP_VERSION"
    fi

    # NVIDIA's PyTorch is built against the NumPy C API of 1.23 and later; the venv carries the pinned NumPy, Ubuntu's
    # 1.21 stays for the system
    if "$PY" -c "import torch" 2>/dev/null; then
        ok "PyTorch $("$PY" -c 'import torch; print(torch.__version__)')"
    else
        act "NVIDIA PyTorch for JetPack 6 in the venv" "$PY" -m pip install --no-cache-dir \
            -c "$REPO/constraints-robot.txt" "$TORCH_WHEEL" "numpy==$(sed -n 's/^numpy==//p' "$REPO/constraints-robot.txt")"
        CHANGED=1
    fi
    if "$PY" -c "import torchvision" 2>/dev/null; then
        ok "torchvision $("$PY" -c 'import torchvision; print(torchvision.__version__)')"
    else
        act "build dependencies of torchvision" as_root env DEBIAN_FRONTEND=noninteractive \
            apt-get install -y libjpeg-dev zlib1g-dev
        act "torchvision $TORCHVISION_TAG built for this GPU (about 30 minutes)" env FORCE_CUDA=1 \
            "$PY" -m pip install --no-build-isolation --no-deps "git+https://github.com/pytorch/vision.git@$TORCHVISION_TAG"
        CHANGED=1
    fi

    local stamp="$VENV/.cognitus-requirements.sha256" want
    want="$(cat "$REPO/requirements-robot.txt" "$REPO/constraints-robot.txt" | sha256sum | cut -d' ' -f1)"
    if [ -f "$stamp" ] && [ "$(cat "$stamp")" = "$want" ]; then
        ok "requirements-robot.txt installed (unchanged since the last install)"
    else
        # ultralytics, its thop and its CLIP tokenizer with --no-deps: their declared dependencies would replace the
        # system packages, and torchvision built here pins a torch release name that NVIDIA's build does not carry;
        # openwakeword too (it declares tflite-runtime, unused with ONNX models); what they import is in
        # requirements-robot.txt
        local no_deps='^(ultralytics|ultralytics-thop|clip|openwakeword)( |==|@)'
        act "requirements-robot.txt installed under constraints-robot.txt" sh -c \
            "grep -v -E '$no_deps' '$REPO/requirements-robot.txt' \
               | '$PY' -m pip install -c '$REPO/constraints-robot.txt' -r /dev/stdin \
             && grep -E '$no_deps' '$REPO/requirements-robot.txt' \
               | '$PY' -m pip install --no-deps -c '$REPO/constraints-robot.txt' -r /dev/stdin"
        [ "$DRY_RUN" = 1 ] || echo "$want" > "$stamp"
        CHANGED=1
    fi
    if [ "$DRY_RUN" = 0 ] || [ -f "$stamp" ]; then
        "$PY" -c "import torch, torchvision, tensorrt, cv2, ultralytics, numba, faster_whisper, sounddevice, aiohttp, onnx, remotezip, openwakeword, webrtc_noise_gain" \
            || die "the venv cannot import the stack's packages"
        "$PY" -c "import torch; assert torch.cuda.is_available() and torch.from_numpy(__import__('numpy').ones(1)).sum() == 1" \
            || die "PyTorch in the venv sees no CUDA device or cannot use NumPy"
        ok "imports: torch $("$PY" -c 'import torch; print(torch.__version__)') (CUDA), torchvision, TensorRT $("$PY" -c 'import tensorrt; print(tensorrt.__version__)'), OpenCV $("$PY" -c 'import cv2; print(cv2.__version__)'), ultralytics, numba, faster_whisper, sounddevice, aiohttp, onnx, remotezip"
    fi
}

# Speech recognition on the GPU: CTranslate2 built from its pinned tag with CUDA and cuDNN for
# the GPU in this device (its compute capability, read from the device) in vendor_ws/ctranslate2; its Python package,
# linked to that build, replaces PyPI's CPU-only one in the venv under the same version, so requirements-robot.txt
# stays satisfied.  The build's own tools (pybind11, wheel) stay in a temporary folder.
speech_gpu() {
    step "speech recognition on the GPU"
    local root="$ORBBEC_WS/ctranslate2" prefix stamp arch tools built=0
    prefix="$root/install"; stamp="$prefix/.cognitus-ctranslate2"
    # the library (30 minutes to build) and the venv's package linked to it are checked apart: a venv that lost
    # only its package gets the package again, never the library
    if [ "$(cat "$stamp" 2>/dev/null)" = "$CT2_TAG" ] && [ -d "$prefix/lib" ]; then built=1; fi
    if [ "$built" = 1 ] && "$PY" -c \
            "import ctranslate2, sys; sys.exit(ctranslate2.get_cuda_device_count() < 1)" 2>/dev/null; then
        ok "CTranslate2 $CT2_TAG with CUDA in the venv (built in ${root#"$REPO"/})"
        return
    fi
    if [ "$DRY_RUN" = 1 ]; then
        if [ "$built" = 1 ]; then
            plan "CTranslate2's Python package, linked to its build in ${root#"$REPO"/}, put in the venv again"
        else
            plan "CTranslate2 $CT2_TAG built with CUDA and cuDNN in ${root#"$REPO"/} (about 30 minutes) and put in the venv"
        fi
        return
    fi
    if [ -d "$root/src/.git" ] && [ "$(git -C "$root/src" describe --tags --exact-match 2>/dev/null)" = "$CT2_TAG" ]; then
        ok "CTranslate2 $CT2_TAG sources"
    else
        act "CTranslate2 $CT2_TAG fetched from $CT2_REPO" sh -c \
            "rm -rf '$root/src' && mkdir -p '$root' && git -c advice.detachedHead=false clone -q --depth 1 \
             --recurse-submodules --shallow-submodules --branch '$CT2_TAG' '$CT2_REPO' '$root/src'"
    fi
    if [ "$built" = 1 ]; then
        ok "CTranslate2 $CT2_TAG built for this GPU (in ${root#"$REPO"/})"
    else
        arch="$("$PY" -c 'import torch; print("%d.%d" % torch.cuda.get_device_capability())')"
        act "CTranslate2 built for this GPU (CUDA, cuDNN, compute $arch; about 30 minutes)" sh -c \
            "rm -rf '$root/build' '$prefix' && cmake -S '$root/src' -B '$root/build' -DCMAKE_BUILD_TYPE=Release \
             -DCMAKE_INSTALL_PREFIX='$prefix' -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DWITH_CUDA=ON \
             -DWITH_CUDNN=ON -DCUDA_ARCH_LIST='$arch' -DWITH_MKL=OFF -DWITH_OPENBLAS=ON -DWITH_RUY=ON \
             -DOPENMP_RUNTIME=COMP -DBUILD_CLI=OFF && cmake --build '$root/build' -j 3 && cmake --install '$root/build'"
        echo "$CT2_TAG" > "$stamp"                 # the library is built: a failed package step keeps it
    fi
    tools="$(mktemp -d)"
    act "CTranslate2's Python package, linked to that build, in the venv" sh -c \
        "'$PY' -m pip install --quiet --target '$tools' pybind11==2.13.6 wheel==0.44.0 \
         && cd '$root/src/python' && rm -rf build dist \
         && PYTHONPATH='$tools' CTRANSLATE2_ROOT='$prefix' LDFLAGS='-Wl,-rpath,$prefix/lib' '$PY' setup.py -q bdist_wheel \
         && '$PY' -m pip install --quiet --force-reinstall --no-deps dist/ctranslate2-*.whl"
    rm -rf "$tools"
    "$PY" -c "import ctranslate2, sys; sys.exit(ctranslate2.get_cuda_device_count() < 1)" \
        || die "CTranslate2 was built but sees no CUDA device"
    CHANGED=1
}

# ---------------------------------------------------------------------------------------------------------- models
models() {
    step "models"
    local args=(--group core) out
    [ "$DRY_RUN" = 1 ] && args+=(--dry-run)
    out="$("$REPO/scripts/download_models.sh" "${args[@]}" | tee /dev/stderr | tail -1)"
    case "$out" in
        *" 0 fetched"*|*" 0 to fetch"*) ok "${out#models: }" ;;
        *" to fetch"*) plan "${out#models: }" ;;
        *) did "${out#models: }"; CHANGED=1 ;;
    esac
}

# The detector's TensorRT engine, built on this machine for its GPU, its TensorRT and the weights (an engine runs only
# where it was built); built again only when one of them changes, which its stamp records.
engine() {
    step "TensorRT engine"
    local stamp="$ENGINE.build" weights_sha="" have=""
    [ -f "$ENGINE_WEIGHTS" ] && weights_sha="$(sha256_of "$ENGINE_WEIGHTS")"
    local platform="device=$DEVICE_MODEL l4t=$L4T tensorrt=$TENSORRT weights=$weights_sha"

    if [ -f "$ENGINE" ]; then
        have="$(sha256_of "$ENGINE")"
        if [ "$REBUILD_ENGINE" = 1 ]; then
            warn "$(basename "$ENGINE") built again (--rebuild-engine); it serves until the new one replaces it"
        elif [ -f "$stamp" ] && [ "$(cat "$stamp")" = "$platform engine=$have" ]; then
            ok "$(basename "$ENGINE") built on this machine for these weights and this TensorRT"; return
        else
            warn "$(basename "$ENGINE") does not match this platform or these weights: replacing it"
        fi
    fi
    [ -x "$TRTEXEC" ] || [ "$DRY_RUN" = 1 ] || die "TensorRT's trtexec not found at $TRTEXEC"
    # TensorRT's tactic search needs the memory a running stack holds
    if [ "$DRY_RUN" = 0 ] && user_systemctl is-active --quiet cognitus-stack.service 2>/dev/null; then
        STOPPED+=(cognitus-stack.service cognitus-console.service)    # started again however the install ends (noted
        act "COGNITUS stack stopped for the engine build" \
            user_systemctl stop cognitus-console.service cognitus-stack.service   # first: a Ctrl-C mid-stop)
    fi
    act "engine built on this machine (TensorRT FP16, several minutes)" \
        "$PY" "$REPO/tools/detector/build_detector_engine.py" "$ENGINE_WEIGHTS"
    [ "$DRY_RUN" = 1 ] || echo "$platform engine=$(sha256_of "$ENGINE")" > "$stamp"
    CHANGED=1
}

# ---------------------------------------------------------------------------------------------------------- names
# The embeddings that match the names people use to the detector's labels (cognitus_spatial.naming): computed once
# with YOLOE's MobileCLIP text encoder, so perception starts without loading it.
name_index() {
    step "name index"
    local dir="$MODELS/yolo/name_index" encoder="$MODELS/yolo/mobileclip_blt.ts" stamp want
    stamp="$dir/.built"
    if [ "$DRY_RUN" = 1 ] && { [ ! -f "$ENGINE_WEIGHTS" ] || [ ! -f "$encoder" ]; }; then
        plan "name index in ${dir#"$REPO"/}"; return
    fi
    want="$(cat "$ENGINE_WEIGHTS" "$encoder" "$REPO/src/cognitus_spatial/cognitus_spatial/naming.py" | sha256sum | cut -d' ' -f1)"
    if [ -f "$stamp" ] && [ "$(cat "$stamp")" = "$want" ]; then
        ok "name index for $(basename "$ENGINE_WEIGHTS") in ${dir#"$REPO"/}"
    else
        act "name index built in ${dir#"$REPO"/} (labels and reference names embedded once)" sh -c \
            "rm -rf '$dir' && PYTHONPATH='$REPO/src/cognitus_spatial' '$PY' -m cognitus_spatial.naming \
             --detector '$ENGINE_WEIGHTS' --encoder '$encoder' --cache '$dir'"
        [ "$DRY_RUN" = 1 ] || echo "$want" > "$stamp"
        CHANGED=1
    fi
}

# ---------------------------------------------------------------------------------------------------------- Ollama
ollama_llm() {
    step "language model"
    if command -v ollama >/dev/null; then
        ok "ollama $(ollama --version 2>/dev/null | awk '{print $NF}')"
    else
        local script="${TMPDIR:-/tmp}/ollama-install.sh"
        # the official install script; it installs the JetPack 6 build on L4T R36 and a system service
        act "Ollama install script downloaded" curl -fsSL -o "$script" https://ollama.com/install.sh
        act "Ollama installed (system service ollama)" as_root sh "$script"
        rm -f "$script"
    fi
    if [ "$DRY_RUN" = 1 ] && ! command -v ollama >/dev/null; then
        plan "$OLLAMA_DROPIN from deploy/systemd/ollama-cognitus.conf"; plan "ollama pull $LLM_MODEL"; return
    fi
    # the runner is the first victim when memory runs out; one model, one request at a time
    if install_rendered "$REPO/deploy/systemd/ollama-cognitus.conf" "$OLLAMA_DROPIN"; then
        act "systemd reloaded, service ollama restarted with the COGNITUS settings" as_root sh -c \
            "systemctl daemon-reload && systemctl restart ollama"
    fi
    if systemctl is-active --quiet ollama 2>/dev/null; then
        ok "service ollama active"
    else
        act "service ollama enabled and started" as_root systemctl enable --now ollama
    fi
    [ "$DRY_RUN" = 1 ] || for _ in $(seq 30); do curl -fs -o /dev/null http://localhost:11434/api/tags && break; sleep 2; done
    if ollama list 2>/dev/null | awk 'NR > 1 {print $1}' | grep -x "$LLM_MODEL" >/dev/null; then
        ok "$LLM_MODEL pulled"
    else
        act "$LLM_MODEL pulled" ollama pull "$LLM_MODEL"
    fi
}

# ---------------------------------------------------------------------------------------------------------- camera
# The ORBBEC Dabai DC1 driver: the official ROS 2 wrapper at a pinned tag, built in vendor_ws/ (outside the COGNITUS
# workspace, sourced underneath it by scripts/run_stack.sh), with ORBBEC's udev rules for access without root.
camera_driver() {
    step "ORBBEC camera driver"
    local stamp="$ORBBEC_WS/install/.cognitus-orbbec" src="$ORBBEC_WS/src/OrbbecSDK_ROS2" rules
    local deps=(ros-humble-image-transport ros-humble-image-transport-plugins ros-humble-compressed-image-transport
                ros-humble-image-publisher ros-humble-camera-info-manager ros-humble-diagnostic-updater
                ros-humble-diagnostic-msgs ros-humble-statistics-msgs ros-humble-backward-ros ros-humble-cv-bridge
                ros-humble-tf2-eigen ros-humble-tf2-sensor-msgs) missing=() p
    if [ -f "$ORBBEC_WS/install/setup.bash" ] && [ "$(cat "$stamp" 2>/dev/null)" = "$ORBBEC_TAG" ]; then
        ok "orbbec_camera $ORBBEC_TAG built in ${ORBBEC_WS#"$REPO"/}"
    else
        for p in "${deps[@]}"; do apt_installed "$p" || missing+=("$p"); done
        if [ ${#missing[@]} -gt 0 ]; then
            # JetPack's OpenCV must stay: refuse a resolution that would remove packages
            if [ "$DRY_RUN" = 0 ] && as_root apt-get -s install "${missing[@]}" | grep '^Remv' >/dev/null; then
                die "installing ${missing[*]} would remove packages (apt-get -s install shows them); not continuing"
            fi
            act "driver dependencies installed: ${missing[*]}" as_root env DEBIAN_FRONTEND=noninteractive \
                apt-get install -y "${missing[@]}"
        fi
        if [ -d "$src/.git" ] && [ "$(git -C "$src" describe --tags --exact-match 2>/dev/null)" = "$ORBBEC_TAG" ]; then
            ok "OrbbecSDK_ROS2 $ORBBEC_TAG sources"
        else
            act "OrbbecSDK_ROS2 $ORBBEC_TAG fetched from $ORBBEC_REPO" sh -c \
                "rm -rf '$src' && mkdir -p '$ORBBEC_WS/src' && git -c advice.detachedHead=false clone -q --depth 1 \
                 --branch '$ORBBEC_TAG' '$ORBBEC_REPO' '$src'"
        fi
        # only the camera driver and what it needs: vendor_ws/src also holds the base and lidar drivers, which the
        # motion step builds with their own dependencies
        act "orbbec_camera built (Release, several minutes)" with_ros sh -c \
            "cd '$ORBBEC_WS' && colcon build --base-paths src --packages-up-to orbbec_camera \
             --event-handlers desktop_notification- --cmake-args -DCMAKE_BUILD_TYPE=Release"
        [ "$DRY_RUN" = 1 ] || echo "$ORBBEC_TAG" > "$stamp"
        CHANGED=1
    fi
    rules="$src/orbbec_camera/scripts/99-obsensor-libusb.rules"
    if [ -f "$rules" ] && cmp -s "$rules" /etc/udev/rules.d/99-obsensor-libusb.rules; then
        ok "ORBBEC udev rules installed"
    elif [ -f "$rules" ] || [ "$DRY_RUN" = 1 ]; then
        act "ORBBEC udev rules installed" as_root sh -c \
            "install -m 644 '$rules' /etc/udev/rules.d/ && udevadm control --reload-rules && udevadm trigger"
    else
        warn "no udev rules in the driver sources ($rules): the camera needs root access"
    fi
}

# Stage 3: the base and lidar drivers (vendor_ws/, pinned commits), Nav2, RTAB-Map, robot_localization, and the
# user in the dialout group for the serial ports of the base (ttyTHS1) and the lidar (ttyUSB0).  Nothing is started.
fetch_commit() {  # fetch_commit REPO COMMIT DIR: the sources of one commit, shallow
    local repo="$1" commit="$2" dir="$3"
    if [ -d "$dir/.git" ] && [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null)" = "$commit" ]; then
        ok "$(basename "$dir") ${commit:0:7} sources"
    else
        act "$(basename "$dir") ${commit:0:7} fetched from $repo" sh -c \
            "rm -rf '$dir' && mkdir -p '$dir' && cd '$dir' && git init -q && git remote add origin '$repo' \
             && git fetch -q --depth 1 origin '$commit' && git -c advice.detachedHead=false checkout -q FETCH_HEAD"
    fi
}

motion_stack() {
    step "motion stack (stage 3; installed, not started)"
    local stamp="$ORBBEC_WS/install/.cognitus-motion" patch="$REPO/deploy/patches/limo_base.patch"
    local want="$LIMO_COMMIT $YDLIDAR_DRIVER_COMMIT $YDLIDAR_SDK_COMMIT $(sha256sum "$patch" | cut -c1-16)"
    local sdk="$ORBBEC_WS/ydlidar_sdk" missing=() p
    for p in "${MOTION_APT[@]}"; do apt_installed "$p" || missing+=("$p"); done
    if [ ${#missing[@]} -gt 0 ]; then
        if [ "$DRY_RUN" = 0 ] && as_root apt-get -s install "${missing[@]}" | grep '^Remv' >/dev/null; then
            die "installing ${missing[*]} would remove packages (apt-get -s install shows them); not continuing"
        fi
        act "motion packages installed: ${missing[*]}" as_root env DEBIAN_FRONTEND=noninteractive \
            apt-get install -y --no-install-recommends "${missing[@]}"
    else
        ok "Nav2, RTAB-Map, robot_localization"
    fi
    if [ -f "$stamp" ] && [ "$(cat "$stamp")" = "$want" ] && [ -f "$ORBBEC_WS/install/limo_base/share/limo_base/package.xml" ]; then
        ok "limo_base, ydlidar_ros2_driver built in ${ORBBEC_WS#"$REPO"/}"
    else
        fetch_commit "$LIMO_REPO" "$LIMO_COMMIT" "$ORBBEC_WS/src/limo_ros2"
        # AgileX's driver: in its Ackermann mode it divided by the angular velocity (the zero command became a NaN
        # steering angle), it sent imu_link on /tf_static with every IMU sample (100 Hz), it aborted at every stop
        # (its serial read thread waited for a byte forever and was never joined), and the base kept its last command
        # for as long as no other came; the patch steers straight when standing still or driving straight, leaves
        # imu_link to the motion launch, ends the read thread cleanly, and stops the base once no command came for
        # the profile's command_timeout
        if git -C "$ORBBEC_WS/src/limo_ros2" apply --reverse --check "$patch" 2>/dev/null; then
            ok "limo_base patched (Ackermann zero command, no imu_link flood, clean stop, command timeout)"
        else
            [ "$DRY_RUN" = 1 ] || git -C "$ORBBEC_WS/src/limo_ros2" checkout -q -- . 2>/dev/null || true  # older patch
            act "limo_base patched (Ackermann zero command, no imu_link flood, clean stop, command timeout)" \
                git -C "$ORBBEC_WS/src/limo_ros2" apply "$patch"
        fi
        fetch_commit "$YDLIDAR_DRIVER_REPO" "$YDLIDAR_DRIVER_COMMIT" "$ORBBEC_WS/src/ydlidar_ros2_driver"
        fetch_commit "$YDLIDAR_SDK_REPO" "$YDLIDAR_SDK_COMMIT" "$ORBBEC_WS/sdk_src/YDLidar-SDK"
        # only the driver and its messages: AgileX's other packages (description, simulation) need Gazebo, RViz and
        # friends
        for p in "$ORBBEC_WS"/src/limo_ros2/*/; do
            case "$(basename "$p")" in limo_base|limo_msgs) continue ;; esac
            [ -f "$p/package.xml" ] && { [ "$DRY_RUN" = 1 ] || touch "$p/COLCON_IGNORE"; }
        done
        act "YDLidar-SDK built and installed in ${sdk#"$REPO"/}" sh -c \
            "cmake -S '$ORBBEC_WS/sdk_src/YDLidar-SDK' -B '$ORBBEC_WS/sdk_build' -DCMAKE_BUILD_TYPE=Release \
             -DCMAKE_INSTALL_PREFIX='$sdk' -DBUILD_SHARED_LIBS=OFF >/dev/null && cmake --build '$ORBBEC_WS/sdk_build' \
             -j\"\$(nproc)\" && cmake --install '$ORBBEC_WS/sdk_build' >/dev/null"
        # the SDK's CMake package leaves its library directory empty (it expects /usr/local): LIBRARY_PATH points the
        # linker at the copy in vendor_ws; a failed earlier build's cache is cleared first
        act "limo_base, limo_msgs, ydlidar_ros2_driver built" with_ros sh -c \
            "cd '$ORBBEC_WS' && rm -rf build/limo_msgs build/limo_base build/ydlidar_ros2_driver \
             && CMAKE_PREFIX_PATH='$sdk':\$CMAKE_PREFIX_PATH LIBRARY_PATH='$sdk/lib' colcon build --base-paths src \
             --packages-select limo_msgs limo_base ydlidar_ros2_driver --event-handlers desktop_notification- \
             --cmake-args -DCMAKE_BUILD_TYPE=Release"
        [ "$DRY_RUN" = 1 ] || echo "$want" > "$stamp"
        CHANGED=1
    fi
    if id -nG "$USER" | tr ' ' '\n' | grep -x dialout >/dev/null; then
        ok "$USER may open the serial ports (dialout)"
    else
        act "$USER added to dialout (the base and lidar serial ports; effective at the next login)" \
            as_root usermod -aG dialout "$USER"
    fi
}

# ---------------------------------------------------------------------------------------------------------- ROS 2
# The unit tests of the sources just built, before any service is restarted (a failing test stops the install; the
# tests run here, not on a CI service): run once per change of the sources, of the measurement tools whose tests
# `make test` runs too (the Makefile's TOOL_TESTS), of the Makefile (which tests run), of the models (a test speaks
# with the Piper voice) or of the Python packages; on a failure the build that failed is taken out again (the one
# before it, kept by workspace(), is put back), so a node respawn, a motion start or the next boot never runs untested
# code, and the next run builds and tests again.
unit_tests() {
    step "unit tests"
    local built="$REPO/install/.cognitus-src.sha256" stamp="$REPO/install/.cognitus-tests.sha256" want
    want="$(cd "$REPO" && { cat "$built" requirements-robot.txt constraints-robot.txt Makefile models/manifest.json \
            2>/dev/null; find tools/srm_v4 -type f ! -path '*/__pycache__/*' ! -name '*.pyc' -print0 \
                | sort -z | xargs -0 sha256sum; } | sha256sum | cut -d' ' -f1)"
    if [ -f "$built" ] && [ -f "$stamp" ] && [ "$(cat "$stamp")" = "$want" ]; then
        ok "unit tests passed for the current sources and packages"
        rm -rf "$REPO/install.previous"
        return
    fi
    if [ "$DRY_RUN" = 1 ]; then
        plan "unit tests of the current sources (make test)"
        return
    fi
    printf '    $ make test\n'
    if with_ros bash -c ". '$REPO/install/setup.bash' && cd '$REPO' && make test PY='$PY'" >>"$LOG" 2>&1; then
        echo "$want" > "$stamp"
        rm -rf "$REPO/install.previous"
        did "unit tests passed: $(grep -Eo '[0-9]+ passed' "$LOG" | tail -1)"
    else
        rm -f "$built" "$stamp"
        restore_tested                                      # the last tested build runs on
        die "unit tests failed (see $LOG): the build that failed is not used (the last tested one runs on where there" \
            "is one); fix the code and run the installer again"
    fi
}

workspace() {
    step "ROS 2 workspace"
    local packages=(cognitus_integration cognitus_motion) stamp="$REPO/install/.cognitus-src.sha256" want
    [ "$CONSOLE" = 1 ] && packages+=(cognitus_console)
    want="$(cd "$REPO" && { echo "${packages[*]}"; find src -type f ! -path '*/__pycache__/*' ! -name '*.pyc' -print0 \
            | sort -z | xargs -0 sha256sum; } | sha256sum | cut -d' ' -f1)"
    if [ -f "$REPO/install/setup.bash" ] && [ -f "$stamp" ] && [ "$(cat "$stamp")" = "$want" ]; then
        ok "${packages[*]} built from the current sources"
    else
        # the tested build is kept (22 MB) until the new one has passed its tests (unit_tests); from here on install/
        # is untested, and a failed build or an interruption puts the kept one back (restore_tested)
        if [ "$DRY_RUN" = 0 ] && [ -f "$REPO/install/.cognitus-tests.sha256" ]; then
            rm -rf "$REPO/install.previous" && cp -a "$REPO/install" "$REPO/install.previous"
            rm -f "$REPO/install/.cognitus-tests.sha256"
        fi
        act "built ${packages[*]} and their dependencies" with_ros sh -c \
            "cd '$REPO' && colcon build --base-paths src --packages-up-to ${packages[*]} \
                --event-handlers desktop_notification-"
        [ "$DRY_RUN" = 1 ] || echo "$want" > "$stamp"
        CHANGED=1
    fi
}

# ---------------------------------------------------------------------------------------------------------- demo data
demo_data() {
    step "demo data"
    if [ "$DEMO_DATA" = 0 ]; then
        ok "not requested (--with-demo-data)"; return
    fi
    local scene sequence archive
    while read -r scene sequence archive; do
        if [ -f "$REPO/$sequence/meta.json" ]; then
            ok "$scene ($sequence)"
        else
            act "$scene fetched from $archive on the NYU server into $sequence" env PYTHONPATH="$REPO/src/cognitus_sim" \
                "$PY" -m cognitus_sim.nyu_raw "$archive" --scene "$scene" --fps 0 --out "$REPO/$(dirname "$sequence")"
        fi
    done < <(python3 - "$REPO"/src/cognitus_sim/scenarios/*.yaml <<'EOF'
import sys, yaml
for path in sys.argv[1:]:
    scenario = yaml.safe_load(open(path))
    print(scenario["scene"], scenario["sequence"], scenario["source_zip"])
EOF
)
}

# ---------------------------------------------------------------------------------------------------------- autostart
# render TEMPLATE: TEMPLATE with @REPO@ and @USER@ replaced
render() { sed -e "s|@REPO@|$REPO|g" -e "s|@USER@|$USER|g" "$1"; }

# install_rendered TEMPLATE TARGET [MODE]: write the rendered TEMPLATE (as root when TARGET is outside the user's
# files, with MODE, default 644); returns 0 when TARGET changed
install_rendered() {
    local rendered mode="${3:-644}"
    rendered="$(render "$1")"
    if [ -f "$2" ] && [ "$(if [ -r "$2" ]; then cat "$2"; else as_root cat "$2" 2>/dev/null; fi)" = "$rendered" ]; then
        ok "$2"; return 1
    fi
    if [ "$DRY_RUN" = 1 ]; then
        plan "$2 from ${1#"$REPO"/}"
    elif [ -w "$(dirname "$2")" ] || { mkdir -p "$(dirname "$2")" 2>/dev/null && [ -w "$(dirname "$2")" ]; }; then
        printf '%s\n' "$rendered" > "$2"; chmod "$mode" "$2"; did "$2 from ${1#"$REPO"/}"
    else
        printf '%s\n' "$rendered" | as_root install -D -m "$mode" /dev/stdin "$2"; did "$2 from ${1#"$REPO"/}"
    fi
    return 0
}

# The files the services read straight from the checkout as they start, not built into install/: the stack's start
# script with its environment, audio and DDS profile (STACK_START_FILES), and the kiosk's script and manager
# (KIOSK_START_FILES).  A change of them restarts the services that read them, as a change of the build does;
# otherwise a git pull and an install left the old ones running.  Each set has its own stamp, so a change of the
# stack's start files leaves the kiosk (a system unit) as it runs.
STACK_START_FILES=(scripts/run_stack.sh deploy/fastdds.xml)
KIOSK_START_FILES=(scripts/kiosk.sh src/cognitus_console/cognitus_console/kiosk.py)
start_files_changed() {    # <stamp name> <files...>: 0 when the files differ from the stamp (written unless --dry-run)
    local stamp="$REPO/install/.cognitus-$1.sha256" want
    shift
    want="$(cd "$REPO" && sha256sum "$@" | sha256sum | cut -d' ' -f1)"
    [ -f "$stamp" ] && [ "$(cat "$stamp")" = "$want" ] && return 1
    [ "$DRY_RUN" = 1 ] || echo "$want" > "$stamp"
    return 0
}
runtime_files() {
    step "files the services read as they start"
    if start_files_changed stack-start "${STACK_START_FILES[@]}"; then
        CHANGED=1
        if [ "$DRY_RUN" = 1 ]; then plan "the stack's services restarted with their changed start files"
        else did "${STACK_START_FILES[*]} changed: the stack's services restart with them"; fi
    else
        ok "${STACK_START_FILES[*]}: as the stack's services started with them"
    fi
    if start_files_changed kiosk-start "${KIOSK_START_FILES[@]}"; then
        KIOSK_CHANGED=1
        if [ "$DRY_RUN" = 1 ]; then plan "the kiosk restarted with its changed start files"
        else did "${KIOSK_START_FILES[*]} changed: the kiosk restarts with them"; fi
    else
        ok "${KIOSK_START_FILES[*]}: as the kiosk started with them"
    fi
}

autostart() {
    step "autostart"
    if [ "$AUTOSTART" = 0 ]; then
        ok "not requested (--no-autostart)"; return
    fi
    local units=(cognitus-stack.service) unit units_changed=0
    [ "$CONSOLE" = 1 ] && units+=(cognitus-console.service)
    [ "$CONSOLE" = 1 ] || warn "src/cognitus_console not in this tree: no Console server and no kiosk"
    for unit in "${units[@]}"; do
        install_rendered "$REPO/deploy/systemd/$unit" "$UNIT_DIR/$unit" && units_changed=1
    done
    # motion is installed but never enabled: it runs only when started (scripts/motion.sh)
    install_rendered "$REPO/deploy/systemd/cognitus-motion.service" "$UNIT_DIR/cognitus-motion.service" && units_changed=1
    [ "$units_changed" = 1 ] && act "systemd user units reloaded" user_systemctl daemon-reload
    for unit in "${units[@]}"; do
        if user_systemctl is-enabled --quiet "$unit" 2>/dev/null; then
            ok "$unit enabled"
        else
            act "$unit enabled at boot" user_systemctl enable "$unit"
        fi
    done
    if [ "$(loginctl show-user "$USER" -p Linger --value 2>/dev/null)" = yes ]; then
        ok "linger on for $USER (the units start at boot without a login)"
    else
        act "linger on for $USER (the units start at boot without a login)" as_root loginctl enable-linger "$USER"
    fi
    # (re)start what changed; leave running services alone otherwise
    for unit in "${units[@]}"; do
        if [ "$units_changed" = 0 ] && [ "$CHANGED" = 0 ] && user_systemctl is-active --quiet "$unit"; then
            ok "$unit running"
        else
            act "$unit (re)started" user_systemctl restart "$unit"
        fi
    done
}

# ---------------------------------------------------------------------------------------------------------- screen
# The robot screen shows the COGNITUS Console in a kiosk (cog on the display, scripts/kiosk.sh, system unit
# cognitus-kiosk) instead of the desktop, which is installed but opens only on demand (the Console's Desktop button,
# scripts/screen.sh; a COGNITUS Console launcher on the desktop goes back).  The screen never blanks, dims, locks or
# sleeps by itself; the kiosk turns it off after five minutes with the robot asleep (cognitus_console/kiosk.py).
gdm_setting() {  # gdm_setting KEY VALUE: set KEY in the [daemon] section of GDM's custom.conf
    as_root python3 - "$GDM_CONF" "$1" "$2" <<'PY'
import re, sys
path, key, value = sys.argv[1:]
lines, out, section, done = open(path).read().splitlines(), [], None, False
for line in lines:
    if re.match(r"\s*\[", line):
        if section == "daemon" and not done:
            out.append("%s=%s" % (key, value)); done = True
        section = line.strip()[1:-1]
    elif section == "daemon" and re.match(r"\s*#?\s*%s\s*=" % re.escape(key), line):
        if not done:
            out.append("%s=%s" % (key, value)); done = True
        continue
    out.append(line)
if not done:
    if section != "daemon":
        out.append("[daemon]")
    out.append("%s=%s" % (key, value))
open(path, "w").write("\n".join(out) + "\n")
PY
}

screen() {
    step "robot screen"
    if [ "$AUTOSTART" = 0 ] || [ "$CONSOLE" = 0 ]; then
        ok "not requested (--no-autostart) or no Console in this tree"; return
    fi
    local changed=0 key value
    # never blank, dim, lock or sleep: a system dconf policy (locked keys) and masked sleep targets (lean_system)
    if ! grep -qs '^system-db:local$' "$DCONF_PROFILE"; then
        act "dconf profile reads the system settings ($DCONF_PROFILE)" as_root sh -c \
            "mkdir -p '$(dirname "$DCONF_PROFILE")' && { [ -s '$DCONF_PROFILE' ] || echo 'user-db:user' > '$DCONF_PROFILE'; } \
             && echo 'system-db:local' >> '$DCONF_PROFILE'"
        changed=1
    else
        ok "$DCONF_PROFILE reads the system settings"
    fi
    install_rendered "$REPO/deploy/dconf/00-cognitus-screen" "$DCONF_SETTINGS" && changed=1
    install_rendered "$REPO/deploy/dconf/00-cognitus-screen.locks" "$DCONF_LOCKS" && changed=1
    [ "$changed" = 1 ] && act "dconf databases updated" as_root dconf update
    # the desktop logs in without a password whenever it is opened (GDM's automatic login acts only on its first
    # start after boot; the timed login with no delay acts every time)
    for key in AutomaticLoginEnable=true AutomaticLogin="$USER" TimedLoginEnable=true TimedLogin="$USER" \
               TimedLoginDelay=0; do
        value="${key#*=}"; key="${key%%=*}"
        if grep -qx "$key=$value" "$GDM_CONF" 2>/dev/null; then
            ok "GDM $key=$value"
        else
            act "GDM $key=$value ($GDM_CONF)" gdm_setting "$key" "$value"
        fi
    done
    # the kiosk unit, the switch between kiosk and desktop (scripts/screen.sh, allowed without a password), the way back
    install_rendered "$REPO/deploy/systemd/cognitus-kiosk.service" "$KIOSK_UNIT" && \
        act "systemd units reloaded" as_root systemctl daemon-reload
    # the sudo rule (root-only file): in place when both switches are allowed without a password and the rule written
    # last time is the current one (its sha256 kept in the user's state folder); checked by visudo before it is written
    local rule_sha rule_stamp="${XDG_STATE_HOME:-$HOME/.local/state}/cognitus/sudoers.sha256"
    rule_sha="$(render "$REPO/deploy/sudoers/cognitus-screen" | sha256sum | cut -d' ' -f1)"
    if sudo -n -l /usr/bin/systemctl start gdm.service >/dev/null 2>&1 \
       && sudo -n -l /usr/bin/systemctl start cognitus-kiosk.service >/dev/null 2>&1 \
       && [ "$(cat "$rule_stamp" 2>/dev/null)" = "$rule_sha" ]; then
        ok "$SUDOERS_FILE"
    elif [ "$DRY_RUN" = 1 ]; then
        plan "$SUDOERS_FILE from deploy/sudoers/cognitus-screen"
    else
        render "$REPO/deploy/sudoers/cognitus-screen" | as_root visudo -cq -f /dev/stdin \
            || die "deploy/sudoers/cognitus-screen does not pass visudo"
        render "$REPO/deploy/sudoers/cognitus-screen" | as_root install -m 440 /dev/stdin "$SUDOERS_FILE"
        mkdir -p "$(dirname "$rule_stamp")" && echo "$rule_sha" > "$rule_stamp"
        did "$SUDOERS_FILE from deploy/sudoers/cognitus-screen"
    fi
    install_rendered "$REPO/deploy/applications/cognitus-console.desktop" \
        "$HOME/.local/share/applications/cognitus-console.desktop" || true
    # boot into the kiosk; the desktop starts only when asked for
    # Ubuntu starts the desktop through the display-manager.service link to gdm3 (gdm itself is a static unit)
    if [ -e /etc/systemd/system/display-manager.service ]; then
        act "desktop (gdm) not started at boot" as_root rm -f /etc/systemd/system/display-manager.service
    else
        ok "desktop (gdm) not started at boot"
    fi
    if systemctl is-enabled --quiet cognitus-kiosk.service 2>/dev/null; then
        ok "cognitus-kiosk enabled at boot"
    else
        act "cognitus-kiosk enabled at boot" as_root systemctl enable cognitus-kiosk.service
    fi
    if systemctl is-active --quiet cognitus-kiosk.service && [ "$KIOSK_CHANGED" = 1 ]; then
        act "Console kiosk restarted with its changed files" as_root systemctl restart cognitus-kiosk.service
    elif systemctl is-active --quiet cognitus-kiosk.service; then
        ok "Console kiosk on the robot screen"
    else
        act "Console kiosk on the robot screen (the desktop, if open, closes)" as_root systemctl start cognitus-kiosk.service
    fi
}

# ---------------------------------------------------------------------------------------------------------- lean system
# Background services and automatic package activity a robot does not use (SYSTEM_SERVICES_OFF, SYSTEM_MASKED), the
# desktop session's calendar, mail and indexing helpers, and the passwordless logins JetPack's default user setup puts
# on the serial consoles.  Everything stays installed and can be turned back on with systemctl.
lean_system() {
    step "lean system"
    if [ "$AUTOSTART" = 0 ]; then
        ok "not requested (--no-autostart)"; return
    fi
    local unit file state
    for unit in "${SYSTEM_SERVICES_OFF[@]}"; do
        state="$(systemctl is-enabled "$unit" 2>/dev/null || true)"
        case "$state" in
            ""|disabled|masked|static|not-found) ok "$unit off" ;;
            *) act "$unit off" as_root systemctl disable --now "$unit" ;;
        esac
    done
    for unit in "${SYSTEM_MASKED[@]}"; do
        state="$(systemctl is-enabled "$unit" 2>/dev/null || true)"
        case "$state" in
            masked|"") ok "$unit masked" ;;
            *) act "$unit masked" as_root systemctl mask --now "$unit" ;;
        esac
    done
    for unit in "${USER_MASKED[@]}"; do
        if [ "$(user_systemctl is-enabled "$unit" 2>/dev/null || true)" = masked ]; then
            ok "user $unit masked"
        else
            act "user $unit masked" user_systemctl mask --now "$unit"
        fi
    done
    for file in "${DESKTOP_AUTOSTART_OFF[@]}"; do
        if [ ! -f "/etc/xdg/autostart/$file" ] || grep -qsx 'Hidden=true' "$AUTOSTART_DIR/$file"; then
            ok "desktop autostart $file off"
        else
            act "desktop autostart $file off" sh -c \
                "mkdir -p '$AUTOSTART_DIR' && printf '[Desktop Entry]\nHidden=true\n' > '$AUTOSTART_DIR/$file'"
        fi
    done
    for file in /etc/systemd/system/serial-getty@*.service.d/autologin.conf; do
        [ -e "$file" ] || continue
        act "passwordless login removed from $(basename "$(dirname "$file")" .service.d)" as_root rm -f "$file"
    done
}

# ---------------------------------------------------------------------------------------------------------- summary
summary() {
    local line status step detail counts
    printf '\n================================ COGNITUS install summary ================================\n'
    for line in "${SUMMARY[@]}"; do
        IFS='|' read -r status step detail <<< "$line"
        case "$status" in done|plan|warn) printf '  %-5s %-17s %s\n' "$status" "$step" "$detail" ;; esac
    done
    counts="$(printf '%s\n' "${SUMMARY[@]}" | cut -d'|' -f1 | sort | uniq -c | awk '{printf "%s %s, ", $1, $2}')"
    printf '  checks: %s\n' "${counts%, }"
    if [ "$DRY_RUN" = 1 ]; then
        printf '  dry run: nothing was changed.\n'
    elif ! printf '%s\n' "${SUMMARY[@]}" | grep '^done|' >/dev/null; then
        printf '  Everything was already in place: nothing downloaded, built or changed.\n'
    fi
    if [ "$DRY_RUN" = 0 ]; then
        printf '\n  Robot screen / LAN : %s (http://%s:8080/)\n' "$CONSOLE_URL" "$(hostname -I 2>/dev/null | awk '{print $1}')"
        printf '  Stack logs         : journalctl --user-unit cognitus-stack -f   (Console: --user-unit cognitus-console)\n'
        printf '  Health check       : make robot-doctor PY=venv/bin/python\n'
        printf '  The robot does not drive: no base, motor or navigation driver runs and nothing publishes cmd_vel.\n'
    fi
    printf '  Log: %s\n' "$LOG"
}

main() {
    MAIN_PID="$BASHPID"
    trap 'on_error $LINENO' ERR
    trap 'on_exit $?' EXIT
    trap on_signal INT TERM
    trap '' HUP                      # an ssh drop does not cut a build in half: the install goes on (install.log)
    printf '\n######## %s  scripts/install.sh %s\n' "$(date '+%F %T')" "$*"
    preflight
    system_packages
    cusparselt
    ros_humble
    network_buffers
    shell_settings
    python_env
    speech_gpu
    models
    engine
    name_index
    ollama_llm
    camera_driver
    motion_stack
    workspace
    unit_tests
    demo_data
    runtime_files
    autostart
    resume_services                  # what the install stopped and autostart did not start (--no-autostart)
    screen
    lean_system
    summary
}

touch "$LOG"
# the log keeps being written whatever stops the install (the writer ignores Ctrl-C, a hangup and a TERM: it ends
# with main, which reports and undoes what it must first)
main "$@" 2>&1 | ( trap '' INT HUP TERM; exec tee -a "$LOG" )
exit "${PIPESTATUS[0]}"
