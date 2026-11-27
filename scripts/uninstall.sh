#!/usr/bin/env bash
# Undo scripts/install.sh on the robot: stop and remove the systemd user units, the Console kiosk (the desktop starts
# at boot again), the screen switch and its sudo rule, the screen settings, the user's linger, the network-buffer
# setting and the COGNITUS drop-in of the Ollama service.  The venv, the camera driver build and the downloaded models stay unless asked for, so a later install
# does not fetch or build them again.  System packages, ROS 2 Humble, cuSPARSELt and Ollama (shared system software)
# stay installed, and so do the lean-system settings (background services stay off: systemctl enable/unmask them);
# remove Ollama with its own instructions if wanted.
#
#   scripts/uninstall.sh                     units, kiosk, screen switch and settings, linger, sysctl setting
#   scripts/uninstall.sh --venv              also the Python environment (venv/)
#   scripts/uninstall.sh --models            also the downloaded models and the detector engine (what git tracks in
#                                            models/ stays: the manifest and the robot's wake-word models)
#   scripts/uninstall.sh --purge             all of the above, plus the ROS 2 workspace build, the camera driver
#                                            workspace (vendor_ws/) and install.log
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
LAUNCHER="$HOME/.local/share/applications/cognitus-console.desktop"
KIOSK_UNIT=/etc/systemd/system/cognitus-kiosk.service
ROOT_FILES=(/etc/sudoers.d/cognitus-screen /etc/dconf/db/local.d/00-cognitus-screen
            /etc/dconf/db/local.d/locks/00-cognitus-screen)
SYSCTL_FILE=/etc/sysctl.d/60-cognitus.conf
OLLAMA_DROPIN=/etc/systemd/system/ollama.service.d/cognitus.conf
UNITS=(cognitus-motion.service cognitus-console.service cognitus-stack.service)
VENV=0 MODELS=0 PURGE=0
while [ $# -gt 0 ]; do
    case "$1" in
        --venv) VENV=1 ;;
        --models) MODELS=1 ;;
        --purge) VENV=1; MODELS=1; PURGE=1 ;;
        -h|--help) sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
    esac
    shift
done

as_root() {
    if [ "$(id -u)" = 0 ]; then "$@"
    elif [ -n "${SUDO_ASKPASS:-}" ]; then sudo -A "$@"
    else sudo "$@"; fi
}
removed() { printf '  removed  %s\n' "$*"; }

for unit in "${UNITS[@]}"; do
    if [ -f "$UNIT_DIR/$unit" ]; then
        systemctl --user disable --now "$unit" 2>/dev/null || true
        rm -f "$UNIT_DIR/$unit"
        removed "$unit"
    fi
done
systemctl --user daemon-reload 2>/dev/null || true
if [ -f "$KIOSK_UNIT" ]; then
    # the desktop comes back at boot (Ubuntu's display-manager.service link to gdm3), and now in place of the kiosk
    as_root ln -sf /lib/systemd/system/gdm3.service /etc/systemd/system/display-manager.service
    as_root systemctl disable --now cognitus-kiosk.service || true
    as_root rm -f "$KIOSK_UNIT"
    as_root systemctl daemon-reload
    as_root systemctl start gdm.service
    removed "Console kiosk ($KIOSK_UNIT); the desktop starts at boot again"
fi
for file in "${ROOT_FILES[@]}"; do
    if [ -f "$file" ]; then as_root rm -f "$file"; removed "$file"; fi
done
if command -v dconf >/dev/null; then as_root dconf update; fi
if [ -f "$LAUNCHER" ]; then rm -f "$LAUNCHER"; removed "$LAUNCHER"; fi
if grep -q "^# >>> COGNITUS (scripts/install.sh)" "$HOME/.bashrc" 2>/dev/null; then
    sed -i '/^# >>> COGNITUS (scripts\/install.sh)/,/^# <<< COGNITUS <<<$/d' "$HOME/.bashrc"
    removed "the COGNITUS block of ~/.bashrc (ROS_LOCALHOST_ONLY)"
fi
if [ "$(loginctl show-user "$USER" -p Linger --value 2>/dev/null)" = yes ]; then
    as_root loginctl disable-linger "$USER"; removed "linger of $USER"
fi
if [ -f "$SYSCTL_FILE" ]; then
    as_root rm -f "$SYSCTL_FILE"; removed "$SYSCTL_FILE (back to the system default at the next boot)"
fi
if [ -f "$OLLAMA_DROPIN" ]; then
    as_root rm -f "$OLLAMA_DROPIN"
    as_root systemctl daemon-reload
    if systemctl is-active --quiet ollama 2>/dev/null; then as_root systemctl restart ollama; fi
    removed "$OLLAMA_DROPIN (Ollama runs with its own defaults again)"
fi
if [ "$VENV" = 1 ] && [ -d "$REPO/venv" ]; then rm -rf "$REPO/venv"; removed "$REPO/venv"; fi
if [ "$MODELS" = 1 ]; then
    # everything under models/ except what git tracks there (the manifest, the robot's own wake-word models)
    find "$REPO/models" -mindepth 1 -maxdepth 1 ! -name manifest.json ! -name wakeword -exec rm -rf {} +
    removed "downloaded models and the detector engine in $REPO/models"
fi
if [ "$PURGE" = 1 ]; then
    rm -rf "$REPO/build" "$REPO/install" "$REPO/install.previous" "$REPO/log" "$REPO/vendor_ws" "$REPO/install.log"
    removed "ROS 2 workspace build (build/, install/, log/), the camera driver workspace (vendor_ws/) and install.log"
fi
echo "COGNITUS autostart removed; reinstall with ./scripts/install.sh"
