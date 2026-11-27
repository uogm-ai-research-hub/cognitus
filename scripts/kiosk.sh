#!/usr/bin/env bash
# Robot screen: the COGNITUS Console fullscreen in cog (WPE WebKit) drawing on the display directly (DRM/KMS), with
# touch and keyboard through libinput.  Run by the system unit cognitus-kiosk (deploy/systemd/cognitus-kiosk.service)
# in a login session of the robot's user on tty7.  cognitus_console/kiosk.py waits for the Console server, shows the
# page, and turns the screen off after five minutes with the robot asleep and the screen untouched (a touch or an
# activation turns it on).  The desktop is not running meanwhile (scripts/screen.sh switches between the two).
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
URL="${COGNITUS_CONSOLE_URL:-http://localhost:8080/?layout=robot}"
# Ubuntu's cog looks for its platform modules relative to the working directory unless told where they are
export COG_MODULEDIR="${COG_MODULEDIR:-/usr/lib/aarch64-linux-gnu/cog/modules}"

exec /usr/bin/python3 "$REPO/src/cognitus_console/cognitus_console/kiosk.py" "$URL"
