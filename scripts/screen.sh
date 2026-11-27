#!/usr/bin/env bash
# Switch the robot screen between the COGNITUS Console kiosk and the desktop:
#
#   scripts/screen.sh desktop    close the kiosk and open the desktop (logs in automatically)
#   scripts/screen.sh console    close the desktop and show the Console kiosk again
#   scripts/screen.sh status     print which one is on the screen
#
# The kiosk (cognitus-kiosk) and the desktop (gdm) exclude each other, so starting one stops the other; the robot's
# user may start either without a password (deploy/sudoers/cognitus-screen).  Used by the Console's Desktop button
# and by the desktop's COGNITUS Console launcher.
set -euo pipefail

case "${1:-status}" in
    desktop) exec sudo -n /usr/bin/systemctl start gdm.service ;;
    console) exec sudo -n /usr/bin/systemctl start cognitus-kiosk.service ;;
    status)
        if systemctl is-active --quiet cognitus-kiosk.service; then echo console
        elif systemctl is-active --quiet gdm.service; then echo desktop
        else echo none; fi ;;
    *) echo "usage: $0 desktop|console|status" >&2; exit 2 ;;
esac
