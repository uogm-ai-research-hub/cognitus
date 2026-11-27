#!/usr/bin/env bash
# Start, stop or show COGNITUS motion (stage 3) on the robot: the systemd user unit cognitus-motion.service, never
# started at boot (deploy/systemd/cognitus-motion.service).
#
#   scripts/motion.sh start [--enabled] [--speed-scale S]   # the governor disabled unless --enabled; S of the limits
#                                                           # (default 1.0: the full limits, by design)
#   scripts/motion.sh stop                                  # every process stopped, at most 45 s
#   scripts/motion.sh status
#
# Robot safety: before the wheels may turn from a session, the operator is told and gives the go.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="$REPO/data/cognitus/motion.env"
UNIT=cognitus-motion.service

case "${1:-}" in
    start)
        shift
        enabled=false speed=1.0
        while [ $# -gt 0 ]; do
            case "$1" in
                --enabled) enabled=true ;;
                --speed-scale) speed="$2"; shift ;;
                *) echo "unknown option: $1" >&2; exit 2 ;;
            esac
            shift
        done
        python3 -c 'import sys; s = float(sys.argv[1]); sys.exit(0 if 0.0 < s <= 1.0 else 1)' "$speed" \
            || { echo "--speed-scale must be in (0, 1]" >&2; exit 2; }
        # a running unit keeps the settings it started with: a start would change nothing and say otherwise
        state="$(systemctl --user show -p ActiveState --value "$UNIT" 2>/dev/null || true)"
        case "$state" in
            active|activating|reloading|deactivating)
                echo "motion is $state with the settings it started with: scripts/motion.sh stop first" >&2
                exit 1 ;;
        esac
        mkdir -p "$(dirname "$ENV_FILE")"
        # this run's settings, read once: the unit removes the file as it starts (a bare restart runs disabled); a
        # start that fails leaves no settings behind for the next bare one
        trap 'rm -f "$ENV_FILE"' ERR
        printf 'COGNITUS_MOTION_ENABLED=%s\nCOGNITUS_SPEED_SCALE=%s\n' "$enabled" "$speed" > "$ENV_FILE"
        systemctl --user start "$UNIT"
        trap - ERR
        echo "motion started: governor $( [ "$enabled" = true ] && echo ENABLED || echo disabled ), speed scale $speed"
        ;;
    stop)
        systemctl --user stop "$UNIT"
        rm -f "$ENV_FILE"                       # a start that failed before it was read
        echo "motion stopped"
        ;;
    status)
        systemctl --user --no-pager status "$UNIT" | head -5 || true
        ;;
    *)
        sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'
        exit 2
        ;;
esac
