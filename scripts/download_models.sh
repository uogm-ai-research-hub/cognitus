#!/usr/bin/env bash
# Fetch the model files COGNITUS needs into ./models, as listed in models/manifest.json (the single source of truth:
# official source, sha256, size, destination).  A file already present with the listed sha256 is never fetched again;
# a missing or different file is downloaded next to its destination and moved into place only after its sha256
# matches.  Archives (the Piper binary) are unpacked into their folder and their verified sha256 is recorded there.
#
#   scripts/download_models.sh                    every group of the manifest
#   scripts/download_models.sh --group core       the robot stack only (what scripts/install.sh fetches)
#   scripts/download_models.sh --dry-run          report what is present and what would be fetched
#
# The language model is pulled by Ollama (scripts/install.sh on the robot, `make models` for the PC containers).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS="${MODELS:-$REPO/models}"
MANIFEST="$REPO/models/manifest.json"
GROUP=all
DRY_RUN=0

usage() { sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
    case "$1" in
        --group) GROUP="${2:?--group needs a group of the manifest (core) or all}"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

# One tab-separated line per entry of this group and machine: dest, sha256, size, url, strip_components (-1 = plain
# file), provided file (archives), name.
entries() {
    python3 - "$MANIFEST" "$GROUP" "$(uname -m)" <<'EOF'
import json, sys
manifest, group, arch = sys.argv[1:]
for f in json.load(open(manifest))["files"]:
    if group != "all" and f["group"] != group or f.get("arch", arch) != arch:
        continue
    unpack = f.get("unpack") or {}
    print("\t".join([f["dest"], f["sha256"], str(f["size"]), f["url"], str(unpack.get("strip_components", -1)),
                     unpack.get("provides", ""), f["name"]]))
EOF
}

sha256_of() { sha256sum "$1" | cut -d' ' -f1; }

# file_ok PATH SHA SIZE: the file exists with this size and sha256 (size first: a cheap reject)
file_ok() {
    [ -f "$1" ] && [ "$(stat -c %s "$1")" = "$3" ] && [ "$(sha256_of "$1")" = "$2" ]
}

# archive_ok DIR SHA PROVIDES: the archive with this sha256 was unpacked into DIR and the file it provides is there
archive_ok() {
    [ -x "$1/$3" ] && [ -f "$1/.archive.sha256" ] && [ "$(cat "$1/.archive.sha256")" = "$2" ]
}

# fetch URL OUT SHA: download to OUT.part, check the sha256, then move to OUT
fetch() {
    local url="$1" out="$2" sha="$3"
    mkdir -p "$(dirname "$out")"
    local progress=-sS
    [ -t 2 ] && progress=--progress-bar   # a bar on a terminal, quiet in logs
    curl -fL --retry 3 --retry-delay 5 "$progress" -o "$out.part" "$url"
    local got
    got="$(sha256_of "$out.part")"
    if [ "$got" != "$sha" ]; then
        rm -f "$out.part"
        echo "  FAIL    $url: sha256 $got, expected $sha" >&2
        return 1
    fi
    mv -f "$out.part" "$out"
}

list="$(entries)"
present=0 fetched=0 planned=0
while IFS=$'\t' read -r dest sha size url strip provides name; do
    [ -n "$dest" ] || continue
    target="$MODELS/$dest"
    if [ "$strip" = "-1" ]; then
        if file_ok "$target" "$sha" "$size"; then
            echo "  ok      $dest (sha256 verified)"; present=$((present + 1)); continue
        fi
    elif archive_ok "$target" "$sha" "$provides"; then
        echo "  ok      $dest/$provides (archive sha256 recorded)"; present=$((present + 1)); continue
    fi
    if [ "$DRY_RUN" = 1 ]; then
        echo "  fetch   $dest  <- $url ($((size / 1048576)) MiB)  [dry run]"; planned=$((planned + 1)); continue
    fi
    echo "  fetch   $dest  <- $url ($((size / 1048576)) MiB): $name"
    if [ "$strip" = "-1" ]; then
        fetch "$url" "$target" "$sha"
    else
        archive="$MODELS/.$(basename "$url")"
        fetch "$url" "$archive" "$sha"
        mkdir -p "$target"
        tar -xzf "$archive" -C "$target" --strip-components="$strip"
        rm -f "$archive"
        echo "$sha" > "$target/.archive.sha256"
    fi
    fetched=$((fetched + 1))
done <<< "$list"

if [ "$DRY_RUN" = 1 ]; then
    echo "models: $present present and verified, $planned to fetch (group $GROUP, $(uname -m))"
else
    echo "models: $present present and verified, $fetched fetched (group $GROUP, $(uname -m)) in $MODELS"
fi
