#!/usr/bin/env bash
# What a release contains: y8mix-board.zip, everything that a PYNQ-Z2 needs and nothing else, and y8mix-overlays.zip with the .bit and .hwh files alone.
#   scripts/package.sh [folder]            # default: build/release
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-build/release}
rm -rf "$out" && mkdir -p "$out/y8mix/overlay" "$out/y8mix/results" "$out/y8mix/data"
git ls-files -z LICENSE README.md requirements.txt pynq y8mix ps weights data/README.md results/overlay_build.json overlay/*.bit overlay/*.hwh | xargs -0 cp --parents -t "$out/y8mix"
out=$(realpath "$out")
(cd "$out" && python3 -m zipfile -c y8mix-board.zip y8mix)
(cd "$out/y8mix/overlay" && python3 -m zipfile -c "$out/y8mix-overlays.zip" *.bit *.hwh)
rm -rf "$out/y8mix"
ls -l "$out"
