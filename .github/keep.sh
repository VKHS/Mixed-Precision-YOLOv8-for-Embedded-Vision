#!/usr/bin/env bash
# Results of a run -> branch "runs" of this repository, one folder per job, so that they can be read with git as well as from the artifacts of the run.
#   .github/keep.sh <folder> <file> ...
set -euo pipefail
folder=$1; shift
tmp=$(mktemp -d)
git config --global user.name "Abdolvahab Khalili Sadaghiani"
git config --global user.email "32028020+VKHS@users.noreply.github.com"
url="https://x-access-token:${GH_TOKEN}@github.com/${GITHUB_REPOSITORY}"
for attempt in 1 2 3 4 5 6 7 8; do
  rm -rf "$tmp/r"
  if ! git clone -q --depth 1 --branch runs "$url" "$tmp/r" 2> /dev/null; then
    git init -q -b runs "$tmp/r"; git -C "$tmp/r" remote add origin "$url"
  fi
  mkdir -p "$tmp/r/$folder"
  for f in "$@"; do [ -e "$f" ] && cp -r "$f" "$tmp/r/$folder/"; done
  git -C "$tmp/r" add -A
  git -C "$tmp/r" commit -q -m "$folder" || exit 0
  git -C "$tmp/r" push -q origin runs && exit 0
  sleep $((RANDOM % 20 + 3))                                   # another job was faster
done
exit 1
