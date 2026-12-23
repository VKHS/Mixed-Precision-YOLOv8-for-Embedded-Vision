#!/usr/bin/env bash
# Everything behind the documents except training and place and route: tests, simulations, experiments, tables, figures. About an hour on two cores.
# Needs: Python with requirements.txt, g++, verilator, yosys; for the ARM code g++-arm-linux-gnueabihf and qemu-user; for its profile a QEMU with plugins
# (QEMU_ARM, ps/README.md); for the bitstreams the Project X-Ray database (PRJXRAY_DB, overlay/README.md).
#
#   scripts/run_all.sh            # all
#   scripts/run_all.sh --simple   # the simple datasets only
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
sets="mnist fashion"; tasks="mnist"; nets=$(cd weights && ls mnist_*.npz fashion_*.npz | sed 's/.npz//')
if [[ "${1:-}" != "--simple" ]]; then
    sets="$sets cifar10"; tasks="mnist cifar10 imagenette"; nets="$nets $(cd weights && ls cifar10_*.npz | sed 's/.npz//')"
fi
mkdir -p build/logs
rm -f build/logs/*.log
step() {                                  # run, show and keep the output: build/logs/<script>.log
    local a name=pytest
    for a in "$@"; do if [[ "$a" == *.py ]]; then name=$(basename "$a" .py); break; fi; done
    echo; echo "== $*"
    "$@" 2>&1 | tee -a "build/logs/$name.log"
}

# shellcheck disable=SC2086
{
$PY -m y8mix.data --test $sets
step $PY experiments/accuracy.py $nets
step $PY sim/test_rtl.py --tasks $tasks
step $PY sim/test_hls.py --tasks mnist $([[ "$tasks" == *cifar10* ]] && echo cifar10)
step $PY sim/test_negative.py
step $PY sim/test_ps.py
step $PY sim/test_overlay.py
[[ -n "${QEMU_ARM:-}" ]] && step $PY experiments/ps_profile.py
if [[ -n "${PRJXRAY_DB:-}" ]]; then
    for f in overlay/*.bit; do step $PY sim/test_bitstream.py "$f" --database "$PRJXRAY_DB"; done
fi
step $PY experiments/ladder.py
step $PY experiments/transfers.py
for f in figures/scripts/diagrams_*.py figures/scripts/results.py; do step $PY "$f"; done
step $PY scripts/tables.py                # rewrites the generated tables of the documents
step $PY -m pytest -q tests
}
