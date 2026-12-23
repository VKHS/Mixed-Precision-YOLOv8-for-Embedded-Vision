#!/usr/bin/env bash
# One of the three overlays, from the Verilog sources to the bitstream, with open-source tools only: synthesis (Yosys), place and route
# (nextpnr-himbaechel with overlay/nextpnr.patch), bitstream (overlay/bitstream.py and the Project X-Ray database).
#
#   NEXTPNR=/path/to/nextpnr-himbaechel PRJXRAY_DB=/path/to/prjxray-db overlay/build.sh fixed|packed|planes [target MHz] [seed]
#
# Writes build/overlay/<design>[_s<seed>]/y8mix_<design>.bit and .hwh and compares the bits with the routed design. Half an hour to an hour on one core.
# KEEP=1 uses the netlist of the last run again and only repeats place and route.
#
# Three options come from the patch. "floorplan" assigns regions of the chip to parts of the design; "spread" makes the placer leave more room between the cells,
# because the wires of this chip run out before its logic does; "anneal" lets the refinement of the legal placement begin warm and with long moves. The third is
# for the array without multipliers: its many short carry chains land far from where they should be, and small moves do not bring them back.
set -euo pipefail
cd "$(dirname "$0")/.."
design=${1:?which design: fixed, packed or planes}; freq=${2:-115}; seed=${3:-1}
case $design in
  fixed)  array=0; spread=${SPREAD:-2.0}; anneal=${ANNEAL:-} ;;
  packed) array=1; spread=${SPREAD:-3.0}; anneal=${ANNEAL:-} ;;
  planes) array=2; spread=${SPREAD:-1.5}; anneal=${ANNEAL:-0.000004} ;;
  *) echo "unknown design $design"; exit 1 ;;
esac
name=y8mix_$design
net=build/overlay/$design
out=$net$([ "$seed" = 1 ] || echo "_s$seed")${TAG:-}
mkdir -p "$net" "$out"
# the large blocks keep their borders: their cells keep their names, which the floorplan needs
if [ ! -s "$net/top.json" ] || [ -z "${KEEP:-}" ]; then
  yosys -q -l "$net/synth.log" -p "read_verilog rtl/mx_*.v overlay/rtl/*.v; hierarchy -top mx_overlay -chparam ARRAY $array;
      setattr -mod -set keep_hierarchy 1 *mx_control* *mx_issue* *mx_features* *mx_window* *mx_array* *mx_back* *mx_dma* *mx_tree*;
      synth_xilinx -family xc7 -top mx_overlay -flatten; tee -o $net/stat.txt stat; write_json $net/top.json" > "$net/yosys_messages.log" 2>&1
fi
plan=${PLAN-overlay/floorplan_$design.txt}
begin=$SECONDS
# shellcheck disable=SC2046
"${NEXTPNR:-nextpnr-himbaechel}" --device xc7z020clg400-1 -o xdc=overlay/pynq_z2.xdc --json "$net/top.json" --router router2 --freq "$freq" --seed "$seed" \
    --timing-allow-fail --report "$out/report.json" --write "$out/placed.json" -o fasm="$out/top.fasm" --vopt spread="$spread" ${anneal:+--vopt anneal=$anneal} ${ESTIMATE:+--vopt estimate=$ESTIMATE} $([ -s "$plan" ] && echo --vopt floorplan="$plan") > "$out/pnr.log" 2>&1
echo "place and route: $((SECONDS - begin)) s" >> "$out/pnr.log"
grep -E "Max frequency" "$out/pnr.log" | tail -1
python3 overlay/bitstream.py write "$out/top.fasm" "$out/$name.bit" --database "$PRJXRAY_DB"
python3 overlay/bitstream.py check "$out/top.fasm" "$out/$name.bit" --database "$PRJXRAY_DB"
python3 overlay/hwh.py "$out/$name.hwh" --mhz 100 --design "$design"
