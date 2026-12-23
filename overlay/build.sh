#!/usr/bin/env bash
# One of the three overlays, from the Verilog sources to the bitstream, with open-source tools only: synthesis (Yosys), place and route
# (nextpnr-himbaechel with overlay/nextpnr.patch), bitstream (overlay/bitstream.py and the Project X-Ray database).
#
#   NEXTPNR=/path/to/nextpnr-himbaechel PRJXRAY_DB=/path/to/prjxray-db overlay/build.sh fixed|packed|planes|own [target MHz] [seed]
#
# Writes build/overlay/<design>[_s<seed>]/y8mix_<design>.bit and .hwh and compares the bits with the routed design. Ten to twenty minutes on one core.
# KEEP=1 uses the netlist of the last run again and only repeats place and route.
#
# The options with --vopt come from the patch. "spread" makes the placer leave more room between the cells, because the wires of this chip run out before its
# logic does. "anneal" lets the refinement of the legal placement begin warm and with long moves: it brings back the cells that ended far away because their own
# place was taken. "margin" lets the router lead a net around a crowded place. The array without multipliers fills half of the chip: there only the adder trees
# ("dense") are packed tightly, and everything else gets the room "loose".
set -euo pipefail
cd "$(dirname "$0")/.."
design=${1:?which design: fixed, packed, planes or own}; freq=${2:-125}; seed=${3:-1}
case $design in
  fixed)  array=0; spread=${SPREAD:-2.0} ;;
  packed) array=1; spread=${SPREAD:-3.0} ;;
  planes) array=2; spread=${SPREAD:-1.3}; dense=${DENSE-u_array}; loose=${LOOSE:-3.0}; estimate=${ESTIMATE:-2} ;;
  own)    array=3; spread=${SPREAD:-1.2}; dense=${DENSE-u_array}; loose=${LOOSE:-2.0}; estimate=${ESTIMATE:-2} ;;
  *) echo "unknown design $design"; exit 1 ;;
esac
name=y8mix_$design
net=build/overlay/$design
out=$net$([ "$seed" = 1 ] || echo "_s$seed")${TAG:-}
mkdir -p "$net" "$out"
# the large blocks keep their borders, so their cells keep their names: "dense" and overlay/summary.py need them
# the template only takes part in its own design: names and numbers of all other cells, and with them the placement, then stay what they were
if [ ! -s "$net/top.json" ] || [ -z "${KEEP:-}" ]; then
  sources=$(ls rtl/mx_*.v); [ "$design" = own ] || sources=$(grep -v mx_array_own <<< "$sources")
  yosys -q -l "$net/synth.log" -p "read_verilog ${sources//$'\n'/ } overlay/rtl/*.v; hierarchy -top mx_overlay -chparam ARRAY $array;
      setattr -mod -set keep_hierarchy 1 *mx_control* *mx_issue* *mx_features* *mx_window* *mx_array* *mx_back* *mx_dma* *mx_tree*;
      synth_xilinx -family xc7 -top mx_overlay -flatten; tee -o $net/stat.txt stat; write_json $net/top.json" > "$net/yosys_messages.log" 2>&1
fi
if [ "$design" = own ] && [ -z "${SPREAD:-}" ]; then            # an array of your own: with little logic there is room around every cell, as in "fixed" and "packed"
  luts=$(awk '/design hierarchy/ {on = 1; n = 0} on && $1 ~ /^LUT[1-6]$/ {n += $2} END {print n}' "$net/stat.txt")
  [ "$luts" -ge 18000 ] || { spread=2.5; dense=; estimate=; }
  echo "$luts look-up tables, spread $spread${dense:+ in the array, $loose around it}"
fi
options=(--vopt "spread=$spread" --vopt "anneal=${ANNEAL:-0.000002}" --vopt "margin=${MARGIN:-10}")
[ -n "${dense:-}" ] && options+=(--vopt "dense=$dense" --vopt "loose=$loose")
[ -n "${estimate:-}" ] && options+=(--vopt "estimate=$estimate")
begin=$SECONDS
"${NEXTPNR:-nextpnr-himbaechel}" --device xc7z020clg400-1 -o xdc=overlay/pynq_z2.xdc --json "$net/top.json" --router router2 --freq "$freq" --seed "$seed" --timing-allow-fail \
    --report "$out/report.json" --write "$out/placed.json" -o fasm="$out/top.fasm" "${options[@]}" > "$out/pnr.log" 2>&1
echo "place and route: $((SECONDS - begin)) s" >> "$out/pnr.log"
grep -E "Max frequency" "$out/pnr.log" | tail -1
python3 overlay/bitstream.py write "$out/top.fasm" "$out/$name.bit" --database "$PRJXRAY_DB"
python3 overlay/bitstream.py check "$out/top.fasm" "$out/$name.bit" --database "$PRJXRAY_DB"
python3 overlay/hwh.py "$out/$name.hwh" --mhz 100 --design "$design"
