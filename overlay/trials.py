"""How much of a clock rate is the design, and how much is chance? Collects the logs of many runs of overlay/build.sh.

    python overlay/trials.py before=folder after=folder [knots=folder]

Placing begins with random numbers, so the same netlist ends at another clock rate with every seed. A folder holds the logs of one version of the Verilog, as
<name>.log or <name>/pnr.log, and the name contains the design: fixed, packed or planes. Writes results/overlay_trials.json: for every run its clock rate and,
pass by pass, the number of wires that the router has given to more than one net.
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def trial(version, path):
    log = path.read_text()
    name = path.stem if path.name != "pnr.log" else path.parent.name
    design = next((d for d in ("fixed", "packed", "planes") if d in name), None)
    passes = [int(x) for x in re.findall(r"iter=\d+ wires=\d+ overused=(\d+)", log)]
    clocks = re.findall(r"Max frequency for clock '\S+': ([\d.]+) MHz", log)
    if design is None or not passes:                            # stopped before the router had finished once
        return None
    seconds = re.search(r"place and route: (\d+) s", log)
    return dict(version=version, design=design, run=name, mhz=float(clocks[-1]) if clocks and passes[-1] == 0 else None, passes=passes, seconds=int(seconds[1]) if seconds else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+", metavar="version=folder")
    a = ap.parse_args()
    out = []
    for f in a.folders:
        version, folder = f.split("=", 1)
        logs = sorted([*Path(folder).glob("*.log"), *Path(folder).glob("*/pnr.log")])
        out += [t for t in (trial(version, p) for p in logs) if t]
    for v in dict.fromkeys(t["version"] for t in out):
        for d in ("fixed", "packed", "planes"):
            all_ = [t for t in out if t["version"] == v and t["design"] == d]
            ok = sorted(t["mhz"] for t in all_ if t["mhz"])
            if all_:
                print(f"{v:8s} {d:7s} {len(all_):3d} runs, {len(ok):3d} complete" + (f", {ok[0]:.0f} to {ok[-1]:.0f} MHz, half of them above {ok[len(ok) // 2]:.0f}" if ok else ""))
    (ROOT / "results" / "overlay_trials.json").write_text("[\n" + ",\n".join(" " + json.dumps(t) for t in out) + "\n]\n")


if __name__ == "__main__":
    main()
