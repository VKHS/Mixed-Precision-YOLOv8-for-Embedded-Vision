"""Image classification from the command line: datasets from simple to average, or your own photographs.

    python3 pynq/setup_board.py                                            # once
    python3 pynq/run.py mnist_w8a8 --processor                             # first the processor alone ...
    python3 pynq/run.py mnist_w8a8 mnist_w4a4 --array packed               # ... then the logic
    python3 pynq/run.py cifar10_w4a4 --array planes --compare              # and both, sum by sum
    python3 pynq/run.py cifar10_w8a8 --sections 2                          # two sections of the backbone in the logic, the rest on the processor
    python3 pynq/run.py imagenette_packed --photos church.jpg dog.jpg

Run it in a terminal of the board's Jupyter page, which is root and has PYNQ's Python environment. Without a board, --simulate runs the same program on the
simulated overlay (Verilator).
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("networks", nargs="+", help="names of files in weights/")
    ap.add_argument("--array", default="packed", choices=["fixed", "packed", "planes", "own"], help="arithmetic of the overlay; own: overlay/y8mix_own.bit, built from your rtl/mx_array_own.v")
    ap.add_argument("--sections", type=int, help="sections of the backbone in the logic (default: all)")
    ap.add_argument("--processor", action="store_true", help="without the logic")
    ap.add_argument("--compare", action="store_true", help="time the version without the logic as well and compare every sum")
    ap.add_argument("--images", type=int, default=1000)
    ap.add_argument("--photos", nargs="*", default=[])
    ap.add_argument("--mhz", type=float, help="clock of the logic (default: 100, from the .hwh)")
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--save", help="file name in results/")
    a = ap.parse_args()
    if a.simulate:
        os.environ["Y8MIX_SIMULATE"] = "1"
    from measure import measure, save, show
    from y8board import Classifier, open_board

    board = None if a.processor else open_board(a.array, **({"mhz": a.mhz} if a.mhz and not a.simulate else {}))
    print("processor alone" if board is None else f"{'simulated overlay' if board.simulated else 'PYNQ-Z2'}, arithmetic {a.array}, logic at {board.mhz:g} MHz")
    rows = []
    for name in a.networks:
        c = Classifier(board, name, a.sections)
        if a.photos:
            import numpy as np
            from PIL import Image

            for path in a.photos:
                print(f"{Path(path).name}, {name}: {c(np.asarray(Image.open(path).convert('RGB')))}")
            continue
        rows.append(measure(c, a.images, Classifier(None, name) if a.compare else None))
    if rows:
        show(rows, board is not None and board.simulated)
        if a.save:
            print(f"-> {save(rows, a.save)}")


if __name__ == "__main__":
    main()
