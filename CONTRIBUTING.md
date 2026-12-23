# Take part

Good things to bring, from small to large:

* **A report from your board.** `python3 pynq/report.py` takes two minutes and writes the page for you. [Send it here](https://github.com/VKHS/Mixed-Precision-YOLOv8-for-Embedded-Vision/issues/new?template=board.yml); the table in [chapter 14](docs/14-board.md#145-reports-from-boards) waits for its first rows.
* **A sentence that did not help you.** If a chapter lost you, tell where. The documents are meant to be understood at the first reading.
* **An error**, with the command that shows it.
* **A classifier, an array, another board** that you made in your fork. Tell us in an [issue](https://github.com/VKHS/Mixed-Precision-YOLOv8-for-Embedded-Vision/issues/new/choose), and it gets a link from here. [Chapter 16](docs/16-make-it-yours.md) helps to begin.

## Pull requests

One thing per pull request is easiest to read. Before you send it, run what belongs to the part that you have changed:

| changed | run | takes |
|---|---|---|
| anything | `python -m pytest -q tests` | a minute |
| `rtl/` | `python sim/test_rtl.py` | a minute |
| `hls/` | `python sim/test_hls.py` | some minutes |
| `overlay/rtl/`, `pynq/` | `python sim/test_overlay.py`, `python pynq/report.py --simulate` | some minutes |
| `ps/` | `python sim/test_ps.py` | some minutes |
| `docs/`, `README.md` | `python scripts/tables.py --check` | a second |

GitHub's processors repeat all of it, and more, for every pull request; texts and pictures alone are checked in a minute. Three habits keep the repository honest and easy to change:

1. **Numbers come from programs.** Tables between `<!-- table:… -->` and `<!-- end -->`, and numbers between `<!-- v:… -->` and `<!-- /v -->`, are written by `scripts/tables.py` from the files in `results/`. Change the experiment, not the number.
2. **Figures come from programs** in `figures/scripts/`, and these report texts that overlap or leave their box.
3. **A comment says why**, not what.

Your work stays yours and comes under the [MIT licence](LICENSE) of this repository. Networks that begin with the published weights of YOLOv8 are licensed under AGPL-3.0, so they stay in your fork.
