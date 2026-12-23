# 14 · On the board

## 14.1 Prepare the board once

Any image of PYNQ 2.7 or newer for the PYNQ-Z2 works. Connect the board to the network, open its Jupyter page (`http://pynq:9090`, password `xilinx`), and open a terminal there. This terminal is root and has PYNQ's Python environment.

```bash
cd /home/xilinx/jupyter_notebooks
git clone https://github.com/VKHS/Mixed-Precision-YOLOv8-for-Embedded-Vision y8mix && cd y8mix
python3 pynq/setup_board.py                 # compiles the C++ engine, downloads the test pictures of MNIST and Fashion-MNIST
python3 pynq/setup_board.py cifar10         # more pictures: 170 MB are downloaded, 30 MB are kept
```

Over ssh there is one step more: `sudo -i`, then `source /etc/profile.d/pynq_venv.sh`.

## 14.2 From the processor to the logic

```bash
python3 pynq/run.py mnist_w8a8 fashion_w8a8 --processor                    # everything on the ARM cores
python3 pynq/run.py mnist_w8a8 mnist_w4a4 --array packed --compare         # the logic, and the processor next to it
python3 pynq/run.py fashion_w8a8 fashion_planes --array planes
python3 pynq/run.py cifar10_w8a8 --sections 2                              # two sections in the logic, three on the processor
python3 pynq/run.py cifar10_w4a4 --photos cat.jpg truck.jpg                # your own pictures
```

The last column of the output, `same sums`, is the important one. It compares every sum of every picture between the ways of computing it.

Four notebooks tell the same story step by step, with every intermediate number visible:

| notebook | content |
|---|---|
| [`1_on_the_processor.ipynb`](../pynq/notebooks/1_on_the_processor.ipynb) | the classifier in Python, NumPy and C++ |
| [`2_first_layer_in_the_logic.ipynb`](../pynq/notebooks/2_first_layer_in_the_logic.ipynb) | registers, buffers, one transfer by hand, every layer compared |
| [`3_simple_datasets.ipynb`](../pynq/notebooks/3_simple_datasets.ipynb) | digits and clothes, three arrays, five precisions |
| [`4_average_datasets.ipynb`](../pynq/notebooks/4_average_datasets.ipynb) | colour pictures, mixed precision, the backbone divided between processor and logic |

## 14.3 In a program of your own

```python
from y8board import Classifier, open_board

board = open_board("packed")                       # loads overlay/y8mix_packed.bit
classify = Classifier(board, "cifar10_packed")     # a file in weights/
answer = classify(picture)                         # bytes [height, width, 3] of any size
print(answer.name, answer.confidence, answer.ms)
```

Another array is another word in the first line, another assignment of bits another file in the second.

## 14.4 What to measure first

The numbers of this repository come from simulation and from the analysis of the placed designs. On a board, measure in this order:

1. **The identification**: `board.mmio.read(0x60)` must be `0x4D583801`, `…02` or `…03`. Then the bitstream is loaded, and the clock of the logic and the registers work.
2. **The sums**: `--compare`. They must be equal to those of the processor for every picture.
3. **The clocks**: the column `logic`. A few percent more than in [chapter 13](13-results.md) are normal, because the DRAM pauses.
4. **The time that Python sees**: the column `answer`. It contains four register writes, the flushing of the cache and the waiting, some tenths of a millisecond that no simulation shows.
5. **The times of the processor**: `--processor`. They should lie in the ranges of [chapter 6](06-processor.md).
6. **A faster clock**: `--mhz 111` and `--mhz 125` set the next two steps of the clock generator. The analysis of the placed designs ends at <!-- v:mhz.range -->134 to 158<!-- /v --> MHz. Use them together with `--compare`.
7. **The power**, with a meter in the supply line, for the three arrays and the same network. This is the one interesting quantity about which this repository can say nothing.

`--save board.json` writes the table into `results/`.

## 14.5 If something does not work

| what you see | why, and what to do |
|---|---|
| `No module named pynq` | the Python of the system instead of PYNQ's; use a terminal of Jupyter |
| `no backbone accelerator at the registers` | another bitstream is loaded, or an old `.hwh` lies next to the `.bit`: the two files belong together |
| `… words are too many for one transfer` | the DMA counts bytes with 23 bits, so a transfer ends at 8 MB; `run_batch` divides longer ones by itself |
| `the transfer did not end` | `Accelerator.status()` tells the state of the engine and the filling of the queues; `reset()` brings it back |
| the first run is right, later ones are not | a missing `flush` or `invalidate` in your own code |
| sums differ, clocks are right | the clock of the logic is too fast for this board: `--mhz 80` |
| the engine starts, but nothing arrives | the data port has 32 instead of 64 bits; `Board` corrects this, your own loader has to do it as well |

## 14.6 Building the overlays

The three overlays are built by [`overlay/build.sh`](../overlay/README.md) with open-source tools, on a PC or by GitHub ([`overlay.yml`](../.github/workflows/overlay.yml)):

```bash
overlay/build.sh packed 125 3        # target in MHz, seed: Verilog -> synthesis -> placement and routing -> .bit and .hwh; 10 to 20 minutes
```

With Vivado, `vivado/build.tcl` puts the same engine into a block design with AMD's own DMA. The driver works with both, because the registers are the same. For the HLS version, `hls/run_hls.tcl` runs the C++ simulation and the synthesis in Vitis HLS and exports an IP block.
