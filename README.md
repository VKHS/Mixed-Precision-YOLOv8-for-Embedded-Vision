# Mixed-Precision YOLOv8 for Embedded Vision

**YOLOv8's backbone on the small FPGA of a PYNQ-Z2, quantised to 8, 4 and 2 bits. First on the ARM cores, then in the logic, where a CIFAR-10 picture takes 0.8 ms instead of 17 ms in the simulation, for half a point of accuracy.** Image classification from MNIST to photographs, with finished bitstreams, the Verilog and HLS C++ behind them, notebooks, sixteen illustrated chapters, and every integer checked.

[![verification](https://github.com/VKHS/Mixed-Precision-YOLOv8-for-Embedded-Vision/actions/workflows/ci.yml/badge.svg)](https://github.com/VKHS/Mixed-Precision-YOLOv8-for-Embedded-Vision/actions/workflows/ci.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VKHS/Mixed-Precision-YOLOv8-for-Embedded-Vision/blob/main/pynq/notebooks/0_try_it_in_the_browser.ipynb)
[![Open in Codespaces](https://img.shields.io/badge/Codespaces-open-24292f?logo=github)](https://codespaces.new/VKHS/Mixed-Precision-YOLOv8-for-Embedded-Vision?quickstart=1)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0003--4870--2768-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0000-0003-4870-2768)

<p align="center"><img src="figures/race.gif" width="100%" alt="The same pictures on two ARM cores and on three versions of the logic, in slow motion: 1, 7, 11 and 22 pictures in the same time"></p>

| you want to | begin here |
|---|---|
| **try it now, without a board** | the [notebook in Colab](https://colab.research.google.com/github/VKHS/Mixed-Precision-YOLOv8-for-Embedded-Vision/blob/main/pynq/notebooks/0_try_it_in_the_browser.ipynb): ten pictures through the simulated chip, in your browser, about three minutes |
| **run it on a PYNQ-Z2** | clone, then one command: the [`.bit` and `.hwh` files](overlay/README.md) and the [program](pynq/README.md) are ready |
| **train it on your own pictures** | [one folder per class](docs/16-make-it-yours.md#161-your-pictures): 150 photographs of each and ten minutes on GitHub's free processors gave 97 % |
| **put your own arithmetic into the chip** | [edit one Verilog file](docs/16-make-it-yours.md#163-your-arithmetic): GitHub's processors test it in your fork and build the bitstream with Yosys and nextpnr, without Vivado |
| **understand how all this works** | [sixteen chapters](docs/README.md), from a loop in Python to 1,024 products per clock |

## How many bits does it need?

Each section of the backbone gets its own bits, for the weights and for the maps between the layers. A [precision map](docs/07-precision-map.md) tells which sections can do with four or two, the network is trained once more with this rounding, and the logic turns the saved bits into speed:

<!-- table:short -->
| dataset | right, 8 bits → 4 and 2 bits | two ARM cores | logic, 8 bits | logic, 4 and 2 bits | pictures per second | faster than the ARM cores |
|---|---:|---:|---:|---:|---:|---:|
| **MNIST**, 32&nbsp;×&nbsp;32 | 99.6&nbsp;→&nbsp;99.5&nbsp;% | 0.82 to 0.90&nbsp;ms | 0.11&nbsp;ms | **0.059&nbsp;ms** | 17,088 | **14 to 15&nbsp;×** |
| **Fashion-MNIST**, 32&nbsp;×&nbsp;32 | 93.2&nbsp;→&nbsp;92.9&nbsp;% | 0.82 to 0.90&nbsp;ms | 0.11&nbsp;ms | **0.059&nbsp;ms** | 17,044 | **14 to 15&nbsp;×** |
| **CIFAR-10**, 32&nbsp;×&nbsp;32 | 92.5&nbsp;→&nbsp;92.0&nbsp;% | 15.8 to 17.8&nbsp;ms | 2.15&nbsp;ms | **0.76&nbsp;ms** | 1,313 | **21 to 23&nbsp;×** |
| **Imagenette**, 160&nbsp;×&nbsp;160 | 93.4&nbsp;→&nbsp;93.3&nbsp;% | 33.6 to 41.0&nbsp;ms | 5.50&nbsp;ms | **2.08&nbsp;ms** | 481 | **16 to 20&nbsp;×** |
<!-- end -->

The logic runs at 100 MHz, and its times are the clocks of the simulated Verilog. Those of the ARM cores come from a [model](docs/06-processor.md#66-how-the-times-were-obtained) that executes the real machine code.

Two bits instead of eight are worth nothing by themselves. They pay because the array that computes with them has [no multiplier at all](docs/09-arithmetic.md#93-planes-no-multipliers): every bit of the weights has an adder tree of its own, and weights with fewer bits leave more trees for more outputs.

<p align="center"><a href="docs/13-results.md"><img src="figures/results/pareto.png" width="100%" alt="Accuracy against time in the logic for four datasets, three arrays and all precisions: the mixed assignments for adder trees are the fastest with little loss"></a></p>

## Start

On any computer with Linux, or in the [Codespace](https://codespaces.new/VKHS/Mixed-Precision-YOLOv8-for-Embedded-Vision?quickstart=1), where everything is installed:

```bash
git clone --depth 1 https://github.com/VKHS/Mixed-Precision-YOLOv8-for-Embedded-Vision y8mix
cd y8mix
pip install -r requirements.txt && sudo apt-get install -y g++ verilator

# ten pictures through the simulated chip
python pynq/run.py cifar10_packed --photos pynq/pictures/*.png --simulate

# train a network of your own, here with drawn shapes
pip install torch opencv-python-headless
python train/own.py --demo
```

On a PYNQ-Z2, in a terminal of its Jupyter page:

```bash
cd /home/xilinx/jupyter_notebooks
git clone --depth 1 https://github.com/VKHS/Mixed-Precision-YOLOv8-for-Embedded-Vision y8mix
cd y8mix
python3 pynq/setup_board.py        # once: compiler, test pictures

# everything on the ARM cores
python3 pynq/run.py mnist_w8a8 fashion_w8a8 --processor

# the backbone in the logic: ten pictures, or a dataset with every sum compared
python3 pynq/run.py cifar10_packed --photos pynq/pictures/*.png
python3 pynq/run.py mnist_w8a8 fashion_packed --compare

# two minutes: what can your board do?
python3 pynq/report.py
```

Or in a program of your own:

```python
import sys; sys.path.insert(0, "pynq")
from y8board import Classifier, open_board

board = open_board("packed")                       # loads overlay/y8mix_packed.bit
classify = Classifier(board, "cifar10_packed")     # weights/cifar10_packed.npz
print(classify(picture))                           # cat (95 %), 1.47 ms in the logic
```

## Step by step: from the processor to the logic, from digits to photographs

<p align="center"><img src="figures/diagrams/overview.png" width="100%" alt="Overview: a picture passes the backbone of YOLOv8n, which runs first on the processor and then in the programmable logic, and ends in a class"></p>

| step | where | input | question | run it |
|---|---|---|---|---|
| 0 | your browser | ten colour pictures | what does the chip do, clock by clock? | [`0_try_it_in_the_browser.ipynb`](pynq/notebooks/0_try_it_in_the_browser.ipynb) |
| 1 | processor | a digit | what does the backbone compute, and how fast is a loop in Python, NumPy, C++, NEON? | [`1_on_the_processor.ipynb`](pynq/notebooks/1_on_the_processor.ipynb) |
| 2 | first layer in the logic | a digit | do registers, DMA and arithmetic work? | [`2_first_layer_in_the_logic.ipynb`](pynq/notebooks/2_first_layer_in_the_logic.ipynb) |
| 3 | whole backbone in the logic | **MNIST**, **Fashion-MNIST** (simple) | does it give the same answers, and what do fewer bits change? | [`3_simple_datasets.ipynb`](pynq/notebooks/3_simple_datasets.ipynb) |
| 4 | divided between both | **CIFAR-10**, **Imagenette** (average) | which section deserves its bits, and where is the best cut? | [`4_average_datasets.ipynb`](pynq/notebooks/4_average_datasets.ipynb) |

<p align="center"><a href="docs/01-task.md#13-from-simple-to-average"><img src="figures/results/samples.png" width="100%" alt="Test pictures of the four datasets MNIST, Fashion-MNIST, CIFAR-10 and Imagenette"></a></p>

## The chapters

| | chapter | question |
|---|---|---|
| 1 | [The task](docs/01-task.md) | why begin with a classifier, and what is measured? |
| 2 | [The PYNQ-Z2](docs/02-pynq-z2.md) | what does the chip offer, and which budgets follow? |
| 3 | [The network](docs/03-network.md) | what does the backbone of YOLOv8n compute, and how is it cut for small pictures? |
| 4 | [Training](docs/04-training.md) | how does a network learn to live with two, four or eight bits? |
| 5 | [Integers](docs/05-integers.md) | which arithmetic do all versions share? |
| 6 | [Entirely on the processor](docs/06-processor.md) | how fast are two Cortex-A9 cores, from a Python loop to NEON? |
| 7 | [The precision map](docs/07-precision-map.md) | which section of the backbone needs how many bits? |
| 8 | [Strategies for the logic](docs/08-strategies.md) | what is each kind of parallelism worth, from one multiplier to 1,024 products per clock? |
| 9 | [Making bits pay](docs/09-arithmetic.md) | three arrays that turn fewer bits into fewer clocks, or do not |
| 10 | [The engine](docs/10-engine.md) | how does one circuit compute every layer, and how fast may its clock run? |
| 11 | [Processor and logic together](docs/11-system.md) | how do Python, a DMA and the engine work together, and where is the best cut? |
| 12 | [Verification](docs/12-verification.md) | how do we know that the bits in the file compute the network? |
| 13 | [Results](docs/13-results.md) | accuracy, speed, memory, resources, from MNIST to photographs |
| 14 | [On the board](docs/14-board.md) | how do I run it? |
| 15 | [From classes to boxes](docs/15-from-classes-to-boxes.md) | what remains on the way to the detector? |
| 16 | [Make it yours](docs/16-make-it-yours.md) | your pictures, your bits, your arithmetic, your board |
| | [References](docs/references.md) | papers, manuals, datasets, tools |

## A short tour in pictures

### The backbone on the processor alone

The reference that the logic has to beat is not a slow program. Between a Python loop and NEON code on both cores lies a factor of several thousand:

<p align="center"><a href="docs/06-processor.md"><img src="figures/results/ps_ladder.png" width="100%" alt="Bar chart: time for a CIFAR-10 picture on the processor, from a Python loop with a minute to NEON code on two cores with 17 milliseconds"></a></p>
<p align="center"><a href="docs/06-processor.md#63-the-innermost-loop"><img src="figures/diagrams/neon.png" width="100%" alt="The innermost loop in NEON: sixteen input channels of two pixels times the weights of four outputs, 128 products per pass"></a></p>

### Which section needs its bits?

<p align="center"><a href="docs/07-precision-map.md"><img src="figures/results/sections.png" width="100%" alt="Precision map: accuracy that each section of the backbone loses when its weights or its maps are rounded to eight, seven, down to two bits, for four datasets"></a></p>

### From one multiplier to 1,024 products per clock

<p align="center"><a href="docs/08-strategies.md#82-which-loops-to-unroll"><img src="figures/diagrams/loops.png" width="100%" alt="The six loops of a convolution, and the block of eight inputs, eight outputs and four pixels that the hardware computes in every clock: 256 products"></a></p>
<p align="center"><a href="docs/08-strategies.md"><img src="figures/results/pl_ladder.png" width="100%" alt="Bar chart: one convolution with growing parallelism, from one multiplier to 1,024 products per clock, with the time and the resources of every step"></a></p>

### Three ways to turn fewer bits into fewer clocks

Four products of four-bit numbers in one DSP slice, exactly:

<p align="center"><a href="docs/09-arithmetic.md#92-packed-four-products-per-slice"><img src="figures/diagrams/packing.png" width="100%" alt="Four products of four-bit numbers in one DSP slice: how the operands are placed, and how the four results are taken apart"></a></p>

Or an adder tree for every bit of the weights:

<p align="center"><a href="docs/09-arithmetic.md#93-planes-no-multipliers"><img src="figures/diagrams/planes.png" width="100%" alt="An array without multipliers: every bit of the weights selects pixels for an adder tree of its own, and the sums are shifted and added"></a></p>

### One engine for every layer

<p align="center"><a href="docs/10-engine.md"><img src="figures/diagrams/engine.png" width="100%" alt="Block diagram of the engine: control, loops, memory of maps, window, array with weights, lanes with SiLU tables, and the way back into the memory"></a></p>
<p align="center"><a href="docs/10-engine.md#102-the-memory-of-maps"><img src="figures/diagrams/memory.png" width="100%" alt="The memory of the maps: eight banks, so that four neighbouring pixels can be read from any column in one clock"></a></p>

### Processor and logic together

<p align="center"><a href="docs/11-system.md"><img src="figures/diagrams/system.png" width="100%" alt="Block diagram of processor and logic: Python and C++ on the ARM cores, two buffers in the DRAM, a DMA with two channels, and the engine"></a></p>
<p align="center"><a href="docs/11-system.md#113-how-much-of-the-backbone-goes-into-the-logic"><img src="figures/results/cuts.png" width="100%" alt="Bar chart: time for a picture when one, two, up to all sections of the backbone run in the logic and the rest on the processor"></a></p>

### On the chip

Each overlay is complete, with registers, DMA and engine, and was built from the Verilog here with Yosys and nextpnr:

<!-- table:overlays -->
| file | look-up tables | flip-flops | DSP slices | block memories | possible clock | clock used |
|---|---:|---:|---:|---:|---:|---:|
| `y8mix_fixed.bit` | 8,895&nbsp;(17&nbsp;%) | 9,928&nbsp;(9&nbsp;%) | 144&nbsp;(65&nbsp;%) | 107&nbsp;(76&nbsp;%) | 158&nbsp;MHz | 100&nbsp;MHz |
| `y8mix_packed.bit` | 10,752&nbsp;(20&nbsp;%) | 12,075&nbsp;(11&nbsp;%) | 144&nbsp;(65&nbsp;%) | 107&nbsp;(76&nbsp;%) | 150&nbsp;MHz | 100&nbsp;MHz |
| `y8mix_planes.bit` | 25,858&nbsp;(49&nbsp;%) | 27,506&nbsp;(26&nbsp;%) | 16&nbsp;(7&nbsp;%) | 107&nbsp;(76&nbsp;%) | 134&nbsp;MHz | 100&nbsp;MHz |
<!-- end -->

<p align="center"><a href="docs/13-results.md#136-the-three-overlays"><img src="figures/diagrams/floorplan.png" width="100%" alt="The three placed designs on the chip, cell by cell, with a colour for each part of the engine"></a></p>

## Checked from the training to the bits in the file

Python, C++, NEON, three versions of the Verilog and the HLS code compute the same integers, and none of them is believed. [Chapter 12](docs/12-verification.md) and [GitHub's processors](.github/workflows/ci.yml), on every push, compare

* **<!-- v:checked.rtl -->1,069,224<!-- /v --> words**, every one of every layer, from ten networks on three arrays, between the Verilog and the integer reference, <!-- v:checked.hls -->513,024<!-- /v --> of the HLS code, and <!-- v:checked.ps -->7,786,644<!-- /v --> values of the processor engine;
* **<!-- v:checked.bits -->205,000<!-- /v --> values** from the gates that were read back out of the three `.bit` files, with the board's own driver in front of them;
* the clocks of the simulation with a model, which agrees to the clock.

The next step belongs to a real board: **if you have a PYNQ-Z2, `python3 pynq/report.py` fills the first row of [this table](docs/14-board.md#145-reports-from-boards) in two minutes.**

## The repository

| folder | content |
|---|---|
| [`docs/`](docs/README.md) | the sixteen chapters |
| `y8mix/` | the backbone, its integers, the program that turns a network into commands, the clock model |
| [`train/`](train/README.md) | training in floating point and with rounding; `own.py` for your pictures |
| [`ps/`](ps/README.md) | the processor-only engine in C++ and NEON |
| [`strategies/`](strategies/README.md) | one convolution with growing parallelism |
| [`rtl/`](rtl/README.md), [`hls/`](hls/README.md) | the engine in Verilog with three arrays and a template for yours, and in HLS C++ |
| [`overlay/`](overlay/README.md), [`vivado/`](vivado/README.md) | bitstreams, the circuit around the engine, two ways to build them |
| [`pynq/`](pynq/README.md) | the program on the board: driver, command line, report, notebooks |
| [`sim/`](sim/README.md), `tb/`, `tests/` | every version against the reference |
| [`experiments/`](experiments/README.md), [`results/`](results/README.md) | the scripts behind the numbers, and the numbers |
| [`figures/`](figures/README.md) | the programs that draw every figure |
| [`data/`](data/README.md), [`weights/`](weights/README.md) | datasets (downloaded), trained integer networks |

```bash
scripts/run_all.sh          # tests, simulations, experiments, tables, figures; about an hour on two cores
```

Four workflows do the heavy work on GitHub's processors, here and in every fork: [`verification`](.github/workflows/ci.yml), [`own pictures`](.github/workflows/own.yml), [`overlay`](.github/workflows/overlay.yml) (Verilog to bitstream with Yosys, nextpnr and Project X-Ray) and [`training`](.github/workflows/training.yml).

## Take part

Reports from boards, corrections, faster arrays, other boards, better explanations: [CONTRIBUTING](CONTRIBUTING.md) tells how, and [chapter 16](docs/16-make-it-yours.md#165-projects) lists projects from an afternoon to a thesis. Questions are welcome as [issues](https://github.com/VKHS/Mixed-Precision-YOLOv8-for-Embedded-Vision/issues/new/choose). If this repository saves you some time, a star helps others to find it.

More from the same workshop: the [detection head of YOLOv8](https://github.com/VKHS/FPGA-Acceleration-of-the-YOLOv8-Detection-Head) on the same board, and a [smart camera](https://github.com/VKHS/Multi-Mode-Smart-FPGA-Camera) whose network changes its precision while it runs.

## Cite

```bibtex
@software{khalili_mixed_precision_yolov8,
  author = {Khalili Sadaghiani, Abdolvahab},
  title  = {Mixed-Precision YOLOv8 for Embedded Vision},
  year   = {2026},
  url    = {https://github.com/VKHS/Mixed-Precision-YOLOv8-for-Embedded-Vision}
}
```

**Abdolvahab Khalili Sadaghiani** · ORCID [0000-0003-4870-2768](https://orcid.org/0000-0003-4870-2768) · Department of Electrical Engineering, Linköping University

## License

[MIT](LICENSE) for everything in this repository. The datasets belong to their owners, see [references](docs/references.md#datasets). The published weights of YOLOv8n, which `train/train.py --published` downloads, are Ultralytics' and licensed under AGPL-3.0.
