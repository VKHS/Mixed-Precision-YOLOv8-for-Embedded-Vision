# Mixed-Precision YOLOv8 for Embedded Vision

[![verification](https://github.com/VKHS/Mixed-Precision-YOLOv8-for-Embedded-Vision/actions/workflows/ci.yml/badge.svg)](https://github.com/VKHS/Mixed-Precision-YOLOv8-for-Embedded-Vision/actions/workflows/ci.yml)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0003--4870--2768-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0000-0003-4870-2768)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Abdolvahab Khalili Sadaghiani** · ORCID [0000-0003-4870-2768](https://orcid.org/0000-0003-4870-2768) · Department of Electrical Engineering, Linköping University

How many bits does a detector really need to see accurately? The question is answered here for the backbone of YOLOv8n, the part that turns pixels into features, on a PYNQ-Z2. The first complete system is an **image classifier**: the same backbone, the same arithmetic, the same accelerator as in the detector, but an answer that is
right or wrong. It runs first **entirely on the processor**, then with the backbone **in programmable logic**, and every part is explained.

* **The backbone of YOLOv8n in integers**, with bits of weights and bits of maps chosen separately for every section, trained with this rounding in the loop.
* **A measured precision map**: what each section loses with eight, seven, … two bits, on four datasets from digits to photographs.
* **One engine, three arrays**: two products per DSP slice, four products per slice for four-bit numbers, and 256 adder trees that need no multiplier and turn every saved weight bit into speed. In Verilog, and in HLS C++.
* **Finished overlays**: [`.bit` and `.hwh` files](overlay/README.md) for the three arrays, the [Python program of the processor side](pynq/README.md), and four notebooks.
* **A chain of checks** from the training to the bits in the file: every version computes the same integers, and every integer is compared.

<p align="center"><img src="figures/diagrams/overview.png" width="100%"></p>

## Results at a glance

<!-- table:glance -->
| dataset | bits | accuracy | processor, two cores, 8 bits | array | logic | pictures per second | faster by |
|---|---|---:|---:|---|---:|---:|---:|
| MNIST | 8 / 8 | 99.6 % | 0.82 to 0.90 ms | `packed` | **0.11 ms** | 9,249 | 8 × |
|  | 4 / 4 | 99.5 % |  | `packed` | **0.071 ms** | 14,156 | 12 to 13 × |
|  | `4/4 4/4 2/8 2/4` | 99.5 % |  | `planes` | **0.059 ms** | 17,088 | 14 to 15 × |
| Fashion-MNIST | 8 / 8 | 93.2 % | 0.82 to 0.90 ms | `packed` | **0.11 ms** | 9,249 | 8 × |
|  | `4/8 4/4 4/4 4/4` | 92.6 % |  | `packed` | **0.076 ms** | 13,092 | 11 to 12 × |
|  | `4/8 4/8 2/8 2/4` | 92.9 % |  | `planes` | **0.059 ms** | 17,044 | 14 to 15 × |
| CIFAR-10 | 8 / 8 | 92.5 % | 15.8 to 17.8 ms | `packed` | **2.15 ms** | 466 | 7 to 8 × |
|  | `4/8 4/8 4/4 4/4 4/4` | 92.3 % |  | `packed` | **1.47 ms** | 681 | 11 to 12 × |
|  | `4/8 4/8 2/8 2/8 2/8` | 92.0 % |  | `planes` | **0.76 ms** | 1,313 | 21 to 23 × |
| Imagenette | 8 / 8 | 93.4 % | 33.6 to 41.0 ms | `packed` | **5.50 ms** | 182 | 6 to 7 × |
|  | `8/8 4/4 4/4 4/4 4/4 4/4` | 88.2 % |  | `packed` | **3.12 ms** | 321 | 11 to 13 × |
|  | `4/8 4/8 4/8 2/8 2/8 2/8` | 89.2 % |  | `planes` | **2.08 ms** | 481 | 16 to 20 × |
<!-- end -->

Accuracies are those of the integer networks on the complete test sets. The photographs belong to networks that begin with the published weights of YOLOv8n; the [stored ones](weights/README.md) begin with random numbers and reach 88 to 89 %. Clocks come from the cycle-accurate simulation of the Verilog, processor times from a model of the Cortex-A9 that executes the real machine code. No board was available: the bitstreams have been
[read back into gates and simulated](docs/12-verification.md#125-the-bits-themselves) with the driver, but not yet loaded into a chip. [Chapter 14](docs/14-board.md) is the recipe for doing so.

<p align="center"><a href="docs/13-results.md"><img src="figures/results/pareto.png" width="100%"></a></p>

## Step by step: from the processor to the logic, from digits to photographs

| step | where | input | question | run it |
|---|---|---|---|---|
| 1 | processor | a digit | what does the backbone compute, and how fast is a loop in Python, NumPy, C++, NEON? | [`1_on_the_processor.ipynb`](pynq/notebooks/1_on_the_processor.ipynb) |
| 2 | first layer in the logic | a digit | do registers, DMA and arithmetic work? | [`2_first_layer_in_the_logic.ipynb`](pynq/notebooks/2_first_layer_in_the_logic.ipynb) |
| 3 | whole backbone in the logic | **MNIST**, **Fashion-MNIST** (simple) | does it give the same answers, and what do fewer bits change? | [`3_simple_datasets.ipynb`](pynq/notebooks/3_simple_datasets.ipynb) |
| 4 | divided between both | **CIFAR-10**, **Imagenette** (average) | which section deserves its bits, and where is the best cut? | [`4_average_datasets.ipynb`](pynq/notebooks/4_average_datasets.ipynb) |

<p align="center"><a href="docs/01-task.md#13-from-simple-to-average"><img src="figures/results/samples.png" width="100%"></a></p>

On a PYNQ-Z2, in a terminal of its Jupyter page ([over ssh](docs/14-board.md#141-prepare-the-board-once) there is one step more):

```bash
cd /home/xilinx/jupyter_notebooks
git clone https://github.com/VKHS/Mixed-Precision-YOLOv8-for-Embedded-Vision y8mix && cd y8mix
python3 pynq/setup_board.py                                            # once: compiles the processor engine, downloads the test pictures
python3 pynq/run.py mnist_w8a8 fashion_w8a8 --processor                # everything on the ARM cores
python3 pynq/run.py mnist_w8a8 fashion_packed --compare                # loads overlay/y8mix_packed.bit and compares every sum with the processor
python3 pynq/run.py fashion_planes --array planes                      # two-bit weights, no multipliers
```

On a PC the same programs run on the simulated overlay:

```bash
pip install -r requirements.txt && sudo apt-get install -y g++ verilator
python pynq/run.py mnist_w8a8 mnist_w4a4 --compare --images 50 --simulate
```

## Contents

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
| 10 | [The engine](docs/10-engine.md) | how does one circuit compute every layer? |
| 11 | [Processor and logic together](docs/11-system.md) | how do Python, a DMA and the engine work together, and where is the best cut? |
| 12 | [Verification](docs/12-verification.md) | how do we know that the bits in the file compute the network? |
| 13 | [Results](docs/13-results.md) | accuracy, speed, memory, resources, from MNIST to photographs |
| 14 | [On the board](docs/14-board.md) | how do I run it? |
| 15 | [From classes to boxes](docs/15-from-classes-to-boxes.md) | what remains on the way to the detector? |
| | [References](docs/references.md) | papers, manuals, datasets, tools |

## A short tour

### The backbone on the processor alone

The reference that the logic has to beat is not a slow program. Between a Python loop and NEON code on both cores lies a factor of several thousand:

<p align="center"><a href="docs/06-processor.md"><img src="figures/results/ps_ladder.png" width="100%"></a></p>
<p align="center"><a href="docs/06-processor.md#63-the-innermost-loop"><img src="figures/diagrams/neon.png" width="100%"></a></p>

### Which section needs its bits?

<p align="center"><a href="docs/07-precision-map.md"><img src="figures/results/sections.png" width="100%"></a></p>

### From one multiplier to 1,024 products per clock

<p align="center"><a href="docs/08-strategies.md#82-which-loops-to-unroll"><img src="figures/diagrams/loops.png" width="100%"></a></p>
<p align="center"><a href="docs/08-strategies.md"><img src="figures/results/pl_ladder.png" width="100%"></a></p>

### Three ways to turn fewer bits into fewer clocks

Four products of four-bit numbers in one DSP slice, exactly:

<p align="center"><a href="docs/09-arithmetic.md#92-packed-four-products-per-slice"><img src="figures/diagrams/packing.png" width="100%"></a></p>

Or an adder tree for every bit of the weights:

<p align="center"><a href="docs/09-arithmetic.md#93-planes-no-multipliers"><img src="figures/diagrams/planes.png" width="100%"></a></p>

### One engine for every layer

<p align="center"><a href="docs/10-engine.md"><img src="figures/diagrams/engine.png" width="100%"></a></p>
<p align="center"><a href="docs/10-engine.md#102-the-memory-of-maps"><img src="figures/diagrams/memory.png" width="100%"></a></p>

### Processor and logic together

<p align="center"><a href="docs/11-system.md"><img src="figures/diagrams/system.png" width="100%"></a></p>
<p align="center"><a href="docs/11-system.md#113-how-much-of-the-backbone-goes-into-the-logic"><img src="figures/results/cuts.png" width="100%"></a></p>

### On the chip

<p align="center"><a href="docs/13-results.md#136-the-three-overlays"><img src="figures/diagrams/floorplan.png" width="100%"></a></p>

## The repository

| folder | content |
|---|---|
| [`docs/`](docs/README.md) | the fifteen chapters |
| `y8mix/` | the backbone, its integers, the program that turns a network into commands, the clock model |
| [`train/`](train/README.md) | training in floating point and with rounding |
| [`ps/`](ps/README.md) | the processor-only engine in C++ and NEON |
| [`strategies/`](strategies/README.md) | one convolution with growing parallelism |
| [`rtl/`](rtl/README.md), [`hls/`](hls/README.md) | the engine in Verilog with three arrays, and in HLS C++ |
| [`overlay/`](overlay/README.md), [`vivado/`](vivado/README.md) | bitstreams, the circuit around the engine, two ways to build them |
| [`pynq/`](pynq/README.md) | the program on the board: driver, command line, notebooks |
| [`sim/`](sim/README.md), `tb/`, `tests/` | every version against the reference |
| [`experiments/`](experiments/README.md), [`results/`](results/README.md) | the scripts behind the numbers, and the numbers |
| [`figures/`](figures/README.md) | the programs that draw every figure |
| [`data/`](data/README.md), [`weights/`](weights/README.md) | datasets (downloaded), trained integer networks |

## Run everything

```bash
scripts/run_all.sh          # tests, simulations, experiments, tables, figures; about an hour on two cores
```

[GitHub Actions](.github/workflows/ci.yml) repeats the checks on every push, from the arithmetic through the simple and the average datasets to the gates in the bitstreams, and keeps the results as artifacts. Two more workflows [train the networks](.github/workflows/training.yml) and
[build the bitstreams](.github/workflows/overlay.yml) on GitHub's processors.

## License

[MIT](LICENSE) for everything in this repository. The datasets belong to their owners, see [references](docs/references.md#datasets). The published weights of YOLOv8n, which `train/train.py --published` downloads, are Ultralytics' and licensed under AGPL-3.0.
