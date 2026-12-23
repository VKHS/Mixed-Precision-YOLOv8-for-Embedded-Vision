# 16 · Make it yours

A fork of this repository is a complete workshop. You change one thing, a command says whether the result is right, and GitHub's processors do the heavy work: they train networks and turn Verilog into bitstreams. That is free for public repositories, and it needs no Vivado, no PyTorch and no Linux on your side, only a browser.

| you change | what you touch | what says that it is right | time |
|---|---|---|---|
| [the pictures](#161-your-pictures) | a folder with one subfolder per class | the accuracy on pictures that the training has not seen; every sum of the logic against the processor | 2 to 10 minutes |
| [the bits](#162-your-bits) | one line of numbers | the same | minutes |
| [the arithmetic](#163-your-arithmetic) | one Verilog file with 127 lines | every word of every layer against the integer reference | 15 seconds to simulate, half an hour to a bitstream |
| [the board](#164-your-board) | seven pins | a report from the board itself | two minutes |

**Begin like this.** Press *Fork* on GitHub. In your fork open *Actions* and press the green button: GitHub switches the workflows of a new fork off until you allow them. From then on every push checks everything ([`verification`](../.github/workflows/ci.yml)), and two more workflows wait for you under *Run workflow*: `own pictures` and `overlay`. What they make lies under *Artifacts*, at the end of the page of each run.

## 16.1 Your pictures

A class is a folder, and the name of the folder is the name of the class:

```
my_pictures/
    ripe/       IMG_0001.jpg   IMG_0002.jpg   ...
    unripe/     IMG_0801.jpg   ...
```

**In the browser.** Commit the folder to your fork, or put it as a `.zip` where a link can reach it. Then *Actions* → *own pictures* → *Run workflow*, and enter the folder or the link. The page of the run shows how good the network is, and the artifact contains it.

**On your computer**, with the same program:

```bash
pip install -r requirements.txt torch opencv-python-headless
python train/own.py --demo                                    # a first try: drawn shapes, two minutes
python train/own.py my_pictures --published                   # yours
python pynq/run.py my_pictures_w4a4 --compare --simulate --images 50       # the simulated logic
```

The three overlays stay as they are. The engine is not built for one network: sizes, commands and weights come through the same stream as the pictures. On the board only two files are new, `weights/my_pictures_w4a4.npz` and, for the accuracy, `data/my_pictures_test.npz`.

Three examples, trained by this workflow on GitHub's processors:

<!-- table:own -->
| pictures | to train | to test | size | time, four cores | floating point | 8 / 8 bits | 4 / 4 bits | logic, 4 / 4 bits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 classes: photographs of dogs, churches and golf balls, `--published` | 450 | 1,203 | 160&nbsp;×&nbsp;160 | 10&nbsp;min | 97.3&nbsp;% | 97.3&nbsp;% | **96.8&nbsp;%** | 2.98&nbsp;ms |
| 2 classes: ants and bees, the pictures of PyTorch's tutorial, `--published` | 244 | 153 | 160&nbsp;×&nbsp;160 | 2&nbsp;min | 88.9&nbsp;% | 89.5&nbsp;% | **87.6&nbsp;%** | 2.98&nbsp;ms |
| 4 classes: drawn circles, squares, stars and triangles, `--demo` | 4,800 | 1,200 | 64&nbsp;×&nbsp;64 | 2&nbsp;min | 99.3&nbsp;% | 99.6&nbsp;% | **99.5&nbsp;%** | 1.07&nbsp;ms |
<!-- end -->

One hundred and fifty photographs per class and ten minutes are enough for classes that differ clearly, because the training does not begin with nothing: `--published` starts from what YOLOv8n has learnt on COCO. Two insects are harder, and there more pictures help more than more bits.

| your pictures | options |
|---|---|
| photographs, some dozens to some thousands per class | `--published`. The published weights are licensed under AGPL-3.0, and so is what you derive from them |
| many thousands, or a network with a licence of your own choice | none: the training begins with random numbers and takes longer |
| small and simple: digits, symbols, parts on a plain ground | `--size 32 --grey` |
| left and right differ: letters, traffic signs | `--no-mirror` |
| speed counts more than detail | `--size 96` or `--size 64`; the time falls with the number of pixels |

The memory of the maps in the chip ends at 160 × 160 pixels. The number of classes is free, because the last step, from the features to the classes, runs on the processor.

## 16.2 Your bits

A precision is a pair of numbers, *bits of the weights / bits of the maps*, for the whole backbone or for each of its six sections:

```bash
python train/own.py my_pictures --published --precisions 8/8 "8/8 4/4 4/4 4/4 4/4 4/4" "4/8 4/8 4/8 2/8 2/8 2/8"
```

Which section deserves its bits? `experiments/precision_map.py` asks each of them alone, and [chapter 7](07-precision-map.md) shows how to read the answer. Which bits pay is decided by the array ([chapter 9](09-arithmetic.md)):

| array | what fewer bits give |
|---|---|
| `fixed` | smaller files, no speed |
| `packed` | twice the products per clock where weights **and** maps have at most four bits |
| `planes` | twice the products with weights of four bits, four times with two bits, for maps of any width |

## 16.3 Your arithmetic

This is the heart of the accelerator, and a good place for an idea of your own. An array gets the weights of eight inputs for eight outputs and four pixels with these eight inputs, 256 products in every clock, and it has to deliver the right sums. The rest of the engine does not ask how.

<p align="center"><img src="../figures/diagrams/own.png" width="100%" alt="Timing diagram of an array: the row of the weights comes seven clocks before the pixels, and the sums leave some clocks after the last step, four outputs per clock"></p>

[`rtl/mx_array_own.v`](../rtl/mx_array_own.v) is such an array in its plainest form: three of the four pixels get their products from DSP slices, one multiplier each, the fourth from look-up tables, because the chip has no more slices; behind them stands a tree of adders with a register in every row. It passes every test, and it can be built and used as it is:

<!-- table:template -->
| array | products per clock with 8, 4, 2 bits | look-up tables | flip-flops | DSP slices | possible clock |
|---|---:|---:|---:|---:|---:|
| `fixed` | 256, 256, 256 | 8,895&nbsp;(17&nbsp;%) | 9,928 | 144 | 158&nbsp;MHz |
| `packed` | 256, 512, 512 | 10,752&nbsp;(20&nbsp;%) | 12,075 | 144 | 150&nbsp;MHz |
| `planes` | 256, 512, 1,024 | 25,858&nbsp;(49&nbsp;%) | 27,506 | 16 | 134&nbsp;MHz |
| `own`, the template | 256, 256, 256 | 18,279&nbsp;(34&nbsp;%) | 11,603 | 208 | 102&nbsp;MHz |
<!-- end -->

So the template fills nearly all DSP slices of the chip and computes no more than `fixed` does with two thirds of them. There is room for a better idea.

1. **Change** the part between the headings *the arithmetic* and *four outputs per clock leave*. `STAGES` is the number of clocks that your version takes.
2. **Simulate** the engine with it. Ten networks, every word of every layer, 15 seconds. A wrong word is reported with its layer, row and column:

   ```bash
   python sim/test_rtl.py --arrays own       # 356,408 words compared, 0 wrong
   python sim/test_overlay.py --arrays own   # with registers, DMA and driver
   ```

   If the way through your array has another length, the test prints the number that belongs into `y8mix/clocks.py`.
3. **Push.** The workflow [`overlay`](../.github/workflows/overlay.yml) sees that this file has changed. It synthesises, places and routes the design, writes the bitstream, takes it apart into gates again, and lets these gates classify pictures. The page of the run shows how large and how fast your design is, and why, if it does not fit.
4. **Run it.** Copy `y8mix_own.bit` and `y8mix_own.hwh` from the artifact into `overlay/` on the board:

   ```bash
   python3 pynq/report.py --arrays own
   ```

An array that delivers sixteen or thirty-two outputs per clock needs one word more: `mode()` in [`y8mix/program.py`](../y8mix/program.py) decides how the rows of the weights are filled, and 2 or 3 stand for these two cases, as in `planes`.

| an idea | why it could pay |
|---|---|
| DSP slices at twice the clock | 128 slices would give 512 products of eight bits, or 1,024 of four bits |
| weights recoded in steps of two bits, after Booth | half as many rows of adders for eight bits, so `planes` would be twice as fast there |
| weights of three bits | between the loss of two bits and the price of four |
| weights that are powers of two | a product is then a shift |
| products of four times four bits from tables | the DSP slices become free for the sections with eight bits |

## 16.4 Your board

| board | what to do |
|---|---|
| PYNQ-Z2 | the files in `overlay/` are made for it |
| PYNQ-Z1, Arty Z7-20 | the same chip in the same package, and the LEDs of the overlay lie at the same pins: load the same files |
| Zybo Z7-20 and other boards with an XC7Z020 in this package | write their LEDs into [`overlay/pynq_z2.xdc`](../overlay/pynq_z2.xdc) and build again; nothing else is connected to a pin |
| boards with an XC7Z010 | the chip has 60 block memories and 80 DSP slices, so the engine has to become smaller: half the pixels, half the memory of maps |
| Zynq UltraScale+, for example the Kria KV260 | the engine is plain Verilog without vendor blocks; [`vivado/build.tcl`](../vivado/build.tcl) is the place to begin |

`python3 pynq/report.py` asks a board all the questions of [chapter 14](14-board.md) at once: are the sums right, how many clocks does the logic need, when does Python have the answer, how fast do the ARM cores compute, and up to which clock do the sums stay right? The answer is a page in Markdown. [Send it](https://github.com/VKHS/Mixed-Precision-YOLOv8-for-Embedded-Vision/issues/new?template=board.yml), and it becomes a row of [Section 14.5](14-board.md#145-reports-from-boards).

## 16.5 Projects

Some ideas, from an afternoon to a thesis. Each has a first step that already works.

| project | what you learn | where it begins | size |
|---|---|---|---|
| Measure the three overlays: time, power, highest clock | Zynq, PYNQ, measuring | `pynq/report.py` and a meter in the supply line | an afternoon |
| Sort something that lies on your desk, live from a USB camera | collecting pictures, training, PYNQ | [16.1](#161-your-pictures), then `Classifier` in a loop over camera frames | a weekend |
| Processor and logic at the same time: the next picture is prepared while the last one is computed | threads, DMA, latency against throughput | `Accelerator` in [`pynq/y8board.py`](../pynq/y8board.py), [Section 11.4](11-system.md) | a week |
| The HLS engine on the board, and what it costs next to the Verilog | Vitis HLS, comparing designs | [`hls/`](../hls/README.md) | a week or two |
| An array that beats `packed` with four bits | DSP48E1, look-up tables, timing | [16.3](#163-your-arithmetic) | weeks |
| Tiles: pictures of 320 × 320 pixels and more | memory, scheduling | [Section 15.3](15-from-classes-to-boxes.md#153-larger-pictures) | weeks |
| The precision map of the detector: do labels and boxes suffer in the same sections? | detection, average precision, quantisation | [Section 15.5](15-from-classes-to-boxes.md#155-a-plan) | a thesis |
| Neck and head of YOLOv8 in the logic | the whole path from pixels to boxes | [chapter 15](15-from-classes-to-boxes.md) | a thesis |

If you build one of them, tell us in an [issue](https://github.com/VKHS/Mixed-Precision-YOLOv8-for-Embedded-Vision/issues/new/choose): a link from here to your fork is a good end of such a project. What a pull request should contain is written in [CONTRIBUTING](../CONTRIBUTING.md).
