# 12 · Verification

How do we know that the bits in the file compute the network? By comparing integers, at every step from the training to the bitstream. There is one definition of what is right, [`y8mix/integers.py`](../y8mix/integers.py), and everything else is compared with it.

<p align="center"><img src="../figures/diagrams/checks.png" width="100%" alt="The chain of checks from the training over Python, C++, Verilog and HLS to the gates read back from the bitstream"></p>

## 12.1 The reference

The reference is written to be read: matrix products over whole maps, exact because double precision holds 53 bits, and the five lines of [Section 5.2](05-integers.md#52-one-output-from-the-sum-to-the-code). It is itself compared with the training model: no code of any layer differs by more than one, and the accuracies agree.

## 12.2 Random networks are better tests than trained ones

A trained network uses a small part of what the arithmetic must be able to do. Its weights are small, its sums stay in the middle of their range, its zero points are always the same few numbers. An error at the edge would remain hidden until another network finds it.

[`sim/vectors.py`](../sim/vectors.py) makes networks of the same shape with random numbers. Some outputs have only the largest weights, all positive, all negative, or mixed, so that the sums reach the limits of their 25 bits. Tables are random, so that a wrong position is always visible. Zero points take every value.

For each combination of array, dataset and precision, a picture goes through the simulated Verilog, and after every layer the map is read back and compared, word by word:

<!-- table:checks -->
| network with random numbers | bits | words compared, per array | different, `fixed` | `packed` | `planes` |
|---|---|---:|---:|---:|---:|
| MNIST | 8 / 8 | 8,448 | 0 | 0 | 0 |
| MNIST | 4 / 4 | 4,224 | 0 | 0 | 0 |
| MNIST | `4/8 4/4 8/4 4/4` | 4,736 | 0 | 0 | 0 |
| MNIST | 2 / 8 | 8,448 | 0 | 0 | 0 |
| MNIST | `2/4 4/4 8/8 2/4` | 5,376 | 0 | 0 | 0 |
| CIFAR-10 | 8 / 8 | 61,440 | 0 | 0 | 0 |
| CIFAR-10 | 4 / 4 | 30,720 | 0 | 0 | 0 |
| CIFAR-10 | `8/8 4/8 4/4 4/4 8/8` | 47,616 | 0 | 0 | 0 |
| Imagenette | 8 / 8 | 106,000 | 0 | 0 | 0 |
| Imagenette | `8/8 4/8 4/4 4/4 4/4 8/8` | 79,400 | 0 | 0 | 0 |
<!-- end -->

`python sim/test_rtl.py` repeats this in a minute.

## 12.3 The clocks

The simulation also counts. [`y8mix/clocks.py`](../y8mix/clocks.py) predicts the number of clocks of any network from about forty lines of rules, and its result has to equal the counter of the simulated engine exactly, in all combinations. After that it can be trusted for questions that would take too long to simulate: which assignment of bits is fastest, or
where to divide a network.

## 12.4 The bus

In the chip the engine does not get its words at once. The memory controller needs time for an answer, other parts of the chip use the DRAM as well, and a burst may pause in the middle. `sim/test_overlay.py` runs the board program against the complete overlay twice, once with a fast memory and once with a slow one that answers after 90 clocks and
pauses at random in 60 % of all clocks. The numbers must be the same, and only the time may change. A checker watches the protocol of the bus: every burst ends where it should, no signal changes while it waits.

This test found the only mistake in the overlay that the tests of the engine could not see: the identification register returned a wrong number, because a parameter without a declared width had become 32 bits wide in a place for eight.

The notebooks run on the same simulated board, and one of them found a mistake in the driver. Twenty colour pictures with their travelling weights are 8.5 MB, but the length register of the DMA has 23 bits and ends at 8 MB. The transfer never came to its end, exactly as it would have on the real board. Since then the driver divides long batches,
and [`tests/test_driver.py`](../tests/test_driver.py) watches that it does.

## 12.5 The bits themselves

A bitstream passes through synthesis, placement, routing and the translation into configuration bits. Each of these programs could contain an error. The last test therefore ignores all of their files and begins with the `.bit`:

1. [`overlay/readback.py`](../overlay/readback.py) reads the 32 million bits and decides from the description of the chip which of the wires are connected and what every look-up table, memory and DSP slice does. No bit that is set may remain without a meaning.
2. The result, a circuit of 10,000 to 40,000 look-up tables without any names, is written as Verilog.
3. The board program runs on it, with the same pictures and the same bus as before.

<!-- table:bitstream -->
| file | closed switches | look-up tables | flip-flops | bits without a meaning | values compared | different | clocks |
|---|---:|---:|---:|---:|---:|---:|---|
| `y8mix_fixed.bit` | 223,840 | 10,049 | 9,928 | 0 | 61,500 | 0 | equal |
| `y8mix_packed.bit` | 249,642 | 12,586 | 12,075 | 0 | 61,500 | 0 | equal |
| `y8mix_planes.bit` | 486,317 | 35,613 | 27,506 | 0 | 82,000 | 0 | equal |
<!-- end -->

The values and the clocks are those of the original Verilog. The `.hwh` files next to the bitstreams are read with PYNQ's own parser, which has to find the registers at the right address ([`tests/test_overlay_files.py`](../tests/test_overlay_files.py)). What this test cannot show is the timing. For it there is the analysis of the place-and-route tool, which states for every path how long a signal takes. The three designs reach <!-- v:mhz.range -->134 to 158<!-- /v --> MHz and are used at 100.

## 12.6 Continuous integration

Every push to this repository repeats the chain on GitHub's processors, from simple to average: processor program, Verilog, HLS C++, driver and overlay with MNIST and Fashion-MNIST, then CIFAR-10, and the comparison of the documents with the stored results. Changes of texts alone only get a short check of links and numbers. The logs, tables and pictures of each run are kept as
[artifacts](https://github.com/VKHS/Mixed-Precision-YOLOv8-for-Embedded-Vision/actions). More workflows wait to be started, here and in every fork: one trains the networks, one trains a network on [your own pictures](16-make-it-yours.md#161-your-pictures), one builds [bitstreams](16-make-it-yours.md#163-your-arithmetic) from the Verilog and simulates the gates in them. The programs of the board also run
with the versions of Python and NumPy that PYNQ 2.7 and 3 bring along, and the notebook for the browser begins in an empty folder with the older Verilator of Ubuntu 22.04.
