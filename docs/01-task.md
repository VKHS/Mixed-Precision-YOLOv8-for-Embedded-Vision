# 1 · The task

An image classifier says what a picture contains. An object detector also says where. Both begin with the same work: a *backbone* turns millions of pixels into a few hundred maps of features. In YOLOv8n, the smallest detector of its family, the backbone takes more than a third of all products, and it is the part that this project
moves into programmable logic.

This repository builds the classifier first. It keeps the backbone of YOLOv8n and replaces everything behind it by the simplest possible end: an average over the last map, and one row of weights per class.

<p align="center"><img src="../figures/diagrams/task.png" width="100%" alt="The detector YOLOv8n and the classifier made of the same backbone with an average and a linear layer behind it"></p>

## 1.1 Why begin with a classifier

**One number judges it.** A classifier is right or wrong, and the share of right answers says how good it is. A detector is judged by the overlap of boxes, by precision and recall at several thresholds, and for small, medium and large objects. If fewer bits hurt, a classifier shows it at once, and shows which section of the backbone is to blame.

**The hardware is the same.** Convolutions, C2f blocks, SPPF, fixed-point arithmetic, the memory of the maps, the driver: nothing of this knows what follows the backbone. What is built and verified here can be used in front of the neck and the head of the detector. [Chapter 15](15-from-classes-to-boxes.md) says what has to be added.

**It can start small.** A digit of 28 × 28 pixels passes through a shortened backbone in a tenth of a millisecond. The first layer, the first block, the first network can be compared number by number before the pictures grow.

## 1.2 The question

A weight or a pixel of a map is usually a number of eight bits. The logic of an FPGA is free to use any other width, and every bit costs wires, memory and arithmetic. So:

> **How many bits does each section of the backbone need, separately for weights and maps, and what does the hardware gain from the bits that are left out?**

The two halves belong together. An answer in accuracy alone is not enough, because some savings are worthless: a multiplier that is built for eight bits does not become faster when it gets four. [Chapter 7](07-precision-map.md) measures the first half, [chapter 9](09-arithmetic.md) builds three kinds of arithmetic for the second, and
[chapter 13](13-results.md) puts them into one picture.

## 1.3 From simple to average

Four datasets, each harder than the one before:

<p align="center"><img src="../figures/results/samples.png" width="100%" alt="Test pictures of the four datasets MNIST, Fashion-MNIST, CIFAR-10 and Imagenette"></p>

<!-- table:datasets -->
| dataset | content | pictures | training / test |  |
|---|---|---|---|---|
| MNIST | digits | 28 × 28, grey | 60,000 / 10,000 | simple |
| Fashion-MNIST | clothes, shoes, bags | 28 × 28, grey | 60,000 / 10,000 | simple in format, harder in content |
| CIFAR-10 | animals and vehicles | 32 × 32, colour | 50,000 / 10,000 | average |
| Imagenette | photographs, ten classes of ImageNet | 160 × 160, colour | 9,469 / 3,925 | average, large pictures |
<!-- end -->

The fourth, Imagenette, is a subset of ImageNet with ten easily distinguished classes, from the *tench*, a fish, to the *parachute*. Its photographs have 160 × 160 pixels, the format for which YOLOv8n was made, and they allow the use of the published weights.

## 1.4 The way through this repository

The order is the one in which such a system is built.

1. **Everything on the processor** ([chapter 6](06-processor.md)). The two ARM cores run the complete classifier, from a loop in Python to hand-written vector instructions. This version defines what is right, and how fast the logic has to be to be worth the effort.
2. **The precision map** ([chapter 7](07-precision-map.md)). Every section is rounded alone, then all of them together, then they are trained again.
3. **The logic, step by step** ([chapter 8](08-strategies.md)). One multiplier, a pipeline, parallel inputs, outputs and pixels.
4. **Three kinds of arithmetic** ([chapter 9](09-arithmetic.md)): two products per DSP slice, four products per DSP slice, no multipliers at all.
5. **The engine** ([chapter 10](10-engine.md)), which computes every layer of the backbone one after the other with any of the three.
6. **Processor and logic together** ([chapter 11](11-system.md)): where to divide the network, and what it costs to move maps.

## 1.5 What is measured

| quantity | how |
|---|---|
| accuracy | the integer network on the complete test set; the choice of bits uses other pictures, held out of the training set |
| time in the logic | clocks of the Verilog, simulated with the driver, the DMA and a model of the memory bus; at 100 MHz |
| time on the processor | the machine code of the ARM program in an emulator that counts instructions and simulates the caches, with the published timings of the Cortex-A9 |
| resources and clock rate | the placed and routed designs from which the `.bit` files are made |
| moved data | the words of the two transfers |
| correctness | every integer of every layer, compared between all versions |

The numbers come from simulation, emulation and place-and-route. [Section 14.4](14-board.md#144-what-to-measure-first) lists what to measure first on a board, and `pynq/run.py` does it.
