# 13 · Results

Every number in this chapter is computed from the files in [`results/`](../results/README.md) by `scripts/tables.py`. Accuracies are those of the integer networks on the complete test sets. Clocks are those of the Verilog at 100 MHz.

## 13.1 Accuracy against time

<p align="center"><img src="../figures/results/pareto.png" width="100%" alt="Accuracy against time in the logic for four datasets, three arrays and all precisions: the mixed assignments for adder trees are the fastest with little loss"></p>

Up means more right answers, left means faster. The three arrays compute the same network with the same result, so a network appears at the same height three times.

<!-- note:pareto -->
* **Four bits everywhere** cost between 0.1 and 1.0 points (Imagenette) and make `packed` 1.5 to 1.9 times faster.
* **The mixed assignments for `planes`** lose 0.1 to 0.5 points against eight bits and are 1.8 to 2.8 times faster. Their weights have two bits only in the sections that tolerate them.
* **Two-bit weights in every section** are hardly faster than the mixed assignment, because the first sections cannot fill 32 outputs, and lose 0.3 to 3.4 points.
* **`fixed` stays where it is.** For it the network with four bits is only less accurate, not faster.
<!-- end -->

## 13.2 Processor against logic

<!-- table:speed -->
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
|  | `8/8 4/4 4/4 4/4 4/4 4/4` | 92.8 % |  | `packed` | **3.12 ms** | 321 | 11 to 13 × |
|  | `4/8 4/8 4/8 2/8 2/8 2/8` | 93.3 % |  | `planes` | **2.08 ms** | 481 | 16 to 20 × |
<!-- end -->

The processor column is the best version of [chapter 6](06-processor.md), hand-written NEON code on both cores. With eight bits the logic is 6 to 8 times faster, although its clock is six times slower. With bits chosen for every section it is up to 23 times faster. Even photographs leave room at more than 300 pictures per second, for larger pictures or for the rest of a detector, and the processor is free while the engine works.

## 13.3 All networks

<!-- table:all -->
| dataset | bits, weights / maps | test pictures, % | weights | clocks, `fixed` | clocks, `packed` | clocks, `planes` |
|---|---|---:|---:|---:|---:|---:|
| MNIST | 8 / 8 | 99.58 | 90 KB | 10,812 | 10,812 | 10,722 |
|  | 4 / 8 | 99.61 | 45 KB | 10,812 | 10,812 | 6,819 |
|  | 4 / 4 | 99.51 | 45 KB | 10,748 | 7,064 | 6,726 |
|  | 2 / 8 | 99.44 | 22 KB | – | – | 5,937 |
|  | 2 / 4 | 99.33 | 22 KB | – | – | 5,843 |
|  | `4/4 4/4 2/8 2/4` | 99.53 | 25 KB | – | – | 5,852 |
| Fashion-MNIST | 8 / 8 | 93.20 | 90 KB | 10,812 | 10,812 | 10,722 |
|  | 4 / 8 | 93.11 | 45 KB | 10,812 | 10,812 | 6,819 |
|  | 4 / 4 | 92.36 | 45 KB | 10,748 | 7,064 | 6,726 |
|  | 2 / 8 | 91.59 | 22 KB | – | – | 5,937 |
|  | 2 / 4 | 90.16 | 22 KB | – | – | 5,843 |
|  | `4/8 4/4 4/4 4/4` | 92.58 | 45 KB | – | 7,638 | – |
|  | `4/8 4/8 2/8 2/4` | 92.88 | 25 KB | – | – | 5,867 |
| CIFAR-10 | 8 / 8 | 92.49 | 391 KB | 214,680 | 214,680 | 214,560 |
|  | 4 / 8 | 92.25 | 196 KB | 211,142 | 211,142 | 112,467 |
|  | 4 / 4 | 91.90 | 196 KB | 210,630 | 113,776 | 111,320 |
|  | 2 / 8 | 91.74 | 98 KB | – | – | 71,045 |
|  | 2 / 4 | 90.75 | 98 KB | – | – | 69,647 |
|  | `4/8 4/8 4/4 4/4 4/4` | 92.28 | 196 KB | – | 146,788 | – |
|  | `4/8 4/8 2/8 2/8 2/8` | 91.99 | 101 KB | – | – | 76,155 |
| Imagenette | 8 / 8 | 93.43 | 1268 KB | 550,350 | 550,350 | 550,194 |
|  | 4 / 8 | 93.27 | 634 KB | 509,907 | 509,907 | 286,072 |
|  | 4 / 4 | 92.41 | 634 KB | 509,507 | 297,531 | 284,558 |
|  | 2 / 8 | 90.98 | 317 KB | – | – | 173,345 |
|  | 2 / 4 | 90.06 | 317 KB | – | – | 171,437 |
|  | `8/8 4/4 4/4 4/4 4/4 4/4` | 92.76 | 634 KB | – | 311,993 | – |
|  | `4/8 4/8 4/8 2/8 2/8 2/8` | 93.32 | 337 KB | – | – | 207,718 |
<!-- end -->

The networks for Imagenette in this table begin with the published backbone. Those in [`weights/`](../weights/README.md) begin with random numbers, take the same number of clocks, and are right for 88 to 89 % of the photographs.

## 13.4 How well the array is used

An array of 256 multipliers could do 256 products in every clock. How much of this arrives?

<!-- table:used -->
| share of the possible products | `fixed` 8 / 8 | `packed` 8 / 8 | `packed` 4 / 4 | `planes` 4 / 4 | `planes` 2 / 4 |
|---|---:|---:|---:|---:|---:|
| MNIST | 75 % | 75 % | 59 % | 60 % | 35 % |
| CIFAR-10 | 90 % | 90 % | 86 % | 87 % | 70 % |
| Imagenette | 72 % | 72 % | 69 % | 69 % | 57 % |
<!-- end -->

Three things take the rest:

* **Layers that do not fill the array.** A layer with 16 outputs uses half of an array that computes 32. This is the largest loss with two bits.
* **Short sums.** A 1 × 1 convolution with few inputs is finished before the lanes behind the array have taken the sums of the previous group.
* **The pause between two layers**, about 34 clocks. It is invisible for photographs and takes several percent for a digit, where a layer needs only a few hundred clocks.

## 13.5 The memory

<!-- table:memory -->
| `packed` | bits | weights |  | into the logic, per picture | back |
|---|---|---:|---|---:|---:|
| MNIST | 8 / 8 | 90 KB | in the chip | 15 KB | 1.0 KB |
|  | 4 / 4 | 45 KB | in the chip | 15 KB | 0.5 KB |
| CIFAR-10 | 8 / 8 | 391 KB | travel with every picture | 426 KB | 8.2 KB |
|  | 4 / 4 | 196 KB | in the chip | 27 KB | 4.1 KB |
| Imagenette | 8 / 8 | 1268 KB | travel with every picture | 1409 KB | 6.4 KB |
|  | 4 / 4 | 634 KB | travel with every picture | 775 KB | 3.2 KB |
<!-- end -->

Halving the bits halves the weights. For the CIFAR-10 network this is the step from "does not fit" to "fits", and it changes the traffic on the bus by a factor of 14. For the photograph network the weights still travel, but only half as many.

## 13.6 The three overlays

<p align="center"><img src="../figures/diagrams/floorplan.png" width="100%" alt="The three placed designs on the chip, cell by cell, with a colour for each part of the engine"></p>

<!-- table:resources2 -->
| overlay with DMA | look-up tables | flip-flops | DSP slices | block memories | largest clock rate |
|---|---:|---:|---:|---:|---:|
| `fixed` | 8,895 (17 %) | 9,928 (9 %) | 144 (65 %) | 107 (76 %) | 158 MHz |
| `packed` | 10,752 (20 %) | 12,075 (11 %) | 144 (65 %) | 107 (76 %) | 150 MHz |
| `planes` | 25,858 (49 %) | 27,506 (26 %) | 16 (7 %) | 107 (76 %) | 134 MHz |

| places for look-up tables, half a LUT each | `fixed` | `packed` | `planes` |
|---|---:|---:|---:|
| DMA and registers | 1,786 | 1,792 | 1,779 |
| control and loops | 2,455 | 2,445 | 2,573 |
| memory of maps | 0, 32 BRAM | 0, 32 BRAM | 0, 32 BRAM |
| window | 1,176 | 1,245 | 1,179 |
| array and weights | 4,417, 128 DSP, 64 BRAM | 8,144, 128 DSP, 64 BRAM | 42,645, 64 BRAM |
| lanes and tables | 3,608, 16 DSP, 11 BRAM | 3,607, 16 DSP, 11 BRAM | 3,615, 16 DSP, 11 BRAM |
<!-- end -->

Each design is built with open-source tools from the Verilog in this repository; GitHub's processors do it in five to fifteen minutes. The picture shows every placed cell. The memories of the weights and the DSP slices of the array form columns, because the chip offers them in columns; the logic gathers around them. In the third design the adder trees fill the space in
between.

## 13.7 What the bits have bought

Read together, the results answer the question of [chapter 1](01-task.md#12-the-question):

<!-- note:answer -->
1. **Weights and maps of four bits are enough** for all four datasets, if the network has been trained with them: the loss is 0.1 to 1.0 points.
2. **The first sections deserve the bits, the deep ones can save them.** This holds for every dataset, and more clearly for weights than for maps.
3. **Without measuring the statistics of the normalisation again, every such study is misleading.** For photographs at four bits this single step, which trains nothing, brings back more than twenty points.
4. **The saving must be built into the arithmetic.** The same four-bit network runs at the speed of eight bits on one array and nearly twice as fast on two others.
5. **The best assignment depends on the array.** Multipliers want four bits in both places. Planes of bits want few bits in the weights and do not care about the maps.
6. **A processor gains a sixth, the logic a factor of two.** Few bits are a reason for programmable logic, not only an optimisation of it.
<!-- end -->
