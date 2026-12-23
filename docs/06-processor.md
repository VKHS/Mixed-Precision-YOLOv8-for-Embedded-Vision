# 6 · Entirely on the processor

How fast is the classifier without any logic? The answer depends more on the program than on the processor. The same picture of CIFAR-10 takes between a minute and a sixtieth of a second:

<p align="center"><img src="../figures/results/ps_ladder.png" width="100%" alt="Bar chart: time for a CIFAR-10 picture on the processor, from a Python loop with a minute to NEON code on two cores with 17 milliseconds"></p>

Every version computes the same integers. The bars are ranges because the speed of the DRAM is only known within limits; [Section 6.6](#66-how-the-times-were-obtained) explains the model.

## 6.1 Python, and why its loops cannot work

Six nested loops in Python are the shortest way to write a convolution ([notebook 1](../pynq/notebooks/1_on_the_processor.ipynb) does it for the first layer). For every product the interpreter fetches two objects from lists, checks their types, creates a new number and counts references: <!-- v:py.instructions -->788<!-- /v --> instructions for
one multiplication. NumPy passes whole matrices to compiled loops and is a hundred times faster. For the reference this is enough, for a camera it is not.

## 6.2 C++

The textbook version (`conv_plain` in [`ps/engine.cpp`](../ps/engine.cpp)) consists of the same loops. The compiler turns them into six instructions per product and has no choice but to do one product after the other, because the loop over the channels ends too early to be worth a vector.

In the second version (`conv_compiler`) the loops are rearranged so that the innermost one runs over many neighbouring numbers, and GCC produces vector instructions by itself. This gains only a quarter. The compiler must guarantee that no sum of 16 bits overflows, so it widens every number to 32 bits before it adds. The knowledge that would allow
more, that a weight never exceeds 127 and a code never 128 after shifting, is not in the program text.

## 6.3 The innermost loop

The third version is written for the NEON unit of the Cortex-A9. The unit holds 16 registers of 16 bytes, starts one instruction per clock, and multiplies eight pairs of bytes into eight numbers of 16 bits.

<p align="center"><img src="../figures/diagrams/neon.png" width="100%" alt="The innermost loop in NEON: sixteen input channels of two pixels times the weights of four outputs, 128 products per pass"></p>

One pass of the loop takes 16 input channels of two neighbouring pixels and multiplies them with the weights of four outputs: 128 products. Four outputs at once, because then each pixel is loaded once and used four times. Two pixels at once, because then the weights are used twice. More does not fit into the registers.

**Eight bits.** The largest product, 127 × 128, fills half the range of 16 bits. After two products the sum has to be folded into 32 bits, with an instruction of its own. The order of the instructions is written by hand: a product is ready six clocks after its start, and in these six clocks something else is always there to do.

**Four bits.** The numbers still take a byte of the register each; the NEON unit has no smaller ones. But the products are smaller, 7 × 128 at most, so 36 of them fit into 16 bits, or 312 if the map has four bits as well. The folds move out of the loop, and a third of the instructions disappears.

This is all that a processor can make of fewer bits. The time falls by a sixth, not by half:

<!-- table:ps -->
| network | bits | one core | two cores | products per clock and core |
|---|---|---:|---:|---:|
| MNIST | 8 / 8 | 1.57 to 1.73 ms | **0.82 to 0.90 ms** | 2.1 |
|  | 4 / 8 | 1.50 to 1.66 ms | **0.78 to 0.86 ms** | 2.2 |
|  | 4 / 4 | 1.38 to 1.54 ms | **0.72 to 0.80 ms** | 2.4 |
| CIFAR-10 | 8 / 8 | 30.3 to 34.1 ms | **15.8 to 17.8 ms** | 2.6 |
|  | 4 / 8 | 28.2 to 32.1 ms | **14.7 to 16.7 ms** | 2.8 |
|  | 4 / 4 | 25.3 to 29.2 ms | **13.2 to 15.2 ms** | 3.2 |
| Imagenette | 8 / 8 | 64.5 to 78.8 ms | **33.6 to 41.0 ms** | 2.6 |
|  | 4 / 8 | 60.4 to 74.7 ms | **31.5 to 38.9 ms** | 2.8 |
|  | 4 / 4 | 54.5 to 68.8 ms | **28.4 to 35.8 ms** | 3.1 |
<!-- end -->

**Two bits** gain nothing more. With weights of −1, 0 and 1 the multiplications could be replaced by additions, but on this processor both take the same time, and the loads remain.

## 6.4 Around the loop

<p align="center"><img src="../figures/diagrams/ps_engine.png" width="100%" alt="One layer on two cores: each core computes half of the rows; for every row three lines of the source and four filters go into the NEON loop, then the sums through position and table"></p>

**Lines.** For every row of the result, the three rows of the source are copied into a small buffer, with a border around them and only the channels that the layer reads. The copy pays for itself: the loop then runs over contiguous memory in the fastest cache, and the border needs no special cases.

**Weights in reading order.** At the start of the program the weights are sorted once into the order in which the loop will use them, four outputs interleaved.

**The table.** Offset, factor and shift are computed for four sums at once. The look-up in the SiLU table is done value by value, because NEON cannot read four different addresses. Positions and look-ups together take a quarter of the time of a CIFAR-10 picture and a
third of the time of a digit.

**Two cores.** Each core computes half of the rows. They meet after every layer. On two cores this kind of work was measured to be 1.92 times faster than on one [[14]](references.md), and this factor is used here.

## 6.5 Where the time goes

<!-- table:ps_sections -->
| 8 / 8 bits, one core | section | time | share | products per clock |
|---|---|---:|---:|---:|
| CIFAR-10 | Conv, 32 × 32 | 0.86 ms | 3 % | 0.8 |
|  | Conv + C2f, 32 × 32 | 9.2 to 9.6 ms | 31 % | 2.0 |
|  | Conv + C2f, 16 × 16 | 9.6 to 10.0 ms | 32 % | 2.8 |
|  | Conv + C2f, 8 × 8 | 8.8 to 11.2 ms | 29 % | 3.3 |
|  | SPPF, 8 × 8 | 1.67 to 2.01 ms | 6 % | 2.6 |
| Imagenette | Conv, 80 × 80 | 6.5 to 7.2 ms | 10 % | 1.2 |
|  | Conv + C2f, 40 × 40 | 14.4 to 15.2 ms | 23 % | 2.0 |
|  | Conv + C2f, 20 × 20 | 15.0 to 15.6 ms | 23 % | 2.8 |
|  | Conv + C2f, 10 × 10 | 13.6 to 16.7 ms | 21 % | 3.3 |
|  | Conv + C2f, 5 × 5 | 11.8 to 18.2 ms | 18 % | 3.0 |
|  | SPPF, 5 × 5 | 2.7 to 3.7 ms | 4 % | 2.7 |
<!-- end -->

The time follows the products. The early sections are a little slower per product, because their layers have few channels: for 16 inputs a sum takes only three passes of the loop, and the work around it counts more.

The average and the linear layer take 0.03 ms. They stay on the processor from here on.

## 6.6 How the times were obtained

The ARM program was compiled for the Cortex-A9 and executed in QEMU, an emulator that knows what each instruction does but not how long it takes. A small plugin ([`ps/profile`](../ps/README.md)) counts how often every block of instructions is executed and passes every memory access through a simulation of the two data caches. A model of the
pipeline, with the latencies of ARM's manual [[13]](references.md), turns the counts into clocks. Misses are charged with times that were measured on boards with the same chip; they differ by a factor of four between linear and scattered reading, and this is the width of the ranges.

For Python the emulator counts the instructions, and the range assumes between 0.5 and 1 instructions per clock.

`pynq/run.py mnist_w8a8 --processor` measures the real times on a board.

## 6.7 The task for the logic

A photograph of 160 × 160 pixels takes <!-- v:ps.imagenette.w8a8 -->33.6 to 41.0<!-- /v --> ms on two cores that do nothing else. That is 25 to 30 pictures per second, with no time left for reading a camera, drawing boxes, or running the rest of a detector. The logic has to be faster by a clear factor, and it has to leave the processor free.
