# 8 · Strategies for the logic

The processor needs 16 to 18 ms for a CIFAR-10 picture. What can the logic do with the same integers? This chapter climbs a ladder. Every rung is a circuit that exists as Verilog, was simulated with a real layer, and was synthesised, so that speed and cost can be read side by side.

<p align="center"><img src="../figures/results/pl_ladder.png" width="100%" alt="Bar chart: one convolution with growing parallelism, from one multiplier to 1,024 products per clock, with the time and the resources of every step"></p>

The layer is the first convolution inside the first bottleneck of the CIFAR-10 network: 32 × 32 pixels, 16 inputs, 16 outputs, 3 × 3, together 2,359,296 products. The first five rungs are one file, [`strategies/ladder.v`](../strategies/ladder.v), with different parameters. The last four are the arrays of the accelerator.

## 8.1 One multiplier

**Step by step.** The first circuit is a program in logic: read a pixel and a weight, multiply, add, count, and again. A product takes four clocks. The layer takes 9.4 million clocks, 94 ms. The complete network would need two seconds, a hundred times longer than the processor.

**Pipeline.** While the second product is being added, the third can already be multiplied and the fourth be read. Registers between the steps make this possible: every step works in every clock, each on another product. The circuit is as large as before and four times faster.

This is already the best that one multiplier can do, a hundred million products per second. The processor does three billion. The first lesson about programmable logic is that **it is not fast, it is wide**. A slow clock is made up for by doing hundreds of things at once.

## 8.2 Which loops to unroll

A convolution consists of six loops. Executing several passes of a loop at the same time is called *unrolling*. Which loop is chosen decides what the copies of the circuit can share, and what each of them needs for itself [[21]](references.md).

<p align="center"><img src="../figures/diagrams/loops.png" width="100%" alt="The six loops of a convolution, and the block of eight inputs, eight outputs and four pixels that the hardware computes in every clock: 256 products"></p>

**Eight inputs.** Eight pixel channels and eight weights are read as words of 64 bits, multiplied, and added by a tree of seven adders. A factor of eight for eight multipliers, and hardly any other cost.

**Eight outputs.** Eight such rows work on the same pixel with different weights. The pixel is read once, but 64 weights per clock are needed. This decides the memory: 512 bits in every clock. No external memory of this board delivers them; the weights have to wait in the block memories of the chip.

**Four pixels.** Four copies of everything use the same 64 weights for four neighbouring pixels. The memory of the weights stays as it is, the memory of the maps has to deliver four pixels per clock.

Now there are 256 products per clock, 9,222 clocks for the layer, a thousand times faster than the first rung. But the circuit needs 256 multipliers, and the chip has 220.

## 8.3 More products per slice

A DSP slice multiplies 25 × 18 bits. A product of two bytes uses a fraction of it. The next rungs, explained in [chapter 9](09-arithmetic.md), use the slices better:

**Two products per slice** need the same weight for both, and this is what two neighbouring pixels have. 128 slices do the work of 256. The adders move into the slices as well, whose second half is an adder with 48 bits.

**Four products per slice** become possible when pixels and weights both have four bits.

**No multipliers.** A weight of four bits selects which multiples of the pixel are added. Adders are made of look-up tables, and the chip has plenty of those: 256 adder trees take <!-- v:ladder.planes.lut -->20<!-- /v --> thousand of them, and the speed follows the number of bits.

With two bits the last design could do 1,024 products per clock, but in this layer it does 508. It computes 32 outputs at once and the layer has only 16. **Unrolling wastes what a layer does not have**, and the more is unrolled, the more often this happens. [Section 13.4](13-results.md#134-how-well-the-array-is-used) counts how often.

## 8.4 One engine or one circuit per layer

There are two ways to build a network from such arrays.

**One circuit per layer.** Every layer gets its own array, just large enough that all layers need the same time. They work like stations of an assembly line, each on another part of the picture. No map is ever stored completely, only a few lines per layer. FINN and hls4ml generate such designs [[22]](references.md). They are unbeatable for small networks.
For the networks here the numbers speak against them:

<!-- table:dataflow -->
| network | circuits | clocks per picture of the engine | products per clock that all circuits need together for the same speed | per circuit | products per clock for one pixel per clock |
|---|---:|---:|---:|---:|---:|
| MNIST | 15 | 7,064 | 297 | 5 to 42 | 8,064 |
| CIFAR-10 | 22 | 113,776 | 446 | 4 to 42 | 48,560 |
| Imagenette | 27 | 297,531 | 354 | 3 to 25 | 15,744 |
<!-- end -->

At the speed of the engine, a circuit per layer needs about as many products per clock, but divided among 22 or 27 arrays, each with its own weights, buffers and control. A small layer cannot use its multipliers fully, because it cannot have half of one. And the network is part of the circuit: another number of bits, another picture size, or a
detector instead of a classifier means another design.

**One engine for all layers.** One large array computes one layer after the other. It is described by numbers, sizes, addresses and bits, that arrive as commands. The array has to fit layers of very different shape, and between two layers it runs empty for a few clocks. In exchange every multiplier serves every layer, and the four networks of this
repository, with any assignment of bits, run on the same bitstream. This is the design of [chapter 10](10-engine.md).

## 8.5 Where the maps live

The last strategic question is about memory, not arithmetic. The simplest engine reads the maps of a layer from the DRAM and writes the result back, layer by layer. It needs little memory in the chip, and the processor could compute any layer in between. But every map crosses the bus twice, and the maps of the early layers are large. The
simulation of the same engine in both ways:

<!-- table:travelling -->
| `packed` | bits | words, maps in the chip | words, maps travel | transfers | transfers, maps travel | clocks | clocks, maps travel |
|---|---|---:|---:|---:|---:|---:|---:|
| MNIST | 8 / 8 | 384 | 5,952 | 2 | 39 | 10,812 | 31,131 (2.9 ×) |
| MNIST | 4 / 4 | 320 | 3,104 | 2 | 39 | 7,064 | 18,743 (2.7 ×) |
| CIFAR-10 | 8 / 8 | 2,048 | 85,504 | 2 | 55 | 214,680 | 349,000 (1.6 ×) |
| CIFAR-10 | 4 / 4 | 1,536 | 43,264 | 2 | 55 | 113,776 | 185,426 (1.6 ×) |
<!-- end -->

With the maps in the chip the bus carries the picture and the last map, nothing else. With travelling maps it carries 10 to 40 times more words, in 39 or 55 transfers instead of two, and a picture takes 1.6 to 2.9 times as long. For a digit the transfers now cost more than the arithmetic. On a real board every transfer also has to be started by
the processor.

So the maps stay in the chip. For pictures of up to 160 × 160 pixels they fit into 128 KB, if a result may overwrite the part of its source that is no longer needed. This is the reason for the picture size of the last dataset, and for tiles in a detector with larger pictures ([Section 15.3](15-from-classes-to-boxes.md#153-larger-pictures)).
