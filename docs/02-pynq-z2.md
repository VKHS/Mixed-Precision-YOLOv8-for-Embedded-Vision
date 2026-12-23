# 2 · The PYNQ-Z2

<p align="center"><img src="../figures/diagrams/zynq.png" width="100%" alt="Block diagram of the Zynq XC7Z020 on the PYNQ-Z2: two ARM cores with caches and DRAM, and the programmable logic with look-up tables, DSP slices and block memories"></p>

The PYNQ-Z2 carries a Zynq XC7Z020: two ARM cores and a field of programmable logic on the same piece of silicon. Linux runs on the cores, and with it Python, Jupyter and the `pynq` package, which loads a bitstream into the logic and gives access to its registers.

## 2.1 Two ways to compute

**The processing system (PS)** is a computer. Two Cortex-A9 cores at 650 MHz execute one instruction after the other, two at best in a clock. Each core has a NEON unit that treats 16 bytes with one instruction. A multiplication of eight pairs of bytes takes one instruction, so the upper limit is about 8 products per clock and core, and
ten billion products per second for both. Loading, adding and storing leave about a third of it ([chapter 6](06-processor.md)).

**The programmable logic (PL)** is not a computer but the material for one. Its clock is slow, 100 MHz here. In exchange everything in it works in every clock: 220 multipliers, 140 memories, 53,200 look-up tables, all at the same time if the design can feed them.

| | PS | PL |
|---|---|---|
| clock | 650 MHz | 100 to 200 MHz |
| products of bytes per clock | 16 (both cores) | 440 with two per DSP slice, 880 with four, more in look-up tables |
| width of a number | 8, 16, 32 bits | any |
| memory next to the arithmetic | 32 KB per core | 630 KB, 140 independent memories |
| good at | decisions, files, pictures of any size, everything that is rarely done | the same simple operation, millions of times |

The last two rows decide the division of labour. The convolutions go into the logic. Reading the picture, choosing the class, and in a detector the sorting and discarding of boxes remain on the processor.

## 2.2 The budgets

**DSP slices: 220.** Each is a multiplier of 25 × 18 bits with an adder of 48 bits behind it. One product of two bytes uses less than half of it. [Chapter 9](09-arithmetic.md) puts two and four products into one slice.

**Block memories: 140** of 36 Kbit, 630 KB together. The important property is not the size but the number: each delivers up to 72 bits per clock at one port, all of them together 10,000 bits. The DRAM delivers 64 per port. The weights of the smallest network stay in the chip, those of the CIFAR-10 network do so with four bits but not with
eight, and those of the network for photographs, 1.27 million, travel with every picture.

**Look-up tables: 53,200.** Each computes any function of six bits. A multiplier of 4 × 4 bits takes about a dozen, an adder one per bit. They also hold everything else: loops, addresses, selectors, the DMA.

**The way to the DRAM.** Four high-performance ports (HP) of 64 bits connect the logic with the memory controller. One port at 100 MHz carries 800 MB per second in each direction. A general-purpose port (GP) of 32 bits is for registers.

## 2.3 A first estimate

Even before a line of code it is possible to say what is within reach. The time of a picture is the number of products divided by products per second:

<!-- table:estimate -->
| network | products | processor, 16 per clock at 650 MHz | logic, 256 per clock at 100 MHz |
|---|---:|---:|---:|
| MNIST, Fashion-MNIST | 2.1 million | 0.20 ms | 0.08 ms |
| CIFAR-10 | 49.7 million | 4.78 ms | 1.94 ms |
| Imagenette | 100.8 million | 9.69 ms | 3.94 ms |
<!-- end -->

The estimate for the logic assumes 256 products in every clock, without a pause. [Chapter 13](13-results.md) shows what remains of it: 72 to 90 % for networks with eight bits.

## 2.4 What a bitstream is

The logic is configured by 32 million bits. They say what every look-up table computes, which wires are connected, and what the memories contain at the start. The file `.bit` holds them. The file `.hwh` next to it describes the design for the PYNQ library: the clock, the blocks, their addresses. Both are in [`overlay/`](../overlay/README.md)
for each of the three versions of the accelerator:

```python
from pynq import Overlay
overlay = Overlay("y8mix_packed.bit")      # reads y8mix_packed.hwh as well, sets the clock, writes the bits
overlay.dma.mmio.read(0x60)                # the first register of the design answers
```
