# 5 · Integers

After training there are no real numbers left. This chapter defines the arithmetic that every version of the classifier computes: the reference in NumPy, the C++ program, the Verilog, the HLS version, and the gates of the bitstream. The definition fits into the head of [`y8mix/integers.py`](../y8mix/integers.py).

## 5.1 Codes

A map with *A* bits contains codes from 0 to 2ᴬ − 1. One of them, *z*, stands for the number zero, and neighbouring codes are one *step* apart:

> value = step · (code − z)

SiLU has a small negative dip, at most −0.278, so *z* is a small number, for example 9 with eight bits and 1 with four. A weight with *W* bits is a whole number between −(2ᵂ⁻¹ − 1) and 2ᵂ⁻¹ − 1: ±127, ±7, or −1, 0, 1. The smallest negative number is not used, so the range is symmetric and there is no zero point to subtract.

Weights have one step per output channel, maps one step for the whole map.

## 5.2 One output, from the sum to the code

<p align="center"><img src="../figures/diagrams/integers.png" width="100%" alt="From a sum of products to a code: offset, factor, shift and the SiLU table, with the number of bits after every step"></p>

```
a = sum of w · x                          25 bits
t = clamp(((a + b) · m) >> s, 0, 1023)    b: 25 bits, m: 17 bits, s: 13 to 28
y = table[t]                              8 or 4 bits
```

Three integers per output channel replace everything that the trained network does after the convolution. *b* contains the offset of the normalisation, corrects for the zero point of the input, and adds the half that turns cutting off into rounding. *m* and *s* contain the step of the weights, the step of the input, and the scale of the
normalisation.

**The table is SiLU and the rounding to *A* bits in one.** Its 1,024 positions cover exactly the inputs between which the code still changes: to the left of the first position the result is *z*, to the right of the last one the largest code. So no position is wasted on the flat ends, and even with eight bits there are four positions per code.
The table costs 1 KB per map; a look-up costs nothing beside a multiplication.

The same three steps serve all precisions. What changes with the number of bits is only the size of *w* and *x* and the content of the table.

## 5.3 Maps that meet

In a C2f block several maps are laid side by side, and a bottleneck adds its input to its result. If every map had its own step, each meeting would need a multiplication to bring them to a common one. Instead, maps that meet share a step from the beginning, in training as well:

* Laying maps side by side is then free. The numbers are used as they are.
* An addition is an addition of codes: `y = clamp(y + x′ − z, 0, 2ᴬ − 1)`.
* The maximum filter of SPPF compares codes and needs no arithmetic at all.

Outside the picture a convolution reads *z*, the code of zero.

## 5.4 Never too large

A sum of up to 1,152 products can become large. For every channel of every network, `Network.check()` computes the largest and the smallest value that any picture could produce, from the signs of the weights, and compares them with the 25 bits of the sum. If the check passes, no overflow is possible, whatever the camera sees. The same is done for
the 16-bit sums of the NEON version ([Section 6.3](06-processor.md#63-the-innermost-loop)) and the packed sums in the DSP slices ([Section 9.2](09-arithmetic.md#92-packed-four-products-per-slice)).

## 5.5 How exact is it?

The training model computes with rounded real numbers, the hardware with integers. They are not the same, because the shifter has 17 bits and the table 1,024 positions. Compared layer by layer with the same input, no code differs by more than one, and the accuracies on the test sets agree:

<!-- table:integers -->
| dataset | bits | training model | integers |
|---|---|---:|---:|
| MNIST | 8 / 8 | 99.60 % | 99.58 % |
| MNIST | 4 / 4 | 99.50 % | 99.51 % |
| Fashion-MNIST | 8 / 8 | 93.18 % | 93.20 % |
| Fashion-MNIST | 4 / 4 | 92.44 % | 92.36 % |
| CIFAR-10 | 8 / 8 | 92.51 % | 92.49 % |
| CIFAR-10 | 4 / 4 | 91.92 % | 91.90 % |
| Imagenette | 8 / 8 | 93.48 % | 93.43 % |
| Imagenette | 4 / 4 | 92.66 % | 92.41 % |
<!-- end -->

From here on there is no "almost". All versions compute the same integers, and every test in this repository compares for equality.
