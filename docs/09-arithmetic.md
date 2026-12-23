# 9 · Making bits pay

A network with four bits is smaller. Whether it is also faster depends on the arithmetic. The accelerator exists with three kinds, which are exchanged like a cartridge: the same control, the same memories, the same commands and the same driver.

| | `fixed` | `packed` | `planes` |
|---|---|---|---|
| made of | 128 DSP slices | 128 DSP slices | 256 adder trees in look-up tables |
| products per clock, weights of 8 bits | 256 | 256 | 256 |
| weights of 4 bits | 256 | **512** if the maps have 4 bits too, otherwise 256 | **512** |
| weights of 2 bits | 256 | like 4 bits | **1,024** |
| what the bits of the maps change | memory, transfers | speed, memory, transfers | memory, transfers |

## 9.1 `fixed`: two products per slice

A row of the weight memory has 64 bits for each of the eight inputs, and 512 bits in total. With eight-bit weights this is one weight for each of eight outputs:

<p align="center"><img src="../figures/diagrams/words.png" width="100%" alt="How a row of the weight memory holds eight weights of eight bits, sixteen of four bits or thirty-two of two bits for each input"></p>

The first array is built for this case. A DSP slice gets two neighbouring pixels and one weight. The pixels stand in the wide operand, 16 bits apart, and one multiplication gives both products, one in the lower bits, one in the upper bits:

> (x₁ · 2¹⁶ + x₀) · w = x₁w · 2¹⁶ + x₀w

Eight slices form a cascade. Each adds its two products to those of the slice above, over wires that exist for this purpose beside the slices. After eight slices the 48 bits contain two sums of eight products.

There is one difficulty. The lower sum may be negative or larger than 16 bits, and then it borrows from the upper one or carries into it. The usual remedy is to accept a small error or to keep the numbers so small that it cannot happen. Here the overlap is computed. Three bits of the upper sum are calculated a second time beside the slices, with a
few look-up tables per product; comparing them with the same three bits in the slice shows how much the lower sum has added. The figure below shows the details. Both sums are exact, for every input.

Weights of four bits run on this array at the speed of eight. They need half the memory: two weights share a byte, and the row is read twice.

## 9.2 `packed`: four products per slice

<p align="center"><img src="../figures/diagrams/packing.png" width="100%" alt="Four products of four-bit numbers in one DSP slice: how the operands are placed, and how the four results are taken apart"></p>

If weights and pixels have four bits, two of each fit into the operands of the same slice, and one multiplication gives four products [[18]](references.md)[[19]](references.md):

> (x₁ · 2²⁰ + x₀) · (w₁ · 2¹⁰ + w₀) = x₁w₁ · 2³⁰ + x₁w₀ · 2²⁰ + x₀w₁ · 2¹⁰ + x₀w₀

Now each slice works for two outputs, the array for 16 instead of eight, with the same 512 bits of weights per clock. A sum of eight products is at most 8 · 15 · 7 = 840 and fits into a field of ten bits plus sign, so a field can only lack a single one, borrowed by a negative field below. Whether it does is a question of parity: the lowest bit of a sum
is odd if an odd number of its products is odd, and that is one exclusive-or per slice.

The array still knows the first mode. A layer with eight bits, in weights or in maps, gets eight outputs per clock; a layer with four bits in both gets 16. The mode is a field of the command, so it can change from layer to layer.

The price of the second mode is <!-- v:cost.packed.lut -->1,776<!-- /v --> look-up tables, for the additional sums and the parities. No slice and no memory is added.

## 9.3 `planes`: no multipliers

<p align="center"><img src="../figures/diagrams/planes.png" width="100%" alt="An array without multipliers: every bit of the weights selects pixels for an adder tree of its own, and the sums are shifted and added"></p>

The third array does not multiply. A weight is a sum of powers of two, and the products with eight pixels can be sorted by these powers: first add up all pixels whose weight has bit 0 set, then all pixels whose weight has bit 1 set, and so on. Each of these *planes* of bits is a selection and an adder tree. In the end the sums of the planes are
shifted and added; the highest plane counts negative [[20]](references.md).

64 trees per pixel, one for each bit of a row of the weight memory, are enough for 8 weights of eight bits, 16 of four, or 32 of two. Only the last step differs, the way in which neighbouring planes are put together.

A tree for eight inputs has seven adders if it is built as in a textbook. Here it has three. The four sums of neighbouring inputs, a + b, are the same for all 64 trees of a pixel, so they are computed once in front of the array. In every tree two bits of the weights then choose one of the four numbers 0, a, b and a + b, and this selection fits into the
same look-up tables as the addition behind it. The trees shrink by a third, and the result comes one clock earlier.

Two properties make this array interesting for mixed precision:

* **The cost follows the bits of the weights alone.** The pixels keep eight bits in every mode. A section may have four-bit weights and eight-bit maps and still run at double speed, and this is the combination that hurts accuracy least ([chapter 7](07-precision-map.md)).
* **The DSP slices stay free**, 204 of 220, for a neck or a head, or for a second engine.

The price is space. The array needs <!-- v:cost.planes.lut -->19,956<!-- /v --> look-up tables, four times as many as the packed one.

## 9.4 What each saves

<p align="center"><img src="../figures/results/resources.png" width="100%" alt="Bar chart: look-up tables, flip-flops, DSP slices and block memories of the three overlays"></p>

<!-- table:resources -->
| overlay with DMA | look-up tables | flip-flops | DSP slices | block memories | largest clock rate |
|---|---:|---:|---:|---:|---:|
| `fixed` | 8,895 (17 %) | 9,928 (9 %) | 144 (65 %) | 107 (76 %) | 158 MHz |
| `packed` | 10,752 (20 %) | 12,075 (11 %) | 144 (65 %) | 107 (76 %) | 150 MHz |
| `planes` | 25,858 (49 %) | 27,506 (26 %) | 16 (7 %) | 107 (76 %) | 134 MHz |
<!-- end -->

A bit is saved three times: in the memory, on the bus and in the arithmetic. The first two savings are the same for all three arrays. They already matter: with four-bit weights the CIFAR-10 network fits into the chip and the transfer per picture shrinks from 435 to 31 KB. The third saving exists only where the arithmetic was built for it. `fixed` is
the reminder: **the number of bits in the network does not make hardware faster. Hardware that can use them does.**

## 9.5 Which one to choose

* **`packed`** is the first choice. It costs little more than `fixed`, it is never slower, and it doubles the speed of every section that tolerates four bits in both places.
* **`planes`** is the fastest, and the best for networks whose maps need eight bits or whose weights tolerate two. It leaves the DSP slices free but fills most of the chip.
* **`fixed`** is the baseline of the study, and the array of choice if a network has eight bits everywhere.
