# 7 · The precision map

How many bits does each section need? The question is answered by asking the network: a trained network is rounded in one place, everything else stays in floating point, and the held-out pictures are classified again.

## 7.1 One section at a time

<p align="center"><img src="../figures/results/sections.png" width="100%" alt="Precision map: accuracy that each section of the backbone loses when its weights or its maps are rounded to eight, seven, down to two bits, for four datasets"></p>

`experiments/precision_map.py` makes these maps without training anything. The step of every map is the one with the smallest squared error on a few hundred pictures, the statistics of the normalisation are measured again after each rounding ([Section 4.3](04-training.md#43-rounding-in-the-loop)), and then the held-out pictures are
classified. The reference without rounding goes through the same step, so that the numbers show rounding and nothing else.

**How to read it.** A number is the loss in points of accuracy against this reference. The held-out sets have 5,000 pictures, for photographs 1,000, so differences of a few tenths of a point, for photographs of up to one point, are chance.

<!-- note:sections -->
* **From eight to four bits hardly anything happens.** No single section of any network loses more than 0.9 points (Imagenette, section 1).
* **Two bits are the limit**, and here the sections differ. The most sensitive place is section 2 of the Imagenette network, 8.5 points for its weights.
* **The second section is the most delicate one for weights** (MNIST, Fashion-MNIST, CIFAR-10, Imagenette). It is the first with a C2f block, has only 16 to 48 channels, and everything behind it has to work with its result.
* **The deep sections and SPPF tolerate most.** They have many channels, and errors in one are compensated by others. They also contain most of the weights, so two bits save most where they hurt least.
<!-- end -->

## 7.2 All sections together

<p align="center"><img src="../figures/results/grid.png" width="100%" alt="Precision map for all sections together: points lost for two to eight bits of the weights and two to eight bits of the maps, on four datasets"></p>

The second map rounds all sections in the same way. It has the shape of a corner: as long as weights and maps both have at least five bits, hardly anything happens. At four bits the loss begins, and at two bits it is large in both directions. Losses do not add up exactly; two harmless roundings in a row can do harm, because the second sees the
distortions of the first.

## 7.3 From the map to an assignment

There are 6 pairs of 8, 4 and 2 bits that the hardware distinguishes, and with five sections 7,776 assignments. Training each of them is out of the question, so the choice is made in three steps:

1. **Estimate.** The losses of the single sections are added. This is wrong in detail, but it sorts the assignments well.
2. **Count.** For the assignments with the smallest estimated losses, the clocks on each kind of array are computed with the clock model. An assignment is kept if no other is both faster and better.
3. **Ask.** The assignments on this border are rounded and measured, again without training.

Then one is chosen for each array and trained with rounding in the loop. For CIFAR-10 two candidates per array went through the training, and the held-out pictures decided: for `packed` the assignment in the table against `8/8 4/4 4/4 4/4 4/4` (92.5 against 92.4 %), for `planes` against `4/8 4/8 4/8 2/8 2/8` (both 92.3 %, but a fifth
faster).

<!-- table:mixed -->
| dataset | array | weights / maps, section by section | clocks | clocks with 8 / 8 |
|---|---|---|---:|---:|
| MNIST | planes | `4/4 4/4 2/8 2/4` | 5,852 | 10,722 |
| Fashion-MNIST | packed | `4/8 4/4 4/4 4/4` | 7,638 | 10,812 |
| Fashion-MNIST | planes | `4/8 4/8 2/8 2/4` | 5,867 | 10,722 |
| CIFAR-10 | packed | `4/8 4/8 4/4 4/4 4/4` | 146,788 | 214,680 |
| CIFAR-10 | planes | `4/8 4/8 2/8 2/8 2/8` | 76,155 | 214,560 |
| Imagenette | packed | `8/8 4/4 4/4 4/4 4/4 4/4` | 311,993 | 550,350 |
| Imagenette | planes | `4/8 4/8 4/8 2/8 2/8 2/8` | 207,718 | 550,194 |
<!-- end -->

The choice differs between the arrays, and this is the point: **which bits are worth saving depends on the arithmetic.** For the array with packed multipliers only sections with four bits in *both* places are faster. For the planes the maps may keep eight bits at no cost, and every bit of a weight counts, so two bits are worth it wherever
the network tolerates them.

## 7.4 After training

<!-- table:qat2 -->
| test pictures, % | 8 / 8 | 4 / 8 | 4 / 4 | 2 / 8 | 2 / 4 | mixed for `packed` | mixed for `planes` |
|---|---:|---:|---:|---:|---:|---:|---:|
| MNIST | 99.58 | 99.61 | 99.51 | 99.44 | 99.33 | – | 99.53 |
| Fashion-MNIST | 93.20 | 93.11 | 92.36 | 91.59 | 90.16 | 92.58 | 92.88 |
| CIFAR-10 | 92.49 | 92.25 | 91.90 | 91.74 | 90.75 | 92.28 | 91.99 |
| Imagenette | 93.43 | 93.27 | 92.41 | 90.98 | 90.06 | 92.76 | 93.32 |
<!-- end -->

The second phase of training repairs most of the damage and changes the picture:

* **Four bits are enough for simple and average pictures.** The loss against eight bits is at most one point.
* **Two bits in every section cost points**, more for harder datasets.
* **Mixed assignments are as good as four bits everywhere, or better, at nearly the speed of two.** They spend the bits where the map has shown a loss. For photographs, weights of two bits in the last three sections cost next to nothing, if the first three sections keep four and all maps eight.

## 7.5 What fewer bits do to a map

<p align="center"><img src="../figures/results/rounding.png" width="100%" alt="Maps of three layers for a picture of a shoe, with 8 / 8, 4 / 4 and 2 / 4 bits: edges and shapes survive"></p>

With four bits a map has 16 levels, and the eye can count them. Edges and shapes survive. What disappears are weak answers near zero, and small differences between strong ones. The class is decided by averages over many channels, in which such errors cancel. [Notebook 3](../pynq/notebooks/3_simple_datasets.ipynb) looks at the pictures whose
answer changes when eight bits become four: they are the ones for which the two best classes had been close before.

A detector is less forgiving in one respect. A box is a position, not an average, and a small distortion of a map may move it by a pixel. Whether the same assignment serves both is the question of the project behind this repository, and [chapter 15](15-from-classes-to-boxes.md) prepares it.
