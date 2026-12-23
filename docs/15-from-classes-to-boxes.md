# 15 · From classes to boxes

The classifier was the first half. The project behind this repository asks the same question about a detector: does one precision policy preserve both the right labels and accurately placed boxes? This chapter lists what is already there, what has to be added, and where the new difficulties are.

## 15.1 What can be used as it is

| part | in the detector |
|---|---|
| blocks, commands, memory, the three arrays | the backbone of YOLOv8n is exactly the network that was used for Imagenette; the published weights load with `y8mix/weights.py` |
| rounding, statistics, training with rounding | the same code; the loss is that of the detector |
| clock model, simulation, bitstream, driver | the same; a detector is another list of commands |
| the C++ engine on the processor | its convolutions can compute the neck and the head |

## 15.2 Three maps instead of one

The neck of YOLOv8n reads the maps behind the sections P3, P4 and P5. The engine can send any map at any time with the command `READ`, also in the middle of the list. The maps stay in the chip until the next layer that overwrites them, so three `READ` commands at the right places are all that changes:

```
... RUN 4.cv2   READ P3   RUN 5 ... RUN 6.cv2   READ P4   RUN 7 ... RUN 9.cv2   READ P5   END
```

For a picture of 160 × 160 pixels these are 20 × 20 × 64, 10 × 10 × 128 and 5 × 5 × 256 codes, together 45 KB with eight bits and half of it with four. At 800 MB per second this takes 56 µs, one percent of the time of the backbone.

The bits of these three maps have a second meaning. They are the input of the neck, which runs on the processor with eight bits. A section can compute with four bits and still deliver its last map with eight.

## 15.3 Larger pictures

A detector needs more pixels than a classifier, because the objects are smaller than the picture. The time grows with the number of pixels:

<!-- table:sizes -->
| picture | products of the backbone | `packed`, 8 / 8 bits | `packed`, 4 / 4 bits | pictures per second, 4 / 4 bits |
|---|---:|---:|---:|---:|
| 160 × 160 | 101 million | 5.5 ms | 3.0 ms | 336 |
| 320 × 320 | 403 million | about 22.0 ms | about 11.9 ms | about 84 |
| 416 × 416 | 681 million | about 37.2 ms | about 20.1 ms | about 50 |
| 640 × 640 | 1,612 million | about 88.1 ms | about 47.6 ms | about 21 |

The first row is measured in simulation, the others are scaled with the number of pixels and leave out the overlap of tiles.
<!-- end -->

The memory of the maps is the first limit. The map behind the first convolution of a picture of 320 × 320 has 160 × 160 × 16 values, 400 KB, three times more than the chip keeps. Three ways lead out:

* **Tiles.** The first two sections are computed in overlapping parts, everything behind them for the whole picture. The overlap costs time: a value behind the second section has seen 23 × 23 pixels, so each inner edge needs 11 more. Behind the third section it is 95 × 95, so the tiles should end early. `Program(net, array, sections=2)`
  already makes the commands for a part of the sections; the parts have to be cut and put together.
* **Four bits in the first sections** halve the maps, if the precision map allows it.
* **Rows instead of maps**: the first layers keep only the rows that they still need. This is the way of the designs with one circuit per layer ([Section 8.4](08-strategies.md#84-one-engine-or-one-circuit-per-layer)).

## 15.4 Another measure

For a classifier a precision map contains accuracies. For a detector each cell needs several numbers, because errors have several kinds:

* **AP at an overlap of 0.5** counts whether objects are found and named.
* **AP at 0.75, and the mean from 0.5 to 0.95** also ask how well the boxes fit.
* **AP for small, medium and large objects** shows which of the three maps suffers.
* **The recall without a limit for the score** separates objects that are not seen from objects that are seen with too little confidence.

The interesting case is an assignment that keeps the first number and loses the second. The box of YOLOv8 is computed from a distribution over 16 distances per side, so small errors of the maps move edges by fractions of a cell: 8, 16 or 32 pixels per cell, depending on the map.

## 15.5 A plan

1. **Reference.** YOLOv8n with a fixed size, 160 or 320 pixels, on a fixed set of pictures with boxes. The integer backbone replaces the original one, the rest stays in floating point. Its AP is the number to defend.
2. **Precision map of the detector**, with `experiments/precision_map.py` and the AP in place of the accuracy. First without training. The statistics of the normalisation must be measured again here as well.
3. **Compare the two maps**, that of the classifier and that of the detector. Do the same sections suffer? If so, the cheap experiment with labels can replace the expensive one with boxes.
4. **Three `READ` commands**, the neck and the head on the processor, first in the simulation, then on the board.
5. **Tiles**, if 160 pixels are not enough.
6. **Everything at once**: AP, latency, pictures per second with processor and logic working at the same time, moved data, resources.

Steps 1 to 4 need no new hardware. The bitstreams of this repository are ready for them.
