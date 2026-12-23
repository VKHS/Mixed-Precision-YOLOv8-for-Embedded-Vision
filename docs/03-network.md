# 3 · The network

The classifier is the backbone of YOLOv8n, layer by layer and with the same names, followed by an average and a linear layer. For small pictures it is cut short.

<p align="center"><img src="../figures/diagrams/network.png" width="100%" alt="The layers of the backbone of YOLOv8n, section by section, and how they are cut short for small pictures"></p>

## 3.1 Three blocks

**Conv** is a convolution of 3 × 3, a normalisation, and the function SiLU, `x · sigmoid(x)`. With a stride of two it halves the width and the height of the map, while the number of channels doubles.

**C2f** looks at the map more closely at the same resolution. A convolution of 1 × 1 prepares the channels, which are then divided into two halves. One half is kept. The other passes through one or two *bottlenecks*, pairs of 3 × 3 convolutions whose result is added to their input. All halves, the untouched one and the result of every bottleneck,
are laid side by side, and a last 1 × 1 convolution mixes them. The network can so combine features of different depth, and in training the error reaches the early layers on short ways.

**SPPF** closes the backbone. Three maximum filters of 5 × 5 follow each other, and their results are laid side by side. A value of the third has seen 13 × 13 cells of the map: enough to connect distant parts of a picture.

For the hardware this means: only two kinds of convolution (1 × 1 and 3 × 3), one maximum filter, additions of maps, and many places where maps are divided and joined. [Section 10.2](10-engine.md#102-the-memory-of-maps) shows how dividing and joining cost nothing.

## 3.2 Sections

A *section* is everything that happens at one resolution: the convolution that halves the picture, and the C2f block behind it. It is the unit of this whole study. A section has one number of bits for its weights and one for its maps, written `weights/maps`, and a network is a row of such pairs:

```
4/8 4/8 4/4 4/4 4/4        five sections of the CIFAR-10 network
4/4                        a single pair holds for all sections
```

Sections are also the places where the backbone can be divided between processor and logic, and where a detector takes its maps out.

<!-- table:sections -->
The complete backbone, for photographs of 160 × 160 pixels:

| section |  | products | weights | its last map, 8 bits |
|---:|---|---:|---:|---:|
| 1 | Conv, 80 × 80 | 5 % | 0.1 % | 102 KB |
| 2 | Conv + C2f, 40 × 40 | 19 % | 0.9 % | 51 KB |
| 3 | Conv + C2f, 20 × 20 | 27 % | 5.3 % | 26 KB |
| 4 | Conv + C2f, 10 × 10 | 27 % | 21.3 % | 13 KB |
| 5 | Conv + C2f, 5 × 5 | 19 % | 59.4 % | 6 KB |
| 6 | SPPF, 5 × 5 | 4 % | 12.9 % | 6 KB |
<!-- end -->

The products are spread rather evenly over the inner sections: each time the picture is halved, there are four times fewer pixels and four times more pairs of channels. The weights are not: nearly all of them sit in the deep sections. This is why the early sections decide how large the memory of the maps must be, and the deep ones how large the memory of the weights.

## 3.3 Pictures of 32 × 32

YOLOv8n divides the sides of the picture by 32. A picture of 32 × 32 pixels would end as a single cell. Two changes keep the maps large enough:

* For **MNIST and Fashion-MNIST** the backbone stops after the third section, followed by its SPPF block. The last map has 4 × 4 cells.
* For **CIFAR-10** the first two convolutions keep the resolution, as is usual for networks on this dataset, and the backbone ends one section later. The last map has 8 × 8 cells.
* **Imagenette** uses the complete backbone.

<!-- table:networks -->
| network | picture | sections | convolutions | weights | products per picture | last map |
|---|---|---:|---:|---:|---:|---:|
| MNIST, Fashion-MNIST | 32 × 32 × 1 | 4 | 15 | 89,856 | 2,064,384 | 4 × 4 × 64 |
| CIFAR-10 | 32 × 32 × 3 | 5 | 22 | 391,088 | 49,725,440 | 8 × 8 × 128 |
| Imagenette | 160 × 160 × 3 | 6 | 27 | 1,267,968 | 100,761,600 | 5 × 5 × 256 |
<!-- end -->

The network for CIFAR-10 has half as many products as the one for photographs, although its pictures have 25 times fewer pixels: it is the price of the first two strides.

## 3.4 The first layer

The first convolution of YOLOv8n has a stride of two and three input channels. Hardware that reads eight channels per pixel would leave most of its multipliers idle. The same convolution can be written differently: every square of 2 × 2 pixels becomes one pixel with four times the channels.

```
160 × 160 × 3, kernel 3 × 3, stride 2      ->      80 × 80 × 12, kernel 2 × 2, stride 1
```

The nine weights of a colour find their places among the 16 positions of the folded kernel; the other seven are zero. The result is the same, number for number. The picture needs half the memory, 12,800 words instead of 25,600, and only so it fits into the chip. The steps become fewer as well: eight instead of nine for four pixels in
colour, four instead of nine in grey. `y8mix/data.py` contains the two lines of NumPy, `train/export.py` moves the weights.

## 3.5 The end

Behind the backbone follow an average over the cells of the last map and a linear layer with ten outputs. Together they are less than 0.04 % of all products, and they run on the processor in every version. For the logic this has an advantage: what leaves the chip is a map, as in the detector.
