# 4 · Training

Three steps lead from pictures to an integer network: training in floating point, choosing the bits, training once more with the rounding in the loop. Everything runs on ordinary processors; the jobs of [`train/jobs.json`](../train/jobs.json) use the four cores of GitHub's runners.

## 4.1 Pictures for learning, for deciding, for reporting

Every dataset is divided into three parts. The network learns from the first. All decisions, above all which section gets how many bits, are made on the second, which is held out of the training pictures. The third, the official test set, only reports. A precision map that had been made with the test pictures would describe the test
pictures, not the network.

| | learn | decide | report |
|---|---:|---:|---:|
| MNIST, Fashion-MNIST | 55,000 | 5,000 | 10,000 |
| CIFAR-10 | 45,000 | 5,000 | 10,000 |
| Imagenette | 8,469 | 1,000 | 3,925 |

Small random changes keep the network from learning the pictures by heart: shifts of two to four pixels, mirrored pictures (not for digits), a grey square at a random place, and for photographs random crops that show 35 to 100 % of the picture.

## 4.2 In floating point

Stochastic gradient descent with momentum, a learning rate that rises for an epoch and then follows a cosine to zero, weight decay on the weights of the convolutions, label smoothing of 0.1. Normalisation, SiLU and rounding are one C function ([`train/fused.c`](../train/fused.c)) that passes over the memory once; this makes training on a processor about
twice as fast as the separate operations of PyTorch.

<!-- table:training -->
| dataset | epochs | held-out pictures, % | test pictures, % |
|---|---:|---:|---:|
| MNIST | 16 | 99.50 | 99.57 |
| Fashion-MNIST | 40 | 92.92 | 93.21 |
| CIFAR-10 | 48 | 92.58 | 92.64 |
| Imagenette, from the published backbone | 60 | 93.80 | 93.55 |
<!-- end -->

**Photographs start from the published weights.** The backbone of YOLOv8n was trained on COCO, with boxes of 80 kinds of objects. Its features carry over: with a linear classifier behind the frozen backbone, 87.6 % of the Imagenette test pictures are right, before a single convolution has been trained. After 60 epochs of training everything together it is
<!-- v:float.imagenette_published -->93.6<!-- /v --> %. The same network from random weights reaches less, with four times as many epochs:

<!-- table:published -->
| Imagenette | epochs | test pictures, % |
|---|---:|---:|
| published backbone, only the classifier trained | – | 87.64 |
| published backbone, everything trained | 60 | 93.55 |
| from random numbers | 240 | 88.97 |
<!-- end -->

The files of the published weights are licensed under AGPL-3.0, so networks derived from them are not stored in this repository. `python train/train.py imagenette --published` downloads the original file, checks it, and trains them on your computer in about half an hour. The Imagenette networks in `weights/` start from random numbers.

## 4.3 Rounding in the loop

A network that is trained in floating point and then rounded loses accuracy. A network that has met the rounding in training learns to live with it. During the second phase every weight and every map is rounded in the forward pass exactly as the hardware will do it, while the backward pass treats the rounding as if it were not there (the
*straight-through estimator* [[6]](references.md)).

**Steps of the maps** are learned. A map with 4 bits has 16 codes; the distance between two codes, the *step*, decides whether small differences or large values are kept. The step is a parameter like a weight, with a gradient of its own (LSQ [[7]](references.md)).

**Steps of the weights** follow the weights. Each output channel has its own step. With eight bits it is chosen so that the largest weight just fits. With four or two bits this would waste codes on a few outliers, so 17 steps are tried and the one with the smallest squared error is taken, again for every batch.

**The statistics of the normalisation are measured again.** Every convolution is followed by a normalisation whose mean and variance were measured in training. Rounding shifts them a little in every layer, and the shifts add up. Before the network is used, the mean and variance of every channel are measured once more on a few thousand training
pictures, with the rounding switched on. No weight changes and no label is needed. The effect is larger than one would expect:

<!-- table:statistics -->
| held-out pictures, % | floating point | 4 / 8 bits: rounded → statistics measured again | 4 / 4 bits: rounded → statistics measured again |
|---|---:|---:|---:|
| MNIST | 99.5 | 99.5 → **99.5** | 99.4 → **99.4** |
| Fashion-MNIST | 92.7 | 92.2 → **92.5** | 88.8 → **91.6** |
| CIFAR-10 | 92.5 | 89.4 → **92.0** | 87.7 → **90.6** |
| Imagenette | 93.8 | 79.9 → **93.1** | 67.8 → **91.3** |
<!-- end -->

This step alone turns a useless four-bit network into a good one, in seconds. Any experiment that compares numbers of bits without it measures mostly the shifted statistics.

## 4.4 What the second phase gains

<!-- table:qat -->
| test pictures, % | bits | floating point | rounded, not trained | trained with rounding |
|---|---|---:|---:|---:|
| MNIST | 8 / 8 | 99.6 | 99.6 | **99.6** |
|  | 4 / 4 | 99.6 | 99.4 | **99.5** |
|  | 2 / 4 | 99.6 | 11.3 | **99.4** |
| Fashion-MNIST | 8 / 8 | 93.2 | 93.2 | **93.2** |
|  | 4 / 4 | 93.2 | 88.9 | **92.4** |
|  | 2 / 4 | 93.2 | 14.6 | **90.0** |
| CIFAR-10 | 8 / 8 | 92.6 | 91.9 | **92.5** |
|  | 4 / 4 | 92.6 | 87.5 | **91.9** |
|  | 2 / 4 | 92.6 | 11.7 | **90.9** |
| Imagenette | 8 / 8 | 93.6 | 93.4 | **93.5** |
|  | 4 / 4 | 93.6 | 69.9 | **92.7** |
|  | 2 / 4 | 93.6 | 10.4 | **90.4** |
<!-- end -->

With eight bits there is nothing to repair. With four bits, 8 to 16 epochs bring back most of the loss. With two bits the network does not work at all before the second phase and comes within a few points of the original after it: three values per weight, −1, 0 and 1 times the step of the channel, are enough for most of what the network has
learned.

## 4.5 Doing it yourself

```bash
pip install -r requirements.txt torch opencv-python-headless
python -m y8mix.data cifar10                                                        # downloads and checks the pictures
python train/train.py cifar10 --epochs 48                                           # floating point: hours on four cores
python experiments/precision_map.py cifar10 build/train/cifar10.pt                  # how many bits does each section need?
python train/train.py cifar10 --resume build/train/cifar10.pt --quantised 8 \
       --precisions "8/8" "8/8 4/4 4/4 4/4 4/4"                                     # rounding in the loop, any assignment
python train/export.py build/train/cifar10_w4a4.pt                                  # integers -> weights/cifar10_w4a4.npz
python experiments/accuracy.py cifar10_w4a4                                         # the integers on the test set
```
