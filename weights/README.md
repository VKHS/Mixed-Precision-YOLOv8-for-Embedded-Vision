# weights · trained networks, integers only

One `.npz` per network: weights, offsets, factors and shifts of every layer, the SiLU tables, the zero points, the linear head, and the precision of every section. `y8mix.integers.Network.load` reads them, `y8mix.program.Program` turns them into commands.

| name | content |
|---|---|
| `<dataset>_w8a8`, `_w4a8`, `_w4a4`, `_w2a8`, `_w2a4` | the same bits in every section: weights, maps |
| `<dataset>_packed` | mixed precision for the array `packed`, chosen with the [precision map](../docs/07-precision-map.md) |
| `<dataset>_planes` | mixed precision for the array `planes` |

<!-- table:files -->
| file | bits, weights / maps | test pictures | size |
|---|---|---:|---:|
| `mnist_planes` | `4/4 4/4 2/8 2/4` | 99.53 % | 48 KB |
| `mnist_w2a4` | 2 / 4 | 99.33 % | 43 KB |
| `mnist_w2a8` | 2 / 8 | 99.44 % | 50 KB |
| `mnist_w4a4` | 4 / 4 | 99.51 % | 65 KB |
| `mnist_w4a8` | 4 / 8 | 99.61 % | 71 KB |
| `mnist_w8a8` | 8 / 8 | 99.58 % | 111 KB |
| `fashion_packed` | `4/8 4/4 4/4 4/4` | 92.58 % | 65 KB |
| `fashion_planes` | `4/8 4/8 2/8 2/4` | 92.88 % | 52 KB |
| `fashion_w2a4` | 2 / 4 | 90.16 % | 42 KB |
| `fashion_w2a8` | 2 / 8 | 91.59 % | 50 KB |
| `fashion_w4a4` | 4 / 4 | 92.36 % | 64 KB |
| `fashion_w4a8` | 4 / 8 | 93.11 % | 72 KB |
| `fashion_w8a8` | 8 / 8 | 93.20 % | 112 KB |
| `cifar10_packed` | `4/8 4/8 4/4 4/4 4/4` | 92.28 % | 232 KB |
| `cifar10_planes` | `4/8 4/8 2/8 2/8 2/8` | 91.99 % | 137 KB |
| `cifar10_w2a4` | 2 / 4 | 90.75 % | 123 KB |
| `cifar10_w2a8` | 2 / 8 | 91.74 % | 134 KB |
| `cifar10_w4a4` | 4 / 4 | 91.90 % | 229 KB |
| `cifar10_w4a8` | 4 / 8 | 92.25 % | 240 KB |
| `cifar10_w8a8` | 8 / 8 | 92.49 % | 401 KB |
| `imagenette_packed` | `8/8 4/4 4/4 4/4 4/4 4/4` | 88.23 % | 657 KB |
| `imagenette_planes` | `4/8 4/8 4/8 2/8 2/8 2/8` | 89.22 % | 359 KB |
| `imagenette_w4a4` | 4 / 4 | 88.71 % | 656 KB |
| `imagenette_w8a8` | 8 / 8 | 88.69 % | 1208 KB |
<!-- end -->

All files here come from networks that were trained from random numbers with the programs in [`train/`](../train/README.md). The networks for photographs that begin with the published weights of YOLOv8n are not stored, because those weights have a licence of their own, AGPL-3.0. Their results are in
[`results/`](../results/README.md), and the commands in [Section 4.5](../docs/04-training.md#45-doing-it-yourself) train them again.
