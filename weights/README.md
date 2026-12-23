# weights · trained networks, integers only

One `.npz` per network: weights, offsets, factors and shifts of every layer, the SiLU tables, the zero points, the linear head, and the precision of every section. `y8mix.integers.Network.load` reads them, `y8mix.program.Program` turns them into commands. The accuracy of every file: [Section 13.3](../docs/13-results.md#133-all-networks).

| name | content |
|---|---|
| `<dataset>_w8a8`, `_w4a8`, `_w4a4`, `_w2a8`, `_w2a4` | the same bits in every section: weights, maps |
| `<dataset>_packed` | mixed precision for the array `packed`, chosen with the [precision map](../docs/07-precision-map.md) |
| `<dataset>_planes` | mixed precision for the array `planes` |

All files here come from networks that were trained from random numbers with the programs in [`train/`](../train/README.md). The networks for photographs that begin with the published weights of YOLOv8n are not stored, because those weights have a licence of their own, AGPL-3.0. Their results are in
[`results/`](../results/README.md), and the commands in [Section 4.5](../docs/04-training.md#45-doing-it-yourself) train them again.
