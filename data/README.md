# data · the pictures

Nothing is stored here: the first use of a dataset downloads it, checks its SHA-256 and writes one file, `<name>.npz` (or `<name>_test.npz`, the test pictures alone, which is all the board needs).

| name | pictures for training and test | size | content | source |
|---|---|---|---|---|
| `mnist` | 60,000 + 10,000 | 28 × 28, grey | handwritten digits | [LeCun, Cortes, Burges](http://yann.lecun.com/exdb/mnist/), through mirrors |
| `fashion` | 60,000 + 10,000 | 28 × 28, grey | clothes | [Zalando Research](https://github.com/zalandoresearch/fashion-mnist), MIT |
| `cifar10` | 50,000 + 10,000 | 32 × 32, colour | animals and vehicles | [Krizhevsky](https://www.cs.toronto.edu/~kriz/cifar.html), or the mirror [owl_dataset](https://github.com/owlbarn/owl_dataset) |
| `imagenette` | 9,469 + 3,925 | photographs, the middle 160 × 160 | ten easy classes of ImageNet | [fast.ai](https://github.com/fastai/imagenette), 99 MB |

```bash
python -m y8mix.data mnist fashion cifar10              # everything, for training
python -m y8mix.data --test mnist fashion cifar10       # the test pictures, for accuracy and for the board
```

The two grey sets get a black border of two pixels, so every simple picture is 32 × 32.
