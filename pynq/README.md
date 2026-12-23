# pynq · the program of the processor side

| file | content |
|---|---|
| `y8board.py` | the driver: `open_board`, `Channel` (one direction of the DMA), `Accelerator` (commands, pictures, maps, batches), `Classifier` (any number of sections in the logic, the rest and the head on the processor) |
| `run.py` | datasets and photographs from the command line: accuracy, times, comparison with the processor |
| `measure.py` | the measurement behind `run.py` and the notebooks |
| `setup_board.py` | once per board: compiles the processor engine, downloads the test pictures |
| `report.py` | two minutes with a board: sums, clocks, times and the highest clock, as [a page that you can send](../docs/14-board.md#145-reports-from-boards) |
| `notebooks/` | five lessons, from a first try in the browser over a Python loop to mixed precision on colour pictures |
| `pictures/` | the first test picture of each class of CIFAR-10, for a first try |

```python
from y8board import Classifier, open_board

board = open_board("packed")                       # loads overlay/y8mix_packed.bit
classify = Classifier(board, "cifar10_packed")     # a file in weights/
print(classify(picture).name)                      # bytes [height, width, 3] of any size
```

Step by step: [chapter 14](../docs/14-board.md). Without a board, `Y8MIX_SIMULATE=1` lets `open_board()` return the simulated overlay; everything else stays the same. `Classifier(None, …)` does everything on the processor.
