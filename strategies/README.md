# strategies · the lower rungs of the ladder

`ladder.v` is one 3 × 3 convolution with as much parallelism as its parameters say. It begins with a state machine that needs four clocks per product and ends with 256 products per clock. `tb_ladder.cpp` is its test bench. The upper rungs are the three arrays in [`rtl/`](../rtl/README.md).

| parameters | what is unrolled | products per clock |
|---|---|---:|
| `SLOW=1` | nothing, a state machine | 0.25 |
| – | nothing, a pipeline | 1 |
| `PI=8` | inputs | 8 |
| `PI=8, PO=8` | inputs, outputs | 64 |
| `PI=8, PO=8, PX=4` | inputs, outputs, pixels | 256 |

`python experiments/ladder.py` simulates every rung with a layer of the CIFAR-10 network, compares every sum with NumPy, and synthesises it for the Zynq-7020. The results and what they mean: [chapter 8](../docs/08-strategies.md).
