# sim · every implementation against the reference

The reference is `y8mix/integers.py`, a few dozen lines of NumPy. Everything else has to give the same integers.

| script | compares with the reference |
|---|---|
| `test_ps.py` | the C++ engine of the processor: plain loops, compiler, NEON; on the PC and as ARM code in QEMU |
| `test_rtl.py` | the Verilog engine with its three arrays, or with [your own](../docs/16-make-it-yours.md#163-your-arithmetic): every word of every map, random and trained networks |
| `test_hls.py` | the HLS C++ engine |
| `test_overlay.py` | the board program on the overlay: registers, DMA, engine, with a quiet and with a busy memory, whole backbone and parts of it |
| `test_bitstream.py` | the same program on the gates that are read back from a `.bit` file |
| `test_negative.py` | is a single wrong bit seen, and in exactly as many words as the reference predicts? |

`vectors.py` makes random networks and pictures, `rtl.py` drives the bare engine, `board.py` is a simulated PYNQ-Z2 with the interface that `pynq/y8board.py` expects. The test benches in C++ are in `tb/`. All results go to `results/`.

Needed: `pip install -r requirements.txt`, g++ and [Verilator](https://www.veripool.org/verilator/), 4.038 or newer; for the ARM code `g++-arm-linux-gnueabihf` and `qemu-user`. The method: [chapter 12](../docs/12-verification.md).
