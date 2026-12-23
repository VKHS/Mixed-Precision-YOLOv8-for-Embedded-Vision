# rtl · one engine, three arrays, and a place for a fourth

| file | content |
|---|---|
| `mx_core.v` | **top**: a stream of 64-bit words in, one out; the parameter `ARRAY` chooses the arithmetic |
| `mx_control.v` | reads the stream: tables, weights, pictures, commands |
| `mx_issue.v` | the loops of a layer, one step per clock, and the addresses of its inputs |
| `mx_memory.v` | memories of maps, weights and constants |
| `mx_window.v` | from the eight banks of the maps to four pixels with eight channels each |
| `mx_array_dsp.v`, `mx_chain.v` | **`fixed`** and **`packed`**: 128 DSP slices in sixteen cascades, two or four products per slice |
| `mx_array_lut.v` | **`planes`**: 256 adder trees, one for every bit of the weights and every pixel, no DSP slice |
| `mx_array_own.v` | **`own`**: a template for an array of [your own](../docs/16-make-it-yours.md#163-your-arithmetic), which passes every test |
| `mx_back.v`, `mx_lane.v` | sixteen lanes from a sum to a code: offset, factor, SiLU table; the additions of the bottlenecks and the maximum of SPPF |

The words of the stream are described in `y8mix/program.py`, which writes them. How the engine works: [chapter 10](../docs/10-engine.md); the three arrays: [chapter 9](../docs/09-arithmetic.md).

The code is plain Verilog-2005 without vendor primitives. Multipliers, cascades and memories are written so that synthesis finds the hard blocks.

```bash
python sim/test_rtl.py                 # every word of every layer; needs Verilator
python sim/test_rtl.py --arrays own    # only the array of your own, 15 seconds
python experiments/ladder.py           # clocks and cells of the strategies of chapter 8; needs Verilator and Yosys
```
