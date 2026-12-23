# overlay · bitstreams and hardware descriptions for the PYNQ-Z2

| file | array | products per clock with 8, 4, 2 bits per weight | fits |
|---|---|---|---|
| `y8mix_fixed.bit`, `y8mix_fixed.hwh` | DSP slices, two products each | 256, 256, 256 | the baseline: eight bits, or fewer without a gain |
| **`y8mix_packed.bit`**, `y8mix_packed.hwh` | DSP slices, two or four products each | 256, 512, 512 (weights and maps of at most four bits) | sections with 4 / 4 |
| `y8mix_planes.bit`, `y8mix_planes.hwh` | 256 adder trees, no DSP slice | 256, 512, 1,024 (maps of any width) | weights of two and four bits |

All three run every network of the repository and answer with the same integers. Each `.bit` is a complete configuration of the XC7Z020-1CLG400C. The `.hwh` next to it tells PYNQ what is inside: the registers at `0x4040_0000`, their names, and FCLK0 at 100 MHz. How to use them:
[chapter 14](../docs/14-board.md). How the bits were checked: [Section 12.5](../docs/12-verification.md#125-the-bits-themselves).

<!-- table:overlays -->
| file | look-up tables | flip-flops | DSP slices | block memories | possible clock | clock used |
|---|---:|---:|---:|---:|---:|---:|
| `y8mix_fixed.bit` | 8,895&nbsp;(17&nbsp;%) | 9,928&nbsp;(9&nbsp;%) | 144&nbsp;(65&nbsp;%) | 107&nbsp;(76&nbsp;%) | 158&nbsp;MHz | 100&nbsp;MHz |
| `y8mix_packed.bit` | 10,752&nbsp;(20&nbsp;%) | 12,075&nbsp;(11&nbsp;%) | 144&nbsp;(65&nbsp;%) | 107&nbsp;(76&nbsp;%) | 150&nbsp;MHz | 100&nbsp;MHz |
| `y8mix_planes.bit` | 25,858&nbsp;(49&nbsp;%) | 27,506&nbsp;(26&nbsp;%) | 16&nbsp;(7&nbsp;%) | 107&nbsp;(76&nbsp;%) | 134&nbsp;MHz | 100&nbsp;MHz |
<!-- end -->

| file | content |
|---|---|
| `rtl/` | the overlay around the engine: `mx_overlay.v` (processing system, clock, reset), `mx_pl.v` (everything between the ports), `mx_regs.v` (register port), `mx_dma.v` (two DMA channels with the registers of AMD's AXI DMA) |
| `pynq_z2.xdc` | the LEDs, the only pins |
| `build.sh`, `nextpnr.patch` | Verilog to bitstream with open-source tools |
| `jobs.json` | what [GitHub's processors](../.github/workflows/overlay.yml) build, side by side, here and in [every fork](../docs/16-make-it-yours.md#163-your-arithmetic) |
| `bitstream.py` | features of the routed design ↔ configuration frames ↔ `.bit` file |
| `hwh.py` | writes the `.hwh` |
| `readback.py` | `.bit` file → switches and cells → Verilog of gates, for `sim/test_bitstream.py` |
| `summary.py` | resources, clock and cell positions of a run |
| `trials.py` | compares many runs: clock rates and the passes of the router ([Section 10.7](../docs/10-engine.md#107-how-fast-the-clock-may-run)) |

## Build them again

```bash
export NEXTPNR=/path/to/nextpnr-himbaechel PRJXRAY_DB=/path/to/prjxray-db
overlay/build.sh packed 125 3              # design, target in MHz, seed; also: fixed, planes, own
python sim/test_bitstream.py build/overlay/packed_s3/y8mix_packed.bit --database $PRJXRAY_DB    # simulate what is in the file
```

| tool | version | what for |
|---|---|---|
| [Yosys](https://github.com/YosysHQ/yosys) | 0.33 | synthesis |
| [nextpnr](https://github.com/YosysHQ/nextpnr), himbaechel architecture, Xilinx back end | commit `0989c9d` and `nextpnr.patch` | place and route |
| [Project X-Ray database](https://github.com/openXC7/prjxray-db) | commit `8d6875c`, part `xc7z020clg400-1` | meaning of every configuration bit, wires, delays |

```bash
git clone --recursive https://github.com/YosysHQ/nextpnr && cd nextpnr
git checkout 0989c9d && git apply /path/to/this/repository/overlay/nextpnr.patch
cmake . -B build -DARCH=himbaechel -DHIMBAECHEL_UARCH=xilinx -DHIMBAECHEL_PRJXRAY_DB=$PRJXRAY_DB -DHIMBAECHEL_XILINX_DEVICES=xc7z020
cmake --build build -j2
```

The patch adds the timing of the processing system's ports GP0 and HP0, taken from the same database, so that paths to and from the processor are optimised and reported like all others. It also adds options (`--vopt`):

| option | what it does | used for |
|---|---|---|
| `spread=2.0` | room per cell in the global placement, as a multiple of its size | all |
| `dense=name`, `loose=3.0` | `spread` holds only for cells with this name, `loose` for all others | `planes`: tight trees, loose surroundings |
| `anneal=0.000002` | the refinement of the legal placement starts warm and with moves of up to 30 tiles, so cells come back that ended far away because their place was taken | all |
| `margin=10` | tiles by which the router may lead a net around the box of its pins; without the option 3 | all |
| `estimate=2` | how strongly the router follows its estimate of the remaining way; larger is faster | `planes` |

A run begins with random numbers, and the clock rate depends on the seed: `packed` ends at <!-- v:trials.after.packed -->130 to 150<!-- /v --> MHz. `jobs.json` contains the seeds of the files in this folder. The same seed gives the same placement again. The router works with several threads, so its last passes, and with them the clock rate, may differ by one or two percent. `fixed`, built again on another computer, was the same file to the last bit of the configuration; only the date in the header was new.

`bitstream.py` is written from the description of the file format in AMD's configuration guide [UG470](https://docs.amd.com/r/en-US/ug470_7Series_Config).

The same engine for Vivado, with AMD's own DMA in a block design: [`vivado/`](../vivado/README.md).
