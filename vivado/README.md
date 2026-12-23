# vivado · the overlays with AMD's tools

`overlay/` holds finished bitstreams. This script is the second way to them: it creates a block design (processing system, AXI DMA, two SmartConnects, the engine), implements it and writes
`overlay/vivado/y8mix_<array>.bit` and `.hwh`:

```bash
vivado -mode batch -source vivado/build.tcl -tclargs packed 100
vivado -mode batch -source vivado/build.tcl -tclargs planes 100
vivado -mode batch -source vivado/build.tcl -tclargs fixed 100
```

The driver runs with both, because the DMA in [`overlay/rtl/`](../overlay/rtl) has the register map of AMD's: `open_board("packed", bitfile="overlay/vivado/y8mix_packed.bit")`. The extra registers (identification, clock counter, state)
exist only in the DMA of this repository; the clocks of a picture come from the status word of the engine in both cases.

The bitstreams in `overlay/` were made with open-source tools. This script follows the documented Tcl commands and has not been run; the wrapper [`y8mix_axis.v`](y8mix_axis.v) has been checked with Verilator and Yosys.
