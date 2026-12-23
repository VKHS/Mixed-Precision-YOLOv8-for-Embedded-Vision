# hls · the engine in C++

`backbone.cpp` computes what `rtl/mx_core.v` computes and reads the same stream, written for Vitis HLS ([Section 10.6](../docs/10-engine.md#106-the-same-engine-in-hls-c)). It contains the arrays `fixed` and `packed`.

| file | content |
|---|---|
| `backbone.cpp`, `backbone.h` | the engine: tables, picture, layers, maps |
| `types.h` | integers with a declared width. For HLS they are `ap_int`; for a normal compiler they are plain integers, or, with `-DCHECK_WIDTHS`, a class that stops the program when a value leaves its range |
| `tb_backbone.cpp` | test bench: a file with the words of the stream in, a file with the answers out |
| `csim/` | a stand-in for AMD's `hls_stream.h`, for the normal compiler |
| `run_hls.tcl` | simulation, synthesis and export with Vitis HLS |

```bash
python sim/test_hls.py                 # with g++: every map of every layer, native and with checked widths
cd hls && vitis_hls -f run_hls.tcl     # with AMD's tools
```

Vitis HLS was not available for this repository: the pragmas and the script follow the documentation, and no synthesis report of them is quoted anywhere.
