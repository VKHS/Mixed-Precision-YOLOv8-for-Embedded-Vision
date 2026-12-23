# 10 · The engine

One engine computes every layer of the backbone, one after the other. This chapter describes it from the outside to the inside: what it is told, where the numbers are, and what happens in every clock.

<p align="center"><img src="../figures/diagrams/engine.png" width="100%" alt="Block diagram of the engine: control, loops, memory of maps, window, array with weights, lanes with SiLU tables, and the way back into the memory"></p>

## 10.1 Five commands

The engine has one input, a stream of 64-bit words, and one output of the same kind. The stream contains commands and data:

| command | words | meaning |
|---|---|---|
| `LOAD` | 1 + data | weights, constants or a SiLU table into the memories of the chip |
| `DATA` | 1 + pixels | a map from outside into the memory of the maps |
| `RUN` | 4 | compute a layer |
| `READ` | 1 | send a map, or some of its channels, out |
| `END` | 1 | answer with the number of clocks since the start |

A picture is one `DATA`, one `RUN` per layer, now and then a `LOAD`, one `READ` and one `END`. There are no other settings. The four words of `RUN` say what a layer is: kernel, stride, sizes, addresses, numbers of bits, which table, and whether an addend follows. [`y8mix/program.py`](../y8mix/program.py) translates a network into this
list.

This has a pleasant consequence. **Mixed precision needs no support beyond a field in a command.** Every layer says how many bits its weights and maps have, and the engine changes from one layer to the next without losing a clock.

`LOAD` may run while a layer is being computed. If the weights of the network do not fit into the chip, they travel with every picture, and the weights of a layer arrive while the one before is at work ([Section 10.5](#105-weights-that-do-not-fit)).

## 10.2 The memory of maps

<p align="center"><img src="../figures/diagrams/memory.png" width="100%" alt="The memory of the maps: eight banks, so that four neighbouring pixels can be read from any column in one clock"></p>

All maps of a picture live in one memory of 128 KB. It consists of eight banks, each 2,048 words of 64 bits. Two decisions about its order do most of the work.

**Neighbouring columns are in different banks.** Four neighbouring pixels can then be read in one clock, wherever they begin and whether the stride is one or two, because each bank gets its own address. A rotation behind the memory brings them into order, and pixels beyond the border are replaced by the code of zero.

**The channels of a pixel follow each other**, eight per word, or 16 with four bits. Where a map begins, how many words a pixel has and how many of them a layer uses are three separate numbers. So several layers can write their channels into the same map side by side, and another layer can read all of them, or some. The *split* and the *concatenation*
of a C2f block are not operations at all. They are addresses.

**Where a map lies** is decided before the first picture. A small search places each map at one end of the memory, next to another one, or over the source from which it is computed. The last is possible because a row of the source is no longer needed when the rows of the result reach it; `distance()` in `program.py` computes how far ahead the
source must stand.

## 10.3 In every clock

Take a 3 × 3 convolution with 32 inputs. For four pixels and a group of outputs, the engine goes through nine positions of the kernel and four groups of eight inputs: 36 steps. In each clock

1. the **loops** compute the addresses of the four pixels in eight banks, and the row of the weights,
2. the **window** turns the words into four pixels of eight channels,
3. the **array** multiplies them with 64, 128 or 256 weights and adds the products to its sums.

After 36 clocks the sums are complete. Without a pause the next group of outputs begins, and the finished sums leave on the way behind the array:

4. 16 **lanes** take four outputs of four pixels per clock, add the offset, multiply with 17 bits, shift, and limit the result to 0 … 1,023,
5. 16 small memories, one per lane, look up the **codes** in the SiLU table,
6. after a bottleneck, the input of the block is **added**; it was read at the end of the 36 steps,
7. the codes are collected into **words** and written.

A result is written about 34 clocks after its last input was read. Nobody waits for it: a layer begins with the first row while the last rows of the one before are finished, except that the engine pauses for these 34 clocks between two layers.

The lanes set a limit. They need two clocks for eight outputs of four pixels, four for 16, eight for 32. A 1 × 1 convolution with 32 inputs has only four steps, so with 32 outputs at once it would have to wait. The loops insert the rest clocks by themselves; it is one of the reasons why two bits do not bring four times the speed.

## 10.4 SPPF

The maximum filter uses the same loops, the same window and the same way back. In place of the array it has 32 comparators of eight bits: 25 steps, one for every position of the 5 × 5 window, for eight channels of four pixels. No weights are involved, no table, and no rounding.

## 10.5 Weights that do not fit

The memory of the weights holds 256 KB. The CIFAR-10 network has 391 KB with eight bits and 196 KB with four, the one for photographs 1,268 KB and 634 KB.

<p align="center"><img src="../figures/results/timeline.png" width="100%" alt="Timeline of a picture in the engine: layers one after the other, and the transfers of weights that run beside them"></p>

If the weights do not fit, every picture brings them along, layer by layer. The memory is then used from both ends in turn: while a layer reads its weights at the bottom, those of the next arrive at the top. As long as the transfer is shorter than the layer, it costs nothing. In the deep layers it is longer, because their maps are small and their weights many. In the upper
half of the figure the engine waits three times for the weights of the next layer. A layer with more than half a memory of weights is divided into two or three parts, each with some of the outputs.

Four bits halve these transfers, and for the CIFAR-10 network they disappear.

## 10.6 The same engine in HLS C++

[`hls/backbone.cpp`](../hls/README.md) is the engine once more, in C++ for high-level synthesis. It reads the same stream and gives the same answers. A layer is one loop that starts a new pass in every clock; the memories are arrays divided into banks, the inner loops are unrolled, and the three arrays are three functions behind a macro.

```cpp
LAYER:
    for (int t = 0; t < total; t++) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=feature type=inter false
        ...                                       // loops and addresses
        for (int b = 0; b < 8; b++) {
#pragma HLS UNROLL
            word[b] = feature[b][...];            // eight banks
        }
        ...                                       // window: four pixels of eight channels
        multiply(l.mode, odd, weights, x, add);   // the array: one of three functions
        ...                                       // sums, lanes, tables, addition, words
    }
```

It is the better start for changes. A new kind of layer or another width is a few lines, and the C++ simulation with real networks takes seconds. The Verilog is the version behind the bitstreams, because it decides in which clock and in which register every number is, and because the open-source tools that build them read Verilog.

| | Verilog, `rtl/` | HLS C++, `hls/` |
|---|---|---|
| written | clock by clock | loop by loop |
| lines | <!-- v:lines.rtl -->1,259<!-- /v --> | <!-- v:lines.hls -->458<!-- /v --> |
| checked by | simulation of every clock | the same streams in C++, every declared width supervised |
| used for | the overlays in `overlay/` | Vitis HLS, `hls/run_hls.tcl` |

## 10.7 How fast the clock may run

The clock may not be faster than the longest way between two registers, and in a chip like this one most of that way is wire. A look-up table takes an eighth of a nanosecond. A wire from one side of the logic to the other takes five to ten. So the clock rate is a question of distances: where the parts lie, and how many places a register has
to reach.

<p align="center"><img src="../figures/results/trials.png" width="100%" alt="Two plots: wires that two nets still claim after every pass of the router, and the clock rate of every run of place and route, before and after registers were copied"></p>

For `fixed` and `packed` the first good placement was enough for 100 MHz. The third array fills half of the chip with adders and needed four steps. The last three of them then helped the other two arrays as well.

**Fewer wires.** From the beginning there were enough look-up tables for the adder trees, but not enough wires. The router works in passes: whenever two nets claim the same wire it moves one of them, until no wire is claimed twice. With 21,751 look-up tables in the array it stopped at about 2,000 such places (red line in part a). Most of them were not
in the trees at all. They were in the window and in the control, which the trees had squeezed together. Three changes solved this. The accumulators became as narrow as their weights allow, 25, 22 and 20 bits instead of 25 everywhere. The parts around the trees got more than twice the room per cell. And the router may lead a net ten tiles around a crowded place instead of three.

**Copies of registers.** One flip-flop told all 128 accumulators when to add. Its signal had 2,784 destinations all over the chip. Now every accumulator has its own copy, and so have the pixels for every sixteen columns, the mode, the phase, and the bits of the weights in every tree. A copy costs one of 106,400 flip-flops and no time.

There is a trap in it. The synthesis finds registers that are always equal and merges them again. The mark `keep` prevents this, and it has to stand in the right place: Yosys looks for it at the process, Vivado at the register. In this repository it stands at both.

```verilog
(* keep *) reg add, load;
(* keep *) always @(posedge clk) begin add <= ...; load <= ...; end
```

**Registers at the border.** The processing system gives its signals one and a half nanoseconds after the edge of the clock. They used to travel on through the DMA. Now they end in a register slice beside the port.

**A warm refinement.** The placer first spreads the cells over the chip, and then every cell moves to a legal place. If its own place is taken, it may end up eighty rows away. The refinement that follows exchanges cells, but it usually starts cold: it takes only short steps, and only those that are an improvement at once. A cell far away does not come back in
this way. With a little temperature, and with steps of up to 30 tiles, it does.

Part b shows what these steps have brought; `copies` stands for the copies and the register slice together. Every dot is a complete run of placement and routing. A run begins with random numbers, so the same Verilog ends at another clock rate each time. The runs of `packed` ended at <!-- v:trials.before.packed -->93 to 108<!-- /v --> MHz at first and at <!-- v:trials.after.packed -->130 to 150<!-- /v --> MHz in the end, those of
`planes` at <!-- v:trials.before.planes -->82 to 104<!-- /v --> and at <!-- v:trials.after.planes -->117 to 134<!-- /v -->. The overlays in this repository are the best run of each array, and they are used at 100 MHz.
