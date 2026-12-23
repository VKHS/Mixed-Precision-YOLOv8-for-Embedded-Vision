# 11 · Processor and logic together

<p align="center"><img src="../figures/diagrams/system.png" width="100%" alt="Block diagram of processor and logic: Python and C++ on the ARM cores, two buffers in the DRAM, a DMA with two channels, and the engine"></p>

## 11.1 Two buffers, two transfers

A picture needs one transfer into the logic and one back. Both buffers are allocated once, when the network is opened. The first contains everything the engine will read: the header, the pixels, the commands, and the weights if they do not fit into the chip. From one picture to the next only the pixels change.

The whole driver is [`pynq/y8board.py`](../pynq/y8board.py). Reduced to its core, a picture is this:

```python
pixels[:] = picture                 # into the buffer that the DMA will read
frame.flush()                       # out of the cache, into the DRAM
receive.start(answer, len(answer))  # address and length of the answer: two register writes
send.start(frame, len(frame))       # address and length of the picture: two more, and the engine runs
receive.wait()                      # until the last map has arrived
answer.invalidate()                 # forget old copies in the cache
```

The order matters twice. The receiving channel is started first, so that the answer has a place to go. And the caches have to be treated by hand, because the DMA reads and writes the DRAM behind their back.

## 11.2 The overlay

The overlay consists of three parts: a small set of registers on the GP port, a DMA with two channels on the HP port, and the engine.

**The DMA** ([`overlay/rtl/mx_dma.v`](../overlay/rtl/mx_dma.v)) has the registers of AMD's AXI DMA in its simple mode, so the same driver works if the block of the Vivado library is used instead. It asks for bursts of up to 16 words and collects 64 words in a queue, so that a pause of the DRAM does not stop the engine at once.

**More registers** help to find mistakes: an identification that says which of the three arrays is in the chip, a clock counter, the state of the engine, the filling of the queues, the number of finished pictures. Four LEDs show the last of these in binary.

| offset | register |
|---|---|
| `00`, `30` | control of the two channels: run, reset |
| `04`, `34` | status: halted, idle, errors |
| `18`, `48` | address |
| `28`, `58` | length in bytes; writing it starts the transfer |
| `60` | identification, `4D5838` and the kind of the array |
| `64`, `68` | clocks since the start, clocks in which the engine was at work |
| `6C`, `70`, `74` | state, words still to send, finished pictures |

## 11.3 How much of the backbone goes into the logic?

It does not have to be all of it. `Classifier(board, net, sections=2)` computes the first two sections in the logic and the rest on the processor. This is how such a system grows: first one verified layer, then a block, then a section, and after each step the complete classifier still works and gives the same sums.

<p align="center"><img src="../figures/results/cuts.png" width="100%" alt="Bar chart: time for a picture when one, two, up to all sections of the backbone run in the logic and the rest on the processor"></p>

**Every section pays.** At no point is the way back to the processor so expensive that a smaller part in the logic would be better. The picture with one section in the logic is hardly faster than none, because the first section has few products, but its result is a large map.

**The transfer is not the problem.** The map behind the first section of a photograph has 80 × 80 × 16 values, 100 KB. At 800 MB per second this is an eighth of a millisecond. What costs time is the processor, which afterwards needs many times longer for the other sections than the logic would.

**The weights decide how much is moved, not the place of the cut.** If they stay in the chip, between 17 and 31 KB per picture cross the bus with CIFAR-10 and four bits, wherever the network is divided. When the deep sections bring their weights along, it becomes hundreds of kilobytes, and the complete backbone in the logic is still the fastest.

## 11.4 Many pictures

A single transfer may contain many pictures, one behind the other. The engine does not notice the difference. The processor then has nothing to do between two pictures, and the time per picture is the time of the engine. `Accelerator.batch()` does this for datasets. For a camera it would mean waiting, and one picture at a time is the rule.

While the engine works, the processor is free. In a detector it computes the neck and the head of the previous picture in this time, and the frame rate is set by the slower of the two, not by their sum.

## 11.5 The simulated board

The class `Board` in `y8board.py` is the only one that knows the `pynq` package. [`sim/board.py`](../sim/board.py) contains a second one with the same members: `mmio` and `allocate`. Behind it runs the complete overlay in Verilog, with a model of the processing system in place of the PS7 block, which answers bursts like the memory
controller, with an adjustable latency and with pauses. Both share a piece of memory, as processor and logic do in the chip.

```bash
python3 pynq/run.py mnist_w4a4 fashion_packed --array packed --simulate
```

This is the same program that runs on the board, down to the register writes. The notebooks in this repository were executed in this way.
