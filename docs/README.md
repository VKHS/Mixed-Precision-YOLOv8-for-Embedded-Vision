# Documentation

Sixteen chapters, in the order in which the system was built. Each begins with the question that it answers. Chapters 2 to 6 end with a classifier that runs entirely on the processor; chapters 8 to 12 move the backbone into the logic; chapter 7 in between decides how many bits
each part of it gets.

| | chapter | question |
|---|---|---|
| 1 | [The task](01-task.md) | why begin with a classifier, and what is measured? |
| 2 | [The PYNQ-Z2](02-pynq-z2.md) | what does the chip offer, and which budgets follow? |
| 3 | [The network](03-network.md) | what does the backbone of YOLOv8n compute, and how is it cut for small pictures? |
| 4 | [Training](04-training.md) | how does a network learn to live with two, four or eight bits? |
| 5 | [Integers](05-integers.md) | which arithmetic do all versions share? |
| 6 | [Entirely on the processor](06-processor.md) | how fast are two Cortex-A9 cores, from a Python loop to NEON? |
| 7 | [The precision map](07-precision-map.md) | which section of the backbone needs how many bits? |
| 8 | [Strategies for the logic](08-strategies.md) | what is each kind of parallelism worth, from one multiplier to 1,024 products per clock? |
| 9 | [Making bits pay](09-arithmetic.md) | three arrays that turn fewer bits into fewer clocks, or do not |
| 10 | [The engine](10-engine.md) | how does one circuit compute every layer, and how fast may its clock run? |
| 11 | [Processor and logic together](11-system.md) | how do Python, a DMA and the engine work together, and where is the best cut? |
| 12 | [Verification](12-verification.md) | how do we know that the bits in the file compute the network? |
| 13 | [Results](13-results.md) | accuracy, speed, memory, resources, from MNIST to photographs |
| 14 | [On the board](14-board.md) | how do I run it? |
| 15 | [From classes to boxes](15-from-classes-to-boxes.md) | what remains on the way to the detector? |
| 16 | [Make it yours](16-make-it-yours.md) | your pictures, your bits, your arithmetic, your board |
| | [References](references.md) | papers, manuals, datasets, tools |
