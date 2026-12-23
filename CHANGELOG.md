# Changes

## 1.0.0

The first version: image classification with the backbone of YOLOv8n on a PYNQ-Z2.

* The backbone in integers, 8 to 2 bits for the weights, 8 and 4 for the maps, chosen for every section; 24 trained networks for MNIST, Fashion-MNIST, CIFAR-10 and Imagenette.
* The processor alone: Python, NumPy, C++ and NEON on two Cortex-A9 cores.
* The engine in Verilog and in HLS C++, with three arrays: two products per DSP slice, four products per slice, and adder trees without a multiplier.
* Three overlays, `.bit` and `.hwh`, built with Yosys, nextpnr and Project X-Ray, and simulated from the gates that were read back out of them.
* The driver, the command line and a report program for the board, five notebooks, the first of them for the browser.
* `train/own.py`: from a folder of your own pictures to a network in the logic. `rtl/mx_array_own.v`: a template for arithmetic of your own. Both also run on GitHub's processors, in every fork.
* Sixteen chapters with figures that are drawn by programs from the stored results.
