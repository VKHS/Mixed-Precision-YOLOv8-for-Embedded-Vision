# References

## Networks and training

1. G. Jocher, A. Chaurasia, J. Qiu, *Ultralytics YOLOv8*, 2023. [Documentation](https://docs.ultralytics.com/models/yolov8/), [source](https://github.com/ultralytics/ultralytics), licence AGPL-3.0. *The network, and the published weights that `train.py --published` downloads.*
2. J. Redmon, S. Divvala, R. Girshick, A. Farhadi, "You Only Look Once: Unified, Real-Time Object Detection", CVPR 2016. [doi:10.1109/CVPR.2016.91](https://doi.org/10.1109/cvpr.2016.91).
3. C.-Y. Wang et al., "CSPNet: A New Backbone that can Enhance Learning Capability of CNN", CVPR Workshops 2020. [doi:10.1109/CVPRW50498.2020.00203](https://doi.org/10.1109/cvprw50498.2020.00203). *Dividing the channels and joining them again: the idea behind C2f.*
4. K. He, X. Zhang, S. Ren, J. Sun, "Spatial Pyramid Pooling in Deep Convolutional Networks for Visual Recognition", *IEEE TPAMI*, 2015. [doi:10.1109/TPAMI.2015.2389824](https://doi.org/10.1109/tpami.2015.2389824). *The ancestor of SPPF.*
5. S. Elfwing, E. Uchibe, K. Doya, "Sigmoid-weighted linear units for neural network function approximation in reinforcement learning", *Neural Networks* 107, 2018. [doi:10.1016/j.neunet.2017.12.012](https://doi.org/10.1016/j.neunet.2017.12.012). *SiLU.*
6. Y. Bengio, N. Léonard, A. Courville, "Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation", 2013. [arXiv:1308.3432](https://arxiv.org/abs/1308.3432). *The straight-through estimator.*
7. S. K. Esser, J. L. McKinstry, D. Bablani, R. Appuswamy, D. S. Modha, "Learned Step Size Quantization", ICLR 2020. [arXiv:1902.08153](https://arxiv.org/abs/1902.08153).
8. B. Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", CVPR 2018. [doi:10.1109/CVPR.2018.00286](https://doi.org/10.1109/cvpr.2018.00286). *Zero points, and requantisation with integers.*
9. M. Nagel et al., "A White Paper on Neural Network Quantization", 2021. [arXiv:2106.08295](https://arxiv.org/abs/2106.08295). *A readable introduction to everything in chapters 4, 5 and 7.*
10. A. Finkelstein, U. Almog, M. Grobman, "Fighting Quantization Bias With Bias", 2019. [arXiv:1906.03193](https://arxiv.org/abs/1906.03193). *Why rounding shifts the means of the channels, and what it costs.*
11. K. Wang, Z. Liu, Y. Lin, J. Lin, S. Han, "HAQ: Hardware-Aware Automated Quantization With Mixed Precision", CVPR 2019. [doi:10.1109/CVPR.2019.00881](https://doi.org/10.1109/cvpr.2019.00881), and Z. Dong, Z. Yao, A. Gholami, M. W. Mahoney, K. Keutzer,
    "HAWQ: Hessian AWare Quantization of Neural Networks With Mixed-Precision", ICCV 2019. [doi:10.1109/ICCV.2019.00038](https://doi.org/10.1109/iccv.2019.00038). *Two other ways to choose the bits.*
12. S. Ioffe, C. Szegedy, "Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift", ICML 2015. [arXiv:1502.03167](https://arxiv.org/abs/1502.03167).

## Board and processor

13. ARM, *Cortex-A9 NEON Media Processing Engine Technical Reference Manual*, [DDI 0409I](https://documentation-service.arm.com/static/5e8e176afd977155116a3c45), Chapter 3. *Issue slots and latencies of every NEON instruction.*
14. J. Haris, P. Gibson, J. Cano, N. Bohm Agostini, D. Kaeli, "SECDA: Efficient Hardware/Software Co-Design of FPGA-based DNN Accelerators for Edge Inference", SBAC-PAD 2021. [doi:10.1109/SBAC-PAD53543.2021.00015](https://doi.org/10.1109/sbac-pad53543.2021.00015).
    *Networks with eight bits on one and two cores of a PYNQ-Z1.*
15. AMD, *System Performance Analysis*, UG1145, [Table 8](https://xilinx.github.io/Embedded-Design-Tutorials/docs/2020.2/build/html/docs/SPA-UG/docs/8-evaluating-memory-hierarchy-ACP.html), and
    [LMBench on the Zynq-7000](https://xilinx-wiki.atlassian.net/wiki/spaces/A/pages/18842516/Zynq-7000+AP+SoC+Benchmark+-+LMBench+Tech+Tip). *Latencies of the caches and of the DRAM.*
16. AMD University Program, [PYNQ-Z2](https://www.amd.com/en/corporate/university-program/aup-boards/pynq-z2.html), and [PYNQ](http://www.pynq.io).
17. AMD, *Zynq-7000 SoC Technical Reference Manual*, [UG585](https://docs.amd.com/r/en-US/ug585-zynq-7000-SoC-TRM); *7 Series DSP48E1 Slice User Guide*, UG479; *7 Series FPGAs Memory Resources User Guide*, UG473; *AXI DMA LogiCORE IP Product Guide*, PG021.

## Arithmetic and accelerators

18. AMD, *Convolutional Neural Network with INT4 Optimization on Xilinx Devices*, [WP521](https://docs.amd.com/v/u/en-US/wp521-4bit-optimization), 2020. *Four products of four bits in one slice.*
19. J. Sommer, M. A. Özkan, O. Keszöcze, J. Teich, "DSP-Packing: Squeezing Low-precision Arithmetic into FPGA DSP Blocks", FPL 2022. [doi:10.1109/FPL57034.2022.00035](https://doi.org/10.1109/fpl57034.2022.00035). *A survey of packings, exact and approximate.*
20. P. Judd et al., "Stripes: Bit-serial deep neural network computing", MICRO 2016. [doi:10.1109/MICRO.2016.7783722](https://doi.org/10.1109/micro.2016.7783722); Y. Umuroglu, L. Rasnayake, M. Själander, "BISMO: A Scalable Bit-Serial Matrix Multiplication Overlay for
    Reconfigurable Computing", FPL 2018. [doi:10.1109/FPL.2018.00059](https://doi.org/10.1109/fpl.2018.00059); H. Sharma et al., "Bit Fusion: Bit-Level Dynamically Composable Architecture for Accelerating Deep Neural Network", ISCA 2018.
    [doi:10.1109/ISCA.2018.00069](https://doi.org/10.1109/isca.2018.00069). *Arithmetic whose cost follows the number of bits.*
21. C. Zhang et al., "Optimizing FPGA-based Accelerator Design for Deep Convolutional Neural Networks", FPGA 2015. [doi:10.1145/2684746.2689060](https://doi.org/10.1145/2684746.2689060). *Which loops to unroll, as a question of products and bandwidth.*
22. Y. Umuroglu et al., "FINN: A Framework for Fast, Scalable Binarized Neural Network Inference", FPGA 2017. [doi:10.1145/3020078.3021744](https://doi.org/10.1145/3020078.3021744), and J. Duarte et al., "Fast inference of deep neural networks in FPGAs for particle physics",
    *JINST* 13, P07027, 2018. [doi:10.1088/1748-0221/13/07/P07027](https://doi.org/10.1088/1748-0221/13/07/p07027). *One circuit per layer.*

## Datasets

23. **MNIST**: Y. LeCun, L. Bottou, Y. Bengio, P. Haffner, "Gradient-based learning applied to document recognition", *Proceedings of the IEEE* 86(11), 1998. [doi:10.1109/5.726791](https://doi.org/10.1109/5.726791).
24. **Fashion-MNIST**: H. Xiao, K. Rasul, R. Vollgraf, "Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms", 2017. [arXiv:1708.07747](https://arxiv.org/abs/1708.07747). MIT licence.
25. **CIFAR-10**: A. Krizhevsky, [*Learning Multiple Layers of Features from Tiny Images*](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf), technical report, University of Toronto, 2009.
26. **Imagenette**: fast.ai, [github.com/fastai/imagenette](https://github.com/fastai/imagenette); ten classes of J. Deng et al., "ImageNet: A large-scale hierarchical image database", CVPR 2009. [doi:10.1109/CVPR.2009.5206848](https://doi.org/10.1109/cvpr.2009.5206848).
27. **COCO**: T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context", ECCV 2014. [doi:10.1007/978-3-319-10602-1_48](https://doi.org/10.1007/978-3-319-10602-1_48). *The pictures on which YOLOv8n was trained.*

The figures show a few pictures of the first three datasets for illustration; they belong to their owners.

## Tools

[PyTorch](https://pytorch.org) 2.9 · [Verilator](https://www.veripool.org/verilator/) 5.020 · [Yosys](https://yosyshq.net/yosys/) 0.33 and [nextpnr](https://github.com/YosysHQ/nextpnr) (D. Shah et al., "Yosys+nextpnr: an Open Source Framework from Verilog to Bitstream for
Commercial FPGAs", FCCM 2019, [doi:10.1109/FCCM.2019.00010](https://doi.org/10.1109/fccm.2019.00010)) with the device data of [Project X-Ray](https://github.com/openXC7/prjxray-db) · [QEMU](https://www.qemu.org) 8.2 · GCC 13 for the host and the Cortex-A9.

---
[Contents](README.md)
