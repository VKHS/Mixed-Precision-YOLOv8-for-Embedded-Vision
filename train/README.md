# train · from pictures to integers

| file | content |
|---|---|
| `model.py` | the backbone of YOLOv8n in PyTorch, with rounding of weights and maps per section and learned steps for the maps |
| `fused.c` | normalisation and activation in one pass over the data, forward and backward; makes training on a processor bearable |
| `train.py` | first floating point, then integers; statistics of the normalisation measured again at the end of both |
| `own.py` | **your own pictures**: all steps with one command, from a folder to two networks for the logic ([Section 16.1](../docs/16-make-it-yours.md#161-your-pictures)) |
| `probe.py` | how much do the published features know already? A linear classifier on the frozen backbone |
| `export.py` | checkpoint → `weights/<name>.npz`, integers only, and `results/training_<name>.json` |
| `jobs.json` | what [GitHub's processors](../.github/workflows/training.yml) train, side by side |

```bash
pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python train/own.py --demo                                                                   # everything below at once, with drawn shapes; needs opencv-python-headless
python train/train.py mnist --epochs 12                                                      # floating point
python experiments/precision_map.py mnist build/train/mnist.pt                               # which section needs its bits?
python train/train.py mnist --resume build/train/mnist.pt --quantised 6 --precisions 8/8 4/4 "4/4 4/4 2/8 2/4"
python train/export.py build/train/mnist_w8a8.pt
python experiments/accuracy.py mnist_w8a8
```

A precision is written as bits of the weights / bits of the maps, one pair for all sections or one per section. How and why: [chapter 4](../docs/04-training.md).
