# results · the numbers behind the documents

| file | written by | content |
|---|---|---|
| `accuracy.json` | `experiments/accuracy.py` | every integer network on the complete test set, with its table of confusions |
| `training_<network>.json` | `train/export.py` | settings and course of a training |
| `precision_map_<task>.json` | `experiments/precision_map.py` | loss per section and number of bits; the assignments that were asked |
| `ps_profile.json` | `experiments/ps_profile.py` | times of the processor engine, per version and per section |
| `ladder.json` | `experiments/ladder.py` | clocks and cells from one multiplier to the three arrays |
| `transfers.json` | `experiments/transfers.py` | clocks, words and cuts of all networks |
| `rtl_random.json`, `rtl_trained.json`, `hls.json`, `ps_random.json`, `overlay.json`, `negative.json` | `sim/test_*.py` | how many values were compared, and how many were different; `trained` is the run with the networks in `weights/`, the others use random numbers |
| `bitstream.json` | `sim/test_bitstream.py` | the same for the gates that were read back from the `.bit` files |
| `overlay_build.json`, `overlay_cells_<array>.npz` | `overlay/summary.py` | resources, clock rate and position of every cell of the placed designs |
| `overlay_trials.json` | `overlay/trials.py` | clock rate and router passes of every run of placement and routing, before and after registers were copied |

`imagenette_published` marks the networks for photographs that begin with the published weights of YOLOv8n.
