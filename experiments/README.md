# experiments · the scripts behind the numbers

| script | question | result |
|---|---|---|
| `accuracy.py` | how often are the integer networks right, on the complete test sets? | `results/accuracy.json` |
| `precision_map.py` | what does each section lose with 8, 7, … 2 bits, and which assignments are worth training? | `results/precision_map_<task>.json` |
| `ps_profile.py` | how long do the networks take on two Cortex-A9 cores? | `results/ps_profile.json` |
| `ladder.py` | what does each kind of parallelism cost and bring? | `results/ladder.json` |
| `transfers.py` | clocks of every network on every array; what does it cost to cut the backbone, or to let every map travel? | `results/transfers.json` |

`scripts/tables.py` writes the numbers into the documents, `figures/scripts/results.py` draws them.
