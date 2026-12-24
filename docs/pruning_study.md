# Does stopping weak candidates early help?

Measured on 2026-12-24 with `python scripts/study_pruning.py --seeds 1 2 3 4 5`: built-in sample shapes (480 images, 32×32), random search, 10 candidates, 15 epochs each, batch size 16, one NVIDIA laptop GPU (RTX 5050). One uncounted warm-up run came first.

| Seed | Pruning | Best validation | Test | Seconds | Stopped early |
|---|---|---|---|---|---|
| 1 | off | 97.4% | 97.2% | 49 | 0 |
| 1 | on | 100.0% | 94.4% | 36 | 3 |
| 2 | off | 89.5% | 93.1% | 47 | 0 |
| 2 | on | 90.8% | 91.7% | 27 | 6 |
| 3 | off | 100.0% | 100.0% | 47 | 0 |
| 3 | on | 100.0% | 100.0% | 32 | 4 |
| 4 | off | 100.0% | 100.0% | 48 | 0 |
| 4 | on | 100.0% | 100.0% | 29 | 5 |
| 5 | off | 100.0% | 100.0% | 49 | 0 |
| 5 | on | 100.0% | 100.0% | 36 | 4 |

| Mean of 5 seeds | Pruning off | Pruning on |
|---|---|---|
| Best validation accuracy | 97.4% | 98.2% |
| Test accuracy | 98.1% | 97.2% |
| Search time | 48 s | 32 s |

## What this supports

- **Time:** pruning made every one of the five searches faster, by about a third on average.
- **Accuracy:** no clear difference. Test accuracy was equal on three seeds and lower with pruning on two, by one or two images out of 72.
- The higher validation figure with pruning on is **not** a benefit: pruning never adds training, so it comes from GPU training not being exactly repeatable.

## What it does not show

The sample shapes are easy, several searches reach 100%, and there are only five seeds on one computer. It does not show how pruning behaves on a real dataset, where a slow starter is more likely to be dropped. Pruning therefore stays off by default.
