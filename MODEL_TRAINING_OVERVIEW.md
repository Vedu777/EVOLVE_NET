# EVOLVE-NET Model Training and Experiment Results

## Purpose

EVOLVE-NET is a neural architecture search (NAS) research platform. It creates and trains candidate image-classification neural networks, measures their quality and cost, and records the results. The search algorithms are the methods that choose candidate architectures; they are not the image-classification models themselves.

This document describes the implemented model and search methods and gives a reproducible account of one completed experiment: **Image classification search**, experiment ID `035871d0-a066-44c5-b419-f815218f6354`.

## AI model type

The task model in this experiment is a **PyTorch convolutional neural network (CNN)** for four-class image classification.

- It was assembled from an EVOLVE-NET search-space description and trained from randomly initialized weights.
- It does not use a pretrained foundation model or pretrained image backbone.
- Candidate architectures vary in their layer arrangement and size. The selected candidate uses a residual convolution, pooling, and a small linear classifier.
- The NAS algorithm searches over these CNN architectures. It does not train a separate AI model to replace the classifier.

## Search algorithms implemented

The project includes the following architecture-search algorithms:

| Algorithm | General approach |
| --- | --- |
| Random Search | Samples candidate architectures from the allowed search space and keeps candidates with better measured objectives. |
| Genetic Algorithm | Selects stronger candidates and creates new candidates through evolutionary operations such as mutation and crossover. |
| Hill Climbing | Makes local changes to a candidate and keeps changes that improve the objective. |
| Simulated Annealing | Explores neighboring candidates and sometimes accepts a worse candidate to reduce the chance of getting stuck early. |
| NSGA-II | Uses population-based search to find trade-offs across multiple objectives, such as accuracy and model cost. |

The project also has an adaptive search controller intended to choose or change search strategies. It was **not enabled** in the experiment documented here. The experiment used **Random Search** only. It optimized validation accuracy; it did not compare the five algorithms.

## Dataset and task

The run used the locally supplied **AIDERv2 demonstration dataset**, a folder-based image dataset. Folder names provide the class labels.

| Split | Earthquake | Fire | Flood | Normal | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 700 | 700 | 698 | 700 | 2,798 |
| Validation | 125 | 125 | 125 | 125 | 500 |
| Test | 125 | 125 | 125 | 125 | 500 |
| **Total used** | **950** | **950** | **948** | **950** | **3,798** |

The supplied dataset contained 3,800 images. The data loader removed **two exact duplicate training images**, leaving 3,798 usable images. The supplied train, validation, and test folders were used; the test split was held out from architecture selection. Each split is balanced across the four classes, apart from the two removed training duplicates.

### Image preparation

- Images were decoded as RGB and resized to **64 × 64** pixels.
- Pixel values were converted to floating point in the **[0, 1]** range.
- Labels came from the class-folder names: `Earthquake`, `Fire`, `Flood`, and `Normal`.
- The saved dataset split was used as provided. The run did not create a new random train/validation/test split.

## Training and search procedure

1. Load the supplied dataset and form the train, validation, and held-out test loaders.
2. Generate candidate CNN architectures from the configured search space.
3. Initialize each candidate's weights from scratch and train it on the training split.
4. Measure validation loss and accuracy for each candidate. Validation accuracy is the search objective and determines which candidate is selected.
5. After search finishes, evaluate the selected checkpoint on the held-out test split and record its final metrics and artifacts.

### Configuration for this run

| Setting | Value |
| --- | --- |
| Search algorithm | Random Search |
| Search objective | Maximize validation accuracy |
| Candidate evaluation budget | 4 |
| Population size | 2 |
| Generations | 2 |
| Training epochs per candidate | 1 |
| Batch size | 16 |
| Random seed | 42 |
| Input dimensions | 3 × 64 × 64 (RGB) |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Weight decay | 0 |
| Training loss | Cross-entropy |
| Worker device | NVIDIA CUDA GPU |
| Validation-guided model selection | Yes |
| Test split used to guide search | No |

The search ended when its four-candidate evaluation budget was used. Since each candidate trained for one epoch, these results are a small demonstration run, not a long training study.

## Candidate results

These are the candidate measurements recorded during search. “Train accuracy” is measured on the training data after the candidate's short training run; validation accuracy is the selection metric. Latency is the candidate evaluation's measured inference latency on the configured worker.

| Candidate ID | Train accuracy | Validation accuracy | Validation loss | Training time (s) | Latency (ms) | Parameters | Model size (bytes) | FLOPs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `d1ff86a0b98e3fb3` | 61.58% | 50.4% | 1.0556 | 9.94 | 0.659 | 19,812 | 80,304 | 158,859,520 |
| `2f703e0b49f0d40b` **selected** | 53.18% | **59.0%** | **1.0023** | 7.13 | 0.442 | 12,740 | 51,752 | 83,366,400 |
| `908152703702ab90` | 41.64% | 50.6% | 1.2281 | 7.02 | 0.227 | 548 | 2,328 | 3,539,072 |
| `9a9a9c3e75e64963` | 46.32% | 55.0% | 1.0412 | 7.04 | 0.700 | 11,556 | 47,016 | 83,364,096 |

The candidate IDs are short identifiers derived from architecture descriptions. They are not meaningful human-readable architecture names; inspect the saved architecture description to see a candidate's layer design.

## Selected architecture

The selected candidate was `2f703e0b49f0d40b`. Its recorded design is:

```text
RGB image (3 × 64 × 64)
  → Residual convolution (32 output channels, 3 × 3 kernel, stride 1)
  → Max pooling (2 × 2)
  → Global average pooling
  → Flatten
  → Linear layer (64 units)
  → ReLU
  → Dropout (0.2)
  → Linear classifier (4 classes)
```

This model has **12,740 trainable parameters** and a recorded size of **51,752 bytes** (about 50.5 KiB). Its recorded compute estimate is **83,366,400 FLOPs** (41,683,200 multiply-accumulate operations under the project's convention).

## Final held-out test results

The selected checkpoint was evaluated on the 500-image test split after search. The stored experiment record reports:

| Metric | Result |
| --- | ---: |
| Correct predictions | 299 / 500 |
| Test accuracy | **59.8%** |
| Test loss | 0.9726 |
| Median inference latency | 0.494 ms |
| Parameters | 12,740 |
| Model size | 51,752 bytes (about 50.5 KiB) |
| Peak CUDA allocated memory | 2,766,848 bytes (about 2.64 MiB) |
| Search duration | 39.59 s |

Accuracy is the fraction of test examples assigned the correct class. The test accuracy is separate from the 59.0% validation accuracy used during search. The test set did not determine which architecture was selected.

## Confusion matrix

The original experiment record stored aggregate test metrics and the selected checkpoint, but not the prediction for every test image. To produce the matrix below, the saved selected checkpoint was run again on the same held-out test split. This replay produced **299 correct predictions out of 500**, matching the recorded 59.8% test accuracy.

Rows are the **actual** labels; columns are the model's **predicted** labels. The label order is `Earthquake`, `Fire`, `Flood`, `Normal`.

| Actual ↓ / Predicted → | Earthquake | Fire | Flood | Normal | Actual total |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Earthquake** | **63** | 3 | 31 | 28 | 125 |
| **Fire** | 1 | **73** | 9 | 42 | 125 |
| **Flood** | 6 | 2 | **79** | 38 | 125 |
| **Normal** | 4 | 17 | 20 | **84** | 125 |
| **Predicted total** | 74 | 95 | 139 | 192 | **500** |

The diagonal entries are correct predictions. Off-diagonal entries are errors. For example, 42 actual `Fire` images were classified as `Normal`; 73 actual `Fire` images were classified correctly.

### Per-class metrics from this matrix

For each class, true positives (TP) are the diagonal cell, false positives (FP) are other actual classes predicted as that class, and false negatives (FN) are examples of that actual class predicted as another class.

- **Precision** = TP / (TP + FP), or “of the images predicted as this class, what fraction were right?”
- **Recall** = TP / (TP + FN), or “of the images actually in this class, what fraction did the model find?”
- **F1** = 2 × precision × recall / (precision + recall).
- **Support** is the number of actual test images in that class.

| Class | Precision | Recall | F1 score | Support |
| --- | ---: | ---: | ---: | ---: |
| Earthquake | 85.14% | 50.40% | 63.32% | 125 |
| Fire | 76.84% | 58.40% | 66.36% | 125 |
| Flood | 56.83% | 63.20% | 59.85% | 125 |
| Normal | 43.75% | 67.20% | 53.00% | 125 |
| **Macro / weighted average** | **65.64%** | **59.80%** | **60.63%** | **500** |

Because each class has the same support, macro and support-weighted averages are equal here (apart from rounding). The matrix can be reproduced from the saved selected checkpoint and the exact test split; it cannot be reconstructed from aggregate accuracy alone.

## Compute environment recorded for the run

- GPU: NVIDIA GeForce RTX 5050 Laptop GPU
- CUDA reported by the worker: 13.4
- PyTorch: 2.15.0+cu134
- Python: 3.11.18
- Worker environment: Linux under WSL2, using the project's Docker worker configuration

These are the environment details captured for this experiment. GPU memory and latency are hardware- and runtime-specific, so they should not be treated as universal model properties.

## Interpretation and limitations

- This demonstrates the complete path from dataset loading through architecture search, CNN training, validation-based selection, held-out testing, and artifact storage.
- The measured test accuracy is **59.8%** on this 500-image AIDERv2 demonstration split. That is a modest result; it should not be presented as production-ready disaster classification.
- The run used only four candidate evaluations and one training epoch per candidate. More candidates, longer training, and repeated seeds are needed for a robust comparison.
- This is one run with seed 42. It does not establish how consistent the result is across random seeds or how Random Search compares with the other search algorithms.
- The class-wise confusion matrix is useful for seeing error patterns, but its estimates are based on only 125 test images per class.
- The dataset is a small four-class demonstration subset, not the full AIDERv2 collection.
- Robustness, calibration, and multi-objective search were not enabled for this run.

For a research-grade comparison, use the same dataset split, search space, evaluation budget, and training budget for every algorithm, repeat across multiple seeds, and report mean and standard deviation for test metrics. Keep a final test set untouched until model selection and tuning are complete.

## Related implementation and artifacts

Relevant project locations (relative to the repository root):

- NAS search algorithms and candidate generation: `backend/app/nas/`
- Experiment orchestration and evaluation: `backend/app/api/app.py` (API) and `backend/app/worker.py` (compute worker)
- API schemas and experiment data: `backend/app/`
- Selected run artifacts: `artifacts/api-runs/035871d0-a066-44c5-b419-f815218f6354/` (when retained in the local data directory)

The run artifacts include the selected architecture description and model checkpoint. Keep the checkpoint together with the matching dataset split and preprocessing configuration when reproducing these predictions.
