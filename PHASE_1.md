# EVOLVE-NET — Phase 1 Implementation Prompt

## NAS Foundation and Architecture Evaluation Engine

You are a senior Machine Learning Systems Engineer, Neural Architecture Search (NAS) researcher, and Python software architect.

Your task is to **implement Phase 1 of EVOLVE-NET** in the existing project repository.

Do not merely explain how to implement it. Inspect the existing repository, understand its current state, and then implement the required functionality directly in the codebase.

The objective is to build a functional, modular, tested Neural Architecture Search engine that can automatically generate neural network architectures, convert them into executable PyTorch models, train and evaluate them, and evolve them using a Genetic Algorithm.

---

# 1. Project Context

## Project Name

EVOLVE-NET

## Project Definition

EVOLVE-NET is an adaptive Neural Architecture Search framework designed to automatically discover efficient neural network architectures for a given task, dataset, and hardware environment.

The long-term objective is to develop a research-oriented AI system that can learn how to conduct architecture search more effectively.

The framework will eventually include:

- Multiple architecture-search algorithms.
- An Adaptive Meta-Search Controller.
- Dynamic strategy switching.
- Search Doctor for stagnation detection.
- Hardware-aware multi-objective optimization.
- Architecture Memory and knowledge reuse.
- Surrogate-assisted architecture evaluation.
- Robustness and uncertainty evaluation.
- Architecture lineage and a research dashboard.

However, **this implementation must focus exclusively on Phase 1**.

## Phase 1 Objective

Build the fundamental NAS engine that can:

1. Load and validate an image-classification dataset.
2. Represent neural networks using architecture genomes.
3. Generate valid candidate architectures.
4. Convert architecture genomes into executable PyTorch models.
5. Train candidate models automatically.
6. Evaluate candidate performance and resource metrics.
7. Evolve candidate architectures using a Genetic Algorithm.
8. Save experiment configurations, results, genomes, and checkpoints.
9. Execute a complete NAS experiment without manually designing the neural network.

The final deliverable must be a working end-to-end NAS pipeline.

---

# 2. Important Development Instructions

Before writing code:

1. Inspect the existing repository and identify its current structure.
2. Read existing README, configuration files, dependencies, and source code.
3. Identify which components already exist and which are missing.
4. Reuse working code where appropriate.
5. Do not overwrite existing functionality without understanding it.
6. Do not create duplicate modules with different names for the same responsibility.
7. Do not assume that the repository is empty.
8. Do not make unnecessary changes to unrelated files.

If the project already contains a frontend or other infrastructure, leave it intact unless a Phase 1 requirement explicitly depends on it.

Implement Phase 1 incrementally.

After each major component:

- Run its tests.
- Fix errors.
- Verify that the implementation works.
- Update the implementation checklist.
- Continue to the next component.

Do not generate hundreds of lines of untested code and claim the phase is complete.

---

# 3. Technology Stack

Use the following stack for Phase 1.

## Core AI and Numerical Computing

- Python 3.11 or another compatible Python version supported by the installed PyTorch environment.
- PyTorch for neural network construction and training.
- NumPy for numerical operations.
- Pandas for experiment result processing.
- scikit-learn for relevant utilities and dataset splitting.

## NAS and Search

- A custom architecture-search framework.
- A custom Genetic Algorithm or DEAP.
- Prefer a custom Genetic Algorithm implementation if it provides clearer control over genome mutation, crossover, validation, and experiment logging.

## Model Evaluation

- PyTorch.
- TorchMetrics where appropriate, or correctly implemented PyTorch metrics.
- ONNX export support may be prepared as an optional utility, but advanced model deployment is not a Phase 1 priority.

## Backend Foundation

- Python.
- Pydantic for structured configuration and validation where appropriate.
- SQLAlchemy and PostgreSQL may be used if the existing repository already uses them.

For the initial implementation, do not introduce PostgreSQL solely to store a small number of local experiments. A clean local JSON/JSONL-based experiment storage implementation is acceptable if it is modular and can later be migrated.

## Experiment Tracking

- Structured experiment logs.
- Reproducible configuration files.
- MLflow integration may be optional if it is already configured, but do not make Phase 1 dependent on an external tracking server.

## Testing

- pytest.
- Unit tests.
- Integration tests.
- End-to-end tests.

Use the existing dependency-management system if one is already present.

---

# 4. Required Project Architecture

Create or adapt a clean modular Python backend.

Use the following as a logical reference. Adapt the exact folder names to the existing repository if necessary.

```text
EVOLVE-NET/
│
├── backend/
│   ├── app/
│   │   ├── core/
│   │   │   ├── config.py
│   │   │   ├── logging.py
│   │   │   └── reproducibility.py
│   │   │
│   │   ├── datasets/
│   │   │   ├── base.py
│   │   │   ├── image_classification.py
│   │   │   ├── transforms.py
│   │   │   ├── splitting.py
│   │   │   └── validation.py
│   │   │
│   │   ├── nas/
│   │   │   ├── genome/
│   │   │   │   ├── schema.py
│   │   │   │   ├── validation.py
│   │   │   │   └── serialization.py
│   │   │   │
│   │   │   ├── generator/
│   │   │   │   ├── random_generator.py
│   │   │   │   └── population.py
│   │   │   │
│   │   │   ├── builder/
│   │   │   │   ├── model_builder.py
│   │   │   │   └── shape_validation.py
│   │   │   │
│   │   │   ├── training/
│   │   │   │   ├── trainer.py
│   │   │   │   ├── callbacks.py
│   │   │   │   └── checkpoint.py
│   │   │   │
│   │   │   ├── evaluation/
│   │   │   │   ├── evaluator.py
│   │   │   │   ├── metrics.py
│   │   │   │   └── profiling.py
│   │   │   │
│   │   │   └── search/
│   │   │       ├── genetic_algorithm.py
│   │   │       ├── operators.py
│   │   │       ├── fitness.py
│   │   │       └── selection.py
│   │   │
│   │   ├── experiments/
│   │   │   ├── experiment.py
│   │   │   ├── runner.py
│   │   │   └── storage.py
│   │   │
│   │   └── main.py
│   │
│   ├── tests/
│   │   ├── test_dataset.py
│   │   ├── test_genome.py
│   │   ├── test_generator.py
│   │   ├── test_model_builder.py
│   │   ├── test_training.py
│   │   ├── test_evaluation.py
│   │   ├── test_genetic_algorithm.py
│   │   └── test_end_to_end.py
│   │
│   ├── scripts/
│   │   ├── run_nas.py
│   │   └── inspect_architecture.py
│   │
│   ├── configs/
│   │   └── phase1_demo.yaml
│   │
│   ├── requirements.txt
│   └── README.md
│
├── datasets/
├── artifacts/
├── experiments/
├── .env.example
├── .gitignore
└── README.md
```

This is a suggested structure, not a requirement to duplicate existing directories.

Keep modules logically separated and avoid creating excessively large files.

---

# 5. Repository and Configuration Foundation

Implement the following:

- Centralized configuration loading.
- Environment-variable support where needed.
- A `.env.example` file.
- A proper `.gitignore`.
- Logging configuration.
- Random seed management.
- Device selection.
- Experiment ID generation.
- Consistent architecture ID generation.
- Error handling.
- Dependency configuration.

The system must support:

```text
CPU
CUDA GPU, when available
```

Automatically select an available device, but allow the user to override it through configuration.

Do not assume CUDA is installed.

Ensure the project can run on a normal CPU-only machine.

Never commit:

- Dataset files.
- Model checkpoints.
- Large generated artifacts.
- Secrets.
- Environment-specific configuration.
- Temporary experiment logs.

---

# 6. Dataset Management

Implement a reusable image-classification dataset pipeline.

## 6.1 Dataset Loading

Use PyTorch `Dataset` and `DataLoader`.

Support image classification datasets with:

- Input images.
- Class labels.
- Configurable input dimensions.
- Configurable number of classes.
- Configurable batch size.
- Configurable number of workers.

The initial implementation should support a simple directory-based image dataset and a small benchmark dataset such as CIFAR-10.

Do not require a large disaster-image dataset for Phase 1 development.

## 6.2 Dataset Metadata

Record:

- Dataset name.
- Dataset source or path.
- Number of samples.
- Number of classes.
- Class names.
- Input dimensions.
- Channel count.
- Batch size.
- Train/validation/test split sizes.

## 6.3 Data Splitting

Implement configurable train, validation, and test splits.

Requirements:

- Reproducible splitting using a random seed.
- No overlap between splits.
- Stratified splitting where appropriate.
- Dataset split metadata must be saved with the experiment.

**The test set must never be used for architecture selection, Genetic Algorithm fitness, early stopping, or hyperparameter tuning.**

Use validation performance for architecture search.

Use the test set only for final evaluation of selected architectures.

## 6.4 Preprocessing

Implement:

- Image resizing.
- Tensor conversion.
- Normalization.
- Configurable basic augmentation.
- Validation of missing or corrupted images.
- Validation of missing labels.
- Clear error messages for unsupported inputs.

Do not overcomplicate augmentation in Phase 1.

---

# 7. Architecture Genome and Representation

This is one of the most important components of EVOLVE-NET.

Create a stable architecture representation that is independent of PyTorch model objects.

The genome must describe the neural network structure and be serializable.

## 7.1 Initial Architecture Representation

For Phase 1, begin with a sequential CNN architecture representation.

A genome may contain:

```json
{
  "input_shape": [3, 32, 32],
  "num_classes": 10,
  "layers": [
    {
      "type": "conv",
      "out_channels": 32,
      "kernel_size": 3,
      "stride": 1,
      "padding": 1
    },
    {
      "type": "batch_norm"
    },
    {
      "type": "relu"
    },
    {
      "type": "pool",
      "pool_type": "max",
      "kernel_size": 2
    },
    {
      "type": "conv",
      "out_channels": 64,
      "kernel_size": 3,
      "stride": 1,
      "padding": 1
    },
    {
      "type": "relu"
    },
    {
      "type": "global_avg_pool"
    },
    {
      "type": "linear",
      "out_features": 128
    },
    {
      "type": "relu"
    },
    {
      "type": "dropout",
      "rate": 0.2
    },
    {
      "type": "classifier",
      "out_features": 10
    }
  ]
}
```

This is an illustrative format. Implement a clean typed schema rather than blindly copying the JSON.

## 7.2 Supported Layer Types

Initially support:

- Convolution.
- Fully connected / linear.
- Max pooling.
- Average pooling.
- Global average pooling.
- Batch normalization.
- ReLU.
- Leaky ReLU.
- GELU or another suitable activation.
- Dropout.
- Flatten, if needed.

Support skip connections only if they can be implemented and validated reliably within the chosen representation.

Do not add arbitrary graph complexity before the sequential architecture pipeline works.

## 7.3 Genome Validation

Implement validation for:

- Valid layer types.
- Valid parameter ranges.
- Minimum and maximum depth.
- Maximum channel count.
- Maximum hidden-layer width.
- Valid kernel sizes.
- Valid dropout rates.
- Correct classifier output dimensions.
- Compatible tensor shapes.
- Valid input dimensions.
- Valid layer ordering.

Reject invalid genomes before training.

Return informative validation errors instead of allowing obscure PyTorch runtime failures.

## 7.4 Serialization

Implement:

- Genome → JSON/dictionary.
- JSON/dictionary → genome.
- Genome cloning.
- Canonical genome representation.
- Stable architecture ID.

The architecture ID should be based on a canonical representation of the genome, such as a deterministic hash.

Ensure equivalent genomes produce consistent IDs.

---

# 8. Architecture Generator

Implement a random architecture generator that creates valid candidate genomes.

The generator must:

- Respect configured depth limits.
- Respect channel and width limits.
- Select supported layer types.
- Generate valid layer parameters.
- Ensure the classifier matches the number of classes.
- Produce architectures compatible with the input shape.
- Avoid invalid tensor dimensions.
- Support reproducible random generation.

Implement:

1. Single architecture generation.
2. Initial population generation.
3. Configurable search-space constraints.
4. Generator validation tests.

The generator must not simply return one fixed architecture repeatedly.

Test it across multiple random seeds and verify that it produces structurally diverse candidates.

---

# 9. PyTorch Architecture Builder

Implement a genome-to-PyTorch converter.

The builder must:

- Parse the architecture genome.
- Create the corresponding PyTorch modules.
- Construct the network dynamically.
- Validate the model using a dummy input tensor.
- Detect invalid tensor shapes.
- Validate output dimensions.
- Support forward propagation.
- Calculate parameter count.
- Provide a basic model summary.

The resulting model must be a valid `torch.nn.Module`.

## Required Validation

For an image-classification task:

```text
Input:
(batch_size, channels, height, width)

Output:
(batch_size, num_classes)
```

Test generated architectures using random input tensors.

The builder must produce useful errors when an invalid genome cannot be converted.

Do not silently modify invalid genomes during model construction.

---

# 10. Training Engine

Implement a configurable PyTorch training engine.

## 10.1 Training Configuration

Support:

- Epoch count.
- Batch size.
- Learning rate.
- Optimizer.
- Weight decay.
- Loss function.
- Device.
- Early stopping.
- Checkpoint directory.
- Random seed.

Initially support:

- CrossEntropyLoss.
- SGD.
- Adam.
- AdamW, if appropriate.

## 10.2 Training Loop

Implement:

- Training epoch.
- Validation epoch.
- Loss calculation.
- Accuracy calculation.
- Gradient calculation.
- Optimizer update.
- Validation after each epoch.
- Training and validation metric recording.

Ensure the model is correctly switched between:

```python
model.train()
model.eval()
```

Use `torch.no_grad()` during validation.

## 10.3 Early Stopping

Implement configurable early stopping based on validation loss or validation accuracy.

Support:

- Patience.
- Minimum improvement threshold.
- Best epoch tracking.
- Restoration of the best checkpoint where appropriate.

## 10.4 Checkpointing

Save:

- Model state.
- Optimizer state where required.
- Epoch.
- Best validation metric.
- Training configuration.
- Architecture genome.
- Random seed.

Use unique checkpoint paths.

Do not overwrite checkpoints belonging to unrelated experiments.

## 10.5 Failure Handling

Handle:

- Out-of-memory errors.
- Invalid model outputs.
- Non-finite loss.
- Training divergence.
- Invalid candidate architectures.
- Interrupted training.

Failed evaluations must be recorded with a failure status and useful error information.

Do not silently discard failed candidates.

---

# 11. Architecture Evaluation Engine

Create a common evaluation interface for all candidate architectures.

The evaluator should accept:

- Architecture genome.
- Dataset configuration.
- Training configuration.
- Evaluation configuration.
- Experiment ID.

It should return a structured evaluation result.

## Required Metrics

Record:

- Validation accuracy.
- Validation loss.
- Training duration.
- Number of parameters.
- Model size.
- FLOPs or MACs, when supported.
- Inference latency.
- Peak memory usage, where supported.
- Evaluation status.
- Failure reason, if applicable.

## Metric Requirements

### Accuracy and Loss

Use validation metrics for search fitness.

### Parameter Count

Calculate the number of trainable parameters.

### Model Size

Record the serialized model size or estimate it consistently.

### FLOPs / MACs

Use an appropriate profiling library if available.

If a metric cannot be measured reliably, record it as unavailable rather than inventing a value.

### Inference Latency

Implement a basic latency benchmark:

1. Load the model onto the selected device.
2. Set evaluation mode.
3. Perform warm-up iterations.
4. Run repeated inference measurements.
5. Synchronize CUDA when necessary.
6. Record average and median latency.
7. Record the device and measurement configuration.

Distinguish measured latency from estimated complexity.

### Memory

Measure peak inference memory where supported.

Do not report zero memory when measurement is unavailable.

---

# 12. Genetic Algorithm — Initial Search Strategy

Implement a complete Genetic Algorithm that evolves neural architecture genomes.

The Genetic Algorithm must operate on architecture representations, not directly on PyTorch model objects.

## 12.1 Population

Support:

- Configurable population size.
- Initial population generation.
- Candidate IDs.
- Fitness values.
- Evaluation status.
- Architecture uniqueness checks.

## 12.2 Fitness Function

For Phase 1, use validation accuracy as the primary objective.

A simple fitness function may be:

```text
fitness = validation_accuracy
```

Invalid or failed candidates must receive an appropriate invalid status and must not be treated as successful architectures.

Keep the fitness function modular so that Phase 2 can introduce multi-objective optimization.

Do not implement the full Pareto optimization system in Phase 1.

## 12.3 Selection

Implement a suitable parent-selection method, such as:

- Tournament selection.
- Rank selection.

Make the method configurable if practical.

## 12.4 Mutation

Implement architecture mutation operators such as:

- Change convolution channel count.
- Change kernel size.
- Add a valid layer.
- Remove a layer.
- Change activation.
- Change dropout rate.
- Change hidden-layer width.
- Change pooling configuration.

Every mutation must produce a valid genome or be rejected and retried within a bounded number of attempts.

Do not allow mutation to create an infinite retry loop.

## 12.5 Crossover

Implement architecture crossover.

For sequential genomes, use a safe approach such as:

- Selecting compatible layer segments from two parents.
- Combining compatible prefixes or blocks.
- Reconstructing a valid classifier at the end.

Validate every offspring before evaluation.

If crossover cannot produce a valid child, fall back to a cloned parent or valid mutation.

## 12.6 Survivor Selection

Implement:

- Replacement.
- Elitism.
- Preservation of the best candidate.
- Configurable elite count.

The best candidate must not be lost during evolution.

## 12.7 Search Tracking

Track:

- Generation number.
- Evaluation count.
- Best fitness.
- Average fitness.
- Population diversity.
- Number of valid candidates.
- Number of failed candidates.
- Generation duration.

Save the best architecture after each generation.

## 12.8 Termination

Support:

- Maximum generations.
- Maximum architecture evaluations.
- Optional target validation accuracy.
- Optional time budget.

The search must terminate cleanly when a configured limit is reached.

---

# 13. Experiment Storage and Reproducibility

Create a structured experiment system.

Every experiment must have a unique ID.

Store:

- Experiment configuration.
- Dataset configuration.
- Dataset split information.
- Random seed.
- Search algorithm.
- Population size.
- Generation count.
- Training configuration.
- Architecture genomes.
- Evaluation metrics.
- Checkpoint paths.
- Architecture lineage.
- Experiment status.
- Failure information.
- Start and completion timestamps.

Implement:

- Experiment creation.
- Experiment update.
- Experiment retrieval.
- Experiment listing.
- Candidate retrieval.
- Best architecture retrieval.
- Experiment status tracking.

Use a storage abstraction so the implementation can later support PostgreSQL without rewriting the NAS engine.

For initial local development, structured JSON/JSONL records and organized artifact directories are acceptable.

Ensure repeated experiment IDs cannot overwrite unrelated experiments.

---

# 14. End-to-End NAS Experiment

Create a single command that runs the complete Phase 1 pipeline.

Example:

```bash
python -m app.scripts.run_nas --config configs/phase1_demo.yaml
```

Adapt the command to the existing project structure.

The pipeline must:

1. Load the experiment configuration.
2. Initialize random seeds.
3. Load and validate the dataset.
4. Create reproducible train/validation/test splits.
5. Generate an initial population.
6. Validate candidate genomes.
7. Build PyTorch models.
8. Train candidate architectures.
9. Evaluate candidate architectures.
10. Assign fitness.
11. Execute Genetic Algorithm selection.
12. Perform mutation and crossover.
13. Evaluate offspring.
14. Create the next generation.
15. Preserve the best architecture.
16. Save experiment history.
17. Save the best genome and checkpoint.
18. Produce a final experiment summary.

The user must be able to run this command without manually writing a neural network.

---

# 15. Demo Configuration

Create a lightweight Phase 1 demo configuration.

Use a small dataset such as CIFAR-10 or another suitable image-classification benchmark.

The configuration should include:

```yaml
experiment:
  name: phase1_nas_demo
  seed: 42

dataset:
  name: cifar10
  input_shape: [3, 32, 32]
  num_classes: 10
  batch_size: 64
  train_split: 0.8
  validation_split: 0.1
  test_split: 0.1

architecture:
  min_depth: 3
  max_depth: 10
  max_channels: 128
  max_hidden_width: 256

training:
  epochs: 5
  learning_rate: 0.001
  optimizer: adam
  early_stopping_patience: 3

search:
  algorithm: genetic_algorithm
  population_size: 6
  generations: 3
  mutation_rate: 0.3
  crossover_rate: 0.7
  elite_count: 1
  evaluation_budget: 30

hardware:
  device: auto
```

These values are illustrative and should be adjusted if necessary to ensure the demo runs on the available hardware.

The demo should prioritize successful execution and verification over achieving state-of-the-art accuracy.

Do not claim that the demo proves the research hypothesis.

---

# 16. Testing Requirements

Create comprehensive tests using pytest.

## Dataset Tests

- Dataset loading.
- Metadata extraction.
- Train/validation/test splitting.
- Reproducible splits.
- Missing-label detection.
- Invalid-image handling.

## Genome Tests

- Genome creation.
- Genome serialization.
- Genome deserialization.
- Architecture ID generation.
- Valid genome acceptance.
- Invalid genome rejection.

## Generator Tests

- Random generation.
- Reproducibility.
- Structural diversity.
- Constraint enforcement.
- Valid output genomes.

## Model Builder Tests

- Genome-to-model conversion.
- Forward propagation.
- Output dimensions.
- Parameter count.
- Invalid architecture handling.

## Training Tests

- Training loop execution.
- Validation execution.
- Checkpoint creation.
- Early stopping.
- CPU execution.
- Failure handling.

Use small synthetic datasets for unit tests to keep them fast.

## Evaluation Tests

- Accuracy calculation.
- Loss calculation.
- Parameter count.
- Model size.
- Latency measurement.
- Evaluation result serialization.

## Genetic Algorithm Tests

- Initial population generation.
- Parent selection.
- Mutation.
- Crossover.
- Offspring validation.
- Elitism.
- Generation tracking.
- Termination conditions.
- Best candidate preservation.

## End-to-End Test

Run a tiny NAS experiment using:

- A synthetic image dataset.
- A very small population.
- One or two generations.
- One or two training epochs.

Verify that the complete pipeline runs and produces:

- An experiment record.
- Candidate genomes.
- Evaluation results.
- A best architecture.
- A model checkpoint.
- A final experiment summary.

---

# 17. Documentation Requirements

Update the project README with:

- Project overview.
- Phase 1 scope.
- Technology stack.
- Installation instructions.
- Environment setup.
- Dataset setup.
- Configuration explanation.
- How to run tests.
- How to run the NAS demo.
- How to inspect generated architectures.
- How to retrieve experiment results.
- Known limitations.

Document the architecture genome format.

Document the Genetic Algorithm operators.

Document the evaluation metrics.

Document how reproducibility is achieved.

Do not claim that future Phase 2, 3, 4, or 5 components are implemented if they are not.

---

# 18. Strict Phase 1 Scope

Do not implement the following as part of this task:

- Adaptive Meta-Search Controller.
- Learned strategy selection.
- Dynamic strategy switching.
- Search Doctor.
- Hill Climbing.
- Simulated Annealing.
- NSGA-II.
- Pareto-front optimization.
- Architecture Memory.
- Surrogate Model.
- Architecture Adversary.
- K-Means architecture clustering.
- Advanced robustness optimization.
- Uncertainty and calibration system.
- Full research dashboard.
- Complete frontend.
- Authentication.
- Cloud deployment.
- Full disaster-image application.
- Advanced architecture lineage visualization.

These belong to later phases.

You may design clean interfaces that allow these components to be added later, but do not prematurely implement them.

---

# 19. Engineering Standards

Follow these standards throughout the implementation:

- Use clear Python type hints.
- Use dataclasses or Pydantic models for structured configurations.
- Keep functions focused and reasonably small.
- Avoid circular imports.
- Separate genome logic from PyTorch model logic.
- Separate training from evaluation.
- Separate search logic from model construction.
- Avoid global mutable state.
- Use deterministic random generators where appropriate.
- Use meaningful exception classes.
- Avoid silent failures.
- Avoid hardcoded absolute paths.
- Use pathlib for filesystem operations.
- Keep configuration separate from implementation.
- Avoid unnecessary dependencies.
- Do not create placeholder functions that return fake results.
- Do not use mock metrics in the actual NAS pipeline.
- Do not claim GPU support without testing it.
- Do not claim latency or FLOPs measurements unless they are actually measured or estimated using a documented method.

The system must remain usable on CPU.

---

# 20. Phase 1 Acceptance Criteria

Phase 1 is complete only when all of the following are demonstrated:

1. A dataset can be loaded and validated.
2. Train, validation, and test splits are reproducible and separate.
3. The architecture generator produces valid and diverse genomes.
4. Genomes can be serialized and reconstructed.
5. The PyTorch builder converts genomes into executable models.
6. Generated models produce correct output dimensions.
7. Candidate models can be trained automatically.
8. Candidate models can be evaluated using validation data.
9. Parameter count and model size can be recorded.
10. Latency can be measured or explicitly marked unavailable.
11. The Genetic Algorithm can evolve a population across multiple generations.
12. Mutation and crossover produce valid offspring.
13. Elitism preserves the best candidate.
14. Experiment records are saved and retrievable.
15. Checkpoints are saved with unique paths.
16. Failed evaluations are recorded.
17. A complete NAS experiment can run from a single command.
18. The best architecture and its checkpoint can be retrieved.
19. Unit tests and integration tests pass.
20. The README explains how to reproduce the experiment.

The final demonstration must show the system automatically discovering and evaluating architectures without manually defining each neural network.

---

# 21. Required Final Response After Implementation

When the implementation is complete, provide a concise but detailed implementation report containing:

## A. What Was Implemented

List the completed modules and their responsibilities.

## B. Repository Changes

List the important files created or modified.

## C. How to Run

Provide exact commands for:

- Installing dependencies.
- Running tests.
- Running the Phase 1 demo.
- Inspecting the best architecture.
- Retrieving experiment results.

## D. Test Results

Report:

- Tests executed.
- Number of tests passed.
- Number of tests failed.
- Any tests not run and why.

Do not invent test results.

## E. Known Limitations

Clearly identify any incomplete functionality or limitations.

## F. Phase 1 Status

State whether Phase 1 acceptance criteria are fully satisfied.

If some criteria are incomplete, list them explicitly.

Do not proceed to Phase 2 until Phase 1 has been implemented, tested, and verified.

---

# Final Instruction

Start by inspecting the existing EVOLVE-NET repository.

Then implement Phase 1 in a logical sequence, testing each component as it is completed.

Prioritize a reliable, reproducible, end-to-end Neural Architecture Search engine over unnecessary complexity or visual polish.

**The final result must be a functional NAS research foundation capable of generating, training, evaluating, and evolving neural network architectures automatically.**
