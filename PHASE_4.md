# EVOLVE-NET — PHASE 4: ARCHITECTURE MEMORY, SURROGATE INTELLIGENCE AND ROBUSTNESS

## 1. PROJECT CONTEXT

You are working on EVOLVE-NET, a multi-strategy Neural Architecture Search (NAS) framework developed using Python and PyTorch.

EVOLVE-NET aims to automatically generate, train, evaluate, optimize, and discover efficient neural network architectures.

The project follows a phased development roadmap.

### Phase 1 — NAS Foundation

Established:
- Architecture genome representation.
- Architecture generation.
- Architecture validation.
- Mutation and crossover.
- PyTorch model construction.
- Model training and evaluation.
- Genetic Algorithm.
- Dataset loading.
- Experiment execution and storage.

### Phase 2 — Multiple Search Strategies

Introduced:
- Common search algorithm interface.
- Random Search.
- Genetic Algorithm.
- Hill Climbing.
- Simulated Annealing.
- NSGA-II.
- Multi-objective optimization.
- Pareto-front generation.
- Hardware-aware evaluation.
- Controlled search benchmarking.

### Phase 3 — Adaptive Meta-Search

Introduced:
- Search-space feature extraction.
- Live search-state monitoring.
- Meta-search experiment dataset.
- Learned Meta-Search Controller.
- Initial strategy selection.
- Dynamic strategy switching.
- Search Doctor.
- Controlled adaptive-search evaluation.

### Phase 4 — Architecture Memory, Surrogate Intelligence and Robustness

The objective of Phase 4 is to make EVOLVE-NET capable of learning from previous architecture-search experiments, reusing useful architecture knowledge, predicting candidate performance before expensive evaluation, understanding architecture families, testing difficult search scenarios, and discovering architectures that remain reliable under changing input conditions.

**Central objective: EVOLVE-NET should reduce unnecessary exploration and expensive candidate evaluations by reusing historical knowledge and predictive models, while discovering architectures that offer a reliable balance between accuracy, computational efficiency, and robustness.**

---

# 2. MANDATORY DEVELOPMENT INSTRUCTIONS

Before implementation, inspect the complete existing repository.

Understand the actual implementation of:

- Architecture genomes.
- Architecture generator.
- Model builder.
- Dataset abstraction.
- Training engine.
- Evaluation engine.
- Search algorithm interface.
- Random Search.
- Genetic Algorithm.
- Hill Climbing.
- Simulated Annealing.
- NSGA-II.
- Multi-objective fitness.
- Pareto-front management.
- Hardware-aware evaluation.
- Experiment storage.
- Phase 3 Meta-Search Controller.
- Search-state monitoring.
- Dynamic strategy switching.
- Search Doctor.
- Existing benchmarking infrastructure.

Do not assume that modules have specific filenames or locations.

### Strict development rules

1. Do not rebuild the project.
2. Do not replace working Phase 1, Phase 2, or Phase 3 implementations unnecessarily.
3. Reuse existing interfaces and abstractions.
4. Keep architecture genomes separate from executable PyTorch models.
5. Preserve experiment reproducibility.
6. Preserve existing experiment records.
7. Keep Phase 4 components modular.
8. Avoid introducing duplicate storage systems.
9. Do not hardcode surrogate predictions or architecture retrieval results.
10. Do not treat surrogate predictions as ground truth.
11. Do not treat raw softmax confidence as calibrated probability.
12. Prevent data leakage between training, validation, and test sets.
13. Validate every transferred architecture against the target search space.
14. Do not allow robustness evaluation to use the final test set for architecture selection.
15. Do not mark a component complete merely because its class or interface exists.
16. Implement and test incrementally.
17. Record negative results and limitations.
18. Maintain compatibility with previous experiment formats.
19. Update documentation and phase checklists accurately.
20. Use the project name EVOLVE-NET consistently.

Before implementation, provide a repository audit identifying:
- Existing functionality.
- Missing functionality.
- Reusable modules.
- Required modifications.
- New modules.
- Data and storage requirements.
- Dependencies between Phase 4 components.

Then proceed with implementation.

---

# 3. PHASE 4.1 — ARCHITECTURE MEMORY

## Objective

Implement a persistent Architecture Memory that stores information about previously discovered neural network architectures and their experimental performance.

EVOLVE-NET should be able to retrieve useful architectures from previous experiments instead of starting every search from scratch.

Architecture Memory is not merely a collection of model checkpoints.

It must preserve architecture structure, experimental context, performance, resource measurements, and lineage.

## 3.1 Architecture Memory data model

Define a structured architecture record.

Each record should contain:

### Architecture identity
- Unique architecture ID.
- Genome representation.
- Genome schema version.
- Architecture configuration.
- Model configuration.
- Architecture hash or canonical fingerprint.
- Creation timestamp.

### Task and dataset information
- Dataset identifier.
- Task type.
- Number of classes.
- Input dimensions.
- Input channels.
- Dataset size.
- Dataset feature description.
- Dataset split configuration.
- Preprocessing configuration.

### Search-space information
- Search-space identifier.
- Available layer types.
- Architecture depth limits.
- Width limits.
- Connection constraints.
- Parameter constraints.
- Computation constraints.
- Search-space feature vector.

### Training information
- Optimizer.
- Learning rate.
- Batch size.
- Number of epochs.
- Loss function.
- Training seed.
- Training configuration.
- Training duration.

### Evaluation information
- Validation accuracy.
- Validation loss.
- Test metrics where legitimately available.
- Parameter count.
- Model size.
- FLOPs or MACs.
- Inference latency.
- Peak memory.
- Robustness metrics where available.
- Uncertainty and calibration metrics where available.

### Search lineage
- Source experiment ID.
- Search algorithm.
- Parent architecture IDs.
- Child architecture IDs.
- Mutation history.
- Crossover history.
- Generation or iteration.
- Discovery method.

### Evaluation status
- Successful.
- Failed.
- Interrupted.
- Invalid architecture.
- Incomplete evaluation.

Preserve failure information rather than silently discarding unsuccessful candidates.

## 3.2 Architecture storage

Reuse the existing experiment-storage architecture wherever practical.

Support:
- Genome storage.
- Metadata storage.
- Evaluation record storage.
- Checkpoint references.
- Architecture lineage.
- Deduplication.
- Versioned schemas.

Store large checkpoint files separately from structured metadata.

Use the local filesystem initially if that matches the existing project. Do not introduce external object storage unless justified.

## 3.3 Architecture retrieval

Implement retrieval based on:

1. Task similarity.
2. Dataset characteristics.
3. Search-space similarity.
4. Architecture constraints.
5. Predictive performance.
6. Resource requirements.
7. Hardware constraints.

Allow queries such as:

- Retrieve high-performing CNN architectures for image classification.
- Retrieve architectures under a parameter limit.
- Retrieve architectures with low inference latency.
- Retrieve architectures compatible with a particular search space.
- Retrieve architectures discovered on related datasets.

Support configurable retrieval filters and ranking.

## 3.4 Architecture deduplication

Implement canonical architecture fingerprints.

Ensure equivalent genome representations can be identified where appropriate.

Prevent duplicate architecture records from unnecessarily occupying memory.

Do not incorrectly merge architectures that differ in meaningful structural or configuration properties.

## 3.5 Retrieval ranking

Implement a ranking mechanism that considers:

- Task compatibility.
- Search-space compatibility.
- Performance.
- Resource constraints.
- Architecture similarity.
- Record reliability.

Do not rank architectures solely by historical accuracy when the current task has different constraints.

## Deliverables

- Architecture Memory data model.
- Persistent storage.
- Architecture fingerprinting.
- Deduplication.
- Retrieval engine.
- Retrieval filters and ranking.
- Tests.
- Example retrieval reports.

---

# 4. PHASE 4.2 — KNOWLEDGE REUSE AND TRANSFER

## Objective

Use historical architecture knowledge to improve new architecture-search experiments.

EVOLVE-NET should be able to retrieve useful architectures and use them to initialize new searches.

## 4.2.1 Historical architecture retrieval

Retrieve candidate architectures from Architecture Memory using:

- Task similarity.
- Dataset similarity.
- Search-space similarity.
- Performance.
- Resource constraints.

## 4.2.2 Population initialization

Integrate historical architectures into the existing search initialization process.

Support:
- Initializing a population with selected historical architectures.
- Mixing historical candidates with newly generated random candidates.
- Seeding the initial population with top compatible architectures.
- Configurable reuse ratios.

Do not allow the entire population to consist of identical or near-identical historical candidates.

Preserve architecture diversity.

## 4.2.3 Compatibility checks

Before transferring an architecture, validate:

- Input dimensions.
- Number of input channels.
- Output classes.
- Layer availability.
- Architecture depth.
- Layer width.
- Connection compatibility.
- Genome schema.
- Parameter constraints.
- FLOPs constraints.
- Hardware constraints.

Reject incompatible architectures safely.

Do not silently modify a historical genome into a different architecture and still describe it as an exact transfer.

If adaptation is required, record the transformation and treat the resulting genome as a derived architecture with lineage.

## 4.2.4 Component-level reuse

Where the existing architecture representation supports it, investigate reuse of compatible architecture components.

Examples:
- Compatible convolutional blocks.
- Compatible activation configurations.
- Compatible feature-extraction sections.
- Compatible structural patterns.

Keep component reuse optional and constrained by architecture validity.

Do not implement weight transfer between unrelated tasks unless there is a valid and tested mechanism.

## 4.2.5 Cross-dataset transfer

Evaluate transfer between related datasets.

For example:
- MNIST to Fashion-MNIST.
- Fashion-MNIST to another compatible image-classification task.
- Related image-classification search spaces.

Record the source and destination datasets.

Distinguish architecture transfer from model-weight transfer.

Architecture transfer means reusing a network structure, not necessarily reusing trained weights.

## 4.2.6 Experimental comparison

Compare:

A. Search from scratch.

B. Search initialized with historical architectures.

C. Search initialized with a mixture of historical and randomly generated architectures.

Use:
- Equal evaluation budgets.
- Multiple random seeds.
- Identical dataset splits.
- Identical evaluation protocols.

Measure:
- Best validation performance.
- Time to reach a target performance.
- Number of evaluations.
- Total evaluation cost.
- Architecture diversity.
- Performance degradation or improvement.

## 4.2.7 Knowledge provenance

For every new experiment using historical knowledge, record:

- Retrieved architecture IDs.
- Source experiments.
- Retrieval criteria.
- Compatibility results.
- Reused architectures.
- Rejected architectures.
- Initialization method.
- Reuse ratio.
- Resulting performance.

This must make it possible to determine exactly which historical knowledge influenced a new search.

## Deliverables

- Knowledge retrieval integration.
- Historical population initialization.
- Compatibility checker.
- Optional component reuse.
- Cross-dataset transfer experiments.
- Scratch-versus-transfer benchmark.
- Knowledge provenance records.

---

# 5. PHASE 4.3 — SURROGATE MODEL

## Objective

Implement surrogate models that predict the likely performance and resource requirements of an architecture without immediately performing a full neural network training and evaluation.

This is one of the most important Phase 4 components.

Full candidate evaluation can be expensive.

A surrogate model should estimate candidate metrics and help prioritize which architectures deserve actual evaluation.

IMPORTANT:

A surrogate model predicts results. It does not replace the real evaluation engine.

## 5.1 Define surrogate input features

Build a structured feature representation combining:

### Architecture structural features
- Number of layers.
- Architecture depth.
- Layer-type counts.
- Channel widths.
- Kernel sizes.
- Pooling configurations.
- Activation types.
- Dense-layer widths.
- Dropout values.
- Connection characteristics.
- Estimated parameter count.
- Estimated computational complexity.

### Search-space features
- Search-space size or estimate.
- Available layer types.
- Architecture constraints.
- Maximum depth.
- Maximum width.
- Parameter limits.
- Computation limits.

### Task and dataset features
- Dataset size.
- Number of classes.
- Input dimensions.
- Number of channels.
- Task type.
- Dataset characteristics.

### Hardware features
- CPU or GPU configuration.
- Available memory.
- Target hardware identifier.
- Evaluation environment.

Ensure that feature schemas are versioned.

Handle missing and categorical features consistently.

## 5.2 Predict validation performance

Train regression models to predict:

- Validation accuracy.
- Validation loss.

Use actual previously evaluated architecture records as training targets.

Do not use surrogate-generated predictions as ground-truth labels for the primary supervised training dataset.

## 5.3 Predict resource metrics

Train separate or multi-output models to predict:

- Inference latency.
- Peak memory usage.

Model size and parameter count should also be available.

Where appropriate, derive deterministic metrics such as parameter count from architecture structure rather than using a learned predictor unnecessarily.

Keep measured latency separate from theoretical FLOPs and MACs.

## 5.4 Candidate surrogate algorithms

Use scikit-learn initially.

Evaluate:
- Random Forest Regressor.
- Gradient Boosting Regressor.
- Extra Trees Regressor where appropriate.
- Other suitable regression models.

Choose the final model using validation performance.

Do not assume a complex model is necessarily better than a simpler baseline.

## 5.5 Multi-metric prediction

Support separate predictions for:
- Accuracy.
- Loss.
- Latency.
- Memory.

For multi-objective search, use predicted values in a compatible candidate-ranking system.

Preserve objective directions and units.

## 5.6 Candidate ranking

Implement a surrogate-assisted candidate-ranking mechanism.

When a batch of candidate architectures is generated:

1. Extract candidate features.
2. Predict performance and resource metrics.
3. Check predicted constraints.
4. Rank candidates using configured objectives.
5. Select candidates for direct evaluation.
6. Send selected candidates to the real training and evaluation engine.
7. Store actual results.
8. Update the surrogate dataset.

Support:
- Predicted-performance ranking.
- Resource-constrained ranking.
- Multi-objective candidate prioritization.
- Exploration of uncertain candidates.

Do not permanently reject every candidate with a low predicted score.

The system must preserve exploration and avoid becoming trapped by surrogate bias.

## 5.7 Direct evaluation policy

Define when an architecture must be evaluated using the real training engine.

Direct evaluation should be used for:
- Promising candidates.
- High-uncertainty candidates.
- Candidates from poorly represented search-space regions.
- New architecture families.
- Periodic validation samples.
- Candidates needed to update the surrogate.

The policy must be configurable.

## 5.8 Periodic surrogate updates

Support updating surrogate models as new real evaluations become available.

Record:
- Training dataset version.
- Training records.
- Model version.
- Validation metrics.
- Update timestamp.
- Feature schema version.

Prevent a model from being evaluated using information it would not have had at the time of prediction.

## Deliverables

- Surrogate feature extractor.
- Regression training pipeline.
- Accuracy and loss prediction.
- Latency prediction.
- Memory prediction.
- Candidate-ranking system.
- Direct-evaluation policy.
- Periodic model updates.
- Tests.

---

# 6. PHASE 4.4 — SURROGATE RELIABILITY

## Objective

Ensure that EVOLVE-NET understands when surrogate predictions are reliable and when actual evaluation is necessary.

A surrogate model can make incorrect predictions, especially for architectures that differ significantly from its training data.

The system must not treat predicted metrics as ground truth.

## 6.1 Held-out architecture evaluation

Split actual architecture evaluation records into:

- Training architectures.
- Validation architectures.
- Held-out test architectures.

Prevent architecture leakage.

Where possible, include splits that hold out architecture families or regions of the search space rather than relying exclusively on random individual-record splits.

## 6.2 Prediction error metrics

For regression, calculate:

- Mean Absolute Error.
- Mean Squared Error.
- Root Mean Squared Error.
- R-squared where meaningful.

Report metrics separately for:
- Validation accuracy prediction.
- Validation loss prediction.
- Latency prediction.
- Memory prediction.

Use appropriate units and scales.

## 6.3 Error across search-space regions

Measure prediction error across:

- Shallow architectures.
- Deep architectures.
- Narrow architectures.
- Wide architectures.
- Different layer combinations.
- Low-parameter architectures.
- High-parameter architectures.
- Different task configurations.

Identify regions where surrogate predictions are unreliable.

## 6.4 Uncertainty estimation

Investigate suitable approaches:

- Ensemble disagreement.
- Model-based prediction intervals.
- Quantile regression where appropriate.
- Other suitable uncertainty-estimation techniques.

Do not treat an arbitrary model confidence score as calibrated uncertainty.

## 6.5 Reliability policy

Implement a reliability-aware candidate selection policy.

Examples:

High predicted performance + low uncertainty:
- Candidate may receive high evaluation priority.

High predicted performance + high uncertainty:
- Candidate should receive direct evaluation.

Low predicted performance + high uncertainty:
- Candidate may still be selected for exploration.

Low predicted performance + low uncertainty:
- Candidate may receive lower priority, subject to diversity requirements.

Make the policy configurable.

## 6.6 Real evaluation verification

Re-evaluate selected candidates using the actual training and evaluation engine.

Compare:
- Predicted accuracy versus actual accuracy.
- Predicted latency versus measured latency.
- Predicted memory versus measured memory.

Store prediction errors.

## 6.7 Measure the effect of surrogate errors

Evaluate whether inaccurate surrogate predictions:
- Reject useful architectures.
- Prioritize poor candidates.
- Reduce architecture diversity.
- Distort the final architecture selection.
- Reduce or increase actual evaluation cost.

## 6.8 Experimental comparison

Compare:

A. Full evaluation of every candidate.

B. Surrogate-assisted candidate selection.

Use equal or explicitly accounted evaluation budgets.

Report:
- Actual evaluation count.
- Evaluation cost saved.
- Total search time.
- Final architecture quality.
- Prediction error.
- Diversity.
- Missed high-quality candidates.

Do not claim that surrogate-assisted search is more efficient solely because fewer architectures were trained. It must also preserve acceptable architecture quality.

## Deliverables

- Surrogate validation pipeline.
- Uncertainty estimation.
- Reliability-aware selection.
- Prediction-error storage.
- Full-versus-surrogate comparison.
- Reliability report.

---

# 7. PHASE 4.5 — ARCHITECTURE CLUSTERING

## Objective

Identify families of similar architectures and understand how architecture structures relate to performance and computational cost.

Use clustering to improve architecture analysis, retrieval, and potentially search diversity.

## 7.1 Architecture feature vectors

Build architecture representations using:

- Architecture depth.
- Layer-type counts.
- Channel widths.
- Kernel sizes.
- Dense-layer dimensions.
- Pooling configurations.
- Connection characteristics.
- Parameter count.
- FLOPs/MACs.
- Model size.
- Performance metrics where appropriate.

Maintain separate structural and performance feature representations.

This allows clustering by architecture structure independently from clustering by performance.

## 7.2 Preprocessing

Implement:
- Numerical feature normalization.
- Categorical encoding.
- Missing-value handling.
- Feature schema versioning.

Avoid including arbitrary identifiers or experiment IDs as features.

Avoid letting one large-scale metric dominate distance calculations without normalization.

## 7.3 K-Means clustering

Implement K-Means using scikit-learn.

Support:
- Configurable cluster count.
- Reproducible random initialization.
- Multiple initialization attempts.
- Cluster assignment.
- Cluster centroids.
- Cluster summaries.

## 7.4 Determine suitable cluster counts

Evaluate candidate cluster counts using appropriate validation methods.

Consider:
- Elbow method.
- Silhouette score.
- Other suitable clustering validation measures.

Do not force a particular cluster count if the architecture dataset does not support meaningful separation.

## 7.5 Architecture family analysis

Identify:
- High-performing architecture families.
- Low-performing architecture families.
- Resource-efficient families.
- High-computation families.
- Architectures with similar structural patterns.
- Architecture families with distinct performance behavior.

## 7.6 Visualization

Generate visualizations showing:

- Architecture clusters.
- Cluster sizes.
- Performance distributions.
- Parameter distributions.
- Latency distributions.
- Cluster-level resource tradeoffs.

Use PCA or another appropriate dimensionality-reduction method for two-dimensional visualization when necessary.

Clearly label projected visualizations as projections rather than original architecture dimensions.

## 7.7 Integrate with Architecture Memory

Use cluster information to support:
- Architecture retrieval.
- Historical candidate diversity.
- Population initialization.
- Architecture-family exploration.

Do not use clustering as an unvalidated replacement for architecture compatibility checks.

## 7.8 Evaluate clustering usefulness

Compare search behavior with and without cluster-aware diversity or retrieval.

Measure:
- Architecture diversity.
- Search efficiency.
- Best performance.
- Evaluation cost.
- Coverage of architecture families.

## Deliverables

- Architecture feature extractor.
- K-Means implementation.
- Cluster validation.
- Cluster visualization.
- Architecture-family analysis.
- Architecture Memory integration.
- Tests.

---

# 8. PHASE 4.6 — ARCHITECTURE ADVERSARY

## Objective

Implement Architecture Adversary, a component that generates difficult but valid architecture-search scenarios to test the limits of EVOLVE-NET.

The purpose is to identify situations in which common search strategies, the Meta-Search Controller, or adaptive search may struggle.

Architecture Adversary must generate challenging search problems, not invalid architectures or random software failures.

## 8.1 Define challenging search scenarios

Generate scenarios involving:

1. Large search spaces.
2. Irregular search spaces.
3. Difficult architecture constraints.
4. Conflicting optimization objectives.
5. Search spaces where common strategies may stagnate.
6. Limited evaluation budgets.
7. Tight parameter constraints.
8. Tight computation constraints.
9. Hardware resource limitations.

## 8.2 Scenario generation

Implement a configurable scenario generator.

Each scenario should define:
- Scenario ID.
- Scenario category.
- Search-space configuration.
- Dataset/task configuration.
- Objective configuration.
- Resource constraints.
- Evaluation budget.
- Difficulty characteristics.
- Random seed.

Use valid configurations supported by the existing search-space system.

## 8.3 Adversarial scenario validity

Every generated scenario must pass:
- Search-space validation.
- Genome compatibility validation.
- Objective validation.
- Dataset compatibility checks.
- Resource constraint validation.

Reject scenarios that cannot be executed.

## 8.4 Controller generalization testing

Use Architecture Adversary scenarios to evaluate:
- Initial strategy-selection quality.
- Dynamic strategy switching.
- Search convergence.
- Evaluation efficiency.
- Failure handling.
- Controller generalization.

Do not include final adversarial test scenarios in controller training.

## 8.5 Measure failure modes

Record:
- Search stagnation.
- Strategy-selection mistakes.
- Excessive strategy switching.
- Architecture diversity collapse.
- Evaluation failures.
- Constraint violations.
- Surrogate prediction failures.
- Search budget exhaustion.

## 8.6 Architecture Adversary reporting

Generate scenario reports containing:
- Scenario characteristics.
- Why the scenario is challenging.
- Algorithms tested.
- Adaptive controller behavior.
- Search Doctor behavior.
- Final performance.
- Failure modes.
- Limitations.

## Deliverables

- Architecture Adversary.
- Valid scenario generator.
- Scenario validation.
- Adversarial benchmark suite.
- Controller generalization evaluation.
- Failure analysis reports.

---

# 9. PHASE 4.7 — ROBUSTNESS EVALUATION

## Objective

Discover architectures that maintain useful classification performance when their input images are affected by realistic visual changes.

Accuracy on clean validation images alone does not guarantee that a model will perform reliably on altered inputs.

Robustness should become an optional optimization objective.

## 9.1 Robustness evaluation pipeline

Implement an image perturbation evaluation pipeline.

Support:

### Blur
- Gaussian blur.
- Configurable blur strength.

### Image noise
- Gaussian noise.
- Configurable noise intensity.

### Lighting
- Low-light transformations.
- Brightness changes.

### Haze and smoke
- Configurable haze effects.
- Smoke-like visual degradation where relevant to the task.

### Contrast
- Contrast reduction.
- Contrast enhancement.

### Resolution
- Reduced image resolution.
- Resizing and interpolation effects.

Use controlled and reproducible transformation parameters.

## 9.2 Dataset integrity

Maintain separate clean and perturbed evaluation views.

Do not modify the original dataset.

Do not introduce transformed versions of test samples into architecture selection.

Use validation data for robustness-aware architecture selection.

Reserve test data for final evaluation.

## 9.3 Robustness metrics

Measure:

- Clean validation accuracy.
- Accuracy under each perturbation.
- Accuracy degradation.
- Average perturbed accuracy.
- Worst-case accuracy across configured perturbations.
- Robustness score.

Define the robustness score explicitly.

For example, one possible normalized degradation measure is:

Robustness degradation = Clean accuracy − Perturbed accuracy.

Also report absolute perturbed accuracy so that the result remains interpretable.

Do not hide severe performance degradation behind an average score.

## 9.4 Optional robustness objective

Integrate robustness into the existing multi-objective fitness system.

Support configurable combinations of:

- Accuracy maximization.
- Latency minimization.
- Memory minimization.
- FLOPs/MACs minimization.
- Robustness maximization.

Ensure objective directions are correct.

Do not force robustness optimization in every experiment.

## 9.5 Robustness-aware search

Compare:

A. Accuracy-only architecture search.

B. Accuracy plus robustness optimization.

C. Multi-objective accuracy, robustness, and resource optimization where appropriate.

Use equivalent evaluation budgets and controlled random seeds.

## 9.6 Perturbation severity

Support multiple transformation strengths.

Ensure that:
- Mild perturbations are realistic.
- Strong perturbations are clearly identified.
- Severity is recorded.
- Transformations are deterministic when a fixed seed is used.

## Deliverables

- Image perturbation pipeline.
- Robustness evaluator.
- Robustness metrics.
- Optional objective integration.
- Accuracy-only versus robustness-aware comparison.
- Tests and reports.

---

# 10. PHASE 4.8 — UNCERTAINTY AND CALIBRATION

## Objective

Enable EVOLVE-NET to assess how reliable a model's predictions are.

A neural network can make an incorrect prediction while assigning a very high softmax score.

Therefore, prediction confidence must not automatically be treated as calibrated probability.

## 10.1 Prediction confidence recording

For each evaluated model, record:
- Predicted class.
- Model output scores.
- Maximum softmax probability.
- Prediction correctness.
- Prediction confidence.

Support per-sample prediction records where required.

## 10.2 Calibration evaluation

Implement appropriate calibration measurements.

Include:

### Expected Calibration Error (ECE)

Measure the difference between predicted confidence and actual accuracy across confidence bins.

Support configurable bin counts.

### Reliability diagrams

Visualize:
- Confidence.
- Observed accuracy.
- Calibration gap.

### Additional metrics

Where appropriate, include:
- Negative log-likelihood.
- Brier score.
- Maximum Calibration Error.

Use correct definitions and document the metric interpretation.

## 10.3 Entropy-based uncertainty

Investigate predictive entropy.

For a class probability distribution p:

H(p) = -Σ p(c) log p(c)

Implement numerical stability and appropriate handling of zero probabilities.

Use entropy as an uncertainty indicator, not a guaranteed measure of correctness.

## 10.4 Ensemble-based uncertainty

Where practical, support an optional ensemble approach.

Measure disagreement across model predictions.

Keep ensemble evaluation configurable because it adds computational cost.

## 10.5 Uncertainty under distribution shift

Evaluate uncertainty under:
- Image noise.
- Blur.
- Low-light transformations.
- Reduced resolution.
- Other configured perturbations.

Investigate whether uncertainty increases when model inputs differ from clean training conditions.

## 10.6 Uncertainty warnings

Define configurable uncertainty thresholds.

Support:
- High-uncertainty prediction warnings.
- Out-of-distribution or unfamiliar-input warnings where a valid detector exists.
- Uncertainty reports.

Do not claim that an uncertainty threshold guarantees detection of unfamiliar data.

## 10.7 Calibration storage

Store:
- Calibration metrics.
- Prediction confidence summaries.
- Entropy statistics.
- Ensemble disagreement where applicable.
- Perturbation condition.
- Model identifier.
- Evaluation dataset identifier.

## 10.8 Calibration comparison

Compare:
- Clean validation performance.
- Perturbed validation performance.
- Calibration quality.
- Prediction uncertainty.

Where useful, compare uncalibrated predictions with a calibration method such as temperature scaling.

Fit calibration parameters using validation data only.

Do not fit calibration using the final test set.

## Deliverables

- Confidence recording.
- Entropy-based uncertainty.
- Calibration metrics.
- ECE.
- Reliability diagrams.
- Optional ensemble uncertainty.
- Shift evaluation.
- Uncertainty reporting.
- Tests.

---

# 11. PHASE 4.9 — ARCHITECTURE ZOO AND LINEAGE

## Objective

Implement an Architecture Zoo that serves as a searchable collection of architectures discovered by EVOLVE-NET.

It should make it possible to inspect, compare, retrieve, and export previously discovered architectures.

Architecture Zoo should integrate with Architecture Memory but have a clear role as the architecture discovery and exploration layer.

Architecture Memory is responsible for storing and retrieving knowledge.

Architecture Zoo is responsible for organizing, exploring, comparing, and presenting discovered architectures and their lineage.

## 11.1 Architecture Zoo records

Store:
- Architecture ID.
- Architecture genome.
- Model configuration.
- Dataset/task.
- Search algorithm.
- Experiment ID.
- Validation metrics.
- Resource metrics.
- Robustness metrics.
- Calibration metrics.
- Surrogate predictions where applicable.
- Parent architecture IDs.
- Child architecture IDs.
- Creation metadata.

## 11.2 Architecture lineage

Preserve parent-child relationships.

Record:
- Parent architecture.
- Child architecture.
- Mutation operation.
- Crossover operation.
- Changed genome parameters.
- Search algorithm.
- Generation or iteration.
- Experiment origin.

Support lineage traversal.

Allow the user or researcher to inspect how an architecture evolved.

## 11.3 Architecture history

Display:
- Architecture generation history.
- Mutation history.
- Crossover history.
- Search strategy used.
- Evaluation history.
- Performance changes across descendants.

## 11.4 Architecture comparison

Support comparison of selected architectures across:

- Validation accuracy.
- Validation loss.
- Parameter count.
- Model size.
- FLOPs/MACs.
- Latency.
- Memory.
- Robustness.
- Calibration.

Clearly distinguish measured metrics from predicted metrics.

## 11.5 Filtering and retrieval

Support filtering by:
- Dataset.
- Task.
- Search algorithm.
- Performance.
- Parameter count.
- Model size.
- Latency.
- Memory.
- Robustness.
- Architecture family.
- Experiment.
- Search-space configuration.

## 11.6 Export

Allow selected architectures to be exported.

Support:
- Genome JSON.
- Architecture configuration.
- Model checkpoint where available.
- Training configuration.
- Evaluation metadata.

Use the existing model export infrastructure if present.

Ensure exported architecture files can be validated and reconstructed.

## Deliverables

- Architecture Zoo.
- Architecture lineage storage.
- Parent-child visualization data.
- Architecture comparison.
- Search and filtering.
- Architecture export.
- Tests.

---

# 12. PHASE 4 INTEGRATION

The Phase 4 components must work together.

Implement the following integrated workflow:

1. User creates a new architecture-search experiment.
2. Architecture Memory retrieves relevant historical architectures.
3. Compatibility checks determine which historical architectures can be reused.
4. Knowledge Reuse initializes part of the candidate population.
5. New candidates are generated by the selected search strategy.
6. Surrogate models estimate candidate performance and resource requirements.
7. Surrogate reliability determines which candidates need direct evaluation.
8. Selected candidates are trained and evaluated by the real evaluation engine.
9. Actual results update Architecture Memory and surrogate training data.
10. Architecture Clustering groups discovered architectures.
11. Architecture Adversary creates challenging scenarios for testing search behavior.
12. Robustness Evaluation measures performance under configured image perturbations.
13. Uncertainty and Calibration evaluate prediction reliability.
14. Architecture Zoo stores and organizes discovered architectures and lineage.
15. Experiment records preserve the entire workflow.

Maintain compatibility with Phase 3 adaptive strategy selection and Search Doctor.

Do not let surrogate predictions overwrite actual evaluation results.

Preserve the distinction between:
- Actual measurements.
- Estimated measurements.
- Predicted measurements.
- Derived metrics.

---

# 13. PHASE 4 EXPERIMENTAL EVALUATION

Phase 4 must be evaluated experimentally.

Do not consider a component complete merely because its implementation works on a small synthetic example.

## 13.1 Architecture Memory evaluation

Compare:
- Search from scratch.
- Memory-assisted search.

Use:
- Equal evaluation budgets.
- Multiple seeds.
- Related tasks or search spaces.
- Compatible architecture constraints.

Measure:
- Best validation performance.
- Evaluations needed to reach a target.
- Total evaluation time.
- Architecture diversity.
- Transfer success and failure rate.

## 13.2 Surrogate evaluation

Compare:
- Full evaluation.
- Surrogate-assisted candidate ranking.

Measure:
- Prediction MAE.
- Prediction RMSE.
- R-squared where meaningful.
- Actual candidate evaluations saved.
- Search time saved.
- Final architecture quality.
- Missed high-quality candidates.
- Surrogate uncertainty.

## 13.3 Clustering evaluation

Measure:
- Cluster quality.
- Cluster stability where practical.
- Architecture family interpretability.
- Search diversity.
- Retrieval usefulness.

Compare search behavior with and without cluster-aware mechanisms where applicable.

## 13.4 Architecture Adversary evaluation

Test:
- Large search spaces.
- Irregular search spaces.
- Conflicting objectives.
- Limited budgets.
- Difficult constraints.

Measure:
- Controller decisions.
- Search failures.
- Search stagnation.
- Search efficiency.
- Generalization limitations.

## 13.5 Robustness evaluation

Compare:
- Accuracy-only search.
- Robustness-aware search.

Measure:
- Clean accuracy.
- Perturbed accuracy.
- Worst-case performance.
- Average performance degradation.
- Resource tradeoffs.

## 13.6 Uncertainty and calibration evaluation

Measure:
- ECE.
- Brier score.
- Negative log-likelihood.
- Reliability diagrams.
- Predictive entropy.
- Uncertainty under input perturbations.

## 13.7 Architecture Zoo evaluation

Verify:
- Architecture retrieval.
- Deduplication.
- Lineage correctness.
- Architecture reconstruction.
- Metric consistency.
- Export and reloading.

---

# 14. TESTING REQUIREMENTS

Implement tests throughout Phase 4.

## Architecture Memory

Test:
- Record creation.
- Genome serialization.
- Architecture fingerprinting.
- Deduplication.
- Retrieval.
- Filtering.
- Ranking.
- Compatibility.
- Failed candidate storage.

## Knowledge Reuse

Test:
- Historical population initialization.
- Mixed historical/random initialization.
- Invalid transfer rejection.
- Cross-search-space compatibility.
- Lineage preservation.
- Transfer provenance.

## Surrogate Models

Test:
- Feature extraction.
- Model training.
- Model persistence.
- Inference.
- Multiple target prediction.
- Missing-value handling.
- Candidate ranking.
- Direct evaluation selection.
- Periodic update.

## Surrogate Reliability

Test:
- Held-out architecture prediction.
- Prediction-error calculation.
- Uncertainty estimation.
- Reliability-aware selection.
- Re-evaluation of promising candidates.
- Prediction-error storage.

## Clustering

Test:
- Feature preparation.
- Normalization.
- K-Means.
- Cluster assignment.
- Cluster summaries.
- Visualization data.
- Reproducibility.

## Architecture Adversary

Test:
- Scenario generation.
- Search-space validity.
- Constraint validity.
- Reproducibility.
- Scenario execution.
- Failure recording.

## Robustness

Test:
- Each image transformation.
- Transformation severity.
- Reproducibility.
- Clean-versus-perturbed evaluation.
- Robustness metric calculation.
- Objective integration.

## Uncertainty and Calibration

Test:
- Confidence recording.
- Entropy.
- ECE.
- Reliability diagrams.
- Calibration.
- Shift evaluation.
- Missing predictions.
- Numerical stability.

## Architecture Zoo

Test:
- Architecture storage.
- Lineage.
- Parent-child relationships.
- Mutation history.
- Crossover history.
- Filtering.
- Comparison.
- Export.
- Reconstruction.

## Integration tests

Test complete workflows:

A. Architecture Memory → retrieval → compatibility → population initialization → search.

B. Candidate generation → surrogate prediction → reliability assessment → real evaluation → surrogate update.

C. Architecture generation → clustering → architecture-family retrieval.

D. Architecture Adversary → challenging search scenario → Phase 3 adaptive search → result analysis.

E. Model evaluation → robustness testing → uncertainty measurement → Architecture Zoo storage.

F. Historical experiment → Architecture Memory → new experiment → lineage preservation.

## End-to-end test

Demonstrate one reproducible experiment that uses:

- Historical architecture retrieval.
- Knowledge-assisted initialization.
- Surrogate-assisted candidate ranking.
- Real candidate evaluation.
- Robustness evaluation.
- Uncertainty and calibration.
- Architecture storage and lineage.

Clearly identify any component not included in the end-to-end experiment.

---

# 15. PERFORMANCE AND RESOURCE MANAGEMENT

Phase 4 introduces additional computational work.

Implement resource-aware execution.

Requirements:

- Avoid retaining unnecessary candidate models in memory.
- Release GPU resources after candidate evaluations.
- Cache reusable architecture features where appropriate.
- Avoid repeatedly calculating deterministic structural features.
- Support CPU and CUDA.
- Handle out-of-memory errors.
- Make ensemble uncertainty optional.
- Make robustness transformation counts configurable.
- Make surrogate update frequency configurable.
- Avoid loading the entire architecture history into memory unnecessarily.
- Support experiment interruption and resumption.
- Preserve experiment budgets.
- Record actual resource consumption.

Do not optimize away required evaluations without recording the resulting evaluation policy.

---

# 16. STORAGE AND REPRODUCIBILITY

Use the existing storage architecture.

Every Phase 4 record must preserve:

- Experiment ID.
- Architecture ID.
- Genome.
- Dataset and task.
- Search-space configuration.
- Training configuration.
- Search algorithm.
- Random seed.
- Architecture lineage.
- Actual evaluation metrics.
- Surrogate predictions.
- Prediction errors.
- Uncertainty metrics.
- Robustness metrics.
- Calibration metrics.
- Cluster assignment.
- Historical retrieval provenance.
- Transfer information.
- Checkpoint references.

Version data schemas.

Maintain backward compatibility with earlier experiment records.

Ensure all benchmark results can be reproduced from saved configurations.

---

# 17. DOCUMENTATION

Update the README and relevant technical documentation.

Document:

1. Architecture Memory design.
2. Architecture record schema.
3. Retrieval and ranking.
4. Knowledge reuse.
5. Cross-dataset architecture transfer.
6. Surrogate model architecture.
7. Surrogate training data.
8. Prediction metrics.
9. Reliability and uncertainty.
10. Candidate selection policy.
11. Architecture clustering.
12. Architecture Adversary.
13. Robustness transformations.
14. Robustness metrics.
15. Uncertainty and calibration.
16. Architecture Zoo.
17. Lineage and export.
18. Experiment configurations.
19. Reproduction commands.
20. Known limitations.

Update PHASEWISE_SPLIT.md.

Only mark requirements complete after actual implementation and verification.

---

# 18. STRICT PHASE BOUNDARIES

Phase 4 includes:

- Architecture Memory.
- Knowledge Reuse and Transfer.
- Surrogate Model.
- Surrogate Reliability.
- Architecture Clustering.
- Architecture Adversary.
- Robustness Evaluation.
- Uncertainty and Calibration.
- Architecture Zoo and Lineage.

Phase 4 must reuse Phase 3's:
- Meta-Search Controller.
- Dynamic Strategy Switching.
- Search Doctor.
- Search monitoring.
- Experiment records.

Do not rebuild those components.

Do not expand into the following Phase 5 responsibilities:

- Full disaster-image application deployment.
- Production research dashboard.
- Complete user-facing experiment management platform.
- Full backend/frontend integration.
- Production deployment infrastructure.
- Final public demonstration platform.

Keep Phase 4 focused on search intelligence, knowledge reuse, surrogate prediction, robustness, and architecture analysis.

---

# 19. PHASE 4 COMPLETION CRITERIA

Phase 4 is complete only when the following requirements are implemented and demonstrated:

### Architecture Memory
[ ] Architecture Memory stores genomes and evaluation information.

[ ] Architecture lineage is preserved.

[ ] Historical architectures can be retrieved.

[ ] Retrieval supports task and search-space similarity.

[ ] Retrieval supports performance and resource constraints.

[ ] Architecture deduplication works.

### Knowledge Reuse
[ ] Historical architectures can initialize new populations.

[ ] Compatibility checks prevent invalid transfer.

[ ] Cross-dataset transfer is evaluated.

[ ] Memory-assisted search is compared against search from scratch.

[ ] Evaluation savings and performance effects are measured.

[ ] Knowledge provenance is recorded.

### Surrogate Intelligence
[ ] Surrogate features are extracted.

[ ] Validation performance can be predicted.

[ ] Latency can be predicted.

[ ] Memory can be predicted.

[ ] Candidate ranking uses predicted metrics.

[ ] Promising candidates receive direct evaluation.

[ ] Surrogate models are periodically updated.

### Surrogate Reliability
[ ] Prediction errors are measured on held-out architectures.

[ ] Reliability is evaluated across search-space regions.

[ ] Uncertainty is recorded where supported.

[ ] Unreliable predictions trigger appropriate direct evaluation.

[ ] Surrogate-assisted search is compared against full evaluation.

### Architecture Clustering
[ ] Architecture feature vectors are generated.

[ ] K-Means clustering works.

[ ] Cluster counts are evaluated using validation methods.

[ ] Architecture clusters are visualized.

[ ] High-performing and resource-heavy families can be identified.

[ ] Cluster information supports retrieval or diversity analysis.

### Architecture Adversary
[ ] Challenging search scenarios can be generated.

[ ] Scenarios remain valid and executable.

[ ] Controller generalization is evaluated.

[ ] Failure modes and limitations are recorded.

### Robustness
[ ] Blur and noise are evaluated.

[ ] Low-light conditions are evaluated.

[ ] Haze or smoke are evaluated where relevant.

[ ] Contrast and brightness changes are evaluated.

[ ] Reduced resolution is evaluated.

[ ] Clean and perturbed performance are recorded.

[ ] Robustness is available as an optional objective.

[ ] Robustness-aware search is compared against accuracy-only search.

### Uncertainty and Calibration
[ ] Prediction confidence is recorded.

[ ] ECE is implemented.

[ ] Reliability diagrams are generated.

[ ] Entropy-based uncertainty is implemented.

[ ] Ensemble-based uncertainty is evaluated where practical.

[ ] Calibration is evaluated on validation data.

[ ] Uncertainty under unfamiliar or shifted inputs is examined.

### Architecture Zoo
[ ] Architecture Zoo stores discovered architectures.

[ ] Genome and model configurations are preserved.

[ ] Parent-child lineage is preserved.

[ ] Mutation and crossover history are recorded.

[ ] Architectures can be filtered and compared.

[ ] Selected architectures can be exported and reconstructed.

### Final integration
[ ] Phase 4 components work with the existing search engine.

[ ] Phase 3 functionality remains intact.

[ ] Actual experimental comparisons are completed.

[ ] Unit tests pass.

[ ] Integration tests pass.

[ ] End-to-end demonstration works.

[ ] Documentation is updated accurately.

---

# 20. FINAL IMPLEMENTATION REPORT

At the end of Phase 4, produce a detailed report.

## A. Repository changes
- Files created.
- Files modified.
- Files removed and reasons.

## B. Architecture Memory
- Data model.
- Storage implementation.
- Retrieval methods.
- Deduplication.
- Retrieval examples.

## C. Knowledge Reuse
- Transfer mechanisms.
- Compatibility checks.
- Cross-dataset experiments.
- Scratch-versus-transfer results.

## D. Surrogate Model
- Features.
- Training dataset size.
- Models evaluated.
- Prediction metrics.
- Model selected.
- Model persistence.

## E. Surrogate Reliability
- Held-out evaluation.
- Prediction error.
- Uncertainty.
- Reliability policy.
- Evaluation savings.
- Architecture quality tradeoffs.

## F. Architecture Clustering
- Features.
- Clustering method.
- Selected cluster counts.
- Cluster analysis.
- Visualizations.

## G. Architecture Adversary
- Scenario types.
- Generated scenarios.
- Controller results.
- Failure analysis.

## H. Robustness
- Perturbations.
- Clean and perturbed results.
- Robustness metric.
- Accuracy-only versus robustness-aware comparison.

## I. Uncertainty and Calibration
- ECE.
- Brier score.
- Negative log-likelihood.
- Reliability diagrams.
- Entropy results.
- Distribution-shift results.

## J. Architecture Zoo
- Storage.
- Lineage.
- Comparison.
- Filtering.
- Export and reconstruction.

## K. Testing
- Unit tests.
- Integration tests.
- End-to-end tests.
- Actual test results.
- Incomplete tests.

## L. Research findings
Explain:
- Whether architecture reuse improves search efficiency.
- Whether surrogate models reduce evaluation cost.
- Whether surrogate predictions are sufficiently reliable.
- Whether clustering reveals meaningful architecture families.
- How adaptive search performs on adversarial scenarios.
- Whether robustness-aware optimization improves perturbed-input performance.
- Whether calibration improves prediction reliability.

Include negative results and limitations.

## M. Reproduction instructions
Provide exact commands and configurations for all major Phase 4 experiments.

---

# FINAL INSTRUCTION

The objective is not simply to add a collection of machine-learning models and utilities to EVOLVE-NET.

The objective is to create a search framework that can:

1. Remember useful architectures from previous experiments.
2. Reuse historical knowledge when starting new searches.
3. Predict candidate performance before expensive evaluation.
4. Understand when those predictions are unreliable.
5. Discover meaningful architecture families.
6. Generate challenging scenarios to test its own search capabilities.
7. Find architectures that remain effective under input perturbations.
8. Estimate how reliable model predictions are.
9. Preserve and explore the lineage of discovered architectures.

Prioritize experimental validity, modularity, reproducibility, and measurable improvements.

Do not fabricate results.

Do not treat predicted values as actual measurements.

Do not claim knowledge transfer, efficiency improvements, robustness, or calibration benefits without experimental evidence.

Keep Phase 4 aligned with the original EVOLVE-NET roadmap.

Use the project name **EVOLVE-NET** consistently throughout the implementation.