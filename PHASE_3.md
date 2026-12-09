# EVOLVE-NET — PHASE 3: ADAPTIVE META-SEARCH AND DYNAMIC STRATEGY SWITCHING

## 1. PROJECT CONTEXT

You are working on EVOLVE-NET, a multi-strategy Neural Architecture Search (NAS) framework built using Python and PyTorch.

The project is being developed in multiple implementation phases.

### Phase 1 — Architecture Search Foundation
Established:
- Architecture genome representation.
- Architecture generation.
- Mutation and crossover.
- PyTorch model construction.
- Model training and evaluation.
- Genetic Algorithm.
- Dataset loading and experiment execution.
- Checkpointing and experiment storage.

### Phase 2 — Multi-Strategy Search and Hardware-Aware Optimization

Introduced:
- Common search algorithm interface.
- Random Search.
- Genetic Algorithm.
- Hill Climbing.
- Simulated Annealing.
- NSGA-II multi-objective optimization.
- Pareto-front generation.
- Multi-objective fitness evaluation.
- Hardware-aware evaluation.
- Controlled algorithm benchmarking.

### Phase 3 — Adaptive Meta-Search and Dynamic Strategy Switching

The objective of this phase is to develop the central adaptive intelligence component of EVOLVE-NET.

EVOLVE-NET should no longer depend entirely on the user manually choosing a search algorithm.

Instead, it should analyze the characteristics of a search problem, learn from historical search experiments, select an appropriate strategy, monitor its progress, and dynamically switch strategies when appropriate.

It must also include an independent diagnostic component called Search Doctor.

**The central objective is to make EVOLVE-NET capable of learning which architecture-search strategy is appropriate for a given search problem and adapting that strategy during execution.**

---

# 2. MANDATORY DEVELOPMENT INSTRUCTIONS

Before modifying anything, thoroughly inspect the existing repository.

Understand:
- Current directory structure.
- Existing architecture genome implementation.
- Search algorithm interface.
- Random Search implementation.
- Genetic Algorithm implementation.
- Hill Climbing implementation.
- Simulated Annealing implementation.
- NSGA-II implementation.
- Search execution and experiment runner.
- Fitness and multi-objective evaluation.
- Dataset and search-space configuration.
- Experiment storage and logging.
- Existing benchmark infrastructure.
- Existing tests and documentation.

Do not assume that the modules have a particular filename or directory location. Identify the actual implementation.

### Strict development rules

1. Do not rebuild the project from scratch.
2. Do not replace working Phase 1 or Phase 2 implementations unnecessarily.
3. Reuse existing interfaces and abstractions.
4. Keep architecture genomes separate from executable PyTorch models.
5. Ensure every supported search algorithm continues using the common search interface.
6. Preserve backward compatibility wherever practical.
7. Do not introduce duplicate implementations of existing functionality.
8. Do not hardcode controller decisions and describe them as machine learning.
9. Do not use future experiment outcomes as features when making a current strategy-selection decision.
10. Do not introduce Phase 4 or Phase 5 functionality.
11. Implement one component at a time and test it before proceeding.
12. Record failed experiments rather than silently discarding them.
13. Keep all experiments reproducible.
14. Update documentation and phase checklists based on actual implementation status.
15. Do not claim a feature is complete unless it has been implemented and tested.

Before coding, provide a concise repository assessment describing:
- What already exists.
- What can be reused.
- What is missing.
- Which existing files need modification.
- Which new files are necessary.
- Any architectural problems that could affect Phase 3.

Then proceed with implementation.

---

# 3. PHASE 3.1 — SEARCH-SPACE FEATURE EXTRACTION

## Objective

Build a feature extraction component that converts the characteristics of an architecture search problem into a structured numerical representation.

The Meta-Search Controller must understand the problem before selecting a search strategy.

### 3.1.1 Extract architecture search-space characteristics

Implement extraction of:

- Number of available layer types.
- Minimum architecture depth.
- Maximum architecture depth.
- Minimum and maximum layer widths.
- Available activation functions.
- Available pooling operations.
- Available kernel sizes.
- Available dropout configurations.
- Available connection types.
- Skip-connection availability and constraints.
- Number of possible architecture configurations, where estimable.
- Parameter-count constraints.
- FLOPs or MACs constraints.
- Model-size constraints.
- Architecture validity constraints.

Do not claim an exact search-space size when it cannot be calculated reliably. Support an estimated size or a clearly marked unknown value.

### 3.1.2 Extract dataset characteristics

Extract:

- Dataset size.
- Number of training samples.
- Number of validation samples.
- Number of classes.
- Input dimensions.
- Number of input channels.
- Task type.
- Class distribution where available.
- Dataset complexity indicators where supported.

Support the existing dataset abstraction instead of hardcoding MNIST.

### 3.1.3 Extract objective characteristics

Extract:

- Number of optimization objectives.
- Objective types.
- Maximization and minimization directions.
- Constraint count.
- Constraint complexity.
- Whether optimization is single-objective or multi-objective.
- Whether Pareto optimization is active.

### 3.1.4 Extract hardware characteristics

Extract:

- CPU model.
- GPU model, if available.
- Available GPU memory.
- Available system memory, where supported.
- CUDA availability.
- PyTorch version.
- CUDA runtime version, where applicable.
- Target inference hardware.
- Hardware constraints configured for the experiment.

### 3.1.5 Feature representation

Create a consistent SearchSpaceFeatureVector.

The feature vector must have:
- Stable field names.
- Explicit data types.
- Defined units.
- Defined normalization rules.
- Missing-value handling.
- Feature schema versioning.

Categorical values must be encoded appropriately before entering machine-learning models.

Avoid including experiment identifiers or other arbitrary metadata as predictive features.

### 3.1.6 Storage

Save the extracted search-space feature vector alongside experiment metadata.

Ensure that the same search-space feature extractor can be reused by:
- Initial strategy selection.
- Meta-search training dataset construction.
- Benchmarking.
- Dynamic strategy selection.

### Deliverables

- Search-space feature extraction module.
- Feature schema.
- Serialization support.
- Unit tests.
- Example feature extraction report.

---

# 4. PHASE 3.2 — LIVE SEARCH-STATE MONITORING

## Objective

Create a monitoring component that continuously measures how a search algorithm is performing.

The controller must be able to make decisions based on the current state of the search rather than only the initial search-space characteristics.

### 4.1 Track current best fitness

Track:
- Current best candidate.
- Best objective values.
- Best scalar fitness where applicable.
- Best candidate's architecture genome.
- Best candidate's evaluation metrics.
- Best candidate's evaluation cost.

For multi-objective searches, track Pareto-front information rather than incorrectly reducing every result to a single best candidate.

### 4.2 Track average population fitness

Where a population exists, calculate:
- Average fitness.
- Median fitness.
- Fitness variance.
- Best and worst fitness.
- Population-level improvement.

For algorithms without a population, provide an appropriate algorithm-independent representation rather than fabricating population statistics.

### 4.3 Track improvement rate

Calculate improvement over configurable evaluation windows.

Track:
- Improvement during recent evaluations.
- Improvement over longer windows.
- Number of evaluations since the last improvement.
- Relative and absolute improvement.
- Convergence trends.

Support different objective types.

### 4.4 Track architecture diversity

Develop architecture-diversity measurements using the genome representation.

Consider:
- Structural differences.
- Layer-type differences.
- Depth differences.
- Width differences.
- Connection differences.
- Architectural distance between candidates.
- Duplicate architecture frequency.

Where applicable, calculate:
- Unique genome ratio.
- Average pairwise architecture distance.
- Population diversity.
- Diversity trend over time.

Ensure distance calculations are valid for the existing genome representation.

### 4.5 Track evolutionary and search outcomes

Record:
- Mutation attempts.
- Successful mutations.
- Invalid mutations.
- Crossover attempts.
- Successful crossover operations.
- Candidate improvements.
- Candidate rejections.
- Candidate evaluation failures.
- Candidate evaluation duration.
- Total evaluation cost.

### 4.6 Track algorithm-specific state

Collect relevant state from each supported search strategy.

Examples:

Genetic Algorithm:
- Population fitness.
- Mutation rate.
- Crossover rate.
- Generation count.
- Population diversity.

Random Search:
- Number of evaluated candidates.
- Best-so-far improvement.
- Sampling diversity.

Hill Climbing:
- Neighbor acceptance rate.
- Improvement frequency.
- Restart count.
- Consecutive unsuccessful steps.

Simulated Annealing:
- Current temperature.
- Accepted worse candidates.
- Accepted better candidates.
- Rejected candidates.
- Cooling progress.

NSGA-II:
- Pareto-front size.
- Objective distribution.
- Crowding distance statistics.
- Hypervolume where supported and properly configured.

### 4.7 Common SearchStateFeatureVector

Create a common feature representation that works across all search algorithms.

It should include:
- Evaluation count.
- Remaining evaluation budget.
- Budget utilization.
- Best-so-far performance.
- Recent improvement rate.
- Architecture diversity.
- Evaluation failure rate.
- Average evaluation cost.
- Search stagnation indicators.
- Relevant algorithm-specific state.

Algorithm-specific features must be represented consistently, with explicit missing-value handling.

### 4.8 Monitoring snapshots

Periodically store feature snapshots during search.

Each snapshot should contain:
- Experiment ID.
- Search-space feature reference.
- Current algorithm.
- Evaluation count.
- Search-state features.
- Current best candidate reference.
- Timestamp or elapsed time.
- Remaining budget.
- Relevant objective values.

These snapshots will later become training examples for the Meta-Search Controller.

### Deliverables

- Live search-state monitor.
- Common search-state schema.
- Algorithm-specific adapters.
- Snapshot storage.
- Monitoring tests.

---

# 5. PHASE 3.3 — META-SEARCH TRAINING DATASET

## Objective

Create a dataset that teaches the Meta-Search Controller which search strategies perform well under different search conditions.

This dataset must be generated from actual architecture-search experiments.

Do not create an artificial dataset containing manually invented labels and use it as proof of learned strategy selection.

### 5.1 Controlled experiment generation

Design controlled experiments across different search problems.

Use available combinations of:
- Search spaces.
- Dataset characteristics.
- Architecture complexity.
- Optimization objectives.
- Hardware constraints.
- Search budgets.
- Random seeds.

Run multiple search algorithms on the same search problems under comparable evaluation budgets.

Include the supported algorithms:
- Random Search.
- Genetic Algorithm.
- Hill Climbing.
- Simulated Annealing.
- NSGA-II where multi-objective optimization applies.

Only include algorithms that are valid for the particular experiment.

### 5.2 Collect experiment outcomes

Record:
- Final best validation performance.
- Best performance at intermediate evaluation checkpoints.
- Convergence speed.
- Number of evaluations.
- Total search duration.
- Evaluation cost.
- Architecture diversity.
- Objective values.
- Pareto-front quality where applicable.
- Failure rate.
- Resource consumption.

### 5.3 Define strategy-selection targets

Design a defensible target label or reward.

The target should identify which strategy performed best for a particular search problem and decision context.

Consider:
- Final objective quality.
- Improvement per evaluation.
- Improvement per unit of time.
- Resource consumption.
- Evaluation budget.
- Robustness across random seeds.

For multi-objective searches, use an appropriate Pareto-quality measure or a clearly defined scalarized comparison.

Do not compare incomparable objectives without an explicit normalization or evaluation protocol.

If multiple strategies perform similarly, support ties or near-optimal strategy labels rather than introducing arbitrary winner labels.

### 5.4 Avoid data leakage

This is mandatory.

- Never use future search outcomes as input features for a current decision.
- Separate training and evaluation by search problem or configuration.
- Avoid placing snapshots from the same underlying search problem into both training and held-out evaluation sets.
- Preserve random-seed information.
- Record how training, validation, and test partitions were created.
- Prevent target information from leaking into feature columns.

### 5.5 Meta-search dataset storage

Store:
- Search-space features.
- Live search-state features.
- Algorithm performance history.
- Target strategy or reward.
- Evaluation cost.
- Convergence information.
- Experiment configuration.
- Random seed.
- Dataset and task metadata.
- Hardware metadata.
- Dataset-generation version.

Support reproducible dataset generation.

### Deliverables

- Meta-search dataset builder.
- Experiment collection pipeline.
- Target-generation logic.
- Dataset validation.
- Train/validation/test splitting.
- Dataset documentation.
- Leakage tests.

---

# 6. PHASE 3.4 — META-SEARCH CONTROLLER

## Objective

Build and train a machine-learning model that predicts which architecture-search strategy is most suitable for a given search problem.

This is the main intelligence component of Phase 3.

The controller must learn from actual experimental data.

It must not rely exclusively on manually designed rules.

### 6.1 Controller input

The controller must accept:

Search-space features:
- Search-space size.
- Architecture depth and width limits.
- Available layer types.
- Connection constraints.
- Objective count.
- Constraint complexity.
- Dataset characteristics.
- Hardware characteristics.

Live search-state features:
- Current best performance.
- Average population fitness where available.
- Improvement rate.
- Architecture diversity.
- Evaluation failure rate.
- Evaluation cost.
- Budget utilization.
- Stagnation indicators.
- Algorithm-specific state.

### 6.2 Available strategies

Support strategy selection among:

1. Random Search.
2. Genetic Algorithm.
3. Hill Climbing.
4. Simulated Annealing.
5. NSGA-II, when the experiment is multi-objective and compatible.

The controller must never select an unsupported algorithm for a particular experiment.

### 6.3 Baseline selector

Implement a simple baseline selector for comparison.

It can use manually defined heuristics or a simple fixed selection policy.

Keep this baseline separate from the learned controller.

The baseline is necessary to establish whether the learned controller actually improves strategy selection.

### 6.4 Train candidate machine-learning models

Use scikit-learn initially.

Evaluate:

- Decision Tree.
- Random Forest.
- K-Nearest Neighbors.
- Logistic Regression where suitable.
- Gradient Boosting models.

Do not assume all models will perform equally well.

Use appropriate preprocessing:
- Numerical feature scaling where necessary.
- Categorical encoding.
- Missing-value handling.
- Feature consistency.
- Reproducible model training.

Use validation results to select the final controller model.

### 6.5 Controller evaluation

Evaluate:
- Strategy-selection accuracy.
- Macro F1 score.
- Per-strategy precision and recall.
- Confusion matrix.
- Performance against the baseline selector.
- Performance against fixed-strategy selection.
- Regret relative to the best strategy observed for each held-out problem, where meaningful.

Because strategy performance can vary across random seeds, do not rely on classification accuracy alone.

### 6.6 Controller model persistence

Implement:
- Model serialization.
- Model loading.
- Model versioning.
- Feature-schema compatibility checks.
- Controller metadata.
- Training dataset reference.
- Validation metrics.
- Training configuration.

Use safe and controlled loading practices for serialized models.

### 6.7 Controller inference

Implement an inference interface that:
1. Receives a SearchSpaceFeatureVector.
2. Receives a SearchStateFeatureVector when available.
3. Validates the feature schema.
4. Checks available strategies.
5. Predicts a strategy.
6. Returns the selected strategy.
7. Returns confidence or uncertainty where supported.
8. Returns the decision metadata.

The inference result should include:
- Selected strategy.
- Prediction scores or probabilities where supported.
- Confidence or uncertainty.
- Feature schema version.
- Controller version.
- Decision context.

Do not present model confidence as a guarantee of correctness.

### Deliverables

- Meta-Search Controller.
- Model training pipeline.
- Baseline selector.
- Model comparison report.
- Model persistence.
- Inference interface.
- Unit and integration tests.

---

# 7. PHASE 3.5 — INITIAL STRATEGY SELECTION

## Objective

Enable EVOLVE-NET to choose an appropriate search algorithm before an architecture-search experiment begins.

### Requirements

1. Extract the search-space feature vector.
2. Extract dataset characteristics.
3. Extract objective and constraint characteristics.
4. Extract hardware characteristics.
5. Load the trained Meta-Search Controller.
6. Check which algorithms are available and compatible.
7. Generate the initial strategy recommendation.
8. Allow the user to accept the controller's recommendation.
9. Support manual strategy selection for baseline experiments.
10. Record the controller's decision.

### Decision metadata

For every initial selection, store:
- Recommended strategy.
- Available strategies.
- Controller version.
- Controller confidence or prediction scores.
- Relevant decision features.
- Search-space identifier.
- Experiment configuration.
- Selection timestamp.
- Whether the user overrode the recommendation.

### Failure handling

If:
- The controller model is missing.
- The model cannot be loaded.
- The feature schema is incompatible.
- Inference fails.
- No supported strategy is available.

Then use a clearly documented fallback strategy or request manual selection.

Do not silently pretend that the controller made a successful learned prediction.

### Deliverables

- Initial strategy-selection service.
- Manual override support.
- Fallback behavior.
- Decision logging.
- Tests.

---

# 8. PHASE 3.6 — DYNAMIC STRATEGY SWITCHING

## Objective

Allow EVOLVE-NET to reconsider and change its active search algorithm while an experiment is running.

This is one of the most important features of Phase 3.

The framework should be able to recognize when the current strategy is no longer producing useful progress and select a more suitable alternative.

### 8.1 Switching decision checkpoints

Define when the controller is permitted to reconsider the current strategy.

Support:
- Configurable evaluation intervals.
- Minimum evaluations before the first switching decision.
- Minimum number of evaluations between switching decisions.
- Maximum number of strategy switches.
- Remaining-budget checks.

Do not evaluate strategy switching after every candidate. This would introduce excessive overhead and unstable behavior.

### 8.2 Switching inputs

Use:
- Current best fitness.
- Improvement rate.
- Architecture diversity.
- Stagnation duration.
- Evaluation failure rate.
- Average evaluation cost.
- Remaining budget.
- Current strategy.
- Previous strategy transitions.
- Algorithm-specific search state.

Use the live search-state feature vector rather than hardcoded stagnation rules as the sole decision mechanism.

### 8.3 Preserve search progress

Switching algorithms must not destroy useful search information.

Preserve:
- Best candidates.
- Best candidate genomes.
- Architecture evaluation history.
- Experiment history.
- Fitness/objective values.
- Candidate evaluation records.
- Search-state snapshots.
- Total evaluation budget consumed.

### 8.4 Transfer compatible population information

Implement a strategy-transition adapter.

When switching from one algorithm to another:
- Determine whether the source population is compatible with the destination algorithm.
- Transfer valid architecture genomes where possible.
- Preserve candidate fitness and objective values when evaluation configurations match.
- Validate transferred genomes.
- Remove duplicates where appropriate.
- Reinitialize missing population information where required.

Examples:

Genetic Algorithm → Hill Climbing:
- Transfer the best genome.
- Use it as the starting candidate.

Hill Climbing → Genetic Algorithm:
- Use the current best candidate to initialize or seed the population.

Random Search → Genetic Algorithm:
- Reuse selected evaluated candidates where compatible.

Simulated Annealing → Genetic Algorithm:
- Transfer the best candidate and compatible historical candidates.

NSGA-II → another multi-objective-compatible strategy:
- Preserve useful non-dominated candidates and their objective values.

When population formats differ, use explicit adapters rather than assuming all algorithms have identical internal state.

### 8.5 Switching stability

Prevent excessive switching.

Implement:
- Minimum evaluations between switches.
- Maximum switch count.
- Minimum expected benefit or decision threshold.
- Cooldown period.
- No-switch option.
- Fallback when controller uncertainty is high.

Do not switch merely because another algorithm has a different name.

The controller should switch only when the predicted benefit and remaining budget justify it.

### 8.6 Strategy transition records

Record every transition.

Each record must contain:
- Previous strategy.
- New strategy.
- Evaluation count.
- Current best performance.
- Improvement rate.
- Diversity.
- Remaining budget.
- Controller prediction.
- Confidence or uncertainty.
- Reason for switching.
- Transferred candidate information.
- Transition success or failure.

### 8.7 Compare dynamic switching against fixed strategies

Implement experiments comparing:
- Fixed Random Search.
- Fixed Genetic Algorithm.
- Fixed Hill Climbing.
- Fixed Simulated Annealing.
- Fixed NSGA-II where applicable.
- Learned initial strategy selection without switching.
- Dynamic strategy switching.

Keep search budgets equivalent.

### Deliverables

- Dynamic strategy-switching engine.
- Transition adapter.
- Candidate-preservation mechanism.
- Switching policy.
- Transition history.
- Tests covering successful and failed transitions.

---

# 9. PHASE 3.7 — SEARCH DOCTOR

## Objective

Implement an independent diagnostic and intervention component called Search Doctor.

Search Doctor monitors the health of an architecture-search experiment.

It diagnoses inefficient or unhealthy search behavior and recommends appropriate interventions.

IMPORTANT DISTINCTION:

The Meta-Search Controller selects the search algorithm.

Search Doctor diagnoses the search process and recommends or triggers controlled interventions.

These responsibilities must remain separate.

### 9.1 Search Doctor monitoring

Monitor:
- Search stagnation.
- Low architecture diversity.
- Repeated invalid candidate generation.
- High candidate evaluation failure rates.
- Inefficient search behavior.
- Excessive evaluation cost.
- Poor improvement relative to consumed budget.
- Unstable search behavior.

### 9.2 Detect stagnation

Detect when the current search has stopped making meaningful progress.

Consider:
- Number of evaluations without improvement.
- Improvement over recent windows.
- Improvement relative to earlier windows.
- Current remaining budget.

Make thresholds configurable.

Support different definitions of progress for single-objective and multi-objective optimization.

### 9.3 Detect low diversity

Use architecture-genome diversity measurements.

Detect:
- Repeated candidate structures.
- Low unique-genome ratio.
- Declining pairwise distance.
- Population collapse.
- Repeated generation of near-identical architectures.

### 9.4 Detect invalid candidate generation

Track:
- Invalid genome count.
- Invalid candidate ratio.
- Repeated structural validation failures.
- Mutation failures.
- Crossover failures.

### 9.5 Detect evaluation instability

Monitor:
- Candidate evaluation failures.
- Training crashes.
- Memory-related failures.
- Timeouts.
- Excessive evaluation duration.
- Repeated resource-limit violations.

### 9.6 Diagnostic summaries

Generate structured diagnostic reports.

Each report should include:
- Experiment identifier.
- Current algorithm.
- Detected issue.
- Severity.
- Evidence and supporting metrics.
- Diagnostic explanation.
- Recommended intervention.
- Expected benefit.
- Potential risk.

Do not report a problem without supporting measurements.

### 9.7 Recommended interventions

Support recommendations for:

1. Mutation-rate adjustments.
2. Diversity injection.
3. Strategy switching.
4. Partial restart when justified.
5. Stronger architecture constraints.
6. Evaluation configuration review.

Surrogate evaluation belongs to Phase 4 and must not be implemented as part of Phase 3.

### 9.8 Controlled interventions

Implement safe and configurable intervention mechanisms.

Examples:

Low diversity:
- Recommend or trigger controlled diversity injection.

Stagnation:
- Recommend strategy switching.
- Recommend a partial restart where justified.

Repeated invalid candidates:
- Recommend mutation or constraint adjustments.

High failure rate:
- Recommend investigation of the evaluator or architecture constraints.
- Avoid blindly increasing the search population.

Excessive evaluation cost:
- Recommend an appropriate search strategy or reduced search budget.

### 9.9 Intervention safety

Search Doctor must:
- Avoid destructive interventions.
- Preserve the best candidates.
- Preserve evaluation history.
- Respect user-configured limits.
- Log every intervention.
- Record intervention outcomes.
- Support configurable automatic and recommendation-only modes.

Automatic interventions should be explicitly configurable.

### 9.10 Search Doctor versus Meta-Search Controller

Maintain a strict separation:

Meta-Search Controller:
- Learns which search algorithm to use.
- Selects initial strategies.
- Reconsiders strategy selection.
- Performs dynamic strategy switching.

Search Doctor:
- Monitors search health.
- Detects stagnation and low diversity.
- Diagnoses invalid candidate generation.
- Detects evaluation failures.
- Recommends interventions.
- Executes permitted controlled interventions.

Search Doctor must not become a second strategy-selection model.

### Deliverables

- Search Doctor module.
- Diagnostic engine.
- Intervention engine.
- Configurable intervention policy.
- Diagnostic history.
- Intervention history.
- Tests.

---

# 10. PHASE 3.8 — ADAPTIVE SEARCH EVALUATION AND BENCHMARKING

## Objective

Demonstrate whether adaptive strategy selection and dynamic switching actually improve architecture search.

Do not assume that adaptive search is automatically better.

It must be experimentally evaluated against strong baselines.

### 10.1 Benchmark strategies

Compare:

A. Fixed Random Search.

B. Fixed Genetic Algorithm.

C. Fixed Hill Climbing.

D. Fixed Simulated Annealing.

E. Fixed NSGA-II where applicable.

F. Manually defined strategy-selection baseline.

G. Learned initial Meta-Search Controller without dynamic switching.

H. Learned Meta-Search Controller with dynamic switching.

### 10.2 Equal evaluation budgets

All comparable methods must receive equivalent evaluation budgets.

Account for:
- Number of candidate evaluations.
- Training epochs or equivalent candidate-training budgets.
- Hardware evaluation cost.
- Search overhead.
- Time spent on controller inference and switching.

Report both candidate-evaluation budgets and actual elapsed time.

### 10.3 Multiple random seeds

Use multiple random seeds for every benchmark.

Report:
- Mean.
- Standard deviation.
- Median where useful.
- Best and worst results.

### 10.4 Performance measurements

Compare:
- Best validation performance.
- Convergence speed.
- Evaluation cost.
- Total search duration.
- Architecture diversity.
- Evaluation failure rate.
- Pareto-front quality where applicable.

### 10.5 Held-out search problems

This is mandatory.

Train the Meta-Search Controller on a set of search problems.

Evaluate it on search spaces or configurations that were not used during controller training.

Ensure that held-out problems do not leak into training through intermediate search snapshots.

This is necessary to evaluate generalization.

### 10.6 Separate initial selection and dynamic switching

Evaluate two separate questions:

1. Does the learned controller choose a good initial search strategy?
2. Does dynamic switching improve an ongoing search?

Do not combine these results into one number.

### 10.7 Record negative results

If dynamic switching performs worse than a fixed strategy, report it.

If the controller fails to generalize, report it.

If Search Doctor interventions do not improve search, report it.

Do not manipulate benchmarks to make adaptive search appear successful.

### 10.8 Research analysis

Generate:
- Strategy-selection comparison tables.
- Convergence plots.
- Best-performance comparisons.
- Evaluation-cost comparisons.
- Architecture-diversity plots.
- Strategy-transition timelines.
- Search Doctor intervention summaries.
- Held-out generalization results.

Produce an initial research analysis explaining:
- Which strategies work best under which search conditions.
- When dynamic switching helps.
- When switching is harmful.
- Whether the controller generalizes.
- Whether Search Doctor interventions improve search efficiency.

### Deliverables

- Adaptive benchmark runner.
- Reproducible benchmark configurations.
- Multiple-seed results.
- Comparison plots.
- Benchmark reports.
- Research analysis.

---

# 11. EXPERIMENT LOGGING AND STORAGE

Extend the existing experiment storage system.

Every Phase 3 experiment should record:

## Search-space information
- Search-space feature vector.
- Dataset characteristics.
- Objective configuration.
- Hardware configuration.

## Controller information
- Controller version.
- Controller training dataset version.
- Initial strategy selection.
- Prediction scores.
- Confidence or uncertainty.
- Decision features.

## Dynamic switching information
- Previous strategy.
- New strategy.
- Switch count.
- Switch evaluation index.
- Switching reason.
- Transition success.
- Transferred candidates.

## Search Doctor information
- Detected issues.
- Diagnostic reports.
- Recommended interventions.
- Executed interventions.
- Intervention outcomes.

## Search results
- Best architecture.
- Best objective values.
- Validation metrics.
- Evaluation cost.
- Search duration.
- Architecture diversity.
- Failed candidate evaluations.
- Random seeds.

Preserve experiment history so that the Meta-Search training dataset can be regenerated from actual experiments.

Use versioned schemas and backward-compatible storage migrations where necessary.

---

# 12. COMMAND-LINE INTERFACE AND CONFIGURATION

Integrate Phase 3 into the existing CLI.

Do not create a separate unrelated CLI application.

Support capabilities equivalent to:

## Train the Meta-Search Controller

python -m <existing_entrypoint> meta-train

Requirements:
- Load collected experiment data.
- Build the meta-search training dataset.
- Validate the dataset.
- Train candidate models.
- Compare models.
- Select the best controller.
- Save the model.
- Generate a training report.

## Run initial adaptive strategy selection

python -m <existing_entrypoint> search --strategy auto

Requirements:
- Extract search-space features.
- Load the controller.
- Select an appropriate strategy.
- Record the decision.
- Run the experiment.

## Run dynamic strategy switching

python -m <existing_entrypoint> search --strategy adaptive

Requirements:
- Use the learned initial selector.
- Monitor live search state.
- Reconsider strategies at configured checkpoints.
- Switch when justified.
- Preserve search progress.
- Log transitions.

## Run a manual baseline

python -m <existing_entrypoint> search --strategy genetic

The user must still be able to manually select a strategy.

## Enable Search Doctor

Provide configuration options equivalent to:

search_doctor.enabled = true

search_doctor.mode = "recommendation"

or:

search_doctor.mode = "automatic"

Make intervention thresholds configurable.

These are examples of intended CLI/configuration behavior. Adapt the actual commands to the existing project architecture.

---

# 13. TESTING REQUIREMENTS

Testing must be implemented throughout development, not postponed until the end.

## Unit tests

Test:

1. Search-space feature extraction.
2. Dataset feature extraction.
3. Hardware feature extraction.
4. Feature schema validation.
5. Search-state monitoring.
6. Architecture-diversity calculations.
7. Improvement-rate calculations.
8. Meta-search dataset generation.
9. Data leakage prevention.
10. Controller model training.
11. Controller model loading.
12. Controller inference.
13. Initial strategy selection.
14. Unsupported strategy handling.
15. Dynamic switching decisions.
16. Candidate preservation.
17. Population transition adapters.
18. Switching cooldown.
19. Maximum switching limits.
20. Search Doctor stagnation detection.
21. Search Doctor diversity detection.
22. Invalid candidate detection.
23. Evaluation failure detection.
24. Diagnostic generation.
25. Intervention execution.
26. Experiment logging.

## Integration tests

Test complete workflows:

A. Search-space analysis → initial controller selection → search execution.

B. Search execution → monitoring → controller decision → dynamic strategy switch.

C. Search execution → Search Doctor diagnosis → intervention → continued search.

D. Controlled experiments → meta-search dataset generation → controller training → saved controller.

E. Held-out search problem → controller inference → adaptive search.

## Failure tests

Simulate:
- Missing controller model.
- Corrupted model file.
- Invalid feature schema.
- Unsupported strategy.
- Controller inference failure.
- Failed strategy transition.
- Empty population.
- Invalid genome.
- High candidate failure rate.
- No meaningful search progress.
- Search budget exhaustion.

The framework must fail safely and preserve experiment records.

## End-to-end test

Run at least one small, reproducible experiment demonstrating:

Search-space extraction
→ Controller strategy selection
→ Search execution
→ Live monitoring
→ Dynamic switching
→ Search Doctor monitoring
→ Experiment logging
→ Final result.

If sufficient historical experiment data is not yet available to train a meaningful controller, explicitly report that limitation.

Do not generate fake training data to claim completion.

---

# 14. DOCUMENTATION

Update the existing README and relevant technical documentation.

Create or update documentation covering:

1. Phase 3 architecture.
2. Search-space feature extraction.
3. Live search-state monitoring.
4. Meta-search dataset generation.
5. Controller training.
6. Controller evaluation.
7. Initial strategy selection.
8. Dynamic strategy switching.
9. Candidate transfer between algorithms.
10. Search Doctor architecture.
11. Diagnostic types.
12. Intervention types.
13. Experiment logging.
14. CLI usage.
15. Benchmark methodology.
16. Limitations.
17. Reproducibility instructions.

Update PHASEWISE_SPLIT.md.

Mark a task complete only after implementation and testing.

Do not mark all Phase 3 tasks complete merely because the code has been written.

---

# 15. STRICT PHASE BOUNDARIES

Phase 3 includes:

- Search-space feature extraction.
- Live search-state monitoring.
- Meta-search training dataset.
- Learned Meta-Search Controller.
- Initial strategy selection.
- Dynamic strategy switching.
- Search Doctor.
- Controlled interventions.
- Adaptive search benchmarking.

Do not implement the following Phase 4 capabilities:

- Architecture Memory.
- Historical architecture retrieval as a knowledge-reuse system.
- Transfer learning of architecture knowledge.
- Surrogate intelligence or surrogate model-based evaluation.
- Architecture clustering.
- Robustness optimization and adversarial architecture evaluation.

Do not implement Phase 5 application deployment, production dashboard, or final deployment infrastructure.

Keep the phase boundaries clear.

---

# 16. PHASE 3 COMPLETION CRITERIA

Phase 3 is complete only when all of the following are demonstrated:

[ ] Search-space features are extracted and stored.

[ ] Live search-state features are monitored.

[ ] Actual controlled experiments generate the meta-search dataset.

[ ] Data leakage is prevented through problem-level separation.

[ ] The Meta-Search Controller is trained using actual experiment data.

[ ] Decision Tree, Random Forest, KNN, Logistic Regression where suitable, and Gradient Boosting candidates are evaluated.

[ ] A controller is selected based on validation results.

[ ] The controller can be saved, loaded, and used for inference.

[ ] The controller can select an initial strategy before search begins.

[ ] Manual strategy selection remains available.

[ ] Dynamic strategy switching works during an ongoing search.

[ ] Candidate and search history are preserved during transitions.

[ ] Excessive strategy switching is prevented.

[ ] Strategy transitions are recorded with reasons.

[ ] Search Doctor detects at least stagnation and low diversity.

[ ] Search Doctor detects repeated invalid candidate generation and high evaluation failure rates.

[ ] Search Doctor generates diagnostic reports.

[ ] Search Doctor supports controlled interventions.

[ ] Meta-Search Controller and Search Doctor remain separate components.

[ ] Adaptive search is compared against fixed-strategy baselines.

[ ] Initial selection and dynamic switching are evaluated separately.

[ ] Multiple random seeds are used.

[ ] Held-out search problems are used to test generalization.

[ ] Results and negative findings are documented.

[ ] Unit, integration, and end-to-end tests pass.

[ ] README and PHASEWISE_SPLIT.md are updated accurately.

---

# 17. FINAL IMPLEMENTATION REPORT

At the end, provide a comprehensive report containing:

## A. Repository changes
- Files created.
- Files modified.
- Files removed, if any, with justification.

## B. Architecture
Explain:
- Search-space feature extractor.
- Search-state monitor.
- Meta-search dataset pipeline.
- Meta-Search Controller.
- Dynamic switching engine.
- Transition adapters.
- Search Doctor.
- Intervention engine.

## C. Machine-learning results
Include:
- Number of actual experiment records.
- Number of distinct search problems.
- Training/validation/test split.
- Models evaluated.
- Best controller.
- Validation metrics.
- Held-out evaluation metrics.
- Limitations.

## D. Adaptive-search results
Include:
- Initial strategy-selection results.
- Dynamic switching results.
- Number of transitions.
- Reasons for transitions.
- Performance compared with fixed strategies.
- Evaluation cost.
- Search duration.
- Multiple-seed statistics.

## E. Search Doctor results
Include:
- Issues detected.
- Diagnostic accuracy or verification results where measurable.
- Interventions recommended.
- Interventions executed.
- Their measured outcomes.

## F. Testing
List:
- Unit tests.
- Integration tests.
- End-to-end tests.
- Test results.
- Any tests that could not be run.

## G. Remaining work
Clearly identify incomplete requirements and blockers.

## H. Reproduction
Provide exact commands and configurations to:
- Generate experiment data.
- Train the Meta-Search Controller.
- Run adaptive search.
- Run a fixed-strategy baseline.
- Run Search Doctor.
- Reproduce benchmark results.

---

# FINAL INSTRUCTION

The goal is not simply to add another machine-learning model to EVOLVE-NET.

The goal is to build an experimentally grounded adaptive search framework.

EVOLVE-NET should learn from actual search experiments, predict which strategy is appropriate, adapt when search conditions change, diagnose unhealthy search behavior, and demonstrate whether these capabilities provide measurable improvements over fixed search strategies.

Prioritize correctness, modularity, reproducibility, experimental validity, and transparent reporting over the number of features implemented.

Do not fabricate results, do not bypass tests, and do not claim Phase 3 completion prematurely.

Use the project name **EVOLVE-NET** consistently throughout the codebase and documentation.