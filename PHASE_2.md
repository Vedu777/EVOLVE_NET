# EVOLVE-NET — PHASE 2: MULTI-STRATEGY SEARCH AND HARDWARE-AWARE OPTIMIZATION

## 1. Project Context

You are working on my existing project, **EVOLVE-NET**, a Neural Architecture Search (NAS) framework built using Python and PyTorch.

Phase 1 established the foundational NAS pipeline, including:

- Architecture genome representation and validation.
- Random architecture generation.
- PyTorch model construction from architecture genomes.
- Model training and evaluation.
- Genetic Algorithm-based architecture search.
- Dataset loading and preprocessing.
- Experiment storage and checkpointing.
- Evaluation metrics and hardware profiling.
- Command-line experiment execution.

Your task is to implement **Phase 2: Multi-Strategy Search and Hardware-Aware Optimization** on top of this existing implementation.

### Primary objective

Extend EVOLVE-NET to support multiple architecture-search algorithms and compare them under controlled evaluation budgets.

Introduce multi-objective optimization so EVOLVE-NET can discover architectures that balance:

- Predictive performance.
- Computational cost.
- Inference latency.
- Model size.
- Memory consumption.
- Robustness, where supported.

The objective is to evolve EVOLVE-NET from a NAS system that primarily uses a Genetic Algorithm into a multi-strategy, multi-objective architecture-search framework.

---

# 2. Mandatory Development Instructions

Before implementing anything:

1. Thoroughly inspect the entire existing repository.
2. Read the current README, PHASEWISE_SPLIT.md, architecture genome implementation, model builder, evaluator, Genetic Algorithm, data pipeline, experiment runner, and storage system.
3. Understand the existing architecture and identify reusable components.
4. Identify which Phase 1 features have actually been implemented and tested.
5. Do not assume that features mentioned in documentation are already functional.
6. Do not recreate components that already work.
7. Do not rebuild the project from scratch.

### Development constraints

- Preserve the existing project structure wherever possible.
- Keep the project name exactly as EVOLVE-NET.
- Maintain backward compatibility with existing Phase 1 experiments.
- Keep architecture genomes independent of executable PyTorch models.
- Make the search space configurable.
- Reuse the existing architecture evaluator for all algorithms.
- Keep algorithm-specific logic separate from common evaluation logic.
- Use consistent experiment records and architecture identifiers.
- Maintain reproducibility through controlled random seeds.
- Do not silently discard failed candidate evaluations.
- Do not use the test dataset for architecture selection.
- Avoid unnecessary dependencies.
- Do not introduce placeholder implementations or fake metrics.
- Do not mark features complete until they have been implemented and tested.

Implement the features incrementally, test each component, and then integrate them.

---

# 3. PHASE 2.1 — COMMON SEARCH ALGORITHM INTERFACE

This is the most important architectural change in Phase 2.

Currently, EVOLVE-NET has a Genetic Algorithm implementation. We now need a common abstraction that allows multiple search algorithms to use the same architecture generator, model builder, evaluation engine, experiment storage, and hardware profiler.

## Requirements

Create a common search algorithm interface.

It should standardize:

- Candidate initialization.
- Candidate evaluation requests.
- Search-state reporting.
- Generation or iteration tracking.
- Candidate selection and replacement.
- Algorithm configuration.
- Search termination.
- Experiment logging.
- Architecture storage.

### Suggested interface design

Create an abstract base class or equivalent interface.

Possible methods:

- `initialize_search()`
- `initialize_population()`
- `generate_candidate()`
- `evaluate_candidate()`
- `run_iteration()`
- `update_search_state()`
- `get_best_candidate()`
- `get_search_state()`
- `should_terminate()`
- `get_results()`

These are suggested method names. Adapt them to the existing codebase rather than forcing unnecessary restructuring.

### Common components

All search algorithms must use:

1. The same architecture genome representation.
2. The same genome validation system.
3. The same PyTorch model builder.
4. The same training engine.
5. The same architecture evaluation engine.
6. The same hardware profiling implementation.
7. The same experiment storage mechanism.

The search algorithm should decide which architecture to evaluate, while the evaluator should handle model construction, training, and measurement.

### Search-state reporting

Create a standardized search-state structure containing:

- Algorithm name.
- Current generation or iteration.
- Number of evaluated candidates.
- Best candidate.
- Best objective values.
- Current population or candidate pool.
- Evaluation budget consumed.
- Evaluation budget remaining.
- Search duration.
- Candidate failures.
- Search termination status.

Ensure the interface supports algorithms that use populations as well as algorithms that maintain a single current candidate.

### Algorithm configuration

Each algorithm must support configurable parameters through a consistent configuration mechanism.

Examples:

- Random Search: evaluation budget and random seed.
- Genetic Algorithm: population size, mutation rate, crossover rate, and generations.
- Hill Climbing: neighborhood size, restart count, and maximum unsuccessful iterations.
- Simulated Annealing: initial temperature, final temperature, cooling rate, and iterations.
- NSGA-II: population size, number of generations, crossover probability, and mutation probability.

### Completion criteria

- A common search interface exists.
- The existing Genetic Algorithm works through that interface.
- All supported algorithms can access the same evaluator.
- Search state and results are stored consistently.
- Algorithms can be configured without modifying their source code.

---

# 4. PHASE 2.2 — RANDOM SEARCH

Implement Random Search as a baseline architecture-search strategy.

Random Search is important because it helps determine whether more sophisticated search algorithms actually provide an advantage.

## Requirements

1. Generate candidate architectures independently from the configured search space.
2. Validate every generated architecture before evaluation.
3. Evaluate candidates through the shared architecture evaluator.
4. Track the best candidate.
5. Record the performance of every candidate.
6. Track total evaluation cost.
7. Respect the configured evaluation budget.
8. Support reproducible execution using random seeds.
9. Store experiment results using the common storage system.

### Random Search behavior

The algorithm should:

- Generate a valid architecture.
- Submit it for evaluation.
- Record its metrics.
- Compare it with previously evaluated candidates.
- Update the best candidate when appropriate.
- Continue until its evaluation budget is exhausted.

Random Search should not use genetic operators, local optimization, or knowledge from previously evaluated architectures to generate its next candidate.

### Required metrics

Record:

- Validation accuracy.
- Validation loss.
- Parameter count.
- Model size.
- FLOPs/MACs.
- Inference latency.
- Peak inference memory.
- Evaluation duration.
- Total search duration.
- Number of evaluations.

### Completion criteria

Random Search must execute independently and provide a baseline for comparing the other algorithms.

---

# 5. PHASE 2.3 — HILL CLIMBING

Implement Hill Climbing as a local architecture-search strategy.

The algorithm should start with an initial architecture and attempt to improve it by exploring neighboring architectures.

## Requirements

### 5.1 Initial architecture

- Generate or accept an initial valid architecture.
- Evaluate its performance.
- Store it as the current candidate.

### 5.2 Neighborhood generation

Implement local architecture modifications using the existing genome mutation system.

Possible modifications include:

- Changing convolutional channel counts.
- Changing kernel sizes.
- Changing activation functions.
- Changing dropout rates.
- Changing dense-layer widths.
- Adding or removing supported layers.
- Modifying other valid architecture parameters.

Each neighboring architecture must pass genome validation before evaluation.

### 5.3 Candidate evaluation

- Generate a configurable number of neighboring architectures.
- Evaluate neighbors using the shared evaluator.
- Compare their objective values against the current architecture.
- Accept an improvement according to the selected optimization objective.

For single-objective optimization, the algorithm should accept improvements based on the configured fitness function.

For multi-objective use, ensure the acceptance policy is explicitly defined rather than assuming that every objective can be combined into one value.

### 5.4 Restart behavior

Implement configurable restart behavior.

Support:

- Maximum number of restarts.
- Number of unsuccessful iterations before restart.
- Random initialization of a new starting architecture.
- Preservation of the best candidate found across all restarts.

### 5.5 Search progress

Track:

- Current architecture.
- Current fitness.
- Best architecture.
- Best fitness.
- Number of neighboring candidates evaluated.
- Improvement history.
- Number of unsuccessful iterations.
- Restart count.
- Total evaluation cost.

### Completion criteria

Hill Climbing must execute independently, generate valid neighboring architectures, accept improvements, and support configurable restarts.

It must be comparable against Random Search and the Genetic Algorithm.

---

# 6. PHASE 2.4 — SIMULATED ANNEALING

Implement Simulated Annealing as a probabilistic architecture-search strategy.

Unlike basic Hill Climbing, Simulated Annealing should sometimes accept worse architectures to escape local optima.

## Requirements

### 6.1 Initial configuration

Support:

- Initial temperature.
- Final temperature.
- Cooling rate.
- Maximum iterations.
- Neighborhood size.
- Random seed.

### 6.2 Architecture neighborhood

Reuse compatible architecture modification operators from the existing mutation system.

Generate neighboring architectures and validate them before evaluation.

### 6.3 Acceptance rule

For single-objective minimization, define the change in objective as:

`delta = new_cost - current_cost`

- If delta is less than or equal to zero, accept the new candidate.
- If delta is greater than zero, accept it probabilistically according to:

`P(accept) = exp(-delta / temperature)`

For maximization objectives, transform the objective consistently or implement the equivalent acceptance rule.

Ensure the implementation handles numerical stability and invalid candidates.

### 6.4 Temperature schedule

Implement a configurable cooling schedule.

A geometric cooling schedule may be used:

`temperature = temperature * cooling_rate`

Stop when:

- The temperature reaches the configured minimum.
- The maximum iteration count is reached.
- The evaluation budget is exhausted.

### 6.5 Search tracking

Record:

- Current temperature.
- Current architecture.
- Current objective values.
- Best architecture.
- Accepted candidates.
- Rejected candidates.
- Number of worse candidates accepted.
- Improvement history.
- Evaluation cost.
- Search duration.

### Completion criteria

Simulated Annealing must demonstrate both improvement acceptance and probabilistic acceptance of worse candidates.

It must execute independently and be comparable against the other supported strategies.

---

# 7. PHASE 2.5 — NSGA-II MULTI-OBJECTIVE SEARCH

Implement NSGA-II for genuine multi-objective neural architecture optimization.

You may integrate `pymoo` or implement the required NSGA-II components yourself.

Prefer a reliable implementation with clear separation between the optimization algorithm and EVOLVE-NET's architecture evaluator.

## 7.1 Multi-objective architecture representation

Each candidate architecture must have a vector of objective values.

For example:

`[validation_error, inference_latency, model_size, peak_memory]`

Use appropriate objective directions:

- Validation accuracy: maximize, or convert to validation error for minimization.
- Inference latency: minimize.
- Model size: minimize.
- Memory consumption: minimize.
- FLOPs/MACs: minimize.
- Robustness: optionally maximize when implemented.

Ensure all objective values have clearly documented units and directions.

## 7.2 Non-dominated sorting

Implement or integrate non-dominated sorting.

The system should:

- Compare candidates across all configured objectives.
- Identify dominated candidates.
- Group candidates into Pareto fronts.
- Assign non-domination ranks.

A candidate should be considered non-dominated if no other candidate performs at least as well on every objective and strictly better on at least one objective.

## 7.3 Crowding distance

Implement crowding-distance calculation to preserve diversity among candidates.

Ensure that boundary candidates are handled correctly and that candidates are not incorrectly discarded due to objective scaling.

## 7.4 Survivor selection

Implement multi-objective survivor selection using:

- Non-domination rank.
- Crowding distance.
- Population size constraints.

Preserve diverse non-dominated architectures rather than selecting only the candidate with the highest accuracy.

## 7.5 Pareto-front tracking

Track the Pareto front across generations.

Store:

- Candidate genome.
- Objective values.
- Non-domination rank.
- Crowding distance.
- Generation number.
- Architecture ID.
- Evaluation status.

Record how the Pareto front changes during the search.

## 7.6 Validation

Before applying NSGA-II to neural architecture search, validate its implementation using known multi-objective test functions.

Use suitable benchmark functions such as ZDT1 or another recognized test problem.

Verify:

- Non-dominated sorting.
- Crowding-distance calculations.
- Survivor selection.
- Pareto-front extraction.
- Convergence behavior.

Do not assume that successful model training automatically proves NSGA-II is implemented correctly.

### Completion criteria

NSGA-II must successfully optimize multiple architecture objectives, preserve diverse non-dominated solutions, and produce a valid Pareto frontier.

---

# 8. PHASE 2.6 — MULTI-OBJECTIVE FITNESS SYSTEM

Develop a common objective and fitness management system that can be used across the supported algorithms.

## 8.1 Supported objectives

Implement the following objective definitions:

| Objective | Direction |
|---|---|
| Validation accuracy | Maximize |
| Validation loss | Minimize |
| Inference latency | Minimize |
| Model size | Minimize |
| Peak memory usage | Minimize |
| FLOPs/MACs | Minimize |
| Robustness | Optional: maximize |

Robustness must remain optional until a meaningful robustness evaluation implementation exists.

## 8.2 Configurable objectives

Allow users to select which objectives should be considered in an experiment.

Examples:

- Accuracy only.
- Accuracy and latency.
- Accuracy and model size.
- Accuracy, latency, and memory.
- Accuracy, latency, model size, memory, and FLOPs.

The system must not require every objective to be enabled.

## 8.3 Scalar fitness

For single-objective algorithms, implement configurable scalar fitness.

Support normalized metrics where necessary.

Document:

- Metric normalization.
- Objective direction.
- Weights.
- Constraint penalties.
- Missing metric handling.

Avoid arbitrary hardcoded weights.

## 8.4 Pareto dominance

Implement a reusable Pareto-dominance comparison component.

It should support:

- Objective maximization.
- Objective minimization.
- Configurable objective combinations.
- Invalid or missing metric handling.
- Candidate comparison.
- Pareto-front extraction.

## 8.5 Constraints

Support user-configurable hardware and model constraints.

Examples:

- Maximum model size.
- Maximum inference latency.
- Maximum memory consumption.
- Maximum FLOPs.

Candidates that violate hard constraints should be rejected or marked infeasible according to a documented policy.

Distinguish hard constraints from soft penalties.

## 8.6 Important metric distinction

Do not treat theoretical FLOPs or MACs as equivalent to actual inference latency.

A model with fewer FLOPs is not automatically faster on every hardware platform.

Maintain separate fields for:

- Theoretical computational complexity.
- Measured inference latency.
- Measured memory usage.
- Model parameter count.
- Model storage size.

### Completion criteria

The system supports configurable objectives, scalar fitness for single-objective algorithms, Pareto dominance, and constraint-aware evaluation.

---

# 9. PHASE 2.7 — HARDWARE-AWARE EVALUATION

Expand the existing hardware profiling system to support consistent target-device evaluation.

The purpose is to determine not only how accurate an architecture is, but also how practical it is to deploy.

## 9.1 Hardware configuration

Define a target hardware configuration.

Record:

- CPU model.
- GPU model, if available.
- Available device memory.
- CUDA version, where applicable.
- PyTorch version.
- Python version.
- Operating system.
- Relevant runtime versions.

Do not assume every experiment uses CUDA.

## 9.2 Inference benchmarking

Implement consistent inference benchmarking.

The process should include:

1. Model initialization.
2. Model transfer to the selected device.
3. Evaluation mode.
4. Warm-up iterations.
5. Repeated inference measurements.
6. Synchronization where required by the device.
7. Latency aggregation.
8. Memory measurement where supported.

Use `torch.inference_mode()` or an equivalent appropriate inference context.

## 9.3 Latency statistics

Record:

- Median latency.
- Mean latency.
- Minimum latency.
- Maximum latency.
- 90th percentile latency.
- 95th percentile latency, where useful.
- Number of measured repetitions.
- Batch size.
- Input dimensions.
- Device used.

Use a consistent benchmark configuration for every candidate in an experiment.

Do not compare latency values measured under different batch sizes or input dimensions as if they were directly equivalent.

## 9.4 Memory measurements

Measure peak inference memory where supported.

Record:

- Peak allocated CUDA memory.
- Peak reserved CUDA memory.
- CPU memory measurements where a reliable method is available.
- Device used.
- Measurement methodology.

Report unavailable measurements explicitly instead of returning misleading zero values.

## 9.5 CPU and CUDA support

Support:

- CPU evaluation.
- CUDA evaluation when available.
- Configurable target device.
- Appropriate fallback behavior when CUDA is unavailable.

Do not make CUDA a mandatory dependency.

## 9.6 Hardware constraints

Allow an experiment to specify hardware limits.

Examples:

- Maximum inference latency.
- Maximum model memory.
- Maximum model size.

Implement candidate rejection or penalties for candidates exceeding these constraints.

Ensure constraint handling is compatible with both scalar optimization and NSGA-II.

## 9.7 Proxy versus measured metrics

Clearly distinguish:

- Estimated FLOPs/MACs.
- Measured inference latency.
- Measured memory.
- Parameter count.
- Serialized model size.

Store measurement metadata so results can be reproduced.

### Completion criteria

Hardware-aware evaluation works consistently on CPU and CUDA where available, and all supported search algorithms can use the same profiling implementation.

---

# 10. PHASE 2.8 — SEARCH ALGORITHM BENCHMARKING

This section is essential because Phase 2 must demonstrate that EVOLVE-NET can compare search strategies fairly.

Do not implement five algorithms and stop there. We must establish whether they perform differently under equivalent experimental conditions.

## 10.1 Common benchmark environment

Create a benchmark configuration containing:

- Dataset.
- Dataset split.
- Architecture search space.
- Model input dimensions.
- Training configuration.
- Evaluation configuration.
- Hardware configuration.
- Objective combination.
- Evaluation budget.
- Random seeds.

Every algorithm must use the same benchmark configuration when being compared.

## 10.2 Supported comparisons

Compare:

1. Random Search.
2. Genetic Algorithm.
3. Hill Climbing.
4. Simulated Annealing.
5. NSGA-II.

For NSGA-II, evaluate multi-objective and Pareto-front quality rather than forcing it into an accuracy-only comparison.

## 10.3 Equal evaluation budgets

Use comparable evaluation budgets.

For example, if an experiment permits 50 candidate evaluations, each algorithm should receive the same maximum number of candidate evaluations.

Also track actual evaluation cost and wall-clock duration.

Do not compare one algorithm using 100 evaluations against another using 20 and claim a fair comparison.

## 10.4 Multiple random seeds

Run experiments with multiple random seeds.

Make the number of seeds configurable.

Store each run independently while retaining a common benchmark identifier.

Report:

- Mean.
- Standard deviation.
- Best result.
- Worst result.

Do not report only the best seed.

## 10.5 Comparison metrics

Compare:

### Predictive performance
- Best validation accuracy.
- Best validation loss.

### Search efficiency
- Number of candidate evaluations.
- Total training time.
- Total search duration.
- Evaluation cost.

### Convergence
- Best-so-far objective versus evaluation count.
- Improvement over time.
- Convergence speed.

### Diversity
- Architecture diversity.
- Population diversity where applicable.
- Number of unique valid architectures.

### Hardware efficiency
- Model size.
- Parameter count.
- FLOPs/MACs.
- Median inference latency.
- Peak memory usage.

### Multi-objective performance
- Pareto-front size.
- Hypervolume where appropriate.
- Spread or diversity of non-dominated solutions.
- Convergence of the Pareto front.

Use a clearly defined reference point when calculating hypervolume. Do not compare hypervolume values produced using inconsistent reference points.

## 10.6 Experiment storage

Store benchmark results with:

- Benchmark ID.
- Experiment ID.
- Algorithm name.
- Configuration.
- Dataset details.
- Search-space configuration.
- Evaluation budget.
- Random seed.
- Hardware information.
- Candidate evaluation records.
- Best candidate.
- Pareto-front records where applicable.
- Timing statistics.
- Failure records.

Ensure results from multiple algorithms can be retrieved and compared.

## 10.7 Visualization

Generate comparison plots.

At minimum, implement:

1. Best validation accuracy versus number of evaluations.
2. Best validation accuracy versus search time.
3. Algorithm comparison chart.
4. Architecture diversity over search progress.
5. Accuracy versus inference latency.
6. Accuracy versus model size.
7. Pareto-front visualization for NSGA-II.
8. Search cost comparison.

Use Plotly or another suitable visualization library compatible with the current project.

Make plots exportable as image files or HTML where practical.

## 10.8 A* investigation

The original roadmap mentions investigating A* only if architecture search can be formulated as a meaningful graph-search problem.

Do not force A* into EVOLVE-NET.

First investigate whether a valid architecture graph and useful or admissible heuristic can be defined.

If it cannot be formulated meaningfully, document why A* is not included in Phase 2.

Do not implement a superficial A* algorithm merely to increase the number of algorithms.

### Completion criteria

The benchmark system can execute and compare supported algorithms under equivalent budgets, multiple seeds, and consistent evaluation settings.

---

# 11. INTEGRATION AND PROJECT STRUCTURE

Integrate the new features into the existing project without disrupting Phase 1.

Use the current repository structure as the source of truth.

A possible organization, subject to the existing architecture, is:

```text
backend/
└── app/
    └── nas/
        ├── core/
        │   ├── genome.py
        │   ├── builder.py
        │   ├── evaluator.py
        │   └── objectives.py
        │
        ├── search/
        │   ├── base.py
        │   ├── genetic_algorithm.py
        │   ├── random_search.py
        │   ├── hill_climbing.py
        │   ├── simulated_annealing.py
        │   ├── nsga2.py
        │   └── registry.py
        │
        ├── hardware/
        │   ├── device.py
        │   ├── benchmark.py
        │   └── profiling.py
        │
        ├── benchmarking/
        │   ├── runner.py
        │   ├── comparison.py
        │   └── visualization.py
        │
        ├── experiments/
        │   ├── storage.py
        │   └── tracking.py
        │
        └── main.py
```

This is a conceptual example, not a requirement to restructure the entire project.

### Integration requirements

- Register each search algorithm through a common registry or configuration mechanism.
- Allow users to select the algorithm through the CLI.
- Allow objective selection through configuration.
- Allow target hardware selection.
- Allow evaluation budget configuration.
- Preserve existing Phase 1 CLI functionality.
- Ensure the existing Genetic Algorithm continues to work.
- Store all algorithm results in the existing experiment storage system.
- Ensure architecture IDs remain consistent.
- Preserve architecture lineage wherever applicable.
- Support retrieval of historical experiment results.

---

# 12. COMMAND-LINE INTERFACE

Extend the existing CLI to support Phase 2 functionality.

Add suitable options for:

- Search algorithm.
- Objective combination.
- Evaluation budget.
- Population size.
- Generations or iterations.
- Random seed.
- Number of benchmark seeds.
- Target device.
- Maximum latency.
- Maximum model size.
- Maximum memory.
- NSGA-II population and generation configuration.
- Simulated Annealing temperature settings.
- Hill Climbing restart settings.
- Benchmark comparison mode.

Example commands (adapt to the actual CLI):

```bash
# Random Search
python -m app.main --algorithm random --budget 30

# Genetic Algorithm
python -m app.main --algorithm genetic --population 8 --generations 5

# Hill Climbing
python -m app.main --algorithm hill_climbing --budget 30

# Simulated Annealing
python -m app.main --algorithm simulated_annealing --budget 30

# NSGA-II
python -m app.main --algorithm nsga2 --population 8 --generations 5

# Multi-objective experiment
python -m app.main --algorithm nsga2 --objectives accuracy,latency,model_size,memory

# Benchmark comparison
python -m app.main --benchmark-all --budget 30 --seeds 3
```

These commands illustrate the intended functionality. Adapt argument names and execution flow to the existing CLI.

Provide clear help messages, validation, and useful error reporting.

---

# 13. TESTING REQUIREMENTS

Create comprehensive automated tests.

Do not postpone testing until the end.

## 13.1 Common interface tests

- Verify all algorithms implement the common interface.
- Verify candidate initialization.
- Verify evaluation requests.
- Verify search-state reporting.
- Verify termination behavior.
- Verify experiment logging.

## 13.2 Random Search tests

- Valid architecture generation.
- Reproducibility.
- Evaluation budget enforcement.
- Best-candidate tracking.
- Failed candidate handling.

## 13.3 Hill Climbing tests

- Neighborhood generation.
- Genome validation.
- Improvement acceptance.
- Restart behavior.
- Termination conditions.

## 13.4 Simulated Annealing tests

- Temperature initialization.
- Cooling schedule.
- Improved candidate acceptance.
- Probabilistic worse-candidate acceptance.
- Rejection behavior.
- Termination conditions.

Use deterministic tests or controlled random values when testing probabilistic acceptance.

## 13.5 NSGA-II tests

- Non-dominated sorting.
- Pareto dominance.
- Crowding-distance calculation.
- Survivor selection.
- Pareto-front extraction.
- Objective direction handling.
- Constraint handling.
- Validation against known multi-objective benchmark functions.

## 13.6 Objective system tests

- Objective maximization and minimization.
- Metric normalization.
- Configurable objective combinations.
- Missing metrics.
- Hard constraints.
- Scalar fitness.
- Pareto comparison.

## 13.7 Hardware benchmarking tests

- CPU benchmarking.
- CUDA benchmarking when available.
- Warm-up behavior.
- Repeated latency measurements.
- Memory measurement.
- Device metadata recording.
- Unavailable metric handling.

## 13.8 Benchmarking tests

- Equal evaluation budgets.
- Multiple seed handling.
- Experiment separation.
- Result aggregation.
- Plot generation.
- Pareto-front visualization.
- Experiment retrieval.

## 13.9 End-to-end integration test

Create a small synthetic benchmark that executes:

1. Random Search.
2. Genetic Algorithm.
3. Hill Climbing.
4. Simulated Annealing.
5. NSGA-II.

Use a tiny population, small search budget, and minimal training epochs.

Verify that:

- Every algorithm executes through the common interface.
- All algorithms use the same evaluator.
- Results are stored.
- Failed candidates are recorded.
- Objective values are valid.
- NSGA-II generates a Pareto front.
- Benchmark results can be retrieved.
- Comparison plots can be generated.

Synthetic data must only be used for pipeline verification, not for making claims about real-world predictive performance.

---

# 14. DOCUMENTATION

Update the project documentation.

Update:

### README.md
Include:
- Phase 2 overview.
- Supported search algorithms.
- Multi-objective optimization.
- Hardware-aware evaluation.
- Installation and dependencies.
- CLI usage.
- Benchmark execution instructions.

### PHASEWISE_SPLIT.md
Update Phase 2 checklist items only when they are genuinely implemented and tested.

Do not mark unimplemented or partially implemented features as complete.

### Additional documentation

Create suitable documentation for:

- Common search algorithm interface.
- Random Search.
- Hill Climbing.
- Simulated Annealing.
- NSGA-II.
- Objective and fitness definitions.
- Hardware benchmarking methodology.
- Pareto-front interpretation.
- Algorithm benchmarking methodology.

Document design decisions, assumptions, and known limitations.

---

# 15. PHASE 2 COMPLETION CRITERIA

Phase 2 is considered complete only when all the following conditions are satisfied.

## Search framework
- [ ] A common search algorithm interface exists.
- [ ] All supported algorithms use the same architecture evaluator.
- [ ] Search-state reporting is standardized.
- [ ] Algorithm configurations are supported.
- [ ] Experiment logging and storage are shared.

## Search algorithms
- [ ] Random Search runs independently.
- [ ] Genetic Algorithm runs through the common interface.
- [ ] Hill Climbing runs independently.
- [ ] Simulated Annealing runs independently.
- [ ] NSGA-II performs multi-objective optimization.

## Multi-objective optimization
- [ ] Accuracy can be maximized.
- [ ] Latency can be minimized.
- [ ] Model size can be minimized.
- [ ] Memory can be minimized.
- [ ] FLOPs/MACs can be minimized.
- [ ] Robustness is supported as an optional objective when implemented.
- [ ] Pareto dominance works correctly.
- [ ] Pareto-front extraction works.
- [ ] NSGA-II preserves diverse non-dominated candidates.

## Hardware evaluation
- [ ] Hardware configuration is recorded.
- [ ] Inference benchmarking includes warm-up iterations.
- [ ] Repeated latency measurements are supported.
- [ ] Latency statistics are recorded.
- [ ] Peak inference memory is measured where supported.
- [ ] CPU evaluation works.
- [ ] CUDA evaluation works where available.
- [ ] Hardware constraints can reject or penalize candidates.

## Benchmarking
- [ ] All algorithms can be compared under equivalent evaluation budgets.
- [ ] Multiple random seeds are supported.
- [ ] Results are stored reproducibly.
- [ ] Algorithm comparison plots are generated.
- [ ] Pareto-front visualization works.
- [ ] Evaluation cost and convergence are compared.

## Verification
- [ ] Unit tests pass.
- [ ] Integration tests pass.
- [ ] NSGA-II passes its multi-objective validation tests.
- [ ] End-to-end synthetic benchmark passes.
- [ ] At least one real image-classification experiment can execute using the Phase 1 dataset pipeline.
- [ ] Existing Phase 1 functionality remains operational.

---

# 16. FINAL IMPLEMENTATION REPORT

After completing implementation and testing, provide a detailed report containing:

### A. Implementation summary
Explain what was implemented in each Phase 2 section.

### B. Files changed
List every new file, modified file, and its purpose.

### C. Algorithm implementation
Explain how each algorithm works inside EVOLVE-NET and how it uses the common evaluation engine.

### D. Multi-objective optimization
Explain the objective definitions, Pareto dominance, non-dominated sorting, crowding distance, and Pareto-front generation.

### E. Hardware profiling
Report the hardware used and the measurements collected.

### F. Test results
List the tests executed, their results, and any failures.

### G. Benchmark results
Provide actual comparison results for:
- Random Search.
- Genetic Algorithm.
- Hill Climbing.
- Simulated Annealing.
- NSGA-II.

Include evaluation budgets, seeds, and hardware configuration.

### H. Visualizations
Provide generated plots and explain what they demonstrate.

### I. Remaining limitations
Clearly identify anything incomplete, unsupported, or not verified.

### J. Phase 2 completion status
Update the Phase 2 checklist accurately.

Do not claim that one algorithm is superior unless the experimental results support that conclusion.

---

# 17. STRICT SCOPE BOUNDARIES

Phase 2 must focus on:

1. Multiple architecture-search algorithms.
2. A common search algorithm interface.
3. Multi-objective optimization.
4. NSGA-II and Pareto-front generation.
5. Hardware-aware architecture evaluation.
6. Controlled algorithm benchmarking.

**Do not implement Phase 3 features during this phase.**

Specifically, do not implement:

- Learned Meta-Search Controller.
- Automatic strategy selection based on learned models.
- Dynamic strategy switching.
- Search Doctor.
- Learned search-space feature selection.

Those belong to Phase 3.

Similarly, do not prematurely implement Phase 4 features such as Architecture Memory, surrogate-assisted search, Architecture Adversary, and Architecture Clustering.

Keep the architecture extensible so these features can be integrated later.

---

# FINAL INSTRUCTION

Implement Phase 2 directly in the existing EVOLVE-NET repository.

Work incrementally:

1. Inspect the repository and assess Phase 1 readiness.
2. Design the common search interface.
3. Integrate the existing Genetic Algorithm.
4. Implement Random Search.
5. Implement Hill Climbing.
6. Implement Simulated Annealing.
7. Implement NSGA-II.
8. Implement the multi-objective fitness system.
9. Improve hardware-aware evaluation.
10. Build the algorithm benchmarking framework.
11. Add tests and verify integrations.
12. Update documentation and the Phase 2 checklist.

Prioritize correctness, modularity, reproducibility, and meaningful experimental validation over simply producing a large amount of code.

**The final deliverable must be a working multi-strategy, multi-objective Neural Architecture Search framework—not merely separate algorithm implementations that cannot work together.**