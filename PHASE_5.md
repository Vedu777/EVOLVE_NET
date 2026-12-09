# EVOLVE-NET — PHASE 5: REAL-WORLD APPLICATION, RESEARCH PLATFORM, INTELLIGENT DASHBOARD AND DEPLOYMENT

You are now working on Phase 5 of EVOLVE-NET.

> **Current architecture update (2026-12-09):** This document records the original plan. The later project direction is one React application for product and research dashboards, FastAPI, PostgreSQL in hosted setups, and a separate compute worker. Streamlit is removed from the implementation and must not be added back. Docker Compose is an optional local run mode, not a deployment requirement. Current implementation and run commands are in `README.md` and `PHASEWISE_SPLIT.md`.

This is the final major implementation phase. Your responsibility is to transform the existing EVOLVE-NET research framework into a complete, integrated, user-friendly, visually premium and deployable Neural Architecture Search research platform.

This is not a request to create a superficial dashboard or a frontend prototype.

The objective is to connect the existing NAS engine, search algorithms, adaptive Meta-Search Controller, dynamic strategy switching, Search Doctor, Architecture Memory, surrogate intelligence, robustness evaluation, uncertainty analysis and Architecture Zoo into one coherent application.

The final deliverable must include:

1. A functioning EVOLVE-NET research platform.
2. A real-world disaster-image classification demonstration.
3. A complete experiment creation and monitoring workflow.
4. Interactive architecture visualization and evolution tracking.
5. An Architecture Zoo and Pareto Explorer.
6. Integrated research and analytics views in the React application.
7. A functioning FastAPI backend.
8. Persistent experiment, architecture and evaluation records.
9. Exportable trained models.
10. Reproducible experimental results and a final research report.
11. A deployment-ready architecture that does not depend on Docker.

Read the existing repository and the original phase-wise implementation plan before making changes.

---

# PART 1 — NON-NEGOTIABLE DEVELOPMENT RULES

## 1.1 Inspect before implementation

Before writing or modifying code:

1. Inspect the entire repository.
2. Read the README and all existing documentation.
3. Read PHASEWISE_SPLIT.md or its current equivalent.
4. Inspect the implementation of Phases 1–4.
5. Identify completed, partially completed and missing functionality.
6. Identify the existing database schema and migrations.
7. Inspect all API endpoints.
8. Inspect the NAS engine and its search algorithm interface.
9. Inspect experiment storage and checkpoint handling.
10. Inspect the Meta-Search Controller and its training data.
11. Inspect Architecture Memory and surrogate-model implementation.
12. Inspect the current frontend, if present.
13. Inspect the existing tests and identify untested functionality.

Do not assume that a feature exists just because a documentation file says it exists.

Do not replace working implementations with simplified alternatives.

Do not create duplicate algorithms, database models or API services.

Create a Phase 5 implementation audit before proceeding.

## 1.2 Preserve Phases 1–4

Phase 5 must integrate existing functionality.

Preserve:

- Architecture genome representation.
- PyTorch model builder.
- Architecture evaluator.
- Genetic Algorithm.
- Random Search.
- Hill Climbing.
- Simulated Annealing.
- NSGA-II.
- Hardware-aware evaluation.
- Meta-Search Controller.
- Dynamic strategy switching.
- Search Doctor.
- Architecture Memory.
- Knowledge reuse.
- Surrogate models.
- Surrogate reliability evaluation.
- Architecture clustering.
- Architecture Adversary.
- Robustness evaluation.
- Uncertainty and calibration.
- Architecture Zoo and lineage.

If a component is incomplete, identify the gap and implement it only as required for integration.

Do not silently substitute a manually hardcoded strategy selector for a learned controller.

Do not present surrogate predictions as actual model measurements.

Do not claim that an algorithm works until it has been tested.

## 1.3 Current technology and deployment decisions

The current architecture uses one React application for both product workflows and research analytics, with FastAPI as the shared API. Docker Compose is an optional local run mode and is not required for normal development or hosted deployment.

| Component | Technology | Deployment |
|---|---|---|
| Application and research dashboard | React, TypeScript, Vite | Vercel or local Docker Compose |
| Backend | FastAPI | Render or local Docker Compose |
| Database | PostgreSQL | Supabase; SQLite for local development |
| NAS engine | Python, PyTorch | Separate local or external compute worker |
| Artifact storage | Hugging Face Hub / object storage | Appropriate external storage |
| Charts | React chart library | React application |

The React application consumes FastAPI APIs. It contains no duplicate NAS business logic and does not connect directly to PostgreSQL. Heavy search/training runs in the separate compute worker, not in the browser application.

---

# PART 2 — REAL-WORLD APPLICATION: DISASTER IMAGE CLASSIFICATION

## 2.1 Define the real-world problem

EVOLVE-NET must demonstrate that it can discover neural network architectures for a practical image-classification task.

Use disaster-image classification as the primary application.

The application should classify images into relevant disaster categories.

Possible classes include:

- Flood.
- Wildfire.
- Earthquake damage.
- Landslide.
- Hurricane or cyclone damage.
- Normal or non-disaster scenes, if supported by the selected dataset.

Do not assume that every listed class is present in the selected dataset.

First investigate available datasets, their licensing, class definitions, image counts, class balance and download requirements.

Recommend a suitable public dataset and explain the choice.

Do not invent dataset statistics.

## 2.2 Dataset preparation

Build a proper dataset preparation pipeline.

Requirements:

- Dataset download or user-provided dataset support.
- Image-folder loading.
- Class and label validation.
- Corrupt-image detection.
- Duplicate-image detection where feasible.
- Class distribution analysis.
- Image dimension analysis.
- Train, validation and test splitting.
- Reproducible split generation.
- Configurable image preprocessing.
- Configurable data augmentation.
- Dataset metadata storage.
- Dataset version or fingerprint tracking.

Use stratified splitting where appropriate.

Prevent data leakage.

The test set must remain isolated from architecture search, surrogate training and hyperparameter selection.

Record the exact dataset version, split seed and preprocessing configuration for every experiment.

The application must display:

- Dataset name.
- Dataset description.
- Number of images.
- Number of classes.
- Images per class.
- Class imbalance information.
- Train/validation/test distribution.
- Image resolution information.
- Dataset validation status.

Provide a clear way to inspect representative images.

## 2.3 Define the target hardware

The experiment configuration must identify the hardware on which model performance is intended to be evaluated.

Support:

- CPU.
- NVIDIA CUDA GPU when available.

Record:

- Device name.
- CPU/GPU type.
- Available memory where measurable.
- CUDA information where relevant.
- PyTorch version.
- Evaluation environment.

Distinguish between:

- The hardware used to train candidates.
- The target hardware used to measure inference performance.

Do not assume that FLOPs or parameter count directly determine actual latency.

Measure latency on the selected target device wherever possible.

## 2.4 Define constraints and search space

Allow configuration of:

- Minimum and maximum architecture depth.
- Supported layer types.
- Channel and hidden-unit ranges.
- Kernel sizes.
- Activation functions.
- Dropout.
- Normalization.
- Skip connections, if supported.
- Parameter limits.
- Model-size limits.
- Latency limits.
- Memory limits.

Validate all configuration values.

Never allow invalid architectures to silently enter the search process.

## 2.5 Real-world experiment workflow

The application must support:

1. Selecting or registering a dataset.
2. Validating the dataset.
3. Defining the classification task.
4. Selecting the target hardware.
5. Configuring the architecture search space.
6. Selecting optimization objectives.
7. Defining search budgets.
8. Running baseline architecture searches.
9. Running adaptive Meta-Search experiments.
10. Comparing the results.
11. Evaluating selected architectures.
12. Performing robustness evaluation.
13. Exporting the selected model.
14. Running inference on previously unseen images.

The final model must be tested on the untouched test split.

---

# PART 3 — COMPLETE PIPELINE INTEGRATION

Connect every major component into a single execution pipeline.

The integrated flow should be:

Dataset
→ Dataset validation
→ Task configuration
→ Search-space definition
→ Initial architecture generation
→ Search strategy selection
→ Architecture construction
→ Model training
→ Candidate evaluation
→ Hardware-aware measurement
→ Search-state monitoring
→ Meta-Search decisions
→ Dynamic strategy switching
→ Search Doctor diagnostics
→ Architecture Memory retrieval
→ Surrogate-assisted candidate evaluation
→ Multi-objective optimization
→ Robustness and uncertainty evaluation
→ Architecture Zoo
→ Final architecture selection
→ Model export
→ Inference.

The exact execution order should respect dependencies in the existing implementation.

## 3.1 Common evaluation interface

All search algorithms must use the same evaluation engine.

The interface must provide consistent:

- Candidate validation.
- Model construction.
- Training.
- Validation.
- Metric calculation.
- Hardware measurement.
- Failure handling.
- Experiment logging.

Preserve equivalent training and evaluation budgets when comparing algorithms.

## 3.2 Search strategy integration

Integrate all supported algorithms:

- Random Search.
- Genetic Algorithm.
- Hill Climbing.
- Simulated Annealing.
- NSGA-II.

Support both manual strategy selection and adaptive Meta-Search.

## 3.3 Meta-Search Controller integration

Expose:

- Initial strategy selection.
- Controller-selected strategy.
- Controller confidence or uncertainty where available.
- Features used in the decision.
- Strategy selection explanation based on actual model inputs and recorded outputs.

Do not fabricate human-readable explanations that the controller did not generate or support.

## 3.4 Dynamic strategy switching

Display:

- Previous strategy.
- New strategy.
- Switch trigger.
- Evaluation count at switching.
- Search state before and after switching.
- Preserved candidate population.
- Best candidate before and after switching.

The switch must preserve useful candidates, lineage and experiment history.

## 3.5 Search Doctor

Expose diagnostic information:

- Search stagnation.
- Low architecture diversity.
- Repeated invalid candidates.
- Candidate evaluation failures.
- Surrogate reliability issues.
- Excessive evaluation cost.

Clearly distinguish diagnostic recommendations from automatic interventions.

Show whether an intervention was recommended, accepted, rejected or executed.

Record the intervention history.

## 3.6 Architecture Memory and surrogate intelligence

Integrate:

- Historical architecture retrieval.
- Search-space compatibility.
- Knowledge reuse.
- Architecture similarity.
- Surrogate predictions.
- Prediction uncertainty.
- Direct evaluation of promising candidates.
- Surrogate reliability information.

Clearly label every metric as one of:

- Measured.
- Predicted.
- Estimated.
- Unavailable.

Never mix predicted metrics with actual evaluation metrics without labeling.

## 3.7 Robustness and uncertainty

Expose relevant image perturbations:

- Blur.
- Gaussian noise.
- Low light.
- Brightness changes.
- Contrast changes.
- Haze or smoke where relevant.
- Reduced resolution.

Display clean and perturbed performance separately.

Record:

- Clean accuracy.
- Perturbed accuracy.
- Accuracy degradation.
- Worst-case performance.
- Average performance across selected perturbations.
- Calibration metrics.
- Expected Calibration Error where appropriate.
- Prediction entropy.
- Uncertainty warnings.

Do not treat raw softmax confidence as calibrated probability.

---

# PART 4 — FASTAPI BACKEND

Implement or complete the FastAPI backend.

Keep it modular and maintainable.

Suggested structure, adapted to the actual repository:

backend/
    app/
        main.py
        core/
            config.py
            security.py
            logging.py
        api/
            routes/
                health.py
                datasets.py
                experiments.py
                architectures.py
                search.py
                controller.py
                pareto.py
                memory.py
                analytics.py
                models.py
                inference.py
        schemas/
        models/
        services/
        repositories/
        workers/
        database/
        tests/

Do not force this exact structure if the existing architecture already has a better equivalent.

## 4.1 Required API functionality

### Health and configuration

- Health check.
- Readiness check.
- Backend version.
- Available compute information.

### Dataset management

- List datasets.
- Register datasets.
- Upload datasets where practical.
- Validate datasets.
- Retrieve dataset metadata.
- Retrieve class distributions.
- Retrieve split information.

### Experiments

- Create experiment.
- Validate experiment configuration.
- Launch experiment.
- Retrieve experiment details.
- List experiments.
- Retrieve experiment history.
- Retrieve experiment status.
- Cancel experiment.
- Resume recoverable experiment where supported.

### Search configuration

- List available algorithms.
- Retrieve algorithm configuration schemas.
- Validate search configuration.
- Configure optimization objectives.
- Configure search budgets.
- Configure target hardware.

### Search monitoring

- Retrieve live progress.
- Retrieve generation/iteration history.
- Retrieve best candidate.
- Retrieve population statistics.
- Retrieve evaluation failures.
- Retrieve Search Doctor diagnostics.
- Retrieve strategy decisions.
- Retrieve strategy-switching history.

### Architectures

- Retrieve architecture details.
- Retrieve architecture genome.
- Retrieve architecture graph.
- Retrieve architecture lineage.
- Compare architectures.
- Retrieve architecture metrics.
- Retrieve Architecture Zoo records.

### Multi-objective optimization

- Retrieve Pareto-front candidates.
- Retrieve objective values.
- Retrieve candidate tradeoffs.
- Retrieve selected candidate details.

### Model export and inference

- Export PyTorch checkpoint.
- Export ONNX where supported.
- Retrieve export status.
- Download model artifact through a secure mechanism.
- Run inference on uploaded images.
- Retrieve prediction results.

### Research analytics

- Algorithm comparison.
- Adaptive versus fixed-strategy comparison.
- Search convergence.
- Evaluation cost.
- Architecture diversity.
- Surrogate reliability.
- Robustness analysis.
- Calibration analysis.
- Statistical experiment summaries.

## 4.2 Long-running experiment execution

NAS experiments can take considerable time.

Never run a large training or search task synchronously inside a normal HTTP request.

Implement a proper background execution mechanism.

Requirements:

- Experiment job creation.
- Persistent job state.
- Worker execution.
- Progress updates.
- Cancellation.
- Failure handling.
- Checkpointing.
- Recovery after restart where supported.
- Resource limits.
- GPU/CPU selection.
- Experiment locking to prevent accidental duplicate execution.

Choose the simplest reliable worker architecture compatible with the existing repository and deployment constraints.

Do not introduce unnecessary infrastructure.

If a persistent worker cannot run on the free hosting tier, support local or external compute workers communicating securely with FastAPI.

Do not assume Render's web service is suitable for sustained GPU training.

## 4.3 Live updates

Implement an appropriate progress mechanism.

Consider:

- Polling.
- Server-Sent Events.
- WebSockets.

Choose based on actual deployment support and implementation complexity.

The interface should update without requiring users to refresh the page.

## 4.4 API security

Implement:

- Input validation.
- Authentication and authorization where required.
- CORS restrictions.
- Rate limiting where appropriate.
- Secure artifact access.
- File upload validation.
- Environment-based configuration.
- Error handling without leaking secrets.

Generate and maintain OpenAPI documentation.

---

# PART 5 — REACT APPLICATION: PREMIUM PRIMARY INTERFACE

React is the primary user-facing application.

This interface must be polished, intuitive, responsive and easy to understand.

Do not build a generic admin dashboard.

Build a professional research platform with a clear visual identity.

## 5.1 Visual identity

The design direction is:

**Premium, futuristic, minimalist research software.**

Use:

- Deep black.
- Obsidian.
- Charcoal.
- Dark neutral surfaces.
- Subtle lavender and violet accents.
- Emerald green for verified or successful states.
- Muted secondary text.
- Restrained borders.
- Soft gradients.
- Carefully controlled glow effects.

Use the existing project visual identity if it is already established.

Avoid:

- Excessive neon.
- Overly bright gradients.
- Too many colors.
- Excessive glassmorphism.
- Crowded layouts.
- Unnecessary animations.
- Generic template-style dashboard cards.
- Tiny unreadable typography.

The interface should look like a mature scientific software product.

## 5.2 Design system

Establish a consistent design system.

Define:

- Typography.
- Spacing.
- Color tokens.
- Background tokens.
- Border styles.
- Surface elevations.
- Button styles.
- Input styles.
- Status indicators.
- Cards.
- Tables.
- Tooltips.
- Modal dialogs.
- Tabs.
- Navigation.
- Chart styling.
- Empty states.
- Loading states.
- Error states.

Use reusable components.

Maintain consistent spacing and visual hierarchy.

Support desktop, tablet and mobile layouts.

Prioritize desktop usability for complex research workflows.

## 5.3 Application navigation

Create a clean application shell.

Suggested navigation:

1. Overview.
2. Experiments.
3. New Experiment.
4. Search Intelligence.
5. Architecture Zoo.
6. Pareto Explorer.
7. Dataset Laboratory.
8. Robustness Laboratory.
9. Research Analytics.
10. Model Inference.
11. Settings.

Use a sidebar with clear icons and labels.

Provide a compact/collapsible sidebar.

Include:

- Project identity.
- Current workspace.
- Navigation.
- System connection status.
- User/account area where authentication exists.

Avoid putting every available feature on the main dashboard.

Use progressive disclosure: expose advanced configuration only when needed.

## 5.4 Overview dashboard

Create an informative home page.

Display:

- Total experiments.
- Running experiments.
- Completed experiments.
- Failed experiments.
- Best discovered accuracy.
- Best model efficiency.
- Available architectures.
- Recent experiments.
- Recent architecture discoveries.
- Adaptive-search activity.

Add clear charts for:

- Experiment activity.
- Algorithm performance.
- Search convergence.
- Architecture quality versus computational cost.

Include a prominent action to create a new experiment.

Do not show invented statistics.

If the database is empty, display a polished empty state with a clear explanation and a call to action.

## 5.5 Experiment creation wizard

This is one of the most important user flows.

Create a guided, multi-step experiment creation experience.

Use a stepper or wizard.

### Step 1: Select task

- Image classification.
- Dataset selection.
- Dataset summary.
- Number of classes.
- Input dimensions.

For the initial real-world demonstration, highlight disaster-image classification.

### Step 2: Configure dataset

- Select existing dataset.
- Register/upload dataset where supported.
- Validate dataset.
- Inspect class distribution.
- Select split configuration.
- Set reproducibility seed.

### Step 3: Select search strategy

Offer:

- Manual strategy.
- Adaptive Meta-Search.

If manual:

- Random Search.
- Genetic Algorithm.
- Hill Climbing.
- Simulated Annealing.
- NSGA-II when multi-objective optimization is enabled.

Explain each algorithm in plain language.

Example:

"Genetic Algorithm — Evolves a population of candidate neural networks through selection, mutation and crossover."

"Simulated Annealing — Explores alternative architectures and occasionally accepts worse candidates to avoid getting trapped in local optima."

"Adaptive Meta-Search — Uses the trained controller to select a search strategy and can switch strategies during an ongoing experiment."

Do not expose unexplained technical parameters as the first thing users see.

### Step 4: Configure objectives

Allow users to select objectives:

- Accuracy.
- Inference latency.
- Model size.
- Memory.
- FLOPs/MACs.
- Robustness where supported.

Clearly show whether each objective is minimized or maximized.

Explain tradeoffs in plain language.

### Step 5: Configure architecture search space

Provide accessible controls for:

- Architecture depth.
- Layer types.
- Channel limits.
- Kernel sizes.
- Parameter budget.
- Model-size constraints.
- Hardware constraints.

Provide sensible defaults.

Hide advanced options behind an expandable section.

### Step 6: Configure compute and search budget

Allow:

- Evaluation budget.
- Population size where relevant.
- Maximum generations/iterations.
- Training epochs.
- Batch size.
- Random seed.
- Device selection.
- Time/resource limits where supported.

Display a clear warning when a configuration may be computationally expensive.

Do not invent completion-time estimates. If an estimate is available, label it as approximate and explain its basis.

### Step 7: Review and launch

Show a complete experiment summary.

Allow users to go back and modify any step.

Require confirmation before launching an expensive experiment.

Display validation errors before launch.

On successful creation, navigate to the experiment workspace.

---

# PART 6 — EXPERIMENT WORKSPACE

Create a dedicated workspace for each experiment.

This should be one of the strongest parts of the platform.

## 6.1 Experiment overview

Display:

- Experiment name and ID.
- Current status.
- Dataset.
- Search algorithm.
- Search space.
- Selected objectives.
- Target hardware.
- Random seed.
- Created time.
- Current evaluation count.
- Evaluation budget.
- Current generation or iteration.
- Best candidate.

Use clear status labels:

- Draft.
- Queued.
- Running.
- Paused, if supported.
- Completed.
- Failed.
- Cancelled.

## 6.2 Live progress

Display:

- Evaluation progress.
- Generation/iteration progress.
- Current best fitness.
- Average fitness.
- Candidate diversity.
- Elapsed time.
- Evaluation cost.
- Current strategy.

Provide a visual progress indicator.

Do not confuse the number of evaluations with the number of training epochs.

Explain the difference where useful.

## 6.3 Performance charts

Display:

- Training loss.
- Validation loss.
- Training accuracy.
- Validation accuracy.
- Best fitness over time.
- Average fitness over time.
- Architecture diversity.
- Evaluation duration.

Use readable axes, units, legends and tooltips.

Charts must reflect real stored experiment data.

## 6.4 Logs and failures

Provide a searchable experiment log.

Separate:

- Informational messages.
- Warnings.
- Errors.
- Candidate evaluation failures.
- Strategy changes.
- Diagnostic interventions.

Allow users to inspect error details without overwhelming the default view.

## 6.5 Experiment controls

Implement:

- Cancel.
- Resume where genuinely supported.
- View results.
- Export experiment data.

Use confirmation dialogs for destructive or expensive actions.

---

# PART 7 — SEARCH MONITORING AND META-SEARCH VISUALIZATION

Create a dedicated Search Intelligence area.

Its purpose is to make adaptive search understandable.

Display:

1. Current active search algorithm.
2. Initial controller-selected strategy.
3. Strategy-switching events.
4. Controller decisions.
5. Search Doctor diagnostics.
6. Population diversity.
7. Search stagnation.
8. Evaluation cost.
9. Search convergence.

## 7.1 Strategy timeline

Create a timeline of the search.

For each event show:

- Evaluation/generation.
- Strategy.
- Event type.
- Reason or recorded trigger.
- Search state.
- Outcome.

Distinguish actual controller decisions from manual interventions.

## 7.2 Controller explanation

Show the available decision information:

- Search-space features.
- Search-state features.
- Controller prediction.
- Confidence or uncertainty.
- Selected strategy.
- Fallback behavior where relevant.

Use tooltips for technical terms.

## 7.3 Search Doctor panel

Show:

- Current diagnostic status.
- Identified issues.
- Severity.
- Recommendation.
- Whether an intervention was executed.
- Historical interventions.

Use clear, restrained visual indicators.

Do not portray every warning as a critical failure.

---

# PART 8 — ARCHITECTURE VISUALIZER AND EVOLUTION VIEWER

Build an interactive architecture visualization experience.

## 8.1 Architecture graph

Display:

- Input.
- Individual layers.
- Layer connections.
- Output.
- Tensor dimensions where available.
- Layer parameters.
- Activation functions.
- Parameter count.

The visualization must be derived from the actual architecture genome/model structure.

Do not draw a generic illustration unrelated to the selected candidate.

Use readable node labels and tooltips.

Allow users to zoom and pan where appropriate.

## 8.2 Architecture details

Show:

- Architecture ID.
- Genome.
- Dataset.
- Search strategy.
- Accuracy.
- Loss.
- Latency.
- Model size.
- Parameter count.
- Memory.
- FLOPs/MACs.
- Robustness metrics.
- Uncertainty/calibration metrics.

Clearly label missing measurements.

## 8.3 Evolution viewer

Display architecture lineage.

Show:

- Parent candidates.
- Child candidates.
- Mutation operations.
- Crossover operations.
- Generation.
- Search strategy.
- Performance changes.

Allow users to select two architectures and compare them.

Provide both a graphical and a tabular comparison.

---

# PART 9 — PARETO EXPLORER AND ARCHITECTURE ZOO

## 9.1 Pareto Explorer

Create an interactive Pareto-front page.

Support:

- Accuracy versus latency.
- Accuracy versus model size.
- Accuracy versus memory.
- Accuracy versus FLOPs.
- Robustness versus accuracy where supported.

Users must be able to:

- Change the x-axis.
- Change the y-axis.
- Inspect candidates.
- Select a candidate.
- Compare multiple candidates.
- View objective values.
- Identify non-dominated candidates.

Use correct Pareto dominance logic from the existing optimization engine.

Do not calculate a visually plausible Pareto frontier independently in the frontend.

## 9.2 Architecture Zoo

Build a searchable architecture library.

Display:

- Architecture name/ID.
- Dataset.
- Task.
- Search strategy.
- Accuracy.
- Latency.
- Model size.
- Parameter count.
- Robustness.
- Parent lineage.
- Discovery experiment.

Add filters for:

- Dataset.
- Algorithm.
- Accuracy range.
- Latency range.
- Model size.
- Architecture family.
- Experiment.
- Pareto membership.

Provide architecture detail pages.

## 9.3 Model export

Support:

- PyTorch checkpoint export.
- ONNX export where supported.
- Architecture configuration export.
- Metadata export.

Before export:

- Validate model availability.
- Validate checkpoint integrity.
- Record export format and version.
- Provide an export status.
- Provide a secure download mechanism.

Do not claim an ONNX export succeeded if the export has not been tested.

---

# PART 10 ? INTEGRATED RESEARCH ANALYTICS IN REACT

All product and research views live in the single React application. Research pages use the existing FastAPI APIs and stored experiment records; NAS algorithms and business rules remain in Python.

The integrated React workspace includes:

- Experiment overview and recent activity.
- Per-run algorithm comparisons for final accuracy and loss, with seed and evaluation counts.
- Adaptive strategy and Search Doctor decision traces.
- Surrogate predictions and measured-versus-predicted result records.
- Robustness and calibration metrics, shown separately from candidate-selection metrics.
- Full experiment detail, candidate histories, training curves, and the experiment's observed Pareto set.
- JSON experiment reports and CSV architecture-evaluation exports.

Use one authenticated React session for the application. The browser calls FastAPI and never connects directly to PostgreSQL. The research views must represent stored measurements faithfully, explain limitations, and handle empty or incomplete results.

---

# PART 11 — DATABASE AND PERSISTENCE

Inspect the current PostgreSQL schema before adding tables.

Preserve existing records and migrations.

The database should support:

- Users and authentication where implemented.
- Datasets.
- Dataset versions.
- Dataset splits.
- Experiments.
- Experiment configurations.
- Experiment status.
- Search algorithm configuration.
- Candidate architectures.
- Architecture genomes.
- Architecture lineage.
- Candidate evaluations.
- Training metrics.
- Hardware metrics.
- Controller decisions.
- Strategy transitions.
- Search Doctor diagnostics.
- Surrogate predictions.
- Surrogate reliability.
- Robustness results.
- Calibration results.
- Pareto-front membership.
- Model export records.
- Artifact references.

Use relational tables for structured metadata and appropriate JSON fields for flexible configuration/genome data.

Do not store large model binaries directly in PostgreSQL.

Store artifact references and metadata.

Use migrations.

Add indexes for frequently queried fields.

Ensure experiment records remain associated with the correct dataset, seed, configuration and software version.

Do not allow one experiment to overwrite unrelated experiment results.

---

# PART 12 — EXPERIMENTAL EVALUATION AND RESEARCH REPORTING

This part is essential.

EVOLVE-NET must demonstrate that adaptive search provides measurable value compared with fixed strategies.

Do not stop after building the UI.

## 12.1 Research questions

Define and document the final research questions.

At minimum investigate:

1. Does adaptive Meta-Search improve architecture quality compared with fixed search strategies?
2. Does dynamic strategy switching improve convergence or evaluation efficiency?
3. Does Search Doctor improve search reliability?
4. Does Architecture Memory reduce evaluation cost?
5. Does surrogate-assisted search reduce expensive evaluations without unacceptable quality loss?
6. How do multi-objective strategies affect the accuracy/resource tradeoff?
7. How robust are the discovered architectures under relevant image perturbations?

## 12.2 Baselines

Compare against:

- Random Search.
- Genetic Algorithm.
- Hill Climbing.
- Simulated Annealing.
- NSGA-II where multi-objective comparison is appropriate.
- Adaptive Meta-Search.

Use equivalent evaluation budgets.

Use multiple seeds.

Use held-out search problems or configurations where appropriate.

## 12.3 Ablation experiments

Include:

- Dynamic switching enabled versus disabled.
- Search Doctor enabled versus disabled.
- Architecture Memory enabled versus disabled.
- Surrogate assistance enabled versus disabled.
- Robustness-aware versus accuracy-only optimization.

Do not fabricate results if compute resources prevent a complete experiment.

Clearly identify completed, incomplete and planned evaluations.

## 12.4 Statistical analysis

Provide:

- Mean.
- Standard deviation.
- Median where useful.
- Confidence intervals where appropriate.
- Statistical significance tests where justified.
- Effect sizes where appropriate.

Do not use statistical tests blindly.

Document assumptions and sample sizes.

## 12.5 Final reporting

Generate:

- Result tables.
- Convergence plots.
- Algorithm comparisons.
- Pareto-front plots.
- Robustness charts.
- Surrogate reliability plots.
- Calibration plots.
- Ablation results.
- Limitations.
- Negative results.

Do not claim that adaptive search is superior unless the actual experimental results support the claim.

---

# PART 13 - DEPLOYMENT PLAN

Native Python/Node deployment remains supported. Docker Compose is also available as an optional local run mode.

## 13.1 React deployment

Prepare the React application for Vercel.

Requirements:

- Production build.
- Environment variables.
- API base URL.
- Correct routing.
- Error handling.
- Build validation.

## 13.2 FastAPI deployment

Prepare FastAPI for Render.

Requirements:

- Correct start command.
- Production environment configuration.
- Health endpoint.
- Readiness endpoint.
- CORS configuration.
- Database connection configuration.
- Secure environment variables.
- API documentation.
- Appropriate request and upload limits.

Do not assume free hosting can run GPU-intensive NAS experiments.

## 13.3 Unified frontend deployment

Deploy the React application once as the product and research dashboard. Configure its FastAPI URL and supported Supabase client settings through environment variables. No separate research dashboard host or second dashboard login is required.


## 13.4 Supabase

Configure PostgreSQL connectivity securely.

Requirements:

- Environment-based connection settings.
- Migrations.
- Connection pooling where appropriate.
- Persistent records.
- Backup and recovery considerations.
- Secure credentials.

Never commit database credentials.

## 13.5 Compute architecture

The compute-intensive NAS engine should run separately from the hosted UI and normal web API.

Support local execution first.

Keep the architecture compatible with external compute environments such as Colab or Kaggle.

Provide a secure way for an external worker to:

- Retrieve authorized experiment jobs.
- Download required configuration/data.
- Execute the search.
- Upload progress.
- Store metrics.
- Upload model artifacts.
- Report completion or failure.

Do not expose arbitrary filesystem access.

Do not assume a free cloud web service has a persistent GPU.

## 13.6 Persistent artifacts and recovery

Implement persistent artifact handling.

Do not rely on ephemeral local storage on hosted web services.

Support:

- Model checkpoints.
- Experiment logs.
- Exported models.
- Dataset references.
- Report artifacts.

Implement recovery mechanisms where feasible.

Document hosting limitations honestly.

---

# PART 14 — TESTING AND VALIDATION

Testing is mandatory throughout Phase 5.

## 14.1 Backend tests

Use pytest and FastAPI TestClient where appropriate.

Test:

- Dataset APIs.
- Experiment creation.
- Configuration validation.
- Experiment status.
- Cancellation.
- Architecture retrieval.
- Pareto retrieval.
- Model export.
- Authentication.
- Artifact access.
- Failure handling.

## 14.2 Integration tests

Test the complete workflow:

Dataset
→ Experiment creation
→ Search execution
→ Candidate evaluation
→ Search-state updates
→ Architecture persistence
→ Result retrieval
→ Export.

Use a small deterministic test dataset and limited search budget for integration tests.

Do not use the smoke-test dataset as research evidence.

## 14.3 Frontend tests

Use the existing frontend test framework or Vitest.

Test:

- Navigation.
- Experiment wizard.
- Form validation.
- API error handling.
- Loading states.
- Experiment workspace.
- Architecture selection.
- Export interactions.

## 14.4 Research view validation

Validate the integrated React analytics pages for empty datasets, missing metrics, API/authentication failures, and large result sets. Verify that downloadable JSON and CSV reports contain actual stored results and reproducibility details.


## 14.5 End-to-end validation

Perform a complete small-scale end-to-end experiment.

Then run a real-world pilot using the selected disaster dataset.

Record:

- Configuration.
- Dataset fingerprint.
- Seed.
- Hardware.
- Evaluation budget.
- Duration.
- Metrics.
- Failures.
- Artifact paths.

Do not mark a feature complete solely because its UI exists.

---

# PART 15 — USER EXPERIENCE AND ACCESSIBILITY

The platform must be usable by someone who understands basic machine learning but does not know every detail of NAS.

Follow these principles:

1. Explain technical parameters through tooltips.
2. Provide sensible defaults.
3. Avoid exposing unnecessary complexity.
4. Use clear status labels.
5. Display units on all resource metrics.
6. Separate predicted and measured values.
7. Make errors actionable.
8. Use readable charts.
9. Avoid requiring page refreshes.
10. Keep the main workflow consistent across pages.

Include contextual explanations for:

- Neural Architecture Search.
- Architecture genome.
- Evaluation budget.
- Search generation.
- Pareto frontier.
- Surrogate model.
- Adaptive strategy switching.
- Architecture diversity.
- Calibration.
- Robustness.

Provide concise explanations, not lengthy documentation inside every page.

Ensure keyboard navigation, visible focus states, adequate contrast and meaningful labels.

---

# PART 16 — DOCUMENTATION

Update and create the necessary documentation.

Required documents:

1. Updated README.
2. Phase 5 implementation report.
3. System architecture documentation.
4. Database schema documentation.
5. API documentation.
6. Dataset preparation guide.
7. Local installation guide.
8. Experiment creation guide.
9. Search algorithm guide.
10. Adaptive Meta-Search guide.
11. Unified React analytics guide.
12. React deployment guide.
13. FastAPI deployment guide.
14. Supabase configuration guide.
15. External compute worker guide.
16. Model export and inference guide.
17. Reproducibility guide.
18. Final experimental report.
19. Known limitations and future work.

Prepare clear architecture and workflow diagrams.

Do not document features as implemented if they are only planned.

---

# PART 17 — IMPLEMENTATION ORDER

Do not attempt to implement every feature in one enormous code change.

Work incrementally.

Use the following order.

## Stage 0 — Repository audit and Phase 5 plan

- Inspect all existing code.
- Identify completed and missing features.
- Check Phase 1–4 integration readiness.
- Identify database and API gaps.
- Produce an implementation plan.
- Identify risks and dependencies.

## Stage 1 — Backend and pipeline integration

- Complete the FastAPI structure.
- Integrate the NAS execution pipeline.
- Integrate all supported algorithms.
- Integrate adaptive Meta-Search.
- Integrate dynamic switching.
- Integrate Search Doctor.
- Integrate Architecture Memory and surrogate evaluation.
- Integrate robustness and uncertainty.
- Implement persistent experiment records.
- Implement background execution.
- Add tests.

## Stage 2 — Real-world dataset and application

- Select and document the disaster dataset.
- Implement dataset preparation.
- Validate class labels.
- Establish reproducible splits.
- Configure target hardware.
- Configure the search space.
- Run a small pilot.
- Validate model export and inference.

## Stage 3 — React application foundation

- Establish design system.
- Create navigation.
- Build application shell.
- Build overview dashboard.
- Build experiment creation wizard.
- Integrate typed API client.
- Add all standard UI states.

## Stage 4 — Experiment workspace and Search Intelligence

- Live monitoring.
- Search convergence.
- Search Doctor.
- Strategy timeline.
- Controller decisions.
- Logs and failures.
- Experiment controls.

## Stage 5 — Architecture Intelligence

- Architecture visualizer.
- Evolution viewer.
- Architecture comparison.
- Architecture Zoo.
- Pareto Explorer.
- Model export.

## Stage 6 ? Integrated React research analytics

- Per-run strategy comparisons.
- Adaptive and surrogate analysis.
- Robustness and calibration views.
- Experiment detail and observed Pareto set.
- Downloadable JSON and CSV research reports.


# PART 18 — COMPLETION CRITERIA

Phase 5 is complete only when the following are demonstrably working.

## Real-world application

- [ ] A real disaster-image dataset is prepared and validated.
- [ ] Classes and labels are documented.
- [ ] Reproducible train/validation/test splits exist.
- [ ] Hardware and resource constraints are defined.
- [ ] Baseline architecture searches run.
- [ ] Adaptive Meta-Search experiments run.
- [ ] Best discovered architectures are evaluated.
- [ ] Robustness is measured.
- [ ] A selected model is exported.
- [ ] Inference is demonstrated on unseen test images.

## Pipeline

- [ ] All supported search algorithms use the common evaluation engine.
- [ ] Meta-Search Controller is integrated.
- [ ] Dynamic strategy switching is integrated.
- [ ] Search Doctor is integrated.
- [ ] Architecture Memory is integrated.
- [ ] Surrogate-assisted evaluation is integrated.
- [ ] Robustness and uncertainty are integrated.
- [ ] Experiment metadata is preserved.
- [ ] End-to-end tests pass.

## Backend

- [ ] Dataset APIs work.
- [ ] Experiment creation and configuration validation work.
- [ ] Experiment status tracking works.
- [ ] Architecture retrieval works.
- [ ] Search configuration APIs work.
- [ ] Meta-Search APIs work.
- [ ] Pareto retrieval works.
- [ ] Model export works.
- [ ] Experiment history works.
- [ ] Background execution and cancellation work.
- [ ] API documentation is available.

## React application

- [ ] Premium application shell exists.
- [ ] Overview dashboard works.
- [ ] Experiment wizard works.
- [ ] Experiment workspace works.
- [ ] Search monitoring works.
- [ ] Adaptive strategy decisions are visible.
- [ ] Search Doctor diagnostics are visible.
- [ ] Architecture visualizer works.
- [ ] Evolution viewer works.
- [ ] Pareto Explorer works.
- [ ] Architecture Zoo works.
- [ ] Selected models can be exported.

## Integrated research analytics

- [x] Research analytics use the same React application and FastAPI session.
- [x] Algorithm comparisons show per-run accuracy/loss and reproducibility fields.
- [x] Adaptive, surrogate, robustness, and calibration analyses are integrated.
- [x] Experiment details include the observed Pareto set.
- [x] Experiment JSON and evaluation CSV reports can be downloaded.


## Research and reproducibility

- [ ] Baseline and adaptive experiments are recorded.
- [ ] Multiple seeds are used where planned.
- [ ] Ablation studies are conducted where feasible.
- [ ] Statistical analysis is documented.
- [ ] Result tables and plots are generated.
- [ ] Limitations and negative results are reported.
- [ ] Experiments can be reproduced from stored configurations.

## Deployment

- [ ] React is Vercel-ready.
- [ ] FastAPI is Render-ready.
- [x] Research analytics are part of the React application.
- [ ] PostgreSQL is Supabase-ready.
- [ ] External compute integration is documented.
- [ ] Persistent artifact storage is configured.
- [x] Native Python/Node startup remains available; Docker Compose is an optional local run mode.

---

# PART 19 — FINAL DELIVERABLE

At the end of Phase 5, provide a detailed implementation report.

Include:

1. Final repository structure.
2. Final system architecture.
3. Features implemented.
4. Features partially implemented.
5. Features not implemented.
6. Database changes.
7. API endpoint inventory.
8. Unified React page inventory.
9. Test results.
11. Real-world dataset details.
12. Experimental configurations.
13. Baseline versus adaptive results.
14. Ablation results.
15. Pareto-front results.
16. Best discovered architectures.
17. Model export results.
18. Inference demonstration results.
19. Deployment readiness.
20. Known limitations.
21. Recommended future improvements.

Provide exact commands for running:

- Backend.
- React frontend.
- Tests.
- Local NAS worker.

Do not claim deployment unless it has actually been performed and verified.

Do not invent metrics, screenshots, model files, dataset counts, or experimental results.

# FINAL INSTRUCTION

Build EVOLVE-NET as a serious, premium research platform.

The application must make advanced Neural Architecture Search accessible through a clear and intuitive interface without sacrificing technical depth.

The React application should feel like a polished commercial research product.

The FastAPI backend should act as the central integration layer.

The NAS engine must remain the actual computational and research foundation.

Prioritize correctness, reproducibility, usability, maintainability, and visual quality over superficial feature count.

Begin with Stage 0: inspect the repository and produce the Phase 5 audit and implementation plan.

Do not immediately rewrite the repository or implement everything in one pass.

Preserve working functionality, implement incrementally, test continuously, and report honestly.

The project name is EVOLVE-NET. Do not append any version number to the project name.
