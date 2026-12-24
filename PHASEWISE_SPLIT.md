# EVOLVE-NET — Phase-Wise Implementation Plan

## Target Technology Stack and Deployment Direction

The current target architecture uses one React application for both product workflows and research analytics, a FastAPI API, PostgreSQL in hosted setups, and a separate NAS compute worker. Optional Docker Compose support is provided for local use; native Python/Node commands remain supported. Hosted service setup, object storage, and production authentication still require external configuration.

- **Single application frontend:** React, TypeScript, Vite; deployed to Vercel. It hosts experiment management and integrated research analytics views.
- **Central backend:** Python, FastAPI on Render. The React application and compute worker use this API; only the backend accesses PostgreSQL.
- **Primary structured database:** PostgreSQL on Supabase, with migrations and shared data definitions.
- **NAS / search engine:** Existing Python and PyTorch implementation. Heavy jobs run on a local machine, Google Colab, Kaggle, or another compute environment, not in the browser app.
- **Research analysis:** Existing Python metrics and experiment records exposed through FastAPI and rendered in the React application.
- **Artifacts and datasets:** Hugging Face Hub or suitable object storage, accessed through backend-issued authorization or signed links. Small local development runs may continue using the filesystem.
- **Configuration and secrets:** Environment variables and each host's secret manager; no credentials in source or browser bundles.
- **Local development:** Normal Python virtual environments and Node.js package scripts, with Docker Compose available as an optional alternative.
- **Testing:** Python pytest, FastAPI TestClient, and frontend Vitest suites.
- **Version control:** Git.

| Component | Intended host | Intended role |
|---|---|---|
| React frontend | Vercel | User-facing product, experiment management, and research analytics |
| FastAPI backend | Render | Authenticated API, data access, orchestration and status |
| PostgreSQL | Supabase | Shared structured experiment and architecture records |
| Model/data artifacts | Hugging Face Hub or object storage | Durable artifacts independent of app filesystems |
| NAS execution | Local machine / Google Colab / Kaggle initially | Training and architecture search jobs |

### Architecture and deployment inspection — Stage 0 snapshot (2026-12-09)

- The repository currently contains the Phase 1-4 Python NAS engine, CLI, YAML configuration, JSON experiment storage, scripts, and tests. It has no frontend directory, Node package manifest, Streamlit entry point, FastAPI application/routes, PostgreSQL driver/ORM or migrations, or HTTP API.
- Existing experiment data can inform dashboard schemas: `ExperimentStore` reads local experiment JSON with evaluation, generation, lineage, status, and metrics; benchmark and Phase 4 scripts also write JSON reports. These are local Python/file interfaces, not network APIs that hosted dashboards can consume.
- The intended web architecture requires a central FastAPI service and versioned schemas before either hosted dashboard can use experiment data. Streamlit must call those APIs and must not connect to Supabase directly.
- Compute execution is currently synchronous in the local CLI. A remote design needs job submission, status/progress, cancellation/recovery policy, and a runner/worker agent on the selected training machine. Hosted API requests should not wait for NAS training.
- No container deployment files or container-based setup commands are part of this project. The Phase 5 request authorized local implementation; public platform deployments have not been performed and still require account setup, secrets, and user authorization.

---

## Overall Status - Phases 1-2 Complete; Phases 3-4 Implemented with Research Limits; Phase 5 Local Implementation Complete with Research and Hosting Limits

### Unified React dashboard direction (2026-12-09)

- React is the only dashboard and browser application. The former research views are consolidated into React routes: Overview, Research Analytics, Search Intelligence, Robustness/Calibration, experiment detail, Pareto exploration, and JSON/CSV downloads.
- The separate dashboard app, dependencies, and Docker service have been removed. FastAPI and the NAS algorithms remain shared; the compute worker runs as a separate service.
- Docker Compose starts React, the lightweight API, and a CUDA-enabled PyTorch compute worker by default so experiments can use the NVIDIA GPU. The first image build takes longer because the CUDA-enabled PyTorch wheel and runtime libraries are large.

### Optional Docker run mode (2026-12-09)

- Added separate images and Compose services for FastAPI, the compute worker, and the React frontend. The frontend is served as a static Vite build through Nginx; the quick-start API image does not install PyTorch.
- Docker is an optional local workflow. The default `docker compose up --build -d` brings up the API, React app, and CUDA-enabled PyTorch worker. Compose reserves an NVIDIA GPU for the worker. A full API image remains available when PyTorch-based inference is needed. Native Python and Node setup remains supported.
- SQLite and the existing host `data/`, `datasets/`, `artifacts/`, and `experiments/` directories are bind-mounted so data persists across container restarts. Dataset registration inside the container uses paths such as `/app/datasets/aiderv2`.
- Docker setup, the quick-start, and service URLs are documented in `README.md`. Windows requires Docker Desktop's WSL 2 backend for GPU passthrough; Linux requires NVIDIA Container Toolkit.
- **Docker CUDA verification (2026-12-09):** Rebuilt the default worker with PyTorch `2.15.0+cu134`, configured Compose GPU reservation, and restarted the full stack. Inside the running worker, `torch.cuda.is_available()` returned `True`; `torch.cuda.get_device_name(0)` reported NVIDIA GeForce RTX 5050 Laptop GPU; an actual tensor allocation and sum on `cuda:0` succeeded. Host driver: 617.42. First CUDA worker image build took about 20 minutes on this connection; subsequent starts reuse the image.

### Dashboard consolidation completion (2026-12-09)

- Integrated the former research dashboard's per-run accuracy/loss comparisons, adaptive and surrogate summaries, robustness/calibration table, experiment Pareto detail, and JSON/CSV exports into React routes.
- Removed the separate dashboard source, dependency manifests, and Compose service. `npm.cmd run build` succeeds; the existing large JavaScript chunk advisory remains.

### Historical Phase 5 Implementation Log (before dashboard consolidation)

- **Stage 0 audit complete:** Added `PHASE5_IMPLEMENTATION_AUDIT.md`. Confirmed that the repository has a local Python NAS CLI and JSON/JSONL records but no HTTP API, web frontends, relational database integration, authentication, or remote job system. No prior schema/migrations or Docker files exist.
- **Initial implementation plan:** Add a modular FastAPI and SQL persistence boundary around the existing runner; preserve local JSON outputs and algorithms; add a secure external-worker protocol; add separate clients that consume the same APIs; validate on a documented disaster dataset; then document exactly what can and cannot be deployed without external account credentials.
- **Hosting status:** The intended Vercel/Render/Supabase deployment requires external account configuration and must not be claimed before it is actually performed.
- **Stage 1 API and persistence:** Added FastAPI routes, bearer/Supabase token validation, worker-token authentication, SQLAlchemy records, SQLite local development, PostgreSQL URL support, and an initial Alembic migration. Dataset and experiment APIs, compact result summaries, progress, cancellation, owner-scoped architecture catalog, Pareto, analytics, artifact upload/download, and inference routes are present.
- **Stage 2 compute integration:** Added the external polling worker and callbacks into the existing NAS runner. Jobs run outside the API process and use the existing engine. The API detects expired worker leases (one-hour default, configurable) and allows retrying failed/cancelled jobs. Progress posts refresh the heartbeat; interrupted optimizer state is not restored exactly when a job is retried.
- **Initial Stage 3 interfaces:** Added the React/Vite application and API-only research dashboard. The React UI now follows the supplied experiment-builder reference with a teal/orange palette, guided setup header, and persistent light/dark mode. Frontend bundle currently triggers the standard >500 KB chunk-size advisory.
- **Stage 4 disaster data:** Downloaded all three AIDERv2 official archives from Zenodo and verified their MD5 checksums. The dataset audit found 16,723 images, four classes, partitions Train=13,399 / Val=1,670 / Test=1,654, zero corrupt images, class imbalance ratio 2.108, and 12 exact-duplicate groups crossing partitions. Inspection found and addressed redundant split-name wrappers inside ZIPs; the downloader flattens them into the expected class-folder layout. Dataset source counts: Earthquake=2,405, Fire=4,384, Flood=5,070, Normal=4,864.
- **Stage 5 end-to-end pilot:** Passed a two-candidate, one-epoch random-search job through API submission, worker claim, existing PyTorch NAS engine, progress reporting, artifact upload, result persistence, and API retrieval. It used official splits and CUDA on NVIDIA GeForce RTX 5050 Laptop GPU (CUDA 13.4 / PyTorch 2.15.0+cu134). Final held-out test accuracy was 0.5979 over 1,654 images; this small pilot establishes workflow operation only, not model quality. Measured peak CUDA allocated memory was 1,082,368 bytes. JSON report: `experiments/phase5-aiderv2-pilot/ae313f1e-bd92-46ab-b532-20eb3d0310b6.json` (local generated artifacts are gitignored).
- **Validation:** Full suite: `python -m pytest -q` → 70 passed; React API helper tests → 3 passed. API lifecycle regression covers inspect/register, owner authorization, worker claim/progress/completion, architecture persistence, and Pareto retrieval. The lazy image-folder reader retains PyTorch tensor labels and on-demand legacy `.tensors` access. `npm run build`, Python `compileall`, Streamlit AppTest, and a clean SQLite Alembic migration all pass. Warnings: one Starlette/httpx deprecation and one frontend chunk-size advisory.
- **Local run/deployment docs (initial Phase 5 closeout):** Added Python/Node setup, API, worker and Streamlit commands, env placeholders, migration command, dataset prep, and security/deployment caveats to `README.md`. Optional Docker support was added later as a separate local run mode.
- **Phase 5 controlled comparison:** Ran all five supported strategies against the same duplicate-cleaned official AIDERv2 partitions, with seeds 11/22/33, two evaluations per seed, one epoch and a ten-batch train/validation cap. Final test evaluation used the complete 1,654-image official test set. All 15 runs completed on CUDA; mean test accuracy ± standard deviation was Random Search 0.325 ± 0.056, Genetic Algorithm 0.289 ± 0.043, Hill Climbing 0.338 ± 0.065, Simulated Annealing 0.338 ± 0.065, and NSGA-II 0.325 ± 0.056. These very small, capped runs validate the shared comparison pipeline only; they do not establish a winning strategy. Aggregate JSON and comparison/Pareto/convergence plots are in `experiments/phase5-aiderv2-study-capped/benchmark_20261209T145906Z_b6e79994/`.
- **Robustness, calibration, and export:** A two-candidate AIDERv2 API/worker job measured the configured corruption suite and calibration/shift uncertainty after model selection, exported PyTorch and ONNX artifacts, and saved reliability-diagram data. The ONNX graph passed `onnx.checker`; ONNX Runtime is not installed, so runtime parity was not asserted. Its clean test accuracy was 0.325 and mean corruption accuracy 0.318 (one short pilot). Report: `experiments/phase5-aiderv2-pilot/7688a322-b27c-4bc0-96f9-3880c098d8ac.json`.
- **Unseen-image inference:** The API inference route returned a four-class prediction for an official AIDERv2 test image and saved it to `experiments/phase5-aiderv2-pilot/unseen-test-inference.json`. It explicitly labels softmax outputs as uncalibrated raw scores.
- **Adaptive API run:** A 15-evaluation adaptive-worker run completed on AIDERv2 and was persisted through the retry API after fixing strict JSON encoding and duplicate-genome architecture persistence. The trained controller selected Genetic Algorithm initially and again at its checkpoint, so there was no strategy switch. Best validation accuracy was 0.379 and final test accuracy was 0.343 over all 1,654 test images. This is a one-seed, capped pilot and does not establish switching benefit. Checkpoint scheduling now counts evaluated candidates and excludes `not_evaluated` population entries; a regression test covers this case. The stored API record is `experiments/phase5-aiderv2-pilot/56787fd0-92bb-4d6f-b2bf-8ac1aa976710.json`.
- **React completion:** Experiment workspace now exposes PyTorch and ONNX downloads when available, retry for failed/cancelled jobs, and selected-model training/validation curves. The Pareto view supports measured accuracy, latency, model size, CUDA memory, and FLOPs axes.
- **Latest verification:** Full `.venv` Python suite: 74 passed (one Starlette/httpx deprecation warning). Frontend Vitest: 3 passed. Production Vite build succeeded with a 752 KB minified-chunk advisory. A fresh SQLite Alembic migration and API/worker AIDERv2 runs succeeded.

- **Phase 1:** NAS foundation, architecture representation, model generation, training, and evaluation.
- **Phase 2:** Multiple search algorithms, multi-objective optimization, and hardware-aware evaluation.
- **Phase 3:** Adaptive Meta-Search Controller, dynamic strategy switching, and Search Doctor.
- **Phase 4:** Architecture Memory, surrogate models, clustering, knowledge reuse, and robustness intelligence.
- **Phase 5:** Real-world application, research dashboard, deployment, and final experimental evaluation.

Phases 1 and 2 are complete, including CPU and CUDA evaluation. Phase 3 code paths, benchmark execution, controller training, adaptive-run orchestration, and Search Doctor interventions are implemented. Research validation remains limited by sparse single-winner labels and weak held-out controller results. Phase 4 is implemented with the documented research limitations. Phase 5's local application, API, dashboards, worker integrations, real-data experiments, export, and inference are implemented and exercised. Public deployment, external managed-service configuration, and statistically stronger full-budget research remain open; the latest AIDERv2 benchmark is an intentionally capped pipeline validation.

### Phase 3 Progress Log

- **Repository assessment and scope:** Reused the genome, common strategy interface, search algorithms, objective evaluation, experiment runner/storage, and benchmark infrastructure. Phase 3 remains additive; no Phase 4/5 functionality was added.
- **Features and monitoring:** Stored versioned search-space features and per-evaluation state snapshots. Monitoring handles objective direction, best candidate metrics/cost, scalar progress, Pareto fronts, diversity, failures, and evaluation cost. Population statistics and complete algorithm-specific telemetry remain open.
- **Search Doctor:** Diagnoses stagnation, low diversity, invalid candidates, evaluation failures, high cost, weak progress per budget, variance, and resource errors. Recommendation-only is the default. Automatic mode supports diversity injection, GA mutation adjustment, and GA partial restart, with outcomes stored in experiment records. A real MNIST CPU smoke run executed two interventions; its low-diversity threshold was deliberately set to 1.1 to exercise the path and is not a suggested operating threshold.
- **Meta-search data and model:** The builder uses actual experiment records, averages strategy accuracy across seeds, preserves near ties, excludes multi-objective data without an agreed Pareto target, rejects budget overruns/unequal seed coverage, and groups all partitions by problem. Five candidate model families were evaluated and a KNN model was persisted and loaded for inference. The model's validation and held-out accuracy were both 0; this corpus does not support reliable generalization.
- **Initial strategy selection:** Manual, fixed-baseline, and learned-controller choices are available through the CLI; decisions and inference fallback are recorded. A model can be loaded before a search starts.
- **Dynamic switching:** Added a guarded segmented adaptive runner. It queries the controller with live search state, validates and transfers unique candidate genomes, preserves segment records, records transition reasons, and enforces the total evaluation budget. A mocked-controller integration test exercises an actual transition and transfer. In the real held-out two-seed comparison, the trained model chose Random Search at both checkpoints and made zero switches; switching benefit is not demonstrated. Adaptive and fixed arms use the same two-segment restart/transfer protocol and 15-evaluation budget.
- **Dependencies and docs:** Added scikit-learn to `requirements.txt`; controller preprocessing uses scikit-learn's `DictVectorizer` without a pandas dependency. README documents benchmark, training, adaptive-comparison, and Search Doctor commands and limitations.
- **Benchmark datasets:** Downloaded and MD5-verified the official Fashion-MNIST archives (60,000 training and 10,000 test images) and CIFAR-10 Python archive (50,000 training and 10,000 test images). Converted them to class-folder datasets at `datasets/fashion-mnist-folder`, `datasets/fashion-mnist-test-folder`, `datasets/cifar10-folder`, and `datasets/cifar10-test-folder`. Source URLs and checksums are in `datasets/phase3_dataset_sources.json`; dataset files are intentionally local/ignored by Git.
- **Benchmark matrix:** Added a versioned JSON problem format and 10 distinct configurations: six MNIST variants, two Fashion-MNIST variants, and two CIFAR-10 variants. The 200-key matrix completed across four scalar strategies and five seeds. An interrupted Hill Climbing run had a partial 3-evaluation segment before its resumed 8-evaluation segment; the recovered manifest flags the resulting 11/8 overrun. The dataset builder excludes that entire problem because seed coverage differs. NSGA-II has a separate multi-objective config.
- **Pilot:** Ran the requested one-problem × four-algorithm × two-seed pilot on the RTX 5050 Laptop GPU. All 8 logical runs completed; each used exactly 2/2 candidate evaluations, zero candidate failures, and saved two state snapshots. The same seed produced identical 58/22/20 train/validation/test counts across algorithms. Candidate training used one epoch and at most two batches. All best validation accuracies were 0.50; this deliberately tiny smoke pilot checks pipeline integrity only and supports no strategy-quality conclusion. Manifest: `experiments/phase3-pilot/phase3_benchmark.json`; eight underlying experiment JSON records are in `experiments/phase3-pilot/run_records/`.
- **Resume check:** Re-ran the completed pilot with `--resume`; it remained eight completed logical runs/eight experiment records, with one segment per run and no completed run duplicated. An interrupted logical run resumes with only its remaining evaluation allowance in a new seeded segment, preserving its split seed and existing segment records; algorithm-internal population/temperature state is not restored exactly.
- **Meta-data pilot check:** Built `experiments/phase3-pilot/meta_search_dataset.json` from the eight actual pilot records. It has one problem row and labels all four strategies as tied at mean validation accuracy 0.50. This validates record conversion while confirming there is not enough cross-problem variation to train a controller.
- **Adaptive and Doctor experiments:** The matched held-out comparison used two seeds and 15 evaluations per strategy. Adaptive mean accuracy was 0.381 ± 0.027, matching fixed Random Search (the model's recommendation); GA scored 0.356 ± 0.062, Hill Climbing 0.200 ± 0.000, and Simulated Annealing 0.206 ± 0.009. The model made no transition. Search Doctor automatic mode completed a four-evaluation MNIST CPU smoke run and logged two diversity injections; the diagnostic threshold was intentionally raised to force a path-level check.
- **Verification:** `python -m compileall -q backend scripts` succeeds. `python -m pytest -q tests` reports 57 passed, 2 skipped, and one third-party deprecation warning. The Phase 3 suite has 13 tests, including mocked adaptive execution with a transition, candidate transfer, and exact total budget accounting. Matrix, controller, held-out comparison, and Search Doctor records are saved locally under the Git-ignored `experiments/phase3-full/` directory.
- **Remaining Phase 3 work:** Increase the number of independent, label-informative problems; improve controller held-out results before relying on recommendations; demonstrate a transition made by a trained controller on held-out real search; add population and algorithm-specific telemetry and broader memory/class-distribution features; and measure Search Doctor intervention benefit across seeds. Phase 3 code paths are implemented, but evidence is not strong enough for a positive research conclusion.

### Phase 2 Progress Log

- **Requirements reviewed:** `PHASE_2.md` was checked against the repository before implementation. At that point the code had a standalone Genetic Algorithm, evaluator callback, metric profiling, and shared experiment JSON storage, but no common strategy contract, alternate algorithms, or Pareto utilities.
- **Implemented:** Shared search and selection-policy contracts; Genetic Algorithm, Random Search, Hill Climbing, Simulated Annealing, and NSGA-II; configurable objectives, scalar normalization, constraints, Pareto tracking, optional Gaussian-noise robustness accuracy, controlled benchmark execution, result aggregation, and self-contained SVG/HTML plots.
- **Real-data comparison:** Used 10,000 balanced MNIST training images (1,000 per digit), one stratified split per seed, five algorithms, four-candidate caps, and seeds 101 and 102. Training was limited to one epoch and ten 128-image batches per candidate to keep this CPU pilot short. All 10 runs completed and used four candidate evaluations each. Record: `experiments/phase2-mnist-10k/benchmark_20261204T140701Z_32deb0b2/benchmark.json`; plots are beside it in `plots/`.
- **Pilot results:** Mean best validation accuracy by algorithm: Random Search 0.119, Genetic Algorithm 0.120, Hill Climbing 0.101, Simulated Annealing 0.100, NSGA-II representative 0.145. Mean final test accuracy ranged from 0.099 to 0.140. These near-chance scores show the short training cap is insufficient for model-quality conclusions; no strategy superiority is claimed. Each algorithm's mean search duration, standard deviation, validation loss, unique-architecture ratio, Pareto size, and shared-reference 2-D hypervolume are in the aggregate JSON.
- **NSGA-II benchmark validation:** Ran the optimizer on ZDT1 with population 40, 60 generations, 10 decision variables, seed 7. Hypervolume improved from 0 at generation 0 to 0.847 against reference point [1.1, 1.1]; final mean g was 1.023. The deterministic convergence test is part of the suite.
- **Robustness metric:** Optional validation accuracy under seeded additive Gaussian pixel noise (sigma 0.1, clipped to [0,1]); the noise protocol and score are saved with each run. This measures one corruption type, not adversarial/general robustness.
- **Automated verification:** Latest system-Python `python -m pytest -q`: 44 passed, 2 skipped, one third-party pytest deprecation warning. That interpreter has CPU-only PyTorch. The project's `.venv` has CUDA PyTorch but not pytest, so CUDA was verified with direct asserted evaluation and an end-to-end experiment instead of the pytest runner.
- **CUDA verification:** Project `.venv`: PyTorch `2.15.0+cu134`, NVIDIA GeForce RTX 5050 Laptop GPU, driver `617.42`, 8151 MiB reported device memory. `evaluate_model` successfully measured 10 CUDA inference repetitions, median latency 0.128 ms, peak allocated memory 1,050,624 bytes and peak reserved memory 2,097,152 bytes. An end-to-end CUDA Random Search run also completed two candidate evaluations; record: `experiments/phase2-cuda-verification/exp_20261205T050313Z_7ebec454.json`.
- **Remaining hardware limitation:** CUDA inference and peak memory are now verified. CPU process-memory measurement is not implemented; CUDA-specific pytest invocation remains to be run after pytest is installed in `.venv`.
- **A* decision:** A* is not included. Architecture edits form a possible graph, but no useful or admissible heuristic for validation performance is available, so A* would not be a meaningful search baseline here.
- **Current status:** Phase 2 acceptance work is complete for the implemented CPU and CUDA workflows.

### Phase 1 Progress Log

- **Repository inspection:** Complete. The repository initially contained the project planning documents only.
- **Implementation:** Complete. Added configuration, residual skip blocks, stratified data handling, training/checkpointing, evaluation, Genetic Algorithm controls, experiment retrieval, and the CLI workflow.
- **Automated verification:** `python -m pytest -q` passed: 24 passed, 1 skipped (CUDA unavailable), with one third-party pytest deprecation warning. Coverage includes unit, integration, failure, budget, storage, and end-to-end cases.
- **Real-data experiment:** Complete. Ran a 48-image, two-class MNIST folder subset on CPU for two generations; three candidates were evaluated and all checkpoints, validation/profiling records, final test metrics, generation best genomes, and the final best architecture were saved. Full split counts were consumed.
- **Hardware limitation:** CUDA is unavailable in this environment. CPU memory metrics were verified as unavailable; peak CUDA allocation/reservation behavior remains unverified on a CUDA device.
- **Phase status:** Phase 1 acceptance criteria are complete for the verified CPU workflow. CUDA-specific memory reporting is implemented but its measurement path was not exercised because no CUDA device is available.

### Phase 1 Fixes and Completion Request

| # | Requested fix | Status and evidence |
|---|---|---|
| 1 | Image-folder loading and Pillow dependency | Implemented; PNG, JPEG, BMP, and WebP loading, resizing, empty folders, missing paths, and invalid images covered by tests. |
| 2 | Reproducible stratified splits | Implemented; class proportions, determinism, disjointness, invalid fractions, and sparse classes covered by tests. |
| 3 | FLOPs/MACs profiling | Implemented as Conv2d/Linear module-hook estimates; FLOPs use 2 per MAC and excluded operations are documented. |
| 4 | Peak CUDA memory | Implemented; CPU unavailable behavior tested. CUDA measurement branch not exercised because this machine has no CUDA. |
| 5 | Full dataset by default | Implemented; omitted and zero batch caps process all examples, verified with image-folder experiment tests. |
| 6 | Failed candidate handling | Implemented; errors are recorded, failed fitness is negative infinity, search continues, and all-failure exit is tested. |
| 7 | Architecture mutation operators | Implemented for channels, kernels/padding, activation, dropout, dense widths, and add/remove convolution blocks; offspring validity tested. |
| 8 | Automated tests | Added; latest result: 24 passed, 1 CUDA-only skip. |
| 9 | Real image-folder experiment | Complete; MNIST subset run below. |

#### Real image-folder run record

- Dataset: MNIST training split, first 24 examples each for digits `0` and `1`, converted to 32×32 RGB class folders; 48 images total. The experiment's 8-image test split is drawn from this subset, not from MNIST's official test set.
- Command: `python -m backend.app.main --config configs/phase1_demo.yaml --dataset datasets/mnist-folder --output experiments/phase1-complete --population 2 --generations 2 --epochs 1 --batch-size 8 --device cpu`
- Result: completed 3 candidate evaluations over two generations; train/validation/test counts 32/8/8. Each candidate trained on all 32 train samples and validated on all 8 validation samples; final test evaluated all 8 samples. All three checkpoints, two generation-best genomes, and the selected architecture file exist. `--inspect-best` retrieved its genome, metrics, and checkpoint.
- Recorded best validation accuracy: 0.5; test accuracy: 0.5. These numbers are not meaningful performance evidence for such a small subset.
- Experiment record: `experiments/phase1-complete/exp_20261129T175227Z_3bbc002d.json`.

---

# Phase 1 — NAS Foundation and Architecture Evaluation Engine

## Objective

Build the core Neural Architecture Search engine that can generate neural network architectures, convert them into executable PyTorch models, train them, evaluate their performance, and evolve them using an initial search algorithm.

The Phase 1 deliverable is a working NAS pipeline that can automatically discover and evaluate neural network architectures without requiring manual model design.

### 1.1 Repository and Project Structure

- [x] Initialize the project repository.
- [x] Create the Python backend project structure.
- [x] Configure a Python virtual environment.
- [x] Configure dependency management and a requirements file or `pyproject.toml`.
- [x] Configure environment variables and `.env.example`.
- [x] Create `.gitignore` for datasets, model checkpoints, logs, secrets, and generated artifacts.
- [x] Configure application settings and centralized configuration loading.
- [x] Create separate modules for architecture representation, generation, training, evaluation, and search.
- [x] Establish a consistent naming convention for architectures, experiments, and checkpoints.
- [x] Add basic logging and error handling.
- [x] Configure random seeds for reproducible experiments.

### 1.2 Dataset Management

- [x] Implement dataset loading using PyTorch Dataset and DataLoader.
- [x] Support image classification datasets.
- [x] Support dataset metadata such as number of classes, input dimensions, and sample count.
- [x] Implement train, validation, and test splitting.
- [x] Ensure the test set is not used for architecture selection.
- [x] Implement basic image preprocessing and normalization.
- [x] Add configurable data augmentation.
- [x] Support batch size configuration.
- [x] Add dataset validation for missing labels, invalid images, and inconsistent dimensions.
- [x] Create a dataset configuration format.
- [x] Implement a small benchmark dataset for initial development.
- [x] Record dataset configuration and split information for each experiment.

### 1.3 Architecture Genome and Graph Representation

- [x] Define the architecture genome format.
- [x] Represent neural networks as a sequence or directed graph of layers.
- [x] Define supported layer types.
- [x] Define configurable layer parameters.
- [x] Support convolutional layers.
- [x] Support fully connected layers.
- [x] Support pooling layers.
- [x] Support normalization layers.
- [x] Support activation functions.
- [x] Support dropout.
- [x] Support skip connections where valid.
- [x] Define input and output tensor specifications.
- [x] Define architecture constraints such as maximum depth and width.
- [x] Implement genome serialization and deserialization.
- [x] Implement architecture validation.
- [x] Reject invalid architectures before training.
- [x] Create a stable architecture ID based on the genome or canonical representation.

### 1.4 Architecture Generator

- [x] Implement random architecture generation.
- [x] Generate architectures within the defined search space.
- [x] Enforce minimum and maximum network depth.
- [x] Enforce layer parameter limits.
- [x] Ensure tensor dimensions remain valid.
- [x] Generate architectures compatible with the selected task.
- [x] Support configurable search-space constraints.
- [x] Generate an initial population of candidate architectures.
- [x] Store generated genomes and their configuration.
- [x] Test generation across multiple random seeds.

### 1.5 PyTorch Architecture Builder

- [x] Implement a genome-to-PyTorch model converter.
- [x] Convert each supported genome operation into a PyTorch module.
- [x] Construct the model dynamically.
- [x] Validate tensor shapes during model construction.
- [x] Support forward propagation.
- [x] Support variable input dimensions where the selected architecture permits.
- [x] Validate output dimensions against the task.
- [x] Add parameter-count calculation.
- [x] Add model summary generation.
- [x] Test generated models with random input tensors.
- [x] Ensure invalid genomes fail with useful error messages.

### 1.6 Training Engine

- [x] Implement a configurable model training loop.
- [x] Support classification loss functions.
- [x] Support configurable optimizers.
- [x] Support learning-rate configuration.
- [x] Implement validation after training epochs.
- [x] Implement early stopping.
- [x] Save model checkpoints.
- [x] Save optimizer and training state when required.
- [x] Record training and validation loss.
- [x] Record training and validation accuracy.
- [x] Implement configurable epoch and batch limits.
- [x] Support training on CPU and available CUDA devices.
- [x] Handle out-of-memory errors and failed candidate evaluations.
- [x] Implement a consistent training configuration for fair candidate comparisons.

### 1.7 Architecture Evaluation Engine

- [x] Evaluate validation accuracy.
- [x] Evaluate validation loss.
- [x] Calculate parameter count.
- [x] Calculate model size.
- [x] Estimate FLOPs or MACs.
- [x] Measure inference latency.
- [x] Measure peak memory usage where supported.
- [x] Record training duration.
- [x] Record evaluation failures.
- [x] Separate measured hardware metrics from theoretical estimates.
- [x] Store evaluation results with the architecture genome.
- [x] Implement a common architecture evaluation interface.
- [x] Add configurable evaluation budgets.

### 1.8 Genetic Algorithm — Initial Search Strategy

- [x] Define the population representation.
- [x] Implement initial population creation.
- [x] Implement fitness assignment.
- [x] Implement parent selection.
- [x] Implement architecture mutation.
- [x] Implement architecture crossover.
- [x] Implement offspring generation.
- [x] Implement replacement and survivor selection.
- [x] Preserve the best candidate using elitism.
- [x] Track population diversity.
- [x] Track best and average fitness.
- [x] Track generation number and evaluation count.
- [x] Implement configurable population size.
- [x] Implement configurable mutation and crossover rates.
- [x] Save the best architecture after each generation.
- [x] Implement search termination conditions.

### 1.9 Experiment Storage and Reproducibility

- [x] Define an experiment record.
- [x] Store experiment configuration.
- [x] Store dataset information and split configuration.
- [x] Store architecture genomes.
- [x] Store training configurations.
- [x] Store evaluation metrics.
- [x] Store search algorithm and random seed.
- [x] Store architecture lineage.
- [x] Store checkpoint paths.
- [x] Implement experiment retrieval.
- [x] Implement experiment status tracking.
- [x] Record failed and interrupted experiments.
- [x] Ensure repeated experiment IDs cannot overwrite unrelated results.

### Phase 1 Completion Criteria

- [x] A dataset can be loaded and validated.
- [x] The architecture generator produces valid candidate genomes.
- [x] The PyTorch builder converts genomes into executable models.
- [x] Generated models can be trained and evaluated.
- [x] Accuracy, parameter count, model size, and latency can be recorded.
- [x] The Genetic Algorithm can evolve a population across multiple generations.
- [x] The best candidate can be saved and retrieved.
- [x] An end-to-end NAS experiment runs without manually defining the neural network architecture.

---

# Phase 2 — Multi-Strategy Search and Hardware-Aware Optimization

## Objective

Extend the NAS engine to support multiple architecture-search algorithms and compare them under controlled evaluation budgets.

Introduce multi-objective optimization so EVOLVE-NET can discover architectures that balance predictive performance, computational cost, memory, and robustness rather than optimizing accuracy alone.

### 2.1 Common Search Algorithm Interface

- [x] Define a common interface for search algorithms.
- [x] Standardize candidate initialization.
- [x] Standardize candidate evaluation requests.
- [x] Standardize search-state reporting.
- [x] Standardize generation or iteration tracking.
- [x] Standardize candidate selection and replacement.
- [x] Standardize algorithm configuration.
- [x] Standardize search termination.
- [x] Ensure all algorithms can use the same architecture evaluator.
- [x] Ensure all algorithms can share experiment logging and architecture storage.

### 2.2 Random Search Baseline

- [x] Implement Random Search.
- [x] Generate candidates independently from the search space.
- [x] Evaluate candidates using the shared evaluation engine.
- [x] Track the best candidate.
- [x] Track total evaluation cost.
- [x] Use Random Search as a baseline for measuring the value of more advanced strategies.

### 2.3 Hill Climbing

- [x] Implement Hill Climbing.
- [x] Define local architecture modifications.
- [x] Generate neighboring architectures.
- [x] Evaluate neighboring candidates.
- [x] Accept improvements according to the selected objective.
- [x] Implement configurable restart behavior.
- [x] Track local-search progress.
- [x] Detect repeated failure to improve.
- [x] Compare Hill Climbing against Random Search and Genetic Algorithm.

### 2.4 Simulated Annealing

- [x] Implement Simulated Annealing.
- [x] Define architecture neighborhood operations.
- [x] Implement an acceptance rule for improved candidates.
- [x] Implement probabilistic acceptance of worse candidates.
- [x] Define the temperature schedule.
- [x] Configure initial and final temperatures.
- [x] Configure cooling rate.
- [x] Track accepted and rejected candidates.
- [x] Track temperature and search progress.
- [x] Compare Simulated Annealing against other search algorithms.

### 2.5 NSGA-II Multi-Objective Search

- [x] Integrate pymoo or implement the required NSGA-II components.
- [x] Define architecture candidates as multi-objective individuals.
- [x] Implement non-dominated sorting.
- [x] Implement crowding-distance calculation.
- [x] Implement multi-objective survivor selection.
- [x] Preserve diverse non-dominated architectures.
- [x] Track Pareto-front evolution.
- [x] Store objective values for each candidate.
- [x] Validate NSGA-II using known multi-objective test functions before NAS experiments.

### 2.6 Multi-Objective Fitness System

- [x] Define accuracy as a maximization objective.
- [x] Define latency as a minimization objective.
- [x] Define model size as a minimization objective.
- [x] Define memory usage as a minimization objective.
- [x] Define FLOPs or MACs as a minimization objective.
- [x] Define robustness as an optional objective.
- [x] Support configurable objective combinations.
- [x] Normalize metrics where required for scalar fitness.
- [x] Support constraint-based candidate rejection.
- [x] Avoid treating theoretical FLOPs as equivalent to measured latency.
- [x] Implement Pareto dominance comparison.
- [x] Implement Pareto-front extraction.
- [x] Implement configurable scalar fitness for single-objective baselines.

### 2.7 Hardware-Aware Evaluation

- [x] Define target hardware configuration.
- [x] Record CPU or GPU model.
- [x] Record available device memory where supported.
- [x] Record framework and runtime versions.
- [x] Implement consistent inference benchmarking.
- [x] Include warm-up iterations before latency measurement.
- [x] Measure latency over repeated runs.
- [x] Record latency statistics such as median and percentile values.
- [x] Measure peak inference memory where supported.
- [x] Support CPU evaluation.
- [x] Support CUDA evaluation where available.
- [x] Add target-device evaluation configuration.
- [x] Reject or penalize candidates exceeding hardware constraints.
- [x] Record the difference between proxy metrics and actual device measurements.

### 2.8 Search Algorithm Benchmarking

- [x] Create a common benchmark dataset and search space.
- [x] Use comparable evaluation budgets across algorithms.
- [x] Use multiple random seeds.
- [x] Compare Random Search, Genetic Algorithm, Hill Climbing, Simulated Annealing, and NSGA-II.
- [x] Compare best validation performance.
- [x] Compare convergence speed.
- [x] Compare evaluation cost.
- [x] Compare architecture diversity.
- [x] Compare Pareto-front quality.
- [x] Store benchmark results.
- [x] Generate algorithm comparison plots.
- [x] Investigate A* only if a meaningful architecture graph and admissible or useful heuristic can be defined.
- [x] Do not force A* into the system if architecture search cannot be formulated as a meaningful graph-search problem.

### Phase 2 Completion Criteria

- [x] All supported algorithms use the common search interface.
- [x] Random Search, Genetic Algorithm, Hill Climbing, and Simulated Annealing can run independently.
- [x] NSGA-II can optimize multiple objectives.
- [x] EVOLVE-NET can generate and display a Pareto frontier.
- [x] Hardware metrics are recorded consistently.
- [x] Search algorithms can be compared under controlled budgets.
- [x] Results are stored and reproducible across multiple seeds.

---

# Phase 3 — Adaptive Meta-Search and Dynamic Strategy Switching

## Objective

Develop the central research contribution of EVOLVE-NET 2.0: a learned Meta-Search Controller that predicts which architecture-search strategy is appropriate and can switch strategies during an ongoing search.

The controller must learn from experimental data rather than rely on manually hardcoded rules.

### 3.1 Search-Space Feature Extraction

- [x] Define measurable search-space characteristics (versioned vector with units by field names; unknown configuration count is `null`).
- [x] Extract number of available layer types.
- [x] Extract architecture depth and width limits.
- [x] Extract the number of possible architecture configurations where estimable (currently explicitly unknown for conditional CNN space).
- [x] Extract connection and skip-connection constraints.
- [x] Extract parameter and computation limits when configured.
- [x] Extract dataset size and task characteristics where available.
- [x] Extract objective count and constraint complexity.
- [x] Extract target hardware characteristics (system memory remains unknown where not available).
- [x] Store search-space feature vectors with each experiment.

### 3.2 Live Search-State Monitoring

- [x] Track current best objective-aware fitness and preserve multi-objective Pareto state.
- [ ] Track average population fitness.
- [x] Track fitness improvement over recent evaluations.
- [x] Track architecture diversity using unique-genome ratio and pairwise layer/parameter distance.
- [ ] Track mutation and crossover outcomes.
- [x] Track candidate evaluation failures.
- [x] Track evaluation cost.
- [ ] Track algorithm-specific state.
- [x] Define a common search-state feature vector.
- [x] Update search-state features after candidate evaluations.
- [x] Store feature snapshots for controller training.

### 3.3 Meta-Search Training Dataset

- [x] Design ten controlled configurations across distinct dataset/search-space conditions.
- [x] Run multiple algorithms across ten controlled problem definitions and five seeds (one interrupted key exceeded its budget on resume; its problem is excluded from controller training).
- [x] Record strategy runs with shared budgets and identical per-seed data splits; exclude the affected unequal-coverage problem from labels.
- [x] Define the target label: mean validation accuracy per strategy across seeds, preserving near ties.
- [x] Include search-space features.
- [x] Include live search-state snapshots in benchmark outcomes.
- [x] Include algorithm performance history in prepared meta-search rows.
- [x] Include evaluation cost and convergence snapshots.
- [x] Keep future outcomes separate from the static features used for an initial decision.
- [x] Split training, validation, and test data by whole search problem.
- [x] Store versioned benchmark and meta-search dataset records with experiment metadata.

### 3.4 Meta-Search Controller

- [x] Define the controller input feature format.
- [x] Define the available search strategies.
- [x] Implement a simple baseline strategy selector.
- [x] Train candidate controller models on actual experiment data (results are weak; see progress log).
- [x] Evaluate Decision Tree, Random Forest, KNN, Logistic Regression, and Gradient Boosting.
- [x] Compare held-out controller performance and regret against fixed-strategy baselines.
- [x] Select a model using validation data (KNN; validation score/accuracy are near zero).
- [x] Save/load the controller with schema and dataset metadata; run inference.
- [x] Record controller decisions, feature context, and supported confidence scores.

### 3.5 Strategy Selection

- [x] Implement initial strategy selection before search begins, including trained-model inference, manual choice, and baseline.
- [x] Use search-space features as the controller input for initial selection.
- [x] Support controller-selected strategies (trained model available; generalization remains weak).
- [x] Support manual strategy selection for baseline experiments.
- [x] Record why a strategy was selected.
- [x] Track the performance of the selected strategy in the normal experiment record.
- [x] Prevent unsupported or unavailable strategies from being selected.
- [x] Define and record fallback behavior if controller inference fails.

### 3.6 Dynamic Strategy Switching

- [x] Define switching checkpoints, budget guards, confidence threshold, cooldown, and switch limit; connect these to adaptive execution.
- [x] Define a minimum number of evaluations between switching decisions.
- [x] Use live search-state features for switching decisions.
- [x] Preserve the best available candidates and full segment history when switching.
- [x] Transfer validated unique genomes and reevaluate them within the remaining budget.
- [x] Define population-format behavior through candidate-level transfer.
- [x] Prevent excessive strategy switching in the policy component.
- [x] Track strategy transitions and decision reasons (held-out model made zero switches).
- [x] Compare the segmented adaptive runner against fixed strategies with equal total budgets over two seeds.
- [x] Evaluate results and record the negative limitation: no real learned switch occurred, so switching benefit is not established.

### 3.7 Search Doctor

- [x] Implement a separate Search Doctor monitoring component.
- [x] Detect search stagnation.
- [x] Detect low architecture diversity.
- [x] Detect repeated invalid candidate generation.
- [x] Detect high evaluation failure rates.
- [x] Detect inefficient search behavior through cost and poor-progress diagnostics.
- [x] Generate diagnostic summaries with evidence and recommendations.
- [x] Support mutation-rate adjustment as a bounded intervention.
- [x] Recommend diversity injection.
- [x] Recommend strategy switching.
- [x] Recommend partial restart when justified.
- [x] Implement opt-in bounded diversity injection, mutation adjustment, and GA partial restart.
- [x] Log intervention requests, outcomes, and resulting experiment state.
- [x] Ensure Search Doctor diagnoses search behavior while the Meta-Search Controller selects strategies.

### 3.8 Adaptive Search Evaluation

- [x] Compare the learned adaptive runner against Random Search and all fixed strategies.
- [x] Compare against the fixed Random Search manual selector baseline.
- [x] Evaluate checkpoint decisions separately from initial selection.
- [x] Use identical total evaluation budgets (15) and two random seeds in the held-out comparison.
- [x] Record best validation accuracy, convergence histories, evaluation cost, and diversity in run records.
- [x] Test on a held-out search problem.
- [x] Record zero learned switches and poor held-out controller classification/regret results.
- [x] Document the initial research analysis and limits; more problems/seeds remain necessary for a conclusion.

### Phase 3 Completion Criteria

- [x] The controller is trained using actual search experiment data.
- [x] The controller can select a strategy before search begins.
- [x] The controller can reconsider strategy selection during search; the trained model kept its original strategy in the held-out trial.
- [x] Search state and switch/no-switch decisions are logged.
- [x] Search Doctor detects stagnation and low diversity.
- [x] Adaptive search is compared against fixed strategies using the same two-segment restart/transfer protocol and equal total budgets; no learned switch occurred in the held-out trial.
- [x] Generalization is evaluated on a held-out search problem, with poor results recorded.

---

# Phase 4 — Architecture Memory, Surrogate Intelligence and Robustness

## Phase 4 Implementation Log (2026-12-09)

- Added versioned JSONL Architecture Memory with genome identity, task/search/training data, actual and failed evaluations, deduplication, retrieval filters/ranking, lineage links, and Architecture Zoo query/compare/export APIs (`backend/app/nas/phase4_memory.py`). A bulk-import path handles historical corpora without repeated full-file rewrites.
- Added compatibility-checked memory initialization with an explicit derived-genome path for adapting a terminal classifier head to a new class count. The transformation is recorded in lineage; resource-constrained reuse of an adapted head is rejected until the derived architecture has measurements (`phase4_transfer.py`).
- Added experiment-trained Random Forest, Extra Trees, and Gradient Boosting regressors for validation accuracy/loss, measured latency, and CUDA memory. Training uses actual completed historical evaluations and grouped held-out architecture families; candidate predictions remain separate from measurements and are compared with direct results (`phase4_surrogate.py`). If the selected objective has no trained surrogate target, the runner falls back to direct evaluation. Periodic retraining is configurable.
- Added structural architecture clustering with K-Means model selection by silhouette score, actual-metric cluster summaries, and a PCA SVG. Added generated, validated challenging search scenarios (`phase4_clustering.py`, `phase4_adversary.py`).
- Added deterministic blur, noise, lighting, haze/smoke, contrast, and resolution perturbations; validation robustness metrics; validation-only temperature calibration, ECE/Brier/NLL/entropy reporting, shift uncertainty summaries, and reliability diagrams (`phase4_robustness.py`, `phase4_uncertainty.py`). Final-test robustness is stored after architecture selection.
- Wired optional memory reuse, surrogate candidate ranking, robustness, calibration, clustering, and model updates into the experiment runner and CLI. Added Phase 4 workflow and equal-budget transfer comparison scripts.
- Imported 266 Phase 3 experiment JSON files (2,330 candidate upserts), then bulk-imported Phase 4 comparisons into task-separated `experiments/phase4/architecture_memory_by_task.jsonl`. The final memory contains 1,599 architecture records and 2,502 actual evaluation records; the current surrogate table contains 8,866 actual target rows (8,482 unique target keys).
- Trained `experiments/phase4/surrogate/surrogate.joblib` with seed 31415 using task-separated records. Grouped held-out architecture-family metrics: validation accuracy MAE 0.02139 / R-squared 0.8825 (484 held out); validation loss MAE 0.00485 / R-squared 0.9998 (484); latency MAE 0.0001665 seconds / R-squared 0.8743 (484); peak CUDA memory MAE 240,645 bytes / R-squared 0.8886 (349). Robustness has 62 examples and 14 held out; R-squared is -2.677, so the runner marks it unreliable and directly evaluates candidates instead of ranking them from that estimate. These results describe this corpus, not new tasks or devices.
- Clustered 1,247 unique evaluated architectures and wrote cluster IDs back to task-separated Architecture Memory. K=2 had the best tested silhouette score (0.2309); report and SVG are under `experiments/phase4/clusters/`. This is modest feature-space separation, not proof of meaningful architecture families or improved search.
- A one-candidate end-to-end synthetic smoke run completed with surrogate ranking, direct training/evaluation, all nine corruption types at two severities, validation calibration, test robustness after selection, and memory persistence. It validates the wiring, not model quality.
- Equal-budget architecture reuse was compared on Fashion-MNIST against MNIST-source memory over seeds 42, 100, and 123; each arm used two actual evaluations per seed, identical splits, 30 images/class, one epoch, and a one-batch cap. Memory reuse accepted one MNIST architecture in each memory run. Paired best-validation-accuracy difference (memory minus scratch) averaged approximately 0.000, SD 0.040; per-seed differences were 0.00, +0.04, and -0.04. This is no demonstrated benefit at this scale. Report: `experiments/phase4/transfer-mnist-to-fashion/transfer_comparison.json`.
- Surrogate triage was compared against direct evaluation of the same six-candidate pools over three Fashion-MNIST seeds. It evaluated two instead of six per run (12 direct evaluations saved overall); paired best-validation-accuracy difference averaged -0.0267 (SD 0.0462), with per-seed values 0, 0, and -0.08. Triage took 2.42 seconds longer on average in this tiny CPU study (2.73s full vs 5.14s triage), so fewer trainings did not yield wall-clock savings here. Report: `experiments/phase4/surrogate-comparison/surrogate_comparison.json`.
- Accuracy-only and accuracy-plus-robustness NSGA-II runs were compared with equal eight-evaluation budgets, matched splits, nine perturbation types, and two severities across three Fashion-MNIST seeds. The paired best-validation-robustness difference was 0.000 for all seeds; this limited run showed no robustness-search improvement. Report: `experiments/phase4/robustness-comparison-budget8/robustness_comparison.json`.
- The adversary generated and completed five valid scenarios (large, irregular, tight-parameter, conflicting-objective, and low-budget), with zero failed candidate evaluations. With the Phase 3 controller enabled, it recommended Random Search in every scenario. These tiny runs stress validity and failure handling, not generalization. Report: `experiments/phase4/adversary/adversarial_report.json`.
- Added Phase 4 component tests for memory/lineage/retrieval, exact and derived transfer, deterministic corruptions, calibration, clustering, adversary validity, surrogate unseen-category inference/reliability fallback, and Zoo export/reconstruction. Final full regression suite: **66 passed, 2 skipped**.

### Phase 4 status

- [x] Core Phase 4 modules, runner/CLI hooks, workflow commands, and focused unit coverage are implemented.
- [x] Historical Phase 3 records imported; actual-data surrogate models trained and evaluated on grouped held-out architecture families.
- [x] Architecture clustering, corruption metrics, calibration, and synthetic end-to-end wiring exercised.
- [x] Run and document the three-seed MNIST-to-Fashion-MNIST transfer comparison.
- [x] Execute adversarial scenarios and record measured outcomes/controller limitations.
- [x] Compare accuracy-only search against robustness-aware search under equal splits and budgets.
- [x] Verify Architecture Zoo export/reconstruction and run the final full regression suite.
- [x] Report that Phase 4 comparisons are small and capped; they do not establish a general transfer, surrogate, controller, or robustness advantage.

## Objective

Introduce knowledge reuse and predictive intelligence so EVOLVE-NET can learn from previous architecture-search experiments, reduce expensive candidate evaluations, and discover architectures that remain reliable under changing input conditions.

### 4.1 Architecture Memory

- [x] Define the Architecture Memory data model.
- [x] Store architecture genomes.
- [x] Store dataset and task characteristics.
- [x] Store search-space features.
- [x] Store training configurations.
- [x] Store evaluation metrics.
- [x] Store architecture lineage.
- [x] Store successful and failed candidate evaluations.
- [x] Implement architecture retrieval.
- [x] Implement retrieval by task and search-space similarity.
- [x] Implement retrieval by performance and resource constraints.
- [x] Implement architecture deduplication.
- [x] Implement reusable architecture records.

### 4.2 Knowledge Reuse and Transfer

- [x] Retrieve useful architectures from previous experiments.
- [x] Initialize new populations using selected historical candidates.
- [ ] Reuse compatible architecture fragments; transfer currently reuses whole compatible genomes and supports derived classifier-head adaptation.
- [x] Define compatibility checks between search spaces.
- [x] Avoid reusing architectures that violate current constraints.
- [x] Evaluate transfer from related datasets.
- [x] Compare memory-assisted search against search from scratch.
- [x] Measure reduction in evaluation cost.
- [x] Measure performance improvement or degradation.
- [x] Record which historical knowledge contributed to each new experiment.

### 4.3 Surrogate Model

- [x] Define the surrogate-model input features.
- [x] Extract architecture structural features.
- [x] Include search-space and task features.
- [x] Train a model to predict validation performance.
- [x] Train a model to predict latency.
- [x] Train a model to predict memory usage.
- [x] Evaluate Random Forest and Gradient Boosting baselines.
- [x] Evaluate other suitable regression models.
- [x] Store surrogate predictions and prediction errors.
- [x] Implement candidate ranking using predicted metrics.
- [x] Prioritize candidates for expensive evaluation.
- [x] Define when candidates must be evaluated directly.
- [x] Periodically update the surrogate using new results.
- [x] Compare surrogate-assisted search against full evaluation.

### 4.4 Surrogate Reliability

- [x] Evaluate prediction error on held-out architectures.
- [x] Measure error across different search-space regions.
- [x] Detect unreliable predictions.
- [x] Avoid treating surrogate predictions as ground truth.
- [x] Track prediction uncertainty where supported.
- [x] Re-evaluate promising candidates using the real training engine.
- [x] Measure how surrogate error affects final architecture quality.
- [x] Record evaluation savings and quality tradeoffs.

### 4.5 Architecture Clustering

- [x] Define architecture feature vectors.
- [x] Include structural features such as depth, width, and layer distribution.
- [x] Include performance features where appropriate.
- [x] Implement K-Means clustering.
- [x] Determine suitable cluster counts using validation methods.
- [x] Visualize architecture clusters.
- [x] Identify high-performing architecture families.
- [x] Identify low-performing or resource-heavy families.
- [x] Use cluster information to support architecture retrieval.
- [x] Investigate whether clustering improves population diversity or search efficiency.

### 4.6 Architecture Adversary

- [x] Define valid challenging search scenarios.
- [x] Generate search spaces with difficult constraints.
- [x] Generate scenarios with large or irregular search spaces.
- [x] Generate scenarios with conflicting objectives.
- [x] Generate scenarios where common strategies may stagnate.
- [x] Generate scenarios with limited evaluation budgets.
- [x] Ensure adversarial scenarios remain valid and executable.
- [x] Use the scenarios to test controller generalization.
- [x] Measure adaptive search performance on these scenarios.
- [x] Record failure modes and controller limitations.

### 4.7 Robustness Evaluation

- [x] Define robustness evaluation datasets or transformations.
- [x] Evaluate blur and image noise.
- [x] Evaluate low-light conditions.
- [x] Evaluate haze or smoke where relevant.
- [x] Evaluate contrast and brightness changes.
- [x] Evaluate reduced image resolution.
- [x] Measure clean validation performance.
- [x] Measure performance under each perturbation.
- [x] Define a robustness metric.
- [x] Include robustness as an optional optimization objective.
- [x] Compare robustness-aware search against accuracy-only search.

### 4.8 Uncertainty and Calibration

- [x] Implement prediction confidence recording.
- [x] Evaluate calibration using suitable metrics.
- [x] Measure Expected Calibration Error where appropriate.
- [x] Evaluate reliability diagrams.
- [x] Investigate entropy-based uncertainty.
- [x] Investigate ensemble-based uncertainty.
- [x] Define uncertainty thresholds for prediction warnings.
- [x] Evaluate uncertain predictions on unfamiliar or shifted data.
- [x] Avoid treating raw softmax confidence as a calibrated probability.
- [x] Store uncertainty and calibration results with architecture evaluations.

### 4.9 Architecture Zoo and Lineage

- [x] Implement an Architecture Zoo.
- [x] Store discovered architectures with their metrics.
- [x] Store architecture genome and model configuration.
- [x] Store parent-child lineage.
- [x] Display architecture generation history.
- [x] Display mutation and crossover history.
- [x] Display strategy used to discover each architecture.
- [x] Display architecture resource metrics.
- [x] Support filtering and comparison.
- [x] Support exporting selected architectures.

### Phase 4 Completion Criteria

- [x] Architecture Memory can retrieve relevant prior candidates.
- [x] Knowledge reuse can be evaluated against search from scratch.
- [x] The surrogate model can predict candidate performance.
- [x] Surrogate-assisted search is compared against real evaluation.
- [ ] Architecture clustering produces demonstrably interpretable groups; current clusters are feature-space groups with only modest separation.
- [x] The Architecture Adversary generates valid challenging search scenarios.
- [x] Robustness metrics can be measured and used as search objectives.
- [x] Uncertainty and calibration results are recorded.
- [x] The Architecture Zoo preserves architecture metrics and lineage.

---

# Phase 5 — Real-World Application, Research Dashboard and Deployment


#### Phase 4 research limits

- Component-level layer-fragment transfer is not implemented; current reuse transfers whole architectures, with a lineage-tracked classifier-head adaptation path.
- Clustering is available for retrieval, but the experiment did not establish that cluster-aware selection improves diversity or search efficiency.
- The robustness surrogate is unreliable on its small held-out set and triggers direct evaluation; robustness-aware optimization showed no benefit in the capped comparison.
- Surrogate triage reduced direct training count but increased wall time in the small comparison. Transfer did not demonstrate an accuracy advantage.
- CUDA profiling was not verified because the Python environment used for these runs reports a CPU-only PyTorch build.

## Objective

Integrate the complete EVOLVE-NET framework into a usable research platform, demonstrate adaptive architecture discovery on a real-world task, and produce reproducible experimental results.

The final deliverable consists of both the EVOLVE-NET research platform and the optimized neural network architectures discovered by it.

### 5.1 Real-World Application

- [x] Select a real-world image-classification task (AIDERv2 disaster scenes).
- [x] Add reproducible disaster-image dataset preparation and auditing tools.
- [x] Read class labels and official train/validation/test partitions from image folders.
- [x] Preserve official splits in the worker and detect exact-byte cross-partition duplicates.
- [x] Define the target deployment hardware (RTX 5050 for local CUDA runs).
- [x] Define accuracy and resource objectives (validation accuracy and model size in the matched benchmark).
- [x] Configure the architecture search space and per-run resource caps.
- [x] Run baseline architecture-search experiments (five strategies, three seeds; capped pilot).
- [x] Run adaptive meta-search through the API worker (one 15-evaluation seed; exploratory).
- [x] Evaluate selected architectures on the held-out official test split.
- [x] Test robustness under the configured image perturbation suite.
- [x] Export selected PyTorch and ONNX model artifacts.
- [x] Demonstrate inference on an official test image; raw scores are labeled uncalibrated.

### 5.2 Complete Pipeline Integration

- [x] Integrate dataset management with the search engine.
- [x] Integrate architecture generation with all supported algorithms.
- [x] Integrate model construction with training and evaluation.
- [x] Integrate hardware-aware evaluation.
- [x] Integrate multi-objective optimization.
- [x] Integrate the Meta-Search Controller.
- [x] Integrate guarded dynamic strategy switching; a real-data switch was not selected in the pilot.
- [x] Integrate Search Doctor.
- [x] Integrate Architecture Memory.
- [x] Integrate surrogate-assisted evaluation.
- [x] Integrate robustness and uncertainty evaluation.
- [x] Ensure experiment metadata is preserved across the pipeline.
- [x] Add end-to-end pipeline tests.

### 5.3 Backend API

- [x] Configure FastAPI application structure.
- [x] Implement dataset management endpoints.
- [x] Implement experiment creation endpoints.
- [x] Implement experiment status endpoints.
- [x] Implement experiment configuration validation.
- [x] Implement architecture retrieval endpoints.
- [x] Implement architecture evaluation through the experiment/worker flow.
- [x] Implement search algorithm configuration and catalog endpoints.
- [x] Implement Meta-Search through adaptive experiment configuration, worker execution, and recorded decision results.
- [x] Implement Pareto-front retrieval endpoints.
- [x] Implement PyTorch checkpoint download for uploaded model exports.
- [x] Implement experiment history endpoints.
- [x] Add external worker execution for long-running experiments.
- [x] Add cancellation and failure status handling.
- [x] Add API documentation using OpenAPI.

### 5.4 Research Dashboard — Frontend Foundation

- [x] Set up React, TypeScript, and Vite (project CSS is used instead of Tailwind).
- [x] Establish the application shell and navigation.
- [x] Configure typed API request helpers.
- [x] Implement centralized API error handling.
- [x] Add loading, empty, error, and success states.
- [x] Implement experiment creation and configuration.
- [x] Implement local dataset registration and inspection (browser ZIP upload was added later).
- [x] Implement search-space configuration.
- [x] Implement objective and hardware configuration.
- [x] Implement search budget configuration.

### 5.5 Experiment Workspace

- [x] Build an experiment overview page.
- [x] Display experiment status.
- [x] Display selected dataset and search configuration.
- [x] Display selected search algorithm.
- [x] Display current evaluation count and budget.
- [x] Display search iteration/generation where provided by the engine.
- [x] Display best candidate metrics.
- [x] Display training and validation curves.
- [x] Display a rolling worker progress log; detailed operating-system logs remain local to the worker.
- [x] Display candidate evaluation status/failures.
- [x] Support experiment cancellation.
- [x] Support viewing completed experiment results.

### 5.6 Search Monitoring and Meta-Search Visualization

- [x] Display live search progress.
- [x] Display best and average fitness when available.
- [x] Display architecture diversity from completed search snapshots.
- [x] Display search stagnation indicators from completed search snapshots.
- [x] Display Search Doctor diagnostics.
- [x] Display strategy-selection decisions.
- [x] Display strategy-switching history when a switch occurs.
- [x] Display controller decision features.
- [x] Display Search Doctor findings and intervention history.
- [x] Display evaluation cost and time.

### 5.7 Architecture Visualizer and Evolution Viewer

- [x] Build a neural network architecture visualizer.
- [x] Display layers and connections.
- [x] Display architecture parameters.
- [ ] Display tensor dimensions where available.
- [x] Display parameter count and model size.
- [x] Display architecture lineage.
- [x] Display parent and child candidates in the Zoo lineage column.
- [x] Display mutation and crossover operations where recorded by the search.
- [x] Display search fitness evolution across generations; genome lineage is shown in the Zoo.
- [x] Support side-by-side comparison of selected Zoo architectures.

### 5.8 Pareto Explorer and Architecture Zoo

- [x] Build a Pareto-front visualization.
- [x] Display selectable accuracy, latency, model-size, CUDA-memory, and FLOPs axes.
- [x] Display accuracy against model size.
- [x] Display memory and FLOPs where available.
- [x] Allow selecting a candidate from the Pareto frontier.
- [x] Display metric tradeoffs across observed Pareto candidates.
- [x] Build the Architecture Zoo interface.
- [x] Support architecture search and filtering.
- [x] Display architecture lineage and search strategy.
- [x] Display robustness and calibration metrics.
- [x] Support download of uploaded PyTorch checkpoints.
- [x] Support ONNX export through the worker and API download route.

### 5.9 Research Analysis and Experiment Reporting

- [x] Define the Phase 5 application-validation question and baseline algorithms.
- [x] Define evaluation metrics.
- [x] Define exploratory experimental budgets.
- [x] Define multiple random seeds for the fixed-strategy pipeline comparison.
- [x] Define grouped held-out problems for generalization in the Phase 3 controller/benchmark studies.
- [x] Run fixed-strategy baseline experiments (capped three-seed comparison).
- [x] Run an adaptive meta-search experiment (single-seed exploratory run).
- [x] Run adaptive-versus-fixed switching comparisons; the learned controller made no actual switch in the real-data pilots.
- [ ] Run Search Doctor ablation experiments.
- [x] Run Architecture Memory transfer versus scratch ablations (Phase 4 exploratory multi-seed comparison).
- [x] Run surrogate-assisted versus full-pool evaluation ablations (Phase 4 exploratory multi-seed comparison).
- [x] Run robustness-aware versus accuracy-only optimization comparisons (Phase 4 exploratory comparison).
- [x] Compare convergence and evaluation cost in the matched benchmark report.
- [x] Compare final architecture quality descriptively.
- [x] Record observed Pareto-front measurements.
- [x] Report means and standard deviations across the three fixed-strategy seeds (descriptive only).
- [x] Generate comparison plots and result tables.
- [x] Record limitations and the no-switch controller result.
- [x] Prepare the local research report in this phase-wise record and `PHASE5_IMPLEMENTATION_AUDIT.md`; conclusions remain limited by pilot scale.

### 5.10 Deployment and Final Demonstration

- [x] Keep local development runnable with Python virtual environments and Node.js package commands.
- [ ] Build and deploy the React + TypeScript frontend to Vercel.
- [ ] Build the FastAPI service and deploy it to Render.
- [x] Consolidate research dashboard views into React; Streamlit deployment is no longer part of the architecture.
- [ ] Configure Supabase PostgreSQL, schema migrations, SSL, and connection pooling.
- [ ] Configure durable model/dataset artifact storage on Hugging Face Hub or suitable object storage.
- [ ] Configure environment-specific settings and platform-managed secrets.
- [x] Define shared versioned API schemas for React through FastAPI's API models.
- [x] Add API token/Supabase verification, owner authorization, CORS, and health checks.
- [x] Add asynchronous job submission/status/cancellation and an external compute runner.
- [x] Define experiment retry/lease recovery and local artifact handling; hosted durability remains a platform setup task.
- [x] Document local installation using Python and Node.js dependency files and commands.
- [x] Document dataset preparation.
- [x] Document experiment configuration.
- [x] Document model export.
- [x] Document reproducibility procedures.
- [x] Prepare architecture and workflow diagrams in `docs/architecture.md`.
- [x] Prepare a local end-to-end demonstration and saved results.
- [x] Demonstrate dataset registration/audit and task configuration (folder path registration; browser ZIP upload was added later).
- [x] Demonstrate the unified React interface using FastAPI authentication.
- [x] Demonstrate architecture generation and training.
- [x] Demonstrate multiple search strategies.
- [x] Demonstrate learned strategy selection.
- [ ] Demonstrate dynamic strategy switching.
- [x] Demonstrate Pareto optimization.
- [x] Demonstrate the selected model on an official test image.

### Phase 5 Completion Criteria

- [x] Complete local API-to-worker-to-NAS end-to-end pilot on AIDERv2, including authenticated worker protocol.
- [x] Users can configure and queue experiments from React.
- [x] API records worker progress and exposes experiment/architecture metrics.
- [x] Adaptive worker execution and decision metadata are integrated; a real AIDERv2 run chose the same strategy at its checkpoint, so no real-data switch was observed.
- [x] React Architecture Zoo and Pareto views load owner-scoped persisted architecture records through FastAPI.
- [x] Pareto-front results can be explored.
- [x] Selected PyTorch and ONNX models can be exported after worker upload.
- [x] Demonstrate the local real-world workflow with fixed, adaptive, robustness, calibration, export, and inference pilots; comprehensive research claims remain open.
- [x] Final local pilot experiments are reproducible from stored configs, seeds, and scripts; broader science remains limited.
- [x] The local report includes measured results, limitations, and Phase 3/4 ablations; Search Doctor intervention benefit remains unmeasured.
- [x] The local demonstration shows both research interfaces and exported/inferred neural network models.

---

# Final Implementation Order

1. **Phase 1:** Architecture representation, model generation, training, evaluation, and Genetic Algorithm.
2. **Phase 2:** Multiple search algorithms, multi-objective optimization, and hardware-aware evaluation.
3. **Phase 3:** Meta-Search Controller, dynamic strategy switching, and Search Doctor.
4. **Phase 4:** Architecture Memory, surrogate intelligence, clustering, and robustness.
5. **Phase 5:** Real-world application, research dashboard, deployment, and final experiments.

---

## Development Rules

- Implement and test one feature at a time before moving to the next.
- Keep architecture genomes separate from executable PyTorch models.
- Keep the architecture search space configurable.
- Ensure all search algorithms use the same evaluation interface.
- Compare algorithms using equivalent evaluation budgets.
- Use multiple random seeds for research experiments.
- Keep the test set separate from architecture selection.
- Record all experiment configurations and random seeds.
- Store failed evaluations instead of silently discarding them.
- Preserve architecture lineage and search history.
- Measure actual latency on the target device where possible.
- Do not treat FLOPs or parameter count as direct substitutes for hardware latency.
- Train the Meta-Search Controller using actual experiment data.
- Do not hardcode strategy-selection outcomes as the learned controller.
- Keep Search Doctor diagnostics separate from controller strategy selection.
- Preserve useful candidates when switching search algorithms.
- Validate surrogate predictions using real model evaluations.
- Do not claim novelty without a systematic literature review.
- Evaluate adaptive search against strong fixed-strategy baselines.
- Keep research results reproducible and report negative results.
- Do not postpone testing until the final phase.
- Maintain clear separation between the EVOLVE-NET platform and the neural networks discovered by the platform.

### Phase 5 local implementation closeout (2026-12-09)

The local Phase 5 product and research interface is consolidated in React. The frontend production build succeeds with the existing large-bundle advisory. The fresh SQLite migration, five-strategy AIDERv2 benchmark, robustness/calibration worker run, adaptive worker record, ONNX graph check, and unseen-image inference all completed locally.

**Complete locally:** AIDERv2 preparation/audit; common FastAPI API and SQLite/PostgreSQL schema boundary; owner-scoped experiment/data/architecture APIs; external worker with heartbeat progress, cancellation, configurable stale lease handling and retry; unified React product and research views; five fixed algorithms; adaptive worker mode; Search Doctor/Phase 4 integration; Pareto and Architecture Zoo views; robustness and calibration analysis; PyTorch and ONNX artifact generation/download; JSON/CSV experiment reports; unseen-image inference; local install and reproducibility docs.

**Measured local demonstrations:** the five-strategy AIDERv2 comparison (3 seeds, 2 evaluations per strategy/seed, 1 epoch, 10 train/validation batches, full 1,654-image test split) is in `experiments/phase5-aiderv2-study-capped/benchmark_20261209T145906Z_b6e79994/`. Robustness/calibration, ONNX structural validation, one test-image inference, and the 15-evaluation adaptive API record are under `experiments/phase5-aiderv2-pilot/`.

**Still outstanding:** public service deployment (excluded from this request); real hosted PostgreSQL/object-storage/auth provisioning; ONNX Runtime parity testing; a Search Doctor benefit ablation; and larger-budget/more-seed AIDERv2 studies. Prior Phase 3/4 transfer, surrogate, robustness, and adaptive comparisons are documented above but remain exploratory. The available controller has weak held-out evidence, and a controller choosing the same strategy is a negative result, not proof of switching benefit. Browser-based dataset upload and exact restoration of optimizer state after worker failure are also not implemented.
