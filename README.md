# EVOLVE-NET

EVOLVE-NET is a research project for neural architecture search. Phase 1 builds a small, reproducible search engine that generates sequential CNN architectures, constructs PyTorch models, trains candidates, evaluates them on validation data, and evolves them with an elitist Genetic Algorithm.

## Current implementation status

Phase 1 provides genome serialization and validation, architecture generation and genetic operators, a PyTorch model builder, training, image-folder and tensor datasets, deterministic splits, JSON experiment records, checkpoints, and a CLI runner. Phase 2 provides a shared search/selection contract, Genetic Algorithm, Random Search, Hill Climbing, Simulated Annealing, NSGA-II, objective/Pareto utilities, optional corruption robustness scoring, benchmark aggregation, SVG/HTML plots, and expanded latency/hardware reporting. Strategies share the Phase 1 evaluator and storage workflow. CPU and CUDA workflows have both been exercised; see `PHASEWISE_SPLIT.md` for hardware details and verification evidence.

Phase 3 feature extraction, search monitoring, actual-data controller training, adaptive execution, and Search Doctor interventions are implemented. The controller was evaluated on held-out problem data but scored 0 accuracy; the available single-winner corpus is too small to support reliable generalization. The learned controller made no strategy changes in the held-out adaptive run, so switching benefit is not established. See `PHASEWISE_SPLIT.md` for results and remaining research requirements. CUDA validation was run on an NVIDIA GeForce RTX 5050 Laptop GPU; CUDA hardware is not required for CPU experiments. Image-folder runs require Pillow and each class needs enough examples to appear in all requested splits (at least three with the default train/validation/test fractions). The synthetic smoke dataset exercises pipeline mechanics but cannot establish useful model quality.

Phase 4 architecture memory, knowledge reuse, surrogate screening, architecture clustering, adversarial scenarios, corruption robustness, uncertainty/calibration, and Architecture Zoo APIs are implemented and integrated into the experiment runner. Small held-out and equal-budget studies have been run; surrogate triage reduced direct evaluations but did not reduce wall time in the capped comparison, and the robustness search showed no improvement. See the Phase 4 section below and `PHASEWISE_SPLIT.md` for exact results and limitations.

## Setup

Use Python 3.11 or newer in a virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` to configure local defaults. Supported variables are `EVOLVE_EXPERIMENT_DIR`, `EVOLVE_ARTIFACT_DIR`, `EVOLVE_DEVICE`, and `EVOLVE_SEED`; command-line options override them.

To install the test dependency as well:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

## Configuration

`configs/phase1_demo.yaml` is the default experiment configuration. It contains experiment seed and output, dataset source and input dimensions, split fractions and batch settings, optional training augmentation, architecture bounds, training and early-stopping settings, search rates and stopping budgets, and device selection. Override selected YAML values using CLI flags, for example:

```powershell
python -m backend.app.main --config configs/phase1_demo.yaml --population 2 --generations 1 --device cpu
```

The CLI also supports an image-folder dataset via `--dataset`. The default config uses synthetic data as a fast smoke run; use labeled images for meaningful model evaluation.

## Phase 2 search strategies

Choose a strategy with `--algorithm`. Non-genetic strategies use a candidate evaluation budget (`--budget`); candidate results are saved in the same experiment JSON and artifact layout as Phase 1. Available objectives are `accuracy`, `loss`, `latency`, `model_size`, `memory`, `flops`, and optional `robustness`. The robustness metric measures validation accuracy after deterministic additive Gaussian pixel noise (default standard deviation 0.1, clipped to [0,1]); it is a corruption metric, not adversarial robustness. Latency and memory depend on the target device, and CUDA memory is unavailable in CPU runs.

```powershell
python -m backend.app.main --algorithm random_search --budget 10 --objectives accuracy,latency --device cpu
python -m backend.app.main --algorithm hill_climbing --budget 10 --device cpu
python -m backend.app.main --algorithm simulated_annealing --budget 10 --device cpu
python -m backend.app.main --algorithm nsga2 --budget 12 --objectives accuracy,model_size --device cpu
```

Additional strategy settings can be set in YAML under `search.algorithm_options`, for example `neighborhood_size`, restart limits, annealing temperatures, and NSGA-II population/generation sizes. Objective weights, normalization scales, and hard upper-bound constraints can be configured as `search.objective_weights`, `search.objective_normalization`, and `search.constraints`. Accuracy-only scalar fitness needs no scale. Scalar algorithms (Genetic Algorithm, Hill Climbing, Simulated Annealing) require a positive normalization scale for every selected metric when combining multiple objectives; weights default to 1. Random Search reports its best candidate by the first listed objective, while NSGA-II reports the Pareto set and selects a representative by that primary objective. Benchmark comparison and plots are now available; repeated-seed scale-up and CUDA verification depend on the chosen environment.

### Prepare and run a controlled MNIST comparison

The repository includes the official MNIST training IDX files under `datasets/mnist`. Prepare a deterministic balanced 10,000-image subset (1,000 examples per digit):

```powershell
python scripts/prepare_mnist_sample.py --source datasets/mnist --output datasets/mnist-10k-folder --per-class 1000 --classes 0-9 --seed 31415
```

Then run the five strategies with matching seeds and evaluation caps:

```powershell
python -m backend.app.main --config configs/phase2_benchmark.yaml --benchmark-all --seeds 2 --budget 4 --benchmark-output experiments/phase2-mnist-10k
```

This starter benchmark uses one epoch and a ten-batch training cap per candidate so comparisons can be iterated on CPU. It is a controlled exploratory benchmark, not a final accuracy claim. It keeps one stratified split per seed identical across algorithms. The benchmark writes per-run experiment records, mean/standard-deviation summaries, `validation_accuracy.svg`, `convergence.svg`, `pareto.svg`, and a self-contained `benchmark_report.html`. The Pareto plot and objectives include accuracy and model size by default. Increase candidate budget, training cap/epochs, and seed count for stronger conclusions.

PyTorch wheels differ by operating system and CUDA version. If the default install does not suit your machine, install the appropriate PyTorch build first using the official PyTorch installation selector, then install the remaining requirements.

## Run a quick pipeline demonstration

From the repository root:

```powershell
python -m backend.app.main --output experiments --population 4 --generations 2 --epochs 1
```

By default, training, validation, and final test evaluation process all available batches. Set `--max-batches N` to cap training and validation batches per epoch for a smoke run; `--max-batches 0` means no cap.

With a directory dataset, provide one subdirectory per class:

```text
my_images/
  class_a/*.jpg
  class_b/*.jpg
```

```powershell
python -m backend.app.main --dataset my_images --output experiments --population 8 --generations 5 --epochs 5
```

## Phase 5 platform (React + FastAPI + compute worker)

The React/TypeScript application is the single EVOLVE-NET dashboard for experiment management and research analytics. It includes strategy comparisons, adaptive/surrogate analysis, robustness and calibration, experiment detail, Pareto views, and JSON/CSV report downloads. FastAPI is the shared data and orchestration API. NAS jobs execute in a separate Python worker on the machine that has the dataset and suitable CPU/GPU; the browser application does not train models.

### User dataset uploads and experiment setup

The Dataset Laboratory accepts ZIP files containing image-folder classification data. A ZIP may contain class folders directly, or all three official `train` / `validation` / `test` folders (with class folders beneath each); one enclosing dataset folder is also accepted. The API checks archive paths, compressed and extracted size, entry count, file formats, image readability, class folders, duplicate groups, and split layout before registering it. Uploaded image files live in a persistent Docker named volume `user_datasets`, while the database stores their metadata and owner. The worker mounts that same volume read-only and lazily decodes images during training.

Upload defaults are 512 MiB per ZIP, 2 GiB expanded content, 20,000 ZIP entries, and 20 GiB total uploaded data per user. Change these limits with `EVOLVE_DATASET_UPLOAD_MAX_BYTES`, `EVOLVE_DATASET_EXTRACT_MAX_BYTES`, `EVOLVE_DATASET_MAX_FILES`, and `EVOLVE_USER_DATASET_QUOTA_BYTES` in `.env`. Do not delete the `user_datasets` volume when removing/rebuilding containers if uploaded datasets need to persist. Dataset records cannot be deleted after they are referenced by saved experiments; rename remains available.

For unpartitioned image folders, the experiment wizard sets validation/test percentages, seed, and stratification (training uses the remainder). Validation guides search; the test split is evaluated only after selection. The existing runner supports CPU/CUDA/automatic execution, objectives, NSGA-II multi-objective search, and hard upper bounds on parameters, measured latency, model bytes, CUDA memory, and FLOPs. Hardware shown is the connected worker that performs the measurements; alternate target-device simulation, per-algorithm mutation/cooling controls, maximum wall-time cutoff, and repeated independent runs are not currently provided by the engine. CUDA memory objectives/limits require explicit CUDA execution. The 10-batch option is labeled as a smoke-test cap.

Dataset and experiment APIs enforce owner IDs. In a multi-user deployment, configure Supabase Auth so every user has a distinct verified Supabase session. The local `EVOLVE_API_TOKEN` is a shared development identity and must not be used as separate user credentials. Uploaded file progress is shown in the browser; extraction, validation, and registration complete synchronously in the upload request, which returns the saved dataset summary or a specific validation error.

Key dataset endpoints are `POST /api/v1/datasets/upload?name=...`, `GET /api/v1/datasets`, `GET /api/v1/datasets/{id}`, `PUT /api/v1/datasets/{id}`, and `DELETE /api/v1/datasets/{id}`. Existing experiment, worker, result, Pareto, export, and inference routes remain the same. FastAPI OpenAPI docs are available at `/docs`.

Install the API and analytics dependencies in the same virtual environment:

```powershell
python -m pip install -r requirements-api.txt -r requirements-dev.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

Set distinct long random values for `EVOLVE_API_TOKEN` and `EVOLVE_WORKER_TOKEN` in `.env` for local token authentication. Never commit actual credentials. Local development can use loopback-only authentication with no token; hosted deployments must use the configured Supabase Auth verification or secure API tokens. The Vite frontend reads `VITE_API_URL`, `VITE_SUPABASE_URL`, and `VITE_SUPABASE_ANON_KEY`; set these in `frontend/.env.local` (the Supabase anon key is a public client key, while service role keys must remain server-side).

Start the API and React frontend in separate terminals:

```powershell
python -m alembic upgrade head
uvicorn backend.app.api.app:app --reload --host 127.0.0.1 --port 8000
```

```powershell
cd frontend
npm install
npm run dev
```

Start the compute worker in a separate terminal:

```powershell
python scripts/run_api_worker.py
```

For a controlled two-candidate application smoke run, start FastAPI in one terminal, configure `EVOLVE_WORKER_TOKEN` and the dataset/artifact roots in the current shell, then run:

```powershell
python scripts/run_phase5_pilot.py --dataset aiderv2 --budget 2 --device auto
```

The pilot registers AIDERv2 through the API, queues a seeded run, executes it through the polling worker, and writes the returned record under `experiments/phase5-aiderv2-pilot/`. It uses the official training/validation/test partitions and one epoch per candidate. This is a pipeline demonstration, not a model-quality claim.

The React application uses the configured local API token or Supabase Auth session for all its views. The worker requires `EVOLVE_WORKER_TOKEN`; dataset registration is restricted to paths under `EVOLVE_DATASET_ROOT`. To allow the experiment builder to request learned initial strategy selection, configure `EVOLVE_META_CONTROLLER_PATH` on the compute worker to a trained Phase 3 controller file. FastAPI's interactive OpenAPI page is available at `/docs`.

### Optional Docker setup

Docker is an optional local run mode; the Python/Node instructions above remain supported. The Compose stack runs the API, React frontend, and CUDA-enabled PyTorch compute worker so experiments can use an NVIDIA GPU. The first worker image build takes longer because CUDA-enabled PyTorch and its runtime libraries are large. It uses SQLite and bind-mounts the existing `data/`, `datasets/`, `artifacts/`, and `experiments/` folders so those files persist on the host.

Install Docker Desktop on Windows with its WSL 2 backend and a current NVIDIA driver, or Docker Engine with NVIDIA Container Toolkit on Linux. From the project root, create `.env` if it does not already exist, set distinct `EVOLVE_API_TOKEN` and `EVOLVE_WORKER_TOKEN` values if they are still placeholders, then start the interface, API, and GPU worker:

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
docker compose up --build -d
```

Open the complete React application at `http://localhost:5173` and API docs at `http://localhost:8000/docs`. Sign in with the configured local API token. Register a dataset using its container path, for example `/app/datasets/aiderv2`. The worker starts automatically and uses CUDA-enabled PyTorch. Confirm that the worker sees the GPU with:

```powershell
docker compose exec worker python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'GPU unavailable')"
```

Windows GPU access requires Docker Desktop's WSL 2 backend. The host NVIDIA driver is passed through; a CUDA Toolkit install on Windows is not required. This repository uses the PyTorch CUDA 13.4 wheel, compatible with the installed 617.42 driver. To enable the API's PyTorch-based inference endpoint in Docker, build its full image (this also downloads PyTorch) with:

To enable the API's PyTorch-based inference endpoint in Docker, build its full image (this also downloads PyTorch) with:

```powershell
docker compose -f docker-compose.yml -f docker-compose.torch-api.yml up --build -d api
```

Stop the stack with `docker compose down`. This preserves the host folders and SQLite database. Do not use `docker compose down -v` as a cleanup shortcut.

### AIDERv2 disaster image dataset

The reproducible Phase 5 dataset preparation script downloads the official Train, Val, and Test archives from [AIDERv2 on Zenodo](https://zenodo.org/records/10891054), verifies published MD5 checksums, and safely extracts them under `datasets/aiderv2`. The dataset has 16,723 aerial images across earthquake, flood, normal, and wildfire/fire categories, with official partitions. The dataset record is listed as CC-BY-4.0; the underlying source imagery may carry additional source-specific terms, so review the original sources before redistribution. Exact-byte duplicates across split boundaries are detected and removed from the lower-priority split by the worker; this does not guarantee near-duplicate or source-video leakage removal. See the [dataset documentation](https://galilai-group.github.io/stable-datasets/datasets/aiderv2/) and [license notes](https://galilai-group.github.io/stable-datasets/_modules/stable_datasets/images/aiderv2/).

```powershell
python scripts/download_disaster_dataset.py
```

Inspect/register `aiderv2` from the React Dataset Laboratory, then create an experiment. The worker consumes official partitions and keeps the test partition out of candidate selection. The API stores experiment and architecture rows in SQLite locally or PostgreSQL when `EVOLVE_DATABASE_URL` is configured. Artifacts are stored on the API filesystem in this initial implementation; production needs durable object storage and configured CORS/auth secrets. Hosted deployment is not automatic and requires configuring Vercel, Render, and Supabase separately.

### Current Phase 5 status and limits

The local platform workflow, API, worker protocol, dataset audit/downloader, unified React interface, retry/lease handling, adaptive worker execution, and PyTorch/ONNX exports are implemented. Run the matched five-strategy AIDERv2 pipeline comparison with:

```powershell
python scripts/run_phase5_benchmark.py --seeds 11 22 33 --budget 2 --epochs 1 --max-batches 10 --device cuda
```

This small configuration completed 15 matched runs and generated aggregate JSON plus accuracy, convergence, Pareto, and HTML plots under `experiments/phase5-aiderv2-study-capped/`. It is a systems pilot: the low evaluation budget and capped training do not support conclusions about model quality or algorithm superiority. For an API/worker pilot with corruption robustness and calibration, add `--robustness --calibration` to `scripts/run_phase5_pilot.py`; add `--adaptive --controller-path experiments/phase3-full/controller/controller.joblib --budget 15` to exercise learned initialization and guarded adaptive continuation. Adaptive results remain exploratory because the available controller has weak held-out evidence.

The local selected-model UI provides PyTorch and ONNX download controls when those artifacts exist, a retry action for failed/cancelled jobs, and training/validation curves. ONNX graphs are checked when exported; ONNX Runtime inference parity has not been validated. A separate local deployment still needs service accounts/secrets, PostgreSQL setup, durable object storage, production user provisioning, and security configuration. No public services have been deployed. A successful build or small pilot is not evidence of statistically reliable NAS performance. Review `PHASEWISE_SPLIT.md` and `PHASE5_IMPLEMENTATION_AUDIT.md` for measured results and limits.

For hosted setup, deploy `frontend/` as a Vite static app on Vercel, with `VITE_API_URL` set to the HTTPS Render API and the configured Supabase client variables if using Supabase Auth. Deploy FastAPI on Render with `requirements-api.txt`, start it with `uvicorn backend.app.api.app:app --host 0.0.0.0 --port $PORT`, and set PostgreSQL `EVOLVE_DATABASE_URL`, `EVOLVE_CORS_ORIGINS`, Supabase Auth settings, and worker/API secrets in Render's secret manager. Run `scripts/run_api_worker.py` on the GPU machine with the API URL, worker token, dataset root, and artifact configuration. Before production, replace local filesystem artifact paths with durable object storage and test worker recovery, database SSL/pooling, CORS, rate limits, and account-level authorization. Never expose the worker token or Supabase service-role key to the browser application.

### Reproduce the small MNIST image-folder demonstration

The experiment uses a small subset of MNIST, a handwritten-digit dataset mirrored by [CVDF](https://github.com/cvdfoundation/mnist) with upstream attribution. Download the training image and label files, then convert 24 examples of digits 0 and 1 to the expected class-folder layout:

```powershell
New-Item -ItemType Directory -Force datasets\mnist | Out-Null
curl.exe -L https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz -o datasets\mnist\train-images-idx3-ubyte.gz
curl.exe -L https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz -o datasets\mnist\train-labels-idx1-ubyte.gz
python scripts/prepare_mnist_sample.py --source datasets/mnist --output datasets/mnist-folder --per-class 24
python -m backend.app.main --dataset datasets/mnist-folder --output experiments/mnist-demo --population 2 --generations 1 --epochs 1 --batch-size 8 --device cpu
```

The two-class subset contains 48 images. Its observed split is 32 train, 8 validation, and 8 test images; the experiment test split is drawn from the training subset, not MNIST's official test set. The reported accuracy is only a smoke-run result and is not a meaningful benchmark.

The default synthetic dataset is only a smoke dataset for exercising code paths. Use real labeled images for meaningful search results. The search uses validation metrics for fitness and accesses the test split only after search finishes for the selected candidate.

## Outputs

Each run creates a unique experiment JSON file and artifact directory. By default, both live under the chosen output path; `EVOLVE_ARTIFACT_DIR` can separate checkpoints and genomes from experiment records. The record includes configuration, split sizes and seed, candidate genomes and validation metrics, candidate status and failures, generation summaries and lineage, termination reason, best architecture ID, and final test metrics. Checkpoints include model and optimizer states, epoch, best validation value, training configuration, genome, and seed.

List or inspect stored runs using the CLI:

```powershell
python -m backend.app.main --output experiments --list-experiments
python -m backend.app.main --output experiments --inspect EXPERIMENT_ID
python -m backend.app.main --output experiments --inspect-best EXPERIMENT_ID
```

The Python API also provides `ExperimentStore.get_candidate()` and `get_best_architecture()`.

The verified two-generation run used the command below. Its experiment JSON and artifacts are under `experiments/phase1-complete`:

```powershell
python -m backend.app.main --config configs/phase1_demo.yaml --dataset datasets/mnist-folder --output experiments/phase1-complete --population 2 --generations 2 --epochs 1 --batch-size 8 --device cpu
```

## Phase 3 benchmark and adaptive search (implementation complete; research evidence limited)

Fashion-MNIST and CIFAR-10 can be downloaded and prepared into the existing class-folder format:

```powershell
.venv\Scripts\python.exe scripts\download_phase3_datasets.py
.venv\Scripts\python.exe scripts\prepare_phase3_datasets.py
```

The download script verifies the published MD5 checksums before accepting archives. Fashion-MNIST comes from [Zalando Research](https://github.com/zalandoresearch/fashion-mnist); CIFAR-10 comes from the [University of Toronto dataset page](https://www.cs.toronto.edu/~kriz/cifar.html). Prepared train and official test folders are stored under `datasets/`. Dataset files are ignored by Git and remain local.

Ten distinct problem configurations are in `configs/phase3/benchmark_problems.json`. They vary class count, samples per class, dataset family, architecture depth/width/kernel choices, parameter constraints, and evaluation budgets. The primary matrix uses Random Search, Genetic Algorithm, Hill Climbing, and Simulated Annealing with five shared seeds. It defines 200 primary runs. NSGA-II has a separate compatible multi-objective example in `configs/phase3/nsga2_optional.json`.

Run the eight-run pilot first (one problem, four algorithms, two seeds):

```powershell
.venv\Scripts\python.exe scripts\run_phase3_benchmark.py --config configs/phase3/pilot.json --output experiments/phase3-pilot
```

The pilot completed 8/8 runs on the RTX 5050, each used two evaluations, and none failed. The same seed used the same 58/22/20 train/validation/test split across algorithms. All best validation accuracies were 0.50; because this pilot trained only one epoch with a two-batch cap on 100 images, treat it as a pipeline check, not an algorithm-quality result. Re-running with `--resume` was verified to keep the same eight records and one segment per run.

After inspecting the pilot manifest and per-run JSON records, launch the full matrix:

```powershell
.venv\Scripts\python.exe scripts\run_phase3_benchmark.py --config configs/phase3/benchmark_problems.json --output experiments/phase3-full
```

Continue an interrupted matrix without repeating completed problem/algorithm/seed runs:

```powershell
.venv\Scripts\python.exe scripts\run_phase3_benchmark.py --config configs/phase3/benchmark_problems.json --output experiments/phase3-full --resume
```

Use `--problem <problem_id>` to run a selected problem, repeat `--algorithm` or `--seed` to choose a subset, and `--budget N` to override the evaluation cap consistently. Resume stores per-run segments, keeps the overall evaluation cap, preserves the dataset/split seed, and advances the search seed for a continuation segment. The full matrix completed 200/200 configured run keys across ten problems, four strategies, and five seeds. An interrupted Hill Climbing run left three evaluations before its resumed segment; the recovered run record therefore has 11 evaluations against its cap of 8. The meta-search builder flags this overrun and excludes the entire affected problem because strategy seed coverage is no longer equal. The matrix manifest and underlying records are under `experiments/phase3-full/` (local, Git-ignored data).

## Phase 3 meta-search data and controller (experimental)

Each experiment JSON stores `search_space_features`, `search_state_snapshots`, and `search_doctor_diagnostics`. Build the meta-search data and train the controller from actual benchmark records:

```powershell
python -m backend.app.main --meta-benchmarks experiments/phase3-full/phase3_benchmark.json --build-meta-dataset experiments/phase3-full/meta_search_dataset.json
python -m backend.app.main --seed 3 --meta-dataset experiments/phase3-full/meta_search_dataset.json --train-meta-controller experiments/phase3-full/controller
python -m backend.app.main --config configs/phase1_demo.yaml --objectives accuracy --meta-controller experiments/phase3-full/controller/controller.joblib
```

Nine comparable problem groups remain after excluding the over-budget group. Five have near-tied strategy outcomes; four have one clear winner under the 0.01 accuracy tolerance. The trained KNN controller uses a problem-group split with two single-winner training groups, one validation group, and one held-out test group. Validation and held-out single-label accuracy were both 0; held-out regret was 0.0375 versus 0.025 for fixed Random Search. Dynamic checkpoint predictions also missed the held-out winner. The model is saved and usable, but this corpus does not support a reliable generalization claim. `--meta-baseline` runs the explicitly non-learned baseline. `--algorithm` can still set a manual strategy, including as an override alongside `--meta-controller`.

Controller artifacts use joblib; load only artifacts produced by trusted local training. The adaptive comparison runner queries the controller at guarded checkpoints, validates and transfers candidate genomes, preserves segment history, and accounts for one total evaluation budget. Reproduce the held-out comparison with:

```powershell
python -m backend.app.main --seed 3 --meta-controller experiments/phase3-full/controller/controller.joblib --phase3-adaptive-comparison --phase3-problem-id mnist_5class_100_small --benchmark-output experiments/phase3-full/adaptive-comparison-matched-final --budget 15
```

Across two seeds, the controller recommended Random Search initially and at the later checkpoint, so it made zero strategy switches. The fixed controls use the same two-segment schedule, restart behavior, candidate-transfer rule, data split, seed sequence, and 15-evaluation budget as the adaptive runs. Segment-local optimizer state resets in both arms. A mocked-controller integration test exercises an actual transition, candidate transfer, and exact budget accounting. The full report includes evaluation/training cost, failures, architecture diversity, and per-seed variation.

| Strategy | Mean best validation accuracy ± SD | Mean evaluation time (s) | Mean unique-genome ratio |
|---|---:|---:|---:|
| Segmented adaptive | 0.381 ± 0.027 | 3.142 | 0.867 |
| Genetic Algorithm | 0.356 ± 0.062 | 2.003 | 0.867 |
| Hill Climbing | 0.200 ± 0.000 | 1.120 | 0.600 |
| Random Search | 0.381 ± 0.027 | 2.120 | 0.867 |
| Simulated Annealing | 0.206 ± 0.009 | 1.615 | 0.833 |

Each result uses 15 evaluations and two seeds on one held-out MNIST problem. Adaptive and Random Search results match because the controller stayed with Random Search; adaptive orchestration took longer, so it showed no measured benefit. The sample is too small for broader conclusions.

Search Doctor is separate from strategy selection. The CLI accepts `--search-doctor-mode recommendation|automatic`; automatic actions are opt-in and logged. A four-evaluation MNIST CPU smoke run recorded two diversity-injection interventions. Its low-diversity threshold was deliberately raised above 1.0 to exercise the intervention path; this verifies wiring, not a recommended threshold. GA partial restart and mutation-rate adjustment are also bounded intervention actions.

Use `scripts/recover_phase3_manifest.py` to rebuild a missing matrix summary from saved per-run records. The CLI rejects a meta-search output path that would overwrite a benchmark input.

## Phase 4 architecture memory, surrogates, and robustness

Phase 4 stores past candidate genomes and their real validation/resource measurements in a versioned JSONL Architecture Memory. It can retrieve compatible designs for initialization, adapt a classifier head across class counts as an explicitly derived architecture, train surrogate regressors from actual experiment records, cluster evaluated architectures, run adversarial scenarios, and measure image perturbations and calibration. Predictions and direct measurements are stored separately. Calibration uses a split of validation predictions; the final test set is not used to tune architecture or temperature.

Import the completed Phase 3 experiment corpus, train the surrogate, and cluster the stored architectures:

```powershell
python scripts/phase4_workflow.py import --memory experiments/phase4/architecture_memory_by_task.jsonl experiments/phase3-full experiments/phase3-pilot
python scripts/phase4_workflow.py train-surrogate --memory experiments/phase4/architecture_memory_by_task.jsonl --output experiments/phase4/surrogate --seed 31415
python scripts/phase4_workflow.py cluster --memory experiments/phase4/architecture_memory_by_task.jsonl --output experiments/phase4/clusters --seed 31415
```

The import accepts experiment JSON files or directories and recursively reads `exp_*.json`. The trained artifact and reports stay local under `experiments/` (which Git ignores). For an integrated run, use the memory and surrogate flags with the regular experiment CLI:

```powershell
python -m backend.app.main --config configs/phase1_demo.yaml --architecture-memory experiments/phase4/architecture_memory_by_task.jsonl --memory-reuse-ratio 0.25 --surrogate-model experiments/phase4/surrogate/surrogate.joblib --surrogate-candidate-pool 12 --phase4-robustness --phase4-calibration --phase4-cluster
```

Surrogate screening still sends selected candidates to the real evaluator. If a requested search objective has no trained target, the runner records a fallback and directly evaluates candidates. Use trusted local joblib artifacts only. Memory transfer checks shape, output classes, layer choices, resource constraints, and recorded hardware for latency/memory-constrained reuse; a classifier-head resize creates a new genome and is rejected when its resource use has not been measured.

Reproduce the small Phase 4 comparisons and adversarial run:

```powershell
python scripts/compare_phase4_transfer.py --dataset datasets/fashion-mnist-folder --source-dataset mnist-10k-folder --memory experiments/phase4/architecture_memory_by_task.jsonl --output experiments/phase4/transfer-mnist-to-fashion --seeds 42 100 123 --samples-per-class 30 --budget 2
python scripts/compare_phase4_surrogate.py --dataset datasets/fashion-mnist-folder --surrogate experiments/phase4/surrogate/surrogate.joblib --memory experiments/phase4/architecture_memory_by_task.jsonl --output experiments/phase4/surrogate-comparison --seeds 42 100 123 --samples-per-class 30 --pool-size 6
python scripts/compare_phase4_robustness.py --dataset datasets/fashion-mnist-folder --output experiments/phase4/robustness-comparison-budget8 --seeds 42 100 123 --samples-per-class 30 --budget 8
python scripts/phase4_workflow.py generate-adversary configs/phase4/adversary_base.json --output experiments/phase4/adversary_suite.json --seed 31415 --budget 2
python scripts/phase4_workflow.py run-adversary experiments/phase4/adversary_suite.json --output experiments/phase4/adversary --controller experiments/phase3-full/controller/controller.joblib --device auto --epochs 1 --max-batches 1
```

In the current capped runs, three-seed MNIST-to-Fashion architecture transfer had a mean validation-accuracy difference of 0.000 versus scratch search. Surrogate triage directly evaluated two of six candidates and saved four trainings per seed, with a mean best-accuracy difference of -0.0267 versus evaluating the full pool. On this small task, surrogate triage took 2.42 seconds longer on average, so it saved model trainings but not wall-clock time. The eight-evaluation accuracy-only versus robustness-aware comparison showed no robustness improvement. Held-out robustness prediction also had negative R² on a small sample, so the runner selects a seeded direct-evaluation subset for that objective. These findings show tradeoffs and limitations; they do not support a general claim that transfer, surrogate screening, robustness-aware search, or the Phase 3 controller improves model quality. See the Phase 4 log in [PHASEWISE_SPLIT.md](PHASEWISE_SPLIT.md) for data counts, held-out metrics, and reports.

## Genome, search, and metrics

Genomes are JSON-serializable sequential layer descriptions with a stable SHA-256-derived architecture ID. The builder supports convolution, projection-safe residual blocks, batch normalization, pooling, global average pooling, flatten, dense/classifier layers, activations, and dropout. The Genetic Algorithm uses tournament or rank parent selection, convolution-block and dense-head crossover, bounded mutation, elitism, and configurable evaluation, time, and target-accuracy stopping. Each generation records fitness, diversity, candidate status, duration, and lineage.

Search objectives are configurable; the default is validation accuracy. The held-out test split is evaluated after search chooses its representative candidate. Evaluation records include loss, accuracy, trainable parameter count, state-dictionary size estimate, measured latency statistics, Conv2d/Linear MAC estimates, FLOPs estimated as 2× MACs, optional Gaussian-noise validation accuracy, and CUDA peak memory when available. MAC estimates omit pooling, activations, normalization, and tensor operations. CPU runs record CUDA memory as unavailable.

Reproducibility uses recorded configuration and seeds for Python and PyTorch, deterministic stratified split indices, and a seeded training sampler. Each experiment gets a unique ID and its own artifact directory; candidate architecture IDs are content-derived.

## Current limitations

- Image-folder loading currently requires Pillow and keeps decoded images in memory.
- The class splitter requires enough examples per class for each non-empty split; sparse labels fail with an explanatory error.
- Latency is measured on the active device. MAC/FLOPs are estimates from supported module hooks rather than a hardware profiler.
- Search supports validation accuracy and configurable metric objectives. CPU peak process memory is not measured. CUDA inference latency and peak allocation/reservation have been exercised on the RTX 5050; running the CUDA pytest case requires pytest in the project `.venv`.
- The command-line runner stores experiments as local JSON files. The web platform (FastAPI and a database) is described under "Phase 5 platform".
- A new run's result is only as reliable as its data: with few test images or one seed, treat scores as rough.
- Time estimates are guesses from earlier runs; the app says how many runs they are based on.
- Everyone who uses the shared API token shares the same data. Separate users need Supabase sign-in.
- The downloadable model bundle carries its own copy of the model-building code; regenerate the bundle after changing layer types.
- The saved strategy controller has weak held-out evidence; its report card shows this.
- Failed candidates are persisted and receive negative-infinite fitness; if all candidates fail, the experiment stops with a clear error.
- MAC profiling reports Conv2d and Linear operations; it intentionally excludes pooling, activation, normalization, and other tensor operations.
- CUDA peak memory metrics are unavailable on CPU. The CUDA path was verified on an NVIDIA GeForce RTX 5050 Laptop GPU.
- Image samples are decoded and held in memory; very large datasets may need a lazy-loading backend.
- The time budget is checked between candidate evaluations; a long single candidate may finish after the requested wall-time budget.

See [PHASE_1.md](PHASE_1.md) for the detailed Phase 1 specification and [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) for the research direction.

## Model report card

The Search intelligence page shows how well EVOLVE-NET's own meta-controller, surrogate and reference CNN do. Generate the report on the machine that holds the trained files, and again after retraining:

```powershell
.venv\Scripts\python.exe scripts\evaluate_system_models.py
```

It only reads the saved models. Joblib files can execute code when loaded, so point it at locally trained files only.

## Comparing results fairly

- **Seed groups:** choose "Run on several seeds" to repeat a search on one fixed data split. The group page shows mean ± standard deviation.
- **Baselines:** two fixed small networks can be trained with the same data, settings and seed. They never affect which design is selected.
- **Final retrain:** the selected design can be trained again for longer. It is exported only if validation accuracy improves; test scores never decide.
- **Re-run:** queues the same settings and seeds, and warns first if the dataset files changed.

An existing database needs one upgrade before running this version locally (Docker does it on start):

```powershell
.venv\Scripts\python.exe -m alembic upgrade head
```

## Getting started and sharing results

- **Try with sample data:** in Dataset laboratory, the guide, or the experiment builder. It creates a built-in shapes dataset and opens a short search (the Quick preset with 15 epochs on every image).
- **Use this model:** the downloaded bundle runs with `python predict.py image.png` and needs only `torch` and `Pillow`.
- **HTML report:** a single file with the results of a run or seed group. Print it to save a PDF.

## Training and search options

All are optional and sit under **Advanced settings** in the experiment builder. Leaving them alone gives the same behaviour as before they existed.

| Setting (request field) | Default | What it does |
|---|---|---|
| `learning_rate`, `optimizer` (`adam`, `adamw`, `sgd`), `weight_decay` | 0.001, `adam`, 0 | How each candidate is trained |
| `lr_scheduler` (`none`, `cosine`, `step`) | `none` | Lowers the learning rate during training |
| `patience` | 3 | Early stopping on validation loss; 0 turns it off |
| `horizontal_flip`, `random_crop_padding` (0 to 16), `color_jitter` (0 to 0.5) | off | Random changes to training images only |
| `early_pruning` | off | Stops a candidate that is below the median of earlier ones at the same epoch (from epoch 2, after 3 candidates) |
| `kernel_options` (3, 5, 7) | `[3]` | Filter sizes the search may use |
| `depthwise_separable` | off | Lets the search use lighter depthwise separable layers |

Pruned candidates keep their best score so far, are flagged in the results, still count against the evaluation budget, and are not added to the architecture memory. A surrogate model is not used when depthwise separable layers are enabled. Measured effect of pruning: [docs/pruning_study.md](docs/pruning_study.md).

## Following and organising runs

- **Worker status.** A banner appears when no compute worker has been seen for 20 seconds. A worker sends a "still alive" signal every 5 seconds while it trains (`EVOLVE_WORKER_HEARTBEAT_SECONDS`), so long candidates are not mistaken for a crash.
- **Live progress.** A running experiment shows the current candidate, epoch, validation accuracy and GPU memory. GPU busy percentage appears only if NVIDIA's `nvidia-ml-py` package is installed on the worker.
- **Notifications.** Turn them on from the account menu. They work only while a browser tab is open. Email is optional and off unless `EVOLVE_SMTP_HOST` and `EVOLVE_SMTP_FROM` are set on the API (Supabase users only).
- **Notes, tags and compare.** Add notes and up to 10 tags to a run, filter the list by tag, and open **Compare runs** to see two runs side by side.
- **Retry and keep finished candidates.** A failed or cancelled run can continue from the candidates it already finished. They count toward the budget and are not retrained. This continues the search but does not restore its exact internal state, needs the same worker computer (which holds the trained files), and is not available for adaptive search.

## Does adaptive search help?

**Research analytics > Does adaptive search help?** compares strategies using only completed runs that share the dataset, budget, epochs, data split seed, image size, batch size and batch cap. It shows the number of seeds, mean, standard deviation and 95% t-interval, plus seed-by-seed differences. Intervals need at least three seeds. A winner is named only with at least five shared seeds and intervals that do not overlap; otherwise it says there is no clear difference. Use **Run on N seeds** with the same settings for each strategy to get comparable runs.

## Upgrading an existing database

Back up the database file, then run:

```powershell
python -m alembic upgrade head
```

The Docker setup runs this on start. A short walkthrough with screenshots is in `docs/user_guide.md`.

## Email sign-in

Set `SUPABASE_URL` and `SUPABASE_ANON_KEY` in `.env`, and `VITE_SUPABASE_URL` and `VITE_SUPABASE_ANON_KEY` in `frontend/.env.local`, then restart the server and website. The sign-in screen then asks for email and password, with a **Create an account** option, instead of a token. In Supabase, set the site URL to the website address so confirmation links return to it, and turn off "Allow new users to sign up" for invite-only use.

## Each user's own GPU

The API server stores accounts, datasets and results. Training runs on whichever computer each user starts a worker on.

1. The user signs in, opens **account menu > My compute worker** and creates a key. It is shown once; the server keeps only a hash.
2. On their computer they get the project folder, install `requirements-api.txt` (installing the CUDA build of PyTorch first for an NVIDIA GPU) and start `python -m backend.app.worker --api-url <server address>` with `EVOLVE_WORKER_TOKEN` set to their key.
3. The worker receives only that user's jobs, downloads the dataset once into `worker-cache/`, trains, and uploads the model.

The shared `EVOLVE_WORKER_TOKEN` worker serves only the local sign-ins (the API token and the no-token local session). Set `EVOLVE_SHARED_WORKER_SERVES_ALL=1` on the API if you want it to train every account's jobs on your machine.

Limits to know about: a worker on another computer needs the server to be reachable from it, over HTTPS if that goes across a network; adaptive search and architecture memory need their files on the worker computer; and a user controls their own worker, so the results it uploads are only as trustworthy as that user. The model upload limit is 512 MiB per file.
