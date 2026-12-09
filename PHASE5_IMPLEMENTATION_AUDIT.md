# Phase 5 Implementation Audit

Date: 2026-12-09

## Existing system

- Python 3 / PyTorch NAS engine: `backend/app/nas/` (genome, builder, trainer, evaluator, five search strategies, Phase 3 controller/switching/doctor, Phase 4 memory/surrogate/clustering/robustness/uncertainty).
- CLI: `backend/app/main.py`; synchronous runs use `run_experiment` and persist JSON using `ExperimentStore`.
- Data: `datasets/` contains MNIST, Fashion-MNIST and CIFAR-10 folders; no disaster dataset is present.
- Experiment and model artifacts are local files. There is no existing SQL schema or migration history.
- Tests: The latest complete `.venv` Python suite passes 74 tests. Frontend API client tests pass 3 tests; production build succeeds with a chunk-size advisory.
- There is no React app, Node package manifest, Streamlit app, FastAPI app/routes, PostgreSQL client/ORM, auth, artifact object-storage adapter, or deployment configuration.
- Runtime dependencies are in `requirements.txt`; it currently includes PyTorch, NumPy, Pillow, PyYAML and scikit-learn. Developer dependencies include pytest. FastAPI happens to be installed in the global interpreter, but it is not declared by this project. Streamlit exists only in the local `.venv`, not project dependencies.
- No Dockerfiles/Compose files or Docker dependencies are present. The plan uses Python/Node commands and the Vercel/Render/Streamlit Cloud/Supabase target.

## Reusable interfaces and integration risks

- `run_experiment(...)` is the common entry point and already records configs, evaluations, generation summaries, phase 3 signals, phase 4 predictions, robustness and lineage.
- `ExperimentStore` reads/writes a whole JSON document per experiment; it is useful for local compatibility but is not safe as a multi-process hosted database.
- `ArchitectureMemory` and benchmark artifacts are local JSON/JSONL; dashboard services cannot read local paths on another host.
- Existing datasets load as class folders. The loader makes seeded stratified splits and keeps the test subset out of fitness. Official dataset partitions are not yet registered as first-class dataset records.
- Searches are synchronous in the CLI; external compute needs authenticated job claiming, progress/result upload, bounded dataset access and artifact references.
- Search config supports existing algorithms/objectives, but the web layer must whitelist and validate values rather than allow arbitrary Python paths or files.

## Dataset choice investigation

AIDERv2 fits a first four-class aerial-disaster pilot. The three Zenodo archives downloaded and passed published MD5 checks. Local audit found 16,723 images, Earthquake/Fire/Flood/Normal classes, official train/validation/test partitions (13,399/1,670/1,654), class imbalance ratio 2.108, and no corrupt images. It found 32 exact duplicate groups in total, 12 crossing split boundaries. Worker ingestion prioritizes test, then validation, then train when removing exact duplicates. The deposit is labeled CC BY 4.0, but source imagery may have additional terms; the source description warns images may come from other open datasets and YouTube and frames from one source video may cross official splits. Exact hashes do not eliminate near-duplicate/event leakage.

## Implementation and verification results

- Implemented FastAPI dataset/experiment/architecture/analytics/worker/artifact/inference routes, SQLAlchemy models, PostgreSQL support, and initial Alembic migration. A fresh SQLite migration succeeds.
- Implemented token-based API auth and worker auth, optional Supabase Auth token verification, owner-scoped records, loopback-only unauthenticated development access, and dataset path allowlisting.
- Implemented external compute worker calling the existing NAS runner; persisted job progress and architecture rows; exposed the records to React and Streamlit through the API.
- Implemented React/Vite experiment management, data validation, research views, Pareto and Zoo browsing, robustness display, PyTorch/ONNX export, inference controls, retry, and selected-model training/validation curves. `npm run build` succeeds; the JS bundle emits a chunk-size advisory.
- Implemented Streamlit overview, comparisons, details, Pareto, and JSON/CSV report downloads. It only calls FastAPI and takes its own bearer token. AppTest confirms it starts without a token or direct database connection.
- Implemented checksum-verified dataset preparation and dataset image-folder auditing. A local audit JSON is generated under ignored dataset storage.
- End-to-end application pilot completed with 2 candidate evaluations, 1 epoch, and CUDA on the RTX 5050 Laptop GPU. Held-out test accuracy 0.597944 over 1,654 examples, final test loss 1.0547; peak allocated CUDA memory 1,082,368 bytes. These are smoke-run results only, not reliable accuracy/generalization estimates.
- Matched AIDERv2 comparison completed for five strategies × three seeds, with equal two-evaluation budgets, one epoch and a ten-batch train/validation cap. All runs used the same official partitions and full test evaluation. Mean test accuracy ± SD: Random Search 0.325 ± 0.056, GA 0.289 ± 0.043, Hill Climbing 0.338 ± 0.065, Simulated Annealing 0.338 ± 0.065, NSGA-II 0.325 ± 0.056. Reports and plots: `experiments/phase5-aiderv2-study-capped/benchmark_20261209T145906Z_b6e79994/`. The sample size/budget only verifies the benchmark mechanics.
- Second API/worker run enabled corruption robustness and calibration. It completed 2 candidate evaluations on CUDA, reported full-test corruption scores and validation calibration/shift metrics, and successfully uploaded PyTorch and ONNX artifacts. ONNX passed structural graph checking; ONNX Runtime is absent, so numerical runtime equivalence remains unverified. An unseen-image API inference demonstration is saved alongside the experiment report.
- Adaptive API/worker run completed the configured 15 evaluations. The controller selected Genetic Algorithm initially and at the checkpoint, with no actual strategy switch; held-out accuracy was 0.343 over 1,654 examples and best validation accuracy was 0.379. The first result delivery uncovered JSON serialization and duplicate-architecture persistence bugs. Both paths are fixed and regression-tested: dataclasses/non-finite values are normalized for strict JSON, and repeated evaluations of one genome are deduplicated for the architecture catalog while all evaluation records remain in the experiment result. The successful API record is `experiments/phase5-aiderv2-pilot/56787fd0-92bb-4d6f-b2bf-8ac1aa976710.json`.
- Adaptive checkpoint scheduling now excludes unscored population entries and uses the runner's actual evaluation count. The Phase 3 integration regression includes unscored candidates at the segment boundary and verifies the exact switch budget.
- Job recovery: stale active jobs are marked failed/cancelled after the configurable one-hour lease, and failed/cancelled experiments can be retried. Retries preserve config/lineage but do not restore optimizer internals exactly.
- Test suite: `.venv\\Scripts\\python.exe -m pytest -q`: 74 passed (one Starlette/httpx deprecation warning). `npm.cmd test -- --run`: 3 passed. `npm.cmd run build`: succeeds with a 752 KB chunk advisory. A clean SQLite migration and real local API/worker CUDA jobs passed.

## Staged implementation plan

The local implementation steps above are complete. Public deployment is out of scope for the current request. Remaining outside local code include service provisioning/credentials, durable hosted object storage, production auth/user management, ONNX Runtime parity verification, and stronger full-budget/multi-seed research with ablations. The current controller has weak held-out evidence and did not switch on AIDERv2; the fixed-strategy comparison is a capped systems pilot, not a scientific conclusion. Retry starts a new segment rather than restoring optimizer internals.

## Out of scope without external credentials/accounts

Actual Vercel, Render, Streamlit Community Cloud, Supabase, and object-storage deployment cannot be performed from this repository environment. Do not claim external deployment. Use local SQLite by default and environment-configured PostgreSQL/object storage interfaces so deployment can be completed when credentials and account settings are provided.
