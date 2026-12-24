# EVOLVE-NET architecture

## Local and target service boundaries

```mermaid
flowchart LR
    React[React + TypeScript\nProduct and research interface]
    API[FastAPI\nAuth, APIs, orchestration]
    DB[(SQLite locally\nPostgreSQL when configured)]
    Worker[Python compute worker\nLocal machine / external GPU]
    NAS[Existing PyTorch NAS engine\nSearch, training, evaluation]
    Files[Local artifacts and datasets\nObject storage is a hosted option]

    React -->|user token| API
    API --> DB
    API -->|queued job, progress, results| Worker
    Worker --> NAS
    Worker -->|read registered dataset| Files
    Worker -->|upload checkpoints and reports| API
    API -->|authorized artifact download| React
```

The React application uses versioned FastAPI routes for product workflows and research analytics. Only FastAPI reads or writes the structured database. The worker executes the existing search engine outside the API process and reports progress/results using its separate worker credential. Local development uses SQLite and filesystem artifacts; hosted PostgreSQL and durable object storage still need external setup.

## Experiment lifecycle

```mermaid
sequenceDiagram
    participant User
    participant Client as React application
    participant API as FastAPI
    participant DB as SQL database
    participant Worker as Compute worker
    participant NAS as PyTorch NAS engine

    User->>Client: Configure an experiment
    Client->>API: Submit authenticated request
    API->>DB: Save queued experiment
    API-->>Client: Return experiment ID
    Worker->>API: Claim a compatible job
    API->>DB: Mark running and start worker lease
    Worker->>NAS: Run search and evaluate candidates
    loop Candidate progress
        NAS-->>Worker: Metrics and search state
        Worker->>API: Progress and heartbeat
        API->>DB: Save progress event
    end
    Worker->>API: Upload model artifacts
    Worker->>API: Submit final result
    API->>DB: Save experiment and architecture records
    Client->>API: Poll status, metrics, and history
    API-->>Client: Return owner-scoped results
```

Adaptive search, Search Doctor, Architecture Memory, surrogates, robustness, and calibration all remain in the existing Python NAS/analytics modules. The interfaces configure jobs and visualize stored outputs; they do not duplicate these methods.

## Hosting direction

The intended hosting targets are Vercel (React), Render (FastAPI), and Supabase (PostgreSQL). Docker Compose is an optional local run mode, not a hosted deployment requirement. No public services are deployed by this repository. Training jobs should run on a local GPU or external compute service, and large artifacts should use durable object storage once configured.

## Result schema versions

Stored experiment results carry `result_schema_version`. Records without it are older and must still render.

| Version | Added |
|---|---|
| (none) | Baseline result fields: `final_test_metrics`, `evaluations`, `dataset`, `search_history`, `artifacts`. |
| `evolve-result-1.1` | The version marker itself. Later optional fields (for example `final_test_metrics.confusion_matrix` and `review`) are added under this scheme and are never required. |

## Optional result and record fields

Readers must treat every field below as possibly missing.

| Field | Meaning |
|---|---|
| `result.final_test_metrics.confusion_matrix`, per-class scores | Test-set detail for the selected model. |
| `result.review` | Wrong-prediction images and heat maps. |
| `result.baseline_comparison`, `result.final_retrain` | Present only when asked for. |
| `result.pruned_candidate_count`, `result.search_seconds_saved_estimate` | Early stopping of weak candidates. |
| `result.resumed_from`, `result.resumed_evaluation_count` | The run continued from a stopped one. |
| `metrics.reused_from_earlier_run` | This candidate was measured by the earlier run. |
| `progress.current_candidate`, `epoch`, `epochs_total`, `epoch_val_accuracy`, `candidate_accuracies`, `gpu_*` | Live progress. |
| `experiment.notes`, `tags`, `resumable_evaluations` | Organising and resuming runs. |
