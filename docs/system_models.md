# How EVOLVE-NET's own models were trained and evaluated

Three trained models belong to the system. Their results are shown on the Search intelligence page.

| Model | What it does | Trained by | Training data |
|---|---|---|---|
| Meta-controller | Picks a starting search strategy | `train_controller` in `backend/app/nas/meta_controller.py` | Logged strategy outcomes per problem (`meta_search_dataset.json`) |
| Surrogate | Guesses a candidate's metrics before training it | `train_surrogate` in `backend/app/nas/phase4_surrogate.py` | Completed evaluations in the architecture memory |
| Reference CNN | Classifies the AIDERv2 demonstration images | A recorded architecture search | See `MODEL_TRAINING_OVERVIEW.md` |

## How they are evaluated

- **Meta-controller:** the held-out result saved at training time, plus leave-one-problem-group-out. In each fold a copy of the chosen estimator is refitted without that problem. Tied problems have no single right answer, so they count for regret but not for accuracy.
- **Surrogate:** R², MAE and RMSE recorded at training time (measured by a model fitted on the training split only). The plot and rank agreement replay the same held-out split through the saved model, which was refitted on training plus validation data, so its errors differ slightly. Rank agreement is measured inside each task, because pooled R² is raised by differences between datasets.
- **Reference CNN:** the saved checkpoint is replayed on the stored test split and must give the recorded number of correct images.

## Regenerating the report

Run this on the machine that holds the trained files, and again after every retraining:

```powershell
.venv\Scripts\python.exe scripts\evaluate_system_models.py
```

Saved models are only read. Joblib files can execute code when loaded, so use locally trained files only.
The current evidence for the controller is far too small to judge it; it needs many more labeled problem groups (see `PHASEWISE_SPLIT.md`).
