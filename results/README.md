# Result summaries and local run outputs

The intended publication summary layout is intentionally shallow, but **this uploaded repository ZIP does not currently include these `res-*.txt` files**:

```text
results/48/<representation>/
    res-A.txt
    res-Mw.txt
    res-PDI.txt
```

There should be nine representation directories and three summaries per representation (27 summaries total). Restore the original reports before public release if they are intended to be included; the hyperparameter JSON files are present but do not themselves replace the training/test metric summaries.

Each `res-*.txt` records:

- seed and CV-fold count;
- mean training/validation metrics for the six regressors;
- final train/test metrics;
- the exact model hyperparameter block used for that run.

The same hyperparameters are also archived as machine-readable JSON in `ml/hyperparameters/`.

Running `ml/scripts/train_models.py` creates the complete working directory one level deeper:

```text
results/48/<representation>/<target>/
```

That generated target directory may contain `1/`–`5/`, `csv/`, `models/`, `split/`, figures and preprocessing records. Those files are useful locally but are not committed by default.

The canonical seed-48 record split is separately stored once in `data/split/`.

This GitHub-ready package excludes `web_app/` and does not include any deployed Web-model pipelines.
