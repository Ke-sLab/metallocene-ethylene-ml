"""Exhaustive hyperparameter search for metallocene-ethylene regression.

Place this file at ``ml/scripts/grid_search_all.py`` in the project repository.
Run from the repository root::

    python ml/scripts/grid_search_all.py

Each feature/target NPY is split into training and held-out test records.
Hyperparameters are selected solely by five-fold training-set CV (mean R2).
The best estimator is refitted on the training subset before test evaluation.
Only the full candidate grids are available; subset filters do not shrink grids.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

try:
    from sklearn.utils._tags import RegressorTags
except ImportError:
    RegressorTags = None


# Compatibility with CatBoost versions predating scikit-learn's new tag API.
if (
    RegressorTags is not None
    and hasattr(BaseEstimator, "__sklearn_tags__")
    and not hasattr(CatBoostRegressor, "__sklearn_tags__")
):
    def _catboost_regressor_tags(self):
        tags = BaseEstimator.__sklearn_tags__(self)
        tags.estimator_type = "regressor"
        tags.target_tags.required = True
        tags.regressor_tags = RegressorTags()
        return tags

    CatBoostRegressor.__sklearn_tags__ = _catboost_regressor_tags


class GridCatBoostRegressor(CatBoostRegressor):
    """Expose regressor tags for cross-validation and parallel scoring."""

    if RegressorTags is not None and hasattr(BaseEstimator, "__sklearn_tags__"):
        def __sklearn_tags__(self):
            tags = BaseEstimator.__sklearn_tags__(self)
            tags.estimator_type = "regressor"
            tags.target_tags.required = True
            tags.regressor_tags = RegressorTags()
            return tags


ROOT = Path(__file__).resolve().parents[2]
TARGETS = ("A", "Mw", "PDI")
MODELS = ("RF", "GBR", "SVR", "KNN", "XGB", "CatBoost")
MODEL_CLASSES = {
    "RF": RandomForestRegressor,
    "GBR": GradientBoostingRegressor,
    "SVR": SVR,
    "KNN": KNeighborsRegressor,
    "XGB": XGBRegressor,
    "CatBoost": GridCatBoostRegressor,
}
MODEL_LABELS = {
    "RF": "RandomForestRegressor",
    "GBR": "GradientBoostingRegressor",
    "SVR": "SVR",
    "KNN": "KNeighborsRegressor",
    "XGB": "XGBRegressor",
    "CatBoost": "CatBoostRegressor",
}
LEARNING_RATES = [0.1, 0.15, 0.2, 0.25, 0.3, 0.4]
ESTIMATOR_COUNTS = [100, 200, 300, 500]
TREE_DEPTHS = list(range(1, 8))
FULL_GRIDS = {
    "RF": {
        "model__n_estimators": [50, 100, 150, 200],
        "model__max_depth": list(range(1, 10)),
    },
    "GBR": {
        "model__n_estimators": ESTIMATOR_COUNTS,
        "model__learning_rate": LEARNING_RATES,
        "model__max_depth": TREE_DEPTHS,
    },
    "SVR": {
        "model__C": [0.1, 0.5, 1, 10, 15, 20],
        "model__epsilon": [0.01, 0.05, 0.1, 1, 2],
    },
    "KNN": {"model__n_neighbors": list(range(1, 10))},
    "XGB": {
        "model__n_estimators": ESTIMATOR_COUNTS,
        "model__learning_rate": LEARNING_RATES,
        "model__max_depth": TREE_DEPTHS,
    },
    "CatBoost": {
        "model__iterations": ESTIMATOR_COUNTS,
        "model__learning_rate": LEARNING_RATES,
        "model__depth": TREE_DEPTHS,
    },
}


def replace_inf_with_nan(X):
    """Replace non-finite numerical inputs before fold-fitted imputation."""
    if isinstance(X, pd.DataFrame):
        return X.replace([np.inf, -np.inf], np.nan)
    array = np.asarray(X, dtype=np.float64).copy()
    array[np.isinf(array)] = np.nan
    return array


def make_pipeline(model):
    return Pipeline([
        ("replace_inf", FunctionTransformer(replace_inf_with_nan, validate=False)),
        ("imputer", SimpleImputer(strategy="mean", keep_empty_features=False)),
        ("scaler", StandardScaler()),
        ("model", clone(model)),
    ])


def model_kwargs(name, seed):
    defaults = {
        "RF": {"random_state": seed, "n_jobs": 1},
        "GBR": {"random_state": seed},
        "SVR": {"kernel": "rbf"},
        "KNN": {},
        "XGB": {
            "objective": "reg:squarederror", "verbosity": 0,
            "n_jobs": 1, "random_state": seed,
        },
        "CatBoost": {
            "verbose": False, "allow_writing_files": False,
            "thread_count": 1, "random_seed": seed,
        },
    }
    return defaults[name].copy()


def make_model(name, seed):
    return MODEL_CLASSES[name](**model_kwargs(name, seed))


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def digest_json(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=True, default=str).encode("utf-8")
    ).hexdigest()


def save_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2, ensure_ascii=True, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def resolve_project_path(path):
    path = Path(path).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def discover_files(directory, group=None, target=None):
    if not directory.is_dir():
        raise FileNotFoundError(f"NPY directory not found: {directory}")
    datasets = []
    for path in sorted(directory.glob("*.npy")):
        if "_" not in path.stem:
            continue
        target_name, representation = path.stem.split("_", 1)
        if target_name not in TARGETS or not representation:
            continue
        if group and representation != group:
            continue
        if target and target_name != target:
            continue
        datasets.append((path, representation, target_name))
    datasets.sort(key=lambda item: (item[1], TARGETS.index(item[2])))
    if not datasets:
        raise FileNotFoundError(f"No matching NPY files: directory={directory}, group={group}, target={target}")
    return datasets


def load_data(path):
    """Load the existing project NPY schema without changing feature definitions."""
    rows = np.load(path, allow_pickle=True)
    if len(rows) < 5:
        raise ValueError(f"Insufficient records: {path}")
    first = rows[0]
    if "rdkit_descriptor" in first:
        feature_key, names_key, flags = "rdkit_descriptor", "r_f", (1, 0)
    elif "mix_descriptor" in first:
        feature_key, names_key, flags = "mix_descriptor", "mix_f", (0, 1)
    else:
        raise KeyError(f"Missing rdkit_descriptor or mix_descriptor in {path.name}")
    x = np.asarray([row[feature_key] for row in rows], dtype=np.float64)
    y = np.asarray([row["y"] for row in rows], dtype=np.float64)
    if x.ndim != 2 or x.shape[1] == 0 or not np.isfinite(y).all():
        raise ValueError(f"Invalid feature matrix or non-finite target values: {path}")
    names = list(map(str, first.get(names_key, [f"feature_{i}" for i in range(x.shape[1])])))
    if len(names) != x.shape[1]:
        names = [f"feature_{i}" for i in range(x.shape[1])]
    return pd.DataFrame(x, columns=names), pd.Series(y), flags


def regression_metrics(y_true, y_pred):
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def write_split_audit(output_dir, filename, train_indices, test_indices, splitter):
    """Save the held-out split and the validation fold assignment."""
    output_dir.mkdir(parents=True, exist_ok=True)
    train_indices = np.asarray(train_indices, dtype=int)
    test_indices = np.asarray(test_indices, dtype=int)
    pd.DataFrame({"record_index_zero_based": train_indices}).to_csv(
        output_dir / f"{filename}_train_indices.csv", index=False,
    )
    pd.DataFrame({"record_index_zero_based": test_indices}).to_csv(
        output_dir / f"{filename}_test_indices.csv", index=False,
    )
    folds = np.full(len(train_indices), -1, dtype=int)
    for fold, (_, validation_positions) in enumerate(splitter.split(train_indices), start=1):
        folds[validation_positions] = fold
    pd.DataFrame({
        "record_index_zero_based": train_indices,
        "validation_fold": folds,
    }).to_csv(output_dir / f"{filename}_cv_fold_assignments.csv", index=False)


def save_summary(path, document):
    records = []
    cv_selected = []
    for run in document["runs"].values():
        for name, item in run["models"].items():
            test = item["test_metrics"]
            records.append({
                "npy": run["npy"], "representation": run["representation"],
                "target": run["target"], "model": name,
                "best_val_cv_r2": item["best_cv_r2"], "cv_std": item["cv_std"],
                "test_r2": test["R2"], "test_mae": test["MAE"],
                "test_rmse": test["RMSE"],
                "best_params": json.dumps(item["search_params"], sort_keys=True),
                "n_samples": run["n_samples"], "n_features": run["n_features"],
            })
        if all(name in run["models"] for name in MODELS):
            best_name = max(MODELS, key=lambda name: run["models"][name]["best_cv_r2"])
            cv_selected.append({
                "representation": run["representation"],
                "target": run["target"], "selected_model": best_name,
                "selection_score_mean_cv_r2": run["models"][best_name]["best_cv_r2"],
            })
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(path, index=False)
    pd.DataFrame(cv_selected, columns=[
        "representation", "target", "selected_model", "selection_score_mean_cv_r2",
    ]).to_csv(path.parent / "model_selection_cv_only.csv", index=False)


def display_record(rep, target, model, item, cached=False):
    prefix = "CACHED" if cached else "DONE"
    test = item["test_metrics"]
    print(
        f"[{prefix}] {rep}/{target}/{model} | CV R2={item['best_cv_r2']:.5f} "
        f"| Test R2={test['R2']:.5f}, MAE={test['MAE']:.5f}, RMSE={test['RMSE']:.5f} "
        f"| best={item['search_params']}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Exhaustive five-fold grid search for all dataset/model combinations.")
    parser.add_argument("--group", default=None, help="Optional representation-name filter.")
    parser.add_argument("--target", choices=TARGETS, default=None, help="Optional target filter.")
    parser.add_argument("--model", choices=MODELS, default=None, help="Optional model filter (full grid still used).")
    parser.add_argument("--seed", type=int, default=48, help="Record split and CV seed (default: 48).")
    parser.add_argument("--folds", type=int, default=5, help="Number of training-set CV folds (default: 5).")
    parser.add_argument("--test-size", type=float, default=0.2, help="Held-out fraction (default: 0.2).")
    parser.add_argument("--n-jobs", type=int, default=4, help="Parallel GridSearchCV workers (default: 4).")
    parser.add_argument("--npy-dir", default="data/derived", help="Input NPY directory relative to the repo root.")
    parser.add_argument("--params", default="ml/best_hyperparameters.txt", help="Saved best-parameter JSON text path.")
    parser.add_argument("--force", action="store_true", help="Recompute existing completed model searches.")
    args = parser.parse_args()
    if not 0.0 < args.test_size < 1.0 or args.folds < 2:
        parser.error("Require 0 < --test-size < 1 and --folds >= 2.")

    npy_dir = resolve_project_path(args.npy_dir)
    parameters_path = resolve_project_path(args.params)
    datasets = discover_files(npy_dir, args.group, args.target)
    models = (args.model,) if args.model else MODELS
    candidates_per_dataset = sum(math.prod(len(v) for v in FULL_GRIDS[name].values()) for name in models)
    # Keep the existing full-search JSON metadata compatible with earlier runs.
    settings = {
        "seed": args.seed, "folds": args.folds, "test_size": args.test_size,
        "preset": "full", "grid_sha256": digest_json(FULL_GRIDS),
    }

    if parameters_path.is_file():
        document = json.loads(parameters_path.read_text(encoding="utf-8-sig"))
        if document.get("format") != "metallocene_best_params_v1":
            raise ValueError("Unexpected best-parameter file format. Choose another --params path.")
        if document.get("settings") != settings:
            raise ValueError("Saved split/CV/grid settings differ. Choose another --params path.")
    else:
        document = {"format": "metallocene_best_params_v1", "settings": settings, "runs": {}}

    output_dir = ROOT / "results" / str(args.seed) / "grid_search_all"
    print(f"Input NPY files: {len(datasets)}; models: {', '.join(models)}")
    print(f"Full grids only; split seed={args.seed}, CV folds={args.folds}, test fraction={args.test_size:.0%}")
    print(f"Grid candidates: {candidates_per_dataset * len(datasets):,}; "
          f"CV fits: {candidates_per_dataset * len(datasets) * args.folds:,}")
    print("The held-out test subset is excluded from grid-search scoring and model selection.")

    for number, (npy_path, representation, target) in enumerate(datasets, start=1):
        key = npy_path.name
        try:
            relative_path = npy_path.relative_to(ROOT).as_posix()
        except ValueError:
            relative_path = str(npy_path)
        file_digest = sha256_file(npy_path)
        X, y, flags = load_data(npy_path)
        train_idx, test_idx = train_test_split(
            np.arange(len(X)), test_size=args.test_size,
            random_state=args.seed, shuffle=True,
        )
        if len(train_idx) < args.folds:
            raise ValueError(f"Too few training records for CV: {key}")
        cv = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        write_split_audit(output_dir / "splits", npy_path.stem, train_idx, test_idx, cv)

        run = document["runs"].get(key)
        if run is not None:
            if run["npy_sha256"] != file_digest or run["npy"] != relative_path:
                raise ValueError(f"Dataset file changed since saved search: {key}")
        else:
            run = {
                "npy": relative_path, "representation": representation, "target": target,
                "npy_sha256": file_digest, "n_samples": len(X),
                "n_features": X.shape[1], "if_rdkit": flags[0],
                "if_mix": flags[1], "models": {},
            }
            document["runs"][key] = run

        print(f"[{number}/{len(datasets)}] {key}: train={len(train_idx)}, test={len(test_idx)}", flush=True)
        for name in models:
            existing = run["models"].get(name)
            if existing and not args.force:
                display_record(representation, target, name, existing, cached=True)
                continue
            print(f"  Searching {name}: {math.prod(len(v) for v in FULL_GRIDS[name].values())} candidates", flush=True)
            search = GridSearchCV(
                estimator=make_pipeline(make_model(name, args.seed)),
                param_grid=FULL_GRIDS[name], scoring="r2", cv=cv,
                n_jobs=args.n_jobs, refit=True, return_train_score=False,
                error_score="raise", verbose=0,
            )
            search.fit(X.iloc[train_idx], y.iloc[train_idx])
            best_params = {
                key.replace("model__", ""): value.item() if isinstance(value, np.generic) else value
                for key, value in search.best_params_.items()
            }
            # Only the training-fold CV scores determine the best parameters.
            cv_score = float(search.best_score_)
            cv_std = float(search.cv_results_["std_test_score"][search.best_index_])
            details = output_dir / representation / target
            details.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(search.cv_results_).to_csv(details / f"{name}_all_parameters.csv", index=False)

            # The test set is accessed only after the winning CV configuration has been fixed.
            predictions = search.best_estimator_.predict(X.iloc[test_idx])
            item = {
                "name": name, "class": MODEL_LABELS[name], "args": [],
                "kwargs": {**model_kwargs(name, args.seed), **best_params},
                "search_params": best_params,
                "best_cv_r2": cv_score, "cv_std": cv_std,
                "test_metrics": regression_metrics(y.iloc[test_idx], predictions),
            }
            run["models"][name] = item
            save_json_atomic(parameters_path, document)
            save_summary(output_dir / "summary.csv", document)
            display_record(representation, target, name, item)

    save_json_atomic(parameters_path, document)
    save_summary(output_dir / "summary.csv", document)
    count = sum(len(run["models"]) for run in document["runs"].values())
    print(f"Completed: {count} model searches across {len(document['runs'])} datasets.")
    print(f"Best-parameter file: {parameters_path}")
    print(f"Search results: {output_dir}")


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr, flush=True)
        sys.exit(130 if isinstance(exc, KeyboardInterrupt) else 1)
