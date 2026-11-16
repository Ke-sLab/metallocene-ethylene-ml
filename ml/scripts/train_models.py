# -*- coding: utf-8 -*-
"""Train and evaluate the six regressors for one target/representation configuration.

The numerical workflow matches the archived seed-48 runs: an 80/20 split, five-fold
cross-validation on the training partition, pipeline-fitted preprocessing, and the same
MAE/RMSE/R2 calculations and saved artifacts. Model settings are read from the
configuration-specific JSON file.
"""

import os
import re
import argparse
import json
import joblib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn

from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.svm import SVR
from tqdm import tqdm

from xgboost import XGBRegressor
from catboost import CatBoostRegressor

os.environ["LOKY_MAX_CPU_COUNT"] = "4"


def replace_inf_with_nan(X):
    if isinstance(X, pd.DataFrame):
        return X.replace([np.inf, -np.inf], np.nan)

    X_array = np.asarray(X, dtype=np.float64).copy()
    X_array[np.isinf(X_array)] = np.nan
    return X_array


def build_pipeline(base_model):
    return Pipeline([
        ("replace_inf", FunctionTransformer(replace_inf_with_nan, validate=False)),
        ("imputer", SimpleImputer(strategy="mean", keep_empty_features=False)),
        ("scaler", StandardScaler()),
        ("model", clone(base_model)),
    ])


def make_run_dir(res_folder, seed_value):
    parts = res_folder.replace("\\", "/").split("/")
    parts = [p for p in parts if p]
    if len(parts) == 1:
        return os.path.join(parts[0], str(seed_value))
    return os.path.join(parts[0], str(seed_value), *parts[1:])


def feature_names_from_one_data(d0, config_dict):
    names = []

    if config_dict.get("if_rdkit") == "1":
        if "r_f" in d0:
            names += [str(x) for x in d0["r_f"]]
        else:
            names += [f"rdkit_{i}" for i in range(len(d0.get("rdkit_descriptor", [])))]

    if config_dict.get("if_mix") == "1":
        if "mix_f" in d0:
            names += [str(x) for x in d0["mix_f"]]
        else:
            names += [f"mix_{i}" for i in range(len(d0.get("mix_descriptor", [])))]

    return names


def make_feature_names(datas, config_dict, n_features):
    names = []

    for data in datas:
        if len(data) > 0:
            names += feature_names_from_one_data(data[0], config_dict)

    if len(names) != n_features:
        print("Warning: feature-name count does not match the feature matrix; using feature_0, feature_1, ...")
        names = [f"feature_{i}" for i in range(n_features)]

    return names


def get_preprocessing_feature_info(fitted_pipeline, generated_feature_names):
    """Return the features retained by the fitted SimpleImputer.

    With strategy="mean" and keep_empty_features=False, a column that is entirely
    missing in the fitted training partition is removed from transformed model input.
    Validation and test data use the transform fitted on the training partition.
    """
    if "imputer" not in fitted_pipeline.named_steps:
        raise KeyError("The pipeline does not contain an imputer step.")

    imputer = fitted_pipeline.named_steps["imputer"]
    statistics = np.asarray(imputer.statistics_, dtype=np.float64)
    generated_feature_names = [str(x) for x in generated_feature_names]

    if len(statistics) != len(generated_feature_names):
        raise ValueError(
            "SimpleImputer.statistics_ length does not match the generated feature-name count: "
            f"{len(statistics)} vs {len(generated_feature_names)}"
        )

    retained_mask = ~np.isnan(statistics)
    effective_names = [
        name for name, keep in zip(generated_feature_names, retained_mask) if keep
    ]
    dropped_names = [
        name for name, keep in zip(generated_feature_names, retained_mask) if not keep
    ]

    return {
        "generated_count": len(generated_feature_names),
        "effective_count": len(effective_names),
        "dropped_count": len(dropped_names),
        "effective_names": effective_names,
        "dropped_names": dropped_names,
    }


def save_preprocessing_feature_info(output_dir, info, prefix="preprocessing"):
    """Save generated/effective dimensions and all-missing features removed by preprocessing."""
    os.makedirs(output_dir, exist_ok=True)

    pd.DataFrame([
        {
            "scikit_learn_version": sklearn.__version__,
            "imputer_strategy": "mean",
            "keep_empty_features": False,
            "generated_feature_count": info["generated_count"],
            "effective_feature_count": info["effective_count"],
            "dropped_all_missing_feature_count": info["dropped_count"],
        }
    ]).to_csv(
        os.path.join(output_dir, f"{prefix}_summary.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    pd.Series(info["effective_names"], name="feature_name").to_csv(
        os.path.join(output_dir, f"{prefix}_feature_names_effective.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    pd.Series(info["dropped_names"], name="feature_name").to_csv(
        os.path.join(output_dir, f"{prefix}_dropped_all_missing_features.csv"),
        index=False,
        encoding="utf-8-sig",
    )


def print_preprocessing_feature_info(label, info):
    """Print generated/effective preprocessing dimensions."""
    print(f"[{label}] generated features: {info['generated_count']}")
    print(f"[{label}] effective features: {info['effective_count']}")
    print(f"[{label}] dropped all-missing training features: {info['dropped_count']}")
    if info["dropped_names"]:
        print(f"[{label}] dropped feature names: {', '.join(info['dropped_names'])}")


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def make_res_filename(res_folder):
    """Build the result filename from the final component of res_folder.

    Examples: res/A -> res-A.txt; res/Mw -> res-Mw.txt.
    """
    normalized = str(res_folder).replace("\\", "/").strip("/")
    parts = [p for p in normalized.split("/") if p]

    if not parts:
        return "res.txt"

    label = parts[-1]
    return f"res-{label}.txt"


def load_model_specs(path):
    """Load the six final hyperparameter specifications for this target/representation."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Hyperparameter file not found: {path}")

    payload = json.loads(path.read_text(encoding="utf-8"))
    specs = payload.get("models")
    if not isinstance(specs, list) or len(specs) != 6:
        raise ValueError(f"Expected six model specifications in {path}")

    expected_classes = [
        "RandomForestRegressor",
        "GradientBoostingRegressor",
        "SVR",
        "KNeighborsRegressor",
        "XGBRegressor",
        "CatBoostRegressor",
    ]
    actual_classes = [str(item.get("class", "")) for item in specs]
    if actual_classes != expected_classes:
        raise ValueError(
            "Model specification order/classes do not match the training workflow:\n"
            f"expected={expected_classes}\nactual={actual_classes}"
        )
    return specs


def build_models_from_specs(specs):
    """Instantiate the six regressors from the archived hyperparameter JSON."""
    factories = {
        "RandomForestRegressor": RandomForestRegressor,
        "GradientBoostingRegressor": GradientBoostingRegressor,
        "SVR": SVR,
        "KNeighborsRegressor": KNeighborsRegressor,
        "XGBRegressor": XGBRegressor,
        "CatBoostRegressor": CatBoostRegressor,
    }

    models = []
    for spec in specs:
        cls_name = spec["class"]
        args = spec.get("args", [])
        kwargs = spec.get("kwargs", {})
        if cls_name not in factories:
            raise ValueError(f"Unsupported model class: {cls_name}")
        models.append(factories[cls_name](*args, **kwargs))
    return models


def format_models_code_block(specs):
    """Render model settings using the same textual style as the archived result files."""
    pieces = ["models = ["]
    for spec in specs:
        cls_name = spec["class"]
        rendered_args = []
        for value in spec.get("args", []):
            rendered_args.append(f'"{value}"' if isinstance(value, str) else repr(value))
        rendered_kwargs = []
        for key, value in spec.get("kwargs", {}).items():
            rendered = f'"{value}"' if isinstance(value, str) else repr(value)
            rendered_kwargs.append(f"{key}={rendered}")
        pieces.append(f"    {cls_name}({', '.join(rendered_args + rendered_kwargs)}),")
    pieces.append("]")
    return "\n".join(pieces)


# ============================================================
# Read run configuration
# ============================================================
parser = argparse.ArgumentParser(description="Train the six regression models for one target/representation configuration.")
parser.add_argument("--config", default="config.txt", help="Path to a config file.")
parser.add_argument("--project-root", default=None, help="Repository root used to resolve relative NPY/result paths. Defaults to the current working directory.")
parser.add_argument("--validate-only", action="store_true", help="Validate config, NPY inputs and archived hyperparameters, then exit before training.")
args = parser.parse_args()
CONFIG_PATH = Path(args.config).expanduser().resolve()
PROJECT_ROOT = Path(args.project_root).expanduser().resolve() if args.project_root else Path.cwd().resolve()
os.chdir(PROJECT_ROOT)

config_dict = {}

with CONFIG_PATH.open("r", encoding="utf-8") as file:
    for line in file:
        line = line.strip()
        if line and not line.startswith("#") and ":" in line:
            key, value = line.split(":", 1)
            config_dict[key.strip()] = value.strip()

print("Config:", CONFIG_PATH)
print(config_dict)
print("scikit-learn version:", sklearn.__version__)
print("SimpleImputer: strategy=mean, keep_empty_features=False")

ml_npy = [x.strip() for x in config_dict["npy_path"].split(",") if x.strip()]

# ============================================================
# Read input data
# ============================================================
datas = [np.load(path, allow_pickle=True) for path in ml_npy]

sample_counts = [len(data) for data in datas]
if len(set(sample_counts)) != 1:
    raise ValueError(f"NPY inputs have different sample counts: {sample_counts}")

xs = []
ys = None

for data in datas:
    x_this = []
    y_this = []

    for d in tqdm(data):
        xt = []

        if config_dict.get("if_rdkit") == "1":
            xt += list(d["rdkit_descriptor"])

        if config_dict.get("if_mix") == "1":
            xt += list(d["mix_descriptor"])

        x_this.append(xt)
        y_this.append(d["y"])

    xs.append(x_this)

    if ys is None:
        ys = y_this
    else:
        if not np.allclose(np.asarray(ys, dtype=float), np.asarray(y_this, dtype=float), equal_nan=True):
            raise ValueError("Target values differ across NPY inputs; check sample order.")

x = []
for i in range(len(xs[0])):
    row = []
    for j in range(len(xs)):
        row += xs[j][i]
    x.append(row)

features = np.asarray(x, dtype=np.float64)
labels = np.asarray(ys, dtype=np.float64)

if features.ndim == 1:
    features = features.reshape(1, -1)

X_raw = pd.DataFrame(features)
y = pd.Series(labels)

feature_names = make_feature_names(datas, config_dict, X_raw.shape[1])
X_raw.columns = feature_names

seed = [int(s) for s in config_dict["seed"].split(",")]
n_splits = int(config_dict["n_splits"])
res_folder = config_dict["res_folder"]

# Build the result filename from res_folder, e.g. res/A -> res-A.txt
res_filename = make_res_filename(res_folder)
print("Result txt filename:", res_filename)

print("X shape:", X_raw.shape)
print("NaN count:", int(X_raw.isna().sum().sum()))
print("Inf count:", int(np.isinf(X_raw.to_numpy(dtype=float)).sum()))


# ============================================================
# Load the archived final hyperparameters for this exact target/representation.
# ============================================================

hyperparameters_file = config_dict.get("hyperparameters_file")
if not hyperparameters_file:
    raise KeyError("Config must define hyperparameters_file")

hyperparameters_path = Path(hyperparameters_file)
if not hyperparameters_path.is_absolute():
    hyperparameters_path = PROJECT_ROOT / hyperparameters_path

model_specs = load_model_specs(hyperparameters_path)
models = build_models_from_specs(model_specs)

print("Hyperparameters:", hyperparameters_path)
print(format_models_code_block(model_specs))

if args.validate_only:
    print("VALIDATION OK")
    raise SystemExit(0)


# ============================================================
# Model fitting
# ============================================================
for s in seed:
    run_dir = make_run_dir(res_folder, s)
    os.makedirs(run_dir, exist_ok=True)

    split_dir = os.path.join(run_dir, "split")
    final_model_dir = os.path.join(run_dir, "models")
    final_csv_dir = os.path.join(run_dir, "csv")

    os.makedirs(split_dir, exist_ok=True)
    os.makedirs(final_model_dir, exist_ok=True)
    os.makedirs(final_csv_dir, exist_ok=True)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw,
        y,
        test_size=0.2,
        random_state=s,
    )

    # Save split information
    pd.DataFrame({"train_index": X_train_raw.index}).to_csv(
        os.path.join(split_dir, "train_indices.csv"),
        index=False,
    )
    pd.DataFrame({"test_index": X_test_raw.index}).to_csv(
        os.path.join(split_dir, "test_indices.csv"),
        index=False,
    )

    X_train_raw.to_csv(os.path.join(split_dir, "X_train_raw.csv"), index=True)
    X_test_raw.to_csv(os.path.join(split_dir, "X_test_raw.csv"), index=True)
    y_train.to_csv(os.path.join(split_dir, "y_train.csv"), index=True, header=["y"])
    y_test.to_csv(os.path.join(split_dir, "y_test.csv"), index=True, header=["y"])

    # Keep feature_names.csv for compatibility with the existing workflow,
    # and also save an explicitly named generated-feature list.
    pd.Series(feature_names, name="feature_name").to_csv(
        os.path.join(split_dir, "feature_names.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    pd.Series(feature_names, name="feature_name").to_csv(
        os.path.join(split_dir, "feature_names_generated.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=s)

    all_fold_results = {
        base_model.__class__.__name__: {
            "train_mae": [],
            "train_rmse": [],
            "train_r2": [],
            "val_mae": [],
            "val_rmse": [],
            "val_r2": [],
        }
        for base_model in models
    }

    # --------------------------------------------------------
    # K-fold cross-validation within the training partition
    # --------------------------------------------------------
    for fold, (train_index, val_index) in enumerate(kf.split(X_train_raw), 1):
        print(f"Processing seed {s}, fold {fold}/{n_splits}")

        X_fold_train = X_train_raw.iloc[train_index]
        X_fold_val = X_train_raw.iloc[val_index]
        y_fold_train = y_train.iloc[train_index]
        y_fold_val = y_train.iloc[val_index]

        fold_dir = os.path.join(run_dir, str(fold))
        model_dir = os.path.join(fold_dir, "models")
        img_dir = os.path.join(fold_dir, "img")
        csv_dir = os.path.join(fold_dir, "csv")

        os.makedirs(model_dir, exist_ok=True)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(csv_dir, exist_ok=True)

        fold_results = []
        fold_preprocessing_info = None

        for base_model in models:
            model_name = type(base_model).__name__
            pipeline = build_pipeline(base_model)
            pipeline.fit(X_fold_train, y_fold_train)

            current_preprocessing_info = get_preprocessing_feature_info(
                pipeline, feature_names
            )
            if fold_preprocessing_info is None:
                fold_preprocessing_info = current_preprocessing_info
                save_preprocessing_feature_info(
                    csv_dir, fold_preprocessing_info, prefix="preprocessing"
                )
                print_preprocessing_feature_info(
                    f"seed {s} fold {fold}", fold_preprocessing_info
                )
            elif (
                current_preprocessing_info["effective_names"]
                != fold_preprocessing_info["effective_names"]
            ):
                raise ValueError(
                    f"seed {s} fold {fold}: effective preprocessing features differ across models."
                )

            y_train_pred = pipeline.predict(X_fold_train)
            y_val_pred = pipeline.predict(X_fold_val)

            train_mae = mean_absolute_error(y_fold_train, y_train_pred)
            train_rmse = rmse(y_fold_train, y_train_pred)
            train_r2 = r2_score(y_fold_train, y_train_pred)

            val_mae = mean_absolute_error(y_fold_val, y_val_pred)
            val_rmse = rmse(y_fold_val, y_val_pred)
            val_r2 = r2_score(y_fold_val, y_val_pred)

            fold_results.append((
                model_name,
                train_mae,
                train_rmse,
                train_r2,
                val_mae,
                val_rmse,
                val_r2,
            ))

            all_fold_results[model_name]["train_mae"].append(train_mae)
            all_fold_results[model_name]["train_rmse"].append(train_rmse)
            all_fold_results[model_name]["train_r2"].append(train_r2)
            all_fold_results[model_name]["val_mae"].append(val_mae)
            all_fold_results[model_name]["val_rmse"].append(val_rmse)
            all_fold_results[model_name]["val_r2"].append(val_r2)

            pd.DataFrame({
                "index": X_fold_train.index,
                "y_true": y_fold_train.values,
                "y_pred": y_train_pred,
                "dataset": "fold_train",
            }).to_csv(
                os.path.join(csv_dir, f"{model_name}_fold_train_predictions.csv"),
                index=False,
            )

            pd.DataFrame({
                "index": X_fold_val.index,
                "y_true": y_fold_val.values,
                "y_pred": y_val_pred,
                "dataset": "fold_val",
            }).to_csv(
                os.path.join(csv_dir, f"{model_name}_fold_val_predictions.csv"),
                index=False,
            )

            plt.figure()
            plt.scatter(y_fold_train, y_train_pred, label=f"{model_name} Train", alpha=0.5)
            plt.scatter(y_fold_val, y_val_pred, label=f"{model_name} Val", alpha=0.5)
            plt.plot([y.min(), y.max()], [y.min(), y.max()], "k--", lw=2)
            plt.xlabel("Measured")
            plt.ylabel("Predicted")
            plt.title(f"Regression Results - {model_name}")
            plt.legend()
            plt.savefig(
                os.path.join(img_dir, f"regression_result_{model_name}.png"),
                dpi=300,
                bbox_inches="tight",
            )
            plt.close()

            joblib.dump(
                pipeline,
                os.path.join(model_dir, f"{model_name}_fold_pipeline.joblib"),
            )

        fold_res_file = os.path.join(fold_dir, res_filename)
        with open(fold_res_file, "w", encoding="utf-8") as f:
            for result in fold_results:
                (
                    model_name,
                    train_mae,
                    train_rmse,
                    train_r2,
                    val_mae,
                    val_rmse,
                    val_r2,
                ) = result

                f.write(
                    f"Model: {model_name}, "
                    f"Train MAE: {train_mae:.4f}, "
                    f"Train RMSE: {train_rmse:.4f}, "
                    f"Train R²: {train_r2:.4f}, "
                    f"Val MAE: {val_mae:.4f}, "
                    f"Val RMSE: {val_rmse:.4f}, "
                    f"Val R²: {val_r2:.4f}\n"
                )

            if fold_preprocessing_info is not None:
                f.write("\n" + "=" * 80 + "\n")
                f.write("PREPROCESSING FEATURE DIMENSIONS\n")
                f.write("=" * 80 + "\n")
                f.write(f"scikit-learn version: {sklearn.__version__}\n")
                f.write("SimpleImputer: strategy=mean, keep_empty_features=False\n")
                f.write(
                    f"Generated feature count: {fold_preprocessing_info['generated_count']}\n"
                )
                f.write(
                    f"Effective feature count: {fold_preprocessing_info['effective_count']}\n"
                )
                f.write(
                    "Dropped all-missing training feature count: "
                    f"{fold_preprocessing_info['dropped_count']}\n"
                )
                if fold_preprocessing_info["dropped_names"]:
                    f.write(
                        "Dropped feature names: "
                        + ", ".join(fold_preprocessing_info["dropped_names"])
                        + "\n"
                    )

            # Append the exact model configuration used in this fold.
            f.write("\n" + "=" * 80 + "\n")
            f.write("MODEL CONFIGURATION USED IN THIS RUN\n")
            f.write("=" * 80 + "\n")
            f.write(format_models_code_block(model_specs) + "\n")

    # --------------------------------------------------------
    # Cross-validation mean results
    # --------------------------------------------------------
    overall_res_file = os.path.join(run_dir, res_filename)

    with open(overall_res_file, "w", encoding="utf-8") as f:
        f.write(f"Seed: {s}\n")
        f.write(f"CV folds: {n_splits}\n")
        f.write(f"scikit-learn version: {sklearn.__version__}\n")
        f.write("SimpleImputer: strategy=mean, keep_empty_features=False\n")
        f.write(f"Generated feature count: {X_raw.shape[1]}\n\n")

        for model_name, metrics in all_fold_results.items():
            f.write(f"Model: {model_name}\n")
            f.write(
                f"Avg Train MAE: {np.mean(metrics['train_mae']):.4f}, "
                f"Avg Train RMSE: {np.mean(metrics['train_rmse']):.4f}, "
                f"Avg Train R²: {np.mean(metrics['train_r2']):.4f}\n"
            )
            f.write(
                f"Avg Val MAE: {np.mean(metrics['val_mae']):.4f}, "
                f"Avg Val RMSE: {np.mean(metrics['val_rmse']):.4f}, "
                f"Avg Val R²: {np.mean(metrics['val_r2']):.4f}\n\n"
            )

    # --------------------------------------------------------
    # Final 80% training / 20% test fit
    # --------------------------------------------------------
    test_results = []
    final_preprocessing_info = None

    for base_model in models:
        model_name = type(base_model).__name__
        final_pipeline = build_pipeline(base_model)
        final_pipeline.fit(X_train_raw, y_train)

        current_preprocessing_info = get_preprocessing_feature_info(
            final_pipeline, feature_names
        )
        if final_preprocessing_info is None:
            final_preprocessing_info = current_preprocessing_info
            save_preprocessing_feature_info(
                split_dir, final_preprocessing_info, prefix="final_preprocessing"
            )
            # Fixed filename used by SHAP to recover the features entering the fitted model.
            pd.Series(
                final_preprocessing_info["effective_names"], name="feature_name"
            ).to_csv(
                os.path.join(split_dir, "feature_names_effective.csv"),
                index=False,
                encoding="utf-8-sig",
            )
            print_preprocessing_feature_info(
                f"seed {s} final train", final_preprocessing_info
            )
        elif (
            current_preprocessing_info["effective_names"]
            != final_preprocessing_info["effective_names"]
        ):
            raise ValueError(
                f"seed {s}: effective preprocessing features differ across final models."
            )

        y_train_pred = final_pipeline.predict(X_train_raw)
        y_test_pred = final_pipeline.predict(X_test_raw)

        train_mae = mean_absolute_error(y_train, y_train_pred)
        train_rmse = rmse(y_train, y_train_pred)
        train_r2 = r2_score(y_train, y_train_pred)

        test_mae = mean_absolute_error(y_test, y_test_pred)
        test_rmse = rmse(y_test, y_test_pred)
        test_r2 = r2_score(y_test, y_test_pred)

        test_results.append((
            model_name,
            train_mae,
            train_rmse,
            train_r2,
            test_mae,
            test_rmse,
            test_r2,
        ))

        pd.DataFrame({
            "index": X_train_raw.index,
            "y_true": y_train.values,
            "y_pred": y_train_pred,
            "dataset": "train_80_percent",
        }).to_csv(
            os.path.join(final_csv_dir, f"{model_name}_final_train_predictions.csv"),
            index=False,
        )

        pd.DataFrame({
            "index": X_test_raw.index,
            "y_true": y_test.values,
            "y_pred": y_test_pred,
            "dataset": "test_20_percent",
        }).to_csv(
            os.path.join(final_csv_dir, f"{model_name}_final_test_predictions.csv"),
            index=False,
        )

        plt.figure()
        plt.scatter(
            y_train,
            y_train_pred,
            label=f"Train (R²={train_r2:.4f})",
            alpha=0.5,
        )
        plt.scatter(
            y_test,
            y_test_pred,
            label=f"Test (R²={test_r2:.4f})",
            alpha=0.5,
        )
        plt.plot([y.min(), y.max()], [y.min(), y.max()], "k--", lw=2)
        plt.xlabel("True", fontsize=14)
        plt.ylabel("Predict", fontsize=14)
        plt.title(f"Regression Results - {model_name}")
        plt.tick_params(axis="both", labelsize=14)
        plt.legend(fontsize=12)
        plt.savefig(
            os.path.join(run_dir, f"regression_result_{model_name}_test.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        joblib.dump(
            final_pipeline,
            os.path.join(final_model_dir, f"{model_name}_final_pipeline.joblib"),
        )

    with open(overall_res_file, "a", encoding="utf-8") as f:
        if final_preprocessing_info is not None:
            f.write("\n" + "=" * 80 + "\n")
            f.write("FINAL PREPROCESSING FEATURE DIMENSIONS\n")
            f.write("=" * 80 + "\n")
            f.write(
                f"Generated feature count: {final_preprocessing_info['generated_count']}\n"
            )
            f.write(
                f"Effective feature count: {final_preprocessing_info['effective_count']}\n"
            )
            f.write(
                "Dropped all-missing training feature count: "
                f"{final_preprocessing_info['dropped_count']}\n"
            )
            if final_preprocessing_info["dropped_names"]:
                f.write(
                    "Dropped feature names: "
                    + ", ".join(final_preprocessing_info["dropped_names"])
                    + "\n"
                )
            f.write("\n")

        f.write("Final Test Results:\n")

        for result in test_results:
            (
                model_name,
                train_mae,
                train_rmse,
                train_r2,
                test_mae,
                test_rmse,
                test_r2,
            ) = result

            f.write(
                f"Model: {model_name}, "
                f"Final Train MAE: {train_mae:.4f}, "
                f"Final Train RMSE: {train_rmse:.4f}, "
                f"Final Train R²: {train_r2:.4f}, "
                f"Test MAE: {test_mae:.4f}, "
                f"Test RMSE: {test_rmse:.4f}, "
                f"Test R²: {test_r2:.4f}\n"
            )


        # Append the exact model configuration used in this run.
        f.write("\n" + "=" * 80 + "\n")
        f.write("MODEL CONFIGURATION USED IN THIS RUN\n")
        f.write("=" * 80 + "\n")
        f.write(format_models_code_block(model_specs) + "\n")

    print(f"\nFinal results for seed {s}:")
    with open(overall_res_file, "r", encoding="utf-8") as f:
        print(f.read())

    print(f"Model results saved to {overall_res_file}")
