# -*- coding: utf-8 -*-
"""Generate SHAP figures from saved final pipelines and train/test split files.

The script discovers A, Mw, and PDI result directories, loads the stored final models
without retraining, uses TreeExplainer for tree models and permutation SHAP for SVR/KNN,
and explains the complete test partition. Output includes beeswarm, mean-absolute-SHAP
bar, waterfall, optional model-feature-importance figures, and status/importance CSV files.
"""

import os
import sys
import argparse
import warnings
import traceback
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.pipeline import Pipeline


warnings.filterwarnings("ignore")
os.environ["LOKY_MAX_CPU_COUNT"] = "4"


# ============================================================
# 1. Section
# ============================================================

# the repository results directory for the composite representation
RESULT_ROOT = Path.cwd() / "results" / "48" / "conditions_composite"

# TARGETS_TO_PROCESS = ["A", "Mw"]
TARGETS_TO_PROCESS = None

# MODELS_TO_PROCESS = ["RandomForestRegressor", "CatBoostRegressor"]
MODELS_TO_PROCESS = None

# ONLY_SEED = "95"
ONLY_SEED = None

MAX_DISPLAY = 10

SAMPLE_INDEX = 0

DISPLAY_VALUES = "raw"

# SVR/KNN permutation SHAP
NON_TREE_MAX_SAMPLES = None
NON_TREE_BACKGROUND = 100
SHAP_RANDOM_STATE = 0

SHAP_FOLDER_NAME = "shap_all_models"

SAVE_SUMMARY = True
SAVE_BAR = True
SAVE_WATERFALL = True
SAVE_MODEL_FEATURE_IMPORTANCE = True
SAVE_SHAP_IMPORTANCE_CSV = True
SAVE_SHAP_VALUES_CSV = False

# ============================================================
# ============================================================
FONT_FAMILY = "Arial"          # Use DejaVu Sans if Arial is unavailable.
FONT_SCALE = 1.30              # 1.00 = base size; 1.30 = 30% larger.


def font_pt(base_size):
    """Scale plotting font sizes from a common multiplier."""
    return round(base_size * FONT_SCALE, 1)


FONT_TITLE = font_pt(18)         # Figure title
FONT_FEATURE = font_pt(20)       # Feature labels
FONT_AXIS_LABEL = font_pt(20)    # Axis labels
FONT_TICK = font_pt(20)          # Tick labels
FONT_COLORBAR_LABEL = font_pt(22)  # Beeswarm color-bar label
FONT_COLORBAR_TICK = font_pt(22)   # Beeswarm color-bar ticks
FONT_ANNOTATION = font_pt(20)    # Waterfall annotations
FONT_WATERFALL_FEATURE = font_pt(20)  # Waterfall feature labels

# FONT_FEATURE = 18
# FONT_COLORBAR_LABEL = 16

SUMMARY_FIGSIZE = (12, 8.5)
BAR_FIGSIZE = (12, 8.0)
WATERFALL_FIGSIZE = (13, 9.0)
MODEL_IMPORTANCE_FIGSIZE = (12, 8.0)

DPI = 300

SAVE_VECTOR_FORMATS = ()


# ============================================================
# 2. Section
# ============================================================

MODEL_ABBR = {
    "RandomForestRegressor": "RF",
    "GradientBoostingRegressor": "GBR",
    "SVR": "SVR",
    "KNeighborsRegressor": "KNN",
    "XGBRegressor": "XGB",
    "CatBoostRegressor": "CatBoost",
}

TARGET_DISPLAY = {
    "A": "ln(A)",
    "Mw": "ln(Mw)",
    "PDI": "ln(PDI)",
}


# ============================================================
# 3. Section
# ============================================================

def replace_inf_with_nan(X):
    if isinstance(X, pd.DataFrame):
        return X.replace([np.inf, -np.inf], np.nan)

    X = np.asarray(X, dtype=np.float64).copy()
    X[np.isinf(X)] = np.nan
    return X


# ============================================================
# 4. Section
# ============================================================

def infer_target_from_result_dir(result_dir: Path):
    name = result_dir.name.strip()

    for target in ["A", "Mw", "PDI"]:
        if name.lower() == target.lower():
            return target

    return None


def infer_seed_from_path(result_dir: Path):
    return result_dir.parent.name


def is_valid_result_dir(path: Path):
    split_dir = path / "split"
    model_dir = path / "models"

    required = [
        split_dir / "X_train_raw.csv",
        split_dir / "X_test_raw.csv",
        split_dir / "y_test.csv",
    ]

    return (
        split_dir.is_dir()
        and model_dir.is_dir()
        and all(p.exists() for p in required)
        and bool(list(model_dir.glob("*_final_pipeline.joblib")))
    )


def discover_result_dirs(root: Path):
    if not root.exists():
        raise FileNotFoundError(f"RESULT_ROOT does not exist:\n{root}")

    found = []

    for path in root.rglob("*"):
        if not path.is_dir():
            continue

        target = infer_target_from_result_dir(path)

        if target is None:
            continue

        if TARGETS_TO_PROCESS is not None and target not in TARGETS_TO_PROCESS:
            continue

        if not is_valid_result_dir(path):
            continue

        seed = infer_seed_from_path(path)

        if ONLY_SEED is not None and str(seed) != str(ONLY_SEED):
            continue

        found.append(
            {
                "result_dir": path,
                "target": target,
                "seed": str(seed),
            }
        )

    target_rank = {"A": 0, "Mw": 1, "PDI": 2}

    found.sort(
        key=lambda x: (
            x["seed"],
            target_rank[x["target"]],
            str(x["result_dir"]),
        )
    )

    if not found:
        raise FileNotFoundError(
            "No processable A / Mw / PDI result directories were found.\n"
            f"Search root:\n{root}\n\n"
            "Each result directory must contain at least:\n"
            "split/X_train_raw.csv\n"
            "split/X_test_raw.csv\n"
            "split/y_test.csv\n"
            "models/*_final_pipeline.joblib"
        )

    return found


# ============================================================
# 5. Section
# ============================================================

def model_name_from_path(model_path: Path):
    suffix = "_final_pipeline.joblib"

    if not model_path.name.endswith(suffix):
        return None

    return model_path.name[:-len(suffix)]


def discover_models(result_dir: Path):
    paths = sorted(
        (result_dir / "models").glob("*_final_pipeline.joblib")
    )

    output = []

    for path in paths:
        model_name = model_name_from_path(path)

        if not model_name:
            continue

        if MODELS_TO_PROCESS is not None and model_name not in MODELS_TO_PROCESS:
            continue

        output.append((model_name, path))

    return output


# ============================================================
# 6. Section
# ============================================================

def load_feature_names(result_dir: Path, expected_n_features: int):
    path = result_dir / "split" / "feature_names.csv"

    if not path.exists():
        print(
            f"[Warning] {result_dir}: feature_names.csv was not found; "
            "using the current X_test_raw.csv column names."
        )
        return None

    df = pd.read_csv(path)

    if "feature_name" not in df.columns:
        raise KeyError(f"{path} does not contain a feature_name column.")

    names = df["feature_name"].astype(str).tolist()

    if len(names) != expected_n_features:
        raise ValueError(
            f"{path} contains {len(names)} feature names, "
            f"but X_test_raw has {expected_n_features} columns."
        )

    return names


def load_raw_split(result_dir: Path):
    split_dir = result_dir / "split"

    x_train_path = split_dir / "X_train_raw.csv"
    x_test_path = split_dir / "X_test_raw.csv"
    y_test_path = split_dir / "y_test.csv"

    for p in [x_train_path, x_test_path, y_test_path]:
        if not p.exists():
            raise FileNotFoundError(f"File not found: {p}")

    X_train_raw = pd.read_csv(x_train_path, index_col=0)
    X_test_raw = pd.read_csv(x_test_path, index_col=0)

    X_train_raw = X_train_raw.apply(pd.to_numeric, errors="coerce")
    X_test_raw = X_test_raw.apply(pd.to_numeric, errors="coerce")

    y_test_df = pd.read_csv(y_test_path, index_col=0)
    y_test = pd.to_numeric(y_test_df.iloc[:, 0], errors="coerce")

    return X_train_raw, X_test_raw, y_test


# ============================================================
# 7. Section
# ============================================================

def get_preprocessor_and_model(final_pipeline):
    if isinstance(final_pipeline, Pipeline):
        if "model" in final_pipeline.named_steps:
            return final_pipeline[:-1], final_pipeline.named_steps["model"]

        return final_pipeline[:-1], final_pipeline.steps[-1][1]

    return None, final_pipeline


def transform_dataframe(preprocessor, X_raw, feature_names):
    if preprocessor is None:
        arr = X_raw.to_numpy(dtype=np.float64)
    else:
        arr = preprocessor.transform(X_raw)

    arr = np.asarray(arr, dtype=np.float64)

    if arr.ndim != 2:
        raise ValueError(f"Unexpected transformed array dimensions: {arr.shape}")

    if arr.shape[1] != len(feature_names):
        raise ValueError(
            f"Transformed feature count {arr.shape[1]} does not match "
            f"the feature_names count {len(feature_names)}."
        )

    return pd.DataFrame(
        arr,
        columns=feature_names,
        index=X_raw.index,
    )


def model_predict(final_model, X_processed):
    try:
        return final_model.predict(
            X_processed.to_numpy(dtype=np.float64)
        )
    except Exception:
        return final_model.predict(X_processed)


# ============================================================
# 8. Section
# ============================================================

def is_tree_model(model_name):
    return model_name in {
        "RandomForestRegressor",
        "GradientBoostingRegressor",
        "XGBRegressor",
        "CatBoostRegressor",
    }


def compute_tree_shap(final_model, X_processed):
    explainer = shap.TreeExplainer(final_model)

    try:
        explanation = explainer(X_processed)
    except Exception:
        values = explainer.shap_values(X_processed)

        if isinstance(values, list):
            values = values[0]

        values = np.asarray(values)

        expected_value = getattr(explainer, "expected_value", 0.0)

        if isinstance(expected_value, (list, tuple, np.ndarray)):
            expected_value = np.asarray(expected_value).reshape(-1)[0]

        explanation = shap.Explanation(
            values=values,
            base_values=np.full(values.shape[0], float(expected_value)),
            data=X_processed.to_numpy(dtype=float),
            feature_names=list(X_processed.columns),
        )

    return explanation, X_processed.copy()


def compute_non_tree_shap(
    final_model,
    X_train_processed,
    X_test_processed,
):
    X_explain = X_test_processed.copy()

    if NON_TREE_MAX_SAMPLES is not None:
        X_explain = X_explain.iloc[
            :min(NON_TREE_MAX_SAMPLES, len(X_explain))
        ].copy()

    n_bg = min(NON_TREE_BACKGROUND, len(X_train_processed))

    if n_bg < 1:
        raise ValueError("The training set is empty; a SHAP background cannot be constructed.")

    background = shap.sample(
        X_train_processed,
        n_bg,
        random_state=SHAP_RANDOM_STATE,
    )

    def predict_fn(arr):
        arr = np.asarray(arr, dtype=np.float64)
        return final_model.predict(arr)

    masker = shap.maskers.Independent(
        background.to_numpy(dtype=float)
    )

    explainer = shap.Explainer(
        predict_fn,
        masker=masker,
        algorithm="permutation",
        feature_names=list(X_test_processed.columns),
    )

    max_evals = 2 * X_explain.shape[1] + 1

    explanation = explainer(
        X_explain.to_numpy(dtype=float),
        max_evals=max_evals,
    )

    return explanation, X_explain


# ============================================================
# 9. Section
# ============================================================

def make_display_dataframe(display_values, X_raw, X_processed):
    mode = str(display_values).strip().lower()

    if mode == "raw":
        out = X_raw.copy()
        out.columns = X_processed.columns
        return out

    if mode == "processed":
        return X_processed.copy()

    raise ValueError('DISPLAY_VALUES must be "raw" or "processed".')


def replace_explanation_display_data(explanation, X_display):
    return shap.Explanation(
        values=np.asarray(explanation.values),
        base_values=explanation.base_values,
        data=X_display.to_numpy(dtype=np.float64),
        feature_names=list(X_display.columns),
    )


# ============================================================
# 10. Section
# ============================================================

def setup_plot_style():
    """Set global plot fonts before applying SHAP-specific text adjustments."""
    plt.rcParams.update({
        "font.family": FONT_FAMILY,
        "font.size": FONT_TICK,
        "axes.titlesize": FONT_TITLE,
        "axes.labelsize": FONT_AXIS_LABEL,
        "xtick.labelsize": FONT_TICK,
        "ytick.labelsize": FONT_FEATURE,
        "legend.fontsize": FONT_TICK,
        "figure.titlesize": FONT_TITLE,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": DPI,
    })


def apply_plot_fonts(fig, kind):
    """Scale visible SHAP text, including text sizes set internally.

    kind: summary / bar / waterfall / model_importance. The beeswarm color bar
    uses a separate Axes object and is adjusted explicitly.
    """
    axes = list(fig.axes)
    for axis_index, ax in enumerate(axes):
        is_colorbar = kind == "summary" and len(axes) > 1 and axis_index == len(axes)-1
        if is_colorbar:
            for label in ax.get_xticklabels() + ax.get_yticklabels():
                label.set_fontsize(FONT_COLORBAR_TICK)
            ax.xaxis.label.set_fontsize(FONT_COLORBAR_LABEL)
            ax.yaxis.label.set_fontsize(FONT_COLORBAR_LABEL)
            for item in ax.texts:
                item.set_fontsize(FONT_COLORBAR_TICK)
            continue

        ax.title.set_fontsize(FONT_TITLE)
        ax.xaxis.label.set_fontsize(FONT_AXIS_LABEL)
        ax.yaxis.label.set_fontsize(FONT_AXIS_LABEL)
        for label in ax.get_xticklabels():
            label.set_fontsize(FONT_TICK)
        for label in ax.get_yticklabels():
            label.set_fontsize(
                FONT_WATERFALL_FEATURE if kind == "waterfall" else FONT_FEATURE
            )
        for item in ax.texts:
            item.set_fontsize(FONT_ANNOTATION)

    for item in fig.texts:
        item.set_fontsize(FONT_ANNOTATION)


def save_plot(fig, path):
    """Keep the PNG filename and optionally save matching PDF/SVG files."""
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    for ext in SAVE_VECTOR_FORMATS:
        ext = str(ext).lower().lstrip(".")
        if ext not in {"pdf", "svg"}:
            raise ValueError(f"SAVE_VECTOR_FORMATS supports only pdf/svg; received: {ext}")
        fig.savefig(Path(path).with_suffix("." + ext), bbox_inches="tight", facecolor="white")


def save_summary(
    explanation,
    X_display,
    path,
    model_name,
    target_name,
):
    plt.figure(figsize=SUMMARY_FIGSIZE)

    shap.summary_plot(
        explanation.values,
        X_display,
        show=False,
        max_display=min(MAX_DISPLAY, X_display.shape[1]),
        plot_size=SUMMARY_FIGSIZE,
    )

    fig = plt.gcf()
    fig.set_size_inches(*SUMMARY_FIGSIZE)
    plt.title(
        f"{target_name} — {MODEL_ABBR.get(model_name, model_name)}",
        fontsize=FONT_TITLE,
        pad=10,
    )
    if fig.axes:
        fig.axes[0].set_xlabel("SHAP value", fontsize=FONT_AXIS_LABEL)

    apply_plot_fonts(fig, "summary")
    fig.tight_layout()
    save_plot(fig, path)
    plt.close(fig)


def save_bar(
    explanation,
    X_display,
    path,
    model_name,
    target_name,
):
    plt.figure(figsize=BAR_FIGSIZE)

    shap.summary_plot(
        explanation.values,
        X_display,
        plot_type="bar",
        show=False,
        max_display=min(MAX_DISPLAY, X_display.shape[1]),
        plot_size=BAR_FIGSIZE,
    )

    fig = plt.gcf()
    fig.set_size_inches(*BAR_FIGSIZE)
    plt.title(
        f"{target_name} — {MODEL_ABBR.get(model_name, model_name)}",
        fontsize=FONT_TITLE,
        pad=10,
    )
    if fig.axes:
        fig.axes[0].set_xlabel("Mean |SHAP|", fontsize=FONT_AXIS_LABEL)

    apply_plot_fonts(fig, "bar")
    fig.tight_layout()
    save_plot(fig, path)
    plt.close(fig)


def save_waterfall(
    explanation,
    X_processed,
    y_test,
    path,
    model_name,
    target_name,
    final_model,
):
    if len(X_processed) == 0:
        raise ValueError("There are no samples available for explanation.")

    sample_index = min(
        max(int(SAMPLE_INDEX), 0),
        len(X_processed) - 1,
    )

    pred = model_predict(
        final_model,
        X_processed.iloc[[sample_index]],
    )[0]

    row_index = X_processed.index[sample_index]
    if row_index in y_test.index:
        actual = y_test.loc[row_index]
    else:
        actual = y_test.iloc[sample_index]

    plt.figure(figsize=WATERFALL_FIGSIZE)
    shap.waterfall_plot(
        explanation[sample_index],
        max_display=min(MAX_DISPLAY, X_processed.shape[1]),
        show=False,
    )

    fig = plt.gcf()
    fig.set_size_inches(*WATERFALL_FIGSIZE)
    plt.title(
        f"{target_name} — {MODEL_ABBR.get(model_name, model_name)}\n"
        f"Actual={actual:.4f}, Predicted={pred:.4f}",
        fontsize=FONT_TITLE,
        pad=15,
    )
    apply_plot_fonts(fig, "waterfall")
    fig.tight_layout()
    save_plot(fig, path)
    plt.close(fig)


def save_model_importance(
    final_model,
    feature_names,
    path,
    model_name,
    target_name,
):
    if not hasattr(final_model, "feature_importances_"):
        return False

    importances = np.asarray(
        final_model.feature_importances_,
        dtype=float,
    )
    if len(importances) != len(feature_names):
        return False

    order = np.argsort(importances)[::-1][
        :min(MAX_DISPLAY, len(feature_names))
    ]
    fig, ax = plt.subplots(figsize=MODEL_IMPORTANCE_FIGSIZE)
    y = np.arange(len(order))
    ax.barh(y, importances[order])
    ax.set_yticks(y)
    ax.set_yticklabels(
        [feature_names[i] for i in order],
        fontsize=FONT_FEATURE,
    )
    ax.invert_yaxis()
    ax.set_xlabel("Feature importance", fontsize=FONT_AXIS_LABEL)
    ax.set_title(
        f"{target_name} — {MODEL_ABBR.get(model_name, model_name)}",
        fontsize=FONT_TITLE,
    )
    ax.grid(axis="x", alpha=0.20)
    apply_plot_fonts(fig, "model_importance")
    fig.tight_layout()
    save_plot(fig, path)
    plt.close(fig)
    return True


# ============================================================
# 11. Section
# ============================================================

def save_shap_importance_csv(explanation, feature_names, path):
    values = np.asarray(explanation.values, dtype=float)

    if values.ndim != 2:
        raise ValueError("SHAP values are not a two-dimensional regression output.")

    mean_abs = np.mean(np.abs(values), axis=0)

    df = pd.DataFrame(
        {
            "feature": feature_names,
            "mean_abs_SHAP": mean_abs,
        }
    ).sort_values("mean_abs_SHAP", ascending=False)

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig",
    )


def save_shap_values_csv(
    explanation,
    sample_indices,
    feature_names,
    path,
):
    values = np.asarray(explanation.values, dtype=float)

    df = pd.DataFrame(
        values,
        index=sample_indices,
        columns=feature_names,
    )

    df.index.name = "original_index"

    df.to_csv(
        path,
        encoding="utf-8-sig",
    )


# ============================================================
# 12. Section
# ============================================================

def process_one_model(
    result_dir,
    target,
    seed,
    model_name,
    model_path,
    X_train_raw,
    X_test_raw,
    y_test,
    feature_names,
):
    target_name = TARGET_DISPLAY.get(target, target)

    print("\n" + "=" * 90)
    print(f"Target: {target_name}")
    print(f"Seed:   {seed}")
    print(f"Model:  {model_name}")
    print(f"Path:   {model_path}")
    print("=" * 90)

    save_dir = (
        result_dir
        / SHAP_FOLDER_NAME
        / model_name
    )

    save_dir.mkdir(parents=True, exist_ok=True)

    final_pipeline = joblib.load(model_path)

    preprocessor, final_model = get_preprocessor_and_model(
        final_pipeline
    )

    X_train_processed = transform_dataframe(
        preprocessor,
        X_train_raw,
        feature_names,
    )

    X_test_processed = transform_dataframe(
        preprocessor,
        X_test_raw,
        feature_names,
    )

    if is_tree_model(model_name):
        explanation, X_explain_processed = compute_tree_shap(
            final_model,
            X_test_processed,
        )
        explainer_name = "TreeExplainer"
    else:
        explanation, X_explain_processed = compute_non_tree_shap(
            final_model,
            X_train_processed,
            X_test_processed,
        )
        explainer_name = "PermutationExplainer"

    if len(X_explain_processed) != len(X_test_processed):
        raise RuntimeError(
            f"SHAP did not cover the complete test set: explained {len(X_explain_processed)} rows, "
            f"while the test set contains {len(X_test_processed)} rows."
        )

    X_explain_raw = X_test_raw.loc[
        X_explain_processed.index
    ].copy()

    print(f"Test sample count: {len(X_test_processed)}")
    print(f"SHAP explained test sample count: {len(X_explain_processed)}")

    X_display = make_display_dataframe(
        DISPLAY_VALUES,
        X_explain_raw,
        X_explain_processed,
    )

    explanation_display = replace_explanation_display_data(
        explanation,
        X_display,
    )

    summary_path = (
        save_dir
        / f"{target}_{model_name}_SHAP_Summary.png"
    )

    bar_path = (
        save_dir
        / f"{target}_{model_name}_SHAP_Bar.png"
    )

    waterfall_path = (
        save_dir
        / f"{target}_{model_name}_Waterfall_Sample_{SAMPLE_INDEX}.png"
    )

    importance_path = (
        save_dir
        / f"{target}_{model_name}_Model_Feature_Importance.png"
    )

    shap_importance_csv = (
        save_dir
        / f"{target}_{model_name}_mean_abs_SHAP.csv"
    )

    shap_values_csv = (
        save_dir
        / f"{target}_{model_name}_SHAP_values.csv"
    )

    if SAVE_SUMMARY:
        save_summary(
            explanation_display,
            X_display,
            summary_path,
            model_name,
            target_name,
        )

    if SAVE_BAR:
        save_bar(
            explanation_display,
            X_display,
            bar_path,
            model_name,
            target_name,
        )

    if SAVE_WATERFALL:
        save_waterfall(
            explanation_display,
            X_explain_processed,
            y_test,
            waterfall_path,
            model_name,
            target_name,
            final_model,
        )

    model_importance_saved = False

    if SAVE_MODEL_FEATURE_IMPORTANCE:
        model_importance_saved = save_model_importance(
            final_model,
            feature_names,
            importance_path,
            model_name,
            target_name,
        )

    if SAVE_SHAP_IMPORTANCE_CSV:
        save_shap_importance_csv(
            explanation_display,
            feature_names,
            shap_importance_csv,
        )

    if SAVE_SHAP_VALUES_CSV:
        save_shap_values_csv(
            explanation_display,
            X_explain_processed.index,
            feature_names,
            shap_values_csv,
        )

    return {
        "target": target,
        "target_display": target_name,
        "seed": seed,
        "model": model_name,
        "model_abbr": MODEL_ABBR.get(model_name, model_name),
        "result_dir": str(result_dir),
        "model_path": str(model_path),
        "n_train": len(X_train_raw),
        "n_test_total": len(X_test_raw),
        "n_shap_explained": len(X_explain_processed),
        "n_features": len(feature_names),
        "explainer": explainer_name,
        "display_values": DISPLAY_VALUES,
        "model_importance_saved": model_importance_saved,
        "status": "success",
        "error": "",
    }


# ============================================================
# 13. Section
# ============================================================

def process_result_dir(item):
    result_dir = Path(item["result_dir"])
    target = item["target"]
    seed = item["seed"]

    print("\n" + "#" * 100)
    print("Processing result dir:")
    print(result_dir)
    print(f"Target = {TARGET_DISPLAY.get(target, target)}")
    print(f"Seed   = {seed}")
    print("#" * 100)

    X_train_raw, X_test_raw, y_test = load_raw_split(result_dir)

    feature_names = load_feature_names(
        result_dir,
        X_test_raw.shape[1],
    )

    if feature_names is None:
        feature_names = [str(c) for c in X_test_raw.columns]

    X_train_raw.columns = feature_names
    X_test_raw.columns = feature_names

    models = discover_models(result_dir)

    if not models:
        print("[Skip] No final models were found in this result directory.")
        return []

    print(f"Found {len(models)} final models:")
    for model_name, _ in models:
        print(f"  - {model_name}")

    status_rows = []

    for model_name, model_path in models:
        try:
            row = process_one_model(
                result_dir=result_dir,
                target=target,
                seed=seed,
                model_name=model_name,
                model_path=model_path,
                X_train_raw=X_train_raw,
                X_test_raw=X_test_raw,
                y_test=y_test,
                feature_names=feature_names,
            )

            status_rows.append(row)

            print(
                f"[Done] "
                f"{TARGET_DISPLAY.get(target, target)} / "
                f"{model_name}"
            )

        except Exception as e:
            print(
                f"\n[FAILED] "
                f"{TARGET_DISPLAY.get(target, target)} / "
                f"{model_name}"
            )
            print(type(e).__name__ + ":", e)
            traceback.print_exc()

            status_rows.append(
                {
                    "target": target,
                    "target_display": TARGET_DISPLAY.get(target, target),
                    "seed": seed,
                    "model": model_name,
                    "model_abbr": MODEL_ABBR.get(model_name, model_name),
                    "result_dir": str(result_dir),
                    "model_path": str(model_path),
                    "n_train": len(X_train_raw),
                    "n_test_total": len(X_test_raw),
                    "n_shap_explained": np.nan,
                    "n_features": len(feature_names),
                    "explainer": "",
                    "display_values": DISPLAY_VALUES,
                    "model_importance_saved": False,
                    "status": "failed",
                    "error": f"{type(e).__name__}: {e}",
                }
            )

    return status_rows


# ============================================================
# 14. Section
# ============================================================

def main():
    global RESULT_ROOT, ONLY_SEED
    parser = argparse.ArgumentParser(description="Generate SHAP figures from saved final pipelines and split files.")
    parser.add_argument("--result-root", default=str(RESULT_ROOT), help="Root containing seed/target result directories.")
    parser.add_argument("--seed", default=None, help="Optional seed filter.")
    args = parser.parse_args()
    RESULT_ROOT = Path(args.result_root).expanduser().resolve()
    if args.seed is not None:
        ONLY_SEED = str(args.seed)
    setup_plot_style()

    print("RESULT_ROOT:")
    print(RESULT_ROOT)

    print("\nScanning result directories ...")

    result_dirs = discover_result_dirs(RESULT_ROOT)

    print(f"\nFound {len(result_dirs)} processable target directories:")

    for item in result_dirs:
        print(
            f"  seed={item['seed']:<8} "
            f"target={item['target']:<4} "
            f"{item['result_dir']}"
        )

    all_status = []

    for item in result_dirs:
        all_status.extend(
            process_result_dir(item)
        )

    status_df = pd.DataFrame(all_status)

    status_path = (
        RESULT_ROOT
        / "batch_SHAP_status.csv"
    )

    status_df.to_csv(
        status_path,
        index=False,
        encoding="utf-8-sig",
    )

    if status_df.empty:
        n_success = 0
        n_failed = 0
    else:
        n_success = int(
            (status_df["status"] == "success").sum()
        )
        n_failed = int(
            (status_df["status"] == "failed").sum()
        )

    print("\n" + "=" * 100)
    print("Batch SHAP completed.")
    print("=" * 100)
    print(f"Success: {n_success}")
    print(f"Failed:  {n_failed}")
    print(f"Status:  {status_path}")

    print("\nPer-model output directory:")
    print(
        "<target result dir>/"
        f"{SHAP_FOLDER_NAME}/"
        "<model>/"
    )

    if n_failed > 0:
        print(
            "\nOne or more models failed; inspect the error column in batch_SHAP_status.csv."
        )


if __name__ == "__main__":
    try:
        main()

    except Exception as e:
        print("\n" + "=" * 100)
        print("Program failed")
        print("=" * 100)
        print(type(e).__name__ + ":", e)
        traceback.print_exc()
        sys.exit(1)
