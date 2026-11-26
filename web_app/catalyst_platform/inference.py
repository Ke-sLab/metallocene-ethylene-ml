"""Strict feature matrix assembly and target-specific model inference."""
import json
import hashlib
from threading import Lock
from .compat import install_main_compat
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from config import LITERATURE_FEATURES,COMPOSITE_DESCRIPTOR_DEFINITIONS,MODEL_CONFIGS,STRUCTURE_COLUMN,COCATALYST_COLUMNS,MODEL_MANIFEST_PATH,COCATALYST_REFERENCE,COCATALYST_REFERENCE_MEMBERS
from .data import *
from .inputs import parse_common_features,metal_from_row,metal_from_structure_name,require_finite
_models = None
_models_lock = Lock()
_feature_orders = {}

def default_feature_order(cfg):
    literature_keys = [item["key"] for item in LITERATURE_FEATURES]
    return literature_keys + ["Metal_Z"] + COCATALYST_COLUMNS + list(cfg["composite_features"])


def load_feature_order(model_key, cfg):
    if model_key in _feature_orders:
        return _feature_orders[model_key]

    order_file = cfg.get("feature_order_file", "")
    if order_file:
        path = Path(order_file)
        if path.exists():
            order_df = pd.read_csv(path)
            if order_df.empty:
                raise ValueError(f"Feature order file is empty: {path.resolve()}")
            if "feature" in order_df.columns:
                feature_order = order_df["feature"].astype(str).tolist()
            else:
                feature_order = order_df.iloc[:, 0].astype(str).tolist()

            outdated = [f for f in feature_order if str(f).startswith("sisso_")]
            if outdated:
                raise ValueError(
                    "A feature order file contains outdated internal descriptor names. "
                    "Please regenerate feature order files with python -m scripts.generate_feature_orders."
                )

            expected = default_feature_order(cfg)
            if len(feature_order) != len(expected) or set(feature_order) != set(expected) or len(set(feature_order)) != len(feature_order):
                raise ValueError(f"Feature order for {model_key} must contain exactly these {len(expected)} columns: {expected}. Found: {feature_order}")
            _feature_orders[model_key] = feature_order
            return feature_order

    raise FileNotFoundError(
        f"Missing actual training feature order for {model_key}: {order_file}. "
        "Provide the exact feature_order CSV from the newly trained model. "
        "The generator produces templates only and cannot recover an unknown training order."
    )


def load_models():
    global _models

    if _models is not None:
        return _models

    with _models_lock:
        if _models is not None:
            return _models
        install_main_compat()
        models = {}
        missing = []

        for model_key, cfg in MODEL_CONFIGS.items():
            path = Path(cfg["model_path"])
            if not path.exists():
                missing.append(f"{cfg['display_name']}: {path.resolve()}")
            else:
                models[model_key] = joblib.load(path)

        if missing:
            raise FileNotFoundError(
                "The following model files do not exist. Please check model_path in config/settings.py:\n"
                + "\n".join(missing)
            )

        if not models:
            raise ValueError("No model was loaded.")

        manifest_path = Path(MODEL_MANIFEST_PATH)
        if not manifest_path.exists():
            raise FileNotFoundError("model_manifest.json missing: confirm the new models and exact training feature order before deployment.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("feature_order_verified") is not True:
            raise ValueError("Model inference disabled: model_manifest.json feature_order_verified must be set to true AFTER validating the three final model orders and units against your training scripts.")
        current_units = {row["key"]: row["unit"] for row in LITERATURE_FEATURES}
        if manifest.get("training_units") != current_units or any("confirm" in unit.lower() or not unit.strip() for unit in current_units.values()):
            raise ValueError("Unverified or changed training units: update config/settings.py and reapprove model_manifest.json before inference.")
        if manifest.get("cocatalyst_reference") != COCATALYST_REFERENCE:
            raise ValueError("Cocatalyst reference label disagrees with model_manifest.json. Review categorical encoding before prediction.")
        if manifest.get("cocatalyst_reference_members") != COCATALYST_REFERENCE_MEMBERS:
            raise ValueError("Cocatalyst reference membership has changed; rerun sync_model_manifest.py --approve after checking its mapping against the training data.")
        for key, model in models.items():
            order = load_feature_order(key, MODEL_CONFIGS[key])
            trained_names = getattr(model, "feature_names_in_", None)
            if trained_names is not None and list(trained_names) != order:
                raise ValueError(f"{key}: model.feature_names_in_ differs from feature order CSV; refusing prediction.")
            trained_count = getattr(model, "n_features_in_", None)
            if trained_count is not None and int(trained_count) != len(order):
                raise ValueError(f"{key}: model expects {trained_count} input features, but CSV has {len(order)}.")
            model_spec = manifest.get("models", {}).get(key, {})
            if model_spec.get("feature_order") != order:
                raise ValueError(f"{key}: model_manifest.json feature_order differs from the feature order CSV.")
            expected_sha = model_spec.get("sha256")
            if expected_sha:
                hasher = hashlib.sha256()
                with Path(MODEL_CONFIGS[key]["model_path"]).open("rb") as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        hasher.update(chunk)
                if hasher.hexdigest() != expected_sha:
                    raise ValueError(f"{key}: final model checksum differs from model_manifest.json. Regenerate and explicitly reapprove the manifest.")
        _models = models
        return _models


def parse_literature_features(payload):
    """Seven numeric features + eight validated cocatalyst indicators."""
    return parse_common_features(payload)


def parse_composite_features(payload, feature_names):
    values = {}

    for name in feature_names:
        raw = payload.get(name, "")

        if raw is None or str(raw).strip() == "":
            raise ValueError(f"Please fill in {name}.")

        try:
            values[name] = require_finite(raw, name)
        except ValueError:
            raise ValueError(f"{name} must be numeric. Current value: {raw}")

    return values


def normalize_target_selection(payload):
    raw_targets = payload.get("targets", None)

    if raw_targets is None:
        raw_target = payload.get("target", "")
        if raw_target:
            raw_targets = [raw_target]
        else:
            raw_targets = list(MODEL_CONFIGS.keys())

    if isinstance(raw_targets, str):
        raw_targets = [raw_targets]

    targets = []
    for target in raw_targets:
        target = str(target).strip()
        if target in MODEL_CONFIGS and target not in targets:
            targets.append(target)

    if not targets:
        raise ValueError("Please select at least one prediction target.")

    return targets


def get_required_composite_features_for_targets(targets):
    required = []
    for model_key in targets:
        for name in MODEL_CONFIGS[model_key]["composite_features"]:
            if name not in required:
                required.append(name)
    return required


def build_feature_dict_from_library(payload, descriptor_row):
    feature_dict = parse_literature_features(payload)
    feature_dict["Metal_Z"] = metal_from_row(descriptor_row)

    for name in COMPOSITE_DESCRIPTOR_DEFINITIONS:
        if name in descriptor_row.index:
            feature_dict[name] = descriptor_row[name]

    return feature_dict




def build_model_input(feature_dict, model_key, cfg):
    feature_order = load_feature_order(model_key, cfg)

    missing = [f for f in feature_order if f not in feature_dict]
    if missing:
        raise ValueError(
            "The following training features are missing from the current input or descriptor workbook. "
            "Please check literature descriptor names, workbook column names, or feature order files:\n"
            + ", ".join(missing)
        )

    X_one = pd.DataFrame([[feature_dict[f] for f in feature_order]], columns=feature_order)

    for col in X_one.columns:
        X_one[col] = pd.to_numeric(X_one[col], errors="coerce")

    if not np.isfinite(X_one.to_numpy(dtype=float)).all():
        raise ValueError(f"{model_key}: model input contains missing, NaN or infinite features; check composite descriptor workbook and condition values.")
    return X_one




def convert_prediction(value, transform):
    value = float(value)

    if transform == "exp":
        return float(np.exp(value))

    if transform == "none":
        return value

    raise ValueError(f"Unsupported transform: {transform}")


def convert_prediction_array(values, transform):
    values = np.asarray(values, dtype=float)

    if transform == "exp":
        return np.exp(values)

    if transform == "none":
        return values

    raise ValueError(f"Unsupported transform: {transform}")


def get_descriptor_display(feature_names):
    return [
        {
            "formal_name": name,
            "formula": COMPOSITE_DESCRIPTOR_DEFINITIONS.get(name, ""),
        }
        for name in feature_names
    ]


def get_target_descriptor_summary():
    return {
        cfg["display_name"]: get_descriptor_display(cfg["composite_features"])
        for cfg in MODEL_CONFIGS.values()
    }


def predict_for_model(model_key, model, cfg, feature_dict):
    X_one = build_model_input(feature_dict, model_key, cfg)
    ln_value = float(model.predict(X_one)[0])
    real_value = convert_prediction(ln_value, cfg["transform"])

    return {
        "ln_label": cfg["ln_label"],
        "ln_value": ln_value,
        "real_label": cfg["real_label"],
        "real_value": real_value,
        "real_unit": cfg["real_unit"],
        "screening_direction": cfg.get("screening_direction", "desc"),
        "composite_display": get_descriptor_display(cfg["composite_features"]),
    }







