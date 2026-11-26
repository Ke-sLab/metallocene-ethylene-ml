"""Condition-grid creation, multi-objective scoring, and full CSV exports."""
import uuid
from pathlib import Path
import numpy as np
import pandas as pd
from config import LITERATURE_FEATURES,MODEL_CONFIGS,STRUCTURE_COLUMN,COCATALYST_COLUMNS,RESULTS_DIR,PROJECT_ROOT,METAL_ATOMIC_NUMBERS
from .data import *
from .inference import *
from .inputs import require_finite, encode_cocatalyst, load_solvent_registry, metal_from_row, cocatalyst_group
from .domain import assess_frame, domain_summary, UNCERTAINTY_DISCLOSURE
import os
CONDITION_RESULTS_DIR = Path(os.getenv("CONDITION_RESULTS_DIR", str(RESULTS_DIR)))
if not CONDITION_RESULTS_DIR.is_absolute():
    CONDITION_RESULTS_DIR = PROJECT_ROOT / CONDITION_RESULTS_DIR
CONDITION_EXPLORER_MAX_MODEL_ROWS = 200000

def parse_float_required(value, label):
    if value is None or str(value).strip() == "":
        raise ValueError(f"Please fill in {label}.")
    return require_finite(value, label)


def parse_condition_specs(payload):
    """Parse fixed/range settings for the seven reaction descriptors."""
    raw_specs = payload.get("condition_specs", {}) or {}
    parsed = []
    total_count = 1

    for item in LITERATURE_FEATURES:
        key = item["key"]
        spec = raw_specs.get(key, {}) or {}
        mode = str(spec.get("mode", "fixed")).strip().lower()

        if mode == "range":
            min_value = parse_float_required(spec.get("min"), f"{key} minimum")
            max_value = parse_float_required(spec.get("max"), f"{key} maximum")
            if max_value < min_value:
                raise ValueError(f"{key}: maximum must be greater than or equal to minimum.")

            try:
                points = int(spec.get("points", 3))
            except Exception:
                raise ValueError(f"{key}: points must be an integer.")

            if points < 2:
                raise ValueError(f"{key}: Range Points must be at least 2; use Fixed value for a single point.")
            if points > 50:
                raise ValueError(f"{key}: points cannot exceed 50.")

            if min_value == max_value:
                values = np.array([min_value], dtype=float)
            else:
                values = np.linspace(min_value, max_value, points, dtype=float)

            if key not in {"Temperature"} and np.any(values <= 0):
                raise ValueError(f"{key} requires positive values.")
            parsed.append({"key": key, "mode": "range", "values": values})
            total_count *= len(values)
        else:
            value = parse_float_required(spec.get("value"), key)
            if key != "Temperature" and value <= 0:
                raise ValueError(f"{key} must be positive.")
            values = np.array([value], dtype=float)
            parsed.append({"key": key, "mode": "fixed", "values": values})
            total_count *= 1

    return parsed, int(total_count)


def generate_condition_grid(parsed_specs):
    from itertools import product

    keys = [item["key"] for item in parsed_specs]
    value_lists = [item["values"] for item in parsed_specs]
    rows = list(product(*value_lists))
    return pd.DataFrame(rows, columns=keys)


def get_condition_scope_from_payload(payload):
    # Only exact-structure screening is supported; reject stale client requests.
    scope_type = str(payload.get("scope_type", "structure")).strip().lower()
    if scope_type != "structure":
        raise ValueError("Mode 2 accepts one exact catalyst structure, not a scaffold group.")
    return "structure"


def select_condition_scope_rows(payload):
    cache_df = load_library_cache()
    get_condition_scope_from_payload(payload)
    name = str(payload.get("structure_name", "")).strip()
    if not name:
        raise ValueError("Please enter a Structure name.")
    rows = get_exact_scope_row(cache_df, name)
    if len(rows) != 1:
        raise ValueError("One stable catalyst identity is required for condition-space screening.")
    return rows.copy(), {"selection": "single_structure"}


def preview_condition_scope(payload):
    df = load_library_cache()
    get_condition_scope_from_payload(payload)
    if not str(payload.get("structure_name", "")).strip():
        return {"scope_type": "structure", "matched_count": 0, "total_count": len(df), "message": "Enter a Structure name."}
    rows, _ = select_condition_scope_rows(payload)
    metal_z = int(metal_from_row(rows.iloc[0]))
    metal_name = next((name for name, number in METAL_ATOMIC_NUMBERS.items() if number == metal_z), "")
    return {"scope_type": "structure", "matched_count": len(rows), "total_count": len(df),
            "metal_z": metal_z, "metal": metal_name, "message": "Exact structure scope."}


def validate_condition_grid(grid, payload):
    # The user provided exact masses for five named solvents, but NO densities.
    # Enforce known values only; do not substitute imaginary fixed density values.
    name = str(payload.get("solvent_type", "Custom")).strip() or "Custom"
    if name == "Custom":
        return "Custom solvent: molar mass and density are manual inputs. Independent ranges may generate nonphysical solvent-property pairs."
    registry = load_solvent_registry()
    if name not in registry:
        raise ValueError(f"Solvent '{name}' not in curated registry; use Custom or update data/solvent_properties.csv.")
    for key in ("SolventMolarMass", "SolventDensity"):
        reference = registry[name][key]
        if reference is not None and not np.allclose(grid[key].to_numpy(dtype=float), reference, rtol=1e-6, atol=1e-8):
            raise ValueError(f"{name}: {key} must equal the curated solvent value {reference}.")
    return (f"{name}: the supplied molar mass is fixed to its curated value; "
            "density is user supplied and should match your experimental conditions."
            if registry[name]["SolventDensity"] is None else
            f"{name}: both solvent properties match the curated registry.")


def build_condition_explorer_model_input(scope_df, condition_grid, model_key, cfg, common_features):
    feature_order = load_feature_order(model_key, cfg)
    n_structures = len(scope_df)
    n_conditions = len(condition_grid)
    data = {}

    for feature in feature_order:
        if feature in condition_grid.columns:
            data[feature] = np.tile(
                pd.to_numeric(condition_grid[feature], errors="coerce").to_numpy(dtype=float),
                n_structures,
            )
        elif feature in common_features:
            data[feature] = np.full(n_structures * n_conditions, common_features[feature], dtype=float)
        elif feature == "Metal_Z":
            data[feature] = np.repeat(scope_df.apply(metal_from_row, axis=1).to_numpy(dtype=float), n_conditions)
        elif feature in scope_df.columns:
            data[feature] = np.repeat(
                pd.to_numeric(scope_df[feature], errors="coerce").to_numpy(dtype=float),
                n_conditions,
            )
        else:
            raise ValueError(
                f"Missing feature for {cfg['display_name']}: {feature}. "
                "Please check feature order files and descriptor workbook columns."
            )

    X = pd.DataFrame(data, columns=feature_order)
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError(f"{model_key}: condition grid contains non-finite or missing model features.")
    return X


def parse_objective_settings(payload):
    raw_objectives = payload.get("objectives", {}) or {}
    objectives = {}

    for model_key, cfg in MODEL_CONFIGS.items():
        raw = raw_objectives.get(model_key, {}) or {}
        mode = str(raw.get("mode", "ignore")).strip().lower()
        if mode not in {"maximize", "minimize", "target", "ignore"}:
            mode = "ignore"

        target_value = raw.get("target_value", None)
        if mode == "target":
            target_value = parse_float_required(target_value, f"{cfg['display_name']} target value")
        else:
            target_value = None

        objectives[model_key] = {
            "mode": mode,
            "target_value": target_value,
        }

    return objectives


def normalized_objective_score(values, mode, target_value=None):
    values = np.asarray(values, dtype=float)

    if mode == "ignore":
        return None

    finite_values = values[np.isfinite(values)]
    if len(finite_values) == 0:
        return np.zeros(len(values), dtype=float)

    min_value = float(np.nanmin(values))
    max_value = float(np.nanmax(values))
    span = max(max_value - min_value, 1e-12)

    if mode == "maximize":
        return np.clip((values - min_value) / span, 0, 1)

    if mode == "minimize":
        return np.clip((max_value - values) / span, 0, 1)

    if mode == "target":
        if target_value is None:
            raise ValueError("Target objective requires an explicit target value.")
        distances = np.abs(values - float(target_value))
        max_distance = max(float(np.nanmax(distances)), 1e-12)
        return np.clip(1.0 - distances / max_distance, 0, 1)

    return None


def create_condition_exploration_outputs(scope_df, condition_grid, objectives, limit, common_features):
    models = load_models()
    n_structures = len(scope_df)
    n_conditions = len(condition_grid)
    total_rows = n_structures * n_conditions

    if total_rows <= 0:
        raise ValueError("No catalyst-condition combinations were generated.")

    if total_rows > CONDITION_EXPLORER_MAX_MODEL_ROWS:
        raise ValueError(
            f"The current design would generate {total_rows:,} catalyst-condition rows, "
            f"which exceeds the safety limit of {CONDITION_EXPLORER_MAX_MODEL_ROWS:,}. "
            "Please reduce the number of selected structures or reaction-condition grid points."
        )

    result_df = pd.DataFrame({
        "Structure": np.repeat(scope_df[STRUCTURE_COLUMN].astype(str).to_numpy(), n_conditions),
        "XYZAvailable": np.repeat(scope_df["__XYZAvailable"].astype(bool).to_numpy(), n_conditions),
        "BackboneClass": np.repeat(scope_df["__CategoryCode"].astype(str).to_numpy(), n_conditions),
        "MetalCenter": np.repeat(scope_df["__Metal"].astype(str).to_numpy(), n_conditions),
        "RingStructure": np.repeat(scope_df["__Ring"].astype(str).to_numpy(), n_conditions),
        "ConditionIndex": np.tile(np.arange(1, n_conditions + 1), n_structures),
    })

    for column in condition_grid.columns:
        result_df[column] = np.tile(condition_grid[column].to_numpy(dtype=float), n_structures)

    result_df["Metal_Z"] = np.repeat(scope_df.apply(metal_from_row, axis=1).to_numpy(dtype=int), n_conditions)
    for key in COCATALYST_COLUMNS:
        result_df[key] = int(common_features[key])
    objective_scores = []
    objective_summary = {}
    outside_any = np.zeros(total_rows, dtype=bool)
    partial_any = np.zeros(total_rows, dtype=bool)
    not_assessed_any = np.zeros(total_rows, dtype=bool)
    domain_notes = [[] for _ in range(total_rows)]

    for model_key, cfg in MODEL_CONFIGS.items():
        target_name = cfg["display_name"]
        model = models[model_key]
        X_batch = build_condition_explorer_model_input(scope_df, condition_grid, model_key, cfg, common_features)
        domain_status, domain_warnings = assess_frame(X_batch)
        outside_any |= np.asarray(domain_status) == "outside_checked_support"
        partial_any |= np.asarray(domain_status) == "partially_assessed"
        not_assessed_any |= np.asarray(domain_status) == "not_assessed"
        for i, note in enumerate(domain_warnings):
            if note and note not in domain_notes[i]:
                domain_notes[i].append(note)
        ln_values = np.asarray(model.predict(X_batch), dtype=float)
        real_values = convert_prediction_array(ln_values, cfg["transform"])
        if not np.isfinite(real_values).all():
            raise ValueError(f"{model_key}: non-finite predicted values after inverse log transformation.")

        result_df[f"{target_name}_ln"] = ln_values
        result_df[f"{target_name}_real"] = real_values
        result_df[f"{target_name}_unit"] = cfg["real_unit"]

        objective = objectives.get(model_key, {"mode": "ignore", "target_value": None})
        mode = objective.get("mode", "ignore")
        target_value = objective.get("target_value", None)
        score = normalized_objective_score(real_values, mode, target_value)

        objective_summary[target_name] = {
            "mode": mode,
            "target_value": target_value,
        }

        if score is not None:
            result_df[f"{target_name}_objective_score"] = score
            objective_scores.append(score)
        else:
            result_df[f"{target_name}_objective_score"] = np.nan

    result_df["DomainStatus"] = np.where(outside_any, "outside_checked_support",
                                  np.where(not_assessed_any, "not_assessed",
                                           np.where(partial_any, "partially_assessed", "within_checked_ranges")))
    result_df["DomainWarnings"] = [" | ".join(notes) for notes in domain_notes]
    result_df["Uncertainty"] = UNCERTAINTY_DISCLOSURE
    if objective_scores:
        score_matrix = np.vstack(objective_scores)
        result_df["OverallScore"] = np.nanmean(score_matrix, axis=0)
        # Stable tie ordering: identical scores share the same rank and preserve
        # condition-generation order; do not invent a winner for equal predictions.
        order = np.argsort(-result_df["OverallScore"].to_numpy(dtype=float), kind="stable")
        result_df["OverallRank"] = result_df["OverallScore"].rank(method="min", ascending=False).astype(int)
    else:
        result_df["OverallScore"] = np.nan
        order = np.arange(len(result_df))
        result_df["OverallRank"] = np.arange(1, len(result_df) + 1)

    top_indices = order[:limit]
    top_rows = serialize_condition_top_rows(result_df.iloc[top_indices].copy())

    return result_df, top_rows, objective_summary


def serialize_condition_top_rows(top_df):
    condition_keys = [item["key"] for item in LITERATURE_FEATURES]
    rows = []

    for _, row in top_df.iterrows():
        predictions = {}
        for _, cfg in MODEL_CONFIGS.items():
            target_name = cfg["display_name"]
            predictions[target_name] = {
                "ln": float(row[f"{target_name}_ln"]),
                "real": float(row[f"{target_name}_real"]),
                "unit": cfg["real_unit"],
                "objective_score": None if pd.isna(row[f"{target_name}_objective_score"]) else float(row[f"{target_name}_objective_score"]),
            }

        conditions = {
            key: float(row[key])
            for key in condition_keys
        }

        overall = row["OverallScore"]
        rows.append({
            "rank": int(row["OverallRank"]),
            "structure": str(row["Structure"]),
            "condition_index": int(row["ConditionIndex"]),
            "overall_score": None if pd.isna(overall) else float(overall),
            "conditions": conditions,
            "predictions": predictions,
            "xyz_available": bool(row["XYZAvailable"]),
            "domain_status": str(row["DomainStatus"]),
            "domain_warnings": str(row["DomainWarnings"]),
        })

    return rows


def save_condition_exploration_csv(result_df, payload, objectives):
    CONDITION_RESULTS_DIR.mkdir(exist_ok=True)
    result_id = uuid.uuid4().hex
    path = CONDITION_RESULTS_DIR / f"{result_id}.csv"

    export_df = result_df.copy().rename(columns={
        "DomainStatus": "ConditionRangeStatus",
        "DomainWarnings": "ConditionRangeNotes",
    })
    scope_type = get_condition_scope_from_payload(payload)
    export_df.insert(0, "ScopeType", scope_type)
    export_df.insert(1, "CocatalystType", str(payload.get("cocatalyst_type", "")))
    export_df.insert(2, "CocatalystEncodingGroup", cocatalyst_group(payload.get("cocatalyst_type", "")))
    export_df.insert(3, "SolventType", str(payload.get("solvent_type", "Custom")))

    for model_key, cfg in MODEL_CONFIGS.items():
        objective = objectives.get(model_key, {"mode": "ignore", "target_value": None})
        export_df[f"Objective_{cfg['display_name']}_mode"] = objective.get("mode", "ignore")
        export_df[f"Objective_{cfg['display_name']}_target"] = objective.get("target_value", None)

    export_df.to_csv(path, index=False, encoding="utf-8-sig")
    return result_id, path



def execute_condition_exploration(payload):
    """Shared pure service entry used by synchronous requests and the job worker."""
    limit = int(payload.get("top_n", 30))
    if limit < 1:
        limit = 30
    limit = min(limit, 200)
    scope_df, scope_filters = select_condition_scope_rows(payload)
    if len(scope_df) == 0:
        raise ValueError("No catalysts matched the selected scope.")
    parsed_specs, condition_count = parse_condition_specs(payload)
    if condition_count * len(scope_df) > CONDITION_EXPLORER_MAX_MODEL_ROWS:
        raise ValueError(f"Requested {condition_count * len(scope_df):,} rows exceeds safety limit {CONDITION_EXPLORER_MAX_MODEL_ROWS:,}. Reduce range points before submitting.")
    condition_grid = generate_condition_grid(parsed_specs)
    solvent_note = validate_condition_grid(condition_grid, payload)
    common_features = encode_cocatalyst(payload.get("cocatalyst_type"))
    objectives = parse_objective_settings(payload)
    result_df, top_rows, objective_summary = create_condition_exploration_outputs(
        scope_df=scope_df, condition_grid=condition_grid,
        objectives=objectives, limit=limit, common_features=common_features,
    )
    result_id, _ = save_condition_exploration_csv(result_df, payload, objectives)
    return {
        "ok": True,
        "scope_type": get_condition_scope_from_payload(payload),
        "scope_filters": scope_filters,
        "catalyst_count": int(len(scope_df)),
        "condition_count": int(condition_count),
        "total_model_rows": int(len(result_df)),
        "top_n": limit,
        "top_rows": top_rows,
        "objective_summary": objective_summary,
        "domain_summary": domain_summary(result_df["DomainStatus"]),
        "uncertainty": UNCERTAINTY_DISCLOSURE,
        "solvent_note": solvent_note,
        "result_id": result_id,
        "download_url": f"/api/download/condition_explore/{result_id}",
    }
