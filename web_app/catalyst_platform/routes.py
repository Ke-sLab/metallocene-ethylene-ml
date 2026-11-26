"""HTTP API: request/response boundaries; all modeling resides in services."""
from pathlib import Path
import os
import re
from flask import Blueprint, jsonify, render_template, request, send_file
from config import (STRUCTURE_COLUMN,XYZ_FOLDER,LITERATURE_FEATURES,COMPOSITE_DESCRIPTOR_DEFINITIONS,MODEL_CONFIGS,COCATALYST_TYPES,COCATALYST_REFERENCE,COCATALYST_REFERENCE_MEMBERS,COCATALYST_COLUMNS,METAL_ATOMIC_NUMBERS,COMPOSITE_EXCEL_PATH,MODEL_MANIFEST_PATH,TRAINING_REFERENCE_PATH)
from .data import *
from .inference import *
from .exploration import *
from .inputs import metal_from_external, metal_from_xyz, encode_cocatalyst, load_solvent_registry, metal_from_row, cocatalyst_group
from .domain import assess_frame, combine_assessments, domain_summary, numeric_training_ranges, UNCERTAINTY_DISCLOSURE
import json
from config import LIBRARY_MODE
from .jobs import enqueue, status_for_user, authorize_download, DB_PATH

def async_mode():
    return os.getenv("JOB_MODE", "sync").strip().lower() == "async"

bp = Blueprint("platform", __name__)

@bp.route("/", methods=["GET"])
def index():
    return render_template("index.html")


def deployment_readiness():
    missing = []
    if not Path(COMPOSITE_EXCEL_PATH).exists():
        missing.append(f"Missing catalyst descriptors: {COMPOSITE_EXCEL_PATH}")
    for name, cfg in MODEL_CONFIGS.items():
        if not Path(cfg["model_path"]).exists():
            missing.append(f"Missing final model for {name}: {cfg['model_path']}")
        if not Path(cfg["feature_order_file"]).exists():
            missing.append(f"Missing ACTUAL trained feature order: {cfg['feature_order_file']}")
    path = Path(MODEL_MANIFEST_PATH)
    if not path.exists():
        missing.append("Missing model_manifest.json")
    else:
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if manifest.get("feature_order_verified") is not True:
                missing.append("Model feature orders and training units have not been verified in model_manifest.json")
            if manifest.get("training_units") != {row["key"]: row["unit"] for row in LITERATURE_FEATURES}:
                missing.append("Training units changed: rerun sync_model_manifest.py --approve after checking the model inputs")
            if (manifest.get("cocatalyst_reference") != COCATALYST_REFERENCE or
                    manifest.get("cocatalyst_reference_members") != COCATALYST_REFERENCE_MEMBERS):
                missing.append("Cocatalyst reference definition changed: reapprove model_manifest.json")
        except Exception as exc:
            missing.append(f"Invalid model manifest: {exc}")
    return missing


@bp.route("/api/health", methods=["GET"])
def api_health():
    missing = deployment_readiness()
    return jsonify({"ok": True, "deployment_ready": not missing, "setup_items": missing,
                    "app": "Catalyst Prediction Platform", "job_mode": "async" if async_mode() else "sync", "uncertainty": UNCERTAINTY_DISCLOSURE})


@bp.route("/api/config", methods=["GET"])
def api_config():
    """Bootstrap UI even before user supplies new trained models and descriptor workbook."""
    try:
        solvents = load_solvent_registry()
        missing = deployment_readiness()
        models_public = {}
        for name, cfg in MODEL_CONFIGS.items():
            models_public[name] = {
                "display_name": cfg["display_name"], "real_label": cfg["real_label"],
                "real_unit": cfg["real_unit"], "screening_direction": cfg.get("screening_direction", "desc"),
                "composite_display": get_descriptor_display(cfg["composite_features"]),
                "feature_count": len(default_feature_order(cfg)),
            }
        try:
            row_count = len(load_library_cache()) if Path(COMPOSITE_EXCEL_PATH).exists() else 0
        except Exception as exc:
            missing.append(f"Descriptor library is invalid: {exc}")
            row_count = 0
        return jsonify({
            "ok": True, "structure_column": STRUCTURE_COLUMN, "xyz_folder": XYZ_FOLDER,
            "row_count": int(row_count), "literature_features": LITERATURE_FEATURES,
            "library_mode": LIBRARY_MODE,
            "training_ranges": numeric_training_ranges(),
            "all_composite_descriptors": [{"name": k, "formula": v} for k,v in COMPOSITE_DESCRIPTOR_DEFINITIONS.items()],
            "target_descriptor_summary": get_target_descriptor_summary(), "model_configs": models_public,
            "cocatalyst_types": COCATALYST_TYPES, "cocatalyst_reference": COCATALYST_REFERENCE,
            "cocatalyst_reference_members": COCATALYST_REFERENCE_MEMBERS,
            "metals": list(METAL_ATOMIC_NUMBERS), "solvents": solvents,
            "deployment_ready": not missing, "setup_items": missing,
            "domain_reference_available": Path(TRAINING_REFERENCE_PATH).exists(),
            "async_condition_jobs": async_mode(),
            "uncertainty": UNCERTAINTY_DISCLOSURE,
        })
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@bp.route("/api/structure", methods=["POST"])
def api_structure():
    try:
        payload = request.get_json(force=True)
        structure_name = str(payload.get("structure_name", "")).strip()

        if not structure_name:
            raise ValueError("Please enter a Structure name.")

        df = load_library_cache()
        _, matched_structure = find_descriptor_row(df, structure_name)
        xyz_filename, xyz_text = read_xyz_file(matched_structure)
        metal, metal_z = metal_from_xyz(xyz_text)

        return jsonify({
            "ok": True,
            "matched_structure": matched_structure,
            "xyz_filename": xyz_filename,
            "xyz_text": xyz_text,
            "metal": metal, "metal_z": metal_z,
        })

    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@bp.route("/api/structure/identify_metal", methods=["POST"])
def api_identify_metal():
    """Validate the uploaded XYZ and return its metal; no user entry is trusted."""
    try:
        xyz_text = (request.get_json(force=True) or {}).get("xyz_text", "")
        metal, atomic_number = metal_from_xyz(xyz_text)
        return jsonify({"ok": True, "metal": metal, "metal_z": atomic_number})
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@bp.route("/api/predict/library", methods=["POST"])
def api_predict_library():
    try:
        payload = request.get_json(force=True)
        structure_name = str(payload.get("structure_name", "")).strip()

        if not structure_name:
            raise ValueError("Please enter a Structure name.")

        df = load_library_cache()
        descriptor_row, matched_structure = find_descriptor_row(df, structure_name)
        xyz_filename, xyz_text = read_xyz_file(matched_structure)

        feature_dict = build_feature_dict_from_library(payload, descriptor_row)
        xyz_metal, xyz_atomic_number = metal_from_xyz(xyz_text)
        if xyz_atomic_number != feature_dict["Metal_Z"]:
            raise ValueError(f"XYZ metal {xyz_metal} disagrees with descriptor metadata Metal_Z={feature_dict['Metal_Z']}.")
        models = load_models()

        predictions = {}
        model_inputs = []
        for model_key, cfg in MODEL_CONFIGS.items():
            predictions[cfg["display_name"]] = predict_for_model(model_key, models[model_key], cfg, feature_dict)
            model_inputs.append(build_model_input(feature_dict, model_key, cfg))
        statuses, warnings = combine_assessments(model_inputs)

        return jsonify({
            "ok": True,
            "matched_structure": matched_structure,
            "xyz_filename": xyz_filename,
            "xyz_text": xyz_text,
            "predictions": predictions,
            "domain": {"status": statuses[0], "warnings": warnings[0], "uncertainty": UNCERTAINTY_DISCLOSURE},
            "metal": xyz_metal, "metal_z": feature_dict["Metal_Z"],
            "cocatalyst_group": cocatalyst_group(payload.get("cocatalyst_type")),
        })

    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@bp.route("/api/condition_scope_preview", methods=["POST"])
def api_condition_scope_preview():
    try:
        payload = request.get_json(force=True)
        scope = preview_condition_scope(payload)

        condition_count = None
        total_model_rows = None
        try:
            _, condition_count = parse_condition_specs(payload)
            total_model_rows = int(scope["matched_count"]) * int(condition_count)
        except Exception:
            pass

        return jsonify({
            "ok": True,
            **scope,
            "condition_count": condition_count,
            "total_model_rows": total_model_rows,
            "max_model_rows": CONDITION_EXPLORER_MAX_MODEL_ROWS,
        })
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@bp.route("/api/predict/condition_explore", methods=["POST"])
def api_predict_condition_explore():
    """Backward-compatible local sync route; disabled on the multi-user server."""
    if async_mode():
        return jsonify({"ok": False, "error": "This deployment uses the screening queue. Submit /api/jobs/condition_explore instead."}), 409
    try:
        payload = request.get_json(force=True) or {}
        return jsonify(execute_condition_exploration(payload))
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@bp.route("/api/jobs/condition_explore", methods=["POST"])
def api_submit_condition_job():
    if not async_mode():
        return jsonify({"ok": False, "error": "Start the server and one worker with JOB_MODE=async to enable the persistent queue."}), 409
    try:
        if request.content_length is not None and request.content_length > 65536:
            return jsonify({"ok": False, "error": "Screening JSON exceeds 64 KiB."}), 413
        missing = deployment_readiness()
        if missing:
            return jsonify({"ok": False, "error": "Deployment verification is incomplete: " + "; ".join(missing)}), 503
        payload = request.get_json(force=True) or {}
        # Reject malformed inputs / oversized grids BEFORE occupying a queue slot.
        rows, _ = select_condition_scope_rows(payload)
        parsed_specs, count = parse_condition_specs(payload)
        if count * len(rows) > CONDITION_EXPLORER_MAX_MODEL_ROWS:
            raise ValueError(f"Requested {count * len(rows):,} rows exceeds the {CONDITION_EXPLORER_MAX_MODEL_ROWS:,}-row safety limit.")
        validate_condition_grid(generate_condition_grid(parsed_specs), payload)
        encode_cocatalyst(payload.get("cocatalyst_type"))
        parse_objective_settings(payload)
        job_id, token = enqueue(payload)
        return jsonify({"ok": True, "job_id": job_id, "job_token": token,
                        "status": "queued", "status_url": f"/api/jobs/{job_id}"}), 202
    except OverflowError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 429
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@bp.route("/api/jobs/<job_id>", methods=["GET"])
def api_condition_job_status(job_id):
    token = request.headers.get('X-Job-Token', '')
    status = status_for_user(job_id, token)
    if status is None:
        return jsonify({"ok": False, "error": "Job not found or access token invalid/expired."}), 404
    return jsonify({"ok": True, **status})


@bp.route("/api/download/condition_explore/<result_id>", methods=["GET"])
def api_download_condition_explore(result_id):
    if re.fullmatch(r"[a-f0-9]{32}", result_id) is None:
        return jsonify({"ok": False, "error": "Invalid result id."}), 400
    safe_id = result_id
    # The server-mode download is accessible only with the originating job's
    # cryptographically random access token. Avoid publicly guessable CSV URLs.
    if async_mode() and not authorize_download(request.args.get("job", ""), request.args.get("token", ""), safe_id):
        return jsonify({"ok": False, "error": "Access denied or screening result expired."}), 403
    path = CONDITION_RESULTS_DIR / f"{safe_id}.csv"
    if not path.exists():
        return jsonify({"ok": False, "error": "Condition exploration CSV not found or expired."}), 404

    response = send_file(
        path,
        as_attachment=True,
        download_name=f"condition_space_screening_{safe_id}.csv",
        mimetype="text/csv",
    )
    response.headers["Cache-Control"] = "private, no-store"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@bp.route("/api/predict/manual", methods=["POST"])
def api_predict_manual():
    try:
        payload = request.get_json(force=True)
        selected_targets = normalize_target_selection(payload)

        # An XYZ upload is mandatory; determine its metal before validating the
        # numerical form, so missing XYZ gets a clear and actionable error.
        metal, metal_z = metal_from_external(payload)
        feature_dict = parse_literature_features(payload)
        feature_dict["Metal_Z"] = metal_z

        # Only require the composite descriptors used by the selected target(s).
        required_composite_features = get_required_composite_features_for_targets(selected_targets)
        feature_dict.update(parse_composite_features(payload, required_composite_features))

        models = load_models()
        predictions = {}
        model_inputs = []
        for model_key in selected_targets:
            cfg = MODEL_CONFIGS[model_key]
            predictions[cfg["display_name"]] = predict_for_model(
                model_key,
                models[model_key],
                cfg,
                feature_dict,
            )
            model_inputs.append(build_model_input(feature_dict, model_key, cfg))
        statuses, warnings = combine_assessments(model_inputs, external=True)
        return jsonify({
            "ok": True, "predictions": predictions, "metal": metal, "metal_z": feature_dict["Metal_Z"],
            "cocatalyst_group": cocatalyst_group(payload.get("cocatalyst_type")),
            "domain": {"status": statuses[0], "warnings": warnings[0], "uncertainty": UNCERTAINTY_DISCLOSURE},
        })

    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@bp.route("/api/predict/manual_all", methods=["POST"])
def api_predict_manual_all():
    return api_predict_manual()

