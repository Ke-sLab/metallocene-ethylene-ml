"""Read-only readiness check: files, feature schemas, optional training reference.
Does not load proprietary models, endorse feature order, or modify the manifest.
Run from project root: python -m scripts.check_setup
"""
from pathlib import Path
import json
import sys
import pandas as pd
from config import (PROJECT_ROOT, COMPOSITE_EXCEL_PATH, STRUCTURE_COLUMN,
                    XYZ_FOLDER, MODEL_CONFIGS, MODEL_MANIFEST_PATH,
                    TRAINING_REFERENCE_PATH, SOLVENT_REGISTRY_PATH,
                    LITERATURE_FEATURES, COCATALYST_COLUMNS,
                    LIBRARY_CACHE_PATH, XYZ_INDEX_PATH)


def main():
    errors, notes = [], []
    print('Project root:', PROJECT_ROOT)
    print('Python:', sys.executable)
    source = Path(COMPOSITE_EXCEL_PATH)
    if not source.is_file():
        errors.append('Descriptor workbook missing: ' + str(source))
    else:
        try:
            if source.suffix.lower() == '.csv':
                cols = list(pd.read_csv(source, nrows=0).columns)
            elif source.suffix.lower() == '.parquet':
                cols = list(pd.read_parquet(source).columns)  # optional Parquet support
            else:
                cols = list(pd.read_excel(source, nrows=0).columns)
            required = {STRUCTURE_COLUMN} | {c for cfg in MODEL_CONFIGS.values() for c in cfg['composite_features']}
            missing = sorted(required - set(cols))
            if missing: errors.append('Descriptor columns missing: ' + ', '.join(missing))
            else: print('OK: descriptor workbook and seven required columns')
        except Exception as exc:
            errors.append('Cannot read descriptor workbook header: ' + str(exc))
    xyz = Path(XYZ_FOLDER)
    if not xyz.is_dir() or not any(p.is_file() and p.suffix.lower() in ('.xyz', '.extxyz') for p in xyz.iterdir()):
        errors.append('No XYZ structures found in: ' + str(xyz))
    else: print('OK: XYZ directory has files (full matching checked by scan script)')
    for key, cfg in MODEL_CONFIGS.items():
        model = Path(cfg['model_path']); order = Path(cfg['feature_order_file'])
        if not model.is_file(): errors.append(f'{key}: missing model: {model}')
        if not order.is_file(): errors.append(f'{key}: missing actual trained feature-order CSV: {order}')
        else:
            try:
                order_df = pd.read_csv(order)
                features = order_df['feature'].astype(str).tolist() if 'feature' in order_df.columns else order_df.iloc[:,0].astype(str).tolist()
                expected = [f['key'] for f in LITERATURE_FEATURES]+['Metal_Z']+COCATALYST_COLUMNS+cfg['composite_features']
                if len(features) != 18 or len(set(features))!=18 or set(features)!=set(expected):
                    errors.append(f'{key}: 18 required feature names do not match training feature order')
                else: print(f'OK: {key} feature-order schema (exact order still requires approval)')
            except Exception as exc: errors.append(f'{key}: cannot read feature order: {exc}')
    if not Path(SOLVENT_REGISTRY_PATH).is_file(): errors.append('Solvent registry missing: '+ SOLVENT_REGISTRY_PATH)
    manifest = Path(MODEL_MANIFEST_PATH)
    if not manifest.is_file(): notes.append('Model manifest missing: run python -m scripts.sync_model_manifest --approve only AFTER manual verification')
    else:
        try:
            manifest_data = json.loads(manifest.read_text(encoding='utf-8'))
            approved = manifest_data.get('feature_order_verified') is True
            if not approved:
                notes.append('Model manifest not approved; run verifier after confirming actual training order and units')
            else:
                stale = []
                for key, cfg in MODEL_CONFIGS.items():
                    order_path = Path(cfg['feature_order_file'])
                    if not order_path.is_file():
                        continue
                    order_df = pd.read_csv(order_path)
                    current_order = (order_df['feature'].astype(str).tolist() if 'feature' in order_df.columns
                                     else order_df.iloc[:, 0].astype(str).tolist())
                    manifest_order = manifest_data.get('models', {}).get(key, {}).get('feature_order')
                    if manifest_order != current_order:
                        stale.append(key)
                if stale:
                    errors.append('Approved model manifest is stale for: ' + ', '.join(stale) +
                                  '. Rerun python -m scripts.sync_model_manifest --approve after checking the new models and feature-order CSV files.')
                else:
                    notes.append('Manifest approved and feature orders match; model hashes will be checked during inference')
        except Exception as exc: errors.append('Invalid model manifest: '+str(exc))
    if not Path(TRAINING_REFERENCE_PATH).is_file():
        notes.append('OPTIONAL training-only reference missing: domain will be not_assessed; never substitute virtual library or test data')
    else: notes.append('Training reference present; ensure TRAINING split only and verify model-specific splitting')
    if not LIBRARY_CACHE_PATH.is_file() or not XYZ_INDEX_PATH.is_file():
        notes.append('Library indexes missing; run python -m scripts.scan_xyz_library')
    for message in notes: print('NOTE:', message)
    for message in errors: print('ERROR:', message)
    print('CHECK RESULT:', 'file/schema checks passed' if not errors else f'{len(errors)} error(s)')
    return 1 if errors else 0

if __name__ == '__main__': raise SystemExit(main())
