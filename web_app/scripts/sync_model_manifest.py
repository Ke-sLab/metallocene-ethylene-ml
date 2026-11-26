"""Build manifest from actual model/order files. Approval is explicit and guarded."""
import argparse
import hashlib
import json
from pathlib import Path
import joblib
from catalyst_platform.compat import install_main_compat
from config import (MODEL_CONFIGS, LITERATURE_FEATURES, MODEL_MANIFEST_PATH,
                    COCATALYST_REFERENCE, COCATALYST_REFERENCE_MEMBERS, COCATALYST_COLUMNS)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description='Record and verify your own trained-model deployment metadata.')
    parser.add_argument('--approve', action='store_true', help='Approve only after auditing features, units, labels and final training pipeline.')
    parser.add_argument('--confirm-without-feature-names', action='store_true', help='Explicitly acknowledge that a model does not expose feature_names_in_; manually verify the CSV order from training code.')
    args = parser.parse_args()
    import pandas as pd
    manifest = {'schema_version': 'v18-22-column-union', 'feature_order_verified': False,
                'training_units': {v['key']: v['unit'] for v in LITERATURE_FEATURES},
                'cocatalyst_reference': COCATALYST_REFERENCE,
                'cocatalyst_reference_members': COCATALYST_REFERENCE_MEMBERS, 'models': {}}
    errors = []
    for key, cfg in MODEL_CONFIGS.items():
        order_file, model_file = Path(cfg['feature_order_file']), Path(cfg['model_path'])
        if not order_file.is_file():
            errors.append(f'{key}: missing feature order {order_file}'); continue
        order_df = pd.read_csv(order_file)
        order = order_df['feature'].astype(str).tolist() if 'feature' in order_df.columns else order_df.iloc[:, 0].astype(str).tolist()
        expected = ([entry['key'] for entry in LITERATURE_FEATURES] +
                    ['Metal_Z'] + COCATALYST_COLUMNS + cfg['composite_features'])
        if len(order) != len(expected) or len(set(order)) != len(order) or set(order) != set(expected):
            errors.append(f'{key}: feature-order CSV must contain exactly the {len(expected)} expected unique feature names')
        row = {'feature_order': order, 'model_file': str(model_file), 'sha256': None, 'feature_names_in_model': None}
        if model_file.is_file():
            row['sha256'] = digest(model_file)
            try:
                install_main_compat()
                model = joblib.load(model_file)
                actual = getattr(model, 'feature_names_in_', None)
                if actual is not None:
                    row['feature_names_in_model'] = list(actual)
                    if list(actual) != order:
                        errors.append(f'{key}: model.feature_names_in_ disagrees with CSV order')
                elif args.approve and not args.confirm_without_feature_names:
                    errors.append(f'{key}: no feature_names_in_; confirm training script order using --confirm-without-feature-names')
                n = getattr(model, 'n_features_in_', None)
                if n is not None and int(n) != len(order):
                    errors.append(f'{key}: model feature count {n} != CSV {len(order)}')
            except Exception as exc:
                errors.append(f'{key}: cannot load final pipeline: {exc}')
        elif args.approve:
            errors.append(f'{key}: missing model file {model_file}')
        manifest['models'][key] = row
    if args.approve:
        for item in LITERATURE_FEATURES:
            if 'confirm' in item['unit'].lower() or not item['unit'].strip():
                errors.append(f"Unit unverified for {item['key']} in config/settings.py")
        if len(manifest['models']) != len(MODEL_CONFIGS):
            errors.append('Not all models/feature orders present')
    manifest['feature_order_verified'] = args.approve and not errors
    Path(MODEL_MANIFEST_PATH).write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    for issue in errors: print('ERROR:', issue)
    print('Wrote:', MODEL_MANIFEST_PATH, '| approved:', manifest['feature_order_verified'])
    if errors and args.approve: raise SystemExit(1)


if __name__ == '__main__': main()
