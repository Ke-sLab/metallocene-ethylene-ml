"""Recover feature orders from the ACTUAL fitted pipelines when available.

This is an optional helper, not a mandatory step. Existing CSV files are never
changed unless --overwrite is explicitly requested. If the model exposes no
feature_names_in_, an order cannot be reconstructed safely: refuse unless the
user explicitly asks for a PROVISIONAL, unverified --template.

Run: python -m scripts.generate_feature_orders
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

from catalyst_platform.compat import install_main_compat
from config import LITERATURE_FEATURES, MODEL_CONFIGS, COCATALYST_COLUMNS


def expected_features(cfg):
    return ([item['key'] for item in LITERATURE_FEATURES] + ['Metal_Z'] +
            COCATALYST_COLUMNS + list(cfg['composite_features']))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--template', action='store_true',
                   help='Explicitly allow guessed-order template when model has no feature_names_in_. Must verify with original training code.')
    p.add_argument('--overwrite', action='store_true',
                   help='Overwrite an existing order only after checking it against the original training pipeline.')
    args = p.parse_args(argv)
    install_main_compat()
    output = []
    # Validate every available model/order before writing ANY new files.
    for key, cfg in MODEL_CONFIGS.items():
        path = Path(cfg['feature_order_file'])
        if path.exists() and not args.overwrite:
            print('SKIPPED existing (never overwritten):', path)
            continue
        model_path = Path(cfg['model_path'])
        if not model_path.is_file():
            raise FileNotFoundError(f'{key}: trained model unavailable: {model_path}. Copy real models first.')
        model = joblib.load(model_path)
        actual = getattr(model, 'feature_names_in_', None)
        expected = expected_features(cfg)
        if actual is None:
            if not args.template:
                raise ValueError(f'{key}: model has no feature_names_in_. Recover the exact input column order from your training code and save it as a one-column feature CSV. To generate a merely provisional template, pass --template and verify it manually.')
            actual = expected
            print('WARNING: PROVISIONAL order (NOT recovered from fitted model):', key)
        order = list(map(str, actual))
        if len(order) != len(expected) or len(set(order)) != len(order) or set(order) != set(expected):
            raise ValueError(f'{key}: fitted feature names do not match required 18-feature schema. Expected names: {expected}; found: {order}')
        output.append((key, path, order))
    for key, path, order in output:
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({'feature': order}).to_csv(path, index=False, encoding='utf-8-sig')
        print(f'Wrote {key}: {path} ({len(order)} features)')
    if not output:
        print('Nothing generated: all three feature-order files already exist.')


if __name__ == '__main__':
    main()
