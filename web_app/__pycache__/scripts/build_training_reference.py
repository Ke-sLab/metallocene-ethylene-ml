"""Create a marginal-domain reference from the real TRAINING subset only.

Required: all 22 features (7 numeric + Metal_Z + 8 indicators + 6 structural
composites), each row one real experiment. Not an uncertainty calibration,
not a source of physical feasibility bounds, not virtual library descriptors.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from config import (LITERATURE_FEATURES, COCATALYST_COLUMNS,
                    COMPOSITE_DESCRIPTOR_DEFINITIONS, METAL_ATOMIC_NUMBERS,
                    TRAINING_REFERENCE_PATH)


FEATURE_COLUMNS = ([v['key'] for v in LITERATURE_FEATURES] + ['Metal_Z'] +
                   COCATALYST_COLUMNS + list(COMPOSITE_DESCRIPTOR_DEFINITIONS))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='Real training-split features CSV (not all records or virtual library)')
    parser.add_argument('--confirm-training-only', action='store_true', help='Confirm input contains ONLY the actual training subset of the deployed model(s)')
    args = parser.parse_args(argv)
    if not args.confirm_training_only:
        parser.error('Pass --confirm-training-only only after verifying this CSV contains exclusively the actual model training split.')
    source = Path(args.input)
    target = Path(TRAINING_REFERENCE_PATH)
    if source.resolve() == target.resolve():
        raise ValueError('Input and output must differ. Supply the original training features CSV.')
    df = pd.read_csv(source)
    if df.empty:
        raise ValueError('Training reference input must contain real training rows; header-only templates are not valid.')
    missing = [key for key in FEATURE_COLUMNS if key not in df.columns]
    if missing:
        raise ValueError('Missing required training feature columns: ' + ', '.join(missing))
    numeric = df[FEATURE_COLUMNS].apply(pd.to_numeric, errors='coerce')
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError('All 22 training feature columns must contain finite numeric values; inspect and correct source rows.')
    if not numeric['Metal_Z'].isin(METAL_ATOMIC_NUMBERS.values()).all():
        raise ValueError('Metal_Z contains unsupported values. Expected Ti=22, Zr=40, Hf=72, Cr=24.')
    indicators = numeric[COCATALYST_COLUMNS]
    if not indicators.isin([0, 1]).all().all() or (indicators.sum(axis=1) > 1).any():
        raise ValueError('Cocatalyst indicator columns must be binary and contain at most one 1 per row (all 0 = OrganoAl reference).')
    optional = [c for c in ['CocatalystType', 'SolventType'] if c in df.columns]
    output = df[FEATURE_COLUMNS + optional].copy()
    target.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(target, index=False, encoding='utf-8-sig')
    print(f'Wrote {len(output)} actual training rows with {len(FEATURE_COLUMNS)} required features to: {target}')
    print('This is a marginal training-range check only, NOT a calibrated applicability domain or prediction interval.')
    print('If the three deployed models use different training splits, this shared reference cannot faithfully represent each model.')


if __name__ == '__main__':
    main()
