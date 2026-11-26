"""Compatibility for old FunctionTransformer pickles referencing __main__.

Model/feature compatibility is still separately enforced by the manifest and order checks.
"""
import sys
import numpy as np
import pandas as pd


def replace_inf_with_nan(X):
    if isinstance(X, pd.DataFrame):
        result = X.astype(np.float64).copy()
        return result.mask(np.isinf(result))
    array = np.asarray(X, dtype=np.float64).copy()
    array[np.isinf(array)] = np.nan
    return array


def install_main_compat():
    main_module = sys.modules.get('__main__')
    if main_module is not None and not hasattr(main_module, 'replace_inf_with_nan'):
        main_module.replace_inf_with_nan = replace_inf_with_nan
