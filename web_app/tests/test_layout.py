"""Project paths, cocatalyst encoding, and compatibility behavior without user artifacts."""
from pathlib import Path
import numpy as np
import pandas as pd
from config import PROJECT_ROOT,COMPOSITE_EXCEL_PATH,MODEL_MANIFEST_PATH,MODEL_CONFIGS,LIBRARY_CACHE_PATH,XYZ_INDEX_PATH
from catalyst_platform.compat import replace_inf_with_nan


def test_layout_root_anchored():
    assert Path(COMPOSITE_EXCEL_PATH)== PROJECT_ROOT/'data'/'descriptors'/'virtual_library_composite_descriptors.xlsx'
    assert Path(MODEL_MANIFEST_PATH)==PROJECT_ROOT/'config'/'model_manifest.json'
    assert LIBRARY_CACHE_PATH==PROJECT_ROOT/'runtime'/'cache'/'library_cache.csv'
    assert XYZ_INDEX_PATH==PROJECT_ROOT/'runtime'/'cache'/'xyz_library_parsed.csv'
    assert all(Path(v['model_path']).parent==PROJECT_ROOT/'model_files' for v in MODEL_CONFIGS.values())


def test_legacy_transform_preserves_names_and_numeric_values():
    df=pd.DataFrame({'Temperature':[1.0,np.inf],'Pressure':[-np.inf,5.0]})
    result=replace_inf_with_nan(df)
    assert isinstance(result,pd.DataFrame) and list(result.columns)==list(df.columns)
    assert np.isnan(result.iloc[0,1]) and np.isnan(result.iloc[1,0])
    old=df.to_numpy(dtype=float).copy();old[np.isinf(old)]=np.nan
    np.testing.assert_allclose(result.to_numpy(),old,equal_nan=True)
    arr=replace_inf_with_nan(old)
    assert isinstance(arr,np.ndarray)
    np.testing.assert_allclose(arr,old,equal_nan=True)


def test_server_modules_present():
    assert (PROJECT_ROOT/'server'/'run_waitress.py').is_file()
    assert (PROJECT_ROOT/'server'/'worker.py').is_file()
    assert (PROJECT_ROOT/'start_platform.py').is_file()
