"""Actual bundled assets and inference; no mock predictions or synthetic geometry."""
import json,hashlib
from pathlib import Path
import pandas as pd
import numpy as np
from app import app
from config import PROJECT_ROOT,XYZ_FOLDER,COMPOSITE_EXCEL_PATH,MODEL_CONFIGS

NAME='S01-Hf-H-H-H-H-Me'

def test_every_public_example_is_a_real_matched_geometry():
    manifest=json.loads((PROJECT_ROOT/'data/examples/manifest.json').read_text())
    table=pd.read_excel(COMPOSITE_EXCEL_PATH)
    assert len(table)==manifest['sample_count']==68
    assert set(table.Structure)=={d['Structure'] for d in manifest['examples']}
    assert {d['scaffold'] for d in manifest['examples']}=={f'S{i:02}' for i in range(1,28)}
    client=app.test_client()
    for d in manifest['examples']:
        path=Path(XYZ_FOLDER)/d['filename']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==d['sha256']
        response=client.post('/api/structure',json={'structure_name':d['Structure']})
        assert response.status_code==200,response.get_json()
        assert response.get_json()['metal']==d['metal']

def test_three_real_predictions_match_external_mode():
    client=app.test_client()
    row=pd.read_csv(PROJECT_ROOT/'data/training_reference/training_reference.csv').iloc[0]
    keys=['Temperature','Pressure','SolventVolume','CatalystAmount','CoCatalystAmount','SolventMolarMass','SolventDensity']
    payload={k:float(row[k]) for k in keys}
    flags=[k for k in row.index if k.startswith('Cocat_') and row[k]==1]
    payload.update(cocatalyst_type=flags[0].removeprefix('Cocat_') if flags else 'TIBA',solvent_type='Custom',structure_name=NAME)
    original=client.post('/api/predict/library',json=payload)
    assert original.status_code==200,original.get_json()
    d=pd.read_excel(COMPOSITE_EXCEL_PATH).set_index('Structure').loc[NAME]
    payload.update(d.to_dict());payload['xyz_text']=(Path(XYZ_FOLDER)/(NAME+'.xyz')).read_text()
    external=client.post('/api/predict/manual',json=payload)
    assert external.status_code==200,external.get_json()
    assert len(original.get_json()['predictions'])==3
    for key,value in original.get_json()['predictions'].items():
        np.testing.assert_allclose(value['ln_value'],external.get_json()['predictions'][key]['ln_value'],rtol=1e-12)

def test_offline_renderer_and_honest_sample_count():
    client=app.test_client();page=client.get('/').get_data(as_text=True)
    assert 'https://3Dmol.org' not in page
    assert '/static/vendor/3Dmol-min.js' in page
    assert client.get('/static/vendor/3Dmol-min.js').status_code==200
    config=client.get('/api/config').get_json()
    assert config['row_count']==68 and config['library_mode']=='public_examples'
    response=client.post('/api/structure',json={'structure_name':'not-in-public-examples'})
    assert response.status_code==400 and 'public package' in response.get_json()['error']
