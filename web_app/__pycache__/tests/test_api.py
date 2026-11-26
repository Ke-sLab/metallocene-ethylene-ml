"""Integration smoke tests; run after installing requirements.txt."""
import pytest
pytest.importorskip('flask')
from app import app


def test_setup_api_and_static_assets():
    client = app.test_client()
    homepage = client.get('/')
    assert homepage.status_code == 200
    content = homepage.get_data(as_text=True)
    for expected in ('Single Catalyst Prediction', 'Condition-Space Screening', 'External Structure Prediction'):
        assert expected in content
    assert 'static/css/app.css' in content
    assert 'static/js/core.js' in content
    assert 'static/js/condition.js' in content
    health = client.get('/api/health').get_json()
    assert health['ok'] is True
    cfg = client.get('/api/config').get_json()
    assert cfg['ok'] is True
    assert cfg['model_configs']['Activity']['feature_count'] == 18
    assert len(cfg['cocatalyst_types']) == 8
    assert cfg['cocatalyst_reference'] == 'OrganoAl'
    assert len(cfg['cocatalyst_reference_members']) == 6
    assert cfg['solvents']['Toluene']['SolventMolarMass'] == 92.14
    assert cfg['solvents']['Toluene']['SolventDensity'] is None


def test_xyz_metal_identification_endpoint_and_external_upload_required():
    client = app.test_client()
    sample_xyz = '3\nexample\nZr 0 0 0\nC 1 0 0\nH 2 0 0\n'
    valid = client.post('/api/structure/identify_metal', json={'xyz_text':sample_xyz})
    assert valid.status_code == 200
    assert valid.get_json()['metal_z'] == 40
    invalid = client.post('/api/structure/identify_metal', json={'xyz_text':'2\ncomment\nC 0 0 0\nH 1 0 0\n'})
    assert invalid.status_code == 400
    without_xyz = client.post('/api/predict/manual', json={'metal_element':'Ti'})
    assert without_xyz.status_code == 400
    assert 'Upload an XYZ' in without_xyz.get_json()['error']
