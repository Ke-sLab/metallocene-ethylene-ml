"""UI-only upgrade regressions, independent of proprietary models and Flask."""
from pathlib import Path

import pandas as pd

from catalyst_platform import domain
from config import LITERATURE_FEATURES, PROJECT_ROOT


def test_training_bounds_are_real_min_max_not_fake_defaults(monkeypatch, tmp_path):
    reference = pd.DataFrame({
        'Temperature': [15.2, 105.0, None],
        'Pressure': [1.0, 16.0, 8.0],
        'CatalystAmount': [0.002, 0.1, 0.05],
    })
    input_path = tmp_path / 'training_reference.csv'
    reference.to_csv(input_path, index=False)
    monkeypatch.setattr(domain, 'TRAINING_REFERENCE_PATH', str(input_path))
    domain.training_reference.cache_clear()
    try:
        ranges = domain.numeric_training_ranges()
        assert ranges['Temperature'] == {'min': 15.2, 'max': 105.0, 'unit': '°C'}
        assert ranges['CatalystAmount']['min'] == 0.002
        assert ranges['Pressure']['max'] == 16.0
        assert 'SolventDensity' not in ranges  # No training evidence -> no invented range.
        assert set(ranges).issubset({row['key'] for row in LITERATURE_FEATURES})
    finally:
        domain.training_reference.cache_clear()


def test_missing_reference_means_no_displayed_numeric_limits(monkeypatch, tmp_path):
    monkeypatch.setattr(domain, 'TRAINING_REFERENCE_PATH', str(tmp_path / 'missing.csv'))
    domain.training_reference.cache_clear()
    try:
        assert domain.numeric_training_ranges() == {}
    finally:
        domain.training_reference.cache_clear()


def test_ui_does_not_expose_encoding_implementation_as_help_text():
    ui = (PROJECT_ROOT / 'catalyst_platform' / 'templates' / 'index.html').read_text(encoding='utf-8')
    js = (PROJECT_ROOT / 'catalyst_platform' / 'static' / 'js' / 'core.js').read_text(encoding='utf-8')
    assert 'XYZ uploads are used for visualization' not in ui
    assert 'all eight flags = 0' not in js
    assert 'Exactly one chemical.' not in js
    assert 'trainingRangeHint(item.key)' not in js
    assert 'renderTrainingRangePanels()' in js
    assert 'numeric_training_ranges()' in (PROJECT_ROOT / 'catalyst_platform' / 'routes.py').read_text(encoding='utf-8')
    assert 'cocatalystReferenceMembers' in js  # Underlying mapping remains.
