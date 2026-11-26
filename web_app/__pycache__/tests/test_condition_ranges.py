"""Regression checks: numerical condition ranges only, no structural warnings."""
from pathlib import Path

import pandas as pd

from catalyst_platform import domain, exploration
from config import LITERATURE_FEATURES, PROJECT_ROOT


def test_structural_descriptors_and_metal_are_not_range_checked(monkeypatch):
    reference = pd.DataFrame({item['key']: [1.0, 100.0] for item in LITERATURE_FEATURES})
    reference['Bis-Ligand Steric Width'] = [165.0, 236.0]
    reference['Metal_Z'] = [22, 22]
    reference['Cocat_MAO'] = [1, 1]
    monkeypatch.setattr(domain, 'training_reference', lambda: reference)
    features = pd.DataFrame({item['key']: [50.0, 150.0] for item in LITERATURE_FEATURES})
    features.loc[1, [item['key'] for item in LITERATURE_FEATURES if item['key'] != 'Temperature']] = 50.0
    features['Bis-Ligand Steric Width'] = [99999.0, 99999.0]
    features['Metal_Z'] = [72, 72]
    features['Cocat_MAO'] = [0, 0]
    statuses, warnings = domain.assess_frame(features, external=True)
    assert statuses == ['within_checked_ranges', 'outside_checked_support']
    assert warnings[0] == ''
    assert 'Temperature' in warnings[1]
    assert 'Bis-Ligand Steric Width' not in ' '.join(warnings)
    assert 'structure' not in ' '.join(warnings).lower()
    assert 'Metal_Z' not in ' '.join(warnings)
    assert 'Cocat_' not in ' '.join(warnings)


def test_partial_training_reference_checks_only_present_numerical_inputs(monkeypatch):
    monkeypatch.setattr(domain, 'training_reference', lambda: pd.DataFrame({'Temperature': [20., 90.]}))
    statuses, warnings = domain.assess_frame(pd.DataFrame({'Temperature': [70., 100.],
                                                            'B5 Steric Load': [1e9, 1e9]}))
    assert statuses == ['partially_assessed', 'outside_checked_support']
    assert 'Ranges unavailable' in warnings[0]
    assert 'B5' not in ' '.join(warnings)


def test_new_ui_has_seven_numeric_ranges_and_readonly_metal_in_all_modes():
    root = Path(PROJECT_ROOT) / 'catalyst_platform'
    html = (root / 'templates' / 'index.html').read_text(encoding='utf-8')
    core = (root / 'static' / 'js' / 'core.js').read_text(encoding='utf-8')
    condition = (root / 'static' / 'js' / 'condition.js').read_text(encoding='utf-8')
    viewer = (root / 'static' / 'js' / 'viewer.js').read_text(encoding='utf-8')
    assert all(f'id="{prefix}-training-ranges"' in html for prefix in ('single', 'custom', 'screening'))
    assert 'trainingRangeHint(' not in core + condition
    assert 'const rows = literatureFeatures.map(' in core
    assert 'metalZField(prefix)' in core and 'readonly placeholder="Auto from structure"' in core
    assert 'metalZField("custom")' in condition
    assert 'screening-metal-z' in viewer
    assert '<th>Condition Range</th>' in condition
    assert '<th>Domain</th>' not in condition


def test_csv_export_renames_domain_columns_to_condition_range(monkeypatch, tmp_path):
    monkeypatch.setattr(exploration, 'CONDITION_RESULTS_DIR', tmp_path)
    result = pd.DataFrame({'DomainStatus': ['within_checked_ranges'],
                           'DomainWarnings': [''],
                           'Temperature': [50.],
                           'Structure': ['a']})
    result_id, output = exploration.save_condition_exploration_csv(
        result, {'scope_type': 'structure', 'cocatalyst_type': 'MAO', 'solvent_type': 'Custom'}, {})
    exported = pd.read_csv(output)
    assert len(result_id) == 32
    assert 'ConditionRangeStatus' in exported.columns
    assert 'ConditionRangeNotes' in exported.columns
    assert 'DomainStatus' not in exported.columns
    assert 'DomainWarnings' not in exported.columns
