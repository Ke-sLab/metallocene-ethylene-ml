"""Unit tests without Flask or actual proprietary training data/model artifacts."""
import importlib
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# CI/dev-only fallback: unit services should be testable even before Flask is installed.
if importlib.util.find_spec('flask') is None:
    pkg = types.ModuleType('catalyst_platform')
    pkg.__path__ = [str(Path(__file__).resolve().parents[1] / 'catalyst_platform')]
    sys.modules.setdefault('catalyst_platform', pkg)

from config import (LITERATURE_FEATURES, COCATALYST_TYPES, COCATALYST_COLUMNS, COCATALYST_REFERENCE_MEMBERS,
                    COMPOSITE_DESCRIPTOR_DEFINITIONS, MODEL_CONFIGS)
from catalyst_platform.inputs import (parse_common_features, encode_cocatalyst, cocatalyst_group,
                                      metal_from_xyz, metal_from_structure_name,
                                      metal_from_external, load_solvent_registry)
from catalyst_platform import inference, exploration, domain


def valid_inputs():
    return {'Temperature': 70, 'Pressure': 5, 'SolventVolume': 100,
            'CatalystAmount': 0.01, 'CoCatalystAmount': 1.0,
            'SolventMolarMass': 92.14, 'SolventDensity': 0.87,
            'cocatalyst_type': 'MAO', 'solvent_type': 'Custom'}


def test_feature_schema_and_one_hot():
    assert len(LITERATURE_FEATURES) == 7
    assert len(COCATALYST_TYPES) == 8
    assert len(set([v['key'] for v in LITERATURE_FEATURES] + ['Metal_Z'] + COCATALYST_COLUMNS + list(COMPOSITE_DESCRIPTOR_DEFINITIONS))) == 22
    for name, cfg in MODEL_CONFIGS.items():
        assert len(inference.default_feature_order(cfg)) == 18, name
    assert MODEL_CONFIGS['Molecular Weight']['composite_features'] == ['Bis-Ligand Steric Width', 'Normalized Accessible Volume']
    assert COMPOSITE_DESCRIPTOR_DEFINITIONS['Bis-Ligand Steric Width'] == 'is_bis × B1_mean'
    assert 'Coordination Buried Volume' not in COMPOSITE_DESCRIPTOR_DEFINITIONS
    parsed = parse_common_features(valid_inputs())
    assert parsed['Cocat_MAO'] == 1
    assert sum(parsed[c] for c in COCATALYST_COLUMNS) == 1
    assert COCATALYST_REFERENCE_MEMBERS == ['TIBA','TEA','TEA+TIBA','Al(i-Pr)3','AlEtCl2','AlEt2Cl']
    for member in COCATALYST_REFERENCE_MEMBERS:
        assert sum(encode_cocatalyst(member).values()) == 0
        assert cocatalyst_group(member) == 'OrganoAl'
    assert sum(encode_cocatalyst('Al(i-Pr)₃').values()) == 0
    assert cocatalyst_group('AlEt₂Cl') == 'OrganoAl'
    with pytest.raises(ValueError, match='Unsupported cocatalyst'):
        encode_cocatalyst('UnknownCustomActivator')


def test_numeric_validity_and_metal_xyz():
    with pytest.raises(ValueError, match='finite'):
        parse_common_features({**valid_inputs(), 'Pressure': 'nan'})
    with pytest.raises(ValueError, match='positive'):
        parse_common_features({**valid_inputs(), 'CatalystAmount': -0.1})
    assert metal_from_structure_name('bh-Cr-Cp-C1_Et_Et_Et_Et') == 24
    assert metal_from_xyz('3\ncomment\nZr 0 0 0\nC 1 0 0\nH 2 0 0\n') == ('Zr', 40)
    with pytest.raises(ValueError, match='XYZ'):
        metal_from_xyz('2\ncomment\nC 0 0 0\nH 0 0 1\n')
    with pytest.raises(ValueError, match='Upload an XYZ'):
        metal_from_external({'metal_element': 'Ti'})
    assert metal_from_external({'xyz_text':'2\ncomment\nTi 0 0 0\nC 1 0 0\n','metal_element':'Hf'}) == ('Ti',22)
    with pytest.raises(ValueError, match='exactly one supported metal'):
        metal_from_xyz('3\ncomment\nTi 0 0 0\nCr 1 0 0\nC 2 0 0\n')


def test_scaffold_id_without_metal_uses_selected_xyz(monkeypatch):
    from catalyst_platform import data
    from catalyst_platform.inputs import metal_from_row
    monkeypatch.setattr(data, 'read_xyz_file', lambda name: (name + '.xyz',
                        '2\ncomment\nHf 0 0 0\nC 1 0 0\n'))
    assert metal_from_row(pd.Series({'Structure': 'S22_candidate_001'})) == 72


def test_curated_solvent_masses_and_manual_density():
    registry = load_solvent_registry()
    assert {name: item['SolventMolarMass'] for name,item in registry.items()} == {
        'Isobutane':58.12, 'n-heptane':100.2, 'Toluene':92.14,
        'Hexane':86.18, 'n-Pentane':72.15}
    assert all(item['SolventDensity'] is None for item in registry.values())
    result = parse_common_features({**valid_inputs(), 'solvent_type':'Toluene'})
    assert result['SolventMolarMass'] == 92.14
    assert result['SolventDensity'] == 0.87
    with pytest.raises(ValueError, match='SolventMolarMass'):
        parse_common_features({**valid_inputs(), 'solvent_type':'Toluene', 'SolventMolarMass':72.15})
    custom = parse_common_features({**valid_inputs(), 'solvent_type':'Custom', 'SolventMolarMass':111.25})
    assert custom['SolventMolarMass'] == 111.25


def test_solvent_screening_fixed_mass_manual_density():
    grid = pd.DataFrame({'SolventMolarMass':[58.12,58.12], 'SolventDensity':[0.5,0.6]})
    note = exploration.validate_condition_grid(grid, {'solvent_type':'Isobutane'})
    assert 'user supplied' in note
    with pytest.raises(ValueError, match='SolventMolarMass'):
        exploration.validate_condition_grid(grid.assign(SolventMolarMass=86.18), {'solvent_type':'Isobutane'})


def test_condition_count_and_targets():
    raw = {feature['key']: {'mode': 'fixed', 'value': '1'} for feature in LITERATURE_FEATURES}
    raw['Temperature'] = {'mode': 'range', 'min': '50', 'max': '70', 'points': '3'}
    raw['Pressure'] = {'mode': 'range', 'min': '1', 'max': '3', 'points': '3'}
    specs, count = exploration.parse_condition_specs({'condition_specs': raw})
    assert count == 9
    grid = exploration.generate_condition_grid(specs)
    assert len(grid) == 9
    with pytest.raises(ValueError, match='target value'):
        exploration.parse_objective_settings({'objectives': {'Activity': {'mode': 'target'}}})
    with pytest.raises(ValueError, match='one exact'):
        exploration.get_condition_scope_from_payload({'scope_type': 'skeleton'})


def test_domain_not_assessed_without_reference(monkeypatch):
    monkeypatch.setattr(domain, 'training_reference', lambda: None)
    statuses, warnings = domain.assess_frame(pd.DataFrame({'Pressure': [5.0]}))
    assert statuses == ['not_assessed']
    assert 'unavailable' in warnings[0]


def test_vectorized_three_target_condition_screening(monkeypatch):
    class ToyModel:
        def __init__(self, factor): self.factor = factor
        def predict(self, X):
            assert X.shape[1] == 18
            assert np.isfinite(X.to_numpy(dtype=float)).all()
            return np.full(len(X), np.log(self.factor), dtype=float)
    monkeypatch.setattr(exploration, 'load_models', lambda: {key: ToyModel(v) for key, v in zip(MODEL_CONFIGS, (10, 10000, 2))})
    monkeypatch.setattr(exploration, 'load_feature_order', lambda key, cfg: inference.default_feature_order(cfg))
    monkeypatch.setattr(exploration, 'assess_frame', lambda X: (['not_assessed'] * len(X), ['Reference unavailable'] * len(X)))
    comp = {key: 1.0 for key in COMPOSITE_DESCRIPTOR_DEFINITIONS}
    scope = pd.DataFrame([{**comp, 'Structure': 'bh-Cr-Cp-C1_H', '__XYZAvailable': True,
                           '__CategoryCode': 'bh', '__Metal': 'Cr', '__Ring': 'Cp'}])
    numeric = {k: v for k, v in valid_inputs().items() if k in {x['key'] for x in LITERATURE_FEATURES}}
    grid = pd.DataFrame([{**numeric, 'Temperature': 70}, {**numeric, 'Temperature': 80}])
    results, top, summary = exploration.create_condition_exploration_outputs(
        scope, grid, {'Activity': {'mode': 'maximize', 'target_value': None}}, 2,
        encode_cocatalyst('MAO'))
    assert len(results) == len(top) == 2
    assert results['Metal_Z'].tolist() == [24, 24]
    assert (results['Cocat_MAO'] == 1).all()
    assert (results['DomainStatus'] == 'not_assessed').all()
    assert set(summary) == {cfg['display_name'] for cfg in MODEL_CONFIGS.values()}
    assert results["OverallRank"].tolist() == [1, 1]  # identical scores must tie, not rank arbitrarily
    assert [entry["rank"] for entry in top] == [1, 1]
