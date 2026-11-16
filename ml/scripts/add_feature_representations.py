"""Add molecular, reaction-condition, structural, and composite features to base NPY records.

This script is the second stage of the NPY workflow. It reads A_base.npy, Mw_base.npy,
and PDI_base.npy from data/intermediate and writes the 27 final training NPY files.

Feature order matches the committed training snapshots:
- conditions_only: 16 shared inputs;
- maccs_only, morgan_only, rdkit_only: molecular representation only;
- conditions_maccs, conditions_morgan, conditions_rdkit: molecular representation first,
  followed by the 16 shared inputs;
- conditions_3d: 16 shared inputs followed by 26 structural descriptors;
- conditions_composite: 16 shared inputs followed by two target-specific composites.

Use --verify-against data/derived to compare all model-consumed fields with the
committed training snapshots. Exact RDKit reproduction requires the same RDKit release
used for the reported NPY files; the verification step will stop on any mismatch.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, Descriptors, MACCSkeys


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TARGET_COLUMNS = {
    "A": "ln(A)",
    "Mw": "ln(Mw)",
    "PDI": "ln(PDI)",
}

SHARED_FEATURES = [
    "Temperature",
    "Pressure",
    "SolventVolume",
    "CatalystAmount",
    "CoCatalystAmount",
    "SolventMolarMass",
    "SolventDensity",
    "Metal_Z",
    "Cocat_MAO",
    "Cocat_PMAO",
    "Cocat_dMAO",
    "Cocat_MMAO",
    "Cocat_sMAO",
    "Cocat_SSMAO",
    "Cocat_LDHMAO",
    "Cocat_PHT",
]

RAW_3D_FEATURES = [
    "Atom_count",
    "C_count",
    "H_count",
    "Heteroatom_count",
    "ML_dist_mean",
    "ML_dist_max",
    "ML_dist_min",
    "SASA_total_area",
    "SASA_total_volume",
    "L_mean",
    "L_max",
    "L_min",
    "B1_mean",
    "B1_max",
    "B1_min",
    "B5_mean",
    "B5_max",
    "B5_min",
    "MC_dist_mean",
    "MC_dist_max",
    "MC_dist_min",
    "%VBur",
    "%Vfree",
    "n_substituents_total",
    "is_bis",
    "is_bridged",
]

COMPOSITE_FEATURES = {
    "A": ["B5 Steric Load", "Ligand Length per Atom"],
    "Mw": ["Bis-Ligand Steric Width", "Normalized Accessible Volume"],
    "PDI": ["Substituent Buried Density", "Metal-Centered Steric Confinement"],
}

EXPECTED_DIMENSIONS = {
    "conditions_only": 16,
    "maccs_only": 167,
    "morgan_only": 256,
    "rdkit_only": 209,
    "conditions_maccs": 183,
    "conditions_morgan": 272,
    "conditions_rdkit": 225,
    "conditions_3d": 42,
    "conditions_composite": 18,
}


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def normalize_name(value: object) -> str:
    return re.sub(r"^\d+-", "", str(value).strip())


def as_dict(item: object) -> dict:
    if isinstance(item, dict):
        return item
    if hasattr(item, "item"):
        value = item.item()
        if isinstance(value, dict):
            return value
    raise TypeError(f"NPY element is not a dictionary: {type(item)!r}")


def load_smiles_map(path: Path) -> Dict[str, str]:
    table = pd.read_excel(path)
    table.columns = [str(column).strip() for column in table.columns]
    if len(table.columns) < 2:
        raise ValueError("The SMILES workbook must contain at least two columns.")

    name_column = "filename" if "filename" in table.columns else table.columns[0]
    smiles_column = "smiles" if "smiles" in table.columns else table.columns[1]

    mapping: Dict[str, str] = {}
    for name, smiles in zip(table[name_column], table[smiles_column]):
        key = normalize_name(name)
        value = str(smiles).strip()
        if not key or not value or value.lower() == "nan":
            continue
        if key in mapping and mapping[key] != value:
            raise ValueError(f"Conflicting SMILES entries for catalyst {key!r}")
        mapping[key] = value
    return mapping


def load_structure_map(path: Path) -> Dict[str, Dict[str, object]]:
    table = pd.read_excel(path)
    table.columns = [str(column).strip() for column in table.columns]
    required = {"cat", *RAW_3D_FEATURES}
    missing = sorted(required - set(table.columns))
    if missing:
        raise ValueError(f"Missing structural descriptor columns: {missing}")

    mapping: Dict[str, Dict[str, object]] = {}
    for _, row in table.iterrows():
        catalyst = str(row["cat"]).strip()
        key = normalize_name(catalyst)
        values = {feature: row[feature] for feature in RAW_3D_FEATURES}
        if key in mapping:
            existing = mapping[key]
            for feature in RAW_3D_FEATURES:
                if not values_equal(existing[feature], values[feature]):
                    raise ValueError(f"Conflicting structural descriptor values for {catalyst!r}")
        mapping[key] = values
    return mapping


def values_equal(left: object, right: object) -> bool:
    try:
        return bool(np.isclose(float(left), float(right), rtol=0.0, atol=0.0, equal_nan=True))
    except Exception:
        return left == right


def calculate_representation(
    mol: Chem.Mol,
    mode: str,
    rdkit_entries: Sequence[Tuple[str, object]],
) -> Tuple[List[str], List[object]]:
    if mode == "rdkit":
        names: List[str] = []
        values: List[object] = []
        for name, function in rdkit_entries:
            names.append(name)
            try:
                values.append(function(mol))
            except Exception:
                values.append(0)
        return names, values

    if mode == "morgan":
        fingerprint = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=256)
        return [f"Morgan_{index}" for index in range(len(fingerprint))], list(fingerprint)

    if mode == "maccs":
        fingerprint = MACCSkeys.GenMACCSKeys(mol)
        return [f"MACCS_{index}" for index in range(len(fingerprint))], list(fingerprint)

    raise ValueError(f"Unsupported representation mode: {mode}")


def copy_base_record(record: Mapping[str, object]) -> dict:
    required = ("name", "elements", "coordinates", "atom_count", "y")
    missing = [key for key in required if key not in record]
    if missing:
        raise KeyError(f"Base NPY record is missing fields: {missing}")
    return {
        "name": record["name"],
        "elements": list(record["elements"]),
        "coordinates": [list(coord) for coord in record["coordinates"]],
        "atom_count": int(record["atom_count"]),
        "y": record["y"],
    }


def validate_base_alignment(base: Sequence[object], database: pd.DataFrame, target_column: str, target: str) -> None:
    if len(base) != len(database):
        raise ValueError(f"{target}_base.npy record count {len(base)} does not match database count {len(database)}")

    for index, item in enumerate(base):
        record = as_dict(item)
        row = database.iloc[index]
        if str(record["name"]).strip() != str(row["cat"]).strip():
            raise ValueError(f"Catalyst order mismatch at row {index} in {target}_base.npy")
        if not np.isclose(float(record["y"]), float(row[target_column]), rtol=0.0, atol=0.0, equal_nan=True):
            raise ValueError(f"Target mismatch at row {index} in {target}_base.npy")


def validate_structure_alignment(database: pd.DataFrame, structure_map: Mapping[str, Mapping[str, object]]) -> None:
    for index, row in database.iterrows():
        catalyst = str(row["cat"]).strip()
        key = normalize_name(catalyst)
        if key not in structure_map:
            raise ValueError(f"No structural descriptor row found for catalyst {catalyst!r}")
        for feature in RAW_3D_FEATURES:
            if not values_equal(row[feature], structure_map[key][feature]):
                raise ValueError(
                    f"Structural descriptor mismatch at database row {index + 2}: {catalyst!r}, {feature!r}"
                )


def model_fields(record: Mapping[str, object]) -> Tuple[str, float, Tuple[str, ...], np.ndarray]:
    name = str(record.get("name", record.get("cat", ""))).strip()
    y_value = float(record["y"])
    if "rdkit_descriptor" in record:
        names = tuple(str(value) for value in record.get("r_f", []))
        values = np.asarray(record["rdkit_descriptor"], dtype=float)
        return name, y_value, names, values
    if "mix_descriptor" in record:
        names = tuple(str(value) for value in record.get("mix_f", []))
        values = np.asarray(record["mix_descriptor"], dtype=float)
        return name, y_value, names, values
    raise KeyError("Record contains neither rdkit_descriptor nor mix_descriptor")


def compare_full_records(generated_path: Path, reference_path: Path) -> None:
    generated = np.load(generated_path, allow_pickle=True)
    reference = np.load(reference_path, allow_pickle=True)
    if len(generated) != len(reference):
        raise ValueError(
            f"Record-count mismatch for {generated_path.name}: generated={len(generated)}, reference={len(reference)}"
        )

    for index, (generated_item, reference_item) in enumerate(zip(generated, reference)):
        generated_record = as_dict(generated_item)
        reference_record = as_dict(reference_item)

        for key in ("name", "atom_count"):
            if generated_record[key] != reference_record[key]:
                raise ValueError(f"{key} mismatch at row {index} in {generated_path.name}")
        if generated_record["elements"] != reference_record["elements"]:
            raise ValueError(f"elements mismatch at row {index} in {generated_path.name}")
        if not np.array_equal(
            np.asarray(generated_record["coordinates"], dtype=float),
            np.asarray(reference_record["coordinates"], dtype=float),
        ):
            raise ValueError(f"coordinates mismatch at row {index} in {generated_path.name}")

        generated_fields = model_fields(generated_record)
        reference_fields = model_fields(reference_record)
        if generated_fields[0] != reference_fields[0]:
            raise ValueError(f"Name mismatch at row {index} in {generated_path.name}")
        if not np.isclose(generated_fields[1], reference_fields[1], rtol=0.0, atol=0.0, equal_nan=True):
            raise ValueError(f"Target mismatch at row {index} in {generated_path.name}")
        if generated_fields[2] != reference_fields[2]:
            raise ValueError(f"Feature-name mismatch at row {index} in {generated_path.name}")
        if not np.allclose(generated_fields[3], reference_fields[3], rtol=0.0, atol=0.0, equal_nan=True):
            difference = np.flatnonzero(
                ~np.isclose(generated_fields[3], reference_fields[3], rtol=0.0, atol=0.0, equal_nan=True)
            )
            first = int(difference[0]) if len(difference) else -1
            raise ValueError(
                f"Feature-value mismatch at row {index}, feature {first} in {generated_path.name}"
            )

        for optional_key in ("mix_excel_row",):
            if optional_key in reference_record and generated_record.get(optional_key) != reference_record.get(optional_key):
                raise ValueError(f"{optional_key} mismatch at row {index} in {generated_path.name}")

    print(f"Verified full record content: {generated_path.name}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the 27 final NPY feature representations from base NPY files.")
    parser.add_argument(
        "--database",
        default="data/source/experimental_database.xlsx",
        help="Curated experimental database.",
    )
    parser.add_argument(
        "--structure-descriptors",
        default="data/source/catalyst_structure_descriptors.xlsx",
        help="Catalyst-level structural descriptor workbook.",
    )
    parser.add_argument(
        "--smiles",
        default="data/source/catalyst_smiles.xlsx",
        help="Catalyst-name/SMILES workbook.",
    )
    parser.add_argument(
        "--base-dir",
        default="data/intermediate",
        help="Directory containing A_base.npy, Mw_base.npy, and PDI_base.npy.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/derived_rebuilt",
        help="Output directory for the 27 generated NPY files.",
    )
    parser.add_argument(
        "--verify-against",
        default=None,
        help="Optional directory containing committed NPY snapshots for exact content comparison.",
    )
    parser.add_argument(
        "--expected-rdkit-count",
        type=int,
        default=209,
        help="Expected number of RDKit descriptors in the reported workflow.",
    )
    parser.add_argument(
        "--expected-rdkit-version",
        default="2023.03.1",
        help="Exact RDKit version used for the reported NPY workflow.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    database_path = resolve_path(args.database)
    structure_path = resolve_path(args.structure_descriptors)
    smiles_path = resolve_path(args.smiles)
    base_dir = resolve_path(args.base_dir)
    output_dir = resolve_path(args.output_dir)
    reference_dir = resolve_path(args.verify_against) if args.verify_against else None

    database = pd.read_excel(database_path)
    database.columns = [str(column).strip() for column in database.columns]
    required_columns = {"cat", *SHARED_FEATURES, *RAW_3D_FEATURES, *TARGET_COLUMNS.values()}
    for names in COMPOSITE_FEATURES.values():
        required_columns.update(names)
    missing = sorted(required_columns - set(database.columns))
    if missing:
        raise ValueError(f"Missing database columns: {missing}")

    structure_map = load_structure_map(structure_path)
    validate_structure_alignment(database, structure_map)
    smiles_map = load_smiles_map(smiles_path)

    if args.expected_rdkit_version and rdBase.rdkitVersion != args.expected_rdkit_version:
        raise RuntimeError(
            f"Expected RDKit {args.expected_rdkit_version}, but found {rdBase.rdkitVersion}"
        )

    rdkit_entries = list(Descriptors._descList)
    if len(rdkit_entries) != args.expected_rdkit_count:
        raise RuntimeError(
            f"Expected {args.expected_rdkit_count} RDKit descriptors, but this environment provides {len(rdkit_entries)}. "
            "Use the reported RDKit environment before regenerating final NPY files."
        )

    molecular_cache: Dict[str, Dict[str, Tuple[List[str], List[object]]]] = {}
    for catalyst_name in database["cat"].astype(str):
        key = normalize_name(catalyst_name)
        if key in molecular_cache:
            continue
        if key not in smiles_map:
            raise ValueError(f"No SMILES found for catalyst {catalyst_name!r}")
        mol = Chem.MolFromSmiles(smiles_map[key])
        if mol is None:
            raise ValueError(f"RDKit cannot parse the SMILES for catalyst {catalyst_name!r}")
        molecular_cache[key] = {
            mode: calculate_representation(mol, mode, rdkit_entries)
            for mode in ("maccs", "morgan", "rdkit")
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"RDKit version: {rdBase.rdkitVersion}")
    print(f"Database records: {len(database)}")

    for target, target_column in TARGET_COLUMNS.items():
        base_path = base_dir / f"{target}_base.npy"
        if not base_path.is_file():
            raise FileNotFoundError(f"Base NPY not found: {base_path}")
        base = np.load(base_path, allow_pickle=True)
        validate_base_alignment(base, database, target_column, target)

        records: Dict[str, List[dict]] = {name: [] for name in EXPECTED_DIMENSIONS}

        for zero_index, item in enumerate(base):
            row = database.iloc[zero_index]
            row_number = zero_index + 2
            base_record = copy_base_record(as_dict(item))
            catalyst_name = str(base_record["name"]).strip()
            key = normalize_name(catalyst_name)

            shared_values = [row[feature] for feature in SHARED_FEATURES]
            structural_values = [structure_map[key][feature] for feature in RAW_3D_FEATURES]
            composite_names = COMPOSITE_FEATURES[target]
            composite_values = [row[feature] for feature in composite_names]

            records["conditions_only"].append(
                {
                    **base_record,
                    "mix_descriptor": list(shared_values),
                    "mix_f": list(SHARED_FEATURES),
                    "mix_excel_row": row_number,
                }
            )
            records["conditions_3d"].append(
                {
                    **base_record,
                    "mix_descriptor": list(shared_values) + list(structural_values),
                    "mix_f": list(SHARED_FEATURES) + list(RAW_3D_FEATURES),
                    "mix_excel_row": row_number,
                }
            )
            records["conditions_composite"].append(
                {
                    **base_record,
                    "mix_descriptor": list(shared_values) + list(composite_values),
                    "mix_f": list(SHARED_FEATURES) + list(composite_names),
                    "mix_excel_row": row_number,
                }
            )

            for mode in ("maccs", "morgan", "rdkit"):
                names, values = molecular_cache[key][mode]
                records[f"{mode}_only"].append(
                    {
                        **base_record,
                        "rdkit_descriptor": list(values),
                        "r_f": list(names),
                    }
                )
                records[f"conditions_{mode}"].append(
                    {
                        **base_record,
                        "mix_descriptor": list(values) + list(shared_values),
                        "mix_f": list(names) + list(SHARED_FEATURES),
                        "mix_excel_row": row_number,
                    }
                )

        for representation, representation_records in records.items():
            if not representation_records:
                raise RuntimeError(f"No records generated for {target}/{representation}")
            first_record = representation_records[0]
            feature_names = first_record.get("r_f", first_record.get("mix_f", []))
            expected_dimension = EXPECTED_DIMENSIONS[representation]
            if len(feature_names) != expected_dimension:
                raise RuntimeError(
                    f"{target}/{representation}: expected {expected_dimension} features, got {len(feature_names)}"
                )

            output_path = output_dir / f"{target}_{representation}.npy"
            np.save(output_path, np.asarray(representation_records, dtype=object), allow_pickle=True)
            print(f"Saved {output_path}: {len(representation_records)} records x {len(feature_names)} features")

            if reference_dir is not None:
                reference_path = reference_dir / output_path.name
                if not reference_path.is_file():
                    raise FileNotFoundError(f"Reference NPY not found: {reference_path}")
                compare_full_records(output_path, reference_path)


if __name__ == "__main__":
    main()
