"""Build the three base NPY files from the curated database and catalyst XYZ files.

Each output record contains only the fields that existed before descriptor addition:
name, elements, coordinates, atom_count, and y.

Default inputs and outputs are resolved from the repository root:
- data/source/experimental_database.xlsx
- data/source/experimental_xyz/*.xyz
- data/intermediate/A_base.npy
- data/intermediate/Mw_base.npy
- data/intermediate/PDI_base.npy

Use --verify-against data/derived to compare the reconstructed base metadata against
committed final NPY snapshots without modifying those snapshots.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TARGET_COLUMNS = {
    "A": "ln(A)",
    "Mw": "ln(Mw)",
    "PDI": "ln(PDI)",
}

ELEMENT_NUMBER = {
    "H": 1,
    "He": 2,
    "Li": 3,
    "Be": 4,
    "B": 5,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "Ne": 10,
    "Na": 11,
    "Mg": 12,
    "Al": 13,
    "Si": 14,
    "P": 15,
    "S": 16,
    "Cl": 17,
    "Ar": 18,
    "K": 19,
    "Ca": 20,
    "Sc": 21,
    "Ti": 22,
    "V": 23,
    "Cr": 24,
    "Mn": 25,
    "Fe": 26,
    "Co": 27,
    "Ni": 28,
    "Cu": 29,
    "Zn": 30,
    "Ga": 31,
    "Ge": 32,
    "As": 33,
    "Se": 34,
    "Br": 35,
    "Kr": 36,
    "Rb": 37,
    "Sr": 38,
    "Y": 39,
    "Zr": 40,
    "Nb": 41,
    "Mo": 42,
    "Tc": 43,
    "Ru": 44,
    "Rh": 45,
    "Pd": 46,
    "Ag": 47,
    "Cd": 48,
    "In": 49,
    "Sn": 50,
    "Sb": 51,
    "Te": 52,
    "I": 53,
    "Xe": 54,
    "Cs": 55,
    "Ba": 56,
    "La": 57,
    "Ce": 58,
    "Pr": 59,
    "Nd": 60,
    "Pm": 61,
    "Sm": 62,
    "Eu": 63,
    "Gd": 64,
    "Tb": 65,
    "Dy": 66,
    "Ho": 67,
    "Er": 68,
    "Tm": 69,
    "Yb": 70,
    "Lu": 71,
    "Hf": 72,
    "Ta": 73,
    "W": 74,
    "Re": 75,
    "Os": 76,
    "Ir": 77,
    "Pt": 78,
    "Au": 79,
    "Hg": 80,
    "Tl": 81,
    "Pb": 82,
    "Bi": 83,
    "Po": 84,
    "At": 85,
    "Rn": 86,
    "Fr": 87,
    "Ra": 88,
    "Ac": 89,
    "Th": 90,
}


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def normalize_name(value: object) -> str:
    return re.sub(r"^\d+-", "", str(value).strip())


def xyz_aliases(path: Path) -> List[str]:
    stem = path.stem.strip()
    aliases = [stem]
    if stem.lower().endswith("_opt"):
        aliases.append(stem[:-4])
    aliases.extend(normalize_name(alias) for alias in list(aliases))
    return list(dict.fromkeys(alias for alias in aliases if alias))


def index_xyz_files(xyz_dir: Path) -> Dict[str, Path]:
    if not xyz_dir.is_dir():
        raise FileNotFoundError(f"XYZ directory not found: {xyz_dir}")

    indexed: Dict[str, Path] = {}
    xyz_files = sorted(path for path in xyz_dir.rglob("*") if path.is_file() and path.suffix.lower() == ".xyz")
    if not xyz_files:
        raise FileNotFoundError(f"No XYZ files found under: {xyz_dir}")

    for path in xyz_files:
        for alias in xyz_aliases(path):
            if alias in indexed and indexed[alias] != path:
                raise ValueError(
                    f"Ambiguous XYZ alias {alias!r}: {indexed[alias].name!r} and {path.name!r}"
                )
            indexed[alias] = path

    return indexed


def find_xyz_path(catalyst_name: str, xyz_index: Mapping[str, Path]) -> Path:
    candidates = [catalyst_name, normalize_name(catalyst_name)]
    for candidate in candidates:
        if candidate in xyz_index:
            return xyz_index[candidate]
    raise FileNotFoundError(f"No XYZ file matched catalyst {catalyst_name!r}")


def parse_xyz_file(path: Path) -> Tuple[List[int], List[List[float]], int]:
    lines = path.read_text(encoding="utf-8", errors="strict").splitlines()
    if not lines:
        raise ValueError(f"Empty XYZ file: {path}")

    try:
        atom_count = int(lines[0].strip())
    except Exception as exc:
        raise ValueError(f"Invalid atom count in XYZ file: {path}") from exc

    atom_lines = lines[2 : atom_count + 2]
    if len(atom_lines) != atom_count:
        raise ValueError(
            f"XYZ atom-line count mismatch in {path}: expected {atom_count}, got {len(atom_lines)}"
        )

    elements: List[int] = []
    coordinates: List[List[float]] = []
    for line_number, line in enumerate(atom_lines, start=3):
        parts = line.split()
        if len(parts) < 4:
            raise ValueError(f"Invalid XYZ atom line {line_number} in {path}: {line!r}")
        symbol = parts[0]
        if symbol not in ELEMENT_NUMBER:
            raise ValueError(f"Unsupported element symbol {symbol!r} in {path}")
        try:
            xyz = [float(parts[1]), float(parts[2]), float(parts[3])]
        except Exception as exc:
            raise ValueError(f"Invalid coordinate values on line {line_number} in {path}") from exc
        elements.append(ELEMENT_NUMBER[symbol])
        coordinates.append(xyz)

    return elements, coordinates, atom_count


def as_dict(item: object) -> dict:
    if isinstance(item, dict):
        return item
    if hasattr(item, "item"):
        value = item.item()
        if isinstance(value, dict):
            return value
    raise TypeError(f"NPY element is not a dictionary: {type(item)!r}")


def compare_base_fields(base_path: Path, reference_path: Path) -> None:
    base = np.load(base_path, allow_pickle=True)
    reference = np.load(reference_path, allow_pickle=True)
    if len(base) != len(reference):
        raise ValueError(
            f"Record-count mismatch: {base_path.name}={len(base)}, {reference_path.name}={len(reference)}"
        )

    for index, (base_item, ref_item) in enumerate(zip(base, reference)):
        left = as_dict(base_item)
        right = as_dict(ref_item)
        for key in ("name", "atom_count"):
            if left[key] != right[key]:
                raise ValueError(f"{key} mismatch at row {index} for {base_path.name}")
        if left["elements"] != right["elements"]:
            raise ValueError(f"elements mismatch at row {index} for {base_path.name}")
        if not np.array_equal(
            np.asarray(left["coordinates"], dtype=float),
            np.asarray(right["coordinates"], dtype=float),
        ):
            raise ValueError(f"coordinates mismatch at row {index} for {base_path.name}")
        if not np.isclose(float(left["y"]), float(right["y"]), rtol=0.0, atol=0.0, equal_nan=True):
            raise ValueError(f"target mismatch at row {index} for {base_path.name}")

    print(f"Verified base fields: {base_path.name} against {reference_path.name}")


def build_base_records(database: pd.DataFrame, target_column: str, xyz_index: Mapping[str, Path]) -> List[dict]:
    xyz_cache: Dict[str, Tuple[List[int], List[List[float]], int]] = {}
    records: List[dict] = []

    for _, row in database.iterrows():
        catalyst_name = str(row["cat"]).strip()
        if catalyst_name not in xyz_cache:
            xyz_path = find_xyz_path(catalyst_name, xyz_index)
            xyz_cache[catalyst_name] = parse_xyz_file(xyz_path)

        elements, coordinates, atom_count = xyz_cache[catalyst_name]
        records.append(
            {
                "name": catalyst_name,
                "elements": list(elements),
                "coordinates": [list(coord) for coord in coordinates],
                "atom_count": int(atom_count),
                "y": row[target_column],
            }
        )

    return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build A/Mw/PDI base NPY files from the database and XYZ structures.")
    parser.add_argument(
        "--database",
        default="data/source/experimental_database.xlsx",
        help="Curated experimental database.",
    )
    parser.add_argument(
        "--xyz-dir",
        default="data/source/experimental_xyz",
        help="Directory containing the 85 curated catalyst XYZ files.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/intermediate",
        help="Directory for A_base.npy, Mw_base.npy, and PDI_base.npy.",
    )
    parser.add_argument(
        "--verify-against",
        default=None,
        help="Optional directory containing committed final NPY files used to verify base metadata.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    database_path = resolve_path(args.database)
    xyz_dir = resolve_path(args.xyz_dir)
    output_dir = resolve_path(args.output_dir)
    reference_dir = resolve_path(args.verify_against) if args.verify_against else None

    database = pd.read_excel(database_path)
    database.columns = [str(column).strip() for column in database.columns]
    required = {"cat", *TARGET_COLUMNS.values()}
    missing = sorted(required - set(database.columns))
    if missing:
        raise ValueError(f"Missing database columns: {missing}")

    xyz_index = index_xyz_files(xyz_dir)
    missing_catalysts = sorted(
        catalyst
        for catalyst in database["cat"].astype(str).str.strip().unique()
        if catalyst not in xyz_index and normalize_name(catalyst) not in xyz_index
    )
    if missing_catalysts:
        preview = ", ".join(missing_catalysts[:10])
        raise FileNotFoundError(
            f"Missing XYZ files for {len(missing_catalysts)} catalyst identities. First entries: {preview}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Database records: {len(database)}")
    print(f"Unique catalyst identities: {database['cat'].nunique()}")

    for target, target_column in TARGET_COLUMNS.items():
        records = build_base_records(database, target_column, xyz_index)
        output_path = output_dir / f"{target}_base.npy"
        np.save(output_path, np.asarray(records, dtype=object), allow_pickle=True)
        print(f"Saved {output_path}: {len(records)} records")

        if reference_dir is not None:
            reference_path = reference_dir / f"{target}_conditions_only.npy"
            if not reference_path.is_file():
                raise FileNotFoundError(f"Reference NPY not found: {reference_path}")
            compare_base_fields(output_path, reference_path)


if __name__ == "__main__":
    main()
