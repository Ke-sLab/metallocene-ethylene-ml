"""Build a verified, exact-match S01–S27 descriptor/optimized-XYZ index.

Run: python -m scripts.scan_xyz_library
Library size is read from the descriptor workbook and is never hard-coded.
"""
from pathlib import Path
import pandas as pd

from config import (
    METAL_ATOMIC_NUMBERS, COMPOSITE_EXCEL_PATH, STRUCTURE_COLUMN,
    XYZ_FOLDER, MODEL_CONFIGS, ALLOW_MATCH_WITHOUT_SUFFIX,
    LIBRARY_CACHE_PATH, XYZ_INDEX_PATH, XYZ_SUMMARY_PATH,
)
from catalyst_platform.structure_naming import (
    normalize_structure_name as _normalize_name,
    parse_structure_filters as _parse_filters,
    identity_from_xyz_filename, index_xyz_files, XYZ_EXTENSIONS,
    possible_xyz_filenames,
)


def normalize_structure_name(name):
    return _normalize_name(name, ALLOW_MATCH_WITHOUT_SUFFIX)


def parse_structure_filters(filename):
    """Preserve the original scan-script metadata return shape."""
    identity = identity_from_xyz_filename(filename) if Path(filename).suffix.casefold() in XYZ_EXTENSIONS else normalize_structure_name(filename)
    metadata = _parse_filters(identity)
    return {
        "Filename": Path(filename).name,
        "Structure": identity,
        "CategoryCode": metadata["category_code"],
        "CategoryName": metadata["category_label"],
        "Metal": metadata["metal"],
        "RingStructure": metadata["ring"],
    }


def build_xyz_lookup():
    folder = Path(XYZ_FOLDER)
    if not folder.is_dir():
        return {"names": set(), "stems": set(), "files": [], "identities": {}}
    # scandir/iterdir once, including uppercase extensions and .extxyz outputs.
    files = sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.casefold() in XYZ_EXTENSIONS),
                   key=lambda p: p.name.casefold())
    identities = index_xyz_files(files)  # detects ambiguous A.xyz vs A_opt.xyz
    return {"names": {p.name.casefold() for p in files},
            "stems": {p.stem.casefold() for p in files},
            "files": files, "identities": identities}


def xyz_available_fast(structure_name, xyz_lookup):
    return normalize_structure_name(structure_name).casefold() in xyz_lookup["identities"]


def _load_descriptors():
    source = Path(COMPOSITE_EXCEL_PATH)
    if not source.is_file():
        raise FileNotFoundError(f"Composite descriptor workbook not found: {source.resolve()}")
    if source.suffix.casefold() == ".csv":
        df = pd.read_csv(source)
    elif source.suffix.casefold() == ".parquet":
        df = pd.read_parquet(source)
    else:
        df = pd.read_excel(source)
    if STRUCTURE_COLUMN not in df.columns:
        raise ValueError(f"Structure column not found in workbook: {STRUCTURE_COLUMN}")
    if df[STRUCTURE_COLUMN].isna().any():
        raise ValueError("Empty Structure cells in descriptor workbook")
    df[STRUCTURE_COLUMN] = df[STRUCTURE_COLUMN].astype(str).str.strip()
    identities = df[STRUCTURE_COLUMN].map(normalize_structure_name).str.casefold()
    if (identities == "").any() or identities.duplicated().any():
        examples = df.loc[identities.duplicated(keep=False), STRUCTURE_COLUMN].head(6).tolist()
        raise ValueError(f"Duplicate/empty normalized Structure identifiers: {examples}")
    required = sorted({feature for cfg in MODEL_CONFIGS.values() for feature in cfg["composite_features"]})
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError("Missing composite descriptor columns: " + ", ".join(missing))
    return df, identities


def main():
    LIBRARY_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    descriptors, workbook_ids = _load_descriptors()
    lookup = build_xyz_lookup()
    files = lookup["files"]
    xyz_rows = [parse_structure_filters(path.name) for path in files]
    columns = ["Filename", "Structure", "CategoryCode", "CategoryName", "Metal", "RingStructure"]
    pd.DataFrame(xyz_rows, columns=columns).to_csv(XYZ_INDEX_PATH, index=False, encoding="utf-8-sig")

    wb_keys = set(workbook_ids)
    xyz_keys = set(lookup["identities"])
    missing = wb_keys - xyz_keys
    unused = xyz_keys - wb_keys
    # Human-readable mismatch report: exact IDs, never automatically rename files.
    workbook_original = dict(zip(workbook_ids, descriptors[STRUCTURE_COLUMN]))
    report_rows = ([{"Issue": "Workbook_missing_XYZ", "Structure": workbook_original[key], "Filename": ""}
                    for key in sorted(missing)] +
                   [{"Issue": "XYZ_not_in_workbook", "Structure": key,
                     "Filename": lookup["identities"][key].name} for key in sorted(unused)])
    report_path = LIBRARY_CACHE_PATH.parent / "xyz_match_report.csv"
    pd.DataFrame(report_rows, columns=["Issue", "Structure", "Filename"]).to_csv(
        report_path, index=False, encoding="utf-8-sig")

    print(f"Workbook structures: {len(descriptors)}")
    print(f"XYZ files found: {len(files)}")
    print(f"Workbook structures with matched XYZ: {len(descriptors) - len(missing)}")
    print(f"Workbook structures missing XYZ: {len(missing)}")
    print(f"XYZ structures absent from workbook: {len(unused)}")
    print(f"Match report: {report_path}")
    if missing:
        print("First missing workbook structures:")
        for key in sorted(missing)[:10]:
            print("  ", workbook_original[key])
        raise ValueError(
            f"{len(missing)} workbook structures lack an exact geometry. "
            f"See {report_path}. Old library_cache.csv is NOT refreshed; "
            "do not restart platform before fixing the discrepancy."
        )

    parsed = [_parse_filters(structure) for structure in descriptors[STRUCTURE_COLUMN]]
    cache = descriptors.copy()
    cache["__CategoryCode"] = [row["category_code"] for row in parsed]
    cache["__CategoryLabel"] = [row["category_label"] for row in parsed]
    cache["__Metal"] = [row["metal"] for row in parsed]
    cache["__MetalZ"] = [METAL_ATOMIC_NUMBERS.get(row["metal"]) for row in parsed]
    cache["__Ring"] = [row["ring"] for row in parsed]
    cache["__XYZAvailable"] = True
    bad_metal = cache.loc[cache["__MetalZ"].isna(), STRUCTURE_COLUMN].head(10).tolist()
    if bad_metal:
        raise ValueError(f"Cannot determine Ti/Zr/Hf/Cr metal from these Structure IDs: {bad_metal}")
    cache.to_csv(LIBRARY_CACHE_PATH, index=False, encoding="utf-8-sig")

    summary = (cache.groupby(["__CategoryCode", "__CategoryLabel", "__Metal", "__Ring"], dropna=False)
               .agg(StructureCount=(STRUCTURE_COLUMN, "count"), XYZAvailableCount=("__XYZAvailable", "sum"))
               .reset_index().rename(columns={
                   "__CategoryCode": "CategoryCode", "__CategoryLabel": "CategoryName",
                   "__Metal": "Metal", "__Ring": "RingStructure"}))
    summary.to_csv(XYZ_SUMMARY_PATH, index=False, encoding="utf-8-sig")
    for created in (XYZ_INDEX_PATH, XYZ_SUMMARY_PATH, LIBRARY_CACHE_PATH):
        print(f"Created: {created}")
    print("MATCH COMPLETE: every workbook structure has one unambiguous optimized XYZ.")
    if unused:
        print("NOTE: Additional XYZ geometries not in descriptor workbook are not used by the platform.")


if __name__ == "__main__":
    main()
