"""Catalyst descriptor library, safe XYZ access and compact library metadata."""
import os
from threading import Lock
from pathlib import Path
import pandas as pd
from config import (COMPOSITE_EXCEL_PATH,STRUCTURE_COLUMN,XYZ_FOLDER,MODEL_CONFIGS,COMPOSITE_DESCRIPTOR_DEFINITIONS,ALLOW_MATCH_WITHOUT_SUFFIX,METAL_ATOMIC_NUMBERS,LIBRARY_CACHE_PATH,XYZ_INDEX_PATH)
_descriptor_df = None
_library_cache_df = None
_structure_lookup = None
_structure_lookup_source = None
_structure_lock = Lock()
_xyz_path_lookup = None
_xyz_path_lock = Lock()
CACHE_PATH = LIBRARY_CACHE_PATH
from .structure_naming import (
    OLD_CATEGORIES as CATEGORY_LABELS,
    normalize_structure_name as _normalize_structure_name,
    possible_xyz_filenames as _possible_xyz_filenames,
    parse_structure_filters as _parse_structure_filters,
    index_xyz_files, XYZ_EXTENSIONS,
)
from config import LIBRARY_MODE

def load_descriptor_table():
    global _descriptor_df

    if _descriptor_df is not None:
        return _descriptor_df

    path = Path(COMPOSITE_EXCEL_PATH)
    if not path.exists():
        raise FileNotFoundError(
            "Composite descriptor workbook not found. "
            "Please check COMPOSITE_EXCEL_PATH in config/settings.py."
        )

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    elif path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_excel(path)
    if df.shape[1] < 2:
        raise ValueError(
            "The composite descriptor workbook must contain at least two columns: "
            "Structure and descriptor columns."
        )

    if STRUCTURE_COLUMN not in df.columns:
        raise ValueError(f"Structure column not found in workbook: {STRUCTURE_COLUMN}")

    df[STRUCTURE_COLUMN] = df[STRUCTURE_COLUMN].astype(str).str.strip()
    if df[STRUCTURE_COLUMN].str.casefold().duplicated().any():
        raise ValueError("Duplicate Structure identifiers in descriptor workbook; ensure a unique record for each stable catalyst identity.")

    required_descriptors = sorted({f for cfg in MODEL_CONFIGS.values() for f in cfg["composite_features"]})
    missing = [f for f in required_descriptors if f not in df.columns]
    if missing:
        raise ValueError("The workbook is missing these composite descriptor columns: " + ", ".join(missing))

    missing_definitions = [f for f in required_descriptors if f not in COMPOSITE_DESCRIPTOR_DEFINITIONS]
    if missing_definitions:
        raise ValueError("COMPOSITE_DESCRIPTOR_DEFINITIONS is missing: " + ", ".join(missing_definitions))

    _descriptor_df = df
    return _descriptor_df


def normalize_structure_name(name):
    return _normalize_structure_name(name, ALLOW_MATCH_WITHOUT_SUFFIX)


def _get_structure_lookup(df):
    """Build an O(1) exact-name index only once per loaded DataFrame.

    Duplicate canonical identifiers are an error rather than an arbitrary first match.
    """
    global _structure_lookup, _structure_lookup_source
    if _structure_lookup_source is df and _structure_lookup is not None:
        return _structure_lookup
    with _structure_lock:
        if _structure_lookup_source is df and _structure_lookup is not None:
            return _structure_lookup
        lookup = {}
        for idx, name in enumerate(df[STRUCTURE_COLUMN].astype(str)):
            key = normalize_structure_name(name).casefold()
            if not key or key in lookup:
                raise ValueError(f"Duplicate or empty normalized Structure identifier: {name}. Correct the descriptor workbook and rebuild the cache.")
            lookup[key] = idx
        _structure_lookup = lookup
        _structure_lookup_source = df
        return lookup


def find_descriptor_row(df, structure_name):
    query = normalize_structure_name(structure_name).casefold()
    matched_index = _get_structure_lookup(df).get(query)
    if matched_index is not None:
        row = df.iloc[matched_index]
        return row, str(row[STRUCTURE_COLUMN])
    examples = df[STRUCTURE_COLUMN].head(10).astype(str).tolist()
    raise ValueError(
        f"Could not find this name in the Structure column: {structure_name}\n"
        f"First 10 examples: {examples}"
        + ("\nThis public package contains real examples, not the full virtual library. Use a bundled ID, external-structure mode, or configure your local library." if LIBRARY_MODE == "public_examples" else "")
    )


def get_exact_scope_row(df, structure_name):
    row, _ = find_descriptor_row(df, structure_name)
    # Series.name is the index label, not necessarily the positional index.
    return df.loc[[row.name]].copy()


def possible_xyz_filenames(structure_name):
    return _possible_xyz_filenames(structure_name)


def _get_xyz_path_lookup():
    """Load a compact filename->path index once; never glob on each request.

    The scan script produces xyz_library_parsed.csv; without it only the FIRST
    request scans XYZ_all. Re-run scan_xyz_library.py after changing filenames.
    """
    global _xyz_path_lookup
    if _xyz_path_lookup is not None:
        return _xyz_path_lookup
    with _xyz_path_lock:
        if _xyz_path_lookup is not None:
            return _xyz_path_lookup
        folder = Path(XYZ_FOLDER)
        if not folder.is_dir():
            raise FileNotFoundError(f"XYZ folder not found: {folder.resolve()}")
        metadata = XYZ_INDEX_PATH
        if metadata.is_file():
            paths = (folder / str(filename) for filename in pd.read_csv(metadata, usecols=["Filename"])["Filename"].dropna())
        else:
            paths = folder.glob("*.xyz")
        safe_paths = []
        for path in paths:
            # Preserve traversal protection for the precomputed CSV index.
            if path.parent != folder or path.suffix.casefold() not in XYZ_EXTENSIONS:
                raise ValueError(f"Unsafe XYZ filename in index: {path.name}")
            safe_paths.append(path)
        identity_lookup = index_xyz_files(safe_paths)
        lookup = {}
        for identity, path in identity_lookup.items():
            lookup["identity:" + identity] = path
        for path in safe_paths:
            lookup["file:" + path.name.casefold()] = path
        _xyz_path_lookup = lookup
        return lookup


def read_xyz_file(structure_name):
    lookup = _get_xyz_path_lookup()
    candidates = possible_xyz_filenames(structure_name)
    identity = normalize_structure_name(structure_name).casefold()
    path = lookup.get("identity:" + identity)
    if path is None:
        for filename in candidates:
            path = lookup.get("file:" + filename.casefold())
            if path is not None:
                break
    if path is not None and path.is_file():
        return path.name, path.read_text(encoding="utf-8", errors="replace")
    raise FileNotFoundError(
        f"XYZ file not indexed for '{structure_name}'. Tried: {candidates}. "
        "If XYZ_all changed, run python -m scripts.scan_xyz_library and restart the application."
    )


def build_xyz_lookup():
    folder = Path(XYZ_FOLDER)
    if not folder.is_dir():
        return {"identities": {}, "names": set(), "stems": set()}
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.casefold() in XYZ_EXTENSIONS]
    identities = index_xyz_files(files)
    return {"identities": identities,
            "names": {p.name.casefold() for p in files},
            "stems": {p.stem.casefold() for p in files}}


def xyz_available_fast(structure_name, xyz_lookup):
    return normalize_structure_name(structure_name).casefold() in xyz_lookup["identities"]


def clean_ring_token(token):
    from .structure_naming import clean_ring_token as implementation
    return implementation(token)


def parse_structure_filters(structure_name):
    return _parse_structure_filters(structure_name)


def build_library_cache_from_excel():
    df = load_descriptor_table().copy()
    xyz_lookup = build_xyz_lookup()

    structures = df[STRUCTURE_COLUMN].astype(str).tolist()
    parsed_rows = [parse_structure_filters(name) for name in structures]

    df["__CategoryCode"] = [row["category_code"] for row in parsed_rows]
    df["__CategoryLabel"] = [row["category_label"] for row in parsed_rows]
    df["__Metal"] = [row["metal"] for row in parsed_rows]
    df["__MetalZ"] = [METAL_ATOMIC_NUMBERS.get(row["metal"]) for row in parsed_rows]
    df["__Ring"] = [row["ring"] for row in parsed_rows]
    df["__XYZAvailable"] = [xyz_available_fast(name, xyz_lookup) for name in structures]

    return df


def load_library_cache():
    """Load precomputed library metadata if available; otherwise build it once in memory.

    Running `python -m scripts.scan_xyz_library` before starting the web app is recommended for
    large libraries because it creates `library_cache.csv`.
    """
    global _library_cache_df
    if not Path(COMPOSITE_EXCEL_PATH).exists():
        raise FileNotFoundError(f"Current descriptor workbook is missing: {COMPOSITE_EXCEL_PATH}; stale cache cannot substitute for an unverified source dataset.")

    if _library_cache_df is not None:
        return _library_cache_df

    required_meta = ["__CategoryCode", "__CategoryLabel", "__Metal", "__MetalZ", "__Ring", "__XYZAvailable"]
    required_descriptor_cols = sorted({f for cfg in MODEL_CONFIGS.values() for f in cfg["composite_features"]})
    required_cols = [STRUCTURE_COLUMN] + required_meta + required_descriptor_cols

    source_path = Path(COMPOSITE_EXCEL_PATH)
    cache_fresh = CACHE_PATH.exists() and (not source_path.exists() or CACHE_PATH.stat().st_mtime >= source_path.stat().st_mtime)
    if cache_fresh:
        try:
            cache_df = pd.read_csv(CACHE_PATH)
            missing = [c for c in required_cols if c not in cache_df.columns]
            if not missing:
                cache_df[STRUCTURE_COLUMN] = cache_df[STRUCTURE_COLUMN].astype(str).str.strip()
                _library_cache_df = cache_df
                return _library_cache_df
        except Exception:
            pass

    cache_df = build_library_cache_from_excel()
    _library_cache_df = cache_df
    return _library_cache_df
