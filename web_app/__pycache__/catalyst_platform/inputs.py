"""Input normalization: chemical categories, finite numbers, validated solvent pairing."""
from pathlib import Path
import re
import math
import pandas as pd
from config import (
    LITERATURE_FEATURES, COCATALYST_TYPES, COCATALYST_REFERENCE, COCATALYST_REFERENCE_MEMBERS,
    COCATALYST_COLUMNS, METAL_ATOMIC_NUMBERS, SOLVENT_REGISTRY_PATH,
)


def require_finite(value, label):
    if value is None or str(value).strip() == "":
        raise ValueError(f"Please fill in {label}.")
    try:
        result = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{label} must be numeric.") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite (not NaN or infinity).")
    return result


def load_solvent_registry():
    """Solvent molar masses are known; density is optional until user verifies it.

    The five user-supplied entries intentionally have an EMPTY density: we must not
    invent a reference density/temperature or silently reuse one from another solvent.
    """
    path = Path(SOLVENT_REGISTRY_PATH)
    if not path.exists():
        return {}
    df = pd.read_csv(path).fillna("")
    required = {"SolventType", "SolventMolarMass", "SolventDensity"}
    if not required.issubset(df.columns):
        raise ValueError(f"{path}: required columns: {sorted(required)}")
    registry = {}
    for _, row in df.iterrows():
        name = str(row["SolventType"]).strip()
        if not name:
            continue
        if name == "Custom" or name in registry:
            raise ValueError(f"Solvent registry contains reserved or duplicate name: {name}")
        mass = require_finite(row["SolventMolarMass"], name + " molar mass")
        density = (None if str(row["SolventDensity"]).strip() == ""
                   else require_finite(row["SolventDensity"], name + " density"))
        if mass <= 0 or (density is not None and density <= 0):
            raise ValueError(f"Solvent {name}: supplied molar mass and density must be positive.")
        registry[name] = {"SolventMolarMass": mass, "SolventDensity": density}
    return registry


def encode_cocatalyst(raw):
    if raw is None or not str(raw).strip():
        raise ValueError("Please choose a Cocatalyst Type.")
    name = normalize_cocatalyst_name(raw)
    if name not in COCATALYST_TYPES and name not in COCATALYST_REFERENCE_MEMBERS and name != COCATALYST_REFERENCE:
        raise ValueError(f"Unsupported cocatalyst '{name}'. Unknown types cannot be silently encoded as the all-zero reference.")
    return {column: int(name == kind) for kind, column in zip(COCATALYST_TYPES, COCATALYST_COLUMNS)}


def normalize_cocatalyst_name(raw):
    """Accept typeset chemical display names without changing canonical model flags."""
    name = str(raw).strip()
    return {"Al(i-Pr)₃": "Al(i-Pr)3", "AlEtCl₂": "AlEtCl2",
            "AlEt₂Cl": "AlEt2Cl"}.get(name, name)


def cocatalyst_group(raw):
    """Preserve the selected chemical identity while recording reference encoding."""
    name = normalize_cocatalyst_name(raw)
    encode_cocatalyst(name)
    return COCATALYST_REFERENCE if name in COCATALYST_REFERENCE_MEMBERS or name == COCATALYST_REFERENCE else name


def parse_common_features(payload):
    result = {item["key"]: require_finite(payload.get(item["key"]), item["label"])
              for item in LITERATURE_FEATURES}
    for key in ("Pressure", "SolventVolume", "CatalystAmount", "CoCatalystAmount", "SolventMolarMass", "SolventDensity"):
        if result[key] <= 0:
            raise ValueError(f"{key} must be positive in the model's training units.")
    result.update(encode_cocatalyst(payload.get("cocatalyst_type")))
    solvent = str(payload.get("solvent_type", "Custom")).strip() or "Custom"
    if solvent != "Custom":
        registry = load_solvent_registry()
        if solvent not in registry:
            raise ValueError(f"Solvent '{solvent}' is missing from the verified solvent registry. Select Custom and supply its properties, or update data/solvent_properties.csv.")
        for key in ("SolventMolarMass", "SolventDensity"):
            reference = registry[solvent][key]
            if reference is not None and not math.isclose(result[key], reference, rel_tol=1e-6, abs_tol=1e-8):
                raise ValueError(f"{solvent}: {key} does not match the curated solvent value {reference}.")
    return result


def metal_from_structure_name(name, already_metal=False):
    tokens = [str(name).strip()] if already_metal else re.split(r"[-_.\\/]+", str(name).strip())
    candidates = [token for token in tokens if token in METAL_ATOMIC_NUMBERS]
    if len(set(candidates)) != 1:
        raise ValueError(f"Cannot uniquely determine Ti/Zr/Hf/Cr metal for structure '{name}'. Confirm the filename and metal metadata.")
    return METAL_ATOMIC_NUMBERS[candidates[0]]


def metal_from_row(row):
    if "Metal_Z" in row.index and pd.notna(row["Metal_Z"]):
        val = require_finite(row["Metal_Z"], "Metal_Z")
        if int(val) not in METAL_ATOMIC_NUMBERS.values() or int(val) != val:
            raise ValueError(f"Unsupported Metal_Z in descriptor table: {val}")
        # Verify consistency against structure-name metadata if available.
        if "__Metal" in row.index and str(row["__Metal"]) in METAL_ATOMIC_NUMBERS:
            if METAL_ATOMIC_NUMBERS[str(row["__Metal"])] != int(val):
                raise ValueError("Metal_Z conflicts with structure's metal center.")
        return int(val)
    if "__Metal" in row.index and str(row["__Metal"]) in METAL_ATOMIC_NUMBERS:
        return METAL_ATOMIC_NUMBERS[str(row["__Metal"])]
    # New structure IDs may use scaffold identifiers without an element token.
    # Resolve the metal from this *one* selected XYZ on demand, never scan all
    # 256k XYZ files or guess from the scaffold prefix.
    try:
        return metal_from_structure_name(row["Structure"])
    except ValueError:
        from .data import read_xyz_file
        _, xyz_text = read_xyz_file(row["Structure"])
        return metal_from_xyz(xyz_text)[1]


def metal_from_xyz(xyz_text):
    if not isinstance(xyz_text, str) or not xyz_text.strip():
        raise ValueError("Upload an XYZ structure to identify Metal Center automatically.")
    if len(xyz_text) > 2_000_000:
        raise ValueError("XYZ file too large for the online visualization endpoint (2 MB text limit).")
    lines = xyz_text.splitlines()
    try:
        atom_count = int(lines[0].strip())
    except (ValueError, IndexError) as exc:
        raise ValueError("Invalid XYZ: first line must contain the number of atoms.") from exc
    if atom_count <= 0 or atom_count > 50_000 or len(lines) < atom_count + 2:
        raise ValueError("Invalid XYZ atom count or truncated atom list.")
    metals = []
    for index, line in enumerate(lines[2:2+atom_count], start=1):
        parts = line.split()
        if len(parts) < 4:
            raise ValueError(f"Invalid XYZ atom line {index}: element and three coordinates are required.")
        for value in parts[1:4]:
            require_finite(value, f"XYZ atom {index} coordinate")
        if parts[0] in METAL_ATOMIC_NUMBERS:
            metals.append(parts[0])
    if len(metals) != 1:
        raise ValueError("XYZ must contain exactly one supported metal atom (Ti, Zr, Hf or Cr); cannot infer Metal_Z reliably.")
    metal = metals[0]
    return metal, METAL_ATOMIC_NUMBERS[metal]


def metal_from_external(payload):
    xyz = payload.get("xyz_text", "")
    # Never accept a client-supplied metal: the uploaded XYZ is authoritative.
    return metal_from_xyz(xyz)
