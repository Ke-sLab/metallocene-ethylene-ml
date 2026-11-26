"""Virtual-library structure identity and XYZ naming rules shared by scan and serving.

The paper's S01–S27 structure IDs are stable identities. Optimization XYZ geometry
files can be named either <Structure>.xyz or <Structure>_opt.xyz; _opt is an OUTPUT
filename suffix, not a substituent or new catalyst. Exact identities never collapse
by structural approximations, substitution sorting or ligand rotation here.
"""
from pathlib import Path
import re

XYZ_EXTENSIONS = (".xyz", ".extxyz")
DOCUMENT_EXTENSIONS = XYZ_EXTENSIONS + (".mol", ".sdf", ".cif")
METALS = {"ti": "Ti", "zr": "Zr", "hf": "Hf", "cr": "Cr"}
OLD_CATEGORIES = {
    "bh": "Bridged mono-metallocene",
    "nbh": "Non-bridged mono-metallocene",
    "bm": "Bridged bis-metallocene",
    "nbm": "Non-bridged bis-metallocene",
}


def basename(value):
    # The workbook should contain bare Structure IDs. Treat Windows path separators
    # consistently if a user manually enters a filename on Linux.
    return str(value).strip().replace("\\", "/").rsplit("/", 1)[-1]


def normalize_structure_name(value, allow_suffix=True):
    name = basename(value)
    if allow_suffix:
        for ext in DOCUMENT_EXTENSIONS:
            if name.casefold().endswith(ext):
                return name[:-len(ext)]
    return name


def identity_from_xyz_filename(filename):
    """Map an optimized output filename back to the original Structure ID."""
    name = basename(filename)
    lower = name.casefold()
    ext = next((ext for ext in XYZ_EXTENSIONS if lower.endswith(ext)), None)
    if ext is None:
        raise ValueError(f"Not an XYZ/extxyz geometry filename: {name}")
    stem = name[:-len(ext)]
    if stem.casefold().endswith("_opt"):
        stem = stem[:-4]
    if not stem:
        raise ValueError(f"Empty Structure identity in geometry filename: {name}")
    return stem


def possible_xyz_filenames(structure_name):
    """Exact filename candidates, without fuzzy matching between catalysts."""
    raw = basename(structure_name)
    stem = normalize_structure_name(raw)
    names = [raw] if raw.casefold().endswith(XYZ_EXTENSIONS) else []
    for ext in XYZ_EXTENSIONS:
        names.extend((stem + ext, stem + "_opt" + ext))
    return list(dict.fromkeys(names))


def index_xyz_files(files):
    """Return identity -> Path. Reject ambiguous geometries rather than pick one."""
    lookup = {}
    filename_keys = set()
    for path in files:
        path = Path(path)
        fkey = path.name.casefold()
        if fkey in filename_keys:
            raise ValueError(f"Case-insensitive duplicate geometry filename: {path.name}")
        filename_keys.add(fkey)
        key = identity_from_xyz_filename(path.name).casefold()
        previous = lookup.get(key)
        if previous is not None:
            raise ValueError(
                f"Multiple XYZ files map to one Structure '{key}': "
                f"'{previous.name}' and '{path.name}'. Keep exactly one optimized geometry."
            )
        lookup[key] = path
    return lookup


def clean_ring_token(token):
    token = str(token).strip()
    return (token.split("_", 1)[0].strip() or "Unknown") if token else "Unknown"


def parse_structure_filters(structure_name):
    base = normalize_structure_name(structure_name)
    parts = [item.strip() for item in base.split("-") if item.strip()]
    first = parts[0] if parts else ""
    match = re.fullmatch(r"[sS](0?[1-9]|1[0-9]|2[0-7])", first)
    if match:
        scaffold_no = int(match.group(1))
        category = f"S{scaffold_no:02d}"
        if not 1 <= scaffold_no <= 27:
            raise ValueError(f"Unsupported virtual scaffold: {category}")
        expected = "Cr" if scaffold_no >= 21 else None
        metal = METALS.get(parts[1].casefold()) if len(parts) > 1 else None
        if not metal or (expected and metal != expected) or (scaffold_no <= 20 and metal == "Cr"):
            raise ValueError(f"Scaffold {category} has invalid metal in '{base}'. "
                             + ("Expected Cr." if expected else "Expected Ti/Zr/Hf."))
        if scaffold_no <= 3:
            architecture, ring = "Mono-Cp, unbridged", "Mono-Cp"
        elif scaffold_no <= 6 or scaffold_no >= 21:
            architecture, ring = "Mono-Cp, bridged", "Mono-Cp"
        elif scaffold_no <= 9:
            architecture, ring = "Bis-Cp, unbridged", "Bis-Cp"
        else:
            architecture, ring = "Bis-Cp, bridged", "Bis-Cp"
        # Substitution tokens are NOT ring-type tokens. In S11 the third token
        # is the auxiliary group Me/Et, and CMe2-C4enyl spans two '-' tokens.
        return {"category_code": category, "category_label": architecture,
                "metal": metal, "ring": ring}

    category = first.casefold() if first else "unknown"
    metal = METALS.get(parts[1].casefold(), parts[1]) if len(parts) >= 2 else "Unknown"
    ring = "Unknown"
    if category in {"bh", "nbh"} and len(parts) >= 3:
        ring = clean_ring_token(parts[2])
    elif category == "nbm":
        if len(parts) >= 4:
            ring = f"{clean_ring_token(parts[2])}-{clean_ring_token(parts[3])}"
        elif len(parts) >= 3:
            ring = clean_ring_token(parts[2])
    elif category == "bm":
        if len(parts) >= 5:
            ring = f"{clean_ring_token(parts[2])}-{clean_ring_token(parts[4])}"
        elif len(parts) >= 4:
            ring = f"{clean_ring_token(parts[2])}-{clean_ring_token(parts[3])}"
        elif len(parts) >= 3:
            ring = clean_ring_token(parts[2])
    elif len(parts) >= 3:
        ring = clean_ring_token(parts[2])
    return {"category_code": category, "category_label": OLD_CATEGORIES.get(category, "Unknown"),
            "metal": metal, "ring": ring}
