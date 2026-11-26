"""Project-root anchored configuration; independent of working directory."""
from pathlib import Path
import os
import hashlib
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = PROJECT_ROOT / "runtime"
CACHE_DIR = RUNTIME_DIR / "cache"
JOB_DIR = RUNTIME_DIR / "jobs"
RESULTS_DIR = RUNTIME_DIR / "results"
LOG_DIR = RUNTIME_DIR / "logs"
LIBRARY_CACHE_PATH = CACHE_DIR / "library_cache.csv"
XYZ_INDEX_PATH = CACHE_DIR / "xyz_library_parsed.csv"
XYZ_SUMMARY_PATH = CACHE_DIR / "xyz_library_summary.csv"

# ============================================================
# User configuration
# ============================================================

# Composite descriptor workbook.
# Keep your current file name here.
# Required columns:
#   Structure
#   B5 Steric Load
#   Ligand Length per Atom
#   Bis-Ligand Steric Width
#   Normalized Accessible Volume
#   Substituent Buried Density
#   Metal-Centered Steric Confinement
COMPOSITE_EXCEL_PATH = str(PROJECT_ROOT / "data" / "descriptors" / "virtual_library_composite_descriptors.xlsx")
STRUCTURE_COLUMN = "Structure"

# Folder containing built-in XYZ files.
XYZ_FOLDER = str(PROJECT_ROOT / "data" / "virtual_library" / "XYZ_all")

# Both paths must be supplied together to avoid mixing examples with another library.
_external_table = os.environ.get("WEB_COMPOSITE_PATH", "").strip()
_external_xyz = os.environ.get("WEB_XYZ_DIR", "").strip()
if bool(_external_table) != bool(_external_xyz):
    raise ValueError("Set both WEB_COMPOSITE_PATH and WEB_XYZ_DIR, or neither for bundled examples.")
LIBRARY_MODE = "local_library" if _external_table else "public_examples"
if _external_table:
    def _anchored(value):
        path = Path(value).expanduser()
        return str((path if path.is_absolute() else PROJECT_ROOT / path).resolve())
    COMPOSITE_EXCEL_PATH = _anchored(_external_table)
    XYZ_FOLDER = _anchored(_external_xyz)
    # A local full library must not reuse the public-example metadata cache.
    _profile = hashlib.sha256((COMPOSITE_EXCEL_PATH + '\n' + XYZ_FOLDER).encode()).hexdigest()[:16]
    CACHE_DIR = RUNTIME_DIR / 'cache' / ('local_' + _profile)
    LIBRARY_CACHE_PATH = CACHE_DIR / 'library_cache.csv'
    XYZ_INDEX_PATH = CACHE_DIR / 'xyz_library_parsed.csv'
    XYZ_SUMMARY_PATH = CACHE_DIR / 'xyz_library_summary.csv'
EXAMPLE_MANIFEST_PATH = PROJECT_ROOT / "data" / "examples" / "manifest.json"

# Numerical units confirmed by the dataset owner (2026-09-16).
# No implicit unit conversion is performed by the application.
LITERATURE_FEATURES = [
    {"key": "Temperature", "label": "Temperature", "unit": "°C", "default": ""},
    {"key": "Pressure", "label": "Pressure", "unit": "atm", "default": ""},
    {"key": "SolventVolume", "label": "Solvent Volume", "unit": "mL", "default": ""},
    {"key": "CatalystAmount", "label": "Catalyst Amount", "unit": "mmol", "default": ""},
    {"key": "CoCatalystAmount", "label": "Cocatalyst Amount", "unit": "mmol", "default": ""},
    {"key": "SolventMolarMass", "label": "Solvent Molar Mass", "unit": "g/mol", "default": ""},
    {"key": "SolventDensity", "label": "Solvent Density", "unit": "g/mL", "default": ""},
]

# One-of-K encoding with an explicitly named reference category.
COCATALYST_TYPES = ["MAO", "PMAO", "dMAO", "MMAO", "sMAO", "SSMAO", "LDHMAO", "PHT"]
COCATALYST_REFERENCE = "OrganoAl"
# The six EXPLICITLY DOCUMENTED members of the all-zero reference category.
# Do not map unlisted activators to this reference automatically.
COCATALYST_REFERENCE_MEMBERS = ["TIBA", "TEA", "TEA+TIBA", "Al(i-Pr)3", "AlEtCl2", "AlEt2Cl"]
COCATALYST_COLUMNS = [f"Cocat_{name}" for name in COCATALYST_TYPES]
METAL_ATOMIC_NUMBERS = {"Ti": 22, "Zr": 40, "Hf": 72, "Cr": 24}
SOLVENT_REGISTRY_PATH = str(PROJECT_ROOT / "config" / "solvent_properties.csv")
TRAINING_REFERENCE_PATH = str(PROJECT_ROOT / "data" / "training_reference" / "training_reference.csv")
MODEL_MANIFEST_PATH = str(PROJECT_ROOT / "config" / "model_manifest.json")

# Composite descriptor definitions.
# Keys must match the column names in COMPOSITE_EXCEL_PATH and model feature names.
COMPOSITE_DESCRIPTOR_DEFINITIONS = {
    "B5 Steric Load": "B5_max × n_substituents_total",
    "Ligand Length per Atom": "L_mean / Atom_count",
    "Bis-Ligand Steric Width": "is_bis × B1_mean",
    "Normalized Accessible Volume": "SASA_total_volume / Atom_count",
    "Substituent Buried Density": "n_substituents_total / VBur_3.5",
    "Metal-Centered Steric Confinement": "B5_max / MC_dist_mean",
}

# Model-specific settings.
# Each model uses:
#   7 numerical descriptors + Metal_Z + 8 cocatalyst flags + 2 target-specific composite descriptors
#
# screening_direction controls the target ordering in condition-space results:
#   desc = larger values rank higher
#   asc  = smaller values rank higher
MODEL_CONFIGS = {
    "Activity": {
        "model_path": str(PROJECT_ROOT / "model_files" / "activity_final_pipeline.joblib"),
        "display_name": "Activity Prediction",
        "ln_label": "ln(Activity)",
        "real_label": "Activity",
        "real_unit": "kg/mol·h",
        "transform": "exp",
        "screening_direction": "desc",
        "composite_features": ["B5 Steric Load", "Ligand Length per Atom"],
        "feature_order_file": str(PROJECT_ROOT / "data" / "feature_orders" / "feature_order_activity.csv"),
    },
    "Molecular Weight": {
        "model_path": str(PROJECT_ROOT / "model_files" / "molecular_weight_final_pipeline.joblib"),
        "display_name": "Molecular Weight Prediction",
        "ln_label": "ln(Molecular Weight)",
        "real_label": "Molecular Weight",
        "real_unit": "g/mol",
        "transform": "exp",
        "screening_direction": "desc",
        "composite_features": ["Bis-Ligand Steric Width", "Normalized Accessible Volume"],
        "feature_order_file": str(PROJECT_ROOT / "data" / "feature_orders" / "feature_order_molecular_weight.csv"),
    },
    "Molecular Weight Distribution": {
        "model_path": str(PROJECT_ROOT / "model_files" / "molecular_weight_distribution_final_pipeline.joblib"),
        "display_name": "Molecular Weight Distribution Prediction",
        "ln_label": "ln(Molecular Weight Distribution)",
        "real_label": "Molecular Weight Distribution",
        "real_unit": "",
        "transform": "exp",
        "screening_direction": "asc",
        "composite_features": ["Substituent Buried Density", "Metal-Centered Steric Confinement"],
        "feature_order_file": str(PROJECT_ROOT / "data" / "feature_orders" / "feature_order_pdi.csv"),
    },
}

# Allows users to enter names such as "xxx.xyz" while matching "xxx" in the Structure column.
ALLOW_MATCH_WITHOUT_SUFFIX = True
