# Machine-learning workflow

## Experimental Insight Descriptors (optional CLI)

The English-only command-line script `ml/scripts/insight_descriptors.py` calculates
**26 basic geometry descriptors** and **6 SI composite descriptors** from an
UMA-optimized XYZ file. Only the **85 updated experimental catalyst IDs** are
supported; virtual-library scaffolds are not supported.

Install the optional dependencies:

```bash
conda install -c conda-forge morfeus-ml=0.7.2
python -m pip install numpy openpyxl
```

Run from `ml/scripts/` (or pass the script path from another directory):

```bash
cd ml/scripts
python insight_descriptors.py
```

Choose `1` for all 85 experimental XYZ structures, `2` for one structure, or `0`
to exit. The single-structure option supports just the name and optional `.xyz`
extension; no manual navigation to the data directory is needed.

```bash
python insight_descriptors.py --all --out all_85.xlsx
python insight_descriptors.py --one Bis-Bridged-Hf-001 --out one.xlsx
python insight_descriptors.py --one Bis-Bridged-Hf-001.xyz --out one.xlsx
python insight_descriptors.py --one /path/to/custom_uma.xyz --structure Bis-Bridged-Hf-001 --out one.xlsx
```

The script searches first in the current directory, then its own directory,
then the repository root, and finally `data/source/experimental_xyz/`. All 85
XYZ files are expected in the final directory when `--all` is selected.

A single Excel workbook contains the `Descriptors` worksheet with 33 columns
(`Structure` + 26 basic descriptors + 6 composite descriptors) and an `Errors`
worksheet for rejected XYZ inputs. The additional registry file
`ml/scripts/experimental_descriptor_registry.json` provides the 85 curated **physical substituent counts**. The script does **not** use the JSON's atom counts, hashes, or elemental compositions to calculate or reject a geometry. Those properties and all geometry-dependent descriptors are read from the input XYZ. The atom-index convention and catalyst architecture still follow its curated Structure ID; standard XYZ does not encode chemical connectivity. The registry count must be updated if a catalyst's peripheral substitution actually changes.

At this audit snapshot, a local rebuild of the three base records from these 85 XYZ files matched the committed A/Mw/PDI `conditions_only.npy` base fields exactly. The committed 27 NPY representations and final models are not modified by this descriptor CLI.

## 1. Build the base NPY records

Place the 85 experimental catalyst XYZ files in:

```text
data/source/experimental_xyz/
```

Then run:

```bash
python ml/scripts/build_base_npy.py --verify-against data/derived
```

The script reads `experimental_database.xlsx` and the XYZ files and writes:

```text
data/intermediate/A_base.npy
data/intermediate/Mw_base.npy
data/intermediate/PDI_base.npy
```

Each base record contains `name`, `elements`, `coordinates`, `atom_count`, and `y`.

## 2. Add the feature representations

Run:

```bash
python ml/scripts/add_feature_representations.py --verify-against data/derived
```

The script reads the three base NPY files together with the curated database, structural descriptor table, and catalyst/SMILES mapping. It writes the 27 rebuilt training inputs to `data/derived_rebuilt/` by default.

The committed `data/derived/` files remain the authoritative snapshots used for the reported runs. Exact RDKit regeneration requires the same RDKit behavior as the reported workflow; exact comparison against the committed snapshots is available through `--verify-against`.

## 3. Configurations and archived hyperparameters

Each run config is stored under:

```text
ml/configs/<representation>/<target>.txt
```

Each config points to:

- one standardized NPY file;
- the local full-run output directory;
- one archived hyperparameter JSON under `ml/hyperparameters/`;
- `n_splits:5`;
- `seed:48`.

The hyperparameter JSON files preserve the six-regressor settings for the reported runs. The original ZIP did not include the corresponding `res-*.txt` metric summaries; see `results/README.md`.

Validate a configuration without fitting models:

```bash
python ml/scripts/train_models.py --config ml/configs/conditions_composite/A.txt --validate-only
```

## 4. Train a target/representation

```bash
python ml/scripts/train_models.py --config ml/configs/conditions_composite/A.txt
```

A complete local run is written to:

```text
results/48/conditions_composite/A/
```

Generated fold directories, models, split files, prediction CSVs, and diagnostic figures are ignored by the top-level `.gitignore`.

The compact result summaries would normally be stored one level above (but were absent from the supplied ZIP):

```text
results/48/conditions_composite/res-A.txt
results/48/conditions_composite/res-Mw.txt
results/48/conditions_composite/res-PDI.txt
```

## 5. SHAP

After the full target run directories have been generated, for example for the composite representation:

```bash
python ml/scripts/generate_shap_figures.py --result-root results/48/conditions_composite
```

The SHAP script reads the saved split files and final pipelines from the generated A/Mw/PDI subdirectories.
