# Repository manifest (machine-learning and experimental-data release)

This manifest describes the contents of the original supplied archive **after removal of `web_app/`**. No results, virtual structures, or trained pipelines were recreated during repackaging.

## Experimental source data

- `data/source/experimental_database.xlsx`: 694 experiment records, 85 experimental catalyst identities, 47 literature/patent sources.
- `data/source/catalyst_structure_descriptors.xlsx`: 105 data rows in the supplied workbook (not necessarily 105 unique experimental catalysts).
- `data/source/catalyst_smiles.xlsx`: 85 catalyst/SMILES mapping rows.
- `data/source/experimental_xyz/`: 85 curated experimental catalyst XYZ geometries.
- `data/source/table2_reproduced.csv`: original Table 2 summary CSV.
- `data/source/test.py`: original numerical calculation logic, with Chinese comments and user-facing print messages translated to English.

## Machine-learning snapshot

- `data/derived/`: 27 original NPY inputs (nine representations x three targets; 694 records per array).
- `data/derived_rebuilt/`: 27 reconstructed NPY inputs retained exactly from the supplied archive.
- `data/intermediate/`: three base NPY arrays retained exactly from the supplied archive.
- `data/split/train_indices.csv`: 555 record indices.
- `data/split/test_indices.csv`: 139 record indices.
- Split seed: 48; cross-validation folds: five.
- `ml/configs/`: 27 target/representation configuration files.
- `ml/hyperparameters/`: 27 archived hyperparameter JSON files.
- `environment/ml-environment.yml`: research ML Conda environment specification.

The two-stage reconstruction is provided without altering the committed NPY inputs:

1. `ml/scripts/build_base_npy.py` creates the three target-specific base records.
2. `ml/scripts/add_feature_representations.py` generates nine feature representations per target and supports verification against original inputs.

## Excluded components and known omissions

- The complete `web_app/` directory was removed as requested. This also removes its Flask application, deployment assets, model pipelines, virtual-library descriptor workbook (111,118 structures), and related virtual-catalyst CLI. These data and functions are **not** available in the trimmed package.
- The original uploaded ZIP did **not** include 27 expected `results/48/<representation>/res-*.txt` publication summaries. The `results/README.md` documents their intended layout; do not infer that they are present.
- The complete 111,118-structure virtual XYZ archive was not part of the uploaded package.
- One transient Microsoft Office lock file under `data/source/` was excluded because it is not a valid research workbook.

All remaining original files were preserved byte-for-byte except documentation/configuration changes (`*.md`, `.gitignore`) and the English-only text translation in `data/source/test.py`.
