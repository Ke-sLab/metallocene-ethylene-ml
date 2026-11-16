# Mechanistically informed, condition-aware machine learning for metallocene-catalyzed ethylene homopolymerization

This repository contains the curated experimental dataset, molecular structures, feature-generation code, fixed input snapshots, hyperparameter configurations, and model-training/interpretation scripts associated with the study **“Mechanistically informed descriptors for condition-aware machine learning of metallocene-catalyzed ethylene homopolymerization.”**

This is the **research-data and machine-learning repository**. The Flask `web_app` directory, its trained deployment pipelines, and its virtual-library data are **not included** in this distribution. The experimental-data and ML scripts have otherwise been retained, apart from translating console messages/comments in the auxiliary `data/source/test.py` script into English. No scientific calculations or existing data files were intentionally changed.

## Included research snapshot

- **694** curated ethylene-homopolymerization records, **85** experimental catalyst identities, and **47** literature/patent source identifiers;
- a fixed seed-48 record-level split: **555 training** and **139 test** observations (five-fold CV on the training set);
- **nine** input representations for each of activity (**A**), weight-average molecular weight (**Mw**), and dispersity (**PDI**), with **27** original NPY input snapshots;
- the corresponding **27** rebuilt NPY snapshots and **three** intermediate base NPY files from the supplied archive;
- six regression algorithms and archived hyperparameter JSON configurations for each representation/target;
- analysis scripts for SHAP and the experimental catalyst geometry/composite descriptors.

The paper reports enumeration of **111,118** virtual metallocene catalyst structures. The enumerated library and the web prediction platform were stored under `web_app` in the supplied archive and are **outside the scope of this trimmed repository**; the 85 experimental XYZ structures remain included.

## Repository structure

```text
data/
  source/               Curated Excel data, SMILES, experimental XYZ, Table 2 check
  split/                Canonical seed-48 training/test indices
  intermediate/         Three base NPY files (retained from supplied ZIP)
  derived/              27 original NPY input snapshots
  derived_rebuilt/      27 reconstructed NPY snapshots (retained from supplied ZIP)
environment/            Conda environment specification
ml/
  scripts/              Feature generation, training, SHAP and descriptor analysis
  configs/              9 representations x 3 targets
  hyperparameters/      Archived run hyperparameters (JSON)
results/                Documentation and placeholder for local outputs
REPOSITORY_MANIFEST.md  Snapshot details and completeness notes
```

## Environment

The reference Conda specification is `environment/ml-environment.yml` (Python 3.10.17; RDKit 2023.03.1). Create and activate it from the repository root:

```bash
conda env create -f environment/ml-environment.yml
conda activate metallocene-ethylene-ml
```

For the **optional** experimental geometry-descriptor CLI, install Morfeus separately:

```bash
conda install -c conda-forge morfeus-ml=0.7.2
```

There is no root `requirements-ml.txt`; use the supplied Conda specification. See `environment/README.md` and `ml/README.md` for details.

## Rebuild and verify the NPY inputs (optional)

The original `data/derived/` files are the authoritative fixed inputs for the paper's recorded runs. Regeneration is available in two steps:

```bash
python ml/scripts/build_base_npy.py --verify-against data/derived
python ml/scripts/add_feature_representations.py --verify-against data/derived
```

The first step writes three base arrays to `data/intermediate/`. The second writes regenerated inputs to `data/derived_rebuilt/`, leaving the original snapshots unchanged. Exact reconstruction of RDKit-dependent features requires matching the software behavior of the reported environment; the `--verify-against` option identifies mismatches rather than silently accepting them.

## Model configuration, training, and SHAP

Check a configuration without fitting models:

```bash
python ml/scripts/train_models.py --config ml/configs/conditions_composite/A.txt --validate-only
```

Run the selected target/representation:

```bash
python ml/scripts/train_models.py --config ml/configs/conditions_composite/A.txt
```

A complete local run writes working outputs under `results/48/conditions_composite/A/`. After running all three targets for that representation, generate SHAP figures with:

```bash
python ml/scripts/generate_shap_figures.py --result-root results/48/conditions_composite
```

All 27 original feature inputs, configuration files, and hyperparameter JSON files are present. **The supplied archive did not include the 27 `res-*.txt` publication result summaries expected under `results/48/<representation>/`.** They are not fabricated or reconstructed here; see `results/README.md`.

## Experimental structure-descriptor and Table 2 checks

The separate geometry CLI works with the **85 experimental catalyst XYZ files** and computes 26 raw geometric descriptors plus six mechanistically informed composites:

```bash
python ml/scripts/insight_descriptors.py --all
python ml/scripts/insight_descriptors.py --one Bis-Bridged-Hf-001
```

It requires `morfeus-ml=0.7.2` as noted above. This CLI does not regenerate geometries or process the 111,118 virtual structures. The auxiliary `data/source/test.py` checks the composite-descriptor summary statistics and exports `table2_reproduced.csv` when run inside `data/source/`:

```bash
cd data/source
python test.py
```

See `ml/README.md` and `data/README.md` for the precise reconstruction methods and source-data conventions.

## Scope and reproducibility notes

- Reported held-out scores use a **random experimental-record split**; they should not be interpreted as independently validated performance on previously unseen catalyst families.
- Neither the complete virtual XYZ archive, the virtual-descriptor workbook, the web deployment models, nor the Flask prediction interface are included in this research-only release.
- The pre-existing missing publication result summaries should be restored from the original calculations, if they are intended to accompany a public release. Do not substitute invented metrics.
- A software/data license has **not** been chosen in the supplied materials. Add the license approved by the authors and institution before publishing the repository publicly.
- Before citing the virtual-catalyst library as publicly available, provide a persistent archive link/DOI through the publication or a separate data deposit.
