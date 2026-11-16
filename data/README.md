# Data layout

## `source/`

- `experimental_database.xlsx` - 694 curated experimental records;
- `catalyst_structure_descriptors.xlsx` - catalyst-level structural descriptor table;
- `catalyst_smiles.xlsx` - catalyst-name/SMILES mapping used for RDKit, Morgan, and MACCS generation;
- `experimental_xyz/` - the curated 85 experimental XYZ structures used by the optional Insight Descriptors CLI and the base-record reconstruction workflow.

The spreadsheet contents should remain identical to the data used for the reported calculations. In the audited archive, rebuilding the three base NPY files from these 85 XYZ files matches the saved `conditions_only.npy` base fields (names, elements, atom counts, coordinates, and targets). This is not a claim that every downstream feature representation has been regenerated. Do not manually reformat numerical values or rename scientific columns without documenting the change.

## `intermediate/`

Generated locally by `ml/scripts/build_base_npy.py`:

```text
A_base.npy
Mw_base.npy
PDI_base.npy
```

These reproducible intermediates are retained and tracked in this GitHub snapshot.

## `derived/`

This paper snapshot includes the exact 27 NPY inputs used by the training configurations. The naming convention is:

```text
<target>_<representation>.npy
```

Examples:

```text
A_conditions_composite.npy
Mw_conditions_3d.npy
PDI_morgan_only.npy
```

The feature dimension is intentionally not embedded in the filename. All 27 files contain 694 records in the same record order.

To reconstruct and verify them, run:

```bash
python ml/scripts/build_base_npy.py --verify-against data/derived
python ml/scripts/add_feature_representations.py --verify-against data/derived
```

The second script writes to `data/derived_rebuilt/` by default to protect the original snapshots. All 27 rebuilt arrays from the supplied archive are also retained and tracked in this GitHub snapshot.

## `split/`

`train_indices.csv` and `test_indices.csv` are the canonical seed-48 record indices shared by the reported runs:

- train: 555 records;
- test: 139 records.
