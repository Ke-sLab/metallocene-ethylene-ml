# Intermediate base NPY files

This directory is used for locally generated base records produced by:

```bash
python ml/scripts/build_base_npy.py --verify-against data/derived
```

The generated files are:

```text
A_base.npy
Mw_base.npy
PDI_base.npy
```

Each record contains `name`, `elements`, `coordinates`, `atom_count`, and `y` before feature representations are added.

The three `*_base.npy` files are reproducible intermediates retained and tracked in this GitHub snapshot. They are consumed by `ml/scripts/add_feature_representations.py`.
