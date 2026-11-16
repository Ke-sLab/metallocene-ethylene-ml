# Reproducibility environment

The reported seed-48 calculations were performed with Python 3.10.17. The direct
ML dependencies and their recorded versions are pinned in `ml-environment.yml`.
No root `requirements-ml.txt` is present. Use the supplied Conda specification,
including the RDKit 2023.03.1 build from conda-forge, for reproducibility.

Recommended setup:

```bash
conda env create -f environment/ml-environment.yml
conda activate metallocene-ethylene-ml
```

For archival purposes, authors may additionally export the complete original environment:

```bash
conda env export --no-builds > environment/conda-environment-full.yml
```

Before committing that full export, remove any local `prefix:` line and review it for
machine-specific paths or unrelated packages.
