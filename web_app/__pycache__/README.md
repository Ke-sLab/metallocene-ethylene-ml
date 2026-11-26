# Metallocene ethylene prediction web application

This is a runnable public-example edition of the authors' existing platform. The original three-module interface and trained prediction pipelines are retained. The package includes **68 real structures covering all 27 scaffold IDs and Ti, Zr, Hf and Cr**, their six precomputed composite descriptors, and the three original deployment models. It does **not** include the complete virtual library.

The manuscript distinguishes 111,188 enumerated candidates, 70 literature overlaps, and 111,118 non-overlapping virtual structures. These are research-library counts, not the number bundled here. The interface reports its actual available count. An unavailable ID cannot be displayed or downloaded from this example edition.

## Start with one script

Use the existing verified `web_new` environment:

```powershell
conda activate web_new
cd metallocene-ethylene-ml
python web_app/start_platform.py
```

The script verifies models, feature order and real example files, creates local indexes, starts Waitress plus one screening worker, waits for readiness, and opens **http://127.0.0.1:5000**. It works independently of the terminal's working directory. Press Ctrl+C in that terminal to stop both services; keep the terminal open while using the platform.

No separate indexing command, worker terminal or Internet connection for 3Dmol is required. Dependencies must already be installed. A fresh environment can be prepared once:

```powershell
conda create -n metallocene-web python=3.10 -y
conda activate metallocene-web
python -m pip install -r web_app/requirements.txt
python web_app/start_platform.py
```

`requirements.txt` pins the versions actually verified with the supplied serialized models. These deployment versions are separate from the historical model-training environment; the saved model files have not been retrained or rewritten.

Optional launch arguments:

```powershell
python web_app/start_platform.py --no-browser
python web_app/start_platform.py --check-only
# Select a different port if 5000 is occupied:
$env:WEB_PORT='5001'
python web_app/start_platform.py
```

## Try the three modules

Example identity: **S01-Hf-H-H-H-H-Me**.

1. **Single Catalyst Prediction:** enter the ID, load its 3D structure, supply reaction/chemical inputs and predict all three targets. The coordinate download contains the same XYZ text, with browser-normalized line endings.
2. **Condition-Space Screening:** select one exact catalyst, set fixed or ranged condition inputs and target preferences, submit the asynchronous job, and download its complete CSV. This is condition-space exploration for one catalyst, not cross-catalyst ranking of the unpublished library.
3. **External Structure Prediction:** upload an XYZ, select targets, and supply reaction variables and the corresponding composite descriptors. XYZ visualization and metal identification are online; geometry optimization and composite-descriptor calculation remain offline as described in the paper.

`data/examples/composite_descriptors.csv` lists all 68 available IDs and their six real descriptors. `data/examples/browser_checks.json` contains the exact example inputs used during browser verification. For the example above these were MAO, Custom solvent, Temperature=120 °C, Pressure=6.44 atm, SolventVolume=222.8 mL, CatalystAmount=0.00012 mmol, CoCatalystAmount=3.447 mmol, SolventMolarMass=92.14 g/mol, and SolventDensity=0.77019 g/mL. These are an interface test case, not recommended experimental conditions or a measured performance claim for that virtual structure.

Named solvents retain the original curated molar masses. Blank reference densities are not invented; provide a density appropriate to the experimental conditions. The original categorical encoding, units, 18-input feature order and exp back-transformation are unchanged.

## Scientific verification

- The source XYZs were copied byte-for-byte; no geometry generation or optimization was performed for this release.
- All 68 examples' six descriptors were recomputed with **Morfeus 0.7.2** and matched the source values (maximum absolute difference below 6×10⁻¹⁴). Checksums and verification details are in `data/examples/manifest.json` and `validation.json`.
- The deployment models were tested against the original seed-48 heldout 139 records. R² values are **0.9502238225** for activity (CatBoost), **0.8919034972** for molecular weight (GBR), and **0.8218701122** for dispersity (CatBoost), matching the manuscript's rounded values. No model was refitted.
- The supplied model manifest had stale file checksums. Only the manifest was refreshed after verifying the actual 18-column orders, checksums, target algorithms and heldout predictions; the model binaries remain identical to the source `web/model_files`.
- Training-range hints use the original 555-record, training-only reference. They are marginal input-range checks, not calibrated uncertainty intervals or evidence of reliable structural extrapolation. Cr examples remain virtual model queries, not new experimentally validated catalyst results.

## Optional private/local complete library

Stop the running platform first, then provide **both** paths in the same terminal:

```powershell
$env:WEB_COMPOSITE_PATH='D:\your_private_library\composite_descriptors.xlsx'
$env:WEB_XYZ_DIR='D:\your_private_library\XYZ_all'
python web_app/start_platform.py
```

The table requires Structure plus the six exact descriptor headers shown in the bundled CSV. Every descriptor ID needs one unambiguous matching XYZ (`<ID>.xyz` or `<ID>_opt.xyz`). Additional XYZ files are reported but not used. A paired custom library has its own metadata-cache namespace. The interface displays its actual local row count and uses the same models and interaction layout. No private data are copied into this public folder.

Return to public examples:

```powershell
Remove-Item Env:WEB_COMPOSITE_PATH,Env:WEB_XYZ_DIR -ErrorAction SilentlyContinue
python web_app/start_platform.py
```

## Optional descriptor reproduction and tests

The normal interface does not require Morfeus. To independently reproduce example descriptors:

```powershell
python -m pip install -r web_app/requirements-reviewer.txt
python web_app/scripts/virtual_six_descriptors_reviewer.py --all --root web_app/data/virtual_library/XYZ_all --out example_descriptors_recomputed.xlsx
```

Unit/API tests:

```powershell
python -m pip install -r web_app/requirements-dev.txt
cd web_app
python -m pytest -q
```

Existing UI tests and additional real-asset tests cover model inputs, chemical categories, geometry access, queue ownership, download authorization and the public-library scope. Browser acceptance also exercised all three real modules with outbound requests blocked; the renderer is locally vendored with its original license in `catalyst_platform/static/vendor/`.

## Distribution contents

Included: application code and original UI assets, three deployment models, actual feature-order CSVs, training-only reference, solvent registry, 68 matched geometries/descriptors and validation records.

Excluded: full virtual descriptor database/XYZ archive, environments, runtime SQLite queues, caches, logs, generated prediction downloads and real `.env` files. `.gitignore` allowlists only the 68 bundled XYZ files. Runtime artifacts are created automatically and remain local. No GitHub push or hosted deployment is performed by the launcher.

The only visual-content additions are the actual example-library status note and local renderer loading. A narrowly scoped CSS correction keeps wide condition-result tables scrolling inside their original card rather than expanding the whole page; module structure, inputs, buttons, colors and prediction functionality are preserved.

The pre-existing Docker/Caddy templates are retained for separate server deployment and use Python 3.10. Local acceptance covers the single-script launcher, not Docker, TLS, or an Internet-hosted service. No server deployment was performed.
