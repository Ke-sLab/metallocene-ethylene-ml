"""Verify real assets and initialize indexes before starting either service."""
import hashlib,json
from pathlib import Path
from config import PROJECT_ROOT,LIBRARY_MODE,EXAMPLE_MANIFEST_PATH,COMPOSITE_EXCEL_PATH,XYZ_FOLDER

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    from catalyst_platform.data import load_descriptor_table
    from catalyst_platform.inference import load_models
    from catalyst_platform.routes import deployment_readiness
    from scripts.scan_xyz_library import main as scan
    for name in ('cache','jobs','results','logs'): (PROJECT_ROOT/'runtime'/name).mkdir(parents=True,exist_ok=True)
    missing=deployment_readiness()
    if missing: raise RuntimeError('; '.join(missing))
    vendor=PROJECT_ROOT/'catalyst_platform/static/vendor'
    assets=json.loads((vendor/'manifest.json').read_text(encoding='utf-8'))
    for name,info in assets.items():
        if sha(vendor/name)!=info['sha256']: raise ValueError(f'Vendored renderer checksum mismatch: {name}')
    data=load_descriptor_table()
    if LIBRARY_MODE=='public_examples':
        manifest=json.loads(EXAMPLE_MANIFEST_PATH.read_text(encoding='utf-8'))
        if sha(COMPOSITE_EXCEL_PATH)!=manifest['descriptor_file_sha256']: raise ValueError('Bundled example descriptor file changed; use paired custom-library paths for another library')
        if set(data.Structure)!=set(item['Structure'] for item in manifest['examples']): raise ValueError('Bundled descriptor identities differ from example manifest')
        for item in manifest['examples']:
            if sha(Path(XYZ_FOLDER)/item['filename'])!=item['sha256']: raise ValueError(f'Example XYZ changed: {item["Structure"]}')
    load_models()  # Original checksums, exact trained feature order and dimensionality.
    scan()        # Regenerate source-specific caches; no stale cache across profiles.
    print(f'READY: {LIBRARY_MODE}, {len(data)} real structures; three verified deployment models.',flush=True)

if __name__=='__main__': main()
