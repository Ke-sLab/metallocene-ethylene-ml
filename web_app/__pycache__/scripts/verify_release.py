"""Read-only public-package check, excluding generated runtime artifacts."""
from pathlib import Path
import hashlib,json
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    manifest=json.loads((ROOT/'data/examples/manifest.json').read_text())
    table=ROOT/'data/descriptors/virtual_library_composite_descriptors.xlsx'
    df=pd.read_excel(table)
    assert len(df)==manifest['sample_count']==68
    assert sha(table)==manifest['descriptor_file_sha256']
    expected={e['filename'] for e in manifest['examples']}
    folder=ROOT/'data/virtual_library/XYZ_all'
    actual={p.name for p in folder.iterdir() if p.suffix.lower() in ('.xyz','.extxyz')}
    assert expected==actual,'Unexpected geometries: do not include the full private archive'
    for item in manifest['examples']: assert sha(folder/item['filename'])==item['sha256']
    models=json.loads((ROOT/'config/model_manifest.json').read_text())
    for spec in models['models'].values(): assert sha(ROOT/spec['model_file'])==spec['sha256']
    vendor=ROOT/'catalyst_platform/static/vendor'
    for name,spec in json.loads((vendor/'manifest.json').read_text()).items(): assert sha(vendor/name)==spec['sha256']
    assert not (ROOT/'.env').exists(),'Do not distribute a real .env file'
    print('Public package verified: 68 real geometries, exact descriptor subset, unchanged verified models and local renderer.')

if __name__=='__main__': main()
