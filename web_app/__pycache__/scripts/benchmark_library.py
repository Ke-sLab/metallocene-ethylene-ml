"""Non-predictive real-library speed check; run after scan_xyz_library.py.

Reports cold cache read, dictionary build, repeated exact lookups, and one XYZ read.
Does NOT measure model prediction latency or concurrent-user server throughput.
"""
import argparse
import random
import time
from pathlib import Path
from config import STRUCTURE_COLUMN
from catalyst_platform.data import load_library_cache, find_descriptor_row, read_xyz_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--queries', type=int, default=2000)
    args = parser.parse_args()
    started = time.perf_counter()
    df = load_library_cache()
    loaded = time.perf_counter()
    if df.empty:
        raise SystemExit('Descriptor cache is empty. Run python -m scripts.scan_xyz_library first.')
    first = str(df.iloc[0][STRUCTURE_COLUMN])
    find_descriptor_row(df, first)
    indexed = time.perf_counter()
    names = df[STRUCTURE_COLUMN].astype(str).tolist()
    rng = random.Random(2026)
    sample = rng.choices(names, k=max(1, args.queries))
    for item in sample:
        find_descriptor_row(df, item)
    end = time.perf_counter()
    print(f'Structure records: {len(df):,}')
    print(f'Cold library load: {loaded-started:.3f} s')
    print(f'One-time exact lookup index: {indexed-loaded:.3f} s')
    print(f'{len(sample):,} indexed exact lookups: {end-indexed:.3f} s')
    try:
        xyz = read_xyz_file(first)
        print(f'XYZ match: {xyz[0]}, characters: {len(xyz[1]):,}')
    except FileNotFoundError as exc:
        print(f'XYZ example unavailable: {exc}')
    print('Note: this measures only this machine and these data; full model/parallel tests remain necessary.')


if __name__ == '__main__':
    main()
