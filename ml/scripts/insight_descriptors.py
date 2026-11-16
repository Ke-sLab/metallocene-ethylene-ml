#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Calculate 26 basic and 6 composite descriptors for 85 curated experimental XYZ structures.

Only two CLI modes are supported: all curated structures or one specified XYZ.
The input XYZ must retain the curated UMA atom order for the named architecture.
No web service, geometry optimization, or virtual-catalyst functionality is included.

From the repository's ml/scripts directory:
    python insight_descriptors.py
    python insight_descriptors.py --all --out descriptors_all.xlsx
    python insight_descriptors.py --one Bis-Bridged-Hf-001
    python insight_descriptors.py --one /path/to/optimized.xyz --structure Bis-Bridged-Hf-001

Single-structure input accepts a curated ID, an XYZ filename, or an absolute/
relative path. For a bare ID/filename, the script automatically looks in
``data/source/experimental_xyz`` relative to the repository root.

Only n_substituents_total is read from experimental_descriptor_registry.json.
Atom counts, elements, coordinates, and all geometric quantities come from the input XYZ.
The structural class and 1-based atom-index convention follow the curated structure ID,
because XYZ files do not contain explicit bond or bridging annotations.
An altered molecular composition is accepted if the required atom indexing remains valid;
if substituents are changed, update the registry count for that structure accordingly.

Dependencies: numpy, openpyxl, morfeus-ml==0.7.2.
"""
from __future__ import annotations
import argparse
import inspect
import json
import math
import re
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTAL_DIR = ROOT / 'data' / 'source' / 'experimental_xyz'
REGISTRY_FILE = Path(__file__).with_name('experimental_descriptor_registry.json')
MAX_XYZ_BYTES = 2 * 1024 * 1024
XYZ_ID = re.compile(r'^(Bis|Mono)-(Bridged|Unbridged)-(Ti|Zr|Hf|Cr)-\d{3}$')

BASE_COLUMNS = [
    'Atom_count', 'C_count', 'H_count', 'Heteroatom_count',
    'ML_dist_mean', 'ML_dist_max', 'ML_dist_min',
    'SASA_total_area', 'SASA_total_volume',
    'L_mean', 'L_max', 'L_min',
    'B1_mean', 'B1_max', 'B1_min',
    'B5_mean', 'B5_max', 'B5_min',
    'MC_dist_mean', 'MC_dist_max', 'MC_dist_min',
    '%VBur', '%Vfree', 'n_substituents_total', 'is_bis', 'is_bridged',
]
COMPOSITE_COLUMNS = [
    'B5 Steric Load', 'Ligand Length per Atom', 'Bis-Ligand Steric Width',
    'Normalized Accessible Volume', 'Substituent Buried Density',
    'Metal-Centered Steric Confinement',
]
RESULT_COLUMNS = ['Structure'] + BASE_COLUMNS + COMPOSITE_COLUMNS

# Same 1-based XYZ atom order as the user's four original experimental scripts.
# Note: OLD repository names Bis/Bridged/Mono/MonoBridged mean DIFFERENT
# architectures. This tool accepts ONLY the updated two-word names.
TYPES = {
    ('Mono', 'Unbridged'): {'metal': 6, 'ring': [(1, 2, 3, 4, 5)], 'ligands': (7, 8, 9)},
    ('Mono', 'Bridged'):   {'metal': 6, 'ring': [(1, 2, 3, 4, 5)], 'ligands': (8, 9)},
    ('Bis', 'Unbridged'):  {'metal': 11, 'ring': [(1, 2, 3, 4, 5), (6, 7, 8, 9, 10)], 'ligands': (12, 13)},
    ('Bis', 'Bridged'):    {'metal': 11, 'ring': [(1, 2, 3, 4, 5), (6, 7, 8, 9, 10)], 'ligands': (12, 13)},
}


def registry() -> dict[str, int]:
    """Load ONLY manually curated substituent counts from the JSON registry.

    Other registry metadata (XYZ hashes, atom counts, and element counts) is
    deliberately ignored. All corresponding descriptors use the input XYZ.
    """
    try:
        entries = json.loads(REGISTRY_FILE.read_text(encoding='utf-8'))['structures']
    except (OSError, KeyError, json.JSONDecodeError) as exc:
        raise RuntimeError(f'Cannot load substituent counts from {REGISTRY_FILE}: {exc}') from exc
    if not isinstance(entries, dict) or not entries:
        raise ValueError('Registry must contain a non-empty "structures" mapping')
    counts = {}
    for sid, value in entries.items():
        if not isinstance(value, dict) or 'n_substituents_total' not in value:
            raise ValueError(f'Missing n_substituents_total for {sid}')
        count = value['n_substituents_total']
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f'Invalid n_substituents_total for {sid}: {count!r}')
        counts[sid] = count
    return counts


def canonical_id(name: str) -> str:
    """Normalize only recognized optimization suffixes; do not guess scaffold identity."""
    stem = Path(name).stem
    stem = re.sub(r'(?:_opt|_relax|_uma)$', '', stem, flags=re.I)
    return stem


def structure_info(name: str, reg: dict, override: str | None = None) -> dict:
    sid = canonical_id(override or name)
    match = XYZ_ID.fullmatch(sid)
    if not match or sid not in reg:
        raise ValueError(f'Unsupported structure ID {sid!r}; requires one of the 85 experimental_xyz IDs')
    prefix, bridge, metal = match.groups()
    # The XYZ format has no bond graph: type/ring indices follow the curated ID.
    cfg = TYPES[(prefix, bridge)]
    return {
        'id': sid, 'metal': metal, 'metal_index': cfg['metal'], 'rings': cfg['ring'],
        'ligands': cfg['ligands'], 'n_sub': reg[sid],
        'is_bis': int(prefix == 'Bis'), 'is_bridged': int(bridge == 'Bridged'),
    }


def resolve_one_xyz(value: str) -> Path:
    """Resolve a local XYZ path or curated ID independently of the working directory.

    Resolution order:
      1) the user-provided path, relative to the current working directory;
      2) a relative path under ml/scripts/;
      3) a relative path under the repository root;
      4) the filename inside data/source/experimental_xyz/.

    A missing .xyz suffix is added automatically. Neither XYZ coordinates nor
    catalyst identity are inferred from a missing or mismatched file.
    """
    value = value.strip().strip('"').strip("'")
    if not value:
        raise ValueError('An XYZ filename or curated experimental ID is required')
    supplied = Path(value).expanduser()
    variants = [supplied]
    if supplied.suffix.lower() != '.xyz':
        variants.append(Path(str(supplied) + '.xyz'))
    candidates = []
    for variant in variants:
        candidates.append(variant)
        if not variant.is_absolute():
            candidates.append(Path(__file__).resolve().parent / variant)
            candidates.append(ROOT / variant)
            candidates.append(EXPERIMENTAL_DIR / variant.name)
    seen = set()
    for path in candidates:
        absolute = path.resolve()
        if absolute in seen:
            continue
        seen.add(absolute)
        if path.is_file() and path.suffix.lower() == '.xyz':
            return absolute
    raise FileNotFoundError(
        f'Cannot find the XYZ file for {value!r}. '
        f'Place it in {EXPERIMENTAL_DIR} or enter its full path. '
        'The .xyz extension is optional.'
    )


def parse_xyz(content: bytes | str) -> Tuple[List[str], np.ndarray]:
    if isinstance(content, bytes):
        if len(content) > MAX_XYZ_BYTES:
            raise ValueError('XYZ exceeds the 2 MB per-file safety limit')
        text = content.decode('utf-8-sig')
    else:
        text = content
    lines = text.splitlines()
    if len(lines) < 3:
        raise ValueError('Incomplete XYZ: expected N, comment, and N coordinates')
    try:
        n = int(lines[0].strip())
    except ValueError as exc:
        raise ValueError('First XYZ line must contain the atom count') from exc
    if not (1 <= n <= 10000):
        raise ValueError('XYZ atom count must be between 1 and 10000')
    if len(lines) < n + 2:
        raise ValueError(f'XYZ declares {n} atoms but provides fewer coordinate lines')
    # Read all atom symbols and positions from this XYZ (not from JSON metadata).
    atoms, xyz = [], np.empty((n, 3), dtype=float)
    for i, line in enumerate(lines[2:n+2]):
        parts = line.split()
        if len(parts) < 4 or not re.fullmatch('[A-Za-z]{1,2}', parts[0]):
            raise ValueError(f'Invalid atom line {i+3}: {line[:90]}')
        el = parts[0].capitalize()
        try:
            pt = [float(s.replace('D', 'E').replace('d', 'e')) for s in parts[1:4]]
        except ValueError as exc:
            raise ValueError(f'Invalid coordinates at XYZ line {i+3}') from exc
        if not all(math.isfinite(x) for x in pt):
            raise ValueError(f'Nonfinite coordinate at XYZ line {i+3}')
        atoms.append(el)
        xyz[i] = pt
    return atoms, xyz


def validate_geometry(atoms: List[str], cfg: dict) -> None:
    n = len(atoms)
    used = [cfg['metal_index'], *cfg['ligands'], *(i for ring in cfg['rings'] for i in ring)]
    if len(set(used)) != len(used) or max(used) > n:
        raise ValueError('XYZ atom order or atom count does not satisfy this architecture')
    if atoms[cfg['metal_index'] - 1] != cfg['metal']:
        raise ValueError(f'Expected {cfg["metal"]} at atom {cfg["metal_index"]}; found {atoms[cfg["metal_index"]-1]}')
    if sum(s in ('Ti', 'Zr', 'Hf', 'Cr') for s in atoms) != 1:
        raise ValueError('Expected exactly one Ti/Zr/Hf/Cr center')
    for ring in cfg['rings']:
        if any(atoms[i-1] != 'C' for i in ring):
            raise ValueError(f'Cp ring atom indices {ring} must all be carbon')
    # Some curated complexes have M-C (alkyl) ligands instead of M-Cl.
    # Therefore, validate element classes and indices, not an assumed halide identity.
    if any(atoms[i-1] == 'H' for i in cfg['ligands']):
        raise ValueError('Hydrogen found at a declared metal auxiliary-ligand index')




def composite_from_base(row: dict) -> dict:
    n, b5, vbur, d = row['Atom_count'], row['B5_max'], row['%VBur'], row['MC_dist_mean']
    if n <= 0 or vbur <= 0 or d <= 0:
        raise ValueError('Invalid composite descriptor denominator (N_atom, %VBur, or mean M-Cp distance)')
    sub = row['n_substituents_total']
    return {
        'B5 Steric Load': b5 * sub,
        'Ligand Length per Atom': row['L_mean'] / n,
        'Bis-Ligand Steric Width': row['is_bis'] * row['B1_mean'],
        'Normalized Accessible Volume': row['SASA_total_volume'] / n,
        'Substituent Buried Density': sub / vbur,  # numerical percent, NOT vbur/100
        'Metal-Centered Steric Confinement': b5 / d,
    }


def calculate(content: bytes | str, name: str, reg: dict | None = None, structure: str | None = None) -> dict:
    """Single-geometry API; explicitly raises if Morfeus is unavailable."""
    reg = reg if reg is not None else registry()
    cfg = structure_info(name, reg, structure)
    elements, coords = parse_xyz(content)
    validate_geometry(elements, cfg)
    try:
        from morfeus import BuriedVolume, SASA, Sterimol
    except ImportError as exc:
        raise RuntimeError('Morfeus unavailable: install morfeus-ml==0.7.2 (not the different morfeus package)') from exc

    a = np.asarray(coords, dtype=float)
    metalpos = a[cfg['metal_index'] - 1]
    distances = np.linalg.norm(a[np.asarray(cfg['ligands'], dtype=int) - 1] - metalpos, axis=1)
    ster = []
    for ring in cfg['rings']:
        obj = Sterimol(list(elements), a.copy(), dummy_index=cfg['metal_index'], attached_index=tuple(ring))
        ster.append([float(obj.bond_length), float(obj.L_value), float(obj.B_1_value), float(obj.B_5_value)])
    ster = np.asarray(ster)
    sasa = SASA(list(elements), a.copy(), probe_radius=1.4, density=0.01)
    percent_kw = {}
    bvparams = inspect.signature(BuriedVolume).parameters
    if 'include_hs' in bvparams:
        percent_kw['include_hs'] = True
    elif 'indclude_hs' in bvparams:  # compatibility with older Morfeus spelling
        percent_kw['indclude_hs'] = True
    else:
        raise RuntimeError('Morfeus BuriedVolume version lacks the required explicit include-hydrogen option')
    bv = BuriedVolume(list(elements), a.copy(), cfg['metal_index'], radius=3.5,
                      excluded_atoms=[], radii_type='bondi', radii_scale=1.17,
                      density=0.001, **percent_kw)
    if hasattr(bv, 'fraction_buried_volume'):
        vbur = 100.0 * float(bv.fraction_buried_volume)
    elif hasattr(bv, 'percent_buried_volume'):
        vbur = float(bv.percent_buried_volume)
    else:
        vbur = float(bv.buried_volume) / float(bv.sphere_volume) * 100.0
    if not (0 < vbur <= 100):
        raise ValueError(f'Invalid numerical %VBur: {vbur}')

    out = {
        'Structure': cfg['id'],
        'Atom_count': len(elements),
        'C_count': elements.count('C'),
        'H_count': elements.count('H'),
        # SI Table S8 excludes the metal center from heteroatoms.
        'Heteroatom_count': sum(x not in ('C', 'H', cfg['metal']) for x in elements),
        'SASA_total_area': float(sasa.area),
        'SASA_total_volume': float(sasa.volume),
        '%VBur': vbur,
        '%Vfree': 100.0 - vbur,
        'n_substituents_total': cfg['n_sub'],
        'is_bis': cfg['is_bis'], 'is_bridged': cfg['is_bridged'],
    }
    for prefix, values in [('ML_dist', distances), ('MC_dist', ster[:,0]),
                           ('L', ster[:,1]), ('B1', ster[:,2]), ('B5', ster[:,3])]:
        out.update({f'{prefix}_mean': float(values.mean()),
                    f'{prefix}_max': float(values.max()),
                    f'{prefix}_min': float(values.min())})
    out.update(composite_from_base(out))
    if any(not math.isfinite(v) for k,v in out.items() if k != 'Structure'):
        raise ValueError('Nonfinite geometry/descriptor result')
    return {col: out[col] for col in RESULT_COLUMNS}




def write_excel(rows: list[dict], errors: list[dict], destination: Path) -> None:
    """Save a single workbook with all 32 descriptors and an errors worksheet."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    ws = wb.active
    ws.title = 'Descriptors'
    ws.append(RESULT_COLUMNS)
    for result in rows:
        ws.append([result[col] for col in RESULT_COLUMNS])
    ws.freeze_panes = 'B2'
    ws.auto_filter.ref = ws.dimensions
    ws.row_dimensions[1].height = 34
    for cell in ws[1]:
        cell.fill = PatternFill('solid', fgColor='17324F')
        cell.font = Font(bold=True, color='FFFFFF')
        cell.alignment = Alignment(wrap_text=True, vertical='center')
    for index, label in enumerate(RESULT_COLUMNS, 1):
        ws.column_dimensions[get_column_letter(index)].width = (
            37 if index == 1 else 31 if len(label) > 25 else max(17, min(28, len(label) + 3))
        )
    for record in ws.iter_rows(min_row=2):
        for cell in record[1:]:
            if isinstance(cell.value, float):
                cell.number_format = '0.0000000000'

    errs = wb.create_sheet('Errors')
    errs.append(['Filename', 'Error'])
    for error in errors:
        errs.append([error['Filename'], error['Error']])
    errs.freeze_panes = 'A2'
    errs.column_dimensions['A'].width = 46
    errs.column_dimensions['B'].width = 110
    for cell in errs[1]:
        cell.fill = PatternFill('solid', fgColor='833A32')
        cell.font = Font(bold=True, color='FFFFFF')

    destination.parent.mkdir(parents=True, exist_ok=True)
    wb.save(destination)


def select_mode() -> list[str] | None:
    """A minimal English-language, two-choice terminal menu."""
    if not sys.stdin.isatty():
        print('Interactive mode needs a terminal. Use --all or --one XYZ_FILE.', file=sys.stderr)
        return None
    print('\n' + '=' * 58)
    print('INSIGHT DESCRIPTORS | Experimental UMA XYZ')
    print('26 basic descriptors + 6 composite descriptors -> Excel')
    print('=' * 58)
    print('1. Calculate all 85 experimental structures')
    print('2. Calculate one specified XYZ structure')
    print('0. Exit')
    while True:
        try:
            selection = input('Choose [1/2/0]: ').strip()
        except (KeyboardInterrupt, EOFError):
            print('\nCancelled.')
            return None
        if selection in ('0', '1', '2'):
            break
        print('Please enter 1, 2, or 0.')
    if selection == '0':
        return None
    if selection == '1':
        args = ['--all']
    else:
        try:
            value = input('Enter an XYZ filename, structure ID, or file path: ').strip().strip('"').strip("'")
        except (KeyboardInterrupt, EOFError):
            print('\nCancelled.')
            return None
        if not value:
            print('No XYZ file specified.')
            return None
        args = ['--one', value]
        if canonical_id(Path(value).name) not in registry():
            try:
                sid = input('Enter the matching experimental structure ID: ').strip()
            except (KeyboardInterrupt, EOFError):
                print('\nCancelled.')
                return None
            if not sid:
                print('A known experimental structure ID is required.')
                return None
            args += ['--structure', sid]
    default = 'insight_descriptors.xlsx'
    try:
        name = input(f'Output Excel path [{default}]: ').strip().strip('"').strip("'")
    except (KeyboardInterrupt, EOFError):
        print('\nCancelled.')
        return None
    return args + ['--out', name or default]


def main(argv=None) -> int:
    if argv is None:
        argv = sys.argv[1:]
        if not argv:
            argv = select_mode()
            if argv is None:
                return 0

    parser = argparse.ArgumentParser(
        description='Compute 26 basic and 6 composite descriptors from XYZ. Only substituent counts come from JSON.'
    )
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--all', action='store_true', help='Calculate all 85 curated XYZ files')
    modes.add_argument('--one', type=Path, metavar='XYZ_FILE', help='Calculate a single XYZ file')
    parser.add_argument('--structure', metavar='EXPERIMENTAL_ID',
                        help='Corresponding curated ID if the single XYZ was renamed')
    parser.add_argument('--out', type=Path, default=Path('insight_descriptors.xlsx'),
                        metavar='FILE.xlsx', help='Excel output path')
    args = parser.parse_args(argv)
    if args.structure and args.all:
        parser.error('--structure is only valid together with --one')
    if args.out.suffix.lower() != '.xlsx':
        parser.error('--out must end with .xlsx')

    try:
        known = registry()
        if args.all:
            if not EXPERIMENTAL_DIR.is_dir():
                raise FileNotFoundError(f'Curated XYZ directory not found: {EXPERIMENTAL_DIR}')
            paths = [EXPERIMENTAL_DIR / (sid + '.xyz') for sid in sorted(known)]
            missing = [p.name for p in paths if not p.is_file()]
            if missing:
                raise FileNotFoundError(
                    f'Missing {len(missing)} of the 85 updated experimental XYZ files in '
                    f'{EXPERIMENTAL_DIR}. Examples: {missing[:5]}'
                )
            ignored = [p for p in EXPERIMENTAL_DIR.glob('*.xyz') if p.name not in {x.name for x in paths}]
            if ignored:
                print(f'Note: ignoring {len(ignored)} unrelated XYZ file(s) in the library directory.')
            jobs = [(p, None) for p in paths]
        else:
            path = resolve_one_xyz(str(args.one))
            print(f'Input XYZ: {path}')
            jobs = [(path, args.structure)]

        # Fail fast if Morfeus is absent, rather than writing an empty workbook.
        try:
            from morfeus import BuriedVolume, SASA, Sterimol
        except ImportError as exc:
            raise RuntimeError(
                'Morfeus is missing. Install with: conda install -c conda-forge morfeus-ml=0.7.2'
            ) from exc

        results, errors = [], []
        for index, (path, override) in enumerate(jobs, 1):
            try:
                result = calculate(path.read_bytes(), path.name, known, override)
                results.append(result)
            except Exception as exc:
                errors.append({'Filename': path.name, 'Error': f'{type(exc).__name__}: {exc}'})
            if args.all and (index % 10 == 0 or index == len(jobs)):
                print(f'Processed {index}/{len(jobs)} structures...')
        write_excel(results, errors, args.out)
        print(f'Completed: {len(results)} successful, {len(errors)} failed.')
        print(f'Excel saved to: {args.out.resolve()}')
        if errors:
            for item in errors[:5]:
                print(f"Failed: {item['Filename']} - {item['Error']}", file=sys.stderr)
            print('See the Errors worksheet for the full failure list.', file=sys.stderr)
        return 0 if not errors else 1
    except (OSError, RuntimeError, ValueError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
