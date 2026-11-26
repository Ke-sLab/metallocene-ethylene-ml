#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reproduce the six SI composite descriptors from UMA-optimized virtual XYZ files.

This is a standalone reviewer-facing script, not a Web application endpoint.
It reads XYZ geometries without changing them and writes ONE Excel workbook.
The main worksheet has exactly seven columns (Structure plus six descriptors).
An 'Errors' worksheet is added only if one or more inputs cannot be calculated.

Run from any directory:
    python web_app/scripts/virtual_six_descriptors_reviewer.py
    python web_app/scripts/virtual_six_descriptors_reviewer.py --all
    python web_app/scripts/virtual_six_descriptors_reviewer.py --one S01-Zr-H-H-H-H-H
    python web_app/scripts/virtual_six_descriptors_reviewer.py --one /path/to/S01-Zr-H-H-H-H-H.xyz
    python web_app/scripts/virtual_six_descriptors_reviewer.py --all --root /path/to/XYZ_all \
        --out /path/to/composite.xlsx --workers 6

If --all / --one is omitted, a two-option interactive menu is displayed.
Default XYZ location: web_app/data/virtual_library/XYZ_all/ (may initially be empty).
Default output: web_app/data/descriptors/virtual_library_six_descriptors_recomputed.xlsx.

Required packages: numpy, openpyxl, morfeus-ml (the import name is 'morfeus').
Morfeus settings are reproduced from virtual_six_descriptors(3).py:
  Sterimol: complete geometry; dummy = metal atom 1; attached = Cp ring C atoms.
  Buried volume: center = atom 1, radius = 3.5 A, Bondi radii scaled by 1.17,
      hydrogens included, density = 0.001, no ligand atoms explicitly excluded.
  SASA: complete geometry, probe radius = 1.4 A, density = 0.01.

All atom indices below are 1-based and depend on the original UMA XYZ convention.
Only S01--S27 virtual scaffolds with their prescribed filename tokens are accepted.
The repeated physical site multiplicities reflect the supplied SI Table S3.
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import inspect
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Iterable

# Limit BLAS threading in every worker to avoid CPU oversubscription.
for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Font, PatternFill


# ------------------------ Configuration ------------------------
SCRIPT_PATH = Path(__file__).resolve()
WEB_APP = SCRIPT_PATH.parents[1]
DEFAULT_XYZ_DIR = WEB_APP / "data" / "virtual_library" / "XYZ_all"
DEFAULT_OUTPUT = WEB_APP / "data" / "descriptors" / "virtual_library_six_descriptors_recomputed.xlsx"
DEFAULT_WORKERS = min(6, max(1, (os.cpu_count() or 2) - 1))
BATCH_SIZE = 16
MAX_BATCHES_PER_WORKER = 2
PROGRESS_INTERVAL = 500

VBUR_RADIUS = 3.5
VBUR_DENSITY = 0.001
VBUR_RADII_TYPE = "bondi"
VBUR_RADII_SCALE = 1.17
VBUR_INCLUDE_H = True
SASA_PROBE_RADIUS = 1.4
SASA_DENSITY = 0.01

METALS = {"Ti", "Zr", "Hf", "Cr"}
SCAFFOLD_RE = re.compile(r"(?:^|_)S(0[1-9]|1\d|2[0-7])[-_]", flags=re.I)
SITE_COUNTS = {
    1: 5, 2: 5, 3: 5, 4: 4, 5: 4, 6: 6, 7: 10, 8: 10, 9: 10,
    10: 8, 11: 8, 12: 8, 13: 8, 14: 8, 15: 4, 16: 8, 17: 6,
    18: 8, 19: 4, 20: 4, 21: 4, 22: 4, 23: 2, 24: 2, 25: 4,
    26: 4, 27: 2,
}
# In these scaffolds the first group after the metal is an auxiliary variable,
# not a substituent on the Cp / indenyl periphery.
AUXILIARY_R_SCAFFOLDS = {3, 11, 14, 17}
SUBSTITUENT_TOKENS = {
    "H", "Me", "Et", "nBu", "tBu", "Ph", "MeAd", "TMS", "TBSO",
    "C5enyl", "C4enyl", "CMe2-C4enyl", "iPr", "nPr", "CMe2Ph",
}
# Number of actual substituted physical positions represented by one named R.
PHYSICAL_SITE_MULTIPLICITY = {
    5: {4: 3}, 6: {6: 3}, 8: {4: 3, 9: 3}, 9: {4: 3, 9: 3},
    12: {4: 3}, 13: {4: 3, 8: 3}, 14: {4: 3, 8: 3},
    16: {4: 3, 8: 3}, 22: {4: 3}, 25: {4: 3},
}

HEADERS = [
    "Structure",
    "B5 Steric Load",
    "Ligand Length per Atom",
    "Bis-Ligand Steric Width",
    "Normalized Accessible Volume",
    "Substituent Buried Density",
    "Metal-Centered Steric Confinement",
]


def structure_config(filename_stem: str) -> dict:
    """Parse a virtual-library identity while preserving CMe2-C4enyl verbatim.

    The hyphen WITHIN CMe2-C4enyl is protected during tokenization, then
    restored unconditionally when the output Structure identity is assembled.
    It counts as ONE substituent state (or as multiple physical positions only
    where SI Table S3 explicitly repeats the corresponding R position).
    """
    stem = filename_stem
    while re.search(r"(?:_opt|_relax)$", stem, flags=re.I):
        stem = re.sub(r"(?:_opt|_relax)$", "", stem, flags=re.I)
    matches = list(SCAFFOLD_RE.finditer(stem))
    if not matches:
        raise ValueError("Filename must contain a virtual scaffold ID S01--S27")
    match = matches[-1]
    scaffold = int(match.group(1))
    part = stem[match.start():].lstrip("_")

    # Protect exactly one compound substituent name while splitting on '-'.
    protected = re.sub(r"CMe2-C4enyl", "CMe2C4enyl", part, flags=re.I)
    fields = protected.split("-")
    fields = ["CMe2-C4enyl" if field.casefold() == "cme2c4enyl" else field
              for field in fields]
    if len(fields) < 3:
        raise ValueError("Filename is missing a metal or substituent tokens")
    metal = fields[1].title()
    if metal not in METALS:
        raise ValueError(f"Unsupported central metal: {fields[1]}")
    tokens = fields[2:]

    # Convert 8-state legacy S08/S09 filenames into the current 10-state form.
    # Legacy R4 and R8 each represented four linked physical positions.
    legacy = scaffold in (8, 9) and len(tokens) == 8
    if legacy:
        upper, lower = tokens[:4], tokens[4:]
        tokens = upper + [upper[3]] + lower + [lower[3]]

    wanted = SITE_COUNTS[scaffold] + int(scaffold in AUXILIARY_R_SCAFFOLDS)
    if len(tokens) != wanted:
        raise ValueError(f"S{scaffold:02d} expects {wanted} variable tokens, got {len(tokens)}")
    invalid = [token for token in tokens if token not in SUBSTITUENT_TOKENS]
    if invalid:
        raise ValueError(f"Unknown substituent token(s): {invalid}")

    # Always reassemble from restored tokens. Do NOT reuse `protected` / `part`.
    # This preserves 'CMe2-C4enyl' even for non-legacy S01--S27 structures.
    canonical_name = "-".join([fields[0], metal] + tokens)
    site_tokens = tokens[1:] if scaffold in AUXILIARY_R_SCAFFOLDS else tokens
    multiplicity = PHYSICAL_SITE_MULTIPLICITY.get(scaffold, {})
    n_sub = sum(multiplicity.get(i, 1) for i, token in enumerate(site_tokens, 1)
                if token != "H")

    if scaffold == 1:
        chlorides, rings = (2, 3, 4), ((5, 6, 7, 8, 9),)
    elif scaffold in {*range(2, 7), *range(21, 28)}:
        chlorides, rings = (2, 3), ((4, 5, 6, 7, 8),)
    else:
        chlorides, rings = (2, 3), ((4, 5, 6, 7, 8), (9, 10, 11, 12, 13))
    return {
        "name": canonical_name,
        "scaffold": scaffold,
        "metal": metal,
        "rings": rings,
        "chlorides": chlorides,
        "site_tokens": tuple(site_tokens),
        "multiplicity": multiplicity,
        "n_sub": n_sub,
        "is_bis": int(len(rings) == 2),
        "is_bridged": int(scaffold in {
            4, 5, 6, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
            21, 22, 23, 24, 25, 26, 27,
        }),
        "legacy_s08_s09": legacy,
    }


def read_xyz(path: Path) -> tuple[list[str], np.ndarray]:
    """Read standard XYZ and ASE extxyz (including custom Properties order)."""
    with path.open("r", encoding="utf-8-sig", errors="replace") as fh:
        try:
            count = int(fh.readline().strip())
        except ValueError as exc:
            raise ValueError("XYZ first line must contain an atom count") from exc
        comment = fh.readline().strip()
        if count <= 0:
            raise ValueError("XYZ atom count must be positive")
        match = re.search(r'(?:^|\s)Properties=("[^"]+"|\S+)', comment)
        species_col, position_col = 0, 1
        if match:
            props = match.group(1).strip('"').split(":")
            if len(props) % 3:
                raise ValueError("Malformed extxyz Properties")
            species_col = position_col = None
            cursor = 0
            for idx in range(0, len(props), 3):
                field, _dtype, n_cols = props[idx:idx + 3]
                width = int(n_cols)
                if field in {"species", "element", "symbol"}:
                    species_col = cursor
                if field == "pos":
                    if width != 3:
                        raise ValueError("extxyz pos must have three coordinates")
                    position_col = cursor
                cursor += width
            if species_col is None or position_col is None:
                raise ValueError("extxyz must define species and pos fields")
        elements = []
        coords = np.empty((count, 3), dtype=np.float64)
        for i in range(count):
            line = fh.readline()
            if not line:
                raise ValueError(f"XYZ has fewer than {count} atom records")
            parts = line.split()
            try:
                element = parts[species_col]
                if not re.fullmatch(r"[A-Za-z]{1,2}", element):
                    raise ValueError("Invalid element token")
                element = element[0].upper() + element[1:].lower()
                xyz = [float(x.replace("D", "E").replace("d", "e"))
                       for x in parts[position_col:position_col + 3]]
                if len(xyz) != 3 or not np.isfinite(xyz).all():
                    raise ValueError("Invalid XYZ coordinates")
            except (IndexError, ValueError) as exc:
                raise ValueError(f"Invalid atom record at XYZ line {i + 3}") from exc
            elements.append(element)
            coords[i] = xyz
        return elements, coords


def validate_geometry(config: dict, elements: list[str]) -> None:
    """Validate the published atom order; never silently reorder atoms."""
    required = {1, *config["chlorides"], *(i for ring in config["rings"] for i in ring)}
    if len(elements) < max(required):
        raise ValueError("XYZ does not have the required indexed atoms")
    if elements[0] != config["metal"]:
        raise ValueError(f"Atom 1 is {elements[0]}, but name specifies {config['metal']}")
    for atom_index in config["chlorides"]:
        if elements[atom_index - 1] != "Cl":
            raise ValueError(f"Atom {atom_index} must be Cl")
    for ring in config["rings"]:
        for atom_index in ring:
            if elements[atom_index - 1] != "C":
                raise ValueError(f"Cp ring atom {atom_index} must be C")
    if sum(element in METALS for element in elements) != 1:
        raise ValueError("Exactly one Ti/Zr/Hf/Cr center is required")

    # Check the known, fully specified S08/S09 elemental composition.
    if config["scaffold"] in (8, 9):
        carbon, hydrogen = 18, 14
        for i, token in enumerate(config["site_tokens"], 1):
            count = config["multiplicity"].get(i, 1)
            if token == "Me":
                carbon, hydrogen = carbon + count, hydrogen + 2 * count
            elif token == "Et":
                carbon, hydrogen = carbon + 2 * count, hydrogen + 4 * count
            elif token != "H":
                raise ValueError("S08/S09 presently allow only H/Me/Et substituents")
        if (elements.count("C"), elements.count("H"), elements.count("Cl")) != (carbon, hydrogen, 2):
            raise ValueError(
                f"S08/S09 geometry/formula mismatch: expected C{carbon}H{hydrogen}Cl2"
            )


@lru_cache(maxsize=1)
def morfeus_classes():
    try:
        from morfeus import BuriedVolume, SASA, Sterimol
    except ImportError as exc:
        raise RuntimeError("Morfeus is missing: install 'morfeus-ml', not the unrelated 'morfeus' package") from exc
    return BuriedVolume, SASA, Sterimol


@lru_cache(maxsize=1)
def buried_volume_hydrogen_keyword() -> str:
    BuriedVolume, _, _ = morfeus_classes()
    parameters = inspect.signature(BuriedVolume).parameters
    # morfeus-ml releases have used both spellings.
    if "include_hs" in parameters:
        return "include_hs"
    if "indclude_hs" in parameters:
        return "indclude_hs"
    raise TypeError("Cannot find Morfeus BuriedVolume hydrogen inclusion parameter")


def compute_one(path_string: str):
    """Return (path, Structure, descriptor values or None, error or None)."""
    path = Path(path_string)
    name = path.stem
    try:
        config = structure_config(name)
        name = config["name"]
        elements, coords = read_xyz(path)
        validate_geometry(config, elements)
        BuriedVolume, SASA, Sterimol = morfeus_classes()

        ring_values = []
        for ring in config["rings"]:
            obj = Sterimol(elements, coords.copy(), dummy_index=1, attached_index=tuple(ring))
            ring_values.append((float(obj.bond_length), float(obj.L_value),
                                float(obj.B_1_value), float(obj.B_5_value)))
        ring_values = np.asarray(ring_values, dtype=np.float64)
        mean_L = float(ring_values[:, 1].mean())
        mean_B1 = float(ring_values[:, 2].mean())
        max_B5 = float(ring_values[:, 3].max())
        mean_MC_distance = float(ring_values[:, 0].mean())

        bv = BuriedVolume(
            elements, coords.copy(), 1,
            radius=VBUR_RADIUS, excluded_atoms=[], radii_type=VBUR_RADII_TYPE,
            radii_scale=VBUR_RADII_SCALE, density=VBUR_DENSITY,
            **{buried_volume_hydrogen_keyword(): VBUR_INCLUDE_H},
        )
        if hasattr(bv, "fraction_buried_volume"):
            percent_vbur = float(bv.fraction_buried_volume) * 100.0
        elif hasattr(bv, "percent_buried_volume"):
            percent_vbur = float(bv.percent_buried_volume)
        else:
            percent_vbur = float(bv.buried_volume) / float(bv.sphere_volume) * 100.0

        sasa = SASA(elements, coords.copy(), probe_radius=SASA_PROBE_RADIUS, density=SASA_DENSITY)
        sasa_volume = float(sasa.volume)
        atom_count = len(elements)
        n_sub = config["n_sub"]
        if not (0 < percent_vbur <= 100 and mean_MC_distance > 0 and atom_count > 0):
            raise ValueError("Invalid denominator, or %VBur outside (0, 100]")

        # Exactly the six composite definitions in the uploaded SI workflow.
        values = [
            max_B5 * n_sub,                  # B5 Steric Load
            mean_L / atom_count,             # Ligand Length per Atom
            config["is_bis"] * mean_B1,     # Bis-Ligand Steric Width
            sasa_volume / atom_count,        # Normalized Accessible Volume
            n_sub / percent_vbur,            # Substituent Buried Density (%VBur, not fraction)
            max_B5 / mean_MC_distance,       # Metal-Centered Steric Confinement
        ]
        if not all(math.isfinite(v) for v in values):
            raise ValueError("A composite descriptor is not finite")
        return str(path), name, values, None
    except Exception as exc:
        return str(path), name, None, f"{type(exc).__name__}: {exc}"


def _batch_compute(paths: list[str]):
    return [compute_one(p) for p in paths]


def _batches(paths: list[Path], size: int) -> Iterable[list[str]]:
    for start in range(0, len(paths), size):
        yield [str(p) for p in paths[start:start + size]]


def calculate_ordered(paths: list[Path], workers: int):
    """Bounded parallel calculation in deterministic filename order."""
    if workers <= 1 or len(paths) <= 1:
        for path in paths:
            yield compute_one(str(path))
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        batches = iter(_batches(paths, BATCH_SIZE))
        pending = deque()
        for _ in range(workers * MAX_BATCHES_PER_WORKER):
            batch = next(batches, None)
            if batch is None:
                break
            pending.append(pool.submit(_batch_compute, batch))
        while pending:
            future = pending.popleft()
            yield from future.result()
            batch = next(batches, None)
            if batch is not None:
                pending.append(pool.submit(_batch_compute, batch))


def discover_xyz(root: Path, recursive: bool = False) -> list[Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"XYZ_all directory does not exist: {root}")
    files = root.rglob("*") if recursive else root.iterdir()
    paths = sorted(
        (p for p in files if p.is_file() and p.suffix.casefold() in {".xyz", ".extxyz"}),
        key=lambda p: (p.name.casefold(), str(p).casefold()),
    )
    if not paths:
        raise FileNotFoundError(
            f"No XYZ files found in {root}. Place the virtual-library geometries in XYZ_all."
        )
    # Fail early on duplicate canonical IDs (e.g. _opt and unsuffixed copies).
    seen = {}
    for path in paths:
        try:
            key = structure_config(path.stem)["name"].casefold()
        except ValueError:
            continue  # Individual invalid filenames are reported during calculation.
        if key in seen:
            raise ValueError(f"Duplicate Structure ID from '{seen[key].name}' and '{path.name}'")
        seen[key] = path
    return paths


def locate_one(name_or_path: str, root: Path) -> Path:
    entry = name_or_path.strip().strip('"').strip("'")
    if not entry:
        raise ValueError("Provide an XYZ filename, Structure ID or absolute path")
    provided = Path(entry).expanduser()
    options = [provided]
    if not provided.suffix:
        options += [provided.with_suffix(".xyz"), provided.with_suffix(".extxyz")]
    for candidate in options:
        if candidate.is_file():
            return candidate.resolve()
        in_root = root / candidate
        if in_root.is_file():
            return in_root.resolve()
    # Support unadorned Structure IDs when their geometry has the _opt suffix.
    if provided.parent == Path("."):
        stem = provided.stem if provided.suffix else provided.name
        for suffix in ("_opt.xyz", "_opt.extxyz", "_relax.xyz", "_relax.extxyz"):
            candidate = root / (stem + suffix)
            if candidate.is_file():
                return candidate.resolve()
    raise FileNotFoundError(f"XYZ file not found: '{entry}' (also searched: {root})")


def write_excel(paths: list[Path], output: Path, workers: int) -> tuple[int, int]:
    """Write-only Excel: constant RAM even for >100,000 virtual structures."""
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    workbook = Workbook(write_only=True)
    sheet = workbook.create_sheet("Descriptors")
    sheet.freeze_panes = "B2"
    sheet.column_dimensions["A"].width = 56
    for column in "BCDEFG":
        sheet.column_dimensions[column].width = 34
    hdr = []
    for value in HEADERS:
        cell = WriteOnlyCell(sheet, value=value)
        cell.font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="23456B")
        hdr.append(cell)
    sheet.append(hdr)

    errors = []
    successful = 0
    start = time.monotonic()
    total = len(paths)
    for processed, (source, name, values, failure) in enumerate(calculate_ordered(paths, workers), 1):
        if failure is None:
            sheet.append([name] + values)
            successful += 1
        else:
            errors.append((name, source, failure))
            if len(errors) <= 10:
                print(f"[ERROR] {name}: {failure}", flush=True)
        if processed % PROGRESS_INTERVAL == 0 or processed == total:
            duration = time.monotonic() - start
            print(f"Processed {processed:,}/{total:,} | successful {successful:,} "
                  f"| failed {len(errors):,} | {processed / max(duration, 1e-9):.1f} files/s",
                  flush=True)

    # No extra output files. An error sheet is included only if necessary.
    if errors:
        err_sheet = workbook.create_sheet("Errors")
        err_sheet.append(["Structure", "XYZ file", "Error"])
        for row in errors:
            err_sheet.append(row)
    workbook.save(output)
    print(f"Excel saved: {output}", flush=True)
    print(f"Completed: {successful:,} successful, {len(errors):,} failed", flush=True)
    return successful, len(errors)


def interactive_menu() -> str:
    print("\n" + "=" * 64)
    print("VIRTUAL LIBRARY | SIX COMPOSITE DESCRIPTORS")
    print("UMA-optimized XYZ -> Excel (Structure + six descriptors)")
    print("=" * 64)
    print("1. Calculate all XYZ files in XYZ_all")
    print("2. Calculate one specified XYZ file")
    print("0. Exit")
    choice = input("Choose [1/2/0]: ").strip()
    if choice not in {"0", "1", "2"}:
        raise ValueError("Choose 1, 2 or 0")
    return choice


def main() -> int:
    parser = argparse.ArgumentParser(description="Calculate six SI composite descriptors from UMA XYZ")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--all", action="store_true", help="Calculate every XYZ file in XYZ_all")
    mode.add_argument("--one", metavar="ID_OR_XYZ", help="Calculate one specified XYZ file")
    parser.add_argument("--root", type=Path, default=DEFAULT_XYZ_DIR,
                        help="Virtual-library XYZ directory (default: web_app/data/virtual_library/XYZ_all)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT, help="Destination Excel path")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                        help="Worker processes for --all (default: up to 6)")
    parser.add_argument("--recursive", action="store_true", help="Also search XYZ subdirectories")
    args = parser.parse_args()
    try:
        root = args.root.expanduser().resolve()
        output = args.out.expanduser().resolve()
        if not (args.all or args.one):
            choice = interactive_menu()
            if choice == "0":
                return 0
            if choice == "2":
                args.one = input("Enter an XYZ filename, Structure ID or full path: ").strip()
            else:
                args.all = True
            specified = input(f"Output Excel [{output}]: ").strip().strip('"')
            if specified:
                output = Path(specified).expanduser().resolve()
        if args.one:
            paths = [locate_one(args.one, root)]
            workers = 1
        else:
            paths = discover_xyz(root, args.recursive)
            workers = max(1, args.workers)
        if output.suffix.casefold() != ".xlsx":
            raise ValueError("Output must have the .xlsx extension")
        if output in (p.resolve() for p in paths):
            raise ValueError("Output path cannot be an input geometry")
        # Detect a missing dependency before starting the full 100k-file run.
        morfeus_classes()
        print(f"XYZ input: {root}")
        print(f"Structure count: {len(paths):,}")
        print(f"Workers: {workers}")
        successful, failed = write_excel(paths, output, workers)
        return 0 if successful > 0 and failed == 0 else 1
    except (OSError, ValueError, RuntimeError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted by user", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
