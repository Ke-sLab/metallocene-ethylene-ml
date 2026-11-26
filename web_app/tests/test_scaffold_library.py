"""Test actual S01–S27 ID grammar, _opt.xyz geometry and matching semantics."""
from pathlib import Path
import pandas as pd
import pytest
from catalyst_platform import data
from catalyst_platform import structure_naming as naming
from scripts import scan_xyz_library as scanner

S11 = "S11-Ti-Et-H-C4enyl-nBu-Me-Me-CMe2C4enyl-nBu-Me"
S11_B = "S11-Ti-Et-H-C4enyl-nBu-Me-Me-CMe2C4enyl-nBu-H"


def test_s11_auxiliary_is_not_ring_and_scaffold_categories():
    row = data.parse_structure_filters(S11)
    assert row == {"category_code": "S11", "category_label": "Bis-Cp, bridged", "metal": "Ti", "ring": "Bis-Cp"}
    for code, metal, expected_label, ring in [
        ("S01", "Zr", "Mono-Cp, unbridged", "Mono-Cp"),
        ("S04", "Hf", "Mono-Cp, bridged", "Mono-Cp"),
        ("S07", "Ti", "Bis-Cp, unbridged", "Bis-Cp"),
        ("S20", "Zr", "Bis-Cp, bridged", "Bis-Cp"),
        ("S21", "Cr", "Mono-Cp, bridged", "Mono-Cp"),
        ("S27", "Cr", "Mono-Cp, bridged", "Mono-Cp"),
    ]:
        out = naming.parse_structure_filters(f"{code}-{metal}-Me-H")
        assert (out["category_label"], out["ring"]) == (expected_label, ring)
    with pytest.raises(ValueError, match="Expected Cr"):
        naming.parse_structure_filters("S27-Ti-H-Me")
    assert data.parse_structure_filters("bh-Cr-Cp-C1_H")["ring"] == "Cp"


def test_optimized_xyz_file_name_maps_to_exact_structure():
    assert naming.identity_from_xyz_filename(S11 + "_opt.xyz") == S11
    assert naming.identity_from_xyz_filename("S27-Cr-Me-TMS_opt.EXTXYZ") == "S27-Cr-Me-TMS"
    assert naming.identity_from_xyz_filename(S11_B + "_opt.xyz") != S11
    assert naming.identity_from_xyz_filename("S17-Zr-Ph-H-H-CMe2-C4enyl-H-tBu-tBu_opt.xyz") == "S17-Zr-Ph-H-H-CMe2-C4enyl-H-tBu-tBu"
    assert len(naming.index_xyz_files([Path(S11 + "_opt.xyz"), Path(S11_B + "_opt.xyz")])) == 2
    with pytest.raises(ValueError, match="Multiple XYZ files"):
        naming.index_xyz_files([Path(S11 + ".xyz"), Path(S11 + "_opt.xyz")])


def test_runtime_index_and_actual_xyz_read(tmp_path, monkeypatch):
    folder = tmp_path / "XYZ_all"; folder.mkdir()
    path = folder / (S11 + "_opt.xyz")
    path.write_text("1\nenergy=-1.0\nTi 0 0 0\n", encoding="utf-8")
    (folder / (S11_B + "_opt.xyz")).write_text("1\nenergy=-1.0\nTi 0 0 1\n", encoding="utf-8")
    indexed = pd.DataFrame({"Filename": [p.name for p in folder.iterdir()]})
    index = tmp_path / 'xyz_library_parsed.csv'
    indexed.to_csv(index, index=False)
    monkeypatch.setattr(data, "XYZ_FOLDER", str(folder))
    monkeypatch.setattr(data, "XYZ_INDEX_PATH", index)
    monkeypatch.setattr(data, "_xyz_path_lookup", None)
    assert data.build_xyz_lookup()["identities"].keys() == {S11.casefold(), S11_B.casefold()}
    assert data.read_xyz_file(S11)[0] == path.name
    assert data.read_xyz_file(S11_B)[0] != path.name
    assert data.read_xyz_file(S11)[1].startswith("1\n")
    with pytest.raises(FileNotFoundError):
        data.read_xyz_file("S11-Ti-DoesNotExist")
    monkeypatch.setattr(data, "_xyz_path_lookup", None)


def test_scanner_end_to_end_report_and_non_destructive_mismatch(tmp_path, monkeypatch):
    folder = tmp_path / "XYZ_all"; folder.mkdir()
    (folder / (S11 + "_opt.xyz")).write_text("1\nx\nTi 0 0 0\n", encoding="utf-8")
    workbook = tmp_path / "descriptors.csv"
    pd.DataFrame({"Structure": [S11], "B5 Steric Load": [1.0], "Ligand Length per Atom": [2.0],
                  "Bis-Ligand Steric Width": [3.0], "Normalized Accessible Volume": [4.0],
                  "Substituent Buried Density": [5.0], "Metal-Centered Steric Confinement": [6.0]}).to_csv(workbook, index=False)
    cache = tmp_path / "cache"; cache.mkdir()
    monkeypatch.setattr(scanner, "XYZ_FOLDER", str(folder))
    monkeypatch.setattr(scanner, "COMPOSITE_EXCEL_PATH", str(workbook))
    monkeypatch.setattr(scanner, "XYZ_INDEX_PATH", cache / "xyz_library_parsed.csv")
    monkeypatch.setattr(scanner, "XYZ_SUMMARY_PATH", cache / "xyz_library_summary.csv")
    monkeypatch.setattr(scanner, "LIBRARY_CACHE_PATH", cache / "library_cache.csv")
    scanner.main()
    df = pd.read_csv(cache / "library_cache.csv")
    assert len(df) == 1 and df.loc[0, "__XYZAvailable"] and df.loc[0, "__CategoryCode"] == "S11"
    assert df.loc[0, "__Ring"] == "Bis-Cp" and df.loc[0, "__MetalZ"] == 22
    assert pd.read_csv(cache / "xyz_library_parsed.csv").loc[0, "Structure"] == S11
    assert pd.read_csv(cache / "xyz_match_report.csv").empty
    previous = (cache / "library_cache.csv").read_bytes()
    pd.DataFrame({"Structure": [S11_B], "B5 Steric Load": [1.0], "Ligand Length per Atom": [2.0],
                  "Bis-Ligand Steric Width": [3.0], "Normalized Accessible Volume": [4.0],
                  "Substituent Buried Density": [5.0], "Metal-Centered Steric Confinement": [6.0]}).to_csv(workbook, index=False)
    with pytest.raises(ValueError, match="lack an exact geometry"):
        scanner.main()
    assert (cache / "library_cache.csv").read_bytes() == previous
    report = pd.read_csv(cache / "xyz_match_report.csv")
    assert set(report["Issue"]) == {"Workbook_missing_XYZ", "XYZ_not_in_workbook"}
