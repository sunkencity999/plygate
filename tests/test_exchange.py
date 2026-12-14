"""Layup exchange: Nastran PCOMP/PCOMPG/MAT8 and ply tables, in and out."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from plygate.cli import main
from plygate.common import ConfigError
from plygate.laminate import clt, exchange as ex, screen

DATA = Path(__file__).parent / "data" / "nastran"
CONFIGS = Path(__file__).parent.parent / "configs" / "screen"


def write(tmp_path, text, name="deck.bdf"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


# ---- numbers ----------------------------------------------------------------------------
@pytest.mark.parametrize("text,value", [
    ("1.25-4", 1.25e-4), ("7.632+10", 7.632e10), ("1.+23", 1e23), (".33", 0.33),
    ("6.-7", 6e-7), ("1.E+7", 1e7), ("1.0D+7", 1e7), ("-.02", -0.02), ("+90.", 90.0),
    ("150.+3", 150e3), ("11.4-6", 11.4e-6), ("  45.  ", 45.0), ("1.5e3", 1500.0), ("7", 7.0)])
def test_nastran_reals(text, value):
    assert ex.parse_real(text) == pytest.approx(value, rel=1e-12)


def test_blank_and_bad_fields():
    assert ex.parse_real("") is None and ex.parse_real("    ") is None
    assert ex.parse_real(None) is None and ex.parse_int("  ") is None
    with pytest.raises(ConfigError, match="'YES' is not a number"):
        ex.parse_real("YES", "card")
    with pytest.raises(ConfigError, match="not an integer"):
        ex.parse_int("1.5")


@pytest.mark.parametrize("x", [0.1829, 158.5e9, 158500.0, -45.0, 1.58e-9, 0.316, 2501.0,
                               1.0 / 3.0, -1.23456789e-7, 6894.757, 90.0, 0.0, 1e23])
@pytest.mark.parametrize("width", [8, 16])
def test_written_reals_fit_and_read_back(x, width):
    text = ex.format_real(x, width)
    assert len(text) <= width and ("." in text)
    assert ex.parse_real(text) == pytest.approx(x, rel=5e-4 if width == 8 else 1e-9, abs=0)


# ---- decks written by real pre-processors -------------------------------------------------
def test_femap_deck_small_field():
    deck = ex.read_deck(DATA / "flat_plate_composite_props.bdf", elements=True)
    assert sorted(deck.laminates) == [2, 4] and list(deck.materials) == [1]
    lam = deck.laminates[2]
    assert [p.theta for p in lam.plies] == [0, 45, -45, 90, -45, 45, 0]
    assert all(p.mid == 1 and p.thickness == pytest.approx(1.25e-4) for p in lam.plies)
    assert len(deck.laminates[4].plies) == 12
    mat = deck.materials[1]
    assert (mat.e1, mat.e2, mat.nu12, mat.g12, mat.rho) == (1.425e11, 8.7e9, 0.28, 5.1e9, 1300.0)
    assert mat.strengths is None
    # the lines before BEGIN BULK hold commas and are not bulk data
    assert [e[0] for e in deck.elements] == [2, 3, 4, 5]
    assert deck.elements[0] == (2, 2, (27, 28, 26, 25))
    assert ex.guess_units(deck.materials.values()) == "si"


def test_nx_deck_with_fields_run_together():
    deck = ex.read_deck(DATA / "nx_pcompg_fused_fields.bdf")
    lam = deck.laminates[2]
    assert lam.card == "PCOMPG" and lam.ft == "TSAI"
    assert [p.ply_id for p in lam.plies] == list(range(1, 11))
    assert [p.theta for p in lam.plies] == [0, 90, 0, 90, 0, 0, 90, 0, 90, 0]
    assert all(p.mid == 6 and p.thickness == pytest.approx(0.19558) for p in lam.plies)
    mat = deck.materials[6]
    assert (mat.e1, mat.e2, mat.nu12, mat.g12) == (6.7141e7, 6.6727e7, 0.053, 5.0676e6)
    assert mat.rho == pytest.approx(1.544e-6)
    assert mat.strengths == (7.5017e5, 6.2781e5, 7.2943e5, 5.8428e5, 88680.21)


def test_named_continuations_and_signed_angle():
    deck = ex.read_deck(DATA / "msc_named_continuations.bdf")
    lam = deck.laminates[101]
    assert [(p.thickness, p.theta) for p in lam.plies] == [(1.0, 0.0), (10.0, 90.0), (1.0, 0.0)]
    mat = deck.materials[1]
    assert mat.e1 == 7.8e6 and mat.a2 == pytest.approx(11.4e-6)
    assert mat.strengths == (150e3, 150e3, 4e3, 20e3, 6e3)


def test_pcomp_and_pcompg_give_the_same_stack():
    deck = ex.read_deck(DATA / "pcomp_and_pcompg.bdf")
    a, b = deck.laminates[4], deck.laminates[5]
    assert [(p.mid, p.thickness, p.theta) for p in a.plies] == \
           [(p.mid, p.thickness, p.theta) for p in b.plies] == \
           [(4, 0.033, 25.0), (4, 0.033, 10.0), (4, 0.034, 15.0)]
    assert [p.ply_id for p in b.plies] == [11, 12, 13]
    # Xc and Yc given; MAT2 in the same file is ignored
    assert deck.materials[4].strengths == (1500.0, 1000.0, 60.0, 170.0, 100.0)


def test_sandwich_deck_imports_the_bottom_face(tmp_path, capsys):
    results = ex.run_import(DATA / "patran_sandwich_pcomp.bdf", out=tmp_path, units="si")
    (entry,) = results
    assert entry["plies"] == 6 and entry["layup"] == "[0/45/0]s"
    assert entry["thickness_mm"] == pytest.approx(6 * 0.31)
    assert any("sandwich core" in n and "36.28 mm" in n for n in entry["notes"])
    text = entry["path"].read_text()
    assert "# sandwich:" in text and "gl_mpa: 482.6" in text and "ec_mpa: ?" in text
    spec = screen.load_spec(entry["path"])
    mat = spec.ply_defs[0][1]
    assert mat.e1 == pytest.approx(76.32e9) and mat.xc == pytest.approx(167e6)
    assert mat.alpha1 == pytest.approx(6e-7) and mat.density == pytest.approx(1608.0)
    deck = ex.read_deck(DATA / "patran_sandwich_pcomp.bdf")
    assert any("Z0" in n for n in deck.laminates[2].notes) is False     # Z0 = -t/2


# ---- field forms ---------------------------------------------------------------------------
SMALL = """\
PCOMP   7
        3       .2      45.     YES     3       .2      -45.    YES
        3       .2      0.      YES
MAT8    3       150000. 9000.   .3      5000.                   1.6-9
                                2000.   1200.   50.     200.    80.
"""
LARGE = """\
PCOMP*  7
*
*       3               .2              45.             YES
*       3               .2              -45.            YES
*       3               .2              0.              YES
MAT8*   3               150000.         9000.           .3
*       5000.                                           1.6-9
*                                                       2000.
*       1200.           50.             200.            80.
"""
FREE = """\
PCOMP,7
,3,.2,45.,YES,3,.2,-45.,YES
,3,.2,0.,YES
MAT8,3,150000.,9000.,.3,5000.,,,1.6-9,+M
+M,,,,2000.,1200.,50.,200.,80.
"""
TABS = SMALL.replace("PCOMP   7", "PCOMP\t7").replace("MAT8    3       150000.",
                                                        "MAT8\t3\t150000.")


@pytest.mark.parametrize("text", [SMALL, LARGE, FREE, TABS],
                         ids=["small", "large", "free", "tabs"])
def test_every_field_form_reads_the_same(tmp_path, text):
    deck = ex.read_deck(write(tmp_path, text))
    lam, mat = deck.laminates[7], deck.materials[3]
    assert [(p.mid, p.thickness, p.theta) for p in lam.plies] == [
        (3, 0.2, 45.0), (3, 0.2, -45.0), (3, 0.2, 0.0)]
    assert (mat.e1, mat.e2, mat.nu12, mat.g12, mat.rho) == (150000.0, 9000.0, 0.3, 5000.0, 1.6e-9)
    assert mat.strengths == (2000.0, 1200.0, 50.0, 200.0, 80.0)


def test_blank_ply_fields_repeat_the_ply_before(tmp_path):
    deck = ex.read_deck(write(tmp_path, """\
PCOMP   1
        5       .15     0.                              45.
                        90.                     .3
"""))
    assert [(p.mid, p.thickness, p.theta) for p in deck.laminates[1].plies] == [
        (5, 0.15, 0.0), (5, 0.15, 45.0), (5, 0.15, 90.0), (5, 0.3, 0.0)]


def card(*rows):
    """Small-field lines from rows of fields."""
    return "".join("".join(f"{f:<8}" for f in row).rstrip() + "\n" for row in rows)


def test_symmetric_option(tmp_path):
    head = ("PCOMP", 1, "", "", "", "", "", "", "SYM")
    even = ex.read_deck(write(tmp_path, card(
        head, ("", 5, ".15", "45.", "", 5, ".15", "0."))))
    assert [p.theta for p in even.laminates[1].plies] == [45, 0, 0, 45]
    odd = ex.read_deck(write(tmp_path, card(
        head, ("", 5, ".15", "45.", "", 5, ".15", "0."), ("", 5, ".075", "90."))))
    lam = odd.laminates[1]
    assert [(p.theta, p.thickness) for p in lam.plies] == [
        (45, 0.15), (0, 0.15), (90, 0.15), (0, 0.15), (45, 0.15)]
    assert any("odd number of plies" in n for n in lam.notes)
    smear = ex.read_deck(write(tmp_path, card(
        head[:8] + ("SMEAR",), ("", 5, ".15", "45.", "", 5, ".15", "0."))))
    assert any("ignores the stacking order" in n for n in smear.laminates[1].notes)


def test_offset_reference_plane_is_noted(tmp_path):
    deck = ex.read_deck(write(tmp_path, card(
        ("PCOMP", 1, "0."), ("", 5, ".15", "45.", "", 5, ".15", "0."))))
    assert any("Z0 = 0" in n and "offset" in n for n in deck.laminates[1].notes)
    centred = ex.read_deck(write(tmp_path, card(
        ("PCOMP", 1, "-.15"), ("", 5, ".15", "45.", "", 5, ".15", "0."))))
    assert not centred.laminates[1].notes


def test_include_files_and_comments(tmp_path):
    (tmp_path / "props").mkdir()
    write(tmp_path / "props", SMALL, "laminates.bdf")
    main_deck = write(tmp_path, """\
SOL 101
CEND
SUBCASE 1
  LOAD = 1, 2
BEGIN BULK
$ properties live in another file
INCLUDE 'props/laminates.bdf'
INCLUDE 'missing.bdf'
CQUAD4  10      7       1       2       3       4       $ trailing comment
CTRIA3  11      7       1       2       3
ENDDATA
PCOMP   99
        3       .2      0.
""")
    deck = ex.read_deck(main_deck, elements=True)
    assert list(deck.laminates) == [7]                    # nothing after ENDDATA
    assert deck.elements == [(10, 7, (1, 2, 3, 4)), (11, 7, (1, 2, 3))]
    assert any("missing.bdf" in n and "not found" in n for n in deck.notes)


def test_deck_errors(tmp_path):
    with pytest.raises(ConfigError, match="property 7 is defined twice"):
        ex.read_deck(write(tmp_path, SMALL + SMALL.split("MAT8")[0]))
    with pytest.raises(ConfigError, match="the first ply needs a material"):
        ex.read_deck(write(tmp_path, "PCOMP   1\n                .2      0.\n"))
    with pytest.raises(ConfigError, match="'ABC' is not a number"):
        ex.read_deck(write(tmp_path, "PCOMP   1\n        3       ABC     0.\n"))
    with pytest.raises(ConfigError, match="not positive"):
        ex.read_deck(write(tmp_path, "PCOMP   1\n        3       -.2     0.\n"))
    with pytest.raises(ConfigError, match="cannot read"):
        ex.read_deck(tmp_path / "nope.bdf")


# ---- import -------------------------------------------------------------------------------------
def test_import_writes_configs_that_screen(tmp_path, capsys):
    assert main(["import-layup", str(DATA / "flat_plate_composite_props.bdf"),
                 "--units", "si", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "PCOMP 2: 7 plies, 0.875 mm  [0/45/-45/90b]s" in out
    cfg = yaml.safe_load((tmp_path / "pcomp-2.yaml").read_text())
    assert cfg["layup"] == "[0/45/-45/90b]s" and cfg["ply_thickness_mm"] == 0.125
    assert cfg["material"]["e1_gpa"] == 142.5 and "xt_mpa" not in cfg["material"]
    assert "add the strengths to the material" in out
    # no strengths on the card: rules and stiffness screen as they are...
    report = screen.evaluate(screen.ScreenSpec(cfg))
    assert report["laminate"]["ply_count"] == 7
    # ...and load cases are refused until the material has strengths
    with pytest.raises(ConfigError, match="strengths .* are missing for MAT8-1"):
        screen.ScreenSpec({**cfg, "loads": [{"name": "lc", "nx": -10}]})
    cfg["material"].update(xt_mpa=2000, xc_mpa=1200, yt_mpa=50, yc_mpa=200, s12_mpa=80)
    report = screen.evaluate(screen.ScreenSpec({**cfg, "loads": [{"name": "lc", "nx": -10}]}))
    assert report["checks"]["strength"]["status"] == "pass"


def test_import_needs_units_and_catches_the_wrong_ones(tmp_path, capsys):
    deck = str(DATA / "flat_plate_composite_props.bdf")
    assert main(["import-layup", deck, "--out", str(tmp_path)]) == 5
    err = capsys.readouterr().err
    assert "--units" in err and "look like 'si'" in err and "Nothing was written" in err
    assert main(["import-layup", deck, "--units", "mm", "--out", str(tmp_path)]) == 5
    assert "try --units si" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())
    # listing needs no units
    assert main(["import-layup", deck, "--list"]) == 0
    assert "PCOMP 4: 12 plies" in capsys.readouterr().out
    assert main(["import-layup", deck, "--units", "si", "--pid", "9"]) == 5
    assert "Properties in the file: 2, 4" in capsys.readouterr().err


def test_import_inch_deck_and_material_override(tmp_path):
    results = ex.run_import(DATA / "pcomp_and_pcompg.bdf", out=tmp_path, units="in",
                            quiet=True)
    assert [r["pid"] for r in results] == [4, 5] and results[1]["same_as"] == 4
    spec = screen.load_spec(results[0]["path"])
    assert [round(t * 1e3, 4) for _, _, t in spec.ply_defs] == [0.8382, 0.8382, 0.8636]
    mat = spec.ply_defs[0][1]
    assert mat.e1 == pytest.approx(3e7 * 6894.757) and mat.xt == pytest.approx(1500 * 6894.757)
    assert mat.density == pytest.approx(0.1 * 27679.905, rel=1e-6)
    assert any("lb/in³" in n for n in results[0]["notes"])
    swapped = ex.run_import(DATA / "pcomp_and_pcompg.bdf", out=tmp_path / "b", units="in",
                            pids=[4], material="IM7/8552", name="rib-3", quiet=True)
    spec = screen.load_spec(swapped[0]["path"])
    assert spec.name == "rib-3" and list(spec.materials) == ["IM7/8552"]
    assert len(spec.ply_defs) == 3


def test_import_two_materials_writes_a_library(tmp_path):
    deck = write(tmp_path, SMALL.replace("        3       .2      0.      YES",
                                         "        4       .1      0.      YES")
                 + "MAT1    4       70000.          .33     2.7-9\n")
    (entry,) = ex.run_import(deck, out=tmp_path / "out", units="mm", quiet=True)
    cfg = yaml.safe_load(entry["path"].read_text())
    assert cfg["material_file"] == "pcomp-7-materials.yaml"
    assert [p["material"] for p in cfg["plies"]] == ["MAT8-3", "MAT8-3", "MAT1-4"]
    spec = screen.load_spec(entry["path"])
    iso = spec.ply_defs[2][1]
    assert iso.e1 == iso.e2 == pytest.approx(70e9)
    assert iso.g12 == pytest.approx(70e9 / (2 * 1.33)) and iso.density == pytest.approx(2700.0)


def test_strain_allowables_and_placeholders_are_not_imported(tmp_path):
    deck = write(tmp_path, SMALL.replace("80.\n", "80.\n                        1.0\n"))
    assert ex.read_deck(deck).materials[3].strain_allowables
    (entry,) = ex.run_import(deck, out=tmp_path / "o", units="mm", quiet=True)
    assert any("strains (STRN = 1)" in n for n in entry["notes"])
    assert not screen.load_spec(entry["path"]).ply_defs[0][1].has_strengths
    huge = write(tmp_path, SMALL.replace("2000.   1200.   50.     200.    80.",
                                         "1.+23   1.+23   1.+23   1.+23   1.+23"), "h.bdf")
    (entry,) = ex.run_import(huge, out=tmp_path / "h", units="mm", quiet=True)
    assert any("placeholders" in n for n in entry["notes"])


def test_missing_material_needs_an_override(tmp_path):
    deck = write(tmp_path, SMALL.split("MAT8")[0])
    with pytest.raises(ConfigError, match="material 3 is not defined"):
        ex.run_import(deck, out=tmp_path / "o", units="mm", quiet=True)
    (entry,) = ex.run_import(deck, out=tmp_path / "o", units="mm", material="IM7/8552",
                             quiet=True)
    assert entry["layup"] == "[45/-45/0]T"


# ---- export and round trip --------------------------------------------------------------------------
@pytest.mark.parametrize("units,large", [("mm", False), ("si", False), ("in", False),
                                         ("mm", True), ("in", True)])
def test_export_then_import_is_the_same_laminate(tmp_path, units, large):
    source = CONFIGS / "wing-skin-loads-table.yaml"
    spec = screen.load_spec(source)
    path = ex.run_export(source, out=tmp_path / "skin.bdf", units=units, pid=12, mid=5,
                         large=large, quiet=True)
    text = path.read_text(encoding="ascii")
    assert all(len(line) <= 80 for line in text.splitlines())
    assert text.count("PCOMP") == 1 and text.count("MAT8") == 1
    (entry,) = ex.run_import(path, out=tmp_path / "back", units=units, quiet=True)
    assert entry["pid"] == 12 and entry["materials"] == [5]
    back = screen.load_spec(entry["path"])
    assert [a for a, _, _ in back.ply_defs] == [a for a, _, _ in spec.ply_defs]
    rel = 5e-4 if not large else 1e-8
    for (A1, B1, D1), (A2, B2, D2) in [(clt.abd(spec.plies), clt.abd(back.plies))]:
        assert np.allclose(A1, A2, rtol=rel, atol=1e-6 * abs(A1).max())
        assert np.allclose(D1, D2, rtol=3 * rel, atol=1e-6 * abs(D1).max())
    m1, m2 = spec.ply_defs[0][1], back.ply_defs[0][1]
    for key in ("xt", "xc", "yt", "yc", "s12", "density"):
        assert getattr(m2, key) == pytest.approx(getattr(m1, key), rel=rel)


def test_export_condition_and_refusals(tmp_path):
    source = CONFIGS / "wing-skin-loads-table.yaml"
    etw = ex.run_export(source, out=tmp_path / "etw.bdf", condition="ETW", quiet=True)
    deck = ex.read_deck(etw)
    assert deck.materials[1].e1 == pytest.approx(165500.0) and "[ETW]" in etw.read_text()
    with pytest.raises(ConfigError, match="sandwich config cannot be written"):
        ex.run_export(CONFIGS / "floor-panel-sandwich.yaml", out=tmp_path / "s.bdf", quiet=True)
    skin = ex.run_export(CONFIGS / "stiffened-skin-blade.yaml", out=tmp_path / "st.bdf",
                         quiet=True)
    assert "Skin only" in skin.read_text() and len(ex.read_deck(skin).laminates[1].plies) == 16


def test_export_command_and_ply_table(tmp_path, capsys):
    out = tmp_path / "plies.csv"
    assert main(["export-layup", str(CONFIGS / "skin-panel-pass.yaml"), "--to", "csv",
                 "--out", str(out)]) == 0
    assert "ply table" in capsys.readouterr().out
    lines = out.read_text().splitlines()
    assert lines[0].startswith("#") and lines[1] == "ply,angle_deg,material,thickness_mm"
    spec = screen.load_spec(CONFIGS / "skin-panel-pass.yaml")
    assert len(lines) == 2 + len(spec.ply_defs)
    (entry,) = ex.run_import(out, out=tmp_path / "back", quiet=True)
    back = screen.load_spec(entry["path"])
    assert [(a, m.name, round(t, 9)) for a, m, t in back.ply_defs] == \
           [(a, m.name, round(t, 9)) for a, m, t in spec.ply_defs]


# ---- ply tables ----------------------------------------------------------------------------------------
TABLE = """\
# skin ply table, tool side first
Sequence;Ply Name;Material;Orientation (deg);Cured Thickness;Z1;Z2;Z3;Notes
10;P1;IM7/8552;45;0.0072;X;X;X;
20;P2;IM7/8552;-45;0.0072;X;X;X;
30;P3;IM7/8552;0;0.0072;X;X;;pad-up
40;P4;IM7/8552;90;0.0072;X;;;pad-up
50;P5;IM7/8552;0;0.0072;X;X;;
60;P6;IM7/8552;-45°;0.0072;x;x;x;
70;P7;IM7/8552;45;0.0072;X;X;X;
"""


def test_ply_table_with_zones(tmp_path):
    table = ex.read_ply_table(write(tmp_path, TABLE, "skin.csv"), thickness_units="in")
    assert table.zones == ["Z1", "Z2", "Z3"]
    assert table.columns == {"angle": "Orientation (deg)", "material": "Material",
                             "thickness": "Cured Thickness", "ply": "Ply Name",
                             "sequence": "Sequence"}
    assert [p.angle for p in table.stack("Z1")] == [45, -45, 0, 90, 0, -45, 45]
    assert [p.name for p in table.stack("Z2")] == ["P1", "P2", "P3", "P5", "P6", "P7"]
    assert [p.angle for p in table.stack("Z3")] == [45, -45, -45, 45]
    assert table.plies[0].thickness_mm == pytest.approx(0.18288)
    assert any("'Notes' was not used" in n for n in table.notes)
    with pytest.raises(ConfigError, match="no zone 'Z9'"):
        table.stack("Z9")


def test_ply_table_import_per_zone(tmp_path, capsys):
    path = write(tmp_path, TABLE, "skin.csv")
    assert main(["import-layup", str(path), "--thickness-units", "in",
                 "--out", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "zones: Z1, Z2, Z3" in out and "zone Z3: 4 plies" in out
    names = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert names == ["skin-Z1.yaml", "skin-Z2.yaml", "skin-Z3.yaml"]
    spec = screen.load_spec(tmp_path / "out" / "skin-Z1.yaml")
    assert len(spec.ply_defs) == 7 and spec.ply_defs[0][2] == pytest.approx(0.18288e-3)
    only = ex.run_import(path, out=tmp_path / "one", zones=["Z2"], thickness_units="in",
                         quiet=True)
    assert [r["zone"] for r in only] == ["Z2"] and only[0]["layup"] == "[45/-45/0]s"


def test_ply_table_order_and_columns(tmp_path):
    rows = "step,fibre,stuff\n3,90,a\n1,45,b\n2,0,c\n"
    path = write(tmp_path, rows, "t.csv")
    with pytest.raises(ConfigError, match="no angle column"):
        ex.read_ply_table(path)
    table = ex.read_ply_table(path, columns={"angle": "fibre"})
    assert [p.angle for p in table.plies] == [45, 0, 90]           # by the step column
    assert [p.angle for p in ex.read_ply_table(path, columns={"angle": "fibre"},
                                               reverse=True).plies] == [90, 0, 45]
    with pytest.raises(ConfigError, match="no column named 'nope'"):
        ex.read_ply_table(path, columns={"angle": "nope"})
    with pytest.raises(ConfigError, match="no material column"):
        ex.table_config(table, "t")
    config, _ = ex.table_config(table, "t", material="IM7/8552", ply_thickness_mm=0.2)
    assert config == {"name": "t", "material": "IM7/8552", "ply_thickness_mm": 0.2,
                      "layup": "[45/0/90]T"}
    bad = write(tmp_path, "angle\n45\nforty\n", "bad.csv")
    with pytest.raises(ConfigError, match="row 3: angle 'forty' is not a number"):
        ex.read_ply_table(bad)


def test_ply_table_with_two_materials(tmp_path):
    path = write(tmp_path, "angle,material,thickness\n45,IM7/8552,0.18\n0,T300/5208,0.125\n"
                           "45,IM7/8552,0.18\n", "hybrid.csv")
    (entry,) = ex.run_import(path, out=tmp_path / "o", quiet=True)
    spec = screen.load_spec(entry["path"])
    assert [m.name for _, m, _ in spec.ply_defs] == ["IM7/8552", "T300/5208", "IM7/8552"]
    assert entry["thickness_mm"] == pytest.approx(0.485)
    with pytest.raises(ConfigError, match="not in the material library"):
        ex.run_import(write(tmp_path, "angle,material\n0,Unobtainium\n", "u.csv"),
                      out=tmp_path / "u", quiet=True)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252", "utf-16"])
def test_ply_table_in_the_encodings_excel_writes(tmp_path, encoding):
    """Excel on Windows saves CSV in the ANSI code page, 'CSV UTF-8' with a byte
    order mark and 'Unicode text' as UTF-16: a degree sign differs in each."""
    path = tmp_path / "skin.csv"
    path.write_bytes(TABLE.encode(encoding))
    table = ex.read_ply_table(path, thickness_units="in")
    assert [p.angle for p in table.stack("Z1")] == [45, -45, 0, 90, 0, -45, 45]
    assert table.columns["angle"] == "Orientation (deg)"
