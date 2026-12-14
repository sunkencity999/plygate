"""The Nastran .f06 shell-force reader, against output a real solver wrote
(see tests/data/nastran/README.md for where the files come from)."""
from pathlib import Path

import pytest

from plygate.cli import main
from plygate.common import ConfigError
from plygate.laminate import loads, nastran, screen

DATA = Path(__file__).parent / "data" / "nastran"
STATIC = DATA / "static_solid_shell_bar_forces.f06"
COMPOSITE = DATA / "flat_plate_composite_forces.f06"


def by_element(records):
    return {r["element"]: r for r in records}


def test_reads_centre_values_of_quads_and_triangles():
    records, info = nastran.read_f06_shell_forces(STATIC)
    assert info == {"file": STATIC.name, "subcases": [1], "elements": 12,
                    "element_types": ["QUAD4", "TRIA3"]}
    e = by_element(records)
    # QUAD4 with corner output: the CEN/4 row, not a corner row
    assert e[6]["type"] == "QUAD4"
    assert [e[6][c] for c in nastran.COMPONENTS] == [
        1.389320E+02, 2.407101E+03, -3.572684E+01, 6.196661E-01, 8.837810E-01,
        1.561909E-01, 3.348139E-03, -1.856686E+00]
    # TRIA3: one row per element
    assert e[8]["type"] == "TRIA3"
    assert [e[8][c] for c in nastran.COMPONENTS] == [
        -2.793063E+01, 2.573163E+03, 2.056135E+01, -4.693140E-01, -1.490456E+00,
        1.193509E-01, 1.379401E-02, 4.420723E+00]
    assert sorted(e) == [6, 7, 8, 9, 10, 11, 16, 17, 18, 19, 20, 21]


def test_tables_that_run_over_pages_and_eight_node_quads():
    records, info = nastran.read_f06_shell_forces(COMPOSITE)
    assert info["element_types"] == ["QUAD4", "QUAD8"]
    # one record per CEN/ row in the file, and no corner row taken for an element
    text = COMPOSITE.read_text(encoding="latin-1")
    assert len(records) == text.count("CEN/") == 30
    e = by_element(records)
    assert e[11]["fx"] == 9.017073E+00          # last row of a page; corners follow overleaf
    assert 14 in e and e[14]["type"] == "QUAD4"  # element 14, not corner grid 14 of element 11
    assert e[1]["type"] == "QUAD8" and e[1]["qx"] == -1.639998E+03


def test_moment_sign_against_the_stress_output_of_the_same_run():
    """Element 6 is a 0.25-thick homogeneous shell.  The file's own stress table
    gives the stress at z = -0.125 and +0.125; it must follow from the forces with
    the moment sign flipped to the laminate-theory convention."""
    records, _ = nastran.read_f06_shell_forces(STATIC)
    rows, _ = nastran.panel_loads(records, {"P": [6]}, reduce="elements")
    r = rows[0]
    t = 0.25
    stress = (DATA / "static_solid_shell_bar_stress_e6.txt").read_text().splitlines()
    bottom = [float(v) for v in stress[4].split()[4:7]]        # CEN/4 at z = -0.125
    top = [float(v) for v in stress[5].split()[1:4]]           # z = +0.125
    assert float(stress[4].split()[3]) == -0.125 and float(stress[5].split()[0]) == 0.125
    for i, (n, m) in enumerate((("nx", "mx"), ("ny", "my"), ("nxy", "mxy"))):
        # laminate theory: sigma(z) = N/t + 12 M z / t^3
        assert r[n] / t + 12 * r[m] * (-t / 2) / t ** 3 == pytest.approx(bottom[i], rel=2e-6)
        assert r[n] / t + 12 * r[m] * (+t / 2) / t ** 3 == pytest.approx(top[i], rel=2e-6)
    assert r["mx"] == -6.196661E-01


def test_panel_reduction():
    records, _ = nastran.read_f06_shell_forces(STATIC)
    panels = {"skin": [6, 7, 16, 17], "rib": [8, 9, 999]}
    rows, missing = nastran.panel_loads(records, panels, reduce="mean")
    assert missing == {"rib": [999]}
    assert [(r["panel"], r["name"]) for r in rows] == [("skin", "subcase 1"),
                                                       ("rib", "subcase 1")]
    e = by_element(records)
    assert rows[0]["nx"] == pytest.approx(sum(e[i]["fx"] for i in (6, 7, 16, 17)) / 4)
    assert rows[0]["notes"] == "mean of 4 element(s)"
    assert rows[1]["ny"] == pytest.approx((e[8]["fy"] + e[9]["fy"]) / 2)
    rows, _ = nastran.panel_loads(records, panels, reduce="both")
    assert [r["name"] for r in rows if r["panel"] == "rib"] == [
        "subcase 1", "subcase 1 element 8", "subcase 1 element 9"]
    with pytest.raises(ConfigError, match="none of the elements"):
        nastran.panel_loads(records, {"x": [5000]})


def test_subcases_and_labels(tmp_path):
    """The sample files hold one subcase, so a second is made here by repeating
    the pages under another subcase header (this part is not solver output)."""
    text = STATIC.read_text(encoding="latin-1")
    second = text.replace("SUBCASE 1 ", "SUBCASE 12").replace(
        "0                                                    ",
        "0     GUST UP                                        ")
    path = tmp_path / "two.f06"
    path.write_text(text + second, encoding="latin-1")
    records, info = nastran.read_f06_shell_forces(path)
    assert info["subcases"] == [1, 12] and len(records) == 24
    rows, _ = nastran.panel_loads(records, {"skin": [6, 7]})
    assert [r["name"] for r in rows] == ["subcase 1", "subcase 12 GUST UP"]
    # the same subcase twice is refused, not silently merged
    path.write_text(text + text, encoding="latin-1")
    with pytest.raises(ConfigError, match="more than one force result"):
        nastran.read_f06_shell_forces(path)


def test_panel_map_formats(tmp_path):
    path = tmp_path / "panels.csv"
    path.write_text("# which elements are which panel\npanel,elements\n"
                    "skin,6 7\nskin,\"16 THRU 17\"\nrib,8-11;18:21\nweb,30,31,32\n")
    assert nastran.read_panel_map(path) == {
        "skin": [6, 7, 16, 17], "rib": [8, 9, 10, 11, 18, 19, 20, 21],
        "web": [30, 31, 32]}
    path.write_text("panel,elements\na,1 2\nb,2 3\n")
    with pytest.raises(ConfigError, match="element 2 is in panels"):
        nastran.read_panel_map(path)
    path.write_text("panel,elements\na,1 two\n")
    with pytest.raises(ConfigError, match="cannot read"):
        nastran.read_panel_map(path)
    path.write_text("zone,ids\na,1\n")
    with pytest.raises(ConfigError, match="needs the columns"):
        nastran.read_panel_map(path)


def test_a_file_without_shell_forces_is_refused(tmp_path):
    path = tmp_path / "none.f06"
    path.write_text("1    JOB\n0   SUBCASE 1\n   D I S P L A C E M E N T   V E C T O R\n")
    with pytest.raises(ConfigError, match="no shell element force tables"):
        nastran.read_f06_shell_forces(path)


def test_command_writes_a_table_the_screen_reads(tmp_path, capsys):
    panels = tmp_path / "panels.csv"
    panels.write_text("panel,elements\nskin,6 7 16 17\nrib,8 THRU 11\n")
    out = tmp_path / "loads.csv"
    assert main(["f06-loads", str(STATIC), "--panels", str(panels), "--out", str(out),
                 "--reduce", "both"]) == 0
    printed = capsys.readouterr().out
    assert "12 shell elements (QUAD4, TRIA3)" in printed and "0-degree direction" in printed
    assert loads.panels_in(out) == ["skin", "rib"]
    cases, source = loads.load_cases(out, panel="skin", units="lbf_in")
    assert [c["name"] for c in cases] == ["subcase 1", "subcase 1 element 6",
                                          "subcase 1 element 7", "subcase 1 element 16",
                                          "subcase 1 element 17"]
    assert cases[1]["nx"] == pytest.approx(138.932 * 0.1751268352)
    assert cases[1]["mx"] == pytest.approx(-0.6196661 * 4.4482216153)
    assert cases[1]["qy"] == pytest.approx(-1.856686 * 0.1751268352)
    # and a screen runs from it
    config = tmp_path / "skin.yaml"
    config.write_text("name: skin\nmaterial: IM7/8552\nlayup: \"[45/-45/0/90]s\"\n"
                      f"loads_file: {{path: {out.name}, units: lbf_in}}\n")
    spec = screen.load_spec(config)
    assert len(spec.loads) == 5 and spec.loads[1]["Q"][1] == pytest.approx(
        -1.856686 * 175.1268352)
    report = screen.evaluate(spec)
    assert report["verdict"] in ("PASS", "MARGINAL", "FAIL")


def test_metre_newton_units(tmp_path):
    path = tmp_path / "l.csv"
    path.write_text("load_case,nx,mx,qx\nLC1,-250000,12,3000\n")
    cases, source = loads.load_cases(path, units="n_m")
    assert cases[0]["nx"] == -250.0 and cases[0]["mx"] == 12.0 and cases[0]["qx"] == 3.0
    assert source["units"] == "N/m and N"
