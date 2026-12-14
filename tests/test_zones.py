"""Zone-to-zone rules: ply continuity and ply drop-offs between adjacent laminates."""
import json
from pathlib import Path

import pytest
import yaml

from plygate import zones as zn
from plygate.cli import main
from plygate.common import ConfigError
from plygate.html_report import render_html
from plygate.laminate import screen

CONFIGS = Path(__file__).parent.parent / "configs"


def zone(name, layup, material="IM7/8552", **kw):
    spec = screen.ScreenSpec({"name": name, "material": material, "layup": layup, **kw})
    return zn.zone_from_spec(name, spec)


def check(a, b, length=None, direction="primary", **settings):
    za, zb = zone("A", a), zone("B", b)
    res = zn.check_transition(za, zb, zn.Transition("A", "B", length, direction), settings)
    return res, {r["id"]: r for r in res["rules"]}


def write(tmp_path, text, name):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


# ---- matching ------------------------------------------------------------------------------
def test_align_finds_the_dropped_plies():
    pairs, dropped, unmatched = zn.align(list("abcde"), list("abde"))
    assert dropped == [2] and unmatched == [] and len(pairs) == 4
    pairs, dropped, unmatched = zn.align(list("abc"), list("axc"))
    assert dropped == [1] and unmatched == [1] and pairs == [(0, 0), (2, 2)]
    assert zn.align([], []) == ([], [], [])
    assert zn.align(list("ab"), []) == ([], [0, 1], [])


def test_align_takes_the_most_favourable_reading():
    # either of two neighbouring zeros can go: the surface ply is kept
    _, dropped, _ = zn.align(["0", "0", "45", "90"], ["0", "45", "90"])
    assert dropped == [1]
    _, dropped, _ = zn.align(["90", "45", "0", "0"], ["90", "45", "0"])
    assert dropped == [2]
    # two of four equal plies go: not neighbours
    _, dropped, _ = zn.align(["45", "0", "0", "0", "0", "-45"], ["45", "0", "0", "-45"])
    assert dropped in ([1, 3], [2, 4], [1, 4])
    assert dropped[1] - dropped[0] > 1


# ---- the rules, one at a time -----------------------------------------------------------------
def test_a_clean_drop_passes_every_rule():
    res, rules = check("[45/-45/0/45/90/-45/0/90/45/-45/0/90]s",
                       "[45/-45/0/90/0/90/45/-45/0/90]s", length=40)
    assert res["status"] == "pass" and res["plies_dropped"] == 4
    assert res["thicker"] == "A" and res["matched_by"] == "stacking order"
    assert [d["ply"] for d in res["dropped"]] == [4, 6, 19, 21]
    assert all(r["status"] == "pass" for r in rules.values())
    assert set(rules) == set(zn.RULES)
    assert all(r["source"] for r in rules.values())


def test_the_thicker_zone_can_be_either_side():
    res, _ = check("[45/-45/0/90]s", "[45/-45/0/90/0]s")
    assert res["thicker"] == "B" and res["thinner"] == "A" and res["plies_dropped"] == 2


def test_continuity():
    # same ply count, different plies: plies end on both sides
    res, rules = check("[45/-45/0/90]s", "[45/-45/90/0]s")
    assert rules["continuity"]["status"] == "fail" and res["status"] == "fail"
    assert res["plies_not_continuous"] == res["plies_dropped"] > 0
    assert "do not continue into" in rules["continuity"]["message"]
    _, rules = check("[45/-45/0/90]s", "[45/-45/90/0]s", continuity="marginal")
    assert rules["continuity"]["status"] == "marginal"


def test_surface_plies():
    res, rules = check("[0/45/-45/90]s", "[45/-45/90]s")
    assert rules["surface_plies"]["status"] == "fail"
    assert "ply 1 (0°) and ply 8 (0°)" in rules["surface_plies"]["message"]
    assert rules["continuity"]["status"] == "pass"


def test_adjacent_drops():
    res, rules = check("[45/-45/0/90/0/90]s", "[45/-45/0/90]s")
    assert rules["adjacent_drops"]["status"] == "marginal"
    # four plies go from a 0/90/0/90... core: whichever four, two are neighbours, and
    # the reading with the fewest neighbours is the one reported
    groups = rules["adjacent_drops"]["groups"]
    assert len(groups) == 1 and groups[0][1] - groups[0][0] == 1
    # a ±45 pair dropped side by side: the two handbooks pull in different directions
    _, rules = check("[45/-45/0/45/-45/90]s", "[45/-45/0/90]s")
    assert "Bailie Guideline 34" in rules["adjacent_drops"]["message"]
    assert rules["angle_pairs"]["status"] == "pass"


def test_angle_pairs():
    _, rules = check("[45/-45/0/45/90]s", "[45/-45/0/90]s")
    assert rules["angle_pairs"]["status"] == "marginal"
    assert "2 at +45° and 0 at -45°" in rules["angle_pairs"]["message"]
    _, rules = check("[45/-45/0/90/0]s", "[45/-45/0/90]s")
    assert rules["angle_pairs"]["message"] == "no angle plies are dropped"


def test_symmetry():
    _, rules = check("[45/-45/0/90]s", "[45/-45/0/90/90/-45/45]")
    assert rules["symmetry"]["status"] == "marginal"
    assert "'A' is symmetric and 'B' is not" in rules["symmetry"]["message"]
    _, rules = check("[45/-45/0/90]", "[45/-45/0]")
    assert rules["symmetry"]["status"] == "pass"       # neither is: nothing was lost here


def test_poisson_mismatch():
    res, rules = check("[45/-45/0/90/45/-45]s", "[45/-45/0/90/45/-45/0/90]s")
    assert rules["poisson_mismatch"]["status"] == "marginal"
    assert rules["poisson_mismatch"]["difference"] == pytest.approx(0.131, abs=2e-3)
    _, rules = check("[45/-45/0/90/45/-45]s", "[45/-45/0/90/45/-45/0/90]s",
                     max_poisson_mismatch=0.2)
    assert rules["poisson_mismatch"]["status"] == "pass"


def test_transition_length():
    layups = ("[45/-45/0/45/90/-45/0/90/45/-45/0/90]s", "[45/-45/0/90/0/90/45/-45/0/90]s")
    res, rules = check(*layups)                          # no length: tells what is needed
    t = rules["taper"]
    assert t["status"] == "info" and "Give the length" in t["message"]
    assert t["thickness_change_mm"] == pytest.approx(4 * 0.1829)
    assert t["plies_per_drop"] == 1 and t["drop_stations"] == 4
    assert t["length_needed_mm"] == pytest.approx(max(20 * 4 * 0.1829, 4 * 5.1), abs=0.01)
    assert res["status"] == "pass"                       # information is not a finding
    _, rules = check(*layups, length=20)
    assert rules["taper"]["status"] == "marginal" and rules["taper"]["taper_ratio"] == 27.34
    _, rules = check(*layups, length=20.5)
    assert rules["taper"]["status"] == "pass"
    # thin plies: two per drop, and the taper ratio governs
    za = zone("A", layups[0], ply_thickness_mm=0.125)
    zb = zone("B", layups[1], ply_thickness_mm=0.125)
    for direction, need in (("primary", 10.2), ("secondary", 10.2)):
        res = zn.check_transition(za, zb, zn.Transition("A", "B", None, direction), {})
        t = next(r for r in res["rules"] if r["id"] == "taper")
        assert t["plies_per_drop"] == 2 and t["drop_stations"] == 2
        assert t["length_needed_mm"] == pytest.approx(need, abs=0.01)
    res = zn.check_transition(za, zb, zn.Transition("A", "B", None, "primary"),
                              {"taper_ratio_primary": 30})
    t = next(r for r in res["rules"] if r["id"] == "taper")
    assert t["length_needed_mm"] == pytest.approx(30 * 0.5, abs=0.01)


def test_rules_can_be_switched_off_and_identical_zones_pass():
    res, rules = check("[45/-45/0/90/0/90]s", "[45/-45/0/90]s", adjacent_drops="off",
                       poisson_mismatch="off", taper="off")
    assert "adjacent_drops" not in rules and "taper" not in rules and res["status"] == "pass"
    res, rules = check("[45/-45/0/90]s", "[45/-45/0/90]s")
    assert res["status"] == "pass" and res["plies_dropped"] == 0
    assert "same laminate" in res["note"] and "taper" not in rules


# ---- zones config ---------------------------------------------------------------------------------
def test_example_config(tmp_path, capsys):
    config = CONFIGS / "zones" / "wing-skin-zones.yaml"
    assert main(["zones", str(config), "--out", str(tmp_path)]) == 2
    out = capsys.readouterr().out
    assert "VERDICT: MARGINAL" in out and "3 zones, 2 boundaries" in out
    report = json.loads((tmp_path / "wing-skin-zones" / "screening_report.json").read_text())
    assert report["kind"] == "zone_check" and report["exit_code"] == 2
    first, second = report["transitions"]
    assert first["status"] == "pass" and second["status"] == "marginal"
    bad = {r["id"] for r in second["rules"] if r["status"] == "marginal"}
    assert bad == {"adjacent_drops", "poisson_mismatch", "taper"}
    assert [z["ply_count"] for z in report["zones"]] == [20, 16, 12]
    assert len(report["ply_map"]) == 20
    assert all(row["present"]["root"] for row in report["ply_map"])
    assert sum(row["present"]["tip"] for row in report["ply_map"]) == 12
    assert any(f["check"] == "ply_identity" for f in report["envelope"]["findings"])
    html = (tmp_path / "wing-skin-zones" / "report.html").read_text()
    for text in ("Zone check", "Zone boundaries", "Ply map", "not in this zone",
                 "Not covered by this check"):
        assert text in html
    # `check` runs it too
    assert main(["check", str(config), "--out", str(tmp_path / "again")]) == 2


def zones_file(tmp_path, **changes):
    raw = {"kind": "zones", "name": "z", "material": "IM7/8552",
           "zones": {"a": "[45/-45/0/90/0]s", "b": "[45/-45/0/90]s", "c": "[45/-45/90]s"}}
    raw.update(changes)
    return write(tmp_path, yaml.safe_dump(raw, sort_keys=False), "z.yaml")


def test_config_forms(tmp_path):
    name, zones, transitions, settings, _ = zn.load_zones_config(zones_file(tmp_path))
    assert name == "z" and [z.name for z in zones] == ["a", "b", "c"]
    assert [(t.a, t.b) for t in transitions] == [("a", "b"), ("b", "c")]    # in order
    _, _, transitions, settings, _ = zn.load_zones_config(zones_file(
        tmp_path, transitions=[["a", "c"], {"between": ["a", "b"], "length_mm": 30,
                                            "direction": "secondary"}],
        rules={"adjacent_drops": "fail", "taper_ratio_secondary": 12, "symmetry": False}))
    assert [(t.a, t.b, t.length_mm, t.direction) for t in transitions] == [
        ("a", "c", None, "primary"), ("a", "b", 30.0, "secondary")]
    assert settings == {"adjacent_drops": "fail", "taper_ratio_secondary": 12.0,
                        "symmetry": "off"}
    # a zone can point at a design-screen config, or carry its own material and plies
    _, zones, _, _, _ = zn.load_zones_config(zones_file(tmp_path, zones={
        "skin": {"config": str(CONFIGS / "screen" / "skin-panel-pass.yaml")},
        "pad": {"layup": [45, -45, 0, 90, 90, 0, -45, 45], "material": "T300/5208",
                "ply_thickness_mm": 0.125},
        "listed": {"plies": [{"angle": 0}, {"angle": 90, "thickness_mm": 0.2}]}}))
    assert zones[0].source == "skin-panel-pass.yaml" and len(zones[0].angles) > 4
    assert zones[1].thickness_mm == [0.125] * 8 and zones[1].keys[0][0] == "T300/5208"
    assert zones[2].thickness_mm == pytest.approx([0.1829, 0.2])


def test_config_errors(tmp_path):
    cases = [
        (dict(kind="screen"), "starts with `kind: zones`"),
        (dict(zones={"a": "[0/90]s"}), "at least two zone"),
        (dict(zones={"a": "[0/90]s", "b": {"layup": "[0]s", "plies": []}}), "give one of layup"),
        (dict(zones={"a": "[0/90]s", "b": "[0/9x]"}), "zones.b: "),
        (dict(transitions=[["a", "q"]]), "no zone 'q'"),
        (dict(transitions=[["a", "a"]]), "cannot border itself"),
        (dict(transitions=[["a"]]), "must name two zones"),
        (dict(transitions=[{"between": ["a", "b"], "direction": "up"}]), "primary or secondary"),
        (dict(transitions=[{"between": ["a", "b"], "length": 3}]), "unknown key 'length'"),
        (dict(rules={"adjacent_drops": "maybe"}), "must be one of fail, marginal, info, off"),
        (dict(rules={"max_poisson_mismatch": -1}), "rules.max_poisson_mismatch"),
        (dict(rules={"adjacent": "off"}), "unknown key 'adjacent'"),
        (dict(layup="[0]"), "unknown key 'layup'"),
    ]
    for changes, message in cases:
        with pytest.raises(ConfigError, match=message):
            zn.load_zones_config(zones_file(tmp_path, **changes))
    with pytest.raises(ConfigError, match="sandwich laminate cannot be a zone"):
        zn.load_zones_config(zones_file(tmp_path, zones={
            "a": "[0/90]s",
            "b": {"config": str(CONFIGS / "screen" / "floor-panel-sandwich.yaml")}}))
    assert main(["zones", str(zones_file(tmp_path, kind="screen"))]) == 5
    assert main(["zones", str(zones_file(tmp_path)), "--units", "mm"]) == 5


# ---- ply table -------------------------------------------------------------------------------------------
def test_example_ply_table(tmp_path, capsys):
    table = CONFIGS / "zones" / "skin-ply-table.csv"
    assert main(["zones", str(table), "--out", str(tmp_path)]) == 0
    assert "VERDICT: PASS" in capsys.readouterr().out
    report = json.loads((tmp_path / "skin-ply-table" / "screening_report.json").read_text())
    first, second = report["transitions"]
    assert first["matched_by"] == "ply ids"
    assert [d["label"] for d in first["dropped"]] == [
        "P04 (45°)", "P06 (-45°)", "P19 (-45°)", "P21 (45°)"]
    assert [d["label"] for d in second["dropped"]] == [
        "P03 (0°)", "P08 (90°)", "P17 (90°)", "P22 (0°)"]
    assert report["ply_map"][3]["label"] == "P04"
    assert not any(f["check"] == "ply_identity" for f in report["envelope"]["findings"])


TABLE = """\
ply,angle,Z1,Z2
A,45,x,x
B,0,x,
C,0,x,x
D,-45,x,x
E,-45,x,x
F,0,x,x
G,0,x,
H,45,x,x
"""


def test_a_ply_table_says_which_ply_is_dropped(tmp_path):
    """The table drops the surface-side zero of each pair; read as bare stacking
    sequences the same two laminates could be dropping either."""
    path = write(tmp_path, TABLE, "t.csv")
    _, zones, transitions, notes = zn.load_zones_table(path, material="IM7/8552")
    assert [z.ids for z in zones] == [list(range(8)), [0, 2, 3, 4, 5, 7]]
    res = zn.check_transition(zones[0], zones[1], transitions[0], {})
    assert [d["label"] for d in res["dropped"]] == ["B (0°)", "G (0°)"]
    assert any("order of their columns" in n for n in notes)
    with pytest.raises(ConfigError, match="no material column"):
        zn.load_zones_table(path)
    with pytest.raises(ConfigError, match="at least two zone columns"):
        zn.load_zones_table(write(tmp_path, "angle,Z1\n0,x\n90,x\n", "one.csv"),
                            material="IM7/8552")


def test_ply_table_adjacency_and_options(tmp_path, capsys):
    text = TABLE.replace("Z1,Z2", "Z1,Z2,Z3").replace(",x,x\n", ",x,x,x\n").replace(
        ",x,\n", ",x,,\n")
    path = write(tmp_path, text, "three.csv")
    assert main(["zones", str(path), "--material", "IM7/8552", "--adjacent", "Z1:Z3",
                 "--out", str(tmp_path / "o"), "--no-html"]) in (0, 2)
    report = json.loads((tmp_path / "o" / "three" / "screening_report.json").read_text())
    assert [t["between"] for t in report["transitions"]] == [["Z1", "Z3"]]
    assert any(f["check"] == "zones_not_checked" and "Z2" in f["message"]
               for f in report["envelope"]["findings"])
    assert not (tmp_path / "o" / "three" / "report.html").exists()
    assert main(["zones", str(path), "--material", "IM7/8552", "--adjacent", "Z1-Z3"]) == 5
    assert "expected ZONE:ZONE" in capsys.readouterr().err


# ---- Nastran deck ------------------------------------------------------------------------------------------
DECK = """\
BEGIN BULK
CQUAD4  1       1       1       2       12      11
CQUAD4  2       1       2       3       13      12
CQUAD4  3       2       3       4       14      13
CQUAD4  4       2       4       5       15      14
CQUAD4  5       3       5       6       16      15
CTRIA3  6       9       6       7       16
PSHELL  9       2       1.
PCOMP   1
        1       .2      45.             1       .2      -45.
        1       .2      0.              1       .2      90.
        1       .2      90.             1       .2      0.
        1       .2      -45.            1       .2      45.
PCOMP   2
        1       .2      45.             1       .2      -45.
        1       .2      0.              1       .2      0.
        1       .2      -45.            1       .2      45.
PCOMP   3
        1       .2      45.             1       .2      0.
        1       .2      0.              1       .2      45.
MAT8    1       150000. 9000.   .3      5000.
MAT1    2       70000.          .33
ENDDATA
"""


def test_deck_zones_touch_where_elements_share_an_edge(tmp_path, capsys):
    path = write(tmp_path, DECK, "bays.bdf")
    name, zones, transitions, notes = zn.load_zones_deck(path, units="mm")
    assert [z.name for z in zones] == ["PCOMP 1", "PCOMP 2", "PCOMP 3"]
    assert [(t.a, t.b, t.note) for t in transitions] == [
        ("PCOMP 1", "PCOMP 2", "1 shared element edge"),
        ("PCOMP 2", "PCOMP 3", "1 shared element edge")]
    assert zones[0].thickness_mm == pytest.approx([0.2] * 8)
    assert any("not a composite laminate" in n for n in notes)
    assert main(["zones", str(path), "--units", "mm", "--out", str(tmp_path / "o")]) == 2
    report = json.loads((tmp_path / "o" / "bays" / "screening_report.json").read_text())
    second = report["transitions"][1]
    assert {r["id"] for r in second["rules"] if r["status"] == "marginal"} >= {"angle_pairs"}
    assert second["note"] == "1 shared element edge"


def test_deck_without_units_or_mesh(tmp_path):
    path = write(tmp_path, DECK, "bays.bdf")
    _, zones, transitions, notes = zn.load_zones_deck(path)
    assert zones[0].thickness_mm is None and any("no --units" in n for n in notes)
    res = zn.check_transition(zones[0], zones[1], transitions[0], {})
    taper = next(r for r in res["rules"] if r["id"] == "taper")
    assert taper["status"] == "info" and "units are not known" in taper["message"]
    assert res["thicker"] == "PCOMP 1"                      # by ply count
    bare = write(tmp_path, DECK.split("PSHELL")[1].join(["BEGIN BULK\nPSHELL", ""]), "p.bdf")
    with pytest.raises(ConfigError, match="does not say which laminates touch"):
        zn.load_zones_deck(bare)
    _, zones, transitions, _ = zn.load_zones_deck(bare, adjacent=["1:3"])
    assert [(t.a, t.b) for t in transitions] == [("PCOMP 1", "PCOMP 3")]
    with pytest.raises(ConfigError, match="no PCOMP or PCOMPG"):
        zn.load_zones_deck(write(tmp_path, "BEGIN BULK\nPSHELL  9       2       1.\n", "n.bdf"))


def test_pcompg_ply_ids_identify_the_dropped_plies(tmp_path):
    def pcompg(pid, plies):
        rows = [("PCOMPG", pid)] + [("", gid, 1, ".2", f"{angle}.") for gid, angle in plies]
        return "".join("".join(f"{f:<8}" for f in row).rstrip() + "\n" for row in rows)
    full = [(101, 45), (102, 0), (103, 0), (104, -45), (105, -45), (106, 0), (107, 0), (108, 45)]
    thin = [p for p in full if p[0] not in (102, 107)]
    deck = ("BEGIN BULK\n" + pcompg(1, full) + pcompg(2, thin)
            + "MAT8    1       150000. 9000.   .3      5000.\n")
    path = write(tmp_path, deck, "g.bdf")
    _, zones, transitions, _ = zn.load_zones_deck(path, units="mm", adjacent=["1:2"])
    assert zones[0].ids == [101, 102, 103, 104, 105, 106, 107, 108]
    res = zn.check_transition(zones[0], zones[1], transitions[0], {})
    assert res["matched_by"] == "ply ids"
    assert [d["label"] for d in res["dropped"]] == ["ply id 102 (0°)", "ply id 107 (0°)"]


# ---- report and batch ----------------------------------------------------------------------------------------
def test_ply_map_merges_zones_that_are_not_nested():
    zones = [zone("a", "[45/0/-45]"), zone("b", "[45/90/-45]")]
    rows = zn.ply_map(zones)
    assert [(r["angle_deg"], r["present"]["a"], r["present"]["b"]) for r in rows] == [
        (45.0, True, True), (0.0, True, False), (90.0, False, True), (-45.0, True, True)] or \
        [(r["angle_deg"], r["present"]["a"], r["present"]["b"]) for r in rows] == [
        (45.0, True, True), (90.0, False, True), (0.0, True, False), (-45.0, True, True)]
    report = zn.evaluate("pair", zones, [zn.Transition("a", "b")])
    assert report["verdict"] == "FAIL" and report["exit_code"] == 1
    assert "do not continue" in report["reasons"][0]
    assert "Ply map" in render_html(report)


def test_many_zones_skip_the_map_and_other_angles_render():
    zones = [zone(f"z{i}", "[30/-30/0/90]s") for i in range(zn.MAX_ZONES_IN_MAP + 1)]
    report = zn.evaluate("many", zones, [zn.Transition("z0", "z1")])
    assert report["ply_map"] is None and report["verdict"] == "PASS"
    small = zn.evaluate("few", zones[:2], [zn.Transition("z0", "z1")])
    html = render_html(small)
    assert "other angles" in html and "aother" in html


def test_batch_runs_zone_configs(tmp_path):
    from plygate.batch import run_batch
    code = run_batch([CONFIGS / "zones"], tmp_path, html=False)
    rows = list(__import__("csv").DictReader((tmp_path / "batch_summary.csv").open()))
    assert [r["kind"] for r in rows] == ["zones"] and rows[0]["verdict"] == "MARGINAL"
    assert "2 boundaries" in rows[0]["headline"] and code == 2
