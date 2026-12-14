import pytest

from plygate.common import ConfigError
from plygate.laminate.layup import describe, normalize_angle, parse_layup


@pytest.mark.parametrize("text, expected", [
    ("[45/-45/0/90]s", [45, -45, 0, 90, 90, 0, -45, 45]),
    ("[0/90]2s", [0, 90, 0, 90, 90, 0, 90, 0]),
    ("[0/90]s2", [0, 90, 90, 0, 0, 90, 90, 0]),
    ("[0_2/±45/90]s", [0, 0, 45, -45, 90, 90, -45, 45, 0, 0]),
    ("[0/45/90b]s", [0, 45, 90, 45, 0]),
    ("[(0/90)3/45]T", [0, 90, 0, 90, 0, 90, 45]),
    ("[0/30/-45]", [0, 30, -45]),
    ("[+-45_2]s", [45, -45, 45, -45, -45, 45, -45, 45]),
    ("[∓30]", [-30, 30]),
    ("[0, 45, -45, 90]", [0, 45, -45, 90]),
    ("[ 45 / -45 ]S", [45, -45, -45, 45]),
])
def test_notation(text, expected):
    assert parse_layup(text) == [float(a) for a in expected]


def test_plain_list_is_total_layup():
    assert parse_layup([0, 45, -45, 90]) == [0.0, 45.0, -45.0, 90.0]


def test_first_ply_listed_is_first_in_output():
    assert parse_layup("[0/90/45]T")[0] == 0.0


@pytest.mark.parametrize("theta, expected", [(0, 0), (90, 90), (-90, 90), (180, 0),
                                              (135, -45), (-135, 45), (30, 30), (270, 90)])
def test_normalize_angle(theta, expected):
    assert normalize_angle(theta) == expected


@pytest.mark.parametrize("bad", [
    "45/-45/0/90",          # no brackets
    "[45/-45//0]s",         # doubled slash
    "[45/abc]",             # not an angle
    "[(0/90]",              # unbalanced
    "[0/90b]T",             # mid-ply without symmetry
    "[0b/90]s",             # mid-ply not last
    "[]",
    "[0/90]x",
])
def test_bad_notation_is_a_config_error(bad):
    with pytest.raises(ConfigError):
        parse_layup(bad)


@pytest.mark.parametrize("bad", [[], [0, "45"], [0, True], 45, None])
def test_bad_list_is_a_config_error(bad):
    with pytest.raises(ConfigError):
        parse_layup(bad)


def test_describe_run_length():
    assert describe([45.0, -45.0, 0.0, 0.0, 90.0]) == "45/-45/0_2/90"
