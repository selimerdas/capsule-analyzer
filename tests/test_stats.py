import pandas as pd

from capsule_analyzer.stats import compact_letters, compare_groups, parse_name


def test_parse_name():
    assert parse_name("ALG2_B3_photo1") == {"group": "ALG2", "batch": "B3"}
    assert parse_name("nounderscore")["batch"] is None


def test_compact_letters():
    g = ["A", "B", "C"]
    assert compact_letters(g, set()) == {"A": "a", "B": "a", "C": "a"}
    assert compact_letters(g, {("A", "C")}) == {"A": "a", "B": "ab", "C": "b"}
    L = compact_letters(g, {("A", "B"), ("A", "C"), ("B", "C")})
    assert len(set(L.values())) == 3


def test_compare_groups_detects_difference():
    vals = {"F1": [4.00, 4.03, 3.98, 4.01], "F2": [4.02, 3.99, 4.01, 4.00],
            "F3": [4.60, 4.58, 4.62, 4.61]}
    rows = [{"group": g, "batch": b, "eq_diameter_mm": v, "SF": 0.03}
            for g, vs in vals.items() for b, v in enumerate(vs)]
    summ, pairs, txt = compare_groups(pd.DataFrame(rows), ("eq_diameter_mm",))
    letters = dict(zip(summ.group, summ.letter))
    assert letters["F3"] != letters["F1"]
    assert letters["F1"] == letters["F2"]
    assert "ANOVA" in txt
