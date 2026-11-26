import pandas as pd

from capsule_analyzer.cli import main
from capsule_analyzer.report import save_png
from capsule_analyzer.synthetic import make_image


def test_cli_study(tmp_path):
    for g, d in (("A", 3.8), ("B", 4.4)):
        for b in (1, 2):
            img, _ = make_image(n=12, d_mean_mm=d, size=(900, 700), seed=b + (10 if g == "B" else 0))
            save_png(tmp_path / f"{g}_B{b}_x.png", img)
    out = tmp_path / "res"
    assert main(["analyze", str(tmp_path), "-o", str(out)]) == 0
    assert (out / "results.xlsx").exists()
    x = pd.read_excel(out / "results.xlsx", sheet_name=None)
    assert {"Images", "Capsules", "Batches", "Group_summary", "Methods"} <= set(x)
    b = x["Batches"]
    assert b[b.group == "B"].eq_diameter_mm.mean() > b[b.group == "A"].eq_diameter_mm.mean()
