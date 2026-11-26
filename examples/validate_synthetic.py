"""Accuracy check on synthetic images with known ground truth.

Run:  python examples/validate_synthetic.py
Prints scale error, detection rate, diameter error and SF error for several
image resolutions (pixels per mm).  Results are reported in the README.
"""
import numpy as np
import pandas as pd

from capsule_analyzer import analyze_image
from capsule_analyzer.synthetic import make_image

rows = []
for ppm in (8.0, 12.5, 25.0):
    for seed in range(1, 6):
        size = (int(110 * ppm), int(85 * ppm))
        img, truth = make_image(n=40, px_per_mm=ppm, size=size, seed=seed)
        r = analyze_image(img)
        for _, c in r.capsules.iterrows():
            d = np.hypot(truth.x - c.x_px, truth.y - c.y_px)
            j = d.idxmin()
            if d[j] < 0.3 * truth.eq_diameter_mm[j] * ppm:
                rows.append(dict(ppm=ppm, seed=seed, touching=c.touching,
                                 scale_err=100 * (r.scale.mean / ppm - 1),
                                 d_err=100 * (c.eq_diameter_mm / truth.eq_diameter_mm[j] - 1),
                                 sf_err=c.SF - truth.SF[j]))
        rows.append(dict(ppm=ppm, seed=seed, n_truth=len(truth), n_found=len(r.capsules)))
df = pd.DataFrame(rows)
m = df.dropna(subset=["d_err"])
cnt = df.dropna(subset=["n_truth"]).groupby("ppm")[["n_truth", "n_found"]].sum()
iso = m[~m.touching.astype(bool)]
out = pd.DataFrame({
    "capsule diameter (px)": (4.0 * cnt.index).round(0),
    "detected / true": cnt.n_found.astype(int).astype(str) + " / " + cnt.n_truth.astype(int).astype(str),
    "scale error (%)": m.groupby("ppm").scale_err.apply(lambda s: f"{s.abs().max():.2f} (max)"),
    "diameter error (%) mean ± SD": m.groupby("ppm").d_err.apply(lambda s: f"{s.mean():+.2f} ± {s.std():.2f}"),
    "SF error, isolated: mean / MAE": iso.groupby("ppm").sf_err.apply(lambda s: f"{s.mean():+.4f} / {s.abs().mean():.4f}"),
})
print(out.to_markdown() if hasattr(out, "to_markdown") else out)
