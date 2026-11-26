"""Overlay images, plots and Excel export."""
from __future__ import annotations

import io
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from skimage.segmentation import find_boundaries  # noqa: E402

from .measure import pixel_circularity_limit, summarize  # noqa: E402

ISOLATED_BGR = (220, 90, 0)
TOUCHING_BGR = (40, 40, 220)


def overlay(result, show_ids: bool = True, scale_bar_mm: float = 10.0) -> np.ndarray:
    """Image with capsule contours, ids and a scale bar (BGR)."""
    img = result.image.copy()
    lbl = result.seg.labels
    img[find_boundaries(lbl, mode="inner")] = (0, 230, 0)
    h, w = img.shape[:2]
    fs = max(0.35, min(1.2, result.capsules.diameter_px.median() / 110)) if len(result.capsules) else 0.5
    if show_ids:
        for _, r in result.capsules.iterrows():
            t = str(int(r.id))
            col = TOUCHING_BGR if r.touching else ISOLATED_BGR
            org = (int(r.x_px - 4 * len(t) * fs / 0.45), int(r.y_px + 5 * fs / 0.45))
            cv2.putText(img, t, org, cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(img, t, org, cv2.FONT_HERSHEY_SIMPLEX, fs, col, 1, cv2.LINE_AA)
    # scale bar bottom-left
    s = result.scale.at(w * 0.05, h * 0.95)
    L = int(round(scale_bar_mm * s))
    x0, y0 = int(w * 0.03), int(h * 0.96)
    th = max(3, h // 250)
    cv2.rectangle(img, (x0 - 6, y0 - 34 * th // 3 - 6), (x0 + L + 6, y0 + th + 6), (255, 255, 255), -1)
    cv2.rectangle(img, (x0, y0), (x0 + L, y0 + th), (0, 0, 0), -1)
    cv2.putText(img, f"{scale_bar_mm:g} mm", (x0, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX,
                max(0.4, th / 6), (0, 0, 0), 1, cv2.LINE_AA)
    return img


def distribution_figure(df: pd.DataFrame, title: str = "", sf_threshold: float = 0.05,
                        group_col: str | None = None):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    if group_col and group_col in df and df[group_col].nunique() > 1:
        groups = list(df[group_col].dropna().unique())
        data_d = [df[df[group_col] == g].eq_diameter_mm for g in groups]
        iso = df[~df.touching]
        data_sf = [iso[iso[group_col] == g].SF for g in groups]
        ax[0].violinplot(data_d, showmedians=True)
        ax[1].violinplot([d if len(d) else [np.nan] for d in data_sf], showmedians=True)
        for a in ax:
            a.set_xticks(range(1, len(groups) + 1), groups, rotation=30)
        ax[0].set_ylabel("Equivalent diameter (mm)")
        ax[1].set_ylabel("Sphericity factor SF (isolated)")
        ax[1].axhline(sf_threshold, color="k", ls="--", lw=1)
    else:
        iso, tch = df[~df.touching], df[df.touching]
        lo, hi = df.eq_diameter_mm.min(), df.eq_diameter_mm.max()
        bins = np.linspace(lo - 0.02, hi + 0.02, 15) if len(df) else 10
        ax[0].hist([iso.eq_diameter_mm, tch.eq_diameter_mm], bins=bins, stacked=True,
                   color=["#2a6fdb", "#d9534f"], label=["isolated", "touching"], edgecolor="white")
        ax[0].legend(frameon=False)
        ax[0].set_xlabel("Equivalent diameter (mm)")
        ax[0].set_ylabel("Count")
        ax[1].hist(iso.SF, bins=np.arange(0, max(0.2, iso.SF.max() + 0.01 if len(iso) else 0.2), 0.01),
                   color="#2a6fdb", edgecolor="white")
        ax[1].axvline(sf_threshold, color="k", ls="--", lw=1)
        ax[1].set_xlabel(f"Sphericity factor SF (isolated, n={len(iso)})")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    if title:
        fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def fig_to_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    return buf.getvalue()


METHOD_NOTES = [
    ("Scale", "Detected from millimetre graph paper (1/5/10 mm line periodicity, Fourier comb); "
              "planar model s(x,y) corrects mild camera tilt. Manual px/mm overrides."),
    ("Equivalent diameter", "d = sqrt(4A/pi)"),
    ("Sphericity factor", "SF = (d_max - d_perp)/(d_max + d_perp); d_perp is the caliper width "
                          "perpendicular to d_max. SF < 0.05 spherical (Chan et al., 2009, "
                          "J. Colloid Interface Sci. 338:63-72)."),
    ("Sphericity (%)", "100 (1 - SF) = 200 d_perp/(d_max + d_perp)"),
    ("Aspect ratio", "Feret_max / Feret_min"),
    ("Circularity", "4 pi A / P^2 (resolution-dependent; see circularity_limit)"),
    ("Roundness", "4A / (pi Feret_max^2)"),
    ("Solidity", "A / A_convex_hull"),
    ("touching", "TRUE = capsule was in contact with another and its boundary was cut by the "
                 "algorithm; use isolated capsules for shape statistics."),
    ("Statistics", "Groups are compared on batch means (independent replicates), not on "
                   "individual capsules, to avoid pseudo-replication."),
]


def to_excel(path_or_buffer, sheets: dict[str, pd.DataFrame], notes: bool = True,
             circ_limit: float | None = None):
    with pd.ExcelWriter(path_or_buffer, engine="openpyxl") as xw:
        for name, df in sheets.items():
            if df is None or len(df) == 0:
                continue
            df.to_excel(xw, sheet_name=name[:31], index=not isinstance(df.index, pd.RangeIndex))
        if notes:
            n = pd.DataFrame(METHOD_NOTES, columns=["Item", "Definition / note"])
            if circ_limit:
                n.loc[len(n)] = ["circularity_limit",
                                 f"A perfect digital disc of the median capsule size gives "
                                 f"circularity {circ_limit:.3f} at this resolution"]
            n.to_excel(xw, sheet_name="Methods", index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
                ws.column_dimensions[col[0].column_letter].width = min(60, max(9, width + 2))


def single_image_excel(result, path_or_buffer, sf_threshold: float = 0.05):
    df = result.capsules
    iso = result.isolated
    circ = pixel_circularity_limit(df.diameter_px.median()) if len(df) else None
    to_excel(path_or_buffer, {
        "Summary_isolated": summarize(iso, sf_threshold).round(4),
        "Summary_all": summarize(df, sf_threshold).round(4),
        "Capsules": df.round(4),
    }, circ_limit=circ)


def save_png(path: Path, img_bgr: np.ndarray):
    ok, buf = cv2.imencode(".png", img_bgr)
    if ok:
        Path(path).write_bytes(buf.tobytes())
