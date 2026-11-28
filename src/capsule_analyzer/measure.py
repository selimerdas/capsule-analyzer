"""Size and shape descriptors for segmented capsules.

Definitions (see README for references):

* equivalent diameter  d_eq = sqrt(4 A / pi)
* Feret max / min      largest / smallest caliper width
* d_max, d_perp        largest caliper width and the width perpendicular to it
* sphericity factor    SF = (d_max - d_perp) / (d_max + d_perp)   (0 = sphere)
* sphericity (%)       100 * (1 - SF) = 200 d_perp / (d_max + d_perp)
* aspect ratio         AR = Feret_max / Feret_min
* circularity          4 pi A / P^2   (A: contour polygon area)
* roundness            4 A / (pi Feret_max^2)
* solidity             A / A_convex_hull (both polygon areas, <= 1)
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
from skimage.measure import regionprops

from .scale import ScaleModel
from .segment import Segmentation

ANGLES = np.deg2rad(np.arange(0.0, 180.0, 0.5))
DIRS = np.c_[np.cos(ANGLES), np.sin(ANGLES)].T


def _calipers(hull_xy: np.ndarray):
    proj = hull_xy @ DIRS
    width = proj.max(0) - proj.min(0)
    k = int(np.argmax(width))
    kp = (k + len(ANGLES) // 2) % len(ANGLES)
    return width.max(), width.min(), width[kp], float(np.rad2deg(ANGLES[k]))


def measure(seg: Segmentation, scale: ScaleModel) -> pd.DataFrame:
    rows = []
    for p in regionprops(seg.labels):
        if p.label not in seg.info:
            continue
        y, x = p.centroid
        s = scale.at(x, y)
        sub = (seg.labels[p.slice] == p.label).astype(np.uint8)
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea)
        per = cv2.arcLength(c, True)
        hull = cv2.convexHull(c).reshape(-1, 2).astype(float)
        hull_area = cv2.contourArea(hull.astype(np.float32))
        fmax, fmin, dperp, ang = _calipers(hull)
        area = float(p.area)                 # pixel count: used for size
        c_area = float(cv2.contourArea(c))   # polygon area: same geometry as P and hull
        sf = (fmax - dperp) / (fmax + dperp)
        rows.append({
            "label": p.label,
            "x_px": x, "y_px": y,
            "px_per_mm": s,
            "touching": seg.info[p.label]["touching"],
            "area_mm2": area / s ** 2,
            "eq_diameter_mm": np.sqrt(4 * area / np.pi) / s,
            "feret_max_mm": fmax / s,
            "feret_min_mm": fmin / s,
            "d_perp_mm": dperp / s,
            "mean_diameter_mm": (fmax + dperp) / 2 / s,
            "SF": sf,
            "sphericity_pct": 100 * (1 - sf),
            "aspect_ratio": fmax / fmin,
            "circularity": min(1.0, 4 * np.pi * c_area / per ** 2) if per > 0 else np.nan,
            "roundness": 4 * area / (np.pi * fmax ** 2),
            "solidity": min(1.0, c_area / hull_area) if hull_area > 0 else np.nan,
            "orientation_deg": ang,
            "diameter_px": np.sqrt(4 * area / np.pi),
        })
    df = pd.DataFrame(rows)
    if len(df):
        df["row"] = (df.y_px // max(1.0, df.diameter_px.median() * 0.8)).astype(int)
        df = df.sort_values(["row", "x_px"]).drop(columns="row").reset_index(drop=True)
        df.insert(0, "id", np.arange(1, len(df) + 1))
    return df


SUMMARY_COLS = ["eq_diameter_mm", "feret_max_mm", "feret_min_mm", "d_perp_mm",
                "area_mm2", "SF", "sphericity_pct", "aspect_ratio",
                "circularity", "roundness", "solidity"]


def summarize(df: pd.DataFrame, sf_threshold: float = 0.05) -> pd.DataFrame:
    """Per-parameter summary statistics for one set of capsules."""
    if df.empty:
        return pd.DataFrame()
    s = df[SUMMARY_COLS].agg(["count", "mean", "std", "min", "median", "max"]).T
    s["cv_pct"] = 100 * s["std"] / s["mean"]
    d = df["eq_diameter_mm"]
    d10, d50, d90 = np.percentile(d, [10, 50, 90])
    s.loc["eq_diameter_mm", ["D10", "D50", "D90"]] = d10, d50, d90
    s.loc["eq_diameter_mm", "span"] = (d90 - d10) / d50
    s.loc["SF", f"pct_SF_below_{sf_threshold:g}"] = 100 * (df.SF < sf_threshold).mean()
    return s


def pixel_circularity_limit(diameter_px: float) -> float:
    """Circularity of a perfect digital disc of the given diameter (bias check)."""
    r = max(2, int(round(diameter_px / 2)))
    m = np.zeros((4 * r, 4 * r), np.uint8)
    cv2.circle(m, (2 * r, 2 * r), r, 1, -1)
    c = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0]
    return 4 * np.pi * cv2.contourArea(c) / cv2.arcLength(c, True) ** 2
