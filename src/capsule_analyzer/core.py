"""High-level analysis API."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .measure import measure, summarize
from .scale import ScaleModel, detect_scale
from .segment import SegParams, Segmentation, segment


@dataclass
class Result:
    name: str
    image: np.ndarray
    scale: ScaleModel
    seg: Segmentation
    capsules: pd.DataFrame
    meta: dict = field(default_factory=dict)

    @property
    def isolated(self) -> pd.DataFrame:
        return self.capsules[~self.capsules.touching]

    def summary(self, sf_threshold: float = 0.05, shape_from_isolated: bool = True) -> dict:
        """Compact one-row summary used for batch tables."""
        df, iso = self.capsules, self.isolated
        shape = iso if (shape_from_isolated and len(iso) >= 5) else df
        d = df.eq_diameter_mm
        out = {
            "image": self.name,
            "n_capsules": len(df),
            "n_isolated": len(iso),
            "px_per_mm": self.scale.mean,
            "scale_method": self.scale.method,
            "eq_diameter_mm_mean": d.mean(),
            "eq_diameter_mm_sd": d.std(),
            "eq_diameter_cv_pct": 100 * d.std() / d.mean() if len(d) else np.nan,
            "D10_mm": np.percentile(d, 10) if len(d) else np.nan,
            "D50_mm": np.percentile(d, 50) if len(d) else np.nan,
            "D90_mm": np.percentile(d, 90) if len(d) else np.nan,
            "SF_mean": shape.SF.mean(),
            "SF_sd": shape.SF.std(),
            f"pct_SF_below_{sf_threshold:g}": 100 * (shape.SF < sf_threshold).mean(),
            "aspect_ratio_mean": shape.aspect_ratio.mean(),
            "solidity_mean": shape.solidity.mean(),
            "circularity_mean": shape.circularity.mean(),
            "shape_basis": "isolated" if shape is iso else "all",
        }
        if len(d):
            out["span"] = (out["D90_mm"] - out["D10_mm"]) / out["D50_mm"]
        out.update({f"rejected_{k}": v for k, v in self.seg.rejected.items()})
        out.update(self.meta)
        return out


def load_image(path) -> np.ndarray:
    data = np.fromfile(str(path), np.uint8)  # handles non-ASCII paths on Windows
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    return img


def analyze_image(img_or_path, px_per_mm: float | None = None,
                  params: SegParams | None = None, name: str | None = None,
                  meta: dict | None = None) -> Result:
    """Detect scale, segment capsules and measure them.

    px_per_mm: fixed scale; if None it is detected from the graph paper.
    """
    if isinstance(img_or_path, (str, Path)):
        name = name or Path(img_or_path).name
        img = load_image(img_or_path)
    else:
        img = img_or_path
    params = params or SegParams()
    if px_per_mm:
        scale = ScaleModel.constant(px_per_mm)
        seg = segment(img, px_per_mm, params)
    else:
        scale0 = detect_scale(img)
        seg = segment(img, scale0.mean, params)
        # refine: ignore the capsules themselves when reading the grid
        try:
            scale = detect_scale(img, object_mask=seg.mask, angle=scale0.angle_deg)
            if abs(scale.mean / scale0.mean - 1) > 0.05:   # inconsistent: keep first pass
                scale = scale0
        except RuntimeError:
            scale = scale0
    df = measure(seg, scale)
    return Result(name=name or "image", image=img, scale=scale, seg=seg,
                  capsules=df, meta=meta or {})


__all__ = ["Result", "analyze_image", "load_image", "summarize", "SegParams"]
