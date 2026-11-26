"""Analyse many images and build study-level tables."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .core import analyze_image
from .measure import pixel_circularity_limit
from .report import distribution_figure, fig_to_png, overlay, save_png, to_excel
from .segment import SegParams
from .stats import DEFAULT_PATTERN, batch_table, compare_groups, parse_name

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def find_images(inputs) -> list[Path]:
    out = []
    for p in map(Path, inputs):
        if p.is_dir():
            out += sorted(q for q in p.rglob("*") if q.suffix.lower() in IMAGE_EXT
                          and "_overlay" not in q.stem)
        elif p.suffix.lower() in IMAGE_EXT:
            out.append(p)
    return out


def run_study(images, out_dir, px_per_mm=None, params: SegParams | None = None,
              pattern: str = DEFAULT_PATTERN, sf_threshold: float = 0.05,
              save_overlays: bool = True, progress=print):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "overlays").mkdir(exist_ok=True)
    caps, per_image = [], []
    for i, path in enumerate(images, 1):
        meta = parse_name(Path(path).stem, pattern)
        try:
            r = analyze_image(path, px_per_mm=px_per_mm, params=params, meta=meta)
        except Exception as e:  # keep going on bad images
            progress(f"[{i}/{len(images)}] {Path(path).name}: FAILED ({e})")
            per_image.append({"image": Path(path).name, "error": str(e), **meta})
            continue
        df = r.capsules.copy()
        df.insert(0, "image", r.name)
        df.insert(1, "group", meta["group"])
        df.insert(2, "batch", meta["batch"])
        caps.append(df)
        per_image.append(r.summary(sf_threshold))
        if save_overlays:
            save_png(out / "overlays" / f"{Path(path).stem}_overlay.png", overlay(r))
        progress(f"[{i}/{len(images)}] {r.name}: {len(df)} capsules "
                 f"({len(r.isolated)} isolated), {r.scale.mean:.2f} px/mm, "
                 f"d = {df.eq_diameter_mm.mean():.3f} mm, SF = {r.isolated.SF.mean():.3f}")
    capsules = pd.concat(caps, ignore_index=True) if caps else pd.DataFrame()
    images_df = pd.DataFrame(per_image)
    sheets = {"Images": images_df.round(4), "Capsules": capsules.round(4)}
    report_txt = ""
    if len(capsules) and capsules.group.notna().any():
        batches = batch_table(capsules, sf_threshold)
        sheets["Batches"] = batches.round(4)
        if batches.group.nunique() >= 2:
            summ, pairs, report_txt = compare_groups(
                batches, ("eq_diameter_mm", "SF", f"pct_SF_below_{sf_threshold:g}", "aspect_ratio"))
            sheets["Group_summary"] = summ.round(5)
            sheets["Tukey_pairs"] = pairs.round(5)
            (out / "statistics.txt").write_text(report_txt, encoding="utf-8")
        fig = distribution_figure(capsules, "Size and sphericity by group", sf_threshold, "group")
        (out / "distributions.png").write_bytes(fig_to_png(fig))
    elif len(capsules):
        fig = distribution_figure(capsules, "", sf_threshold)
        (out / "distributions.png").write_bytes(fig_to_png(fig))
    circ = pixel_circularity_limit(capsules.diameter_px.median()) if len(capsules) else None
    to_excel(out / "results.xlsx", sheets, circ_limit=circ)
    capsules.to_csv(out / "capsules.csv", index=False)
    images_df.to_csv(out / "images.csv", index=False)
    return capsules, images_df, report_txt
