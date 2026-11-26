"""Synthetic test images: capsules of known size and shape on graph paper.

Used by the test-suite to verify scale detection, segmentation and the
size/shape metrics against ground truth, and handy for demonstrating the
tool without sharing real experimental photographs.
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd


def graph_paper(width: int, height: int, px_per_mm: float,
                line_bgr=(90, 150, 235), paper_bgr=(225, 228, 232),
                gradient: float = 0.12, rng=None) -> np.ndarray:
    rng = rng or np.random.default_rng(0)
    img = np.empty((height, width, 3), np.float32)
    img[:] = paper_bgr
    xs = np.arange(width)
    ys = np.arange(height)
    off_x, off_y = rng.uniform(0, 10 * px_per_mm, 2)
    for coords, axis, n in ((xs, 1, width), (ys, 0, height)):
        off = off_x if axis == 1 else off_y
        k = 0
        while True:
            pos = off + k * px_per_mm - 10 * px_per_mm
            if pos > n:
                break
            if pos >= 0:
                w = 1 if k % 5 else (2 if k % 10 else 3)
                alpha = 0.45 if k % 5 else (0.65 if k % 10 else 0.8)
                p0 = int(round(pos))
                sl = slice(p0, min(n, p0 + w))
                if axis == 1:
                    img[:, sl] = img[:, sl] * (1 - alpha) + np.array(line_bgr) * alpha
                else:
                    img[sl, :] = img[sl, :] * (1 - alpha) + np.array(line_bgr) * alpha
            k += 1
    # illumination gradient (vignetting-like)
    yy, xx = np.mgrid[0:height, 0:width]
    g = 1 - gradient * ((xx / width - 0.3) ** 2 + (yy / height - 0.7) ** 2)
    img *= g[..., None]
    return img


def make_image(n: int = 60, px_per_mm: float = 12.5, size=(1400, 1100),
               d_mean_mm: float = 4.0, d_sd_mm: float = 0.15,
               sf_max: float = 0.08, touching_pairs: int = 4,
               capsule_bgr=(20, 70, 105), shadow: bool = True, seed: int = 1):
    """Return (image_bgr_uint8, truth DataFrame).

    Truth columns: x, y, a_mm, b_mm (semi-axes), eq_diameter_mm, SF, touching.
    Capsules are ellipses with semi-axes a >= b; SF = (a - b) / (a + b).
    """
    rng = np.random.default_rng(seed)
    W, H = size
    img = graph_paper(W, H, px_per_mm, rng=rng)
    placed = []
    truth = []
    tries = 0
    margin = d_mean_mm * px_per_mm
    while len(placed) < n and tries < 20000:
        tries += 1
        d = max(0.5, rng.normal(d_mean_mm, d_sd_mm))
        sf = rng.uniform(0, sf_max)
        # eq. diameter d = 2 sqrt(a b); a = r (1+sf)/(1-sf) * b
        ratio = (1 + sf) / (1 - sf)
        b = d / 2 / np.sqrt(ratio)
        a = b * ratio
        x = rng.uniform(margin, W - margin)
        y = rng.uniform(margin, H - margin)
        rpx = a * px_per_mm
        if any((x - px) ** 2 + (y - py) ** 2 < (rpx + pr + 0.6 * d_mean_mm * px_per_mm) ** 2
               for px, py, pr in placed):
            continue
        placed.append((x, y, rpx))
        truth.append(dict(x=x, y=y, a_mm=a, b_mm=b, angle=rng.uniform(0, 180),
                          touching=False))
    # touching pairs: place a twin right next to some capsules
    for i in range(min(touching_pairs, len(truth))):
        t = truth[i]
        t["touching"] = True
        ang = rng.uniform(0, 2 * np.pi)
        dist = (t["a_mm"] + t["b_mm"]) * px_per_mm * 0.98
        x2, y2 = t["x"] + dist * np.cos(ang), t["y"] + dist * np.sin(ang)
        if not (margin < x2 < W - margin and margin < y2 < H - margin):
            t["touching"] = False
            continue
        clash = False
        for j, (px, py, pr) in enumerate(placed):
            if j != i and (x2 - px) ** 2 + (y2 - py) ** 2 < (pr + t["a_mm"] * px_per_mm * 1.6) ** 2:
                clash = True
        if clash:
            t["touching"] = False
            continue
        truth.append(dict(x=x2, y=y2, a_mm=t["b_mm"] * 1.0 + (t["a_mm"] - t["b_mm"]) * 0.2,
                          b_mm=t["b_mm"], angle=0.0, touching=True))
        placed.append((x2, y2, t["a_mm"] * px_per_mm))
    # draw shadows first, then capsules with simple shading and a highlight
    if shadow:
        sh = np.zeros((H, W), np.float32)
        for t in truth:
            cv2.ellipse(sh, (int(t["x"] + 0.12 * t["a_mm"] * px_per_mm),
                             int(t["y"] + 0.25 * t["a_mm"] * px_per_mm)),
                        (int(t["a_mm"] * px_per_mm), int(t["b_mm"] * px_per_mm)),
                        t["angle"], 0, 360, 1.0, -1)
        sh = cv2.GaussianBlur(sh, (0, 0), 0.25 * d_mean_mm * px_per_mm)
        img *= (1 - 0.3 * sh)[..., None]
    for t in truth:
        m = np.zeros((H, W), np.uint8)
        center = (t["x"], t["y"])
        axes = (t["a_mm"] * px_per_mm, t["b_mm"] * px_per_mm)
        cv2.ellipse(m, ((center[0], center[1]), (2 * axes[0], 2 * axes[1]), t["angle"]), 1, -1)
        yy, xx = np.nonzero(m)
        t["drawn_area_px"] = len(yy)
        rr = np.sqrt((xx - t["x"]) ** 2 + (yy - t["y"]) ** 2) / max(axes)
        shade = (0.75 + 0.35 * (1 - rr ** 2))[:, None]
        img[yy, xx] = np.array(capsule_bgr, np.float32) * shade
        cv2.circle(img, (int(t["x"] - 0.3 * axes[0]), int(t["y"] - 0.3 * axes[1])),
                   max(1, int(0.08 * axes[1])), (235, 240, 245), -1)
    noise = rng.normal(0, 2.0, img.shape)
    out = np.clip(img + noise, 0, 255).astype(np.uint8)
    df = pd.DataFrame(truth)
    df["eq_diameter_analytic_mm"] = 2 * np.sqrt(df.a_mm * df.b_mm)
    # ground truth from the rasterised ellipse (removes drawing bias)
    df["eq_diameter_mm"] = np.sqrt(4 * df.drawn_area_px / np.pi) / px_per_mm
    df["SF"] = (df.a_mm - df.b_mm) / (df.a_mm + df.b_mm)
    return out, df
