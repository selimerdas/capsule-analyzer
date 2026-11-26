"""Automatic image-scale (px/mm) detection from millimetre graph paper.

The graph-paper grid is periodic: thin 1 mm lines, thicker 5 mm and 10 mm
lines.  We enhance thin dark lines with a morphological black-hat filter,
project the result onto the x and y axes inside image tiles and look for the
period that best explains a 1/5/10 mm comb in the power spectrum.

Because the camera is rarely perfectly perpendicular, the scale may vary
slightly across the image.  Tile-wise estimates are combined into a planar
scale model ``s(x, y) = a + b*x + c*y`` (px/mm).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class ScaleModel:
    """Spatially varying image scale in pixels per millimetre."""

    coef: np.ndarray  # (a, b, c) for s = a + b*x + c*y
    method: str = "auto"
    samples: list = field(default_factory=list)  # (x, y, px_per_mm, axis)
    angle_deg: float = 0.0  # grid rotation relative to image axes

    @classmethod
    def constant(cls, px_per_mm: float, method: str = "manual") -> "ScaleModel":
        return cls(np.array([float(px_per_mm), 0.0, 0.0]), method=method)

    def at(self, x: float, y: float) -> float:
        a, b, c = self.coef
        return float(a + b * x + c * y)

    @property
    def mean(self) -> float:
        if self.samples:
            return float(np.mean([self.at(s[0], s[1]) for s in self.samples]))
        return float(self.coef[0])

    def range(self, shape) -> tuple[float, float]:
        h, w = shape[:2]
        vals = [self.at(x, y) for x in (0, w) for y in (0, h)]
        return min(vals), max(vals)


def line_response(img_bgr: np.ndarray, line_width_px: int = 9) -> np.ndarray:
    """Enhance thin dark lines (grid) of any colour."""
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (line_width_px, line_width_px))
    resp = np.zeros(img_bgr.shape[:2], np.float32)
    for ch in cv2.split(img_bgr):
        bh = cv2.morphologyEx(ch, cv2.MORPH_BLACKHAT, k).astype(np.float32)
        resp = np.maximum(resp, bh)
    return resp


def _spectrum(profile: np.ndarray, nfft: int = 1 << 16):
    p = profile - profile.mean()
    p = p * np.hanning(len(p))
    F = np.abs(np.fft.rfft(p, nfft))
    f = np.fft.rfftfreq(nfft)
    return f, F


def _interp(f, F, q):
    return np.interp(q, f, F)


def estimate_period(profile: np.ndarray, pmin: float = 4.0, pmax: float = 80.0):
    """Return (period_px_of_1mm, confidence) for a 1-D grid profile.

    Candidate periods P are scored with a comb: graph paper has energy at
    k / (10 P) for k = 1..10 (10 mm lines and their harmonics), with
    the 1 mm (k = 10), 5 mm (k = 2) and 10 mm (k = 1) components dominant.
    """
    n = len(profile)
    if n < 6 * pmin or not np.isfinite(profile).all() or profile.std() == 0:
        return None, 0.0
    pmax = min(pmax, n / 6)
    f, F = _spectrum(profile)
    noise = np.median(F[(f > 1 / pmax / 10) & (f < 0.5)]) + 1e-9
    cands = np.exp(np.linspace(np.log(pmin), np.log(pmax), 1500))
    scores = []
    for P in cands:
        ks = np.array([1, 2, 10])
        q = ks / (10 * P)
        if q.max() >= 0.5:
            scores.append(0)
            continue
        v = _interp(f, F, q) / noise
        # odd harmonics of the 10 mm period between 1 and 5 mm lines are weaker
        # but present; penalise candidates where the 1 mm peak is missing
        scores.append(np.sqrt(v[0] * v[1]) * 0.5 + v[2])
    scores = np.array(scores)
    i = int(np.argmax(scores))
    P0 = cands[i]
    # refine on the 1 mm peak (or 5 mm peak/5 when 1 mm too weak)
    best = None
    for k, mult in ((10, 1.0), (2, 5.0)):
        fq = k / (10 * P0)
        m = (f > fq * 0.97) & (f < fq * 1.03)
        if not m.any():
            continue
        j = np.argmax(np.where(m, F, 0))
        if 0 < j < len(F) - 1:
            y0, y1, y2 = F[j - 1], F[j], F[j + 1]
            d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if (y0 - 2 * y1 + y2) != 0 else 0
            fr = f[j] + d * (f[1] - f[0])
        else:
            fr = f[j]
        snr = F[j] / noise
        if k == 10:
            P1 = 1.0 / fr
        else:
            P1 = (1.0 / fr) / 5.0
        if best is None or snr > best[1] * 1.5:
            best = (P1, snr)
    if best is None:
        return None, 0.0
    P1, snr = best
    # Harmonic ambiguity (thin lines at high resolution have strong harmonics,
    # thick 5/10 mm lines dominate at low resolution).  The true 1 mm period c
    # is the candidate at which the profile repeats (high autocorrelation at
    # lag c) while it does NOT repeat at half-way lags 0.5c and 1.5c.
    p = profile.astype(float) - profile.mean()
    nf = 1 << int(np.ceil(np.log2(2 * len(p))))
    ac = np.fft.irfft(np.abs(np.fft.rfft(p, nf)) ** 2)[:len(p)]
    if ac[0] > 0:
        ac = ac / ac[0]

        def r(lag):
            lo, hi = max(0, int(np.floor(lag - 0.5))), min(len(ac) - 1, int(np.ceil(lag + 0.5)))
            seg_ = ac[lo:hi + 1]
            return float(seg_.max()) if seg_.size else 0.0

        best_c, best_contrast = None, 0.05
        for m in (1, 2, 2.5, 5, 10):
            c = P1 * m
            if 1.5 * c >= len(p) / 2 or c > pmax:
                break
            contrast = r(c) - max(r(0.5 * c), r(1.5 * c))
            if contrast > best_contrast:
                best_c, best_contrast = c, contrast
                break  # smallest self-similar candidate
        if best_c is not None:
            P1 = best_c
    if not np.isfinite(P1):
        return None, 0.0
    return float(P1), float(snr)


def grid_angle(resp: np.ndarray, max_deg: float = 12.0) -> float:
    """Rotation (deg) that aligns grid lines with the image axes."""
    f = max(1, int(round(max(resp.shape) / 800)))
    small = cv2.resize(resp, (resp.shape[1] // f, resp.shape[0] // f), interpolation=cv2.INTER_AREA)
    h, w = small.shape
    c = (w / 2, h / 2)
    # crop to a centred square region that stays inside the image after rotation
    m = int(min(h, w) * 0.35)

    def sharp(a):
        M = cv2.getRotationMatrix2D(c, a, 1.0)
        r = cv2.warpAffine(small, M, (w, h), flags=cv2.INTER_LINEAR)
        r = r[int(c[1]) - m:int(c[1]) + m, int(c[0]) - m:int(c[0]) + m]
        return r.mean(0).var() + r.mean(1).var()

    coarse = np.arange(-max_deg, max_deg + 0.01, 0.5)
    v = [sharp(a) for a in coarse]
    a0 = coarse[int(np.argmax(v))]
    fine = np.arange(a0 - 0.5, a0 + 0.51, 0.05)
    v = [sharp(a) for a in fine]
    return float(fine[int(np.argmax(v))])


def detect_scale(img_bgr: np.ndarray, object_mask: np.ndarray | None = None,
                 tiles: int = 3, min_conf: float = 8.0,
                 angle: float | None = None) -> ScaleModel:
    """Detect px/mm from graph paper visible in the image.

    object_mask: optional boolean mask of capsules to ignore.
    """
    h, w = img_bgr.shape[:2]
    lw = max(5, int(round(min(h, w) / 150)) | 1)
    resp = line_response(img_bgr, lw)
    if angle is None:
        angle = grid_angle(resp)   # estimated on the full, unmasked response
    if object_mask is not None:
        dil = cv2.dilate(object_mask.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        resp = resp.copy()
        resp[dil] = 0
    Minv = None
    if abs(angle) > 0.1:
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        resp = cv2.warpAffine(resp, M, (w, h), flags=cv2.INTER_LINEAR)
        Minv = cv2.invertAffineTransform(M)
    samples = []
    ys = np.linspace(0, h, tiles + 1).astype(int)
    xs = np.linspace(0, w, tiles + 1).astype(int)
    for i in range(tiles):
        for j in range(tiles):
            sub = resp[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            if sub.size == 0:
                continue
            valid = sub > 0
            if valid.mean() < 0.25:
                continue
            cx, cy = (xs[j] + xs[j + 1]) / 2, (ys[i] + ys[i + 1]) / 2
            if Minv is not None:
                cx, cy = Minv @ np.array([cx, cy, 1.0])
            for axis in (0, 1):  # 0: profile along x (vertical lines)
                prof = sub.mean(axis=axis)
                P, conf = estimate_period(prof)
                if P and np.isfinite(P) and conf >= min_conf:
                    samples.append((cx, cy, P, axis, conf))
    if not samples:
        # whole-image fallback
        for axis in (0, 1):
            P, conf = estimate_period(resp.mean(axis=axis))
            if P:
                samples.append((w / 2, h / 2, P, axis, conf))
    if not samples:
        raise RuntimeError("Graph-paper grid not found; pass px_per_mm manually.")
    samples = [s for s in samples if np.isfinite(s[2])]
    if not samples:
        raise RuntimeError("Graph-paper grid not found; pass px_per_mm manually.")
    arr = np.array([s[:3] for s in samples])
    # consensus: the estimate supported by most tiles (others are usually
    # harmonic confusions, e.g. 0.5x or 2x the true period)
    P = arr[:, 2]
    support = [(np.abs(P / p - 1) < 0.06).sum() for p in P]
    ref = np.median(P[np.abs(P / P[int(np.argmax(support))] - 1) < 0.06])
    keep = np.abs(P / ref - 1) < 0.06
    arr = arr[keep]
    samples = [s for s, k in zip(samples, keep) if k]
    if len(arr) >= 4 and np.ptp(arr[:, 0]) > 0 and np.ptp(arr[:, 1]) > 0:
        A = np.c_[np.ones(len(arr)), arr[:, 0], arr[:, 1]]
        coef, *_ = np.linalg.lstsq(A, arr[:, 2], rcond=None)
        # guard against wild extrapolation: limit variation to +-8 % over image
        corners = [coef @ [1, x, y] for x in (0, w) for y in (0, h)]
        if max(corners) / min(corners) > 1.16:
            coef = np.array([np.median(arr[:, 2]), 0, 0])
    else:
        coef = np.array([np.median(arr[:, 2]), 0, 0])
    model = ScaleModel(coef=np.asarray(coef, float), method="auto-grid",
                       samples=[(s[0], s[1], s[2], s[3]) for s in samples])
    model.angle_deg = angle
    return model
