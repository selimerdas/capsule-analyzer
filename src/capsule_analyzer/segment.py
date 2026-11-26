"""Capsule segmentation on graph paper.

Strategy
--------
1. Remove the thin grid lines with a median filter (lines are a few px wide,
   capsules are tens of px wide).
2. Estimate the paper colour and compute every pixel's colour distance to it
   in CIELAB; capsules of any colour stand out from the paper.
3. Otsu threshold + morphological clean-up -> binary mask.
4. Estimate the typical single-capsule area from compact, isolated blobs.
5. Split clusters of touching capsules into the expected number of objects
   (distance-transform watershed, falling back to k-means on pixel
   coordinates when the watershed is unbalanced).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import threshold_multiotsu, threshold_otsu
from skimage.measure import label, regionprops
from skimage.segmentation import watershed


@dataclass
class SegParams:
    threshold: float | None = None   # manual threshold on colour projection (CIELAB units)
    min_diameter_mm: float = 0.3
    max_diameter_mm: float | None = None
    split_touching: bool = True
    min_solidity_single: float = 0.80  # below -> irregular object (excluded)
    exclude_edge: bool = True


@dataclass
class Segmentation:
    labels: np.ndarray        # int32 label image, 0 = background
    info: dict                # label -> dict(touching, cluster_id)
    mask: np.ndarray          # binary foreground mask
    distance: np.ndarray      # colour-distance image used for thresholding
    threshold: float
    typical_area_px: float
    rejected: dict            # reason -> count


def _odd(n: float, minimum: int = 3) -> int:
    n = max(minimum, int(round(n)))
    return n if n % 2 else n + 1


def colour_distance(img_bgr: np.ndarray, px_per_mm: float) -> np.ndarray:
    """Object score (0-255): darkness relative to the *local* paper brightness,
    boosted by colour (chroma) difference from the paper.

    Local background brightness is estimated by normalised convolution over
    pixels that look like paper, which compensates uneven lighting and
    photographer shadows, while the darkness criterion ignores the weak,
    grey cast shadows of the capsules themselves.
    """
    k = min(_odd(0.55 * px_per_mm, 7), 31)
    smooth = cv2.medianBlur(img_bgr, k)
    lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    p95 = np.percentile(L, 95)
    bright = L >= np.percentile(L, 70)
    a0, b0 = np.median(A[bright]), np.median(B[bright])
    chroma = np.sqrt((A - a0) ** 2 + (B - b0) ** 2)
    paper = ((chroma < 8) & (L > 0.45 * p95)).astype(np.float32)
    # normalised convolution on a reduced image for speed
    f = max(1, int(round(px_per_mm / 4)))
    Ls, Ws = (L * paper)[::f, ::f], paper[::f, ::f]
    sig = max(2.0, 3.0 * px_per_mm / f)
    num = cv2.GaussianBlur(Ls, (0, 0), sig)
    den = cv2.GaussianBlur(Ws, (0, 0), sig)
    Lbg = np.where(den > 1e-3, num / np.maximum(den, 1e-6), np.median(L[paper > 0]) if paper.any() else p95)
    Lbg = cv2.resize(Lbg.astype(np.float32), (L.shape[1], L.shape[0]), interpolation=cv2.INTER_LINEAR)
    dark = np.clip(1.0 - L / np.maximum(Lbg, 1.0), 0, 1)
    # dominant object hue: direction of strongly coloured pixels in (a, b)
    va, vb = A - a0, B - b0
    strong = chroma > max(12.0, np.percentile(chroma, 90))
    if strong.sum() > 50:
        ang = np.arctan2(vb[strong], va[strong])
        hist, edges = np.histogram(ang, bins=72, range=(-np.pi, np.pi))
        hist = np.convolve(np.r_[hist[-2:], hist, hist[:2]], np.ones(5), "valid")
        th = edges[int(np.argmax(hist))] + np.pi / 72
        ux, uy = np.cos(th), np.sin(th)
    else:  # grey objects: fall back to darkness only
        ux = uy = 0.0
    proj = va * ux + vb * uy           # colour component along object hue
    # pixels that are achromatic or roughly in the object hue may be objects
    # when dark; strongly different hues (e.g. pen marks) may not
    hue_ok = ((chroma < 6) | (proj > 0.5 * chroma)).astype(np.float32)
    return np.stack([proj, dark, hue_ok], -1)


def object_mask(features: np.ndarray, threshold: float | None = None,
                dark_threshold: float = 0.55) -> tuple[np.ndarray, float]:
    """Binary object mask from (hue projection, darkness) features."""
    proj, dark, hue_ok = features[..., 0], features[..., 1], features[..., 2] > 0
    pos = proj[proj > 0]
    if threshold is None:
        if pos.size > 300:
            try:   # paper / (shadows, grid lines) / capsules
                threshold = float(threshold_multiotsu(pos[::4], classes=3)[1])
            except ValueError:
                threshold = float(threshold_otsu(pos[::4]))
        else:
            threshold = 15.0
        threshold = float(np.clip(threshold, 8.0, 60.0))
    m = (proj > threshold) | ((dark > dark_threshold) & hue_ok)
    return m, threshold


def _fill_small_holes(m: np.ndarray, max_area: float) -> np.ndarray:
    """Fill holes (e.g. specular highlights) smaller than max_area px, but never
    large enclosed areas such as grid squares or the inside of a ring of capsules."""
    m = m.astype(bool)
    holes, n = ndi.label(~m)
    if n == 0:
        return m.astype(np.uint8)
    sizes = np.bincount(holes.ravel())
    border = np.unique(np.r_[holes[0], holes[-1], holes[:, 0], holes[:, -1]])
    small = sizes < max_area
    small[0] = False
    small[border] = False
    return (m | small[holes]).astype(np.uint8)


def _clean(mask: np.ndarray, px_per_mm: float) -> np.ndarray:
    # opening radius ~0.25 mm removes grid-line remnants and line crossings
    r = max(2, int(round(0.25 * px_per_mm)))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    hole_max = np.pi / 4 * (1.5 * px_per_mm) ** 2   # holes smaller than a 1.5 mm disc
    m = mask.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, se)
    m = _fill_small_holes(m, hole_max)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, se)
    m = _fill_small_holes(m, hole_max)
    r2 = max(1, int(round(0.3 * px_per_mm)))
    se2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r2 + 1, 2 * r2 + 1))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, se2)
    return m.astype(bool)


def _typical_area(props) -> float:
    areas = np.array([p.area for p in props])
    if len(areas) == 0:
        return 0.0
    # ignore small debris (e.g. grid-line crossings) that can outnumber capsules
    big = areas[areas >= 0.2 * np.percentile(areas, 95)]
    med = np.median(big)
    good = [p.area for p in props
            if 0.5 * med < p.area < 1.5 * med and p.solidity > 0.93]
    if len(good) >= 3:
        return float(np.median(good))
    return float(med)


def _split_component(sub: np.ndarray, n: int, r_typ: float) -> np.ndarray:
    """Split a boolean component mask into n labelled parts (1..n)."""
    dist = ndi.distance_transform_edt(sub)
    pk = peak_local_max(dist, min_distance=max(2, int(0.5 * r_typ)),
                        num_peaks=n, labels=sub.astype(int), exclude_border=False)
    out = None
    if len(pk) == n:
        markers = np.zeros(sub.shape, int)
        for i, (y, x) in enumerate(pk, 1):
            markers[y, x] = i
        ws = watershed(-dist, markers, mask=sub)
        areas = np.bincount(ws.ravel())[1:]
        if len(areas) == n and areas.min() > 0.45 * areas.mean():
            out = ws
    if out is None:
        yy, xx = np.nonzero(sub)
        pts = np.c_[yy, xx].astype(np.float32)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.1)
        _, kl, _ = cv2.kmeans(pts, n, None, crit, 10, cv2.KMEANS_PP_CENTERS)
        out = np.zeros(sub.shape, int)
        out[yy, xx] = kl.ravel() + 1
    return out


def segment(img_bgr: np.ndarray, px_per_mm: float,
            params: SegParams | None = None) -> Segmentation:
    params = params or SegParams()
    h, w = img_bgr.shape[:2]
    feats = colour_distance(img_bgr, px_per_mm)
    raw, thr = object_mask(feats, params.threshold)
    dist = feats[..., 0]
    mask = _clean(raw, px_per_mm)
    comp = label(mask)
    props = regionprops(comp)
    rejected = {"too_small": 0, "too_large": 0, "irregular": 0, "edge": 0}

    min_area = np.pi / 4 * (params.min_diameter_mm * px_per_mm) ** 2
    props = [p for p in props if p.area >= min_area]
    a_typ = _typical_area(props)
    # second pass: remove thin appendages (grid-line fragments, shadow slivers)
    # narrower than ~25 % of the typical capsule diameter
    if a_typ:
        r_open = max(1, int(round(0.12 * np.sqrt(4 * a_typ / np.pi))))
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_open + 1, 2 * r_open + 1))
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, se).astype(bool)
        comp = label(mask)
        props = [p for p in regionprops(comp) if p.area >= min_area]
        a_typ = _typical_area(props)
    r_typ = np.sqrt(a_typ / np.pi) if a_typ else 5

    labels = np.zeros((h, w), np.int32)
    info = {}
    nxt = 1
    for p in props:
        sl = p.slice
        sub = (comp[sl] == p.label)
        n = int(round(p.area / a_typ)) if a_typ else 1
        if n <= 1:
            if p.area < 0.35 * a_typ:
                rejected["too_small"] += 1
                continue
            if p.solidity < params.min_solidity_single:
                rejected["irregular"] += 1
                continue
            labels[sl][sub] = nxt
            info[nxt] = {"touching": False, "cluster": p.label}
            nxt += 1
            continue
        if not params.split_touching or n > 40:
            rejected["too_large"] += 1
            continue
        parts = _split_component(sub, n, r_typ)
        for k in range(1, parts.max() + 1):
            pm = parts == k
            if pm.sum() < 0.35 * a_typ:
                continue
            labels[sl][pm] = nxt
            info[nxt] = {"touching": True, "cluster": p.label}
            nxt += 1

    # edge & size filters
    if params.exclude_edge or params.max_diameter_mm:
        border = np.zeros((h, w), bool)
        border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
        edge_labels = set(np.unique(labels[border])) - {0}
        for lb in list(info):
            if params.exclude_edge and lb in edge_labels:
                labels[labels == lb] = 0
                info.pop(lb)
                rejected["edge"] += 1
    if params.max_diameter_mm:
        max_area = np.pi / 4 * (params.max_diameter_mm * px_per_mm) ** 2
        for p in regionprops(labels):
            if p.area > max_area:
                labels[labels == p.label] = 0
                info.pop(p.label, None)
                rejected["too_large"] += 1

    return Segmentation(labels=labels, info=info, mask=mask, distance=dist,
                        threshold=thr, typical_area_px=a_typ, rejected=rejected)
