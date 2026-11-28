import numpy as np
import pandas as pd
import pytest

from capsule_analyzer import analyze_image, detect_scale
from capsule_analyzer.measure import pixel_circularity_limit
from capsule_analyzer.synthetic import make_image


def _match(result, truth, ppm):
    rows = []
    for _, r in result.capsules.iterrows():
        d = np.hypot(truth.x - r.x_px, truth.y - r.y_px)
        j = d.idxmin()
        if d[j] < 0.3 * truth.eq_diameter_mm[j] * ppm:
            rows.append((r.touching, r.eq_diameter_mm / truth.eq_diameter_mm[j] - 1,
                         r.SF - truth.SF[j]))
    return pd.DataFrame(rows, columns=["touching", "d_rel_err", "sf_err"])


@pytest.mark.parametrize("ppm", [8.0, 12.5, 25.0])
def test_scale_detection(ppm):
    img, _ = make_image(n=20, px_per_mm=ppm, size=(int(100 * ppm), int(80 * ppm)), seed=3)
    s = detect_scale(img)
    assert abs(s.mean / ppm - 1) < 0.005


@pytest.mark.parametrize("colour", [(20, 70, 105), (40, 40, 160), (30, 30, 30)])
def test_detection_size_and_shape(colour):
    ppm = 15.0
    img, truth = make_image(n=30, px_per_mm=ppm, size=(1500, 1200), capsule_bgr=colour, seed=7)
    r = analyze_image(img)
    m = _match(r, truth, ppm)
    assert len(r.capsules) == len(truth)
    assert len(m) == len(truth)
    assert abs(m.d_rel_err.mean()) < 0.02
    iso = m[~m.touching]
    assert np.abs(iso.sf_err).mean() < 0.02


def test_manual_scale_matches_auto():
    img, _ = make_image(n=15, px_per_mm=12.5, size=(1200, 900), seed=11)
    a = analyze_image(img)
    b = analyze_image(img, px_per_mm=12.5)
    assert abs(a.capsules.eq_diameter_mm.mean() - b.capsules.eq_diameter_mm.mean()) < 0.01


def test_touching_flagged():
    img, truth = make_image(n=20, px_per_mm=12.5, size=(1300, 1000), touching_pairs=5, seed=5)
    r = analyze_image(img)
    assert r.capsules.touching.sum() >= 2 * (truth.touching.sum() // 2) - 2


def test_circularity_limit_below_one():
    assert 0.85 < pixel_circularity_limit(50) < 0.92
    assert pixel_circularity_limit(200) > pixel_circularity_limit(50)


@pytest.mark.parametrize("angle", [-6.0, 3.0])
def test_rotated_grid(angle):
    import cv2
    img, _ = make_image(n=20, px_per_mm=12.5, size=(1300, 1000), seed=2)
    M = cv2.getRotationMatrix2D((650, 500), angle, 1.0)
    rot = cv2.warpAffine(img, M, (1300, 1000), borderMode=cv2.BORDER_REFLECT)
    s = detect_scale(rot)
    assert abs(s.mean / 12.5 - 1) < 0.005


def test_shape_descriptors_bounded():
    img, _ = make_image(n=20, px_per_mm=12.5, size=(1200, 900), seed=4)
    df = analyze_image(img).capsules
    assert (df.solidity <= 1).all() and (df.circularity <= 1).all()
    assert (df.SF >= 0).all() and (df.aspect_ratio >= 1).all()
