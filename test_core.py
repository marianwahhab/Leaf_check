"""Quick checks that need no dataset.  Run:  python -m pytest tests"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plantpr import classical as cl
from plantpr.labels import CLASSES, PLANTDOC, SIGNS


def fake_leaf(spots):
    img = np.full((320, 320, 3), 150, np.uint8)
    cv2.ellipse(img, (160, 160), (120, 85), 0, 0, 360, (70, 140, 50), -1)
    for x, y in spots:
        cv2.circle(img, (x, y), 7, (110, 70, 45), -1)
    return img


def test_labels_line_up():
    assert len(CLASSES) == len(SIGNS) == 15
    assert max(PLANTDOC.values()) < 15


def test_mask_covers_the_leaf():
    m = cl.leaf_mask(fake_leaf([]))
    assert abs((m > 0).sum() / (np.pi * 120 * 85) - 1) < .1


def test_template_matching_finds_every_spot():
    spots = [(110, 150), (160, 200), (210, 140)]
    img = fake_leaf(spots)
    found = cl.find_spots(img, cl.leaf_mask(img))
    for x, y in spots:
        assert any(abs(x - f[0]) < 5 and abs(y - f[1]) < 5 for f in found)
    clean = fake_leaf([])
    assert not cl.find_spots(clean, cl.leaf_mask(clean))


def test_series_matching_finds_planted_dips():
    s = np.full(512, 160, np.float32)
    for c in (100, 300):
        s[c - 8:c + 8] -= 25
    hits = sorted(h[0] for h in cl.match_series(cv2.GaussianBlur(s[None], (0, 0), 1.5)[0]))
    assert len(hits) == 2 and abs(hits[0] - 100) < 5 and abs(hits[1] - 300) < 5
    assert cl.match_series(np.full(512, 160, np.float32)) == []


def test_sift_accepts_a_rotated_copy_and_rejects_noise():
    rng = np.random.default_rng(0)
    a = cv2.GaussianBlur(rng.integers(0, 256, (300, 300, 3), np.uint8), (0, 0), 3)
    a = cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX)
    b = cv2.warpAffine(a, cv2.getRotationMatrix2D((150, 150), 30, 1), (300, 300))
    c = cv2.normalize(cv2.GaussianBlur(rng.integers(0, 256, (300, 300, 3), np.uint8), (0, 0), 3), None, 0, 255, cv2.NORM_MINMAX)
    assert cl.sift_match(a, b)[2] >= 12 > cl.sift_match(a, c)[2]
