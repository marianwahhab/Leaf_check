"""Course techniques applied to a leaf photo: edges, template matching, SIFT, 1-D matching.

Nothing here is learned. These functions describe what can be seen; the CNN makes the diagnosis.
"""
import cv2
import numpy as np


def fit_size(rgb, side=512):
    s = side / max(rgb.shape[:2])
    return cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)


# ---------------------------------------------------------------- segmentation and edges
def greenness(rgb):
    """255 minus the a* channel of Lab: high on green tissue, low on brown or grey tissue.

    Veins stay green, so they barely show here, while they are strong in plain brightness.
    """
    return cv2.GaussianBlur(255 - cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 1], (0, 0), 1.2)


def leaf_mask(rgb):
    """Leaf = the largest yellow-green-brown region (Otsu on Lab b*), holes filled.

    b* separates tissue from a grey background and, unlike saturation, ignores dark shadows.
    """
    b = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 2], (7, 7), 0)
    _, m = cv2.threshold(b, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    if contours:
        cv2.drawContours(out, [max(contours, key=cv2.contourArea)], -1, 255, -1)
    return out


def canny_edges(rgb, sigma=1.4):
    """Canny with thresholds taken from the image's own median brightness."""
    g = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (0, 0), sigma)
    med = float(np.median(g))
    return cv2.Canny(g, int(max(0, .5 * med)), int(min(255, 1.1 * med)))


def damage_map(rgb, mask):
    """Leaf pixels that have lost their green (a* near or above neutral in Lab colour). Returns (map, share of leaf)."""
    a = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, 1]
    d = ((a >= 125) & (cv2.erode(mask, np.ones((5, 5), np.uint8)) > 0)).astype(np.uint8) * 255
    d = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return d, float((d > 0).sum() / max(1, (mask > 0).sum()))


# ---------------------------------------------------------------- 2-D template matching
def spot_template(radius):
    """Synthetic lesion: a dark disc on a lighter surround."""
    r = int(np.ceil(radius * 2.2))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    dist = np.sqrt(xx**2 + yy**2)
    return (200 - 120 / (1 + np.exp((dist - radius) * 2.5 / max(1, radius / 3)))).astype(np.uint8)


def find_spots(rgb, mask, radii=(4, 6, 9, 13), threshold=.65, min_drop=7):
    """Normalised cross-correlation at several scales, then non-maximum suppression."""
    g = greenness(rgb)
    inside = cv2.erode(mask, np.ones((9, 9), np.uint8))
    boxes, scores, found = [], [], []
    for rad in radii:
        t = spot_template(rad)
        ncc = cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED)
        half = t.shape[0] // 2
        peak = (ncc == cv2.dilate(ncc, np.ones((2 * rad + 1, 2 * rad + 1)))) & (ncc >= threshold)
        for y, x in zip(*np.nonzero(peak)):
            cy, cx = y + half, x + half
            patch = g[y:y + t.shape[0], x:x + t.shape[1]]
            ring = np.r_[patch[0], patch[-1], patch[:, 0], patch[:, -1]]
            deep = float(np.median(ring)) - float(patch[half - 1:half + 2, half - 1:half + 2].mean())
            if inside[cy, cx] and deep >= min_drop:         # NCC ignores depth, so check it
                boxes.append([int(cx - rad), int(cy - rad), 2 * rad, 2 * rad])
                scores.append(float(ncc[y, x])); found.append((int(cx), int(cy), rad))
    keep = cv2.dnn.NMSBoxes(boxes, scores, threshold, .2) if boxes else []
    return [(*found[i], scores[i]) for i in np.array(keep).flatten()]


# ---------------------------------------------------------------- SIFT
def sift_match(rgb_a, rgb_b, ratio=.75):
    """SIFT + Lowe ratio test + RANSAC. Returns (drawing, good matches, geometric inliers)."""
    sift = cv2.SIFT_create(1500)
    (ka, da), (kb, db) = (sift.detectAndCompute(cv2.cvtColor(i, cv2.COLOR_RGB2GRAY), None)
                          for i in (rgb_a, rgb_b))
    good, inl = [], None
    if da is not None and db is not None and len(ka) > 1 and len(kb) > 1:
        pairs = cv2.BFMatcher().knnMatch(da, db, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < ratio * p[1].distance]
        if len(good) >= 4:
            src = np.float32([ka[m.queryIdx].pt for m in good])
            dst = np.float32([kb[m.trainIdx].pt for m in good])
            _, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=5)
    n_in = int(inl.sum()) if inl is not None else 0
    shown = [m for m, k in zip(good, inl.ravel()) if k] if n_in else good
    img = cv2.drawMatches(rgb_a, ka, rgb_b, kb, shown[:80], None, matchColor=(230, 60, 40),
                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    return img, len(good), n_in


# ---------------------------------------------------------------- 1-D series template matching
def scan_series(rgb, mask, turns=(.25, .4, .55, .7, .85), n=512):
    """Read greenness along closed rings inside the leaf, like a scanner arm going round.

    Each ring is the leaf outline pulled towards the centre. The result is one ordered
    series per ring, which is what the 1-D matcher needs.
    """
    g = greenness(rgb)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return []
    c = max(contours, key=cv2.contourArea)[:, 0].astype(np.float32)
    step = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    s = np.linspace(0, step[-1], n, endpoint=False)
    ring = np.stack([np.interp(s, step, c[:, k]) for k in (0, 1)], 1)
    centre = ring.mean(0)
    out = []
    for f in turns:
        p = (centre + f * (ring - centre)).astype(np.float32)
        v = cv2.remap(g, p[None, :, 0], p[None, :, 1], cv2.INTER_LINEAR)[0].astype(np.float32)
        out.append((f, p, v))
    return out


def dip_template(width):
    """Target pattern: greenness falls, stays low, recovers (the scan crossing a lesion)."""
    t = np.linspace(-2, 2, 4 * width)
    return -1 / (1 + np.exp((np.abs(t) - 1) * 6))


def match_series(series, widths=(5, 8, 12, 18), threshold=.8, min_drop=7):
    """Slide the dip along a series with normalised cross-correlation.

    NCC ignores amplitude, so a match must also be at least min_drop levels deep.
    Returns a list of (centre, width, ncc), best first, without overlaps.
    """
    n, hits = len(series), []
    for w in widths:
        t = dip_template(w)
        t = (t - t.mean()) / t.std()
        ext = np.r_[series, series[:len(t)]]                 # the ring is closed
        win = np.lib.stride_tricks.sliding_window_view(ext, len(t))[:n]
        ncc = ((win - win.mean(1, keepdims=True)) @ t) / (len(t) * win.std(1) + 1e-6)
        drop = np.r_[[np.median(np.r_[x[:w], x[-w:]]) - np.median(x[w + w // 2:-(w + w // 2)]) for x in win]]
        for i in np.nonzero((ncc >= threshold) & (drop >= min_drop))[0]:
            hits.append(((i + len(t) // 2) % n, w, float(ncc[i])))
    hits.sort(key=lambda h: -h[2])
    keep = []
    for h in hits:
        if all(min(abs(h[0] - k[0]), n - abs(h[0] - k[0])) > h[1] + k[1] for k in keep):
            keep.append(h)
    return keep


# ---------------------------------------------------------------- hand-made features for the SVM
def hand_features(rgb):
    """Colour histogram + HOG: the classical baseline's description of a photo."""
    img = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [16, 6, 4], [0, 180, 0, 256, 0, 256]).ravel()
    hog = cv2.HOGDescriptor((128, 128), (32, 32), (16, 16), (16, 16), 9)
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return np.r_[np.sqrt(hist / hist.sum()), hog.compute(g).ravel() / 4].astype(np.float32)
