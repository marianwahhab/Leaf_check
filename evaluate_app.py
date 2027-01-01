"""Extra checks on the finished system, on test photos only. Writes results/app_metrics.json.

    python scripts/evaluate_app.py        (needs data/cache.npy from prepare_data.py)

1. Accuracy of the Predictor the app uses (it averages the photo with its mirror image).
2. SIFT on real pairs: two different photos of one leaf. The notebook tests edited copies.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from plantpr import classical as cl
from plantpr.data import load_splits
from plantpr.labels import CLASSES, NAMES
from plantpr.model import Predictor

df, x, predict = load_splits(), np.load(ROOT / "data/cache.npy", mmap_mode="r"), Predictor()
test = df[df.split == "test"]
crop = np.array([c[1] for c in CLASSES]); healthy = np.array([c[2] == "Healthy" for c in CLASSES])
out = {}
for source in ("field", "outside"):
    rows = test[test.source == source]
    r = [predict(np.array(x[i]), heatmap=False) for i in rows.index]
    sure = np.array([q["sure"] for q in r])
    if source == "outside":
        out["unknown_crops"] = dict(n=len(rows), said_not_sure=int((~sure).sum()))
        continue
    y, p = rows.label.to_numpy(), np.array([q["index"] for q in r])
    top3 = np.array([t in np.argsort(-q["probs"])[:3] for t, q in zip(y, r)])
    out["field"] = dict(n=len(y), correct=int((y == p).sum()), top3=int(top3.sum()),
                        right_crop=int((crop[y] == crop[p]).sum()),
                        healthy_vs_sick=int((healthy[y] == healthy[p]).sum()),
                        answered=int(sure.sum()), answered_correct=int((sure & (y == p)).sum()))
    pairs = [f"{NAMES[a]} -> {NAMES[b]}" for a, b in zip(y, p) if a != b]
    out["top_mistakes"] = sorted(((pairs.count(k), k) for k in set(pairs)), reverse=True)[:5]

lab = test[test.source == "lab"]
leaves = sorted(k for k, n in lab.leaf.value_counts().items() if n > 1)
rng = np.random.default_rng(42)
hits = 0
for k in rng.choice(np.array(leaves, dtype=object), 60, replace=False):
    a, b = rng.choice(lab.index[lab.leaf == k], 2, replace=False)
    hits += cl.sift_match(cl.fit_size(np.array(x[a]), 480), cl.fit_size(np.array(x[b]), 480))[2] >= 12
out["sift_real_pairs"] = dict(n=60, accepted=int(hits))
(ROOT / "results/app_metrics.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
