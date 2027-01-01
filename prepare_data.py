"""Build data/splits.csv and data/cache.npy from the two public datasets.

    python scripts/prepare_data.py --plantvillage PATH --plantdoc PATH

Lab photos (PlantVillage) are split 70/15/15 BY LEAF: every photo of one physical leaf
lands in the same split. Field photos (PlantDoc) keep their published test set; 15% of
the published training photos become our validation set.
"""
import argparse, hashlib, json, sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from plantpr.labels import FOLDERS, PLANTDOC

SEED, SIZE, CAP = 42, 224, 800          # CAP = most training photos kept per lab class
OUTSIDE = ["Apple leaf", "grape leaf"]  # crops the model does not know


def dhash(img):
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (17, 16), interpolation=cv2.INTER_AREA)
    return np.packbits(g[:, 1:] > g[:, :-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plantvillage", required=True, type=Path)
    ap.add_argument("--plantdoc", required=True, type=Path)
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)

    leaf_map = json.loads((a.plantvillage / "leaf-map.json").read_text())
    rows, mapped = [], 0
    for y, folder in enumerate(FOLDERS):
        groups = {}
        for p in sorted((a.plantvillage / "raw/color" / folder).iterdir()):
            key = p.stem.split("___")[-1].lower().strip()
            ids = [v for v in leaf_map.get(key, []) if v.startswith(folder + ":::")]
            mapped += bool(ids)
            groups.setdefault(ids[0] if ids else f"single:{p.name}", []).append(p)
        keys = sorted(groups)
        rng.shuffle(keys)
        total, seen = sum(map(len, groups.values())), 0
        n_train = 0
        for k in keys:
            split = "train" if seen < .70 * total else "val" if seen < .85 * total else "test"
            seen += len(groups[k])
            for p in groups[k]:
                if split == "train":
                    if n_train >= CAP:
                        continue
                    n_train += 1
                rows.append(dict(path=p, source="lab", split=split, label=y, leaf=k))
    print(f"lab photos with a known leaf id: {mapped}")

    for part in ("train", "test"):
        for folder, y in PLANTDOC.items():
            d = a.plantdoc / part / folder
            files = sorted(d.iterdir()) if d.exists() else []
            idx = rng.permutation(len(files))
            n_val = round(.15 * len(files)) if part == "train" else 0
            for j, i in enumerate(idx):
                s = "test" if part == "test" else ("val" if j < n_val else "train")
                rows.append(dict(path=files[i], source="field", split=s, label=y, leaf=""))
    for folder in OUTSIDE:
        for p in sorted((a.plantdoc / "test" / folder).iterdir()):
            rows.append(dict(path=p, source="outside", split="test", label=-1, leaf=""))

    images, hashes, keep = [], [], []
    for i, r in enumerate(rows):
        img = cv2.imread(str(r["path"]))
        if img is None:
            print("unreadable:", r["path"].name)
            continue
        images.append(cv2.cvtColor(cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        hashes.append(dhash(img)); keep.append(i)
    df = pd.DataFrame([rows[i] for i in keep])
    h = np.stack(hashes)

    # Drop field training/validation photos that are near-copies of a field test photo.
    test = np.where((df.source == "field") & (df.split == "test"))[0]
    drop = []
    for i in np.where((df.source == "field") & (df.split != "test"))[0]:
        if np.unpackbits(h[test] ^ h[i], axis=1).sum(1).min() <= 20:   # of 256 bits
            drop.append(i)
    print("field train/val photos that near-duplicate a test photo, removed:", len(drop))
    gone = set(drop)
    images = [im for i, im in enumerate(images) if i not in gone]
    df = df.drop(index=drop).reset_index(drop=True)

    lab = df[df.source == "lab"]
    assert lab.groupby("leaf").split.nunique().max() == 1, "a leaf crosses splits"
    df["file"] = [f"{p.parent.name}/{p.name}" for p in df.pop("path")]
    (ROOT / "data").mkdir(exist_ok=True)
    df.to_csv(ROOT / "data/splits.csv", index=False)
    # Written image by image so the whole set never sits in memory twice.
    x = np.lib.format.open_memmap(ROOT / "data/cache.npy", "w+", np.uint8, (len(images), SIZE, SIZE, 3))
    for i, im in enumerate(images):
        x[i] = im
    x.flush()
    print(df.groupby(["source", "split"]).size())
    print(df.pivot_table(index="label", columns=["source", "split"], aggfunc="size", fill_value=0))


if __name__ == "__main__":
    main()
