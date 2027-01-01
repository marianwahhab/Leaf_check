"""Datasets, augmentation and balanced sampling."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
cv2.setNumThreads(0)


def to_tensor(rgb, size=224):
    """uint8 RGB image of any shape -> normalised 3 x size x size tensor."""
    if rgb.shape[:2] != (size, size):
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    x = (rgb.astype(np.float32) / 255 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1))


def augment(img, rng):
    """Random crop, flips, rotation, colour, blur, noise and occlusion."""
    h, w = img.shape[:2]
    s = np.sqrt(rng.uniform(.45, 1.0))
    ar = np.exp(rng.uniform(-.25, .25))
    cw, ch = min(w, int(w * s * ar)), min(h, int(h * s / ar))
    x0, y0 = rng.integers(0, w - cw + 1), rng.integers(0, h - ch + 1)
    img = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < .5:
        img = img[:, ::-1]
    if rng.random() < .5:
        img = img[::-1]
    img = np.ascontiguousarray(img)
    if rng.random() < .5:
        m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-40, 40), 1.15)
        img = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    if rng.random() < .8:                                   # brightness, contrast, white balance
        gain = rng.uniform(.7, 1.3) * rng.uniform(.92, 1.08, 3)
        lut = np.arange(256)[:, None] * gain + rng.uniform(-20, 20)
        lut = np.clip(lut, 0, 255).astype(np.uint8)
        img = cv2.LUT(img, lut[:, None, :])
    if rng.random() < .3:                                   # saturation
        grey = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        a = rng.uniform(.6, 1.3)
        img = cv2.addWeighted(img, a, grey, 1 - a, 0)
    if rng.random() < .2:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(.5, 1.8))
    if rng.random() < .25:                                  # cutout
        c = int(w * rng.uniform(.15, .35))
        x0, y0 = rng.integers(0, w - c), rng.integers(0, h - c)
        img[y0:y0 + c, x0:x0 + c] = rng.integers(0, 256, 3)
    return img


class Leaves(Dataset):
    """Rows of data/splits.csv backed by the memory-mapped image cache."""

    def __init__(self, rows, train=False, size=224):
        self.rows, self.train, self.size = rows, train, size
        self.idx, self.y = rows.index.to_numpy(), rows.label.to_numpy()
        self.x = np.load(ROOT / "data/cache.npy", mmap_mode="r")

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        img = np.array(self.x[self.idx[i]])
        if self.train:
            img = augment(img, np.random.default_rng(int(torch.randint(2**31, (1,)))))
        return to_tensor(img, self.size), int(self.y[i])


def load_splits():
    return pd.read_csv(ROOT / "data/splits.csv")


def balanced_sampler(rows, n, field_share=0.0, seed=0):
    """Draw n rows: classes equally likely inside each source, field photos at field_share.

    Classes with fewer than 30 photos count as 30, so two spider-mite field photos are not
    repeated hundreds of times.
    """
    share = {"lab": 1 - field_share, "field": field_share}
    count = rows.groupby(["source", "label"]).label.transform("size").clip(lower=30)
    w = 1 / count
    w = w / w.groupby(rows.source).transform("sum") * rows.source.map(share)
    return WeightedRandomSampler(torch.tensor(w.to_numpy()), n,
                                 generator=torch.Generator().manual_seed(seed))
