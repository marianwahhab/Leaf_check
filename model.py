"""Networks, training loop, Grad-CAM and the Predictor used by the web app."""
import copy
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .data import to_tensor
from .labels import CLASSES, NAMES
from .mobilenetv3 import mobilenetv3_large, mobilenetv3_small

ROOT = Path(__file__).resolve().parents[1]


class SmallCNN(nn.Module):
    """Four convolution blocks trained from scratch: the 'no transfer learning' baseline."""

    def __init__(self, n=len(CLASSES)):
        super().__init__()
        ch, layers = [3, 32, 64, 128, 192], []
        for a, b in zip(ch, ch[1:]):
            layers += [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b),
                       nn.ReLU(inplace=True), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(.3), nn.Linear(192, n))

    def forward(self, x):
        return self.head(self.features(x))


def build(arch="large", pretrained=True, n=len(CLASSES)):
    """MobileNetV3 with its 1000-way ImageNet output layer replaced by one for our classes."""
    net = {"small": mobilenetv3_small, "large": mobilenetv3_large}[arch]()
    if pretrained:
        net.load_state_dict(torch.load(ROOT / f"models/imagenet_{arch}.pt", map_location="cpu",
                                       weights_only=True))
    net.classifier[3] = nn.Linear(net.classifier[3].in_features, n)
    return net


@torch.no_grad()
def logits_of(net, loader):
    net.eval()
    out = [(net(x), y) for x, y in loader]
    return torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out])


def fit(net, loader, validate, epochs, lr=1e-3, log=print):
    """AdamW + one-cycle schedule + label smoothing. Keeps the epoch with the best score.

    validate(net) returns a dict containing 'score'; higher is better.
    """
    net = net.to(memory_format=torch.channels_last)          # about 15% faster on a CPU
    head = [p for n, p in net.named_parameters() if n.startswith(("classifier", "head"))]
    body = [p for n, p in net.named_parameters() if not n.startswith(("classifier", "head"))]
    scale = .3 if hasattr(net, "classifier") else 1.0       # pretrained layers move more slowly
    opt = torch.optim.AdamW([{"params": body, "lr": lr * scale}, {"params": head, "lr": lr}],
                            weight_decay=.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr * scale, lr], epochs * len(loader), pct_start=.2)
    best, best_state, history = -1, None, []
    for ep in range(1, epochs + 1):
        net.train()
        t, tot, hit, n = time.time(), 0., 0, 0
        for x, y in loader:
            out = net(x.to(memory_format=torch.channels_last))
            loss = F.cross_entropy(out, y, label_smoothing=.05)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(y); hit += (out.argmax(1) == y).sum().item(); n += len(y)
        row = dict(epoch=ep, train_loss=tot / n, train_acc=hit / n, **validate(net))
        history.append(row)
        log(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items())
            + f" ({time.time() - t:.0f}s)")
        if row["score"] > best:
            best, best_state = row["score"], copy.deepcopy(net.state_dict())
    net.load_state_dict(best_state)
    return history


def fit_temperature(logits, y):
    """One number T that makes softmax(logits / T) match observed accuracy (Guo et al., 2017)."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=.1, max_iter=60)

    def step():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), y)
        loss.backward()
        return loss
    opt.step(step)
    return float(log_t.exp())


class Predictor:
    """Loads a saved checkpoint and answers one image at a time."""

    def __init__(self, path=ROOT / "models/plant_model.pt"):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        self.net = build(ck["arch"], pretrained=False)
        self.net.load_state_dict(ck["state"])
        self.net.eval()
        self.T, self.threshold = ck["temperature"], ck["threshold"]

    def __call__(self, rgb, heatmap=True):
        """RGB uint8 image -> dict(probs, index, name, confidence, sure, heatmap)."""
        x = to_tensor(rgb)[None]
        views = torch.cat([x, x.flip(3)])                   # average with the mirror image
        with torch.no_grad():
            probs = (self.net(views) / self.T).softmax(1).mean(0).numpy()
        i = int(probs.argmax())
        return dict(probs=probs, index=i, name=NAMES[i], confidence=float(probs[i]),
                    sure=bool(probs[i] >= self.threshold),
                    heatmap=self.grad_cam(x, i, rgb) if heatmap else None)

    def grad_cam(self, x, cls, rgb):
        """Grad-CAM (Selvaraju et al., 2017) on the last convolution layer, drawn over the photo."""
        feat = self.net.conv(self.net.features(x)).detach().requires_grad_(True)
        self.net.classifier(feat.mean((2, 3)))[0, cls].backward()
        cam = F.relu((feat.grad.mean((2, 3), keepdim=True) * feat).sum(1))[0].detach().numpy()
        cam = cam / (cam.max() + 1e-8)
        h, w = rgb.shape[:2]
        cam = cv2.resize(cam.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)
        colour = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
        return cv2.addWeighted(rgb, .55, colour.copy(), .45, 0)
