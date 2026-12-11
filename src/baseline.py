"""Small 3D CNN on NoduleMNIST3D (28x28x28 crops), one seed, 30 epochs.

    py src/baseline.py
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn
from medmnist import NoduleMNIST3D
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader


def load(split, size, root):
    kw = dict(split=split, download=True, root=root)
    if size != 28:
        kw["size"] = size
    return NoduleMNIST3D(**kw)


class Small3D(nn.Module):
    def __init__(self):
        super().__init__()

        def block(i, o):
            return nn.Sequential(
                nn.Conv3d(i, o, 3, padding=1), nn.BatchNorm3d(o), nn.ReLU(inplace=True), nn.MaxPool3d(2)
            )

        self.f = nn.Sequential(block(1, 16), block(16, 32), block(32, 64))
        self.head = nn.Sequential(nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 1))

    def forward(self, x):
        return self.head(self.f(x)).squeeze(1)


def run(loader, model, dev, opt=None, loss_fn=None):
    train = opt is not None
    model.train(train)
    ys, ps, tot = [], [], 0.0
    for x, y in loader:
        x = x.float().to(dev)  # (B, 1, 28, 28, 28), values in [0, 1]
        y = y.float().view(-1).to(dev)
        with torch.set_grad_enabled(train):
            logit = model(x)
            if train:
                loss = loss_fn(logit, y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item() * len(y)
        ys.append(y.cpu().numpy())
        ps.append(torch.sigmoid(logit).detach().cpu().numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    return tot / len(y), roc_auc_score(y, p), average_precision_score(y, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=28, choices=[28, 64])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=32)
    a = ap.parse_args()

    root = os.path.join("data", "medmnist")
    os.makedirs(root, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)

    tr, va, te = (load(s, a.size, root) for s in ("train", "val", "test"))
    for name, d in (("train", tr), ("val", va), ("test", te)):
        lab = d.labels.reshape(-1)
        print(f"{name}: n={len(lab)} malignant={int(lab.sum())} ({lab.mean():.1%})")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev)
    L = lambda d, sh: DataLoader(d, batch_size=a.bs, shuffle=sh)
    ltr, lva, lte = L(tr, True), L(va, False), L(te, False)

    model = Small3D().to(dev)
    pos = float(tr.labels.sum())
    pos_weight = torch.tensor((len(tr.labels) - pos) / pos).to(dev)  # about 2.9: benign nodules outnumber malignant ones
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    best, best_state = -1, None
    for ep in range(1, a.epochs + 1):
        l, auc_t, _ = run(ltr, model, dev, opt, loss_fn)
        _, auc_v, ap_v = run(lva, model, dev)
        if auc_v > best:
            best = auc_v
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        print(f"ep {ep:02d} loss {l:.3f} trainAUC {auc_t:.3f} valAUC {auc_v:.3f} valAP {ap_v:.3f}")

    model.load_state_dict(best_state)
    _, auc, ap_ = run(lte, model, dev)
    print(f"TEST (best-val checkpoint): AUC {auc:.3f}  AUPRC {ap_:.3f}")


if __name__ == "__main__":
    main()
