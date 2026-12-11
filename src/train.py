"""3D SE-ResNet on NoduleMNIST3D with augmentation, EMA, flip TTA and several seeds.

    py src/train.py                  # 3 seeds, 28^3, about 3 h per seed on a laptop CPU
    py src/train.py --seeds 0 --epochs 5

Writes runs/<name>/seed*/{best.pt,metrics.json,test_preds.csv} and runs/<name>/summary.json.
The epoch and the decision threshold are both picked on the validation split.
"""
import argparse
import copy
import itertools
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def load_split(split, size, root):
    from medmnist import NoduleMNIST3D

    kw = dict(split=split, download=True, root=root)
    if size != 28:
        kw["size"] = size
    d = NoduleMNIST3D(**kw)
    x = np.asarray(d.imgs, dtype=np.float32)
    if x.max() > 1.5:
        x /= 255.0
    y = np.asarray(d.labels).reshape(-1).astype(np.float32)
    return torch.from_numpy(x).unsqueeze(1), torch.from_numpy(y)  # (N,1,D,H,W), (N,)


def augment(x, shift=2):
    out = torch.empty_like(x)
    for i in range(x.shape[0]):
        v = x[i]
        for ax in (1, 2, 3):
            if torch.rand(1).item() < 0.5:
                v = v.flip(ax)
        k = int(torch.randint(0, 4, (1,)))  # axial plane
        v = torch.rot90(v, k, dims=(2, 3))
        if shift > 0:  # crop edges are mostly air, so wrapping is harmless
            s = torch.randint(-shift, shift + 1, (3,)).tolist()
            v = torch.roll(v, shifts=s, dims=(1, 2, 3))
        v = v * (1 + 0.1 * (torch.rand(1, device=v.device) * 2 - 1)) + 0.05 * (torch.rand(1, device=v.device) * 2 - 1)
        v = v + 0.02 * torch.randn_like(v)
        out[i] = v.clamp(0, 1)
    return out


def batches(x, y, bs, shuffle, gen=None):
    idx = torch.randperm(len(y), generator=gen) if shuffle else torch.arange(len(y))
    for s in range(0, len(y), bs):
        j = idx[s : s + bs]
        yield x[j], y[j]


class SE(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(c, max(c // r, 4)), nn.ReLU(inplace=True), nn.Linear(max(c // r, 4), c))

    def forward(self, x):
        w = torch.sigmoid(self.fc(x.mean(dim=(2, 3, 4))))
        return x * w[:, :, None, None, None]


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv3d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm3d(cout)
        self.c2 = nn.Conv3d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm3d(cout)
        self.se = SE(cout)
        self.skip = (
            nn.Identity()
            if stride == 1 and cin == cout
            else nn.Sequential(nn.Conv3d(cin, cout, 1, stride, bias=False), nn.BatchNorm3d(cout))
        )

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)), inplace=True)
        h = self.se(self.b2(self.c2(h)))
        return F.relu(h + self.skip(x), inplace=True)


class SEResNet3D(nn.Module):
    def __init__(self, width=32, blocks=(2, 2, 2), drop=0.3, big_input=False):
        super().__init__()
        w = width
        self.stem = nn.Sequential(
            nn.Conv3d(1, w, 3, 2 if big_input else 1, 1, bias=False), nn.BatchNorm3d(w), nn.ReLU(inplace=True)
        )
        layers, cin = [], w
        for i, n in enumerate(blocks):
            cout = w * 2**i
            for j in range(n):
                layers.append(Block(cin, cout, 2 if (j == 0 and i > 0) else 1))
                cin = cout
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Dropout(drop), nn.Linear(cin, 1))
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        for m in self.modules():  # each block starts as an identity
            if isinstance(m, Block):
                nn.init.zeros_(m.b2.weight)

    def forward(self, x):
        return self.head(self.body(self.stem(x))).squeeze(1)


class EMA:
    def __init__(self, model, decay):
        self.m = copy.deepcopy(model).eval()
        self.d = decay
        self.n = 0
        for p in self.m.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        # without this ramp the average is dominated by the random init for the first epochs
        self.n += 1
        d = min(self.d, (1 + self.n) / (10 + self.n))
        for e, p in zip(self.m.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(p.detach(), alpha=1 - d)
            else:
                e.copy_(p)


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    tot = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.any():
            tot += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(tot)


def sens_at_spec(y, p, spec=0.9):
    fpr, tpr, _ = roc_curve(y, p)
    ok = fpr <= 1 - spec
    return float(tpr[ok].max()) if ok.any() else 0.0


def point_metrics(y, p, thr=None):
    m = dict(
        auc=roc_auc_score(y, p),
        auprc=average_precision_score(y, p),
        sens_at_90spec=sens_at_spec(y, p, 0.9),
        ece=ece(y, p),
        brier=float(np.mean((p - y) ** 2)),
    )
    if thr is not None:
        pred = p >= thr
        tp, tn = np.sum(pred & (y == 1)), np.sum(~pred & (y == 0))
        m.update(
            threshold=float(thr),
            sensitivity=float(tp / max((y == 1).sum(), 1)),
            specificity=float(tn / max((y == 0).sum(), 1)),
            accuracy=float(np.mean(pred == (y == 1))),
        )
    return {k: float(v) for k, v in m.items()}


def bootstrap_ci(y, p, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    out = {"auc": [], "auprc": []}
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        out["auc"].append(roc_auc_score(y[i], p[i]))
        out["auprc"].append(average_precision_score(y[i], p[i]))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items()}


def youden_threshold(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


@torch.no_grad()
def predict(model, x, bs, dev, tta):
    model.eval()
    flips = [c for r in range(4) for c in itertools.combinations((2, 3, 4), r)] if tta else [()]
    probs = []
    for xb, _ in batches(x, torch.zeros(len(x)), bs, False):
        xb = xb.to(dev)
        acc = 0
        for f in flips:
            acc = acc + torch.sigmoid(model(xb.flip(f) if f else xb).float())
        probs.append((acc / len(flips)).cpu())
    return torch.cat(probs).numpy()


def train_one_seed(seed, data, a, dev, out_dir):
    torch.manual_seed(seed)
    np.random.seed(seed)
    (xtr, ytr), (xva, yva), (xte, yte) = data
    gen = torch.Generator().manual_seed(seed)

    model = SEResNet3D(a.width, drop=a.dropout, big_input=a.size == 64).to(dev)
    if seed == a.seeds[0]:
        print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    ema = EMA(model, a.ema) if a.ema > 0 else None

    pos = ytr.sum().item()
    pos_weight = torch.tensor((len(ytr) - pos) / pos, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps_per_ep = math.ceil(len(ytr) / a.bs)
    total, warm = a.epochs * steps_per_ep, a.warmup * steps_per_ep
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1)))
    )
    use_amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_auc, best_ep, best_state, bad = -1.0, 0, None, 0
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for xb, yb in batches(xtr, ytr, a.bs, True, gen):
            xb, yb = xb.to(dev), yb.to(dev)
            if not a.no_aug:
                xb = augment(xb)
            yt = yb * (1 - a.smooth) + 0.5 * a.smooth
            with torch.autocast("cuda", enabled=use_amp):
                loss = F.binary_cross_entropy_with_logits(model(xb).float(), yt, pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema:
                ema.update(model)
            tot += loss.item() * len(yb)
            n += len(yb)

        evm = ema.m if ema else model
        pva = predict(evm, xva, a.bs * 2, dev, tta=False)
        auc_v, ap_v = roc_auc_score(yva.numpy(), pva), average_precision_score(yva.numpy(), pva)
        flag = ""
        if auc_v > best_auc:
            best_auc, best_ep, bad = auc_v, ep, 0
            best_state = copy.deepcopy(evm.state_dict())
            flag = " *"
        elif ep > a.warmup:
            bad += 1
        print(
            f"[seed {seed}] ep {ep:03d} loss {tot / n:.3f} valAUC {auc_v:.3f} valAP {ap_v:.3f} "
            f"lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s{flag}"
        )
        if bad >= a.patience:
            print(f"[seed {seed}] early stop (no val gain for {a.patience} epochs)")
            break

    final = SEResNet3D(a.width, drop=a.dropout, big_input=a.size == 64).to(dev)
    final.load_state_dict(best_state)
    os.makedirs(out_dir, exist_ok=True)
    torch.save({"state_dict": best_state, "args": vars(a), "best_epoch": best_ep}, os.path.join(out_dir, "best.pt"))

    pva = predict(final, xva, a.bs * 2, dev, tta=a.tta)
    pte = predict(final, xte, a.bs * 2, dev, tta=a.tta)
    yv, yt = yva.numpy(), yte.numpy()
    thr = youden_threshold(yv, pva)
    res = dict(
        seed=seed,
        best_epoch=best_ep,
        val=point_metrics(yv, pva, thr),
        test=point_metrics(yt, pte, thr),
        test_ci=bootstrap_ci(yt, pte, seed=seed),
    )
    pd.DataFrame({"y": yt, "p": pte}).to_csv(os.path.join(out_dir, "test_preds.csv"), index_label="idx")
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(res, f, indent=2)
    t = res["test"]
    print(
        f"[seed {seed}] TEST  AUC {t['auc']:.3f} [{res['test_ci']['auc'][0]:.3f}, {res['test_ci']['auc'][1]:.3f}]  "
        f"AUPRC {t['auprc']:.3f}  sens@90spec {t['sens_at_90spec']:.3f}  "
        f"sens/spec@valthr {t['sensitivity']:.3f}/{t['specificity']:.3f}  ECE {t['ece']:.3f}"
    )
    return res, pva, pte


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=28, choices=[28, 64])
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=5e-2)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--smooth", type=float, default=0.05, help="label smoothing")
    ap.add_argument("--ema", type=float, default=0.995, help="EMA decay, 0 = off")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--no-tta", dest="tta", action="store_false")
    ap.add_argument("--name", default=None)
    ap.add_argument("--root", default=os.path.join("data", "medmnist"))
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    name = a.name or f"nodule3d_s{a.size}_w{a.width}"
    run_dir = os.path.join("runs", name)
    os.makedirs(a.root, exist_ok=True)
    print("device:", dev, "| run dir:", run_dir)

    data = [load_split(s, a.size, a.root) for s in ("train", "val", "test")]
    for s, (x, y) in zip(("train", "val", "test"), data):
        print(f"{s}: {tuple(x.shape)} malignant {int(y.sum())}/{len(y)} ({y.mean():.1%})")

    results, pvas, ptes = [], [], []
    for s in a.seeds:
        r, pva, pte = train_one_seed(s, data, a, dev, os.path.join(run_dir, f"seed{s}"))
        results.append(r)
        pvas.append(pva)
        ptes.append(pte)

    yv, yt = data[1][1].numpy(), data[2][1].numpy()
    summary = {"args": vars(a), "per_seed": results}
    keys = ["auc", "auprc", "sens_at_90spec", "sensitivity", "specificity", "ece", "brier"]
    summary["test_mean_std"] = {
        k: [float(np.mean([r["test"][k] for r in results])), float(np.std([r["test"][k] for r in results]))]
        for k in keys
    }
    if len(a.seeds) > 1:
        pv, pt = np.mean(pvas, 0), np.mean(ptes, 0)
        thr = youden_threshold(yv, pv)
        summary["ensemble_test"] = point_metrics(yt, pt, thr)
        summary["ensemble_test_ci"] = bootstrap_ci(yt, pt)
        pd.DataFrame({"y": yt, "p": pt}).to_csv(os.path.join(run_dir, "ensemble_test_preds.csv"), index_label="idx")
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== summary over seeds (test) ===")
    for k, (m, s) in summary["test_mean_std"].items():
        print(f"{k:>15}: {m:.3f} +- {s:.3f}")
    if "ensemble_test" in summary:
        e, ci = summary["ensemble_test"], summary["ensemble_test_ci"]
        print(
            f"ensemble ({len(a.seeds)} seeds): AUC {e['auc']:.3f} [{ci['auc'][0]:.3f}, {ci['auc'][1]:.3f}]  "
            f"AUPRC {e['auprc']:.3f} [{ci['auprc'][0]:.3f}, {ci['auprc'][1]:.3f}]"
        )
    print("saved ->", run_dir)


if __name__ == "__main__":
    main()
