"""5-fold cross-validation of the 3D SE-ResNet on LIDC-IDRI nodule crops.

    py src/train_lidc.py                       # strict labels, 5 folds
    py src/train_lidc.py --rule loose          # median 2.5 -> benign, 3.5 -> malignant
    py src/train_lidc.py --folds 0 --epochs 3  # quick check

Folds that already have results in runs/<name>/fold<k>/ are reused, so a stopped run
can be restarted with the same command. Delete runs/<name> to train from scratch.

Needs data/crops/index.csv from crops.py; reuses the model and training loop in train.py.
Folds are split by patient and saved to data/folds_<rule>.csv the first time, then reused.
For test fold k, fold k+1 is the validation fold (epoch and threshold), the other three train.
Also fits a diameter-only logistic regression on the same folds, as the baseline to beat.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

import train as base

HU_MIN, HU_MAX = -1000.0, 400.0


def make_labels(idx, rule):
    m = idx.malignancy_median
    if rule == "strict":  # 1-2 benign, 4-5 malignant
        y = np.where(m <= 2, 0, np.where(m >= 4, 1, -1))
    else:  # loose: up to 2.5 benign, from 3.5 malignant, only 3 dropped
        y = np.where(m <= 2.5, 0, np.where(m >= 3.5, 1, -1))
    out = idx.assign(y=y)
    return out[out.y >= 0].reset_index(drop=True)


def get_folds(df, rule, k=5, seed=0):
    path = os.path.join("data", f"folds_{rule}.csv")
    if os.path.exists(path):
        f = pd.read_csv(path)
        return df.merge(f[["nodule_id", "fold"]], on="nodule_id")
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    df = df.copy()
    df["fold"] = -1
    for i, (_, te) in enumerate(sgkf.split(df, df.y, groups=df.patient_id)):
        df.loc[te, "fold"] = i
    df[["nodule_id", "patient_id", "y", "fold"]].to_csv(path, index=False)
    print("saved", path)
    return df


def load_crops(paths, size):
    """int16 (row, col, slice) cubes -> float (N, 1, slice, row, col) in [0, 1], centre size^3."""
    out = np.empty((len(paths), 1, size, size, size), np.float32)
    s = (64 - size) // 2
    for i, p in enumerate(paths):
        c = np.load(p)[s : s + size, s : s + size, s : s + size].astype(np.float32)
        c = (np.clip(c, HU_MIN, HU_MAX) - HU_MIN) / (HU_MAX - HU_MIN)
        out[i, 0] = c.transpose(2, 0, 1)  # slices first, so the axial plane is (H, W)
    return torch.from_numpy(out)


def run_fold(k, df, x, a, dev):
    te = df.fold == k
    va = df.fold == (k + 1) % 5
    tr = ~(te | va)
    data = [(x[m.values], torch.tensor(df.y[m].values, dtype=torch.float32)) for m in (tr, va, te)]
    a.size = 64  # tells SEResNet3D to use the stride-2 stem
    fold_dir = os.path.join(a.run_dir, f"fold{k}")
    saved = os.path.join(fold_dir, "test_preds.csv")
    if os.path.exists(saved) and os.path.exists(os.path.join(fold_dir, "metrics.json")):
        prev = pd.read_csv(saved)
        if len(prev) == te.sum() and np.array_equal(prev.y.values, df.y[te].values):
            pte = prev.p.values
            print(f"[fold {k}] already trained, reusing {saved}: test AUC {roc_auc_score(prev.y, pte):.3f}")
        else:
            raise SystemExit(f"{saved} does not match fold {k}; delete {fold_dir} and run again")
    else:
        res, pva, pte = base.train_one_seed(a.seed, data, a, dev, fold_dir)

    # diameter-only baseline on the same split
    lr = LogisticRegression().fit(np.log(df.diameter_mm[tr | va].values)[:, None], df.y[tr | va])
    pdia = lr.predict_proba(np.log(df.diameter_mm[te].values)[:, None])[:, 1]
    print(f"[fold {k}] diameter-only test AUC {roc_auc_score(df.y[te], pdia):.3f}")
    return pd.DataFrame({"nodule_id": df.nodule_id[te].values, "patient_id": df.patient_id[te].values,
                         "fold": k, "y": df.y[te].values, "p_cnn": pte, "p_diameter": pdia})


def pooled(y, p, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    b = [roc_auc_score(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n)) if 0 < y[i].sum() < len(i)]
    return roc_auc_score(y, p), average_precision_score(y, p), np.percentile(b, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", choices=["strict", "loose"], default="strict")
    ap.add_argument("--crop", type=int, default=48, help="centre crop in mm (<= 64)")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=5e-2)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--smooth", type=float, default=0.05)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--no-aug", action="store_true")
    ap.add_argument("--no-tta", dest="tta", action="store_false")
    a = ap.parse_args()
    a.seeds = [a.seed]
    a.run_dir = os.path.join("runs", f"lidc_{a.rule}_c{a.crop}_w{a.width}")

    idx = pd.read_csv(os.path.join("data", "crops", "index.csv"))
    df = get_folds(make_labels(idx, a.rule), a.rule)
    print(f"{a.rule} labels: {len(df)} nodules, {int(df.y.sum())} malignant, {df.patient_id.nunique()} patients")
    print(df.groupby("fold").y.agg(["count", "sum"]).rename(columns={"sum": "malignant"}).to_string())

    t0 = time.time()
    x = load_crops(df.path.values, a.crop)
    print(f"loaded crops {tuple(x.shape)} in {time.time() - t0:.0f}s")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev)
    oof = pd.concat([run_fold(k, df, x, a, dev) for k in a.folds], ignore_index=True)
    os.makedirs(a.run_dir, exist_ok=True)
    oof.to_csv(os.path.join(a.run_dir, "oof_preds.csv"), index=False)

    y = oof.y.values
    summary = {"args": {k: v for k, v in vars(a).items()}, "n": int(len(y)), "malignant": int(y.sum())}
    print("\n=== test folds (report the per-fold mean; pooled mixes five differently scaled models) ===")
    for name in ("p_cnn", "p_diameter"):
        auc, ap_, ci = pooled(y, oof[name].values)
        per_fold = [roc_auc_score(g.y, g[name]) for _, g in oof.groupby("fold")]
        summary[name] = dict(auc=auc, auprc=ap_, auc_ci=list(map(float, ci)),
                             fold_auc_mean=float(np.mean(per_fold)), fold_auc_std=float(np.std(per_fold)))
        print(f"{name:>10}: per-fold AUC {np.mean(per_fold):.3f} +- {np.std(per_fold):.3f}   "
              f"(all folds pooled: AUC {auc:.3f} [{ci[0]:.3f}, {ci[1]:.3f}], AUPRC {ap_:.3f})")
    with open(os.path.join(a.run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print("saved ->", a.run_dir)


if __name__ == "__main__":
    main()
