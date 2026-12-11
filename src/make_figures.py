"""Figures that need the saved predictions or the dataset itself.

    py src/make_figures.py                       # uses results/se_resnet
    py src/make_figures.py --run runs/nodule3d_s28_w32

Saves to assets/: sample_nodules.png, roc_pr.png, confusion.png, calibration.png.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

OUT = Path("assets")
SEED_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]
ENS = "#9467bd"


def tidy(ax):
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


def sample_nodules(root, n=4, seed=0):
    z = np.load(Path(root) / "nodulemnist3d.npz")
    x, y = z["test_images"], z["test_labels"].reshape(-1)
    rng = np.random.default_rng(seed)
    picks = [rng.choice(np.where(y == c)[0], n, replace=False) for c in (0, 1)]
    fig, axes = plt.subplots(2, n * 3, figsize=(n * 3 * 1.1, 2 * 1.3))
    for row, (name, idx) in enumerate(zip(["benign", "malignant"], picks)):
        for j, i in enumerate(idx):
            v = x[i]
            c = v.shape[0] // 2
            views = [v[c], v[:, c], v[:, :, c]]
            for k, im in enumerate(views):
                ax = axes[row, j * 3 + k]
                ax.imshow(im, cmap="gray", vmin=0, vmax=255 if v.max() > 1.5 else 1)
                ax.set_xticks([])
                ax.set_yticks([])
                if j == 0 and k == 0:
                    ax.set_ylabel(name, fontsize=10)
    fig.suptitle("Test nodules, three central slices each (axial, coronal, sagittal), 28 mm across", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "sample_nodules.png", dpi=150)
    plt.close(fig)


def load_preds(run):
    seeds = sorted(p for p in run.glob("seed*") if (p / "test_preds.csv").exists())
    preds = {p.name.replace("seed", "seed "): pd.read_csv(p / "test_preds.csv") for p in seeds}
    if (run / "ensemble_test_preds.csv").exists():
        preds["ensemble"] = pd.read_csv(run / "ensemble_test_preds.csv")
    return preds


def roc_pr(preds):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
    for i, (name, df) in enumerate(preds.items()):
        y, p = df.y.values, df.p.values
        color = ENS if name == "ensemble" else SEED_COLORS[i % 3]
        lw = 2.2 if name == "ensemble" else 1.2
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        a1.plot(fpr, tpr, color=color, lw=lw, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
        a2.plot(rec, prec, color=color, lw=lw, label=f"{name} (AP {average_precision_score(y, p):.3f})")
    base = preds[next(iter(preds))].y.mean()
    a1.plot([0, 1], [0, 1], color="0.6", ls=":", lw=1)
    a2.axhline(base, color="0.6", ls=":", lw=1)
    a2.text(0.02, base + 0.02, f"chance = {base:.3f}", fontsize=8, color="0.4")
    a1.set(xlabel="false positive rate", ylabel="true positive rate", title="ROC, test set")
    a2.set(xlabel="recall", ylabel="precision", title="Precision-recall, test set", ylim=(0, 1.02))
    for a in (a1, a2):
        tidy(a)
        a.legend(frameon=False, fontsize=8, loc="lower right" if a is a1 else "upper right")
    fig.tight_layout()
    fig.savefig(OUT / "roc_pr.png", dpi=150)
    plt.close(fig)


def confusion(run, preds):
    summ = json.loads((run / "summary.json").read_text())
    thr = summ["ensemble_test"]["threshold"]
    df = preds["ensemble"]
    pred = df.p.values >= thr
    y = df.y.values.astype(bool)
    m = np.array([[np.sum(~y & ~pred), np.sum(~y & pred)], [np.sum(y & ~pred), np.sum(y & pred)]])
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(m, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, m[i, j], ha="center", va="center", fontsize=14, color="white" if m[i, j] > m.max() / 2 else "black")
    ax.set_xticks([0, 1], ["benign", "malignant"])
    ax.set_yticks([0, 1], ["benign", "malignant"])
    ax.set(xlabel="predicted", ylabel="true", title=f"Ensemble, threshold {thr:.2f} (picked on val)")
    fig.tight_layout()
    fig.savefig(OUT / "confusion.png", dpi=150)
    plt.close(fig)
    tn, fp, fn, tp = m.ravel()
    print(f"confusion: TN {tn} FP {fp} FN {fn} TP {tp}  accuracy {(tp + tn) / m.sum():.3f}  precision {tp / max(tp + fp, 1):.3f}")


def calibration(preds, bins=10):
    df = preds["ensemble"]
    y, p = df.y.values, df.p.values
    edges = np.linspace(0, 1, bins + 1)
    mids, fracs, counts = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.any():
            mids.append(p[m].mean())
            fracs.append(y[m].mean())
            counts.append(m.sum())
    fig, ax = plt.subplots(figsize=(4.5, 4.2))
    ax.plot([0, 1], [0, 1], color="0.6", ls=":", lw=1, label="perfect calibration")
    ax.plot(mids, fracs, "o-", color=ENS, label="ensemble")
    for x, f, c in zip(mids, fracs, counts):
        ax.text(x, f + 0.03, str(c), ha="center", fontsize=7, color="0.4")
    ax.set(xlabel="mean predicted probability", ylabel="fraction malignant", title="Calibration (numbers = nodules per bin)")
    tidy(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "calibration.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/se_resnet")
    ap.add_argument("--root", default="data/medmnist")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    run = Path(a.run)
    if (Path(a.root) / "nodulemnist3d.npz").exists():
        sample_nodules(a.root)
    else:
        print(f"no dataset in {a.root}, skipping sample_nodules.png")
    preds = load_preds(run)
    roc_pr(preds)
    confusion(run, preds)
    calibration(preds)
    print("saved figures to assets/")


if __name__ == "__main__":
    main()
