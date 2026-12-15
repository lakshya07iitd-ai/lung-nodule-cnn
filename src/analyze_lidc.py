"""Does the CNN add anything beyond nodule size?

    py src/analyze_lidc.py --run runs/lidc_strict_c48_w16

Reads oof_preds.csv from a train_lidc.py run and data/crops/index.csv, then reports
  1. CNN vs diameter AUC per fold, and the paired difference with a bootstrap CI
     that resamples patients (nodules from one patient stay together)
  2. AUC of each inside diameter bands, where size alone helps less
  3. CNN + diameter combined: for each fold, a logistic regression fitted on the other
     four folds' out-of-fold scores, so nothing is fitted on the fold it is scored on
Writes <run>/analysis.json and <run>/analysis.png.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fold_auc(df, col):
    return np.array([roc_auc_score(g.y, g[col]) for _, g in df.groupby("fold")])


def paired_patient_bootstrap(df, a, b, n=2000, seed=0):
    """Mean per-fold AUC difference a - b, resampling patients within each fold."""
    rng = np.random.default_rng(seed)
    groups = {k: [g for _, g in f.groupby("patient_id")] for k, f in df.groupby("fold")}
    diffs = []
    for _ in range(n):
        d = []
        for gs in groups.values():
            s = pd.concat([gs[i] for i in rng.integers(0, len(gs), len(gs))])
            if s.y.nunique() < 2:
                break
            d.append(roc_auc_score(s.y, s[a]) - roc_auc_score(s.y, s[b]))
        else:
            diffs.append(np.mean(d))
    diffs = np.array(diffs)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), float((diffs <= 0).mean())


def band_diff_ci(g, n=2000, seed=0):
    """95% CI of AUC(cnn) - AUC(diameter) inside one band, resampling patients."""
    rng = np.random.default_rng(seed)
    pats = [x for _, x in g.groupby("patient_id")]
    d = []
    for _ in range(n):
        s = pd.concat([pats[i] for i in rng.integers(0, len(pats), len(pats))])
        if s.y.nunique() == 2:
            d.append(roc_auc_score(s.y, s.p_cnn) - roc_auc_score(s.y, s.p_diameter))
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join("runs", "lidc_strict_c48_w16"))
    ap.add_argument("--index", default=os.path.join("data", "crops", "index.csv"))
    a = ap.parse_args()

    df = pd.read_csv(os.path.join(a.run, "oof_preds.csv"))
    idx = pd.read_csv(a.index)[["nodule_id", "diameter_mm"]]
    df = df.merge(idx, on="nodule_id")
    print(f"{len(df)} nodules, {int(df.y.sum())} malignant, folds {sorted(int(k) for k in df.fold.unique())}")

    # 3. combined model, fitted on the other folds only
    df["p_both"] = np.nan
    for k in df.fold.unique():
        tr, te = df.fold != k, df.fold == k
        X = lambda m: np.c_[logit(df.p_cnn[m]), np.log(df.diameter_mm[m])]
        lr = LogisticRegression().fit(X(tr), df.y[tr]) if df.fold.nunique() > 1 else None
        df.loc[te, "p_both"] = lr.predict_proba(X(te))[:, 1] if lr else df.p_cnn[te]

    out = {}
    print("\n1. per-fold test AUC")
    print("fold  " + "  ".join(f"{c:>9}" for c in ("cnn", "diameter", "both")))
    per = {c: fold_auc(df, c) for c in ("p_cnn", "p_diameter", "p_both")}
    for i, k in enumerate(sorted(df.fold.unique())):
        print(f"{k:>4}  " + "  ".join(f"{per[c][i]:9.3f}" for c in per))
    print("mean  " + "  ".join(f"{per[c].mean():9.3f}" for c in per))
    print(" std  " + "  ".join(f"{per[c].std():9.3f}" for c in per))
    out["per_fold"] = {c: per[c].tolist() for c in per}

    if df.fold.nunique() > 1:
        for a_, b_ in (("p_cnn", "p_diameter"), ("p_both", "p_diameter")):
            lo, hi, p = paired_patient_bootstrap(df, a_, b_)
            d = per[a_].mean() - per[b_].mean()
            print(f"{a_[2:]} - {b_[2:]}: {d:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  share of resamples <= 0: {p:.3f}")
            out[f"{a_[2:]}_minus_{b_[2:]}"] = dict(diff=float(d), ci=[lo, hi], share_le_0=p)

    print("\n2. AUC inside diameter bands (all folds pooled; diff = cnn - diameter, 95% CI over patients)")
    print("   bands with fewer than ~20 of either class say very little")
    bands = pd.cut(df.diameter_mm, [3, 6, 10, 20, 100])
    rows = []
    for b, g in df.groupby(bands, observed=True):
        if g.y.nunique() < 2:
            continue
        r = dict(band=str(b), n=len(g), malignant=int(g.y.sum()), benign=int((g.y == 0).sum()),
                 cnn=roc_auc_score(g.y, g.p_cnn), diameter=roc_auc_score(g.y, g.p_diameter))
        r["diff_lo"], r["diff_hi"] = band_diff_ci(g)
        rows.append(r)
    bt = pd.DataFrame(rows)
    print(bt.round(3).to_string(index=False))
    out["bands"] = bt.to_dict("records")

    with open(os.path.join(a.run, "analysis.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    xs = np.arange(len(per["p_cnn"]))
    for off, (c, lab, col) in zip((-0.2, 0, 0.2), (("p_cnn", "CNN", "#1f77b4"),
                                                  ("p_diameter", "diameter only", "0.55"),
                                                  ("p_both", "CNN + diameter", "#9467bd"))):
        a1.bar(xs + off, per[c], 0.2, color=col, label=f"{lab} ({per[c].mean():.3f})")
    a1.set_xticks(xs, [f"fold {k}" for k in sorted(df.fold.unique())])
    lo = min(v.min() for v in per.values())
    a1.set(ylabel="test AUC", ylim=(max(0.0, np.floor((lo - 0.03) * 20) / 20), 1.0))
    a1.set_title("Test AUC per fold", pad=26)
    a1.legend(frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    if len(bt):
        xb = np.arange(len(bt))
        a2.bar(xb - 0.15, bt.cnn, 0.3, color="#1f77b4", label="CNN")
        a2.bar(xb + 0.15, bt.diameter, 0.3, color="0.55", label="diameter only")
        a2.axhline(0.5, color="0.6", ls=":", lw=1)
        a2.set_xticks(xb, [f"{r.band} mm\nn={r.n}, {r.malignant} mal." for r in bt.itertuples()], fontsize=8)
        a2.set(ylabel="AUC", ylim=(0.3, 1.0), title="Inside each size band")
        a2.legend(frameon=False, fontsize=8)
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(a.run, "analysis.png"), dpi=150)
    print("\nsaved", os.path.join(a.run, "analysis.json"), "and analysis.png")


if __name__ == "__main__":
    main()
