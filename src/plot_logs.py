"""Training curves and the stage comparison, read from the saved logs.

    py src/plot_logs.py
"""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path("results")
OUT = Path("assets")
SEED_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c"]


def read_stage2(path):
    ep, loss, val = [], [], []
    for line in path.read_text().splitlines():
        m = re.match(r"ep (\d+) loss ([\d.]+) trainAUC [\d.]+ valAUC ([\d.]+)", line)
        if m:
            ep.append(int(m[1]))
            loss.append(float(m[2]))
            val.append(float(m[3]))
    return ep, loss, val


def read_stage3(path):
    runs = {}
    for line in path.read_text().splitlines():
        m = re.match(r"\[seed (\d+)\] ep (\d+) loss ([\d.]+) valAUC ([\d.]+)", line)
        if m:
            r = runs.setdefault(int(m[1]), ([], [], []))
            r[0].append(int(m[2]))
            r[1].append(float(m[3]))
            r[2].append(float(m[4]))
    return runs


def read_stage3_test(path):
    out = {}
    for line in path.read_text().splitlines():
        m = re.match(r"\[seed (\d+)\] TEST\s+AUC ([\d.]+) \[([\d.]+), ([\d.]+)\]", line)
        if m:
            out[int(m[1])] = (float(m[2]), float(m[3]), float(m[4]))
        m = re.match(r"ensemble \(\d+ seeds\): AUC ([\d.]+) \[([\d.]+), ([\d.]+)\]", line)
        if m:
            out["ensemble"] = (float(m[1]), float(m[2]), float(m[3]))
    return out


def main():
    OUT.mkdir(exist_ok=True)
    s2 = read_stage2(RES / "small_cnn" / "train.log")
    s3 = read_stage3(RES / "se_resnet" / "train.log")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    for i, (seed, (ep, loss, val)) in enumerate(sorted(s3.items())):
        a1.plot(ep, val, color=SEED_COLORS[i], lw=1.5, label=f"SE-ResNet, seed {seed}")
        a2.plot(ep, loss, color=SEED_COLORS[i], lw=1.5, label=f"SE-ResNet, seed {seed}")
    a1.plot(s2[0], s2[2], color="black", ls="--", lw=1.5, label="small CNN")
    a2.plot(s2[0], s2[1], color="black", ls="--", lw=1.5, label="small CNN")
    a1.set(xlabel="epoch", ylabel="validation AUC", title="Validation AUC", ylim=(0.5, 0.95))
    a2.set(xlabel="epoch", ylabel="training loss", title="Training loss")
    for a in (a1, a2):
        a.grid(alpha=0.3)
        a.spines[["top", "right"]].set_visible(False)
    a1.legend(frameon=False, fontsize=9)
    a2.text(
        0.98, 0.97, "losses differ in scale: the SE-ResNet\nuses augmentation and label smoothing",
        transform=a2.transAxes, ha="right", va="top", fontsize=8, color="0.35",
    )
    fig.tight_layout()
    fig.savefig(OUT / "training_curves.png", dpi=150)
    plt.close(fig)

    test = read_stage3_test(RES / "se_resnet" / "train.log")
    labels = ["small CNN"] + [f"seed {k}" for k in sorted(k for k in test if k != "ensemble")] + ["ensemble"]
    auc = [0.907] + [test[k][0] for k in sorted(k for k in test if k != "ensemble")] + [test["ensemble"][0]]
    lo = [None] + [test[k][1] for k in sorted(k for k in test if k != "ensemble")] + [test["ensemble"][1]]
    hi = [None] + [test[k][2] for k in sorted(k for k in test if k != "ensemble")] + [test["ensemble"][2]]

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    colors = ["0.55"] + SEED_COLORS + ["#9467bd"]
    for i, (a, l, h) in enumerate(zip(auc, lo, hi)):
        ax.plot(i, a, "o", color=colors[i], ms=8)
        if l is not None:
            ax.vlines(i, l, h, color=colors[i], lw=2)
        ax.text(i + 0.12, a, f"{a:.3f}", va="center", fontsize=9)
    ax.set_xticks(range(len(labels)), labels)
    ax.set(xlim=(-0.6, len(labels) - 0.4), ylabel="test AUC", ylim=(0.85, 0.97), title="Test AUC with bootstrap 95% intervals")
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.text(0, 0.913, "one seed,\nno interval", ha="center", fontsize=8, color="0.35")
    fig.tight_layout()
    fig.savefig(OUT / "test_auc.png", dpi=150)
    plt.close(fig)
    print("saved assets/training_curves.png and assets/test_auc.png")


if __name__ == "__main__":
    main()
