"""Report plots for the face baseline: per-class P/R/F1 and learning curves (reads saved JSONs)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP = Path("experiments")
NAME = "mobilenetv2"


def per_class_plot():
    res = json.load(open(EXP / f"{NAME}_test_metrics.json"))
    pc = res["per_class"]
    names = sorted(pc, key=lambda n: pc[n]["f1"])  # weakest first
    x, w = np.arange(len(names)), 0.27
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, (key, label) in enumerate([("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")]):
        vals = [pc[n][key] for n in names]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=label)
        if key == "f1":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\n(n={pc[n]['support']})" for n in names])
    ax.set_ylim(0, 1)
    ax.set_ylabel("score")
    ax.set_title("MobileNetV2 per-class test metrics (FER2013, weakest F1 first)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(EXP / f"{NAME}_per_class.png", dpi=150)
    plt.close(fig)


def curves_plot():
    h = json.load(open(EXP / f"{NAME}_history.json"))
    ep = [r["epoch"] for r in h]
    switch = next((r["epoch"] for r in h if r["stage"] == "stage2"), None)
    best = max(h, key=lambda r: r["val_macro_f1"])
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].plot(ep, [r["train_loss"] for r in h], label="train loss")
    ax[0].plot(ep, [r["val_loss"] for r in h], label="val loss")
    ax[0].set_title("Loss")
    ax[1].plot(ep, [r["val_acc"] for r in h], label="val accuracy")
    ax[1].set_title("Validation accuracy")
    ax[2].plot(ep, [r["val_macro_f1"] for r in h], label="val macro-F1", color="tab:green")
    ax[2].scatter([best["epoch"]], [best["val_macro_f1"]], color="red", zorder=3,
                  label=f"best (ep {best['epoch']})")
    ax[2].set_title("Validation macro-F1")
    for a in ax:
        if switch:
            a.axvline(switch - 0.5, color="gray", ls="--", lw=1, label="stage 2 starts" if a is ax[0] else None)
        a.set_xlabel("epoch")
        a.legend()
    fig.tight_layout()
    fig.savefig(EXP / f"{NAME}_val_curves.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    per_class_plot()
    curves_plot()
    print("saved:", EXP / f"{NAME}_per_class.png", "and", EXP / f"{NAME}_val_curves.png")