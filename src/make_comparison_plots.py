"""D: Cross-model comparison plots for the Lab 3 report (reads saved test-metric JSONs only).
Usage: python -m src.make_comparison_plots
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EXP = Path("experiments")
BRANCHES = {"Text (dair-ai/emotion)": ["bilstm", "roberta"],
            "Face (FER2013)": ["mobilenetv2", "densenet121"]}


def load_results():
    res = {}
    for name in sum(BRANCHES.values(), []):
        p = EXP / f"{name}_test_metrics.json"
        if p.exists():
            res[name] = json.load(open(p))
        else:
            print(f"[SKIP] {p} missing")
    return res


def plot_headline(res):
    names = list(res)
    x, w = np.arange(len(names)), 0.38
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (k, lab) in enumerate([("accuracy", "Accuracy"), ("f1_macro", "Macro-F1")]):
        vals = [res[n][k] for n in names]
        bars = ax.bar(x + (i - 0.5) * w, vals, w, label=lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.05)
    ax.set_title("Test accuracy vs Macro-F1 (text and face use different datasets)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(EXP / "compare_acc_f1.png", dpi=150)
    plt.close(fig)


def plot_params_latency(res):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for n, r in res.items():
        ax.scatter(r["params_m"], r["latency_ms_per_sample"], s=70)
        ax.annotate(n, (r["params_m"], r["latency_ms_per_sample"]),
                    textcoords="offset points", xytext=(6, 5))
    ax.set_xscale("log")
    ax.set_xlabel("parameters (M, log scale)")
    ax.set_ylabel("latency (ms/sample, batch 1)")
    ax.set_title("Model size vs inference latency")
    fig.tight_layout()
    fig.savefig(EXP / "compare_params_vs_latency.png", dpi=150)
    plt.close(fig)


def plot_per_class(res):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    rows = []
    for ax, (branch, models) in zip(axes, BRANCHES.items()):
        models = [m for m in models if m in res]
        if not models:
            continue
        classes = list(res[models[0]]["per_class"].keys())
        x, w = np.arange(len(classes)), 0.8 / len(models)
        for i, m in enumerate(models):
            f1 = [res[m]["per_class"][c]["f1"] for c in classes]
            ax.bar(x + (i - (len(models) - 1) / 2) * w, f1, w, label=m)
            for c, v in zip(classes, f1):
                rows.append({"model": m, "class": c, "f1": v,
                             "support": res[m]["per_class"][c]["support"]})
        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{c}\n(n={res[models[0]]['per_class'][c]['support']})" for c in classes],
            fontsize=8)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("test F1")
        ax.set_title(branch)
        ax.legend()
    fig.tight_layout()
    fig.savefig(EXP / "compare_per_class_f1.png", dpi=150)
    plt.close(fig)
    df = pd.DataFrame(rows).round(4)
    df.to_csv(EXP / "lab3_per_class_f1.csv", index=False)


def main():
    res = load_results()
    if not res:
        raise SystemExit("No metrics JSONs found. Run src.evaluate_all first.")
    plot_headline(res)
    plot_params_latency(res)
    plot_per_class(res)
    print("Saved: compare_acc_f1.png, compare_params_vs_latency.png, "
          "compare_per_class_f1.png, lab3_per_class_f1.csv in experiments/")


if __name__ == "__main__":
    main()
