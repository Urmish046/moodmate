"""Summary plots from saved experiment files (used in the Lab 3 report)."""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP = Path("experiments")
m = json.load(open(EXP / "bilstm_test_metrics.json"))
split = json.load(open("saved_models/preprocessors/text/split_report.json"))
classes = list(m["per_class"].keys())
x = np.arange(len(classes)); w = 0.27

# 1) per-class P/R/F1
fig, ax = plt.subplots(figsize=(8, 4))
for i, k in enumerate(["precision", "recall", "f1"]):
    ax.bar(x + (i - 1) * w, [m["per_class"][c][k] for c in classes], w, label=k)
ax.set_xticks(x); ax.set_xticklabels(classes); ax.set_ylim(0.7, 1.0)
ax.set_title("BiLSTM per-class test metrics"); ax.legend()
fig.tight_layout(); fig.savefig(EXP / "bilstm_per_class.png", dpi=150); plt.close(fig)

# 2) training samples vs F1
n_train = [split["train"]["class_counts"][c] for c in classes]
f1 = [m["per_class"][c]["f1"] for c in classes]
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.scatter(n_train, f1)
for c, a, b in zip(classes, n_train, f1):
    ax.annotate(c, (a, b), textcoords="offset points", xytext=(5, 5))
ax.set_xlabel("training samples"); ax.set_ylabel("test F1"); ax.set_title("Class size vs F1")
fig.tight_layout(); fig.savefig(EXP / "bilstm_size_vs_f1.png", dpi=150); plt.close(fig)

# 3) class distribution across splits
fig, ax = plt.subplots(figsize=(8, 4))
for i, s in enumerate(["train", "val", "test"]):
    tot = split[s]["n"]
    ax.bar(x + (i - 1) * w, [100 * split[s]["class_counts"][c] / tot for c in classes], w, label=s)
ax.set_xticks(x); ax.set_xticklabels(classes); ax.set_ylabel("% of split")
ax.set_title("Stratified split: class proportions"); ax.legend()
fig.tight_layout(); fig.savefig(EXP / "text_split_distribution.png", dpi=150); plt.close(fig)
print("saved plots in experiments/")
!python -m src.make_report_plots
from IPython.display import Image, display
import pandas as pd

print("=== Results table ===")
display(pd.read_csv("experiments/lab3_baselines_table.csv"))

for f, t in [("experiments/bilstm_curves.png", "Training curves"),
             ("experiments/bilstm_confusion_matrix.png", "Confusion matrix (test)"),
             ("experiments/bilstm_per_class.png", "Per-class P/R/F1"),
             ("experiments/bilstm_size_vs_f1.png", "Class size vs F1"),
             ("experiments/text_split_distribution.png", "Split distribution")]:
    print("\n===", t, "===")
    display(Image(f))
