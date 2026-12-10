import json, csv
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

V = {
    "A_full":          "saved_models/proposed/face/best_model.json",
    "B_no_cbam":       "saved_models/ablations/face_no_cbam.json",
    "C_no_multiscale": "saved_models/ablations/face_no_multiscale.json",
    "D_no_focal":      "saved_models/ablations/face_no_focal.json",
}
KEYS = ["accuracy", "f1_macro", "precision_macro", "recall_macro",
        "hard_class_recall", "fear_f1", "disgust_recall", "fear_surprise_confusion"]

rows = {k: json.load(open(p)) for k, p in V.items()}
base = rows["A_full"]
Path("experiments").mkdir(exist_ok=True)
with open("experiments/lab4_ablation_table.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["variant"] + KEYS + ["d_f1_macro", "d_hard_class_recall"])
    for k, r in rows.items():
        w.writerow([k] + [round(r[m], 4) for m in KEYS] +
                   [round(r["f1_macro"] - base["f1_macro"], 4),
                    round(r["hard_class_recall"] - base["hard_class_recall"], 4)])

names = list(rows)[1:]
x = range(len(names))
plt.bar([i - 0.2 for i in x], [rows[n]["f1_macro"] - base["f1_macro"] for n in names], 0.4, label="Δ Macro-F1")
plt.bar([i + 0.2 for i in x], [rows[n]["hard_class_recall"] - base["hard_class_recall"] for n in names], 0.4, label="Δ Hard-Class Recall")
plt.axhline(0, color="k", lw=0.8); plt.xticks(list(x), names, rotation=15)
plt.ylabel("Δ vs full model"); plt.legend(); plt.tight_layout()
plt.savefig("experiments/lab4_ablation_delta.png", dpi=200)
print(open("experiments/lab4_ablation_table.csv").read())