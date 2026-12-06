"""M3: Shared multi-metric evaluation (reused by all baselines and Lab 4)."""
import json, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.preprocessing import label_binarize

EXP_DIR = Path("experiments")
TABLE_PATH = EXP_DIR / "lab3_baselines_table.csv"
TABLE_COLS = ["model", "accuracy", "precision_macro", "recall_macro", "f1_macro",
              "precision_weighted", "recall_weighted", "f1_weighted",
              "roc_auc_macro_ovr", "pr_auc_macro", "params_m", "latency_ms_per_sample"]


def compute_metrics(y_true, y_prob, class_names):
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    labels = list(range(len(class_names)))
    y_pred = y_prob.argmax(1)
    res = {"accuracy": float(accuracy_score(y_true, y_pred))}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=avg, zero_division=0)
        res[f"precision_{avg}"], res[f"recall_{avg}"], res[f"f1_{avg}"] = float(p), float(r), float(f)
    Y = label_binarize(y_true, classes=labels)
    try:
        res["roc_auc_macro_ovr"] = float(roc_auc_score(Y, y_prob, average="macro"))
        res["pr_auc_macro"] = float(average_precision_score(Y, y_prob, average="macro"))
    except ValueError:
        res["roc_auc_macro_ovr"] = res["pr_auc_macro"] = float("nan")
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0)
    res["per_class"] = {n: {"precision": float(p[i]), "recall": float(r[i]),
                            "f1": float(f[i]), "support": int(s[i])}
                        for i, n in enumerate(class_names)}
    res["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return res


def plot_confusion_matrix(cm, class_names, path, title=""):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.asarray(cm, dtype=float)
    norm = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
    n = len(class_names)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n)); ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticks(range(n)); ax.set_yticklabels(class_names)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.colorbar(im); fig.tight_layout()
    fig.savefig(path, dpi=150); plt.close(fig)


@torch.no_grad()
def collect_probs(model, loader, device, logits_fn=None):
    fn = logits_fn or (lambda m, x: m(x))
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(torch.softmax(fn(model, x.to(device)), dim=1).cpu()); ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


@torch.no_grad()
def measure_latency_ms(model, example_input, device, runs=100, warmup=10, logits_fn=None):
    """Average inference time in ms for ONE sample (batch size 1)."""
    fn = logits_fn or (lambda m, x: m(x))
    model.eval()
    x = example_input[:1].to(device)
    for _ in range(warmup):
        fn(model, x)
    if device.type == "cuda": torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        fn(model, x)
    if device.type == "cuda": torch.cuda.synchronize()
    return (time.perf_counter() - t0) / runs * 1000.0


def update_table(res, path=TABLE_PATH):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    row = {k: res.get(k) for k in TABLE_COLS}
    df = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=TABLE_COLS)
    df = df[df["model"] != row["model"]]
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.round(4).to_csv(path, index=False)


def evaluate_model(name, model, loader, device, class_names, example_input,
                   logits_fn=None, out_dir=EXP_DIR):
    """Main entry point. Works for any model whose forward(x) returns logits."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    y_true, y_prob = collect_probs(model, loader, device, logits_fn)
    res = compute_metrics(y_true, y_prob, class_names)
    res["model"] = name
    res["evaluation_device"] = str(device)
    res["gpu_name"] = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    res["params_m"] = sum(p.numel() for p in model.parameters()) / 1e6
    res["latency_ms_per_sample"] = measure_latency_ms(model, example_input, device, logits_fn=logits_fn)
    plot_confusion_matrix(res["confusion_matrix"], class_names,
                          out_dir / f"{name}_confusion_matrix.png", f"{name} (test)")
    json.dump(res, open(out_dir / f"{name}_test_metrics.json", "w"), indent=2)
    update_table(res)
    return res
