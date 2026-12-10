import time

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, confusion_matrix, roc_auc_score,
                             average_precision_score, roc_curve, precision_recall_curve)
from sklearn.preprocessing import label_binarize

from src.text_adapter import DEVICE, MEMBER_A_CKPT, load_state
from src.train_proposed_text import (EXP_DIR, ckpt_path, count_params, get_logits,
                                     load_data, make_model)

BASELINE_CSV = EXP_DIR / "lab3_text_baselines.csv"
PROPOSED_NAME = "Proposed (GloVe BiLSTM+Attn+Res)"


def load_model(variant):
    """variant='member_a' -> Member A ka official checkpoint; baaki Member B ke trained variants."""
    data = load_data()
    if variant == "member_a":
        state = load_state(MEMBER_A_CKPT)
        info = {"variant": "member_a", "use_attention": True, "use_residual": True}
    else:
        ck = torch.load(ckpt_path(variant), map_location="cpu", weights_only=False)
        state, info = ck["state_dict"], ck["info"]
    model = make_model(data, info["use_attention"], info["use_residual"])
    try:
        model.load_state_dict(state)
    except RuntimeError as e:
        raise RuntimeError("Checkpoint is model se match nahi karta (vocab size ya architecture "
                           "alag). Member A ka vocab/config wahi hona chahiye jo data_pipeline "
                           "deta hai.\n" + str(e)[:800])
    model.eval()
    return model, info


@torch.no_grad()
def predict_probs(model, loader):
    probs, ys = [], []
    for x, y in loader:
        logits = get_logits(model, x.to(DEVICE))
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys)


@torch.no_grad()
def measure_latency_ms(model, loader, n=200, warmup=20):
    xs = torch.cat([x for x, _ in loader])[:n]
    for i in range(min(warmup, len(xs))):
        get_logits(model, xs[i:i + 1].to(DEVICE))
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for i in range(len(xs)):
        get_logits(model, xs[i:i + 1].to(DEVICE))
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / len(xs) * 1000


def compute_metrics(y_true, probs):
    pred = probs.argmax(1)
    k = probs.shape[1]
    ybin = label_binarize(y_true, classes=list(range(k)))
    out = {"accuracy": accuracy_score(y_true, pred),
           "macro_precision": precision_score(y_true, pred, average="macro", zero_division=0),
           "macro_recall": recall_score(y_true, pred, average="macro", zero_division=0),
           "macro_f1": f1_score(y_true, pred, average="macro", zero_division=0),
           "weighted_f1": f1_score(y_true, pred, average="weighted", zero_division=0)}
    try:
        out["roc_auc_macro"] = roc_auc_score(ybin, probs, average="macro")
        out["pr_auc_macro"] = average_precision_score(ybin, probs, average="macro")
    except ValueError:
        out["roc_auc_macro"] = out["pr_auc_macro"] = float("nan")
    return out


def evaluate_checkpoint(variant):
    model, info = load_model(variant)
    data = load_data()
    probs, y_true = predict_probs(model, data["test"])
    res = compute_metrics(y_true, probs)
    res.update({"params": count_params(model),
                "latency_ms": measure_latency_ms(model, data["test"])})
    return res, probs, y_true, info


def plot_confusion(y_true, pred, names):
    cm = confusion_matrix(y_true, pred, labels=list(range(len(names))))
    cmn = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=names, yticklabels=names, ax=axes[0])
    axes[0].set_title("Confusion matrix (counts)")
    sns.heatmap(cmn, annot=True, fmt=".2f", cmap="Blues", xticklabels=names, yticklabels=names, ax=axes[1])
    axes[1].set_title("Confusion matrix (row-normalised)")
    for ax in axes:
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    plt.tight_layout()
    plt.savefig(EXP_DIR / "lab4_text_confusion_matrix.png", dpi=150)
    plt.close()


def plot_roc_pr(y_true, probs, names):
    ybin = label_binarize(y_true, classes=list(range(len(names))))
    plt.figure(figsize=(7, 6))
    for i, n in enumerate(names):
        fpr, tpr, _ = roc_curve(ybin[:, i], probs[:, i])
        plt.plot(fpr, tpr, label=f"{n} (AUC {roc_auc_score(ybin[:, i], probs[:, i]):.3f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC (one-vs-rest)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(EXP_DIR / "lab4_text_roc.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 6))
    for i, n in enumerate(names):
        p, r, _ = precision_recall_curve(ybin[:, i], probs[:, i])
        plt.plot(r, p, label=f"{n} (AP {average_precision_score(ybin[:, i], probs[:, i]):.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall (one-vs-rest)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(EXP_DIR / "lab4_text_pr.png", dpi=150)
    plt.close()


def save_failure_cases(y_true, probs, names, top_n=50):
    data = load_data()
    texts = data["df"].loc[data["test_idx"], "text"].tolist()
    pred = probs.argmax(1)
    rows = [{"text": texts[i], "true": names[y_true[i]], "predicted": names[pred[i]],
             "confidence": float(probs[i, pred[i]])} for i in np.where(pred != y_true)[0]]
    df = pd.DataFrame(rows).sort_values("confidence", ascending=False).head(top_n).reset_index(drop=True)
    df.to_csv(EXP_DIR / "lab4_text_failure_cases.csv", index=False)
    return df


def run_comparison(variant="member_a"):
    EXP_DIR.mkdir(exist_ok=True)
    names = load_data()["names"]
    res, probs, y_true, _ = evaluate_checkpoint(variant)
    pred = probs.argmax(1)
    plot_confusion(y_true, pred, names)
    plot_roc_pr(y_true, probs, names)
    save_failure_cases(y_true, probs, names)
    report = classification_report(y_true, pred, target_names=names, digits=4, zero_division=0)
    (EXP_DIR / "lab4_text_classification_report.txt").write_text(report)
    print(report)

    frames = []
    if BASELINE_CSV.exists():
        base = pd.read_csv(BASELINE_CSV)
        if base["macro_f1"].isna().any():
            print("WARNING: lab3_text_baselines.csv mein macro_f1 khali hai (Cell 8 bharein).")
        frames.append(base)
    else:
        print("WARNING: lab3_text_baselines.csv nahi mili (Cell 8).")
    row = {"model": PROPOSED_NAME}
    row.update(res)
    frames.append(pd.DataFrame([row]))
    master = pd.concat(frames, ignore_index=True)
    master.to_csv(EXP_DIR / "lab4_text_master_table.csv", index=False)
    print(master.round(4).to_string(index=False))
    return master


def main():
    run_comparison()


if __name__ == "__main__":
    main()
