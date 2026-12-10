import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.train_proposed_text import train_one, EXP_DIR
from src.compare_text import evaluate_checkpoint

ABLATIONS = [
    {"label": "A_full",             "variant": "full_b",             "use_attention": True,  "use_residual": True,  "use_weighted_loss": True},
    {"label": "B_no_attention",     "variant": "B_no_attention",     "use_attention": False, "use_residual": True,  "use_weighted_loss": True},
    {"label": "C_no_residual",      "variant": "C_no_residual",      "use_attention": True,  "use_residual": False, "use_weighted_loss": True},
    {"label": "D_no_weighted_loss", "variant": "D_no_weighted_loss", "use_attention": True,  "use_residual": True,  "use_weighted_loss": False},
]


def run_ablation_study(epochs=25, patience=5, lr=5e-4, batch_size=64, force=False):
    EXP_DIR.mkdir(exist_ok=True)
    train_rows, table_rows = [], []
    for c in ABLATIONS:
        info = train_one(variant=c["variant"], use_attention=c["use_attention"],
                         use_residual=c["use_residual"], use_weighted_loss=c["use_weighted_loss"],
                         epochs=epochs, patience=patience, lr=lr,
                         batch_size=batch_size, force=force)
        res, _, _, _ = evaluate_checkpoint(c["variant"])
        train_rows.append({"variant": c["label"], "attention": c["use_attention"],
                           "residual": c["use_residual"], "weighted_loss": c["use_weighted_loss"],
                           "best_epoch": info["best_epoch"], "val_macro_f1": info["val_macro_f1"],
                           "train_seconds": info["train_seconds"]})
        row = {"variant": c["label"]}
        row.update(res)
        table_rows.append(row)

    train_df, table = pd.DataFrame(train_rows), pd.DataFrame(table_rows)
    full_f1 = table.loc[table["variant"] == "A_full", "macro_f1"].iloc[0]
    table["delta_macro_f1_vs_full"] = table["macro_f1"] - full_f1
    train_df.to_csv(EXP_DIR / "lab4_text_ablation_training.csv", index=False)
    table.to_csv(EXP_DIR / "lab4_ablation_table.csv", index=False)

    plt.figure(figsize=(8, 5))
    plt.bar(table["variant"], table["macro_f1"], color="#4C78A8")
    plt.ylabel("Test Macro-F1")
    plt.title("Ablation: test Macro-F1")
    plt.xticks(rotation=20)
    plt.ylim(max(0, table["macro_f1"].min() - 0.05), min(1, table["macro_f1"].max() + 0.03))
    plt.tight_layout()
    plt.savefig(EXP_DIR / "lab4_text_ablation_macro_f1.png", dpi=150)
    plt.close()

    d = table[table["variant"] != "A_full"]
    plt.figure(figsize=(7, 5))
    plt.bar(d["variant"], d["delta_macro_f1_vs_full"],
            color=["#E45756" if v < 0 else "#54A24B" for v in d["delta_macro_f1_vs_full"]])
    plt.axhline(0, color="black", linewidth=1)
    plt.ylabel("Delta Macro-F1 vs A_full")
    plt.title("Ablation: change from full model")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(EXP_DIR / "lab4_text_ablation_delta.png", dpi=150)
    plt.close()

    print(table.round(4).to_string(index=False))
    return table


def main():
    run_ablation_study()


if __name__ == "__main__":
    main()
