"""Reload saved BiLSTM weights and evaluate on the locked test split."""
import torch
from src.data_pipeline import load_config
from src.baselines.train_baselines import build_text_loaders
from src.baselines.text.bilstm import BiLSTMClassifier
from src.metrics import evaluate_model

CKPT = "saved_models/baselines/text/bilstm_best.pt"


def main():
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bs = cfg.get("bilstm", {}).get("batch_size", 64)
    _, _, test_dl, vocab, names = build_text_loaders(cfg, bs)

    ck = torch.load(CKPT, map_location=device, weights_only=False)
    meta = ck["meta"]
    model = BiLSTMClassifier(meta["vocab_size"], num_classes=meta["num_classes"],
                             emb_dim=meta.get("emb_dim", 128), hidden=meta.get("hidden", 128),
                             dropout=meta.get("dropout", 0.3)).to(device)
    model.load_state_dict(ck["state_dict"])
    print("Weights reloaded OK from", CKPT)

    example = next(iter(test_dl))[0]
    res = evaluate_model("bilstm", model, test_dl, device, names, example)

    print(f"\nTEST | acc {res['accuracy']:.4f} | macroF1 {res['f1_macro']:.4f} | "
          f"weightedF1 {res['f1_weighted']:.4f} | ROC-AUC {res['roc_auc_macro_ovr']:.4f} | "
          f"PR-AUC {res['pr_auc_macro']:.4f}")
    print(f"params {res['params_m']:.3f} M | latency {res['latency_ms_per_sample']:.3f} ms/sample "
          f"on {res['gpu_name']}")
    print("\nPer-class (weakest F1 first):")
    for n, d in sorted(res["per_class"].items(), key=lambda kv: kv[1]["f1"]):
        print(f"  {n:9s} P {d['precision']:.3f}  R {d['recall']:.3f}  F1 {d['f1']:.3f}  n={d['support']}")


if __name__ == "__main__":
    main()
