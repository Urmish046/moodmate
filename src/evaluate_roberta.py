"""B: Reload saved RoBERTa weights and evaluate on the locked test split."""
import torch
from src.data_pipeline import load_config
from src.baselines.text.roberta import HFWrapper, build_roberta_loaders
from src.metrics import evaluate_model

CKPT = "saved_models/baselines/text/roberta_best.pt"


def main():
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rcfg = cfg.get("roberta", {})
    _, _, test_dl, names = build_roberta_loaders(
        cfg, rcfg.get("batch_size", 32), rcfg.get("max_len", 64))

    ck = torch.load(CKPT, map_location=device)
    meta = ck["meta"]
    model = HFWrapper(meta["hf_name"], num_classes=meta["num_classes"], pretrained=False).to(device)
    model.load_state_dict(ck["state_dict"])
    print("Weights reloaded OK from", CKPT)

    example = next(iter(test_dl))[0]
    res = evaluate_model("roberta", model, test_dl, device, names, example)

    print(f"\nTEST | acc {res['accuracy']:.4f} | macroF1 {res['f1_macro']:.4f} | "
          f"weightedF1 {res['f1_weighted']:.4f} | ROC-AUC {res['roc_auc_macro_ovr']:.4f} | "
          f"PR-AUC {res['pr_auc_macro']:.4f}")
    print(f"params {res['params_m']:.3f} M | latency {res['latency_ms_per_sample']:.3f} ms/sample")
    print("\nPer-class (weakest F1 first):")
    for n, d in sorted(res["per_class"].items(), key=lambda kv: kv[1]["f1"]):
        print(f"  {n:9s} P {d['precision']:.3f}  R {d['recall']:.3f}  F1 {d['f1']:.3f}  n={d['support']}")


if __name__ == "__main__":
    main()
