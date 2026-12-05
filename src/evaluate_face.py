"""Reload saved MobileNetV2 weights and evaluate on the locked test split (shared metrics)."""
import torch

from src.baselines.face.mobilenet import build_mobilenet_v2
from src.face_pipeline import get_face_loaders, load_config
from src.metrics import evaluate_model

CKPT = "saved_models/baselines/face/mobilenetv2_best.pt"


def main():
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_dl, names = get_face_loaders(cfg)

    ck = torch.load(CKPT, map_location=device)
    model = build_mobilenet_v2(len(names), pretrained=False).to(device)
    model.load_state_dict(ck["state_dict"])
    print("Weights reloaded OK from", CKPT)

    example = next(iter(test_dl))[0]  # same convention as evaluate_bilstm.py
    res = evaluate_model("mobilenetv2", model, test_dl, device, names, example)

    print(f"\nTEST | acc {res['accuracy']:.4f} | macroF1 {res['f1_macro']:.4f} | "
          f"weightedF1 {res['f1_weighted']:.4f} | ROC-AUC {res['roc_auc_macro_ovr']:.4f} | "
          f"PR-AUC {res['pr_auc_macro']:.4f}")
    print(f"params {res['params_m']:.3f} M | latency {res['latency_ms_per_sample']:.3f} ms/sample")
    print("\nPer-class (weakest F1 first):")
    for n, d in sorted(res["per_class"].items(), key=lambda kv: kv[1]["f1"]):
        print(f"  {n:9s} P {d['precision']:.3f}  R {d['recall']:.3f}  F1 {d['f1']:.3f}  n={d['support']}")


if __name__ == "__main__":
    main()