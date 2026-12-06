"""D: Reload every checkpoint in weights_manifest.json and evaluate on the locked test splits.

Regenerates experiments/lab3_baselines_table.csv, <model>_confusion_matrix.png and
<model>_test_metrics.json. Run on ONE device (same Colab T4) so latencies are comparable.
Usage: python -m src.evaluate_all [--only bilstm densenet121]
"""
import argparse, json
from pathlib import Path

import pandas as pd
import torch

from src.data_pipeline import load_config
from src.metrics import evaluate_model, TABLE_PATH

MANIFEST = Path("saved_models/weights_manifest.json")


def _load(path, device):
    return torch.load(path, map_location=device)


def eval_bilstm(entry, cfg, device):
    from src.baselines.train_baselines import build_text_loaders
    from src.baselines.text.bilstm import BiLSTMClassifier
    ck = _load(entry["filename"], device)
    meta = ck["meta"]
    _, _, test_dl, _, names = build_text_loaders(cfg, cfg.get("bilstm", {}).get("batch_size", 64))
    model = BiLSTMClassifier(meta["vocab_size"], num_classes=meta["num_classes"]).to(device)
    model.load_state_dict(ck["state_dict"])
    return "bilstm", model, test_dl, names


def eval_roberta(entry, cfg, device):
    from src.baselines.train_baselines import build_roberta_loaders
    from src.baselines.text.roberta import HFWrapper
    ck = _load(entry["filename"], device)
    meta = ck["meta"]
    loaders = build_roberta_loaders(cfg, cfg.get("roberta", {}).get("batch_size", 32))
    test_dl, names = loaders[2], loaders[-1]
    model = HFWrapper(meta.get("hf_name", "roberta-base"), num_classes=meta["num_classes"]).to(device)
    model.load_state_dict(ck["state_dict"])
    return "roberta", model, test_dl, names


def eval_mobilenet(entry, cfg, device):
    from src.face_pipeline import get_face_loaders
    from src.baselines.face.mobilenet import build_mobilenet_v2
    ck = _load(entry["filename"], device)
    _, _, test_dl, names = get_face_loaders(cfg)
    model = build_mobilenet_v2(num_classes=len(names), pretrained=False).to(device)
    model.load_state_dict(ck["state_dict"])
    return "mobilenetv2", model, test_dl, names


def eval_densenet(entry, cfg, device):
    from src.face_pipeline import get_face_loaders
    from src.baselines.face.densenet121 import build_densenet121
    ck = _load(entry["filename"], device)
    _, _, test_dl, names = get_face_loaders(cfg)
    model = build_densenet121(num_classes=len(names), pretrained=False).to(device)
    model.load_state_dict(ck["state_dict"])
    return "densenet121", model, test_dl, names


BUILDERS = {"bilstm": eval_bilstm, "roberta": eval_roberta,
            "mobilenetv2": eval_mobilenet, "densenet121": eval_densenet}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(BUILDERS))
    args = ap.parse_args()

    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    manifest = json.load(open(MANIFEST))
    results = {}

    for key, builder in BUILDERS.items():
        if args.only and key not in args.only:
            continue
        if key not in manifest:
            print(f"[SKIP] {key}: not in manifest"); continue
        entry = manifest[key]
        if not Path(entry["filename"]).exists():
            print(f"[SKIP] {key}: weights file missing ({entry['filename']}). "
                  "Get it via B's download script / Git LFS."); continue
        try:
            name, model, test_dl, names = builder(entry, cfg, device)
            print(f"[OK] {key}: weights reloaded from {entry['filename']}")
            example = next(iter(test_dl))[0]
            res = evaluate_model(name, model, test_dl, device, names, example)
            results[name] = res
            print(f"     acc {res['accuracy']:.4f} | macroF1 {res['f1_macro']:.4f} | "
                  f"ROC-AUC {res['roc_auc_macro_ovr']:.4f} | PR-AUC {res['pr_auc_macro']:.4f} | "
                  f"{res['params_m']:.3f} M | {res['latency_ms_per_sample']:.3f} ms/sample")
            del model; torch.cuda.empty_cache()
        except Exception as e:
            print(f"[FAIL] {key}: {type(e).__name__}: {e}")

    if Path(TABLE_PATH).exists():
        print("\n=== experiments/lab3_baselines_table.csv ===")
        print(pd.read_csv(TABLE_PATH).to_string(index=False))


if __name__ == "__main__":
    main()
