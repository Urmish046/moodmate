"""Live-demo check: every checkpoint in weights_manifest.json must reload cleanly."""
import json
import sys
from pathlib import Path

import torch

MANIFEST = Path("saved_models/weights_manifest.json")


def build_bilstm(meta):
    from src.baselines.text.bilstm import BiLSTMClassifier
    return BiLSTMClassifier(meta["vocab_size"], num_classes=meta["num_classes"])


def build_roberta(meta):
    from src.baselines.text.roberta import HFWrapper
    return HFWrapper(meta["hf_name"], num_classes=meta["num_classes"], pretrained=False)


# Face models: C and D add their builders here (mobilenetv2, densenet121).
BUILDERS = {"bilstm": build_bilstm, "roberta": build_roberta}


def main():
    manifest = json.load(open(MANIFEST))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    failed = 0
    for name, info in manifest.items():
        path = Path(info["filename"])
        if not path.exists():
            print(f"[FAIL] {name}: file missing -> run: python scripts/download_weights.py")
            failed += 1
            continue
        try:
            ck = torch.load(path, map_location=device)
            if name not in BUILDERS:
                print(f"[LOADED] {name}: checkpoint opens, builder not registered yet")
                continue
            model = BUILDERS[name](ck.get("meta", {}))
            model.load_state_dict(ck["state_dict"])
            n = sum(p.numel() for p in model.parameters())
            ok = (n == info["params"])
            print(f"[{'OK' if ok else 'WARN'}] {name}: {n/1e6:.3f} M params "
                  f"(manifest {info['params']/1e6:.3f} M), {path.stat().st_size/1e6:.1f} MB, "
                  f"best val epoch {info['best_val_epoch']}")
        except Exception as e:
            print(f"[FAIL] {name}: {e}")
            failed += 1
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
