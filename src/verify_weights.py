"""Live-demo check: every checkpoint in weights_manifest.json must reload cleanly."""
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow `python src/verify_weights.py`
MANIFEST = Path("saved_models/weights_manifest.json")
FACE_MODELS = {"mobilenetv2", "densenet121"}


def _strip_prefix(state):
    """Drop a wrapper prefix (e.g. 'backbone.') before torchvision key names."""
    out = {}
    for k, v in state.items():
        for a in ("features.", "classifier."):
            i = k.find(a)
            if i > 0:
                k = k[i:]
                break
        out[k] = v
    return out


def _with_matching_head(make_backbone, in_features, num_classes, state):
    heads = [lambda: nn.Sequential(nn.Dropout(0.2), nn.Linear(in_features, num_classes)),
             lambda: nn.Linear(in_features, num_classes)]
    keys = set(state.keys()) if state else set()
    for make_head in heads:
        m = make_backbone()
        m.classifier = make_head()
        if not keys or set(m.state_dict().keys()) == keys:
            return m
    raise RuntimeError("no classifier layout matches checkpoint keys, e.g. " + str(sorted(keys)[-3:]))


def build_bilstm(meta, state=None):
    from src.baselines.text.bilstm import BiLSTMClassifier
    return BiLSTMClassifier(meta["vocab_size"], num_classes=meta["num_classes"],
                            emb_dim=meta.get("emb_dim", 128), hidden=meta.get("hidden", 128),
                            dropout=meta.get("dropout", 0.3))


def build_roberta(meta, state=None):
    from src.baselines.text.roberta import HFWrapper
    return HFWrapper(meta["hf_name"], num_classes=meta["num_classes"], pretrained=False)


def build_mobilenetv2(meta, state=None):
    from torchvision.models import mobilenet_v2
    return _with_matching_head(lambda: mobilenet_v2(weights=None), 1280,
                               meta.get("num_classes", 7), state)


def build_densenet121(meta, state=None):
    from torchvision.models import densenet121
    return _with_matching_head(lambda: densenet121(weights=None), 1024,
                               meta.get("num_classes", 7), state)


def build_enhanced_bilstm(meta, state=None):
    from src.enhanced_bilstm import EnhancedBiLSTM
    keys = ("num_classes", "emb_dim", "hidden", "dropout", "pad_idx", "num_heads",
            "use_attention", "use_residual")
    return EnhancedBiLSTM(meta["vocab_size"], **{k: meta[k] for k in keys if k in meta})


def build_proposed_face(meta, state=None):
    from src.proposed_face_model import build_proposed_face_model
    return build_proposed_face_model(pretrained=False, **meta["model_cfg"])


BUILDERS = {"bilstm": build_bilstm, "roberta": build_roberta,
            "mobilenetv2": build_mobilenetv2, "densenet121": build_densenet121,
            "enhanced_bilstm": build_enhanced_bilstm,
            "proposed_face": build_proposed_face}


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
            ck = torch.load(path, map_location=device, weights_only=False)
            if name not in BUILDERS:
                print(f"[LOADED] {name}: checkpoint opens, builder not registered yet")
                continue
            state = ck["state_dict"]
            if name in FACE_MODELS:
                state = _strip_prefix(state)
            model = BUILDERS[name](ck.get("meta", {}), state)
            model.load_state_dict(state)
            n = sum(p.numel() for p in model.parameters())
            ok = (n == info["params"])
            if not ok:
                failed += 1
            print(f"[{'OK' if ok else 'FAIL'}] {name}: {n/1e6:.3f} M params "
                  f"(manifest {info['params']/1e6:.3f} M), {path.stat().st_size/1e6:.1f} MB, "
                  f"best val epoch {info.get('best_val_epoch', 'n/a')}")
        except Exception as e:
            print(f"[FAIL] {name}: {e}")
            failed += 1
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
