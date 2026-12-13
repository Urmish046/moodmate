"""A2 + A7: export Member B's full_b.pt as the final text model and register it in the manifest.

Usage:  python -m src.export_final_text [--src saved_models/text_proposed/full_b.pt]
"""
import argparse
import json
import os
from pathlib import Path

import torch

from src.data_pipeline import load_config
from src.enhanced_bilstm import EnhancedBiLSTM

PRE = Path("saved_models/preprocessors/text")
DST = Path("saved_models/proposed/text/enhanced_bilstm_final.pt")
MANIFEST = Path("saved_models/weights_manifest.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="saved_models/text_proposed/full_b.pt")
    a = ap.parse_args()
    if not Path(a.src).exists():
        raise SystemExit(f"{a.src} not found. Get full_b.pt from Member B (after the ablation rerun).")

    ck = torch.load(a.src, map_location="cpu", weights_only=False)
    state, info = ck["state_dict"], ck["info"]
    if not (info["use_attention"] and info["use_residual"] and info["use_weighted_loss"]):
        raise SystemExit("This is an ablation variant, not the full model.")

    vocab = json.load(open(PRE / "vocab.json"))
    classes = json.load(open(PRE / "class_map.json"))
    vocab_size, emb_dim = state["embedding.weight"].shape
    if vocab_size != len(vocab):
        raise SystemExit(f"Checkpoint vocab {vocab_size} != vocab.json {len(vocab)}")

    meta = {"vocab_size": vocab_size, "num_classes": len(classes), "emb_dim": emb_dim,
            "hidden": state["lstm.weight_hh_l0"].shape[1], "num_heads": 4, "dropout": 0.3,
            "pad_idx": 0, "max_len": load_config().get("text", {}).get("max_len", 64),
            "use_attention": True, "use_residual": True}

    model = EnhancedBiLSTM(**{k: v for k, v in meta.items() if k != "max_len"})
    model.load_state_dict(state)  # strict: fails loudly on any mismatch

    DST.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta, "info": info}, DST)

    manifest = json.load(open(MANIFEST))
    manifest["enhanced_bilstm"] = {
        "filename": DST.as_posix(),
        "params": sum(p.numel() for p in model.parameters()),
        "size_mb": round(os.path.getsize(DST) / 1e6, 3),
        "framework": "pytorch",
        "best_val_epoch": info["best_epoch"],
        "best_val_macro_f1": round(info["val_macro_f1"], 4),
    }
    json.dump(manifest, open(MANIFEST, "w"), indent=2)
    print("Exported ->", DST)
    print(json.dumps(manifest["enhanced_bilstm"], indent=2))


if __name__ == "__main__":
    main()
