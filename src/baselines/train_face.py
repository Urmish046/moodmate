"""Two-stage fine-tuning (frozen backbone -> full) with early stopping on val macro-F1."""
import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from src.baselines.face.mobilenet import build_mobilenet_v2, set_backbone_trainable
from src.face_pipeline import get_face_loaders, load_config

CKPT_DIR = Path("saved_models/baselines/face")
EXP_DIR = Path("experiments")
MANIFEST = Path("saved_models/weights_manifest.json")


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@torch.no_grad()
def evaluate(model, dl, device):
    model.eval()
    crit = nn.CrossEntropyLoss(reduction="sum")
    ys, ps, tot = [], [], 0.0
    for x, y in dl:
        x, y = x.to(device), y.to(device)
        out = model(x)
        tot += crit(out, y).item()
        ps.append(out.argmax(1).cpu()); ys.append(y.cpu())
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    return tot / len(y), float((y == p).mean()), float(f1_score(y, p, average="macro"))


def run_stage(tag, model, train_dl, val_dl, device, epochs, lr, patience, state, history, ckpt_path):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    crit, bad = nn.CrossEntropyLoss(), 0
    for _ in range(epochs):
        state["epoch"] += 1
        model.train()
        if tag == "stage1":
            model.features.eval()  # keep BatchNorm stats frozen while backbone is frozen
        tl, n, t0 = 0.0, 0, time.time()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item() * len(y); n += len(y)
        vl, va, vf = evaluate(model, val_dl, device)
        history.append({"epoch": state["epoch"], "stage": tag, "train_loss": tl / n,
                        "val_loss": vl, "val_acc": va, "val_macro_f1": vf})
        print(f"[{tag}] ep{state['epoch']:02d} train_loss={tl/n:.4f} val_acc={va:.4f} "
              f"val_f1={vf:.4f} ({time.time()-t0:.0f}s)")
        if vf > state["best_f1"]:
            state.update(best_f1=vf, best_epoch=state["epoch"])
            torch.save({"state_dict": model.state_dict(),
                        "meta": {"best_val_epoch": state["epoch"], "best_val_macro_f1": vf}}, ckpt_path)
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print(f"early stop ({tag})"); break


def update_manifest(key, entry):
    m = json.load(open(MANIFEST)) if MANIFEST.exists() else {}
    m[key] = entry
    json.dump(m, open(MANIFEST, "w"), indent=2)


def save_curves(name, history):
    EXP_DIR.mkdir(exist_ok=True)
    json.dump(history, open(EXP_DIR / f"{name}_history.json", "w"))
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train loss")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="val loss"); ax[0].legend(); ax[0].set_xlabel("epoch")
    ax[1].plot(ep, [h["val_acc"] for h in history], label="val acc")
    ax[1].plot(ep, [h["val_macro_f1"] for h in history], label="val macro-F1"); ax[1].legend(); ax[1].set_xlabel("epoch")
    fig.tight_layout(); fig.savefig(EXP_DIR / f"{name}_curves.png", dpi=150); plt.close(fig)


def train_mobilenet(cfg, e1=None, e2=None):
    fc = cfg["face"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(cfg.get("seed", 42))
    train_dl, val_dl, _, names = get_face_loaders(cfg)
    model = build_mobilenet_v2(len(names), pretrained=True).to(device)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = CKPT_DIR / "mobilenetv2_best.pt"
    state, history = {"epoch": 0, "best_f1": -1.0, "best_epoch": 0}, []

    set_backbone_trainable(model, False)  # stage 1: head only
    run_stage("stage1", model, train_dl, val_dl, device, e1 or fc["epochs_stage1"],
              fc["lr_stage1"], fc["patience"], state, history, ckpt)

    model.load_state_dict(torch.load(ckpt, map_location=device)["state_dict"])  # start from best
    set_backbone_trainable(model, True)  # stage 2: fine-tune all
    run_stage("stage2", model, train_dl, val_dl, device, e2 or fc["epochs_stage2"],
              fc["lr_stage2"], fc["patience"], state, history, ckpt)

    params = sum(p.numel() for p in model.parameters())
    update_manifest("mobilenetv2", {"filename": str(ckpt).replace("\\", "/"), "params": params,
                                    "size_mb": round(ckpt.stat().st_size / 1e6, 2),
                                    "framework": "pytorch", "best_val_epoch": state["best_epoch"],
                                    "best_val_macro_f1": round(state["best_f1"], 4)})
    save_curves("mobilenetv2", history)
    print("best epoch", state["best_epoch"], "best val macro-F1", round(state["best_f1"], 4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mobilenet", choices=["mobilenet"])
    ap.add_argument("--epochs1", type=int, default=None, help="override stage-1 epochs (smoke test)")
    ap.add_argument("--epochs2", type=int, default=None, help="override stage-2 epochs (smoke test)")
    a = ap.parse_args()
    train_mobilenet(load_config(), a.epochs1, a.epochs2)