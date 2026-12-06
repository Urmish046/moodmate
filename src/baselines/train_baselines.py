"""M2: Shared training loop (early stopping + best checkpoint + manifest update)."""
import argparse, json, os, random, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, accuracy_score
from torch.utils.data import DataLoader, TensorDataset

from src.data_pipeline import get_text_splits, encode, load_config

MANIFEST = Path("saved_models/weights_manifest.json")
EXP_DIR = Path("experiments")


def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def build_text_loaders(cfg, batch_size):
    df, (tr, va, te), vocab, names = get_text_splits(cfg)
    max_len = cfg.get("text", {}).get("max_len", 64)

    def make(ix, shuffle):
        X = torch.tensor([encode(t, vocab, max_len) for t in df.loc[ix, "text"]])
        y = torch.tensor(df.loc[ix, "label"].values)
        return DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=shuffle)

    return make(tr, True), make(va, False), make(te, False), vocab, names


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        logits = model(x.to(device))
        ps.append(logits.argmax(1).cpu()); ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def fit(model, train_dl, val_dl, device, ckpt_path, epochs, lr, patience, extra_meta=None, best_f1_init=-1.0):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    hist = {"train_loss": [], "val_acc": [], "val_macro_f1": []}
    best_f1, best_ep, bad = best_f1_init, 0, 0
    ckpt_path = Path(ckpt_path); ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    for ep in range(1, epochs + 1):
        model.train(); total = 0.0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); total += loss.item() * len(y)
        yt, yp = predict(model, val_dl, device)
        acc, f1 = accuracy_score(yt, yp), f1_score(yt, yp, average="macro")
        hist["train_loss"].append(total / len(train_dl.dataset))
        hist["val_acc"].append(acc); hist["val_macro_f1"].append(f1)
        print(f"epoch {ep:02d} | loss {hist['train_loss'][-1]:.4f} | val acc {acc:.4f} | val macroF1 {f1:.4f}")
        if f1 > best_f1:
            best_f1, best_ep, bad = f1, ep, 0
            torch.save({"state_dict": model.state_dict(), "meta": extra_meta or {}}, ckpt_path)
        else:
            bad += 1
            if bad >= patience:
                print(f"Early stopping at epoch {ep} (best epoch {best_ep})"); break
    return hist, best_ep, best_f1


def update_manifest(name, ckpt_path, model, best_ep, best_f1, framework="pytorch"):
    m = json.load(open(MANIFEST)) if MANIFEST.exists() else {}
    m[name] = {
        "filename": str(ckpt_path),
        "params": sum(p.numel() for p in model.parameters()),
        "size_mb": round(os.path.getsize(ckpt_path) / 1e6, 3),
        "framework": framework,
        "best_val_epoch": best_ep,
        "best_val_macro_f1": round(best_f1, 4),
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    json.dump(m, open(MANIFEST, "w"), indent=2)


def save_curves(name, hist):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    EXP_DIR.mkdir(exist_ok=True)
    json.dump(hist, open(EXP_DIR / f"{name}_history.json", "w"))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(hist["train_loss"]); ax[0].set_title(f"{name}: train loss"); ax[0].set_xlabel("epoch")
    ax[1].plot(hist["val_acc"], label="val acc"); ax[1].plot(hist["val_macro_f1"], label="val macro-F1")
    ax[1].legend(); ax[1].set_title(f"{name}: validation"); ax[1].set_xlabel("epoch")
    fig.tight_layout(); fig.savefig(EXP_DIR / f"{name}_curves.png", dpi=150); plt.close(fig)


def train_bilstm(cfg, device):
    from src.baselines.text.bilstm import BiLSTMClassifier
    bcfg = cfg.get("bilstm", {})
    train_dl, val_dl, test_dl, vocab, names = build_text_loaders(cfg, bcfg.get("batch_size", 64))
    model = BiLSTMClassifier(len(vocab), num_classes=len(names),
                             emb_dim=bcfg.get("emb_dim", 128), hidden=bcfg.get("hidden", 128),
                             dropout=bcfg.get("dropout", 0.3))
    ckpt = Path("saved_models/baselines/text/bilstm_best.pt")
    meta = {"vocab_size": len(vocab), "num_classes": len(names)}
    hist, ep, f1 = fit(model, train_dl, val_dl, device, ckpt,
                       epochs=bcfg.get("epochs", 20), lr=bcfg.get("lr", 1e-3),
                       patience=bcfg.get("patience", 4), extra_meta=meta)
    update_manifest("bilstm", ckpt, model, ep, f1)
    save_curves("bilstm", hist)


# Teammates: add your own function above and register it here.
MODELS = {"bilstm": train_bilstm}

def train_roberta(cfg, device):
    from src.baselines.text.roberta import train_roberta as _run
    _run(cfg, device)


MODELS["roberta"] = train_roberta


def train_densenet(cfg, device):
    from src.face_pipeline import get_face_loaders
    from src.baselines.face.densenet121 import build_densenet121, set_backbone_trainable
    fc = cfg["face"]
    train_dl, val_dl, test_dl, names = get_face_loaders(cfg)
    model = build_densenet121(num_classes=len(names)).to(device)
    ckpt = Path("saved_models/baselines/face/densenet121_best.pt")
    meta = {"num_classes": len(names), "arch": "densenet121"}

    # Stage 1: backbone frozen, train the new head only
    set_backbone_trainable(model, False)
    h1, ep1, f1_1 = fit(model, train_dl, val_dl, device, ckpt,
                        epochs=fc["epochs_stage1"], lr=fc["lr_stage1"],
                        patience=fc["patience"], extra_meta=meta)

    # Stage 2: reload best stage-1 weights, unfreeze everything, low lr
    model.load_state_dict(torch.load(ckpt, map_location=device)["state_dict"])
    set_backbone_trainable(model, True)
    h2, ep2, f1_2 = fit(model, train_dl, val_dl, device, ckpt,
                        epochs=fc["epochs_stage2"], lr=fc["lr_stage2"],
                        patience=fc["patience"], extra_meta=meta, best_f1_init=f1_1)

    if f1_2 > f1_1:      # stage 2 improved and overwrote the checkpoint
        best_ep, best_f1 = len(h1["train_loss"]) + ep2, f1_2
    else:                # stage 2 never beat stage 1; checkpoint is still stage 1
        best_ep, best_f1 = ep1, f1_1
    hist = {k: h1[k] + h2[k] for k in h1}
    update_manifest("densenet121", ckpt, model, best_ep, best_f1)
    save_curves("densenet121", hist)


MODELS["densenet121"] = train_densenet


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    args = ap.parse_args()
    cfg = load_config()
    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    MODELS[args.model](cfg, device)
