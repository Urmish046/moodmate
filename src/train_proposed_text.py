import argparse
import copy
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score

from src.data_pipeline import get_text_splits, encode, load_config
from src.text_adapter import DEVICE, build_model

SEED = 42
CKPT_DIR = Path("saved_models/text_proposed")
EXP_DIR = Path("experiments")
_CACHE = {}


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ckpt_path(variant):
    return CKPT_DIR / f"{variant}.pt"


def load_data(batch_size=64):
    if batch_size in _CACHE:
        return _CACHE[batch_size]
    cfg = load_config()
    df, (tr, va, te), vocab, names = get_text_splits(cfg)
    max_len = cfg.get("text", {}).get("max_len", 64)

    def make(idx, shuffle):
        X = torch.tensor([encode(t, vocab, max_len) for t in df.loc[idx, "text"]],
                         dtype=torch.long)
        y = torch.tensor(df.loc[idx, "label"].to_numpy(dtype=np.int64))
        return DataLoader(TensorDataset(X, y), batch_size=batch_size,
                          shuffle=shuffle, num_workers=0)

    data = {"df": df, "test_idx": list(te), "vocab": vocab, "names": list(names),
            "train": make(tr, True), "val": make(va, False), "test": make(te, False),
            "train_labels": df.loc[tr, "label"].to_numpy(dtype=np.int64)}
    _CACHE[batch_size] = data
    return data


def make_model(data, use_attention=True, use_residual=True):
    return build_model(len(data["vocab"]), len(data["names"]), use_attention, use_residual)


def get_logits(model, x):
    out = model(x)
    return out[0] if isinstance(out, tuple) else out


def count_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


@torch.no_grad()
def evaluate_loader(model, loader, criterion=None):
    model.eval()
    preds, ys, total, n = [], [], 0.0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = get_logits(model, x)
        if criterion is not None:
            total += criterion(logits, y).item() * len(y)
        n += len(y)
        preds.append(logits.argmax(1).cpu().numpy())
        ys.append(y.cpu().numpy())
    preds, ys = np.concatenate(preds), np.concatenate(ys)
    return {"loss": total / max(n, 1),
            "acc": float(accuracy_score(ys, preds)),
            "macro_f1": float(f1_score(ys, preds, average="macro", zero_division=0))}


def train_one(variant="full_b", use_attention=True, use_residual=True,
              use_weighted_loss=True, epochs=25, patience=5, lr=5e-4,
              batch_size=64, weight_decay=1e-2, clip=1.0, seed=SEED, force=False):
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    EXP_DIR.mkdir(exist_ok=True)
    path = ckpt_path(variant)
    if path.exists() and not force:
        info = torch.load(path, map_location="cpu", weights_only=False)["info"]
        print(f"[{variant}] checkpoint maujood hai, training skip (force=True se dobara).")
        return info

    set_seed(seed)
    data = load_data(batch_size)
    model = make_model(data, use_attention, use_residual)
    k = len(data["names"])

    weight = None
    if use_weighted_loss:
        counts = np.bincount(data["train_labels"], minlength=k)
        w = len(data["train_labels"]) / (k * np.maximum(counts, 1))
        weight = torch.tensor(w, dtype=torch.float32, device=DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weight)
    eval_criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2)

    best_f1, best_epoch, best_state, bad, history = -1.0, 0, None, 0, []
    start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        run, n = 0.0, 0
        for x, y in data["train"]:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(get_logits(model, x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
            run += loss.item() * len(y)
            n += len(y)
        val = evaluate_loader(model, data["val"], eval_criterion)
        scheduler.step(val["macro_f1"])
        history.append({"epoch": epoch, "train_loss": run / n, "val_loss": val["loss"],
                        "val_acc": val["acc"], "val_macro_f1": val["macro_f1"],
                        "lr": optimizer.param_groups[0]["lr"]})
        print(f"[{variant}] epoch {epoch:02d} | train_loss {run / n:.4f} | "
              f"val_loss {val['loss']:.4f} | val_acc {val['acc']:.4f} | "
              f"val_macro_f1 {val['macro_f1']:.4f}")
        if val["macro_f1"] > best_f1:
            best_f1, best_epoch, bad = val["macro_f1"], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                print(f"[{variant}] early stopping epoch {epoch} par")
                break

    info = {"variant": variant, "use_attention": bool(use_attention),
            "use_residual": bool(use_residual), "use_weighted_loss": bool(use_weighted_loss),
            "best_epoch": int(best_epoch), "epochs_run": int(len(history)),
            "val_macro_f1": float(best_f1), "train_seconds": float(time.time() - start),
            "params": count_params(model)}
    torch.save({"state_dict": best_state, "info": info}, path)
    pd.DataFrame(history).to_csv(EXP_DIR / f"lab4_text_history_{variant}.csv", index=False)
    print(f"[{variant}] saved -> {path} | best val macro-F1 {best_f1:.4f} (epoch {best_epoch})")
    return info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    print(train_one(variant="full_b", epochs=a.epochs, patience=a.patience,
                    lr=a.lr, batch_size=a.batch_size, force=a.force))


if __name__ == "__main__":
    main()
