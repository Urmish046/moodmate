"""Baseline 2: RoBERTa-base fine-tuned for 6-class emotion classification (text branch)."""
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

HF_NAME = "roberta-base"
TOK_DIR = Path("saved_models/preprocessors/text/roberta_tokenizer")


class HFWrapper(nn.Module):
    """forward(input_ids) -> logits, so fit() and evaluate_model() work unchanged."""

    def __init__(self, name=HF_NAME, num_classes=6, pretrained=True):
        super().__init__()
        from transformers import AutoConfig, AutoModelForSequenceClassification
        if pretrained:
            self.hf = AutoModelForSequenceClassification.from_pretrained(
                name, num_labels=num_classes)
        else:  # used when reloading our own saved weights (no 500 MB download)
            cfg = AutoConfig.from_pretrained(name, num_labels=num_classes)
            self.hf = AutoModelForSequenceClassification.from_config(cfg)
        self.pad_id = self.hf.config.pad_token_id

    def forward(self, ids):
        mask = (ids != self.pad_id).long()
        return self.hf(input_ids=ids, attention_mask=mask).logits


def get_tokenizer(name=HF_NAME):
    from transformers import AutoTokenizer
    if TOK_DIR.exists():
        return AutoTokenizer.from_pretrained(str(TOK_DIR))
    tok = AutoTokenizer.from_pretrained(name)
    TOK_DIR.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(str(TOK_DIR))  # saved in preprocessors/ (assignment requirement)
    return tok


def build_roberta_loaders(cfg, batch_size, max_len=64):
    """Uses the SAME locked split as every other model (never makes its own split)."""
    from src.data_pipeline import get_text_splits
    tok = get_tokenizer()
    df, (tr, va, te), vocab, names = get_text_splits(cfg)

    def make(ix, shuffle):
        enc = tok(list(df.loc[ix, "text"]), padding="max_length", truncation=True,
                  max_length=max_len, return_tensors="pt")
        y = torch.tensor(df.loc[ix, "label"].values)
        return DataLoader(TensorDataset(enc["input_ids"], y),
                          batch_size=batch_size, shuffle=shuffle)

    return make(tr, True), make(va, False), make(te, False), names


def train_roberta(cfg, device):
    from pathlib import Path
    from src.baselines.train_baselines import fit, update_manifest, save_curves
    rcfg = cfg.get("roberta", {})
    max_len = rcfg.get("max_len", 64)
    train_dl, val_dl, test_dl, names = build_roberta_loaders(
        cfg, rcfg.get("batch_size", 32), max_len)
    model = HFWrapper(HF_NAME, num_classes=len(names))
    ckpt = Path("saved_models/baselines/text/roberta_best.pt")
    meta = {"hf_name": HF_NAME, "num_classes": len(names), "max_len": max_len}
    hist, ep, f1 = fit(model, train_dl, val_dl, device, ckpt,
                       epochs=rcfg.get("epochs", 5), lr=float(rcfg.get("lr", 2e-5)),
                       patience=rcfg.get("patience", 2), extra_meta=meta)
    update_manifest("roberta", ckpt, model, ep, f1)
    save_curves("roberta", hist)
    print(f"Done. best epoch {ep}, best val macro-F1 {f1:.4f}")
