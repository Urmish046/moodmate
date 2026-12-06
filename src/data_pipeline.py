"""M1: Leakage-free data pipeline (text + face branches)."""
import argparse, hashlib, json, re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

TEXT_PRE_DIR = Path("saved_models/preprocessors/text")
PAD, UNK = "<pad>", "<unk>"


def load_config(path="configs/config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def load_text_dataframe():
    from datasets import load_dataset
    ds = load_dataset("dair-ai/emotion")
    names = ds["train"].features["label"].names
    df = pd.concat([ds[s].to_pandas() for s in ["train", "validation", "test"]],
                   ignore_index=True)
    df["text"] = df["text"].str.strip()
    n0 = len(df)
    conflicts = df.groupby("text")["label"].nunique()
    print("Same text, conflicting labels:", int((conflicts > 1).sum()))
    df = df.drop_duplicates(subset="text", keep="first").reset_index(drop=True)
    return df, names, n0 - len(df)


def make_splits(labels, seed, val_frac, test_frac):
    idx = np.arange(len(labels))
    trainval, test = train_test_split(
        idx, test_size=test_frac, stratify=labels, random_state=seed)
    train, val = train_test_split(
        trainval, test_size=val_frac / (1 - test_frac),
        stratify=labels[trainval], random_state=seed)
    return np.sort(train), np.sort(val), np.sort(test)


def tokenize(text):
    return re.findall(r"[a-z']+", text.lower())


def build_vocab(train_texts, max_vocab=20000, min_freq=2):
    """Fit ONLY on the training split."""
    counter = Counter(tok for t in train_texts for tok in tokenize(t))
    itos = [PAD, UNK] + [w for w, c in counter.most_common(max_vocab) if c >= min_freq]
    return {w: i for i, w in enumerate(itos)}


def encode(text, vocab, max_len=64):
    ids = [vocab.get(t, 1) for t in tokenize(text)][:max_len]
    return ids + [0] * (max_len - len(ids))


def text_dataset_fingerprint(df):
    return hashlib.sha256(df[["text", "label"]].to_csv(index=False).encode()).hexdigest()


def validate_splits(tr, va, te, n_total):
    for name, ix in (("train", tr), ("val", va), ("test", te)):
        ix = np.asarray(ix)
        if len(ix) != len(np.unique(ix)) or ix.min() < 0 or ix.max() >= n_total:
            raise ValueError(f"Bad indices in {name}")
    allix = np.concatenate([tr, va, te])
    if len(allix) != n_total or not np.array_equal(np.sort(allix), np.arange(n_total)):
        raise ValueError("Splits do not cover the dataset exactly once")


def run_text(cfg, force=False):
    tcfg = cfg.get("text", {})
    seed = cfg.get("seed", 42)
    val_frac = tcfg.get("val_fraction", 0.15)
    test_frac = tcfg.get("test_fraction", 0.15)
    max_vocab = tcfg.get("max_vocab", 20000)

    TEXT_PRE_DIR.mkdir(parents=True, exist_ok=True)
    idx_path = TEXT_PRE_DIR / "split_indices.json"

    df, names, n_dup = load_text_dataframe()
    labels = df["label"].values
    dataset_hash = text_dataset_fingerprint(df)

    if idx_path.exists() and not force:
        print("Split indices already exist -> loading (test set locked).")
        sp = json.load(open(idx_path))
        if sp["n_total"] != len(df):
            raise ValueError("Dataset size changed")
        if sp.get("dataset_sha256") and sp["dataset_sha256"] != dataset_hash:
            raise ValueError("Dataset content changed")
        if not sp.get("dataset_sha256"):
            sp["dataset_sha256"] = dataset_hash
            json.dump(sp, open(idx_path, "w"))
        tr, va, te = (np.array(sp[k]) for k in ("train", "val", "test"))
    else:
        tr, va, te = make_splits(labels, seed, val_frac, test_frac)
        json.dump({"seed": seed, "n_total": len(df), "dataset_sha256": dataset_hash,
                   "train": tr.tolist(), "val": va.tolist(), "test": te.tolist()},
                  open(idx_path, "w"))

    # leakage checks
    validate_splits(tr, va, te, len(df))
    assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
    txt = lambda ix: set(df.loc[ix, "text"])
    assert not (txt(tr) & txt(te)) and not (txt(tr) & txt(va)) and not (txt(va) & txt(te))

    vocab_path = TEXT_PRE_DIR / "vocab.json"
    if vocab_path.exists():
        vocab = {w: int(i) for w, i in json.load(open(vocab_path)).items()}
        print("Loaded locked vocabulary")
    else:
        vocab = build_vocab(df.loc[tr, "text"], max_vocab=max_vocab)
        json.dump(vocab, open(vocab_path, "w"))
        print("Created and saved vocabulary")
    json.dump({i: n for i, n in enumerate(names)}, open(TEXT_PRE_DIR / "class_map.json", "w"))

    report = {"duplicates_removed": int(n_dup), "n_total": len(df), "vocab_size": len(vocab)}
    for name, ix in [("train", tr), ("val", va), ("test", te)]:
        dist = pd.Series(labels[ix]).value_counts().sort_index()
        report[name] = {"n": len(ix), "class_counts": {names[i]: int(c) for i, c in dist.items()}}
    json.dump(report, open(TEXT_PRE_DIR / "split_report.json", "w"), indent=2)
    print(json.dumps(report, indent=2))
    return df, (tr, va, te), vocab, names


def get_text_splits(cfg=None):
    """Used by train_baselines.py and Lab 4: returns df, split indices, vocab, class names."""
    cfg = cfg or load_config()
    return run_text(cfg, force=False)


def run_face_branch(cfg, force=False):
    """Face split and loaders live in src/face_pipeline.py; this is the single entry point."""
    from src.face_pipeline import run_face
    return run_face(cfg, force=force)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="MoodMate leakage-free data pipeline")
    ap.add_argument("--branch", default="text", choices=["text", "face", "all"])
    ap.add_argument("--force", action="store_true",
                    help="DANGER: regenerates split indices (changes the locked test set)")
    args = ap.parse_args()
    cfg = load_config()
    if args.branch in ("text", "all"):
        run_text(cfg, force=args.force)
    if args.branch in ("face", "all"):
        run_face_branch(cfg, force=args.force)
