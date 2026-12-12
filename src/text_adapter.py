
import importlib
import inspect
from pathlib import Path

import torch
import torch.nn as nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODULE = "src.enhanced_bilstm"
MODEL_CLASS_NAME = "EnhancedBiLSTM"

MEMBER_A_CKPT = Path(
    "saved_models/proposed/text/enhanced_bilstm_glove_best.pt"
)

ATTN_ALIASES = ["use_attention"]
RES_ALIASES = ["use_residual"]

_emb_cache = {}


def find_model_class():
    mod = importlib.import_module(MODULE)
    return getattr(mod, MODEL_CLASS_NAME)


def load_state(path):
    obj = torch.load(
        path, map_location="cpu", weights_only=False
    )

    if isinstance(obj, nn.Module):
        return obj.state_dict()

    if isinstance(obj, dict):
        for k in ("state_dict", "model_state_dict", "model_state", "model"):
            if k in obj and isinstance(obj[k], dict):
                return obj[k]

        if obj and all(torch.is_tensor(v) for v in obj.values()):
            return obj

    raise ValueError(f"Checkpoint format samajh nahi aaya: {path}")


import glob
import numpy as np


def _find_raw_glove():
    for pattern in ("saved_models/**/glove_100d*.npy", "**/glove_100d*.npy"):
        hits = [h for h in sorted(glob.glob(pattern, recursive=True)) if ".git/" not in h]
        if hits:
            return Path(hits[0])
    return None


def get_embedding(vocab_size):
    """Raw GloVe matrix (glove_100d.npy), NOT Member A's trained embedding."""
    if vocab_size in _emb_cache:
        return _emb_cache[vocab_size]
    path = _find_raw_glove()
    if path is None:
        raise FileNotFoundError("glove_100d.npy nahi mili")
    mat = torch.tensor(np.load(path), dtype=torch.float32)
    if mat.dim() != 2 or mat.shape[0] != vocab_size:
        raise ValueError(f"{path} ki shape {tuple(mat.shape)} vocab_size {vocab_size} se match nahi karti")
    print(f"Raw GloVe matrix: {path} {tuple(mat.shape)}")
    _emb_cache[vocab_size] = mat
    return mat


def build_model(
    vocab_size,
    num_classes,
    use_attention=True,
    use_residual=True
):
    cls = find_model_class()
    params = inspect.signature(cls.__init__).parameters

    emb = get_embedding(vocab_size)
    kwargs = {}

    for n in params:
        if n == "self":
            continue

        ln = n.lower()

        if n in ("vocab_size", "num_embeddings", "n_vocab"):
            kwargs[n] = vocab_size

        elif n in (
            "num_classes", "n_classes", "num_labels",
            "num_class", "output_dim"
        ):
            kwargs[n] = num_classes

        elif n in ("embedding_dim", "embed_dim", "emb_dim") and emb is not None:
            kwargs[n] = emb.shape[1]

        elif emb is not None and (
            ln in ("embeddings", "embedding")
            or (
                ("embed" in ln or "glove" in ln or "pretrained" in ln)
                and any(s in ln for s in (
                    "matrix", "weight", "vector", "pretrained", "glove"
                ))
            )
        ):
            kwargs[n] = emb.clone()

    kwargs["use_attention"] = use_attention
    kwargs["use_residual"] = use_residual

    model = cls(**kwargs).to(DEVICE)

    if emb is not None:
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if "embed" in k.lower() and tuple(v.shape) == tuple(emb.shape):
                    v.copy_(emb.to(v.device))

    return model
