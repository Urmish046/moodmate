"""A4 + A6: standalone text inference (proposed + baselines) with token-level explanations.

No training code and no dataset loading.
Usage:  python -m src.text_inference "i am so happy today" [--model enhanced_bilstm|bilstm|roberta]
"""
import argparse
import html
import json
import time
from pathlib import Path

import torch

from src.data_pipeline import encode, tokenize
from src.verify_weights import BUILDERS

ROOT = Path(__file__).resolve().parents[1]
PRE_DIR = ROOT / "saved_models/preprocessors/text"
WEIGHTS = {
    "enhanced_bilstm": ROOT / "saved_models/proposed/text/enhanced_bilstm_final.pt",
    "bilstm": ROOT / "saved_models/baselines/text/bilstm_best.pt",
    "roberta": ROOT / "saved_models/baselines/text/roberta_best.pt",
}
UNK_ID = 1
MAX_CHARS = 5000


class InputError(ValueError):
    """Bad user input. The web app shows this message instead of a traceback."""


class TextPredictor:
    def __init__(self, model_name="enhanced_bilstm", device=None, low_conf=0.60):
        if model_name not in WEIGHTS:
            raise ValueError(f"Unknown text model '{model_name}'. Choose from {list(WEIGHTS)}")
        path = WEIGHTS[model_name]
        if not path.exists():
            raise FileNotFoundError(f"Weights missing: {path}")
        self.name = model_name
        self.low_conf = low_conf
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        cmap = json.load(open(PRE_DIR / "class_map.json"))
        self.classes = [cmap[str(i)] for i in range(len(cmap))]
        self.vocab = {w: int(i) for w, i in json.load(open(PRE_DIR / "vocab.json")).items()}

        ck = torch.load(path, map_location=self.device, weights_only=False)
        meta = ck.get("meta", {})
        self.max_len = meta.get("max_len", 64)
        self.model = BUILDERS[model_name](meta, ck["state_dict"])
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(self.device).eval()

        self.tokenizer = None
        if model_name == "roberta":
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(str(PRE_DIR / "roberta_tokenizer"))

        with torch.no_grad():  # warm-up so the first latency number is not inflated
            self.model(self.preprocess("warm up"))

    # ---------- preprocessing (same function as training, so parity holds) ----------
    def preprocess(self, text):
        text = text.strip()
        if self.tokenizer is not None:
            ids = self.tokenizer(text, padding="max_length", truncation=True,
                                 max_length=self.max_len)["input_ids"]
        else:
            ids = encode(text, self.vocab, self.max_len)
        return torch.tensor([ids], dtype=torch.long, device=self.device)

    def validate(self, text):
        if not isinstance(text, str):
            raise InputError("Input must be text.")
        if not text.strip():
            raise InputError("Please type some text. The input is empty.")
        if len(text) > MAX_CHARS:
            raise InputError(f"Text is too long (limit {MAX_CHARS} characters).")
        words = tokenize(text)
        if not words:
            raise InputError("No English words found. Please write a sentence in English.")
        warnings = []
        if len(words) > self.max_len:
            warnings.append(f"Only the first {self.max_len} words are used.")
        unknown = sum(w not in self.vocab for w in words) / len(words)
        if self.tokenizer is None and unknown >= 0.5:
            warnings.append(f"{unknown:.0%} of the words are unknown to the model.")
        return warnings

    def _probs(self, ids):
        with torch.no_grad():
            return torch.softmax(self.model(ids), dim=1)

    # ---------- explainability ----------
    def _explain(self, text, ids, idx, base_prob):
        if self.name == "enhanced_bilstm":
            with torch.no_grad():
                _, weights = self.model(ids, return_attn=True)
            tokens = tokenize(text)[:self.max_len]
            return {"method": "attention pooling weights", "target_class": self.classes[idx],
                    "tokens": tokens, "weights": weights[0, :len(tokens)].tolist()}

        # Baselines have no attention pooling: occlusion (hide one word, measure the drop)
        if self.tokenizer is None:
            tokens = tokenize(text)[:self.max_len]
            batch = ids.repeat(len(tokens), 1)
            for i in range(len(tokens)):
                batch[i, i] = UNK_ID
        else:
            tokens = text.split()[:self.max_len]
            variants = [" ".join(tokens[:i] + tokens[i + 1:]) for i in range(len(tokens))]
            batch = torch.cat([self.preprocess(v) for v in variants])
        drops = base_prob - self._probs(batch)[:, idx]
        return {"method": "occlusion (probability drop)", "target_class": self.classes[idx],
                "tokens": tokens, "weights": drops.tolist()}

    def predict(self, text, explain=True):
        warnings = self.validate(text)
        text = text.strip()
        t0 = time.perf_counter()
        ids = self.preprocess(text)
        probs = self._probs(ids)[0]
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0  # tokenise + forward, excludes XAI
        conf, idx = probs.max(0)
        conf, idx = float(conf), int(idx)
        return {"model": self.name, "prediction": self.classes[idx], "confidence": conf,
                "low_confidence": conf < self.low_conf, "latency_ms": round(latency_ms, 3),
                "probabilities": {c: float(p) for c, p in zip(self.classes, probs.tolist())},
                "warnings": warnings,
                "explanation": self._explain(text, ids, idx, probs[idx]) if explain else None}


def highlight_html(explanation):
    """Coloured tokens for the web app: darker = more important."""
    top = max(max(explanation["weights"]), 1e-8)
    return " ".join(
        f'<span style="background:rgba(255,140,0,{max(w, 0) / top:.2f});padding:2px 4px;'
        f'border-radius:4px">{html.escape(t)}</span>'
        for t, w in zip(explanation["tokens"], explanation["weights"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--model", default="enhanced_bilstm", choices=list(WEIGHTS))
    a = ap.parse_args()
    try:
        print(json.dumps(TextPredictor(a.model).predict(a.text), indent=2))
    except InputError as e:
        raise SystemExit(f"Input error: {e}")


if __name__ == "__main__":
    main()
