"""A5: TextPredictor must match the training pipeline on all 2,993 locked test sentences.

Usage:  python -m src.parity_test
"""
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from src.data_pipeline import encode, get_text_splits
from src.text_inference import TextPredictor


def main():
    df, (_, _, te), vocab, names = get_text_splits()
    texts = df.loc[te, "text"].tolist()
    y = df.loc[te, "label"].to_numpy()
    assert len(texts) == 2993, f"Expected 2993 test sentences, got {len(texts)}"

    p = TextPredictor("enhanced_bilstm")
    assert p.vocab == vocab and p.classes == list(names), "vocab / class order differs"

    # 1) token ids are identical
    ref = torch.tensor([encode(t, vocab, p.max_len) for t in texts], dtype=torch.long)
    mine = torch.cat([p.preprocess(t).cpu() for t in texts])
    bad_ids = int((ref != mine).any(dim=1).sum())

    # 2) one-by-one predictions equal batched pipeline predictions
    with torch.no_grad():
        batched = torch.cat([torch.softmax(p.model(b.to(p.device)), dim=1).cpu()
                             for b in ref.split(64)]).numpy()
    single, skipped = [], []
    for i, t in enumerate(texts):
        try:
            single.append(list(p.predict(t, explain=False)["probabilities"].values()))
        except ValueError:
            skipped.append(i)
            single.append(batched[i].tolist())
    single = np.array(single)
    bad_pred = int((single.argmax(1) != batched.argmax(1)).sum())
    max_diff = float(np.abs(single - batched).max())

    print(f"sentences        : {len(texts)}")
    print(f"token-id mismatch: {bad_ids}")
    print(f"pred mismatch    : {bad_pred}")
    print(f"max prob diff    : {max_diff:.2e}")
    print(f"rejected inputs  : {len(skipped)}")
    print(f"test accuracy    : {accuracy_score(y, single.argmax(1)):.4f}")
    print(f"test macro-F1    : {f1_score(y, single.argmax(1), average='macro'):.4f}")
    assert bad_ids == 0 and bad_pred == 0 and max_diff < 1e-4 and not skipped, "PARITY FAILED"
    print("PARITY PASSED")


if __name__ == "__main__":
    main()
