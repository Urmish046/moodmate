"""Builds saved_models/preprocessors/text/glove_100d.npy (raw GloVe 6B 100d for our 6,770-word vocabulary).
Run from the repo root: python scripts/make_glove_matrix.py"""
import json, os, subprocess, sys
import numpy as np

vocab = json.load(open("saved_models/preprocessors/text/vocab.json"))
mat = np.random.default_rng(42).normal(0, 0.1, (len(vocab), 100)).astype("float32")
found = 0
try:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gensim"], check=True)
    import gensim.downloader as api
    glove = api.load("glove-wiki-gigaword-100")
    for word, i in vocab.items():
        if word in glove:
            mat[int(i)] = glove[word]
            found += 1
except Exception as e:
    print("gensim failed, using Stanford zip:", repr(e)[:150])
    import urllib.request, zipfile
    os.makedirs("data/glove", exist_ok=True)
    zpath = "data/glove/glove.6B.zip"
    if not os.path.exists(zpath):
        urllib.request.urlretrieve("https://nlp.stanford.edu/data/glove.6B.zip", zpath)
    found = 0
    with zipfile.ZipFile(zpath) as zf, zf.open("glove.6B.100d.txt") as fh:
        for raw in fh:
            parts = raw.decode("utf-8").rstrip().split(" ")
            idx = vocab.get(parts[0])
            if idx is not None:
                mat[int(idx)] = np.asarray(parts[1:], dtype="float32")
                found += 1
mat[0] = 0.0  # <pad>
np.save("saved_models/preprocessors/text/glove_100d.npy", mat)
print("saved", mat.shape, "| found", found, "of", len(vocab))
