"""Face branch: leakage-free FER2013 split (70/15/15, stratified, locked indices) + loaders."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

FACE_PRE_DIR = Path("saved_models/preprocessors/face")
EXTS = {".png", ".jpg", ".jpeg"}
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet stats


def load_config(path="configs/config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def list_images(raw_dir, classes):
    """All images under raw_dir (train+test merged). Label = parent folder name."""
    cid = {c: i for i, c in enumerate(classes)}
    raw = Path(raw_dir)
    items = []
    for p in raw.rglob("*"):
        if p.suffix.lower() in EXTS and p.parent.name in cid:
            items.append((p.relative_to(raw).as_posix(), cid[p.parent.name]))
    items.sort()  # deterministic order -> stable indices
    if not items:
        raise FileNotFoundError(f"No images found under {raw_dir}. Check unzip path.")
    return items


def run_face(cfg, force=False):
    fc, seed = cfg["face"], cfg.get("seed", 42)
    items = list_images(fc["raw_dir"], fc["classes"])
    paths = [p for p, _ in items]
    y = np.array([l for _, l in items])
    digest = hashlib.sha1("\n".join(paths).encode()).hexdigest()
    FACE_PRE_DIR.mkdir(parents=True, exist_ok=True)
    idx_file = FACE_PRE_DIR / "split_indices.json"

    if idx_file.exists() and not force:  # reuse locked split
        saved = json.load(open(idx_file))
        assert saved["files_sha1"] == digest, "Dataset files changed since split was locked!"
        splits = {k: saved[k] for k in ("train", "val", "test")}
    else:
        idx = np.arange(len(y))
        tv, te = train_test_split(idx, test_size=fc["test_fraction"], stratify=y, random_state=seed)
        val_rel = fc["val_fraction"] / (1 - fc["test_fraction"])
        tr, va = train_test_split(tv, test_size=val_rel, stratify=y[tv], random_state=seed)
        splits = {"train": sorted(map(int, tr)), "val": sorted(map(int, va)), "test": sorted(map(int, te))}
        json.dump({**splits, "seed": seed, "n_total": len(y), "files_sha1": digest},
                  open(idx_file, "w"))
        json.dump({i: c for i, c in enumerate(fc["classes"])},
                  open(FACE_PRE_DIR / "class_map.json", "w"), indent=2)
        report = {"n_total": len(y), "seed": seed}
        for k, v in splits.items():
            report[k] = {c: int((y[v] == i).sum()) for i, c in enumerate(fc["classes"])}
        json.dump(report, open(FACE_PRE_DIR / "split_report.json", "w"), indent=2)

    s = {k: set(v) for k, v in splits.items()}  # leakage check
    assert not (s["train"] & s["val"]) and not (s["train"] & s["test"]) and not (s["val"] & s["test"])
    return paths, y, splits


class FaceDataset(Dataset):
    def __init__(self, root, paths, labels, indices, tfm):
        self.root, self.paths, self.labels = Path(root), paths, labels
        self.indices, self.tfm = indices, tfm

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        j = self.indices[i]
        img = Image.open(self.root / self.paths[j]).convert("RGB")  # gray -> 3 channels
        return self.tfm(img), int(self.labels[j])


def get_face_loaders(cfg, num_workers=2):
    fc, seed = cfg["face"], cfg.get("seed", 42)
    paths, y, splits = run_face(cfg)
    size = fc["input_size"]
    norm = transforms.Normalize(MEAN, STD)
    train_tfm = transforms.Compose([transforms.Resize((size, size)),
                                    transforms.RandomHorizontalFlip(),
                                    transforms.RandomRotation(10),
                                    transforms.ToTensor(), norm])
    eval_tfm = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), norm])
    mk = lambda k, t: FaceDataset(fc["raw_dir"], paths, y, splits[k], t)
    g = torch.Generator().manual_seed(seed)
    bs = fc["batch_size"]
    train_dl = DataLoader(mk("train", train_tfm), batch_size=bs, shuffle=True, generator=g,
                          num_workers=num_workers, pin_memory=True)
    val_dl = DataLoader(mk("val", eval_tfm), batch_size=bs, num_workers=num_workers, pin_memory=True)
    test_dl = DataLoader(mk("test", eval_tfm), batch_size=bs, num_workers=num_workers, pin_memory=True)
    return train_dl, val_dl, test_dl, list(fc["classes"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-create split (avoid after locking!)")
    a = ap.parse_args()
    cfg = load_config()
    _, y, sp = run_face(cfg, force=a.force)
    print({k: len(v) for k, v in sp.items()}, "total", len(y))