import argparse, copy, json
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import f1_score

from src.face_pipeline import get_face_loaders, load_config
from src.proposed_face_model import ProposedFaceNet
from src.metrics import collect_probs, compute_metrics, measure_latency_ms
from src.domain_metrics import domain_metrics

SEED = 42


def get_data():
    cfg = load_config()
    train_dl, val_dl, test_dl, names = get_face_loaders(cfg)
    fc = cfg.get("face", cfg) if isinstance(cfg, dict) else {}
    return train_dl, val_dl, test_dl, names, fc


def set_backbone(model, trainable):
    for part in (model.stem, model.tail):
        for p in part.parameters():
            p.requires_grad = trainable


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma, self.weight = gamma, weight

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.weight, reduction="none")
        pt = torch.exp(-F.cross_entropy(logits, target, reduction="none"))
        return ((1 - pt) ** self.gamma * ce).mean()


def run_stage(tag, model, train_dl, val_dl, crit, device, epochs, lr, patience, best):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    bad = 0
    for ep in range(1, epochs + 1):
        model.train()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            crit(model(x), y).backward()
            opt.step()
        yt, yp = collect_probs(model, val_dl, device)
        f1 = f1_score(np.asarray(yt), np.asarray(yp).argmax(1), average="macro")
        print(f"[{tag}] ep{ep} val macro-F1 {f1:.4f}", flush=True)
        if f1 > best["f1"]:
            best.update(f1=f1, state=copy.deepcopy(model.state_dict()))
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break


def main(a):
    torch.manual_seed(SEED); np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dl, val_dl, test_dl, names, fc = get_data()

    e1 = a.epochs1 or fc.get("epochs_stage1", 10)
    e2 = a.epochs2 or fc.get("epochs_stage2", 30)
    lr1, lr2 = fc.get("lr_stage1", 1e-3), fc.get("lr_stage2", 1e-4)
    pat = a.patience or fc.get("patience", 6)

    cfg = dict(use_cbam=bool(a.use_cbam), use_multiscale=bool(a.use_multiscale))
    model = ProposedFaceNet(num_classes=len(names), pretrained=True, **cfg).to(device)

    if a.loss == "focal":
        labels = torch.cat([y for _, y in train_dl])      # sirf train labels
        cnt = torch.bincount(labels, minlength=len(names)).float()
        cw = (cnt.sum() / (len(names) * cnt)) ** a.cw_power
        crit = FocalLoss(a.gamma, cw.to(device))
    else:
        crit = nn.CrossEntropyLoss()

    best = {"f1": -1, "state": None}
    set_backbone(model, False)                              # stage 1
    run_stage("s1", model, train_dl, val_dl, crit, device, e1, lr1, pat, best)
    model.load_state_dict(best["state"])
    set_backbone(model, True)                               # stage 2
    run_stage("s2", model, train_dl, val_dl, crit, device, e2, lr2, pat, best)
    model.load_state_dict(best["state"])

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(),
                "meta": {"arch": "proposed_face", "model_cfg": model.cfg,
                         "num_classes": len(names)}}, out)

    # test sirf akhir mein; evaluate_model() jaan boojh kar use nahi kiya
    # (woh shared Lab 3 table update kar deta hai)
    yt, yp = collect_probs(model, test_dl, device)
    res = compute_metrics(yt, yp, names)
    res.update(domain_metrics(res))
    res["params_m"] = sum(p.numel() for p in model.parameters()) / 1e6
    res["latency_ms_per_sample"] = measure_latency_ms(
        model, torch.randn(1, 3, 96, 96).to(device), device)
    res["val_macro_f1"], res["variant"] = best["f1"], a.variant
    res["recipe"] = dict(loss=a.loss, gamma=a.gamma, cw_power=a.cw_power, patience=pat,
                         use_cbam=cfg["use_cbam"], use_multiscale=cfg["use_multiscale"])
    out.with_suffix(".json").write_text(json.dumps(res, indent=2))
    print({k: round(res[k], 4) for k in
           ("val_macro_f1", "accuracy", "f1_macro", "hard_class_recall",
            "fear_f1", "disgust_recall")})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--use_cbam", type=int, default=1)
    ap.add_argument("--use_multiscale", type=int, default=1)
    ap.add_argument("--loss", choices=["focal", "ce"], default="focal")
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--cw_power", type=float, default=1.0)  # 1.0 = purane full weights, 0.5 = halke
    ap.add_argument("--patience", type=int, default=0)      # 0 = config.yaml ki value
    ap.add_argument("--epochs1", type=int, default=0)       # 0 = config.yaml ki value
    ap.add_argument("--epochs2", type=int, default=0)
    ap.add_argument("--variant", default="A_full")
    ap.add_argument("--out", default="saved_models/proposed/face/best_model.pt")
    main(ap.parse_args())