import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENTS = ROOT / "experiments"


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def read_csv(path: Path):
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))
    except OSError:
        return []


def benchmark_data():
    manifest = read_json(ROOT / "saved_models/weights_manifest.json") or {}
    proposed_face = read_json(ROOT / "saved_models/proposed/face/best_model.json")
    proposed_face_weights = ROOT / "saved_models/proposed/face/best_model.pt"
    face_baselines = []
    for model in ("mobilenetv2", "densenet121"):
        metrics = read_json(EXPERIMENTS / f"{model}_test_metrics.json")
        if metrics:
            face_baselines.append({"model": model, **{
                key: metrics[source] for key, source in {
                    "accuracy": "accuracy", "precision_macro": "precision_macro",
                    "recall_macro": "recall_macro", "f1_macro": "f1_macro",
                    "precision_weighted": "precision_weighted", "recall_weighted": "recall_weighted",
                    "f1_weighted": "f1_weighted", "roc_auc_macro_ovr": "roc_auc_macro_ovr",
                    "pr_auc_macro": "pr_auc_macro", "params_m": "params_m",
                    "latency_ms_per_sample": "latency_ms_per_sample",
                }.items() if source in metrics
            }})
    if proposed_face and proposed_face_weights.is_file():
        manifest["face_proposed"] = {
            "params": round(proposed_face.get("params_m", 0) * 1_000_000),
            "size_mb": round(proposed_face_weights.stat().st_size / 1_000_000, 3),
            "best_val_epoch": None,
            "best_val_macro_f1": proposed_face.get("val_macro_f1"),
        }
    images = sorted(p.name for p in EXPERIMENTS.glob("*.png"))
    return {
        "text_baselines": read_csv(EXPERIMENTS / "lab3_text_baselines.csv"),
        "text_master": read_csv(EXPERIMENTS / "lab4_text_master_table.csv"),
        "face_baselines": face_baselines,
        "lab3_baselines": read_csv(EXPERIMENTS / "lab3_baselines_table.csv"),
        "text_ablation": read_csv(EXPERIMENTS / "lab4_ablation_table.csv"),
        "weights": manifest,
        "proposed_face": proposed_face,
        "images": images,
    }
