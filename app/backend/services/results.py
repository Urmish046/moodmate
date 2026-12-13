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
    images = sorted(p.name for p in EXPERIMENTS.glob("*.png"))
    return {
        "text_baselines": read_csv(EXPERIMENTS / "lab3_text_baselines.csv"),
        "text_master": read_csv(EXPERIMENTS / "lab4_text_master_table.csv"),
        "face_baselines": read_csv(EXPERIMENTS / "lab3_baselines_table.csv"),
        "lab3_baselines": read_csv(EXPERIMENTS / "lab3_baselines_table.csv"),
        "text_ablation": read_csv(EXPERIMENTS / "lab4_ablation_table.csv"),
        "weights": manifest,
        "proposed_face": proposed_face,
        "images": images,
    }
