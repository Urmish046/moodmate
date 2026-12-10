"""Build-time helper: save face preprocessing constants so inference never imports the data pipeline."""
import json
from pathlib import Path

from src.face_pipeline import MEAN, STD, load_config


def main():
    fc = load_config()["face"]
    out = {"input_size": fc["input_size"], "mean": MEAN, "std": STD,
           "color_mode": "RGB (grayscale replicated to 3 channels)",
           "interpolation": "bilinear", "classes": fc["classes"]}
    path = Path("saved_models/preprocessors/face/preprocess.json")
    path.write_text(json.dumps(out, indent=2))
    print(path, "written:", out)


if __name__ == "__main__":
    main()
