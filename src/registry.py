"""A8: one place to load every model (text + face, proposed + baselines).

Each model is loaded ONCE, on first use (or all at startup with preload()).
"""
from pathlib import Path

import torch
from torchvision import transforms
from PIL import UnidentifiedImageError

from src.face_detect import prepare_face
from src.inference import DEFAULT_WEIGHTS, PRE_DIR as FACE_PRE_DIR, ModelPredictor
from src.text_inference import WEIGHTS as TEXT_WEIGHTS, InputError, TextPredictor
from src.verify_weights import BUILDERS, _strip_prefix

ROOT = Path(__file__).resolve().parents[1]
FACE_BASE = ROOT / "saved_models/baselines/face"


class FaceBaselinePredictor(ModelPredictor):
    """Reuses Member C's predict() and Grad-CAM; only the model loading differs."""

    def __init__(self, name, weights, device=None):
        import json
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        pre = json.load(open(FACE_PRE_DIR / "preprocess.json"))
        cmap = json.load(open(FACE_PRE_DIR / "class_map.json"))
        self.classes = [cmap[str(i)] for i in range(len(cmap))]
        self.size = pre["input_size"]
        self.tfm = transforms.Compose([transforms.Resize((self.size, self.size)),
                                       transforms.ToTensor(),
                                       transforms.Normalize(pre["mean"], pre["std"])])
        ck = torch.load(weights, map_location=self.device, weights_only=False)
        state = _strip_prefix(ck["state_dict"])
        self.model = BUILDERS[name]({"num_classes": len(self.classes)}, state)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        self.gradcam_layer = "features"
        with torch.no_grad():
            self.model(torch.zeros(1, 3, self.size, self.size, device=self.device))


SPECS = {
    # name: (modality, role, weights)
    "enhanced_bilstm": ("text", "proposed", TEXT_WEIGHTS["enhanced_bilstm"]),
    "bilstm": ("text", "baseline", TEXT_WEIGHTS["bilstm"]),
    "roberta": ("text", "baseline", TEXT_WEIGHTS["roberta"]),
    "face_proposed": ("face", "proposed", DEFAULT_WEIGHTS),
    "mobilenetv2": ("face", "baseline", FACE_BASE / "mobilenetv2_best.pt"),
    "densenet121": ("face", "baseline", FACE_BASE / "densenet121_best.pt"),
}


class ModelRegistry:
    def __init__(self, device=None, low_conf=0.60):
        self.device, self.low_conf = device, low_conf
        self._cache = {}

    def list_models(self, modality=None):
        return [{"name": n, "modality": m, "role": r, "available": Path(w).exists()}
                for n, (m, r, w) in SPECS.items() if modality in (None, m)]

    def get(self, name):
        if name not in SPECS:
            raise InputError(f"Unknown model '{name}'.")
        if name not in self._cache:
            modality, role, weights = SPECS[name]
            if not Path(weights).exists():
                raise InputError(f"Model '{name}' is not available (weights file missing).")
            if modality == "text":
                self._cache[name] = TextPredictor(name, self.device, self.low_conf)
            elif role == "proposed":
                self._cache[name] = ModelPredictor(weights, device=self.device)
            else:
                self._cache[name] = FaceBaselinePredictor(name, weights, self.device)
        return self._cache[name]

    def preload(self):
        for m in self.list_models():
            if m["available"]:
                self.get(m["name"])

    def predict(self, name, raw_input, explain=True):
        """Same output format for every model."""
        predictor = self.get(name)
        if SPECS[name][0] == "text":
            return predictor.predict(raw_input, explain=explain)

        if raw_input is None:
            raise InputError("Please upload an image.")
        try:
            img = predictor._to_pil(raw_input)
        except (UnidentifiedImageError, OSError, TypeError, ValueError):
            raise InputError("Could not read this file. Please upload a valid JPG or PNG image.")
        img, warnings = prepare_face(img)  # raises InputError("No face detected...")
        res = predictor.predict(img, explain=True)  # Grad-CAM also carries the probabilities
        probs = res["explanation"]["probabilities"]
        low = res["confidence"] < self.low_conf
        return {"model": name, "prediction": res["prediction"], "confidence": res["confidence"],
                "low_confidence": low,
                "latency_ms": res["latency_ms"], "probabilities": probs, "warnings": warnings,
                "explanation": res["explanation"] if explain else None}
