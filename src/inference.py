"""Lab 4 (Member C): standalone inference for the proposed face model.

Loads ONLY saved weights and saved_models/preprocessors/face/. No training code, no dataset loading.
Usage:  python src/inference.py --image face.jpg [--weights ...] [--save-overlay overlay.png]
"""
import argparse
import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so `python src/inference.py` can import the src package

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from src.proposed_face_model import build_proposed_face_model

DEFAULT_WEIGHTS = ROOT / "saved_models/proposed/face/best_model.pt"
PRE_DIR = ROOT / "saved_models/preprocessors/face"


class ModelPredictor:
    def __init__(self, weights=DEFAULT_WEIGHTS, preprocess_dir=PRE_DIR, device=None, gradcam_layer="cbam"):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        pre = json.load(open(Path(preprocess_dir) / "preprocess.json"))
        cmap = json.load(open(Path(preprocess_dir) / "class_map.json"))
        self.classes = [cmap[str(i)] for i in range(len(cmap))]
        self.size = pre["input_size"]
        self.tfm = transforms.Compose([transforms.Resize((self.size, self.size)),
                                       transforms.ToTensor(),
                                       transforms.Normalize(pre["mean"], pre["std"])])
        ck = torch.load(weights, map_location=self.device)
        flags = dict(ck.get("meta", {}).get("model_cfg", {}))
        if not flags:
            print("[warn] checkpoint has no meta['model_cfg']; using default model flags")
        flags["num_classes"] = len(self.classes)
        self.model = build_proposed_face_model(pretrained=False, **flags).to(self.device)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.gradcam_layer = gradcam_layer          # "cbam" (3x3, default) or "ms" (6x6, finer)
        with torch.no_grad():                        # warm-up: keep CUDA init out of the timed call
            for _ in range(3):
                self.model(torch.zeros(1, 3, self.size, self.size, device=self.device))

    @staticmethod
    def _to_pil(raw):
        if isinstance(raw, Image.Image):
            img = raw
        elif isinstance(raw, (str, Path)):
            img = Image.open(raw)
        elif isinstance(raw, (bytes, bytearray)):
            img = Image.open(io.BytesIO(raw))
        elif isinstance(raw, np.ndarray):
            img = Image.fromarray(raw.astype(np.uint8))
        else:
            raise TypeError("raw_input must be a path, PIL image, bytes or uint8 numpy array")
        return img.convert("RGB")                    # gray -> 3 channels, same as training

    def predict(self, raw_input, explain=True):
        t0 = time.perf_counter()
        img = self._to_pil(raw_input)
        x = self.tfm(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = torch.softmax(self.model(x), dim=1)[0]
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0   # preprocessing + forward, excludes Grad-CAM
        conf, idx = probs.max(0)
        idx = int(idx)
        return {"prediction": self.classes[idx], "confidence": float(conf),
                "latency_ms": round(latency_ms, 3),
                "explanation": self._explain(img, x, idx, probs) if explain else None}

    def _gradcam(self, x, class_idx):
        store = {}
        layer = getattr(self.model, self.gradcam_layer)

        def fwd_hook(_, __, out):
            store["a"] = out
            out.register_hook(lambda g: store.__setitem__("g", g))

        handle = layer.register_forward_hook(fwd_hook)
        try:
            self.model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                x_in = x.clone().requires_grad_(True)
                logits = self.model(x_in)
                logits[0, class_idx].backward()
        finally:
            handle.remove()
        a, g = store["a"].detach(), store["g"]
        w = g.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * a).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(self.size, self.size), mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy().astype(np.float32)

    def _explain(self, img, x, idx, probs):
        import matplotlib
        heat = self._gradcam(x, idx)
        big = self.size * 3
        heat_big = np.asarray(Image.fromarray((heat * 255).astype(np.uint8)).resize((big, big), Image.BILINEAR)) / 255.0
        base = np.asarray(img.resize((big, big), Image.BILINEAR)).astype(np.float32)
        colour = matplotlib.colormaps["jet"](heat_big)[..., :3] * 255
        overlay = (0.55 * base + 0.45 * colour).astype(np.uint8)
        return {"method": "Grad-CAM", "target_layer": self.gradcam_layer,
                "target_class": self.classes[idx], "heatmap": heat, "overlay": overlay,
                "probabilities": {c: float(p) for c, p in zip(self.classes, probs.tolist())}}


def get_registry(**kwargs):
    """Single entry point for the web app: text + face, proposed + baselines."""
    from src.registry import ModelRegistry  # imported here to avoid a circular import
    return ModelRegistry(**kwargs)


def main():
    ap = argparse.ArgumentParser(description="Predict a facial expression from one image (saved weights only).")
    ap.add_argument("--image", required=True)
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--save-overlay", default=None)
    a = ap.parse_args()
    res = ModelPredictor(a.weights).predict(a.image)
    print(json.dumps({k: res[k] for k in ("prediction", "confidence", "latency_ms")}, indent=2))
    top = sorted(res["explanation"]["probabilities"].items(), key=lambda kv: -kv[1])[:3]
    print("top-3:", [(c, round(p, 3)) for c, p in top])
    if a.save_overlay:
        Image.fromarray(res["explanation"]["overlay"]).save(a.save_overlay)
        print("Grad-CAM overlay saved to", a.save_overlay)


if __name__ == "__main__":
    main()
