"""Reload saved MobileNetV2 weights and evaluate on the locked test split with shared metrics."""
import torch

from src.baselines.face.mobilenet import build_mobilenet_v2
from src.face_pipeline import get_face_loaders, load_config
from src.metrics import evaluate_model

CKPT = "saved_models/baselines/face/mobilenetv2_best.pt"


def main():
    cfg = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_dl, names = get_face_loaders(cfg)
    model = build_mobilenet_v2(len(names), pretrained=False).to(device)
    model.load_state_dict(torch.load(CKPT, map_location=device)["state_dict"])
    size = cfg["face"]["input_size"]
    evaluate_model("mobilenetv2", model, test_dl, device, names, torch.randn(1, 3, size, size))


if __name__ == "__main__":
    main()