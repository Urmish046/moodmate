"""Web-app only: find the face in an uploaded photo and crop it (Haar cascade). Not used in training."""
import numpy as np
from PIL import ImageOps

from src.text_inference import InputError

SKIP_BELOW = 120      # px: FER-style images are already tight face crops, so skip detection
MAX_SIDE = 640        # detect on a downscaled copy for speed
_CASCADE = None


def _cascade():
    global _CASCADE
    if _CASCADE is None:
        import cv2
        if not hasattr(cv2, "CascadeClassifier"):
            raise RuntimeError("Face detection needs OpenCV 4.x (OpenCV 5 has no Haar CascadeClassifier). Install: pip install opencv-python-headless==4.10.0.84")
        c = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if c.empty():
            raise RuntimeError("Haar cascade file could not be loaded")
        _CASCADE = c
    return _CASCADE


def prepare_face(img, margin=0.10):
    """img: PIL RGB. Returns (PIL RGB grayscale-style crop, warnings). Raises InputError if no face."""
    import cv2
    w, h = img.size
    gray_img = ImageOps.grayscale(img)
    if min(w, h) < SKIP_BELOW:
        return gray_img.convert("RGB"), []
    gray = np.asarray(gray_img)
    scale = MAX_SIDE / max(w, h) if max(w, h) > MAX_SIDE else 1.0
    if scale < 1.0:
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)))
    gray = cv2.equalizeHist(gray)
    min_side = max(30, int(min(gray.shape) * 0.10))
    faces = _cascade().detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(min_side, min_side))
    if len(faces) == 0:
        raise InputError("No face detected. Please upload a clear, front-facing photo with the whole face visible.")
    warnings = []
    if len(faces) > 1:
        warnings.append(f"{len(faces)} faces detected; analysing the largest one.")
    x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    x, y, fw, fh = x / scale, y / scale, fw / scale, fh / scale
    m = margin * max(fw, fh)
    box = (max(0, int(x - m)), max(0, int(y - m)), min(w, int(x + fw + m)), min(h, int(y + fh + m)))
    return gray_img.crop(box).convert("RGB"), warnings
