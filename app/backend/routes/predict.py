from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError
import io
import base64

from src.text_inference import InputError

router = APIRouter()
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}


@router.post("/predict")
async def predict(request: Request, modality: str = Form(...), text: str = Form(""),
                  image: UploadFile | None = File(None), models: str = Form("")):
    if modality not in {"text", "face"}:
        raise HTTPException(422, "Choose text or face analysis.")
    selected = [m.strip() for m in models.split(",") if m.strip()]
    if not selected:
        raise HTTPException(422, "Choose at least one available model.")
    if len(selected) > 2:
        raise HTTPException(422, "Compare at most two models at a time.")
    if "roberta" in selected:
        raise HTTPException(422, "RoBERTa is recorded in benchmarks but is not available for live prediction.")
    registry, failures = request.app.state.registry, request.app.state.model_failures
    valid = {m["name"]: m for m in registry.list_models(modality)}
    if any(name not in valid for name in selected):
        raise HTTPException(422, "One of the selected models does not support this input type.")
    if any(not valid[name]["available"] or name in failures for name in selected):
        raise HTTPException(422, "A selected model is unavailable. Choose another model.")

    raw = text if modality == "text" else None
    if modality == "face":
        if image is None or not image.filename:
            raise HTTPException(422, "Please choose an image to analyze.")
        if image.content_type not in ALLOWED_TYPES:
            raise HTTPException(415, "Choose a JPG, PNG, or WebP image.")
        blob = await image.read(MAX_IMAGE_BYTES + 1)
        if len(blob) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "Image is too large. The limit is 8 MB.")
        try:
            with Image.open(io.BytesIO(blob)) as checked:
                if checked.width * checked.height > MAX_IMAGE_PIXELS:
                    raise HTTPException(413, "Image dimensions are too large. Please use an image under 25 megapixels.")
                checked.verify()
            raw = blob
        except HTTPException:
            raise
        except (UnidentifiedImageError, OSError, ValueError):
            raise HTTPException(422, "This image could not be opened. Try a valid JPG or PNG.")

    output = []
    for name in selected:
        try:
            result = registry.predict(name, raw, explain=True)
            explanation = result.get("explanation")
            if modality == "face" and explanation and explanation.get("overlay") is not None:
                from PIL import Image as PILImage
                overlay = explanation.pop("overlay")
                explanation.pop("heatmap", None)
                buffer = io.BytesIO()
                PILImage.fromarray(overlay).save(buffer, format="PNG")
                explanation["overlay_png"] = base64.b64encode(buffer.getvalue()).decode("ascii")
            output.append(result)
        except InputError as exc:
            raise HTTPException(422, str(exc)) from None
        except Exception:
            request.app.logger.exception("Prediction failed for model %s", name)
            raise HTTPException(500, "Prediction failed. Please try a different input or model.") from None
    return {"modality": modality, "results": output}
