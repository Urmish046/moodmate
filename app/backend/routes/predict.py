from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError
import io
import base64
import re

from src.postprocess import apply_rules
from src.text_inference import InputError

router = APIRouter()
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}
LABEL_KEYS = ("label", "emotion", "prediction", "predicted_label")


def clean(text):
    """Lowercase karta hai aur apostrophes hata deta hai (don't -> dont)."""
    return text.lower().replace("’", "").replace("'", "")


STRESS_CUES = [r"overwhelm", r"overload", r"\bstress", r"\bpressure\b", r"\bdeadlines?\b",
               r"\bburn(ed|t)? ?out", r"\btoo much\b", r"\bso many\b", r"where to start",
               r"barely .{0,20}sleep", r"cant cope"]
NOT_STRESS = (r"\b(happy|glad|excited|relieved|enjoy|love|proud)\b"
              r"|\b(not|no|never) (\w+ )?(stress|pressure|overwhelm|overload|deadline)")


def looks_stressed(text):
    """Kam az kam 2 stress ke ishare hon aur koi ulta ishara na ho."""
    t = clean(text)
    if re.search(NOT_STRESS, t):
        return False
    return sum(bool(re.search(cue, t)) for cue in STRESS_CUES) >= 2


WORRY = r"\b(worry(ing)?|worried|nervous|anxious|terrified|panicking|heart (starts )?racing|what if i)\b"
NOT_WORRY = (r"\b(not|(?<!oh )no|never|dont|stop(ped)?) (\w+ )?(worry|worrie|worried|nervous|anxious)"
             r"|\bno worries\b|\b(excited|happy|relieved|glad)\b")


def looks_worried(text):
    t = clean(text).replace("cannot stop", "keep")
    return bool(re.search(WORRY, t)) and not re.search(NOT_WORRY, t)


UNWELL = (r"\b(not|dont|never|isnt) ((feel|feeling|doing|very|so|too|really|that) ){0,2}"
          r"(well|good|okay|ok|fine|great|happy|alright)\b"
          r"|\bunwell\b|\bfeel(ing)? (sick|ill)\b")


def looks_unwell(text):
    return bool(re.search(UNWELL, clean(text)))


UPSET = r"\bupset\b"
NOT_UPSET = r"\b(not|never|isnt|wasnt) (\w+ )?upset\b|\b(angry|mad|furious|annoyed)\b"


def looks_upset(text):
    t = clean(text)
    return bool(re.search(UPSET, t)) and not re.search(NOT_UPSET, t)


SURPRISE = (r"\boh my (god|gosh)\b|\bomg\b|\bhow did (it|this|that) happen"
            r"|\bcant believe\b|\bno way\b|\bunbelievable\b")
# Agar sentence mein koi saaf emotion word ho to surprise rule nahi chalega.
OTHER_EMOTION = (r"\b(happy|glad|excited|love|proud|great|angry|mad|furious|hate|sad|upset"
                 r"|cry(ing)?|scared|afraid|worried|terrified)\b")


def looks_surprised(text):
    t = clean(text)
    return bool(re.search(SURPRISE, t)) and not re.search(OTHER_EMOTION, t)


def apply_text_rules(result, text, logger):
    """Model ke label par rules lagata hai. Keys na milein to result waisa hi rehta hai."""
    key = next((k for k in LABEL_KEYS if isinstance(result.get(k), str)), None)
    confidence = result.get("confidence")
    if key is None or confidence is None:
        logger.warning("Rules skipped, result keys: %s", list(result))
        return
    confidence = float(confidence)
    if confidence > 1:
        confidence /= 100

    current = result[key].lower()
    if looks_stressed(text):
        label, reason = "fear", "stress rule"
    elif looks_worried(text):
        label, reason = "fear", "worry rule"
    elif current in ("joy", "love", "surprise") and looks_unwell(text):
        label, reason = "sadness", "unwell rule"
    elif looks_upset(text):
        label, reason = "sadness", "upset rule"
    elif looks_surprised(text):
        label, reason = "surprise", "surprise rule"
    else:
        label, reason = apply_rules(text, result[key], confidence)

    if reason != "model" and label.lower() != current:
        result["model_label"] = result[key]
        result[key] = label
        result["rule_prediction"] = label
        result["rule_reason"] = reason


def assert_prediction_consistency(result, logger):
    """Model ka apna jawab (rules se pehle) uski probabilities se match hona chahiye."""
    probabilities = result.get("probabilities") or {}
    if not probabilities:
        raise RuntimeError("Prediction returned no probabilities")
    top_label, top_probability = max(probabilities.items(), key=lambda item: float(item[1]))
    prediction = str(result.get("prediction", "")).strip().casefold()
    if prediction != str(top_label).strip().casefold() or abs(float(result.get("confidence", -1)) - float(probabilities.get(result.get("prediction"), -2))) >= 1e-6:
        logger.error("Prediction/probability mismatch: %s", result)
        raise RuntimeError("Prediction/probability consistency check failed")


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
            assert_prediction_consistency(result, request.app.logger)
            if modality == "text":
                apply_text_rules(result, text, request.app.logger)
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