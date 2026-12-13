import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.backend.routes import benchmarks, models, predict
from src.inference import get_registry

ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIST = ROOT / "app/frontend/dist"
logger = logging.getLogger("moodmate")


@asynccontextmanager
async def lifespan(app: FastAPI):
    registry = get_registry()
    failures = {}
    # Load each present live model exactly once, keeping startup resilient when
    # an optional checkpoint is absent or incompatible.
    for item in registry.list_models():
        if item["name"] == "roberta":
            continue
        if item["available"]:
            try:
                registry.get(item["name"])
                logger.info("Loaded model %s", item["name"])
            except Exception as exc:
                failures[item["name"]] = str(exc)
                logger.exception("Could not load model %s", item["name"])
    app.state.registry = registry
    app.state.model_failures = failures
    yield


app = FastAPI(title="MoodMate", description="Emotion analysis for text and facial images.", lifespan=lifespan)
app.logger = logger
app.include_router(models.router, prefix="/api")
app.include_router(predict.router, prefix="/api")
app.include_router(benchmarks.router, prefix="/api")
# Keep the requested short API paths available as well as the frontend's /api paths.
app.include_router(models.router)
app.include_router(predict.router)
app.include_router(benchmarks.router)

if FRONTEND_DIST.exists():
    assets = FRONTEND_DIST / "assets"
    if assets.exists():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/{path:path}")
def frontend(path: str):
    if path == "api" or path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API route not found.")
    candidate = (FRONTEND_DIST / path).resolve()
    try:
        candidate.relative_to(FRONTEND_DIST.resolve())
    except ValueError:
        raise HTTPException(status_code=404, detail="Not found.") from None
    if FRONTEND_DIST.exists() and candidate.is_file():
        return FileResponse(candidate)
    if FRONTEND_DIST.exists() and (FRONTEND_DIST / "index.html").exists():
        return FileResponse(FRONTEND_DIST / "index.html")
    return {"message": "Frontend is in development. Run npm run dev from app/frontend."}
