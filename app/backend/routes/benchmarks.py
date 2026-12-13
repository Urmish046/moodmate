from fastapi import APIRouter

from app.backend.services.results import EXPERIMENTS, benchmark_data

router = APIRouter()


@router.get("/benchmarks")
def benchmarks():
    return benchmark_data()


@router.get("/benchmarks/images/{filename}")
def benchmark_image(filename: str):
    from fastapi import HTTPException
    from fastapi.responses import FileResponse

    path = (EXPERIMENTS / filename).resolve()
    if path.parent != EXPERIMENTS.resolve() or path.suffix.lower() != ".png" or not path.is_file():
        raise HTTPException(status_code=404, detail="Benchmark image not found.")
    return FileResponse(path)
