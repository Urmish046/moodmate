from fastapi import APIRouter, Request

router = APIRouter()


@router.get("/models")
def models(request: Request):
    registry = request.app.state.registry
    failures = request.app.state.model_failures
    return {"models": [
        {**model, "available": model["available"] and model["name"] not in failures,
         "error": failures.get(model["name"])}
        for model in registry.list_models()
        if model["name"] != "roberta"
    ]}
