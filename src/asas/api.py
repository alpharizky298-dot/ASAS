import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from asas.config import settings
from asas.inference.engine import GenerationConfig, InferenceEngine

logger = logging.getLogger(__name__)

app = FastAPI(title="ASAS AI API", version="0.1.0", description="ASAS model inference API")
engine = InferenceEngine(
    model_id=settings.model_id,
    load_in_4bit=settings.load_in_4bit,
    device_map=settings.device,
    revision=settings.model_revision,
    torch_dtype=settings.dtype,
)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20000)
    max_new_tokens: int | None = Field(default=None, ge=1, le=2048)


class ChatResponse(BaseModel):
    answer: str
    model: str
    mode: str


@app.get("/health")
def health() -> dict[str, str | bool]:
    return {
        "status": "ok",
        "model_configured": bool(settings.model_id),
        "model_loaded": engine.loaded,
    }


@app.post("/v1/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    if settings.dry_run:
        return ChatResponse(
            answer="[ASAS dry-run] API request received. Set ASAS_DRY_RUN=false and configure ASAS_MODEL_ID for real inference.",
            model=settings.model_id or "unconfigured",
            mode="dry-run",
        )
    try:
        answer = engine.generate(
            request.message,
            GenerationConfig(
                max_new_tokens=request.max_new_tokens or settings.max_new_tokens,
                temperature=settings.temperature,
                top_p=settings.top_p,
            ),
        )
    except Exception as exc:
        logger.exception("ASAS inference request failed")
        raise HTTPException(
            status_code=503,
            detail="Model inference is temporarily unavailable. Check server logs for details.",
        ) from exc
    return ChatResponse(answer=answer, model=settings.model_id, mode="inference")


def run() -> None:
    import uvicorn

    uvicorn.run("asas.api:app", host=settings.host, port=settings.port, reload=False)


if __name__ == "__main__":
    run()
