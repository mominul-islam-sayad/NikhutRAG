"""FastAPI backend, as committed in the FYDP-I paper's software stack (p.17).

Gives the same single verdict as the Streamlit demo, in Bangla and English: the
answer is hallucinated if the passage does not support it or if it does not
answer the question.

    uvicorn app.api:app --reload
    curl -s localhost:8000/detect -H "content-type: application/json" \
         -d '{"question":"...","context":"...","answer":"..."}'

The models are loaded once at startup, not per request, so /detect latency is
comparable to the benchmark numbers in outputs/metrics.
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel, Field, field_validator  # noqa: E402

from app._loader import (  # noqa: E402
    LANGUAGES,
    analyze,
    checkpoint_for,
    detect_language,
    final_verdict,
    find_checkpoints,
    load_bundle,
)
from src import config as cfg  # noqa: E402
from src.relevance import load_question_check  # noqa: E402

#: language -> (main model, question check or None)
_state: dict[str, tuple] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    for lang in LANGUAGES:
        path = checkpoint_for(lang)
        if path is not None:
            _state[lang] = (load_bundle(path), load_question_check(lang))
    yield
    _state.clear()


app = FastAPI(
    title="RAG Hallucination Detector (Bangla and English)",
    description="Token-level hallucination detection for RAG, running locally on a small encoder.",
    version="0.2.0",
    lifespan=lifespan,
)


class DetectRequest(BaseModel):
    question: str = Field("", description="The user question")
    context: str = Field(..., description="Retrieved context treated as ground truth")
    answer: str = Field(..., min_length=1, description="LLM answer to check")
    language: Literal["auto", "bn", "en"] = Field("auto", description="auto picks it from the text")
    threshold: float = Field(cfg.SPAN_THRESHOLD, ge=0.0, le=1.0)
    with_baseline: bool = Field(True, description="Also run the lexical baseline")

    @field_validator("answer")
    @classmethod
    def answer_not_blank(cls, v: str) -> str:
        # min_length counts spaces, and an answer with no words would come back
        # as "not hallucinated".
        if not v.strip():
            raise ValueError("answer must contain at least one word")
        return v


class Span(BaseModel):
    start: int
    end: int
    text: str


class DetectResponse(BaseModel):
    verdict: Literal["hallucinated", "not_hallucinated", "no_answer"]
    hallucinated: bool = Field(description="Final verdict: either check fired")
    reasons: list[str]
    language: str
    unsupported: bool = Field(description="Passage check: some words are not supported")
    off_topic: bool | None = Field(description="Question check; null without a question")
    p_off_topic: float | None
    score: float
    words: list[str]
    word_probs: list[float]
    word_labels: list[int]
    spans: list[Span]
    key_words: list[int] | None = Field(None, description="English: flagged words absent from the passage")
    latency_ms: float
    run: str
    untrained: bool
    baseline: dict | None = None


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok" if _state else "no models",
        "languages": {
            lang: {"main": b.name, "backbone": b.backbone, "question_check": getattr(qc, "name", None)}
            for lang, (b, qc) in _state.items()
        },
        "checkpoints_available": [p.name for p in find_checkpoints()],
    }


@app.post("/detect", response_model=DetectResponse)
def detect(req: DetectRequest) -> dict:
    lang = detect_language(req.question, req.answer) if req.language == "auto" else req.language
    if lang not in _state:
        raise HTTPException(status_code=503, detail=f"no {LANGUAGES[lang]} model loaded")
    bundle, check = _state[lang]
    res = analyze(
        bundle,
        question=req.question,
        context=req.context,
        answer=req.answer,
        threshold=req.threshold,
        with_baseline=req.with_baseline,
    )
    qc = check(req.question, req.answer) if (check is not None and req.question.strip()) else None
    return {
        **res,
        **final_verdict(res, qc, req.answer),
        "language": lang,
        "p_off_topic": qc["p_off_topic"] if qc else None,
        "latency_ms": res["latency_ms"] + (qc["latency_ms"] if qc else 0.0),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.api:app", host="127.0.0.1", port=8000, reload=False)
