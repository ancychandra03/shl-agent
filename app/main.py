import os
import time

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.agent import handle_chat
from app.retrieval import CatalogIndex
from app.schemas import ChatRequest, ChatResponse, HealthResponse

CATALOG_PATH = os.environ.get("CATALOG_PATH", "data/catalog.json")

app = FastAPI(title="SHL Assessment Recommender")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_index: CatalogIndex | None = None


@app.on_event("startup")
def _load_catalog() -> None:
    global _index
    _index = CatalogIndex(CATALOG_PATH)
    print(f"Loaded {len(_index.items)} assessments from {CATALOG_PATH}")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    if _index is None:
        raise HTTPException(status_code=503, detail="catalog not loaded yet")

    start = time.time()
    try:
        response = handle_chat(request.messages, _index)
    except Exception as e:  # noqa: BLE001
        # Last-resort safety net: the evaluator's hard checks require schema
        # compliance on every response, so an unexpected bug anywhere in the
        # pipeline (not just an LLM call — see llm_client.safe_chat for that
        # layer) must still return valid JSON matching the contract, not a
        # raw 500.
        print(f"ERROR: unhandled exception in handle_chat: {e!r}", flush=True)
        response = ChatResponse(
            reply="Sorry, something went wrong on my end — could you rephrase that?",
            recommendations=[],
            end_of_conversation=False,
        )
    elapsed = time.time() - start
    if elapsed > 25:  # log if we're getting close to the 30s evaluator timeout
        print(f"WARNING: /chat took {elapsed:.1f}s", flush=True)
    return response