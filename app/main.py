from __future__ import annotations

import sqlite3
import asyncio
import json
from contextlib import suppress
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import ollama_client, storage
from .service import VectorService
from .settings import settings

ROOT = Path(__file__).resolve().parents[1]
db = storage.connect()
storage.initialize(db)
service = VectorService(db)
startup_error: str | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global startup_error
    async def prepare_index() -> None:
        global startup_error
        try:
            if storage.list_documents(db):
                service.rebuild()
            else:
                await service.ensure_seeded()
            startup_error = None
        except Exception as exc:
            startup_error = str(exc)

    index_task = asyncio.create_task(prepare_index())
    yield
    index_task.cancel()
    with suppress(asyncio.CancelledError):
        await index_task
    if service.index:
        service.index.close()
    db.close()


app = FastAPI(title="VectorLab", description="C++ HNSW retrieval with Python RAG", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=ROOT / "web"), name="static")


class DocumentInput(BaseModel):
    title: str = Field(min_length=1, max_length=160)
    text: str = Field(min_length=20, max_length=100_000)


class QueryInput(BaseModel):
    query: str = Field(min_length=2, max_length=2_000)
    k: int = Field(default=5, ge=1, le=20)
    algorithm: Literal["hnsw", "kd_tree", "brute_force"] = "hnsw"
    metric: Literal["cosine", "euclidean", "manhattan"] = "cosine"


class AskInput(BaseModel):
    question: str = Field(min_length=2, max_length=2_000)
    k: int = Field(default=5, ge=1, le=10)
    algorithm: Literal["hnsw", "kd_tree", "brute_force"] = "hnsw"
    metric: Literal["cosine", "euclidean", "manhattan"] = "cosine"


def translate_error(exc: Exception) -> HTTPException:
    text = str(exc)
    if "ConnectError" in type(exc).__name__ or "Connection refused" in text or "All connection attempts failed" in text:
        return HTTPException(503, "Cannot reach Ollama. Start it and check OLLAMA_BASE_URL.")
    if isinstance(exc, httpx.HTTPStatusError):
        return HTTPException(503, f"Ollama returned HTTP {exc.response.status_code}. Check that the configured chat model is pulled (default: llama3.2).")
    if isinstance(exc, (FileNotFoundError, RuntimeError)):
        return HTTPException(503, text)
    return HTTPException(500, text)


@app.get("/")
def home():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/api/health")
async def health():
    ollama = await ollama_client.status()
    return {
        "ok": service.index is not None,
        "hnsw_loaded": service.index is not None,
        "indexed_chunks": service.index.size if service.index else 0,
        "dimensions": service.dimensions,
        "index_error": service.index_error,
        "ollama": ollama,
        "startup_error": startup_error,
    }


@app.get("/api/documents")
def documents():
    return storage.list_documents(db)


@app.post("/api/documents")
async def add_document(payload: DocumentInput):
    try:
        return await service.add_document(payload.title, payload.text)
    except Exception as exc:
        raise translate_error(exc)


@app.delete("/api/documents/{document_id}")
def delete_document(document_id: int):
    try:
        if not service.delete_document(document_id):
            raise HTTPException(404, "Document not found")
        return {"deleted": True, "id": document_id}
    except HTTPException:
        raise
    except Exception as exc:
        raise translate_error(exc)


@app.post("/api/search")
async def search(payload: QueryInput):
    try:
        return {"query": payload.query, **await service.search(payload.query, payload.k, payload.algorithm, payload.metric)}
    except Exception as exc:
        raise translate_error(exc)


@app.post("/api/ask")
async def ask(payload: AskInput):
    try:
        retrieval = await service.search(payload.question, payload.k, payload.algorithm, payload.metric)
    except Exception as exc:
        raise translate_error(exc)

    async def events():
        yield json.dumps({
            "type": "meta", "question": payload.question, "sources": retrieval["results"],
            "mode": retrieval["mode"], "embedding_error": retrieval["embedding_error"],
            "visualization": retrieval["visualization"],
        }) + "\n"
        if not retrieval["results"]:
            yield json.dumps({"type": "token", "text": "I couldn't find a relevant passage in the indexed documents. Try a more specific question or add a document that covers this topic."}) + "\n"
            yield json.dumps({"type": "done"}) + "\n"
            return
        try:
            async for token in ollama_client.generate_stream(payload.question, retrieval["results"]):
                yield json.dumps({"type": "token", "text": token}) + "\n"
            yield json.dumps({"type": "done"}) + "\n"
        except Exception as exc:
            error = translate_error(exc)
            yield json.dumps({"type": "error", "detail": error.detail}) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.post("/api/evaluate")
async def evaluate(payload: QueryInput):
    try:
        return await service.evaluate(payload.query, payload.k, payload.algorithm, payload.metric)
    except Exception as exc:
        raise translate_error(exc)
