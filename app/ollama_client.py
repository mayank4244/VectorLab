from __future__ import annotations

import httpx
import json

from .settings import settings


async def embed(text: str) -> list[float]:
    async with httpx.AsyncClient(timeout=120) as client:
        response = await client.post(
            f"{settings.ollama_base_url.rstrip('/')}/api/embed",
            json={"model": settings.ollama_embed_model, "input": text},
        )
        response.raise_for_status()
        payload = response.json()
        vectors = payload.get("embeddings") or []
        if not vectors:
            raise RuntimeError("Ollama returned no embedding. Check that the embedding model is installed.")
        return vectors[0]


async def generate(question: str, contexts: list[dict]) -> str:
    sources = "\n\n".join(
        f"[Source {i + 1}: {c['title']} | chunk {c['ordinal'] + 1}]\n{c['text']}"
        for i, c in enumerate(contexts)
    )
    prompt = (
        "Answer the user's question using only the supplied source excerpts. "
        "If they do not contain enough information, say so. Cite claims with [Source N].\n\n"
        f"SOURCES:\n{sources}\n\nQUESTION: {question}"
    )
    async with httpx.AsyncClient(timeout=180) as client:
        response = await client.post(
            f"{settings.ollama_base_url.rstrip('/')}/api/chat",
            json={"model": settings.ollama_chat_model, "messages": [{"role": "user", "content": prompt}], "stream": False},
        )
        response.raise_for_status()
        return response.json().get("message", {}).get("content", "")


async def generate_stream(question: str, contexts: list[dict]):
    sources = "\n\n".join(
        f"[Source {i + 1}: {c['title']} | chunk {c['ordinal'] + 1}]\n{c['text']}"
        for i, c in enumerate(contexts)
    )
    prompt = (
        "Answer using only the supplied excerpts. If they do not answer the question, say the information "
        "is not in the documents. Cite relevant claims with [Source N]. Keep the answer concise.\n\n"
        f"SOURCES:\n{sources}\n\nQUESTION: {question}"
    )
    async with httpx.AsyncClient(timeout=180) as client:
        async with client.stream(
            "POST",
            f"{settings.ollama_base_url.rstrip('/')}/api/chat",
            json={
                "model": settings.ollama_chat_model,
                "messages": [{"role": "user", "content": prompt}],
                "stream": True,
                "keep_alive": "10m",
                "options": {"temperature": 0.2, "num_predict": 192},
            },
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line:
                    continue
                data = json.loads(line)
                text = data.get("message", {}).get("content", "")
                if text:
                    yield text
                if data.get("done"):
                    break


async def status() -> dict:
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            response = await client.get(f"{settings.ollama_base_url.rstrip('/')}/api/tags")
            response.raise_for_status()
            models = [m.get("name", "") for m in response.json().get("models", [])]
            return {"online": True, "models": models}
    except Exception as exc:
        return {"online": False, "error": str(exc)}
