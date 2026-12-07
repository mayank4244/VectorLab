from __future__ import annotations

import json
import hashlib
import math
import re
import sqlite3
import threading
import time
from typing import Any

import numpy as np

from . import ollama_client, storage
from .native_index import NativeIndex
from .settings import settings

LOCK = threading.RLock()
SAMPLE_DOCS = [
    ("How web search works", "A search engine builds an index so it can find useful pages without scanning every page for every query. A crawler discovers pages, a parser extracts text, and an inverted index maps terms to documents. Ranking combines text relevance, freshness, quality, and user context. Modern search can also use dense vector embeddings to find semantically related passages even when the exact words differ."),
    ("Vector embeddings and cosine similarity", "An embedding model converts text into a list of numbers called a vector. Texts with related meanings often have vectors pointing in similar directions. Cosine similarity compares the angle between vectors; cosine distance is one minus cosine similarity. Embeddings support semantic search, clustering, recommendations, and retrieval augmented generation."),
    ("Approximate nearest neighbor search", "Exact nearest neighbor search calculates the distance from a query vector to every vector in the collection. This is simple and gives an exact answer, but work grows with the number of vectors. Approximate nearest neighbor indexes trade a small amount of recall for lower query latency. HNSW uses a navigable multilayer graph to explore promising neighborhoods quickly."),
    ("Retrieval augmented generation", "Retrieval augmented generation, or RAG, retrieves relevant source passages before asking a language model to answer. A typical pipeline chunks documents, embeds chunks, retrieves the nearest chunks for a question, and places those passages in the model context. Answers should cite retrieved sources and say when the evidence does not contain the answer. RAG can reduce unsupported answers but does not guarantee correctness."),
    ("Evaluating vector search", "Recall at K measures how many of the exact nearest neighbors also appear in the approximate top K results. To calculate it, run exact brute force and approximate search for the same query and compare result identifiers. Latency should be measured separately across multiple queries and corpus sizes. A small corpus may favor brute force because index traversal has overhead."),
    ("HNSW parameters", "HNSW uses M to control graph connectivity, efConstruction to control candidate exploration during insertion, and efSearch to control the breadth of query exploration. Increasing these values generally uses more memory or computation and can improve recall. Parameter values should be tuned against representative data using both latency and recall measurements."),
    ("Python and C++ service boundaries", "A hybrid application can keep latency-sensitive or algorithmic code in a native library while using Python for APIs and model integrations. A narrow C ABI can expose functions such as create, insert, search, and destroy. Python ctypes can call those functions without copying the entire graph into Python objects. The boundary should validate dimensions and identifiers."),
    ("Document chunking", "Long documents are split into smaller overlapping passages before embedding. Chunk size controls how much context is represented by each vector; overlap helps preserve meaning across boundaries. Retrieval results should retain document title, source, and chunk position so answers can be traced back to the original material."),
]


class VectorService:
    def __init__(self, db: sqlite3.Connection):
        self.db = db
        self.index: NativeIndex | None = None
        self.index_metric: str | None = None
        self.dimensions: int | None = None
        self.index_error: str | None = None

    def rebuild(self, metric: str = "cosine") -> None:
        with LOCK:
            chunks = storage.all_chunks(self.db)
            if not chunks:
                if self.index:
                    self.index.close()
                self.index = None
                self.index_metric = None
                self.dimensions = None
                self.index_error = None
                return
            vector_chunks = [chunk for chunk in chunks if chunk["embedding"]]
            if not vector_chunks:
                if self.index:
                    self.index.close()
                self.index = None
                self.index_metric = None
                self.dimensions = None
                self.index_error = "No chunks have embeddings; using keyword retrieval."
                return
            dim = len(vector_chunks[0]["embedding"])
            try:
                fresh = NativeIndex(dim, settings.hnsw_m, settings.hnsw_ef_construction, settings.hnsw_ef_search, metric)
            except FileNotFoundError as exc:
                if self.index:
                    self.index.close()
                self.index = None
                self.index_metric = None
                self.dimensions = dim
                self.index_error = str(exc)
                return
            for chunk in vector_chunks:
                if len(chunk["embedding"]) != dim:
                    fresh.close()
                    raise ValueError("Stored vectors have inconsistent dimensions; clear the local database and re-index.")
                fresh.add(chunk["id"], chunk["embedding"])
            old = self.index
            self.index, self.dimensions, self.index_metric = fresh, dim, metric
            if old:
                old.close()
            self.index_error = None

    async def ensure_seeded(self) -> None:
        if storage.list_documents(self.db):
            return
        for title, text in SAMPLE_DOCS:
            await self.add_document(title, text, "Bundled demo corpus")

    async def add_document(self, title: str, text: str, source: str = "User supplied") -> dict[str, Any]:
        chunks = chunk_text(text)
        if not chunks:
            raise ValueError("Document has no text to index")
        vectors: list[list[float]] = []
        embedding_error: str | None = None
        try:
            vectors = [await ollama_client.embed(chunk) for chunk in chunks]
        except Exception as exc:
            embedding_error = str(exc)
        dimensions = {len(v) for v in vectors}
        if vectors and (len(dimensions) != 1 or (self.dimensions and next(iter(dimensions)) != self.dimensions)):
            embedding_error = "Embedding dimension differs from the current index; stored this document for keyword search."
            vectors = []
        with LOCK:
            cur = self.db.execute("INSERT INTO documents(title, source) VALUES (?, ?)", (title.strip(), source))
            document_id = cur.lastrowid
            chunk_ids = []
            for ordinal, chunk in enumerate(chunks):
                vector = vectors[ordinal] if vectors else []
                cur = self.db.execute(
                    "INSERT INTO chunks(document_id, ordinal, text, embedding) VALUES (?, ?, ?, ?)",
                    (document_id, ordinal, chunk, json.dumps(vector)),
                )
                chunk_id = cur.lastrowid
                chunk_ids.append(chunk_id)
            self.db.commit()
            try:
                if vectors and self.index is None:
                    self.rebuild()
                elif vectors and self.index is not None:
                    for chunk_id, vector in zip(chunk_ids, vectors):
                        self.index.add(chunk_id, vector)
            except Exception as exc:
                self.index_error = str(exc)
                self.rebuild()
        return {
            "id": document_id, "title": title.strip(), "source": source, "chunks": len(chunks),
            "mode": "hnsw" if self.index else "exact-vector / keyword fallback",
            "note": embedding_error or self.index_error,
        }

    def delete_document(self, document_id: int) -> bool:
        with LOCK:
            cur = self.db.execute("DELETE FROM documents WHERE id=?", (document_id,))
            self.db.commit()
            if cur.rowcount:
                self.rebuild()
                return True
            return False

    def _decorate(self, found: list[tuple[int, float]], metric: str) -> list[dict[str, Any]]:
        if not found:
            return []
        ids = [x[0] for x in found]
        placeholders = ",".join("?" for _ in ids)
        rows = self.db.execute(f"""SELECT c.id, c.document_id, c.ordinal, c.text, d.title, d.source
          FROM chunks c JOIN documents d ON d.id=c.document_id WHERE c.id IN ({placeholders})""", ids).fetchall()
        by_id = {r["id"]: dict(r) for r in rows}
        result = []
        for chunk_id, distance in found:
            if chunk_id in by_id:
                result.append({
                    **by_id[chunk_id], "distance": distance,
                    "similarity": max(0.0, 1.0 - distance) if metric == "cosine" else None,
                })
        return result

    async def search(self, query: str, k: int, algorithm: str = "hnsw", metric: str = "cosine") -> dict[str, Any]:
        vector: list[float] | None = None
        embedding_error: str | None = None
        try:
            vector = await ollama_client.embed(query)
        except Exception as exc:
            embedding_error = str(exc)
        with LOCK:
            chunks = storage.all_chunks(self.db)
            if not chunks:
                raise RuntimeError("No documents are indexed yet. Add a document first.")
            valid = [c for c in chunks if c["embedding"]]
            if vector and valid and algorithm == "hnsw":
                if not self.index or self.index_metric != metric:
                    self.rebuild(metric)
                if self.index:
                    found = self.index.search(vector, min(k, self.index.size))
                    mode = f"C++ HNSW · {metric}"
                else:
                    found = brute_force_search(vector, valid, k, metric)
                    mode = f"Python brute force fallback · {metric}"
            elif vector and valid and algorithm == "kd_tree":
                found = kd_tree_search(vector, valid, k, metric)
                mode = f"Python KD-Tree · {metric}"
            elif vector and valid:
                found = brute_force_search(vector, valid, k, metric)
                mode = f"Python brute force · {metric}"
            else:
                found = lexical_search(query, chunks, k)
                mode = "BM25-style keyword fallback (embedding unavailable)"
            results = self._decorate(found, metric)
            visual = self._visualization(query, vector, chunks, results)
            return {"results": results, "mode": mode, "embedding_error": embedding_error, "visualization": visual}

    def _visualization(self, query: str, query_vector: list[float] | None, chunks: list[dict], results: list[dict]) -> dict:
        valid = [c for c in chunks if c["embedding"]]
        use_vectors = bool(query_vector and valid and len(valid[0]["embedding"]) == len(query_vector))
        if use_vectors:
            display_chunks = valid
            document_matrix = np.asarray([c["embedding"] for c in valid], dtype=np.float32)
            query_row = np.asarray(query_vector, dtype=np.float32)
        else:
            display_chunks = chunks
            document_matrix = np.asarray([hashed_text_vector(c["text"]) for c in chunks], dtype=np.float32)
            query_row = hashed_text_vector(query)
        center = document_matrix.mean(axis=0)
        centered = document_matrix - center
        if len(document_matrix) > 1 and np.any(centered):
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            basis = vt[: min(2, len(vt))].T
        else:
            basis = np.eye(document_matrix.shape[1], min(2, document_matrix.shape[1]), dtype=np.float32)
        document_coords = centered @ basis
        query_coords = (query_row - center) @ basis
        if document_coords.shape[1] == 1:
            document_coords = np.column_stack([document_coords[:, 0], np.zeros(len(document_coords))])
            query_coords = np.append(query_coords, 0.0)
        lo, hi = document_coords.min(axis=0), document_coords.max(axis=0)
        span = np.where((hi - lo) < 1e-8, 1.0, hi - lo)
        normalized = 8 + 84 * (document_coords - lo) / span
        query_normalized = np.clip(8 + 84 * (query_coords - lo) / span, 2, 98)
        hits = {r["id"] for r in results}
        points = []
        for idx, chunk in enumerate(display_chunks):
            points.append({
                "id": chunk["id"], "title": chunk["title"], "x": float(normalized[idx, 0]),
                "y": float(normalized[idx, 1]), "hit": chunk["id"] in hits,
            })
        query_point = {"x": float(query_normalized[0]), "y": float(query_normalized[1])}
        return {"points": points, "query": query_point, "projection": "PCA of embeddings" if use_vectors else "PCA of hashed text features"}

    async def evaluate(self, query: str, k: int, algorithm: str = "hnsw", metric: str = "cosine") -> dict[str, Any]:
        vector = await ollama_client.embed(query)
        with LOCK:
            chunks = [c for c in storage.all_chunks(self.db) if c["embedding"]]
            if not chunks:
                raise RuntimeError("No embedded chunks available for evaluation.")
            exact_start = time.perf_counter()
            exact = brute_force_search(vector, chunks, k, metric)
            exact_ms = (time.perf_counter() - exact_start) * 1000
            start = time.perf_counter()
            if algorithm == "hnsw":
                if not self.index or self.index_metric != metric:
                    self.rebuild(metric)
                if not self.index:
                    raise RuntimeError("C++ HNSW DLL unavailable; select KD-Tree or Brute Force, or build the DLL.")
                result = self.index.search(vector, min(k, self.index.size))
            elif algorithm == "kd_tree":
                result = kd_tree_search(vector, chunks, k, metric)
            else:
                result = brute_force_search(vector, chunks, k, metric)
            approx_ms = (time.perf_counter() - start) * 1000
            exact_ids = {item_id for item_id, _ in exact}
            result_ids = {item_id for item_id, _ in result}
            recall = len(exact_ids & result_ids) / max(1, len(exact_ids))
            return {
                "query": query, "k": k, "corpus_chunks": len(chunks), "algorithm": algorithm, "metric": metric,
                "recall_at_k": recall, "algorithm_latency_ms": approx_ms, "exact_latency_ms": exact_ms,
                "exact_ids": [i for i, _ in exact], "retrieved_ids": [i for i, _ in result],
                "note": f"Exact {metric} top-K is the reference. Latency is one local run; KD-Tree timing includes tree construction.",
            }


def chunk_text(text: str, words: int = 180, overlap: int = 30) -> list[str]:
    tokens = text.split()
    if not tokens:
        return []
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(len(tokens), start + words)
        chunks.append(" ".join(tokens[start:end]))
        if end == len(tokens):
            break
        start = end - overlap
    return chunks


def vector_distance(a: np.ndarray, b: np.ndarray, metric: str) -> float:
    if metric == "euclidean":
        return float(np.linalg.norm(a - b))
    if metric == "manhattan":
        return float(np.abs(a - b).sum())
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return 1.0 - float(np.dot(a, b) / denom) if denom > 1e-12 else 1.0


def brute_force_search(query_vector: list[float], chunks: list[dict], k: int, metric: str) -> list[tuple[int, float]]:
    q = np.asarray(query_vector, dtype=np.float32)
    compatible = [c for c in chunks if c["embedding"] and len(c["embedding"]) == len(q)]
    ranked = [(vector_distance(q, np.asarray(c["embedding"], dtype=np.float32), metric), c["id"]) for c in compatible]
    ranked.sort(key=lambda item: item[0])
    return [(item_id, distance) for distance, item_id in ranked[:k]]


def kd_tree_search(query_vector: list[float], chunks: list[dict], k: int, metric: str) -> list[tuple[int, float]]:
    q = np.asarray(query_vector, dtype=np.float32)
    compatible = [c for c in chunks if c["embedding"] and len(c["embedding"]) == len(q)]
    if not compatible:
        return []
    vectors = np.asarray([c["embedding"] for c in compatible], dtype=np.float32)
    ids = [c["id"] for c in compatible]

    def build(indices: np.ndarray):
        if not len(indices):
            return None
        axis = int(np.argmax(np.var(vectors[indices], axis=0)))
        ordered = indices[np.argsort(vectors[indices, axis])]
        mid = len(ordered) // 2
        index = int(ordered[mid])
        return (index, axis, float(vectors[index, axis]), build(ordered[:mid]), build(ordered[mid + 1:]))

    root = build(np.arange(len(compatible)))
    best: list[tuple[float, int]] = []

    def visit(node) -> None:
        if node is None:
            return
        index, axis, split, left, right = node
        distance = vector_distance(q, vectors[index], metric)
        best.append((distance, index))
        best.sort(key=lambda pair: pair[0])
        if len(best) > k:
            best.pop()
        delta = float(q[axis] - split)
        near, far = (left, right) if delta <= 0 else (right, left)
        visit(near)
        if metric == "cosine" or len(best) < k or abs(delta) <= best[-1][0]:
            visit(far)

    visit(root)
    return [(ids[index], distance) for distance, index in best]


def lexical_search(query: str, chunks: list[dict], k: int) -> list[tuple[int, float]]:
    """A small BM25-style fallback so RAG still works without query embeddings."""
    tokenize = lambda value: re.findall(r"[\w'-]+", value.lower())
    query_terms = tokenize(query)
    corpus = [tokenize(c["text"]) for c in chunks]
    if not query_terms:
        return []
    n = len(corpus)
    avg_len = max(1.0, sum(map(len, corpus)) / max(1, n))
    df = {term: sum(term in set(tokens) for tokens in corpus) for term in set(query_terms)}
    scores = []
    for chunk, tokens in zip(chunks, corpus):
        tf = {term: tokens.count(term) for term in set(query_terms)}
        score = 0.0
        for term, freq in tf.items():
            if freq:
                idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
                norm = freq * 2.2 / (freq + 1.2 * (0.25 + 0.75 * len(tokens) / avg_len))
                score += idf * norm
        if score > 0:
            scores.append((chunk["id"], score))
    scores.sort(key=lambda item: item[1], reverse=True)
    top = scores[:k]
    max_score = top[0][1] if top else 1.0
    return [(item_id, 1.0 - score / max_score) for item_id, score in top]


def hashed_text_vector(text: str, dimensions: int = 64) -> np.ndarray:
    """Deterministic feature hashing, only used to visualize the no-embedding fallback."""
    out = np.zeros(dimensions, dtype=np.float32)
    for token in re.findall(r"[\w'-]+", text.lower()):
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        slot = int.from_bytes(digest[:4], "little") % dimensions
        sign = 1.0 if digest[4] & 1 else -1.0
        out[slot] += sign
    norm = np.linalg.norm(out)
    return out / norm if norm else out
