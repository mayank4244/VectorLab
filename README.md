# VectorLab: C++ HNSW + Python RAG

A learning project with a hand-built C++ HNSW index plus Python KD-Tree and brute-force search, wrapped by a FastAPI document-search and RAG application. Choose cosine, Euclidean, or Manhattan distance and compare algorithms using Recall@K and latency.

## Architecture

```text
Browser UI ──HTTP──> FastAPI (Python)
                         ├── SQLite: documents + chunks
                         ├── Ollama: embeddings + answer generation
                         └── ctypes ──> C++ HNSW shared library
```

The C++ library owns graph construction and search. Python owns the API, persistence, chunking, Ollama calls, and evaluation orchestration. On startup the in-memory graph is rebuilt from vectors persisted in SQLite.

## Requirements

- Python 3.10+
- A C++17 compiler (`g++`); on Windows, MSYS2 UCRT64 GCC
- Ollama, with an embedding model and a chat model available

Default models are `nomic-embed-text` and `llama3.2`. Set `OLLAMA_BASE_URL`, `OLLAMA_EMBED_MODEL`, or `OLLAMA_CHAT_MODEL` to change them.

## Run on Windows

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
g++ -std=c++17 -O2 -shared -o .\native\hnsw.dll .\native\hnsw.cpp
ollama pull nomic-embed-text
ollama pull llama3.2
ollama serve   # if Ollama is not already running
uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000>. The app loads the sample corpus and embeds it on first run when the embedding model is available. If embeddings are unavailable, it still saves the text and uses keyword retrieval; Ollama's chat model is still needed to generate answers. Subsequent starts reuse the SQLite database. To reset the demo, stop the server and delete `data/vectordb.sqlite3`.

On macOS/Linux, build `native/libhnsw.so` (Linux) or `native/libhnsw.dylib` (macOS) with `g++ -std=c++17 -O2 -shared -fPIC native/hnsw.cpp -o native/libhnsw.so`, then set `HNSW_LIBRARY` to that path if needed.

## What to explore

- Add and delete documents. Text is split into overlapping chunks; each chunk gets an Ollama embedding and is inserted into the C++ graph.
- Ask a question. FastAPI embeds the query, retrieves chunks through HNSW, and sends only those chunks to Ollama for a cited answer.
- Choose HNSW (approximate), KD-Tree (exact), or brute force (exact), then select cosine, Euclidean, or Manhattan distance.
- Run the retrieval benchmark. It compares the selected algorithm's top-K with exact brute-force top-K using the selected metric. It reports Recall@K and elapsed time. KD-Tree timing includes tree construction; small corpora may show HNSW slower because exact search has little work to do.
- Use `GET /api/health` to inspect Ollama and native-index status.
- If the native DLL is unavailable, HNSW selection falls back to exact vector search. If embeddings are unavailable, search falls back to keyword matching. KD-Tree and brute force do not require the C++ DLL.

## HNSW implementation sketch

Each C++ node stores an external integer ID, a float vector, and one neighbor list per graph level. The maximum level is sampled geometrically. During insertion, the index starts from the current entry point, greedily descends higher layers, then performs a bounded best-first search on each layer where the new node exists. It connects the new node to up to `M` nearby candidates and trims overfull neighbor lists. Search greedily descends the upper layers and runs a best-first beam search at layer 0. The selected metric is used for graph construction and search.

The exported C ABI is intentionally small: `hnsw_create`, `hnsw_add`, `hnsw_search`, `hnsw_size`, and `hnsw_destroy`. Python owns the vectors in SQLite and rebuilds the native in-memory index on startup, after deletion, or when the HNSW metric changes. `M`, `efConstruction`, and `efSearch` are configurable in `.env`. The KD-Tree and brute-force implementations are in Python; KD-Tree uses exact coordinate bounds for Euclidean and Manhattan distance and traverses both branches for cosine distance.

This is a compact educational HNSW, not a drop-in implementation of a production library. Its neighbor selection is simplified and it has no persistence, concurrent mutation support, filtering, or native deletion. The Python service serializes index operations and rebuilds after document deletion.

## API

- `GET /api/documents`
- `POST /api/documents` with `{"title":"...","text":"..."}`
- `DELETE /api/documents/{document_id}`
- `POST /api/search` with `{"query":"...","k":5,"algorithm":"hnsw","metric":"cosine"}`
- `POST /api/ask` with `{"question":"...","k":5,"algorithm":"hnsw","metric":"cosine"}`
- `POST /api/evaluate` with `{"query":"...","k":5,"algorithm":"hnsw","metric":"cosine"}`
- `GET /api/health`

## Evaluation notes

The benchmark's exact brute-force results are the reference set for Recall@K. For HNSW this measures approximate-neighbor fidelity; exact algorithms should return Recall@K of 1.0 apart from tie-ordering. This does not measure whether retrieved passages answer a question. RAG answer quality needs a separate query/evidence set and human or rubric-based assessment. Do not report benchmark values until you have run the system on a stated corpus and recorded the results.

The bundled sample texts are short educational demo notes. The project does not ship a large licensed knowledge base. For a public demo, use documents you have permission to host and show their source and attribution.

## Scope

This is an educational single-process index, not a production database. The graph is rebuilt at startup and when the HNSW metric changes. HNSW is approximate; its recall and latency depend on graph size and search parameters. The implementation favors understandable code over advanced heuristics and production hardening.
