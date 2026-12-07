# Indexing — the build step

**Code:** `index.py` · **Output:** `data/<strategy>/embeddings.npy` + `metadata.json` (gitignored; rebuilt from `corpus/`)

## What an "index" is

Search has to be fast at query time, so you do the expensive work **once, ahead of time**, and save the result. That saved, query-ready structure is the index. It is the same idea as compiling: `corpus/` is source, `data/` is the build output, and you rebuild when the source (or the compiler) changes.

For vector search the expensive work is **embedding** — a neural-network forward pass per chunk (about 11,000 chunks for the biggest strategy). Chunking is cheap; embedding is what we cache.

```
corpus/*.txt ──chunk──▶ chunks ──embed──▶ (n_chunks, 384) matrix ──save──▶ data/<strategy>/
```

## Run it

```
.venv/bin/python src/indexing/index.py
```

Builds all three chunking strategies, one after another (about 40 seconds of embedding in total on an M4 Pro — 11s `fixed`, 11s `fixed_overlap`, 18s `semantic` in our last run — plus a few seconds to load the model once). Each run **overwrites** `data/<strategy>/`. One strategy only:

```
PYTHONPATH=src .venv/bin/python -c "from indexing.index import build_index, ChunkStrategy; build_index(ChunkStrategy.SEMANTIC)"
```

## What gets written

| File | Contents | Size (this corpus) |
|---|---|---|
| `embeddings.npy` | float32 matrix, shape `(n_chunks, 384)`, one row per chunk | 5.4 MB (`semantic`) – 16.9 MB (`fixed_overlap`) |
| `metadata.json` | list of `{text, article_id, chunk_index}`, **same order as the matrix rows** | — |

**Alignment by position is the contract.** `metadata[i]` describes `embeddings[i]`. There is no id column joining them — like two `List<T>`s that must stay index-aligned (or a struct-of-arrays layout). It's simple and fast, and it's fragile: if you ever re-order, filter or append to one but not the other, results silently attach the wrong text to the wrong vector. `index.py` writes both in one pass for exactly this reason; production vector stores keep ids and vectors together.

## When you must rebuild

| You changed... | Rebuild? |
|---|---|
| Added/edited articles in `corpus/` | Yes |
| Chunk size / overlap / strategy code | Yes (boundaries moved, so stored vectors are for the wrong text) |
| The embedding model (`MODEL_NAME`) | **Yes — and never mix models** (see `src/embedding/README.md`) |
| Search code, fusion, classifier, evals | No |

BM25 is *not* in `data/`: it is rebuilt from `corpus/` on every run (tokenizing 75 articles takes well under a second, so persisting it isn't worth the complexity).

## Scale: why a matrix file is fine here and what replaces it later

17 MB loads in milliseconds and a brute-force `embeddings @ query` over 11,000 rows takes about a millisecond, so **exact brute-force search is the right call at this size** — simple, and 100% accurate. At millions of vectors that cost grows linearly, and systems switch to **approximate nearest neighbour (ANN)** indexes (HNSW graphs, IVF clustering, product quantisation) that trade a little recall for orders-of-magnitude speed. That's what FAISS, pgvector, Elasticsearch/OpenSearch, Pinecone and others provide.

## Further study

- FAISS getting-started guide (`IndexFlatIP` is exactly our brute-force dot product; `IndexHNSWFlat` is the approximate version).
- Malkov & Yashunin (2016), *HNSW* — the dominant ANN algorithm in production vector search.
- Incremental/online indexing: how real systems add or delete documents without rebuilding everything.
