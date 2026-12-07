# Embedding — turning text into vectors you can compare

**Code:** `embedder.py` (the pipeline's `embed()` function) · `explore_embeddings.py` (the first scratch experiment, kept as a readable demo)

## The idea

An **embedding** maps a piece of text to a point in a high-dimensional space (384 dimensions here) such that **texts with similar meaning land close together**. Search then becomes geometry: embed the query, find the nearest chunk vectors. "People without work" and "unemployment" share no words, but their vectors point in nearly the same direction — that is exactly what keyword search (BM25) cannot do and what the `vocab_mismatch` eval queries test.

## How a vector is actually produced (`BAAI/bge-small-en-v1.5`)

The sentence-transformers model is a three-stage pipeline (you can see it with `list(model)` → `Transformer`, `Pooling`, `Normalize`):

1. **Tokenize.** Text is split into WordPiece sub-word tokens (`"Federal Reserve raised rates"` → `federal`, `reserve`, `raised`, `rates`; rare words split into pieces) and mapped to ids from a 30,522-entry vocabulary. Input is capped at **512 tokens** — anything longer is silently truncated (see `src/chunking/README.md` for the ~10% of `semantic` chunks this hits).
2. **Transformer encoder.** A BERT-style network — 12 layers, hidden size 384, 12 attention heads, ~33M parameters — turns each token into a 384-number contextual vector. "Contextual" means the vector for *bank* differs in "river bank" vs "bank loan", because attention lets every token look at every other token.
3. **Pooling → one vector.** We need one vector per text, not one per token. BGE uses **CLS pooling**: it takes the output at the special first `[CLS]` token, which training taught the model to use as a summary of the whole input. (Other models average all token vectors — "mean pooling".)
4. **Normalize.** The vector is scaled to length 1.

**Why do similar meanings end up close?** Through *contrastive training*: the model is shown millions of (query, relevant passage) pairs and trained to pull matching pairs together and push non-matching ones apart. Nothing about "meaning" is hand-coded; the geometry is learned from which texts humans paired together.

## Why unit-length vectors (and the one redundancy in our code)

Cosine similarity is `dot(a, b) / (|a|·|b|)`. If every vector has length 1, the denominator is 1 and **cosine similarity equals the plain dot product** — so searching the whole corpus becomes a single matrix multiplication (`embeddings @ query_vec`), with no per-comparison norm calculation.

`embed()` L2-normalizes every row itself. Worth knowing: this particular model *already* ends with a `Normalize` stage, so that division is a harmless no-op here. We keep it deliberately — it makes the "all vectors are unit length" guarantee explicit and protects the search math if someone swaps in a model without a normalize layer.

## `embed()` in practice

```python
embed(["text one", "text two"])   # -> np.ndarray, shape (2, 384), each row length 1
```

- **Batching:** texts go through the model 32 at a time. One giant `encode()` call would hold every intermediate activation in memory at once; batching gives a fixed memory ceiling at a small speed cost.
- **Model loaded once** at import (`_model`), reused by every call — model loading takes seconds, so doing it per call would dominate.
- The first run downloads the model weights (~130 MB) and caches them locally.

Run the module directly for a smoke test:

```
.venv/bin/python src/embedding/embedder.py
# Shape: (3, 384) ...
```

## How we *verify* embeddings are working

Embedding bugs are silent: wrong vectors don't crash, they just return confidently wrong search results. So checks matter. The ones used here:

| Check | What it proves | Where |
|---|---|---|
| **Sanity ranking:** related sentences score higher than unrelated ones | The model is loaded and behaves semantically | `explore_embeddings.py` — measured: "cat vs kitten" **0.65**, "cat vs stock market" **0.35** |
| **Shape** `(n_chunks, 384)` and `n_chunks == len(metadata)` | Vectors and chunk records are aligned row-for-row | printed by `index.py` |
| **Unit norm:** every row has length ≈ 1 | The dot-product-equals-cosine shortcut is valid | measured: max deviation from 1 is **1.2e-7** (float rounding) |
| **Same model for index and query** | Scores are meaningful at all | `vector_search.py` calls the *same* `embed()` for the query |
| **Eval suite** (`evals/`) | End-to-end: do the right articles come back? | `evals/run_evals.py` |

**The same-model rule is the big one.** Embeddings from two different models live in unrelated spaces. Even with equal dimensions, "dimension 42" of one model means nothing in another — the math still runs and produces plausible-looking numbers, so you get garbage with no error. If you ever change `MODEL_NAME`, **rebuild the index** (`src/indexing/`) — never mix.

To eyeball a result yourself:

```
.venv/bin/python src/search/vector_search.py "people without work"
```

## Gotchas worth knowing

- **BGE's query instruction.** The BGE model card describes prefixing *short search queries* with `"Represent this sentence for searching relevant passages: "` (documents get no prefix), because the model was trained for asymmetric query→passage retrieval. For the v1.5 release the authors say the instruction became *optional* (retrieval works without it, with a small drop), and this project embeds queries and passages identically. That makes it an easy, honest experiment: add the prefix in `vector_search.py`'s query embedding and compare with `evals/run_evals.py` — but with 56 queries, expect to see only a small effect, if any.
- **Embedding dimension is a cost knob:** 384 dims × 4 bytes × 10,974 chunks ≈ 17 MB. Larger models (768/1024/3072 dims) improve quality but multiply memory and latency.
- **`bge-small` is English-only** and was trained on data up to its release; it knows nothing about newer terms.
- **Embeddings capture topic well, but not everything:** negation ("not inflation"), exact numbers/names and rare tokens are weak spots — the reason hybrid search with BM25 exists (see `src/search/README.md`).

## Further study

- Reimers & Gurevych (2019), *Sentence-BERT* — the origin of sentence-transformers.
- **MTEB leaderboard** (huggingface.co/spaces/mteb/leaderboard) — how embedding models are compared across retrieval and other tasks; where `bge-small` sits against larger/newer models.
- Xiao et al. (2023), *C-Pack* — the paper behind the BGE family.
- **Matryoshka embeddings:** train vectors so the first N dimensions are themselves a good embedding — cheap size/quality trade-off.
- **Approximate nearest neighbour (ANN)** indexes (HNSW, IVF; FAISS, hnswlib): how search stays fast at millions of vectors where our brute-force matrix multiply would not.
- **Fine-tuning** an embedding model on your own (query, passage) pairs — typically the largest single quality gain for a domain-specific search.
