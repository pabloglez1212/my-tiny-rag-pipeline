# Search — three ways to retrieve, and why you want more than one

**Code:** `vector_search.py` (semantic) · `bm25_index.py` (lexical) · `hybrid_search.py` (both, fused)

| | Vector (semantic) | BM25 (lexical) | Hybrid |
|---|---|---|---|
| Matches on | meaning | the literal words | both |
| Granularity | **chunks** | **whole articles** | articles (vector collapsed to best chunk) |
| Strong at | paraphrase, vocabulary mismatch ("people without work" → *Unemployment*) | rare terms, names, jargon ("PageRank", "Volcker") | the robust middle |
| Weak at | rare tokens, exact strings, numbers | synonyms, vague queries | needs a fusion method (`src/fusion/`) |
| Needs | an index (`src/indexing/`) | just `corpus/*.txt` | both |

The headline finding of this project (see `evals/README.md`) is that the first two fail on **different queries**, which is the entire argument for the third.

## Setup and how to run

Prerequisites: `corpus/` (`src/ingestion/`) and, for vector/hybrid, the index (`src/indexing/`). Run from the project root.

```
# vector search — no argument runs 10 built-in queries on the fixed_overlap index
.venv/bin/python src/search/vector_search.py "what is the federal funds rate"

# BM25 — no argument runs 5 built-in queries
.venv/bin/python src/search/bm25_index.py "Federal Reserve interest rates"

# hybrid — prints BM25-alone, vector-alone and fused top-3 side by side
.venv/bin/python src/search/hybrid_search.py "what is stagflation"
.venv/bin/python src/search/hybrid_search.py "what is stagflation" --fusion zscore
.venv/bin/python src/search/hybrid_search.py "what is stagflation" --fusion weighted_rrf --weights 3,1
```

From Python (`PYTHONPATH=src` lets Python find the `search` package; same effect as the `sys.path` line at the top of each script):

```
PYTHONPATH=src .venv/bin/python -c "
from search.vector_search import search
from chunking.chunker import ChunkStrategy
for r in search('what causes inflation', ChunkStrategy.SEMANTIC, k=3):
    print(round(r['score'], 3), r['article_id'], r['text'][:60])"
```

## 1. Vector search (`vector_search.py`)

1. **Embed the query** with the *same* `embed()` that built the index (a different model gives meaningless scores and no error — see `src/embedding/README.md`).
2. **Score every chunk:** `cosine_similarity(query_vec, matrix)` — because all vectors are unit length this is one matrix multiplication, one score per chunk, in index order.
3. **Top-k:** `np.argsort(scores)[::-1][:k]` gives indices of the best scores (argsort ascending, reverse, slice — roughly `OrderByDescending().Take(k)` in LINQ, but yielding positions so we can look up metadata).

`search(query, strategy, k=5)` returns `{score, text, article_id, chunk_index}` dicts, best first. `load_index()` is wrapped in `@lru_cache` — a memoised, per-strategy cache — so the `.npy` file is read from disk once per process.

Cosine scores in practice land around 0.3–0.9. They are meaningful **only relative to each other within one query**: "0.78" does not mean "78% relevant", and a good match for one query may score lower than a poor match for another. This is exactly why fusion can't just add them to BM25 scores.

## 2. BM25 (`bm25_index.py`)

BM25 ("Best Match 25", Robertson & Spärck Jones, from the 1990s) is the classic keyword-ranking function and still the baseline every new retrieval method is compared with. Score for document `D` and query terms `q`:

```
score(D, Q) = Σ over query terms q:   IDF(q) · f(q,D)·(k1+1) / ( f(q,D) + k1·(1 − b + b·|D|/avgdl) )
```

Three ideas packed into that formula:

- **IDF — rare words matter more.** `IDF(q) ≈ ln((N − n_q + 0.5)/(n_q + 0.5))` with `N` documents and `n_q` containing the term. "the" appears everywhere → ~0 weight; "PageRank" appears in three articles → big weight. (`rank_bm25` floors negative IDFs to a small positive value.) This is why BM25 shines on the `rare_term` queries.
- **Term-frequency saturation (`k1 = 1.5`).** The 1st occurrence of a word is strong evidence, the 10th adds little: the `f/(f+k1)` shape flattens out. Unlike raw TF-IDF, repeating a word 100 times can't dominate.
- **Length normalisation (`b = 0.75`).** A long document naturally contains more words; the `|D|/avgdl` term penalises length so a 10,000-word article doesn't win just by being long.

We use `rank_bm25.BM25Okapi` with its defaults. The **tokenizer** (`tokenize()`: lowercase, split on whitespace, strip edge punctuation — nothing smarter) is used for *both* indexing and querying: if the two differ ("Fed" vs "fed"), tokens silently fail to match and the query just scores worse with no error. There is no stemming or stopword removal, so "rate" and "rates" are different terms — a known weakness (and an easy experiment).

**Article-level, not chunk-level:** BM25's counting statistics stay meaningful over long documents, so indexing whole articles is simpler and works fine, whereas an embedding needs short chunks to avoid dilution. The consequence is the *granularity mismatch* handled in hybrid below.

## 3. Hybrid (`hybrid_search.py`)

```python
hybrid_search(query, strategy="semantic", k_retrieve=20, k_final=5, fusion="rrf", fusion_params=None)
```

1. Run BM25 and vector search, each returning its top `k_retrieve=20`. (Deliberately deeper than `k_final`: fusion can only promote a result that appears in at least one list.)
2. **Reconcile granularity:** vector hits are chunks, BM25 hits are articles. Vector results are collapsed to *the best chunk per article* and re-ranked 1,2,3… so both lists speak "article ids". This throws away "this article matched in three places" — an accepted loss for a comparable id space.
3. **Fuse** the two lists with the algorithm named by `fusion` (RRF by default; five alternatives and the weights option are in `src/fusion/README.md`).
4. Return the top `k_final` as `{id, fused_score, text, ...}`.

The fusion algorithm is the optional `--fusion NAME` / `fusion="name"` argument, and weights go in `--weights 2,1` / `fusion_params={"weights": (2.0, 1.0)}` — see the fusion README for worked examples.

## How they compare on our evals (nDCG@5, 56 queries, `semantic` strategy)

| Query type | BM25 | Vector | Hybrid (RRF) |
|---|---|---|---|
| overall | 0.839 | 0.846 | 0.869 |
| `vocab_mismatch` (no shared words) | 0.786 | **0.992** | 0.976 |
| `rare_term` (names, jargon) | **0.940** | 0.666 | 0.796 |
| `needle` (fact in a long article) | **0.954** | 0.846 | 0.904 |
| `multi_topic` | 0.633 | **0.838** | 0.829 |
| exploratory (vague) | 0.519 | **0.731** | 0.654 |

Read it as a pattern, not as precise numbers: 6–7 queries per row means one query flipping moves a row by ~0.15 (details and caveats in `evals/README.md`). Note plain RRF is *not* the best column on any single row — it buys robustness (no catastrophic column) rather than wins.

## Gotchas

- **Order of operations in `build_bm25()`:** it rebuilds from `corpus/` every run, using the default path `corpus/` relative to your current directory — run from the project root.
- **Scores are not comparable across systems** (BM25 is unbounded and query-dependent; cosine is bounded and bunched). Never average them raw; that is the whole subject of `src/fusion/`.
- **Vector search returns several chunks of the same article** (look at the `federal funds rate` query: top 3 are all that article). That's fine for RAG context, but it's why evals and hybrid collapse to articles.

## Further study

- Robertson & Zaragoza (2009), *The Probabilistic Relevance Framework: BM25 and Beyond* — the definitive BM25 reference.
- **BM25F / field weighting**, and Lucene/Elasticsearch's BM25 (the production version of what you built).
- **SPLADE / learned sparse retrieval:** neural models that produce *sparse, BM25-like* vectors with learned term expansion — blurs the lexical/semantic line.
- **Cross-encoder re-ranking:** retrieve ~50 candidates cheaply (this folder), then re-score each (query, passage) pair with a heavier model — the standard next step after fusion.
- **Query expansion / rewriting** (see `src/classification/`, which already produces a `rewritten_query` nobody uses yet).
