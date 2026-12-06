# MyTinyRagPipeline

A miniature RAG (Retrieval-Augmented Generation) search pipeline over a
small corpus of Wikipedia articles — built as a learning project while
prepping for a search/RAG-focused role.

The pipeline: fetch articles → chunk them → embed the chunks → search them
by semantic similarity. Each stage is a separate script in `src/`, and each
stage's output is cached to disk so you don't have to re-run earlier,
slower stages just to experiment with a later one.

## Setup

```
python3.11 -m venv .venv       # if .venv doesn't already exist (3.11 recommended: 3.9 is end-of-life, and numpy 2.0.2 supports up to 3.12)
.venv/bin/pip install -r requirements.txt
```

Every command below uses `.venv/bin/python` explicitly rather than plain
`python`, so it always runs inside the virtual environment where the
dependencies are installed. If you've activated the venv in your shell
(`source .venv/bin/activate`), plain `python` works too.

## Pipeline

Run these in order from the project root — each step depends on the
previous one's output on disk.

### 1. Fetch the corpus

```
.venv/bin/python src/fetch.py
```

Downloads 75 Wikipedia articles (Federal Reserve, inflation, AI, climate
change, Supreme Court, health, media, sports, etc. — see `ARTICLE_TITLES`
in `src/fetch.py`; the original 25 were expanded to 75 so clustering and
evals have enough overlapping themes to be interesting) as
plain `.txt` files into `corpus/`. Safe to re-run: articles already saved
to disk are skipped.

### 2. Build the index

```
.venv/bin/python src/index.py
```

Reads every file in `corpus/`, splits each article into chunks, embeds
every chunk with `BAAI/bge-small-en-v1.5`, and saves the result to
`data/<strategy>/`:

- `embeddings.npy` — a numpy array, shape `(n_chunks, 384)`, one row per chunk
- `metadata.json` — a parallel list of `{text, article_id, chunk_index}` records, aligned by position with the rows above

This builds all three chunking strategies in one run, so you can compare
them later:

| Strategy         | What it does                                  | Chunk count | Avg length |
|-------------------|-----------------------------------------------|-------------|------------|
| `fixed`           | Fixed-size character windows, no overlap       | 8784        | ~498 chars |
| `fixed_overlap`   | Fixed-size windows with overlapping boundaries | 10974       | ~498 chars |
| `semantic`        | Splits on paragraph breaks (`\n\n`)            | 3506        | ~1245 chars (highly variable) |

See the docstrings in `src/chunker.py` for the tradeoffs behind each one.

### 3. Search

See "Using the Searcher" below for vector search, "Lexical search" for BM25,
and "Hybrid search" for combining both via Reciprocal Rank Fusion.

## Using the Searcher (`src/search.py`)

### From the command line

Run a single custom query:

```
.venv/bin/python src/search.py "what is the federal funds rate"
```

Run with no argument to instead run 10 built-in test queries (3
navigational, 3 factual, 4 vague) against the `fixed_overlap` index — a
quick sanity check that retrieval is working across different query styles:

```
.venv/bin/python src/search.py
```

### From Python

```python
from search import search, ChunkStrategy

results = search("what causes inflation", ChunkStrategy.SEMANTIC, k=5)
for r in results:
    print(r["score"], r["article_id"], r["text"][:80])
```

Must be run with `src/` as the working directory (or `src/` added to your
Python path), since the modules in `src/` import each other by plain name
(`from chunker import ...`) rather than as an installed package.

`search(query, strategy, k=5)` returns the top-`k` chunks as a list of
dicts, sorted by similarity score descending:

```python
{"score": 0.783, "text": "...", "article_id": "federal_reserve", "chunk_index": 70}
```

- `query` — your search text; embedded with the same model that built the index (mixing models here silently produces meaningless scores — see `search()`'s docstring)
- `strategy` — which index to search: `ChunkStrategy.FIXED`, `.FIXED_OVERLAP`, or `.SEMANTIC`
- `k` — how many results to return

Internally, `search()` embeds the query, scores it against every chunk via
`cosine_similarity()` (a plain dot product, since all embeddings are
pre-normalized to unit length — see that function's docstring for the
math), and returns the top-k matches.

## Lexical search (`src/bm25_index.py`)

A second, independent way to search the same corpus: BM25, the classic
keyword/lexical ranking algorithm (no embeddings, no semantic meaning —
just word overlap, term frequency, and document length normalization).
Operates at whole-article granularity rather than chunk granularity — see
`bm25_search()`'s docstring for why that's the right granularity for a
lexical method, unlike the vector pipeline above.

```
.venv/bin/python src/bm25_index.py "Federal Reserve interest rates"   # one query
.venv/bin/python src/bm25_index.py                                    # 5 built-in test queries
```

`build_bm25()` rebuilds the index from scratch on every run (tokenizing
~75 articles takes well under a second — cheap enough not to bother caching to disk,
unlike the embedding step). `bm25_search(query, bm25_model, article_ids, k=10)`
returns `{"article_id": ..., "score": ..., "rank": ...}` dicts.

## Hybrid search (`src/hybrid_search.py`)

Combines BM25 and vector search results using Reciprocal Rank Fusion (RRF)
— merges two rankings by their rank position, not their raw scores, since
BM25 scores and cosine similarity scores live on incompatible scales (see
`reciprocal_rank_fusion()`'s docstring for the full reasoning, including
why `k=60` isn't an arbitrary constant).

```
.venv/bin/python src/hybrid_search.py "what is quantitative easing"   # one query
.venv/bin/python src/hybrid_search.py                                  # 4 built-in test queries
```

The no-argument run prints BM25-alone, vector-alone, and hybrid-fused
top-3 results side by side for each test query, so you can see concretely
where fusion helps (e.g. suppressing a noisy BM25 top result when vector
search's ranking is more reliable) versus where it doesn't add much (e.g.
when both methods already agree).

```python
from hybrid_search import hybrid_search

results = hybrid_search("what is quantitative easing", strategy="semantic", k_final=5)
for r in results:
    print(r["rrf_score"], r["id"])
```

## Query classification (`src/classifier.py`)

Classifies a search query's intent (`navigational` / `factual` /
`exploratory`) via an LLM call, plus extracted entities and a
cleaned-up/expanded rewrite of the query — the "router" stage that would
sit upstream of retrieval in a full pipeline, deciding how to handle a
query before searching for it. No corpus/index needed to run this one.

```
.venv/bin/python src/classifier.py "what is quantitative easing"   # one query
.venv/bin/python src/classifier.py                                  # 9 built-in test queries
```

```python
from classifier import classify_query

result = classify_query("Jerome Powell press conference today")
# {"intent": "navigational", "entities": ["Jerome Powell"],
#  "rewritten_query": "...", "confidence": 0.9}
```

On any failure (bad network, API error, malformed model output), returns
a safe fallback (`{"intent": "factual", "entities": [], "rewritten_query": query, "confidence": 0.0}`)
instead of raising — see `classify_query()`'s docstring for why that
matters on a function that runs on every incoming query.

### Authentication

This code never hardcodes an API key — see the module docstring at the
top of `src/classifier.py` for the full reasoning and the exact
resolution order. Two ways to authenticate, either works with zero code
changes:

1. **A real Anthropic API key** — set the `ANTHROPIC_API_KEY` environment
   variable (from [console.anthropic.com](https://console.anthropic.com)).
2. **No separate API key** — install the `ant` CLI
   (`brew install anthropics/tap/ant` on macOS, then
   `xattr -d com.apple.quarantine "$(brew --prefix)/bin/ant"` to clear the
   macOS quarantine flag on the binary) and run `ant auth login` once. It
   opens a browser, authenticates, and stores a token that
   `anthropic.Anthropic()` picks up automatically from then on — nothing
   to set in the shell or in code. Check it worked with `ant auth status`.

   Worth knowing: this still bills through the Anthropic API (same product
   `ANTHROPIC_API_KEY` accesses) — `ant auth login` only removes the step
   of generating and copy-pasting a key, it doesn't make usage free, and
   it's a different thing from a Claude.ai chat subscription (Pro/Max),
   which doesn't grant API access on its own.

## Project layout

```
explore_embeddings.py   # scratch file: first experiments with embeddings + cosine similarity
requirements.txt
corpus/                 # raw article text, one .txt file per article (from fetch.py)
data/
  fixed/                # prebuilt index: embeddings.npy + metadata.json
  fixed_overlap/
  semantic/
src/
  fetch.py              # downloads the corpus from Wikipedia
  chunker.py             # splits article text into chunks (3 strategies)
  embedder.py            # wraps sentence-transformers: embed(texts) -> np.ndarray
  index.py               # ties fetch->chunk->embed together, saves to data/<strategy>/
  search.py              # loads an index, answers queries by cosine similarity (vector search)
  bm25_index.py           # lexical/keyword search over corpus/ (no embeddings)
  hybrid_search.py        # fuses search.py + bm25_index.py results via Reciprocal Rank Fusion
  classifier.py           # LLM call: classifies a query's intent (navigational/factual/exploratory)
  fusion/                 # fusion algorithms behind a common interface — see src/fusion/README.md
    README.md             # theory, comparison table, per-algorithm descriptions
    fusion_algorithms.py  # FusionAlgorithm classes + name registry (select with --fusion / fusion=)
    selftest.py           # hand-computed checks of every algorithm
evals/                    # measuring search quality — see evals/README.md for theory + how to run
  README.md               # recall@k, precision@k, MRR, nDCG explained; run instructions; baseline results
  queries.json            # hand-labeled ground truth (56 queries incl. 25 "hard" ones, graded relevance)
  metrics.py              # the scoring functions (self-test: python evals/metrics.py)
  run_evals.py            # runs every system over every query and prints comparison tables
```
