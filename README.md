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
python3 -m venv .venv          # if .venv doesn't already exist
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

Downloads ~25 Wikipedia articles (Federal Reserve, inflation, AI, climate
change, Supreme Court, etc. — see `ARTICLE_TITLES` in `src/fetch.py`) as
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
| `fixed`           | Fixed-size character windows, no overlap       | 2822        | ~497 chars |
| `fixed_overlap`   | Fixed-size windows with overlapping boundaries | 3521        | ~498 chars |
| `semantic`        | Splits on paragraph breaks (`\n\n`)            | 1178        | ~1189 chars (highly variable) |

See the docstrings in `src/chunker.py` for the tradeoffs behind each one.

### 3. Search

See below.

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
  search.py              # loads an index, answers queries by cosine similarity
```
