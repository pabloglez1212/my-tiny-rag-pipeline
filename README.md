# MyTinyRagPipeline

A miniature **search / RAG retrieval pipeline** over 75 Wikipedia articles, built as a learning project while preparing for a search-and-RAG role. Every stage is a small, heavily-commented module with its **own folder and a README that explains the theory** — start with the one for the stage you want to understand.

```
fetch ──▶ chunk ──▶ embed ──▶ index ──▶ search (vector / BM25) ──▶ fuse ──▶ results
                                              ▲                        ▲
                                  classify query intent ───────────────┘ (router)
                                              evals measure every step
```

## Setup

```
python3.11 -m venv .venv       # if .venv doesn't already exist (3.11 recommended: 3.9 is end-of-life, and numpy 2.0.2 supports up to 3.12)
.venv/bin/pip install -r requirements.txt
```

Every command uses `.venv/bin/python` explicitly so it runs inside the virtual environment where the dependencies are installed (if you've activated the venv, plain `python` works too). **Run everything from the project root.**

## Quick start

```
.venv/bin/python src/ingestion/fetch.py                 # 1. download the corpus into corpus/        (skips what's already there)
.venv/bin/python src/indexing/index.py                  # 2. chunk + embed -> data/<strategy>/       (~40 s)
.venv/bin/python src/search/hybrid_search.py "what is stagflation"            # 3. search: BM25 vs vector vs fused
.venv/bin/python src/search/hybrid_search.py "Volcker" --fusion weighted_rrf --weights 3,1
.venv/bin/python evals/run_evals.py --breakdown         # 4. measure search quality
.venv/bin/python src/clustering/run_clustering.py --algorithms kmeans --show kmeans --plot   # 5. find topic groups
.venv/bin/python src/personalization/run_personalization.py        # 6. compare recommenders on simulated readers
.venv/bin/python src/personalization/personalized_search.py "Volcker" --user macro_watcher_00   # 7. search re-ranked for one reader
```

## Module guide — read the README in each folder

| Folder | What it covers | README teaches |
|---|---|---|
| [`src/ingestion/`](src/ingestion/README.md) | `fetch.py` — downloads the Wikipedia corpus | why this corpus, how ids (slugs) flow through the system |
| [`src/chunking/`](src/chunking/README.md) | `chunker.py` — 3 chunking strategies | why chunk at all, size vs context trade-off, the 512-token limit (10% of `semantic` chunks exceed it) |
| [`src/embedding/`](src/embedding/README.md) | `embedder.py` — text → 384-d vectors | how embeddings are produced, why unit length, how we verify them |
| [`src/indexing/`](src/indexing/README.md) | `index.py` — the build step → `data/` | what an index is, alignment-by-position, when to rebuild, ANN at scale |
| [`src/search/`](src/search/README.md) | `vector_search.py`, `bm25_index.py`, `hybrid_search.py` | cosine search, the BM25 formula, why hybrid, comparison on the evals |
| [`src/fusion/`](src/fusion/README.md) | `fusion_algorithms.py` — 6 ways to merge rankings | RRF vs score normalization, passing weights, comparison table and results |
| [`src/classification/`](src/classification/README.md) | `classifier.py` — LLM query-intent router | the router pattern, silent-fallback trap, authentication |
| [`src/clustering/`](src/clustering/README.md) | k-means / agglomerative / GMM / HDBSCAN, metrics, cluster maps | what clustering is (from zero), choosing K, silhouette/ARI/NMI, reading t-SNE maps honestly, results on our corpus |
| [`src/personalization/`](src/personalization/README.md) | recommenders (content, item/user-kNN, SVD, hybrid), personalized search, simulated readers | recommender-systems concepts from zero, cold start, the relevance-vs-personalization trade-off, why simulated results need care |
| [`evals/`](evals/README.md) | `run_evals.py`, `metrics.py`, `queries.json` | recall@k, precision@k, MRR, nDCG; the labeled query set; how to read results honestly |

**Suggested reading order:** ingestion → chunking → embedding → indexing → search → evals → fusion → classification → clustering → personalization.

## Corpus at a glance

75 articles (`corpus/`) in ~10 deliberately overlapping themes — monetary policy, markets, AI/information retrieval, climate and energy, US law and politics, geopolitics, health/science, media, sports. Built at 25 articles and expanded to 75 so clustering and evals have enough fuzzy topic borders to be informative.

| Chunking strategy | Chunks | Avg length |
|---|---|---|
| `fixed` | 8,784 | ~498 chars |
| `fixed_overlap` | 10,974 | ~498 chars |
| `semantic` | 3,506 | ~1,245 chars (highly variable) |

## Using the modules from Python

Code is organised as folders under `src/` that import each other as packages (`from search.hybrid_search import hybrid_search`). Scripts you run directly add `src/` to Python's module path themselves; for your own scripts or one-liners set `PYTHONPATH=src`:

```
PYTHONPATH=src .venv/bin/python -c "
from search.hybrid_search import hybrid_search
for r in hybrid_search('what is quantitative easing', fusion='zscore', k_final=3):
    print(round(r['fused_score'], 3), r['id'])"
```

(`PYTHONPATH` is to Python what a probing path is to .NET assembly loading: extra places to look for modules.)

## Project layout

```
README.md  CLAUDE.md  requirements.txt
corpus/                       # raw article text, one .txt per article (from fetch.py)
data/                         # built indexes: data/<strategy>/{embeddings.npy, metadata.json}   (gitignored)
src/
  ingestion/      fetch.py                                          + README.md
  chunking/       chunker.py                                        + README.md
  embedding/      embedder.py, explore_embeddings.py                + README.md
  indexing/       index.py                                          + README.md
  search/         vector_search.py, bm25_index.py, hybrid_search.py + README.md
  fusion/         fusion_algorithms.py, selftest.py                 + README.md
  classification/ classifier.py                                     + README.md
  clustering/     clustering_algorithms.py, clustering_metrics.py, cluster_labels.py,
                  dimensionality.py, visualize.py, run_clustering.py, data.py,
                  selftest.py, themes.json                         + README.md
  personalization/ simulation.py, recommenders.py, personalized_search.py,
                  run_personalization.py, selftest.py                + README.md
evals/            run_evals.py, metrics.py, queries.json            + README.md
```

## Self-tests

Hand-computed checks (expected values worked out in comments so you can redo the arithmetic):

```
.venv/bin/python evals/metrics.py            # recall/precision/MRR/nDCG
.venv/bin/python src/fusion/selftest.py      # all fusion algorithms
.venv/bin/python src/clustering/selftest.py  # clustering algorithms and metrics
.venv/bin/python src/personalization/selftest.py  # recommenders, re-ranking, simulation
```

## Status and roadmap

Done: ingestion, three chunkers, embeddings, vector + BM25 + hybrid search, six fusion algorithms, an LLM intent classifier, a 56-query graded eval suite, clustering (5 algorithms, quality metrics, cluster maps), and personalization (7 recommenders, personalized search, simulated readers).
Not yet measured: `intent_weighted` fusion (needs Anthropic credentials — see `src/classification/README.md`).
Next: diversity-aware re-ranking (use clusters to avoid showing ten near-duplicates), exploration, and a feedback-loop simulation (see `src/personalization/README.md` section 11). `src/clustering/themes.json` is a draft awaiting your review.
