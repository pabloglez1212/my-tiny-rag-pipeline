# Ingestion — getting the corpus

**Code:** `fetch.py` · **Output:** `corpus/<slug>.txt`, one plain-text file per article

## What it does

Downloads a fixed list of Wikipedia articles (`ARTICLE_TITLES` in `fetch.py`) and saves each one's plain text to `corpus/`. Everything downstream — chunking, embedding, BM25, evals — reads those files, so this is the only stage that touches the network.

```
.venv/bin/python src/ingestion/fetch.py
```

Safe to re-run: articles already on disk are skipped (like a build system skipping up-to-date targets), so adding a title to the list and re-running downloads only the new one.

## Why Wikipedia, and why this particular list

A search system can only be judged against a corpus you understand. Wikipedia is free, large enough to have realistic vocabulary, and each article has a clear topic — which makes it possible to *label* relevance by hand (see `evals/`).

The 75 titles are grouped on purpose into ~10 themes (monetary policy, markets, AI/IR, climate/energy, US law & politics, geopolitics, health/science, media, sports...) that **overlap at the edges** ("Nvidia" sits between AI and markets; "Misinformation" between media and AI). That fuzziness is what makes later experiments informative:

- **Retrieval/eval:** several plausible-but-wrong answers per query (e.g. *Inflation*, *Stagflation*, *Consumer price index* for "rising prices").
- **Clustering:** with only the original 25 articles each article would just become its own cluster; 75 across overlapping themes forces clusters to be discovered from meaning.

## How it works

1. `wikipediaapi` fetches `page.text` — the article body as plain text, with no wiki markup or HTML (tables and infoboxes are dropped).
2. `slugify("Bond (finance)")` → `bond_finance` gives a filesystem-safe name. **The slug is the article's identity everywhere else**: it is the `article_id` in chunk metadata, the id BM25 returns, and the key in the eval labels (`evals/queries.json`).
3. Titles must match Wikipedia's exact page names (the API looks up a title, it doesn't search). A bad title prints `MISSING` and is skipped.

## Things to know

- **Not reproducible over time.** Articles are fetched live and Wikipedia is edited constantly, so re-fetching next year yields different text (and could shift eval numbers). A production corpus would be versioned/snapshotted; here the `corpus/` files are committed to git, which pins them.
- **Licence.** Wikipedia text is CC BY-SA; fine for a learning project, but check attribution rules before reusing it elsewhere.
- **Plain text only** — no headings or section structure survive, which limits structure-aware chunking (see `src/chunking/README.md`).
- Paths use `Path(__file__).resolve().parents[2]` (file → `ingestion/` → `src/` → project root), so the script works from any working directory.

## Adding articles

Add titles to `ARTICLE_TITLES`, run `fetch.py`, then **rebuild the index** (`src/indexing/`) or the new articles won't be searchable by vector search. BM25 rebuilds from `corpus/` on every run, so it sees them immediately. If you add articles, new eval queries should probably follow.

## Further study

- [`wikipedia-api`](https://pypi.org/project/Wikipedia-API/) docs; Wikipedia dumps (full snapshots, the usual route for large corpora).
- Standard IR test collections (TREC, MS MARCO, BEIR) — corpora that come *with* relevance labels, which is how research systems are benchmarked.
