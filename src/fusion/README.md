# Fusion — merging several rankings into one

We have two retrievers that see the corpus differently:

- **BM25** (lexical): matches the *words*. Great at rare terms and names ("PageRank", "Volcker"), blind to paraphrase.
- **Vector search** (semantic): matches the *meaning*. Great at vocabulary mismatch ("people without work" → *Unemployment*), blurry on rare tokens.

The evals (`evals/README.md`) show they fail on **different queries**. **Fusion** is the step that takes both ranked lists and produces one list better than either. Everything here answers one question: *how do you combine two lists whose scores aren't comparable?*

## Files

| File | Role |
|---|---|
| `fusion_algorithms.py` | One class per algorithm behind a common interface (`FusionAlgorithm`), plus a name → class registry |
| `selftest.py` | Hand-computed checks of every algorithm (`.venv/bin/python src/fusion/selftest.py`) |
| `README.md` | This document |

## Choosing an algorithm: the optional `--fusion` / `fusion=` parameter

```
.venv/bin/python src/hybrid_search.py "what is stagflation"                      # default: rrf
.venv/bin/python src/hybrid_search.py "what is stagflation" --fusion zscore
.venv/bin/python src/hybrid_search.py --fusion minmax                            # built-in test queries, minmax fusion
.venv/bin/python src/hybrid_search.py --help
```

```python
from hybrid_search import hybrid_search
hybrid_search("what is stagflation")                          # rrf (default — old behavior unchanged)
hybrid_search("what is stagflation", fusion="weighted_rrf")   # pick by name
hybrid_search("what is stagflation", fusion="weighted_rrf",
              fusion_params={"weights": (2.0, 1.0)})           # optional algorithm parameters (BM25 counts double)
```

Valid names: `rrf`, `weighted_rrf`, `minmax`, `zscore`, `combmnz`, `intent_weighted`. A typo raises a `ValueError` (or an argparse error on the CLI) that lists them. Results always carry a `fused_score` key, whatever the algorithm — compare **order**, not values (an RRF score is ~0.03, a z-score sum can be 4).

Comparing them with numbers:

```
.venv/bin/python evals/run_evals.py --breakdown
.venv/bin/python evals/run_evals.py --systems bm25,vector,hybrid_rrf,hybrid_zscore --breakdown
```

Each algorithm shows up as a system named `hybrid_<name>` (plus two unequal-weight `weighted_rrf` variants). A new algorithm added to the registry appears in the table automatically.

## The core problem: incomparable scores

For one query, a BM25 list might look like `[11.2, 8.5, 7.6, ...]` (unbounded, shifts query to query — a query with a rare word spikes far higher than one made of common words) while vector search gives cosine similarities `[0.80, 0.75, 0.73, ...]` (bounded, bunched together in a narrow band). Adding or averaging those raw numbers is meaningless: BM25 would drown the vectors purely because its scale is bigger. There are two families of fix:

1. **Throw the scores away, use only the rank** (position 1, 2, 3 is comparable across any system). → RRF and its weighted cousin.
2. **Keep the scores but rescale them** onto a common scale first, then add. → min-max, z-score, CombMNZ. Keeps *how much better* #1 is than #2, at the price of being sensitive to the score distribution.

A third idea sits on top of both: **adapt to the query** (intent-weighted) — because even a perfect combination rule uses the same trust levels for every query, and we saw BM25 and vector win on different query types.

## Comparison table

| Algorithm (`name`) | Uses | Normalization | Tunable | Rewards agreement? | Strength | Weakness | Extra cost |
|---|---|---|---|---|---|---|---|
| **RRF** (`rrf`) | ranks only | none needed | `k` (60) | yes, implicitly (sums contributions) | Robust, no tuning, immune to score scale | Ignores score *gaps*: #1 by a mile = #1 by a hair | none |
| **Weighted RRF** (`weighted_rrf`) | ranks only | none needed | `weights`, `k` | yes | RRF plus a trust prior per retriever | Weights are global — same for every query; must be tuned (risk of overfitting the eval) | none |
| **Min-max** (`minmax`) | raw scores | rescale to [0,1] per list | `weights` | yes (sum) | Preserves score gaps; a runaway winner stays a winner | One outlier squashes the rest toward 0; unstable on tiny lists | none |
| **Z-score** (`zscore`) | raw scores | standardize (mean 0, std 1) | `weights` | yes (sum) | More outlier-robust than min-max; "how surprisingly good for this query" | Unbounded/negative values; needs a policy for docs absent from a list; poorly behaved on short lists | none |
| **CombMNZ** (`combmnz`) | raw scores | min-max, then × (number of lists containing the doc) | none | **strongly, explicitly** | Big bonus for docs *both* retrievers found | Can overpower a single retriever's confident #1; inherits min-max fragility | none |
| **Intent-weighted** (`intent_weighted`) | ranks + query intent | none needed | `INTENT_WEIGHTS` table | yes | Only one that adapts *per query* | Needs an LLM classification call per query; only as good as the classifier and the weight table | **1 LLM call/query** (latency + cents) |

## The algorithms in detail

### RRF — Reciprocal Rank Fusion (`rrf`)
`score(id) = Σ over lists 1 / (k + rank)`, with k = 60. A document gains points from every list it appears in, and more for a high rank. Because it never reads a score, the BM25-vs-cosine scale problem disappears. `k` dampens the top: small k makes #1 dominate; huge k flattens everything (the detailed argument is in `reciprocal_rank_fusion()`'s docstring in `src/hybrid_search.py`). This is the **baseline** every other algorithm has to beat.

### Weighted RRF (`weighted_rrf`)
`score(id) = Σ weights[i] / (k + rank_i)`. Same as RRF, but BM25 and vector can be trusted unequally (`weights=(2, 1)` = "BM25 counts double"). The cheapest possible upgrade, and the direct response to the eval finding that BM25 wins `rare_term`/`needle` queries while vector wins `vocab_mismatch`. The catch: *one* global weight pair has to serve all query types — raising BM25's weight helps `rare_term` and hurts `vocab_mismatch`. That tension is the motivation for the intent-weighted variant.

### Min-max fusion (`minmax`)
Rescale each list's scores to [0, 1] with `(s − min)/(max − min)`, then take a weighted sum. Unlike RRF this keeps *magnitudes*: if BM25's #1 is far above its #2, that confidence survives. The danger is that `min` and `max` are the two most extreme values in the list, so one freak score compresses every other result toward 0. Docs missing from a list get 0 from it.

### Z-score fusion (`zscore`)
Same idea, but standardize with `(s − mean)/std` so the whole distribution matters, not just its two ends. Reads as "how many standard deviations above this retriever's typical result?". Output is unbounded and can be negative, so *what to assign a document a retriever never returned* is a genuine design decision (documented in the class docstring).

### CombMNZ (`combmnz`)
`score = (sum of min-max scores) × (number of lists containing the doc)`. It makes "both systems agree" a first-class signal: a doc found by both has its sum doubled. Name decoded: *M*ultiply by the *N*umber of non-*Z*ero scores. Classic result from the TREC-era fusion literature (Fox & Shaw, 1994).

### Intent-weighted fusion (`intent_weighted`)
Ask the LLM classifier (`src/classifier.py`) for the query's intent, look up weights in `INTENT_WEIGHTS` (navigational → lean lexical, exploratory → lean semantic, factual → equal), then run weighted RRF. This is the "router" idea made concrete: classify first, then decide *how* to retrieve. Costs one Haiku call per query, so judge it on *gain per cost*, not gain alone — if plain `weighted_rrf` gets most of the improvement for free, the LLM call may not pay for itself.

## Results

Metric: nDCG@5, 56-query suite (`evals/run_evals.py --breakdown`), `semantic` strategy. Best fusion value per column in **bold**.

| System | overall | `vocab_mismatch` | `rare_term` | `needle` | `multi_topic` | exploratory |
|---|---|---|---|---|---|---|
| bm25 | 0.839 | 0.786 | 0.940 | 0.954 | 0.633 | 0.519 |
| vector | 0.846 | 0.992 | 0.666 | 0.846 | 0.838 | 0.731 |
| hybrid_rrf | 0.869 | 0.976 | 0.796 | 0.904 | **0.829** | 0.654 |
| hybrid_weighted_rrf_bm25x2 (2,1) | 0.868 | 0.976 | 0.796 | 0.904 | 0.796 | 0.628 |
| hybrid_weighted_rrf_vecx2 (1,2) | 0.861 | 0.987 | 0.725 | 0.899 | 0.820 | **0.706** |
| hybrid_minmax | **0.885** | 0.983 | **0.898** | 0.926 | 0.816 | 0.691 |
| hybrid_zscore | 0.879 | 0.983 | **0.898** | **0.966** | 0.803 | 0.639 |
| hybrid_combmnz | 0.882 | **0.992** | 0.838 | 0.926 | 0.816 | 0.705 |
| hybrid_intent_weighted | not run (needs Anthropic credentials) | | | | | |

Notes on the rows: `weighted_rrf` with its default weights (1,1) *is* plain RRF, so the runner evaluates it with two fixed unequal-weight variants instead. Their weights were picked **before** looking at results (lean lexical / lean semantic), not tuned on the eval. `intent_weighted` needs a working LLM classifier; without credentials `classify_query()` silently returns its fallback, so the runner skips it rather than report a row that would secretly equal RRF.

### What the numbers suggest (and how far to trust them)

1. **Score-aware fusion beat rank-only fusion on `rare_term`** (0.90 vs 0.80), which was the gap plain RRF left open. The likely reason: for a rare term, BM25's #1 is *far* ahead of its #2 (a huge score gap), and RRF throws that gap away — "1st by a mile" and "1st by a hair" both score 1/61. min-max/z-score keep it, so a confident BM25 hit stays on top. The `rare_term` row of `weighted_rrf_bm25x2` supports this reading: doubling BM25's *weight* didn't change the ranking at all (0.796), because with ranks the weight can't express "BM25 is very sure".
2. **Nothing beat both parents everywhere.** Each fusion method sits near the better single retriever on most tags, but on `multi_topic` vector alone (0.838) still edges every fusion, and on `needle` only z-score (0.966) edges BM25 (0.954). Fusion mostly buys *robustness* — no catastrophic column — rather than a win on every query type.
3. **Weights trade columns against each other, as predicted.** (1,2) helps exploratory (0.654 → 0.706) and hurts `rare_term` (0.796 → 0.725); (2,1) does the reverse on exploratory (→ 0.628). A single global weight pair can't serve both query types — the case `intent_weighted` is built for, once credentials are available.
4. **Overall gaps are small.** 0.885 vs 0.869 overall is ~0.016 nDCG on 56 queries; per-tag gaps rest on 6-7 queries, where one query flipping moves a mean by ~0.15. Treat findings 1 and 3 as hypotheses worth confirming (more queries, `--verbose` on the queries that changed), not as established results. And note we have not held out any queries: if you now tune weights/`k` on these 56, the numbers will improve without the search actually getting better.

## Self-test

```
.venv/bin/python src/fusion/selftest.py
```

Checks every algorithm against the hand-computed "Worked example" numbers in its docstring (plus edge cases: single-result lists, all-tied scores, empty lists, mismatched weights, unknown names).

## Further study

- **RRF**: Cormack, Clarke & Büttcher (2009), "Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods".
- **Score-normalization fusion (CombSUM, CombMNZ)**: Fox & Shaw (1994), "Combination of multiple searches"; Lee (1997), "Analyses of multiple evidence combination"; and Montague & Aslam (2001), "Relevance score normalization for metasearch" (compares normalization schemes, including z-score).
- **Borda count / Condorcet fusion**: voting-theory approaches to rank aggregation — the family RRF was benchmarked against.
- **Convex combination vs. RRF** in modern hybrid search: Bruch, Gai & Ingber (2023), "An Analysis of Fusion Functions for Hybrid Retrieval" — argues a tuned weighted score sum can beat RRF and discusses sensitivity to normalization.
- **Learning to rank (LTR)**: instead of hand-built rules, *learn* the combination from labeled data (LambdaMART, and cross-encoder re-rankers). The natural next step once fusion by rule hits its ceiling.
- **Production systems**: Elasticsearch, OpenSearch, Weaviate and Vespa all ship hybrid search with RRF and/or normalized-score fusion — worth reading their docs to see which defaults they chose and why.
