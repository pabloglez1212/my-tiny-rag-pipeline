# Evals — measuring search quality

> "If you can't measure it, you can't improve it" — and in search, your
> *intuition* about whether a change helped is wrong surprisingly often.
> A change that fixes the query you're staring at routinely breaks three
> you aren't. Evals are the regression-test suite for relevance.

C# analogy: `queries.json` is your test fixtures, `metrics.py` is your
assertion library, `run_evals.py` is the test runner. The difference is
that results are *numbers on a scale*, not pass/fail — you compare runs
against each other, never against a magic "correct" value.

## Files

| File | Role |
|---|---|
| `queries.json` | The **ground truth**: labeled queries and which articles are relevant to each |
| `metrics.py` | Pure scoring functions: hit@k, precision@k, recall@k, reciprocal rank, nDCG@k. Self-test: `.venv/bin/python evals/metrics.py` |
| `run_evals.py` | Runs every query through every system, prints comparison tables |

## How to run

Prerequisites (once): `.venv/bin/python src/ingestion/fetch.py` then `.venv/bin/python src/indexing/index.py`.
Always run from the project root.

```
.venv/bin/python evals/run_evals.py                        # all systems, k=5
.venv/bin/python evals/run_evals.py --k 10                 # score the top 10
.venv/bin/python evals/run_evals.py --systems bm25,hybrid_rrf
.venv/bin/python evals/run_evals.py --breakdown            # split by intent and tag
.venv/bin/python evals/run_evals.py --verbose              # see each query's top results (* = relevant)
.venv/bin/python evals/run_evals.py --strategy fixed_overlap
```

### Parameters

| Flag | Default | Meaning |
|---|---|---|
| `--k` | `5` | Cutoff for hit/P/R/nDCG: "only judge the top k results". 5 mimics "what's visible on a results page"; for RAG, use however many chunks you actually pass to the LLM |
| `--systems` | all | Which retrieval systems to compare: `bm25`, `vector`, and one `hybrid_<name>` per fusion algorithm in `src/fusion/` (`hybrid_rrf`, `hybrid_weighted_rrf`, `hybrid_minmax`, ...). Unimplemented algorithms are skipped with a notice |
| `--strategy` | `semantic` | Which chunking strategy's vector index to use (`fixed`, `fixed_overlap`, `semantic`). Affects `vector` and `hybrid_rrf`, not `bm25` |
| `--queries` | `evals/queries.json` | Use a different labeled query file |
| `--breakdown` | off | Extra tables by query intent and tag |
| `--verbose` | off | Per-query rankings and scores — how you *debug* a bad number |

## The ground truth (`queries.json`)

```json
{"query": "what is stagflation", "intent": "factual", "tags": [],
 "relevance": {"stagflation": 2, "inflation": 1, "unemployment": 1, "recession": 1}}
```

- **`relevance`** maps `article_id → grade`: **2** = the best answer, **1** = useful/related, absent = **0** = not relevant. Graded (not just yes/no) so nDCG can tell "best answer first" from "okay answer first".
- **`intent`** matches the classifier's categories (`navigational` / `factual` / `exploratory`), so later we can ask "does this method help *exploratory* queries?" and feed the router.
- **`tags`**: `semantic` = paraphrase queries with little word overlap with the answer ("digital money not controlled by banks" → Bitcoin); `lexical` = acronyms/jargon ("FOMC"); `hard` marks the 25 harder queries, each also carrying one failure-mode tag: `vocab_mismatch`, `multi_topic`, `needle`, `rare_term` (see the results section).
- Labels are at the **article** level, not chunk level. BM25 here only knows whole articles, so article-level is the only unit all systems can be compared on. Vector results get collapsed to each article's best chunk (see `system_vector` in `run_evals.py`). The cost: we can't tell whether the *right passage* was found, only the right article — chunk-level labels are future work.
- `run_evals.py` validates the file on load (every relevant id must exist in `corpus/`), so a typo fails loudly instead of silently deflating a score.

Where the labels came from: written by hand from reading the topic. Human labeling is the standard way to build a "golden set" — and it's *subjective*. When you disagree with a label, that's valuable: either fix the label or you've found an ambiguous query.

## The metrics, with the theory

Throughout: a **ranking** is the ordered list a system returns; **relevant** means grade ≥ 1 (except nDCG, which uses the grade).

Worked example used below — query's truth is `{a: 2, b: 1, c: 1}` (3 relevant docs), and the system returned `[x, a, y, b, z]`:

| rank | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| doc | x | **a** | y | **b** | z |

### hit@k (a.k.a. success@k)
*Did at least one relevant result make the top k?* 1 or 0 per query. Example: hit@1 = 0, hit@2 = 1.
Use it as a floor: if hit@5 is low, the system is failing outright on some queries. Ignores everything about *how good* the hit was.

### Precision@k
*Of the k results shown, how many were relevant?* `relevant in top k ÷ k`. Example: P@5 = 2/5 = 0.4.
Measures **noise** — what the user (or the LLM's context window) wades through. Caveat: if a query has only 2 relevant docs, P@5 can't exceed 0.4 even for a perfect system, so P@5 here is for *comparing systems*, not for judging them against 1.0.

### Recall@k
*Of all the relevant docs, how many did we find in the top k?* `relevant in top k ÷ total relevant`. Example: R@5 = 2/3 ≈ 0.67.
Measures **coverage**, and it's the metric that matters most for **RAG**: the generator can only use what the retriever hands it. A relevant passage missing from the top k is gone — no prompt engineering recovers it. (Precision and recall trade off: returning more results raises recall and usually lowers precision.)

### MRR — Mean Reciprocal Rank
Per query: `1 ÷ rank of the first relevant result` (0 if none). Average over queries. Example: first relevant is at rank 2 → RR = 0.5.
Measures **"how fast do I find *an* answer"** — the right metric for navigational/lookup queries where the user wants one thing. Blind to everything after the first hit, and rank 1→2 costs 0.5 while rank 9→10 costs ~0.01 (the steep drop is intentional: the top slot is where the value is).

### nDCG@k — Normalized Discounted Cumulative Gain
The only metric using **graded** relevance *and* **position**:

1. **Gain**: each result is worth its grade (2, 1, or 0).
2. **Discount**: divide by `log2(rank + 1)` — rank 1 counts fully, rank 2 ×0.63, rank 5 ×0.39, rank 10 ×0.30. Late hits are worth less, not worthless.
3. **DCG** = sum of discounted gains.
4. **Normalize**: divide by the DCG of the *ideal* ordering (best grades first) so scores are in [0, 1] and queries with many relevant docs don't dominate the average.

Example: DCG = 2/log2(3) + 1/log2(5) ≈ 1.262 + 0.431 = 1.693; ideal = 2/1 + 1/log2(3) + 1/log2(4) ≈ 2 + 0.631 + 0.5 = 3.131; nDCG@5 ≈ **0.54**.
It's the default headline metric in search ranking because it rewards *both* "best answer first" and "found several good ones".

### Which metric answers which question?

| Question | Metric |
|---|---|
| Does it ever fail completely? | hit@k |
| Is the context I give the LLM noisy? | precision@k |
| Did the LLM get everything it needed? | recall@k |
| Is the first good answer near the top? (lookup queries) | MRR |
| Is the whole ordering good, best-first? | nDCG@k |

### Macro-averaging
Every metric is computed per query, then averaged with **each query weighted equally**. So a rare/hard query matters as much as a common one. Real systems often *also* weight by query traffic ("head" queries matter more) — a refinement for later.

## Baseline results (56 queries, `semantic` strategy, k=5, 75 articles)

| system | hit@5 | P@5 | R@5 | nDCG@5 | MRR |
|---|---|---|---|---|---|
| bm25 | 0.982 | 0.382 | 0.827 | 0.839 | 0.924 |
| vector | 0.982 | 0.400 | 0.838 | 0.846 | 0.926 |
| hybrid_rrf | 1.000 | 0.411 | 0.863 | 0.869 | 0.951 |

The OVERALL row hides the interesting part. The suite has a 31-query "base" set plus 25 queries tagged `hard`, each designed to trigger a specific failure mode (nDCG@5 per tag; run with `--breakdown`):

| tag (queries) | what it stresses | bm25 | vector | hybrid_rrf |
|---|---|---|---|---|
| `vocab_mismatch` (6) | query shares no words with the answer: "people without work" → *Unemployment* | 0.79 | **0.99** | 0.98 |
| `rare_term` (6) | exact jargon/names: "PageRank", "RLHF", "Volcker" | **0.94** | 0.67 | 0.80 |
| `needle` (7) | a specific fact buried in a long article: "who founded Netflix" | **0.95** | 0.85 | 0.90 |
| `multi_topic` (6) | needs several articles at once: "how did the Fed respond to the 2008 crisis" | 0.63 | **0.84** | 0.83 |
| `exploratory` intent (6) | vague browsing queries | 0.52 | **0.73** | 0.65 |

What this tells you (and is the whole motivation for fusion):

- **BM25 and vector search fail on *different* queries.** BM25 can't bridge a vocabulary gap; embeddings blur rare tokens (an embedding of "RLHF" is just a smear of "AI-ish" meaning, while BM25 matches the literal string and rewards its rarity via IDF).
- **Plain RRF doesn't fully recover the better system's score on its weak subsets.** On `rare_term`, hybrid (0.80) is between its two inputs, below BM25 (0.94); on `needle` it's also below BM25. RRF treats both lists as equally trustworthy for every query. A fusion method that *knows* which list to trust (weights, score-aware fusion, intent-aware routing) has real headroom to win here — that's what the `src/fusion/` work will be measured on.

### How to read these honestly (important!)

- **Small sample.** With 56 queries (and only 6-7 per tag), one query flipping moves a tag's mean by ~0.15. Read the *pattern* across tags rather than any single gap — e.g. 0.869 vs 0.846 overall is not a result, but "BM25 beats vector on rare terms and loses on vocabulary mismatch" is a pattern that shows up in the theory, in the per-tag numbers, and in `--verbose` output. Real evals use hundreds+ of queries and significance tests (paired bootstrap / t-test).
- **The `lexical` and `semantic` tags from the base set are still easy** — all systems are near the ceiling there. They're kept as sanity checks.
- **Labels are mine, by hand.** Treat them as a reasonable first draft; the "needle" and "rare_term" facts were verified to exist in the corpus with `grep` before labeling.
- **Article-level, not passage-level** (see above). This is why `needle` queries are only a *proxy* for "found the right passage".
- **Don't tune on the test set.** If you tweak a fusion parameter until these 56 numbers go up, you've fitted the eval, not improved the search. Later, hold some queries out (a "dev" vs "test" split).

## Further study

- **Original definitions**: Manning, Raghavan & Schütze, *Introduction to Information Retrieval*, chapter 8 "Evaluation in information retrieval" (free online) — covers precision/recall/MAP/nDCG rigorously.
- **nDCG's origin**: Järvelin & Käkelä (2002), "Cumulated gain-based evaluation of IR techniques". Also look up the `2^grade − 1` gain variant (used by Burges et al. in LambdaRank/RankNet) that rewards top grades more steeply than our linear gain.
- **MAP** (Mean Average Precision) — another binary-relevance metric that, like nDCG, rewards putting relevant docs early; we skipped it to keep the set small.
- **Standard benchmarks**: **BEIR** and **MTEB** (the zero-shot retrieval benchmarks used to compare embedding models) and **TREC** (the long-running evaluation campaign this whole field's methodology comes from). Their headline metric is nDCG@10.
- **Statistical significance** in IR: paired bootstrap / randomization tests; Smucker, Allan & Carterette (2007).
- **LLM-as-judge** relevance labeling — using a model to label thousands of query-document pairs instead of by hand; fast but has its own biases.
- **Click-based / online evals**: A/B tests and interleaving — how production teams validate what offline numbers like these suggest.
