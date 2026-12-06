"""
Runs every labeled query in evals/queries.json through each retrieval
system, scores the rankings with the metrics in metrics.py, and prints a
comparison table. Think of it as a test suite for SEARCH QUALITY: instead
of pass/fail, you get numbers you can compare before/after every change.

How to run (from the project root; needs the corpus AND a built index —
run src/fetch.py and src/index.py first):

    .venv/bin/python evals/run_evals.py                       # all systems, k=5
    .venv/bin/python evals/run_evals.py --k 10                # score the top 10
    .venv/bin/python evals/run_evals.py --systems bm25,hybrid # pick systems
    .venv/bin/python evals/run_evals.py --breakdown           # split by intent/tag
    .venv/bin/python evals/run_evals.py --verbose             # per-query detail
    .venv/bin/python evals/run_evals.py --strategy fixed_overlap

See evals/README.md for what every metric means and how to read the output.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

# The modules in src/ import each other by plain name (`from chunker import ...`)
# rather than as a package, so to import them from evals/ we add src/ to
# Python's module search path (sys.path — conceptually like adding a probing
# path for assemblies in .NET). insert(0, ...) puts it first so it wins any
# name clash. This must happen BEFORE the imports below.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bm25_index import bm25_search, build_bm25  # noqa: E402  (noqa = "linter: yes, I know imports aren't at the top")
from chunker import ChunkStrategy  # noqa: E402
from hybrid_search import hybrid_search  # noqa: E402
from search import search  # noqa: E402

import metrics  # noqa: E402  (our evals/metrics.py)

QUERIES_PATH = Path(__file__).resolve().parent / "queries.json"

# How deep every system retrieves. MRR and nDCG look at the whole list, so
# we always fetch at least 10 even if you only ask to score the top 5.
MIN_DEPTH = 10


# ---------------------------------------------------------------------------
# The "systems under test".
#
# Each system is a function  (query, strategy, depth) -> list of article_ids,
# best first. That's the ONLY contract the metrics need, so adding a new
# retrieval method (e.g. the fusion variants we'll build next) means writing
# one small function and adding it to SYSTEMS below — the scoring code never
# changes. (In C# terms: an interface `Func<string, ChunkStrategy, int, List<string>>`
# and a Dictionary of implementations.)
# ---------------------------------------------------------------------------

_bm25_cache = {}  # tiny manual cache: build the BM25 index once per process, not once per query


def _get_bm25():
    if "index" not in _bm25_cache:
        # build_bm25 takes a path string; we pass an absolute one so this
        # script works no matter which directory you launch it from.
        _bm25_cache["index"] = build_bm25(str(PROJECT_ROOT / "corpus"))
    return _bm25_cache["index"]


def system_bm25(query: str, strategy: str, depth: int) -> list:
    """Lexical only: BM25 over whole articles (already article-level)."""
    model, article_ids = _get_bm25()
    results = bm25_search(query, model, article_ids, k=depth)
    return [r["article_id"] for r in results]


def system_vector(query: str, strategy: str, depth: int) -> list:
    """
    Semantic only: cosine search over chunks, collapsed to articles.

    Our ground truth is per-ARTICLE but vector search returns CHUNKS, and
    several top chunks often come from the same article. We keep each
    article at the position of its best chunk and drop later duplicates —
    otherwise one article could fill the whole top 5 and nothing else
    could be scored. We over-fetch chunks (depth * 10) because after
    de-duplication we need `depth` DISTINCT articles left over.
    """
    chunk_results = search(query, ChunkStrategy(strategy), k=depth * 10)
    seen = set()
    article_ids = []
    for r in chunk_results:
        if r["article_id"] not in seen:
            seen.add(r["article_id"])
            article_ids.append(r["article_id"])
    return article_ids[:depth]


def system_hybrid_rrf(query: str, strategy: str, depth: int) -> list:
    """BM25 + vector fused with Reciprocal Rank Fusion (hybrid_search.py)."""
    results = hybrid_search(query, strategy=strategy, k_retrieve=20, k_final=depth)
    return [r["id"] for r in results]


# name used on the command line -> function. Order here = row order in the output.
SYSTEMS = {
    "bm25": system_bm25,
    "vector": system_vector,
    "hybrid_rrf": system_hybrid_rrf,
}


# ---------------------------------------------------------------------------
# Loading + scoring
# ---------------------------------------------------------------------------


def load_queries(path: Path) -> list:
    """
    Load queries.json and sanity-check it. Failing loudly here beats
    silently scoring against a typo'd article id (which would just look
    like "the system never finds it" — a very confusing bug to chase).
    """
    with open(path, encoding="utf-8") as f:
        queries = json.load(f)

    known_ids = {p.stem for p in (PROJECT_ROOT / "corpus").glob("*.txt")}  # p.stem = filename without extension
    for q in queries:
        if not any(grade >= 1 for grade in q["relevance"].values()):
            raise ValueError(f"query {q['query']!r} has no relevant documents")
        unknown = set(q["relevance"]) - known_ids
        if unknown:
            raise ValueError(f"query {q['query']!r} references unknown article ids: {sorted(unknown)}")
    return queries


def score_query(ranked_ids: list, relevance: dict, k: int) -> dict:
    """All metrics for ONE query's ranking, as {metric_name: value}."""
    return {
        f"hit@{k}": metrics.hit_at_k(ranked_ids, relevance, k),
        f"P@{k}": metrics.precision_at_k(ranked_ids, relevance, k),
        f"R@{k}": metrics.recall_at_k(ranked_ids, relevance, k),
        f"nDCG@{k}": metrics.ndcg_at_k(ranked_ids, relevance, k),
        "RR": metrics.reciprocal_rank(ranked_ids, relevance),  # averaged later -> MRR
    }


def mean_scores(per_query_scores: list) -> dict:
    """
    Average each metric over a list of per-query score dicts ("macro
    average": every query counts equally, however many relevant docs it
    has). The mean of "RR" is what the literature calls MRR, so we rename it.
    """
    if not per_query_scores:
        return {}
    means = {}
    for name in per_query_scores[0]:
        means[name] = sum(s[name] for s in per_query_scores) / len(per_query_scores)
    means["MRR"] = means.pop("RR")
    return means


def print_table(title: str, rows: dict) -> None:
    """Print {system_name: {metric: value}} as an aligned text table."""
    print(title)
    if not rows:
        print("  (no queries)\n")
        return
    metric_names = list(next(iter(rows.values())).keys())
    # :<12 = left-align in 12 chars, :>8 = right-align in 8 — like C#'s {0,-12}/{1,8} composite formatting.
    print("  " + f"{'system':<12}" + "".join(f"{m:>9}" for m in metric_names))
    for system_name, row in rows.items():
        print("  " + f"{system_name:<12}" + "".join(f"{row[m]:>9.3f}" for m in metric_names))
    print()


def main() -> None:
    # argparse is Python's built-in command-line parser (like System.CommandLine).
    # It also generates --help for free.
    parser = argparse.ArgumentParser(description="Evaluate retrieval systems against labeled queries.")
    parser.add_argument("--k", type=int, default=5, help="cutoff for hit/P/R/nDCG (default 5)")
    parser.add_argument("--systems", default=",".join(SYSTEMS), help=f"comma-separated subset of: {', '.join(SYSTEMS)}")
    parser.add_argument("--strategy", default="semantic", choices=[s.value for s in ChunkStrategy], help="which vector index to use (default semantic)")
    parser.add_argument("--queries", default=str(QUERIES_PATH), help="path to a queries JSON file")
    parser.add_argument("--breakdown", action="store_true", help="also print results split by intent and by tag")
    parser.add_argument("--verbose", action="store_true", help="print each query's top results and per-query scores")
    args = parser.parse_args()

    system_names = [s.strip() for s in args.systems.split(",")]
    for name in system_names:
        if name not in SYSTEMS:
            parser.error(f"unknown system {name!r}; choose from {list(SYSTEMS)}")

    queries = load_queries(Path(args.queries))
    depth = max(args.k, MIN_DEPTH)

    # scores[system][query_index] = {metric: value}
    scores = {name: [] for name in system_names}
    for q in queries:
        for name in system_names:
            ranked = SYSTEMS[name](q["query"], args.strategy, depth)
            per_query = score_query(ranked, q["relevance"], args.k)
            scores[name].append(per_query)

            if args.verbose:
                marks = ["*" if q["relevance"].get(a, 0) >= 1 else " " for a in ranked[: args.k]]  # * = relevant
                shown = ", ".join(f"{m}{a}" for m, a in zip(marks, ranked[: args.k]))
                print(f"[{name}] {q['query']!r}  RR={per_query['RR']:.2f} nDCG={per_query[f'nDCG@{args.k}']:.2f}\n    {shown}")

    if args.verbose:
        print()

    print(f"{len(queries)} queries | strategy={args.strategy} | k={args.k}\n")
    print_table("OVERALL", {n: mean_scores(scores[n]) for n in system_names})

    if args.breakdown:
        # Group query indexes by intent, and by tag (a query can have several tags).
        groups = defaultdict(list)  # defaultdict(list): missing key -> starts as an empty list (no "if key not in dict" dance)
        for i, q in enumerate(queries):
            groups[f"intent={q['intent']}"].append(i)
            for tag in q["tags"]:
                groups[f"tag={tag}"].append(i)
        for group_name, indexes in groups.items():
            rows = {n: mean_scores([scores[n][i] for i in indexes]) for n in system_names}
            print_table(f"{group_name}  ({len(indexes)} queries)", rows)


if __name__ == "__main__":
    main()
