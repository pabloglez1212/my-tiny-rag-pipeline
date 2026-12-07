"""
Personalized search: the SAME search as src/search/hybrid_search.py, then a
re-ranking step that nudges results toward what THIS reader tends to read.

    .venv/bin/python src/personalization/personalized_search.py "Volcker" --user macro_watcher_00
    .venv/bin/python src/personalization/personalized_search.py "transformer" --history chatgpt,openai,nvidia --personalization 0.5

Read src/personalization/README.md first. The idea in one paragraph:

    1. RETRIEVE: run hybrid search and keep the top `k_candidates` (20)
       results. Retrieval is unchanged: personalization never ADDS results
       the query didn't find, it only re-orders what relevance already
       surfaced. (That is the safe design: you can't personalize your way
       to an irrelevant answer.)
    2. SCORE each candidate two ways:
           relevance = how well it answers the QUERY (the fused search score)
           affinity  = how close it is to the reader's PROFILE (cosine
                       between the profile vector and the article embedding;
                       see recommenders.build_profile)
    3. BLEND:   final = (1 - lambda) * relevance + lambda * affinity
       lambda ("personalization") is the dial: 0 = ordinary search, 1 =
       purely "what you like", ignoring the query ordering.

Why both scores are first rescaled to 0..1 ("min-max" over the candidate
list): relevance (an RRF score around 0.03, or a z-score) and affinity (a
cosine around 0.8) live on completely different scales, so adding them raw
would let whichever has the larger numbers decide everything — the same
problem fusion solves (src/fusion/README.md).

What this CAN'T do: it needs a history. A reader with none gets ordinary
search (no profile -> no affinity -> nothing to blend).
"""

import argparse
import sys
from pathlib import Path

# This file is one folder below src/: put src/ on the module search path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from clustering.data import load_themes  # noqa: E402
from personalization.recommenders import Catalog, build_profile, because_you_read, load_catalog  # noqa: E402
from personalization.simulation import simulate_world  # noqa: E402
from search.hybrid_search import hybrid_search  # noqa: E402


def min_max(values: list) -> list:
    """
    Rescale numbers to 0..1:  (v - min) / (max - min).
    If all values are equal (max == min) the formula would divide by zero;
    everyone is "tied for best", so all become 1.0 (the same convention as
    src/fusion/). An empty list stays empty.
    """
    if not values:
        return []
    low, high = min(values), max(values)
    if high == low:
        return [1.0] * len(values)
    return [(v - low) / (high - low) for v in values]


def rerank(candidates: list, history: list, catalog: Catalog, personalization: float = 0.3, half_life: float | None = None, explain: bool = True) -> list:
    """
    Re-order search `candidates` for a reader. THE core function of this file.

    Args:
        candidates: result dicts from hybrid_search (each has "id" and
            "fused_score"), best first.
        history: article ids the reader has read, oldest first.
        personalization: lambda in [0, 1] (see the module docstring).
        half_life: recency decay of the profile (None = every read equal).
        explain: add the "because you read..." explanation (skip it in bulk
            evaluations, where it is the slowest part).

    Returns the candidates re-sorted by "final_score", each dict extended with
        relevance        0..1, from the search score
        affinity         0..1, from the profile
        final_score      (1 - lambda) * relevance + lambda * affinity
        because          up to 2 of the reader's past reads this resembles
                         (the explanation shown to users)
        original_rank    its position BEFORE personalization (1 = top)

    Worked example (checked in selftest.py): two candidates X and Y with raw
    search scores 1.0 and 0.0 -> relevance 1 and 0; raw affinities 0.2 and
    0.8 -> rescaled 0 and 1. With lambda = 0.5 both final scores are 0.5 (a
    tie); with lambda = 0.6, Y = 0.6 beats X = 0.4; with lambda = 0.4, X wins.
    The dial decides who wins when the two signals disagree.

    If the reader has no usable history there is no profile, so affinity is
    0 for everyone and lambda is ignored (ordinary search order is kept).
    """
    if not candidates:
        return []
    rows = catalog.rows(history)
    relevance = min_max([c["fused_score"] for c in candidates])

    if rows:
        profile = build_profile(catalog.vectors[rows], half_life)
        raw_affinity = [float(catalog.vectors[catalog.index[c["id"]]] @ profile) if c["id"] in catalog.index else 0.0 for c in candidates]
        affinity = min_max(raw_affinity)
        weight = personalization
    else:
        affinity = [0.0] * len(candidates)
        weight = 0.0  # nothing known about this reader: keep the search order

    out = []
    for position, (c, rel, aff) in enumerate(zip(candidates, relevance, affinity), start=1):
        item = dict(c)  # copy: never mutate the caller's results
        item.update(
            relevance=rel,
            affinity=aff,
            final_score=(1 - weight) * rel + weight * aff,
            original_rank=position,
            because=because_you_read(c["id"], history, catalog, k=2) if (explain and rows and c["id"] in catalog.index) else [],
        )
        out.append(item)
    out.sort(key=lambda r: r["final_score"], reverse=True)  # Python's sort is stable: ties keep search order
    return out


def personalized_search(
    query: str,
    history: list,
    catalog: Catalog | None = None,
    strategy: str = "semantic",
    k_final: int = 5,
    k_candidates: int = 20,
    personalization: float = 0.3,
    half_life: float | None = None,
    fusion: str = "rrf",
    fusion_params: dict | None = None,
) -> list:
    """
    Search, then personalize. Returns the top `k_final` results of rerank().
    `k_candidates` is how deep the relevance pool is: a larger pool lets
    personalization promote an article that plain search ranked 15th (more
    personal, but riskier: it may be a weak match). `fusion`/`fusion_params`
    choose the underlying search fusion, exactly as in hybrid_search().
    """
    catalog = catalog or load_catalog()
    candidates = hybrid_search(query, strategy=strategy, k_retrieve=20, k_final=k_candidates, fusion=fusion, fusion_params=fusion_params)
    return rerank(candidates, history, catalog, personalization, half_life)[:k_final]


def _print_results(title: str, results: list, show_scores: bool) -> None:
    print(title)
    for rank, r in enumerate(results, start=1):
        moved = ""
        if show_scores:
            delta = r["original_rank"] - rank  # positive = moved UP relative to plain search
            moved = f"  (was #{r['original_rank']}{' ▲' if delta > 0 else ' ▼' if delta < 0 else ''})"
        scores = f"  rel={r['relevance']:.2f} aff={r['affinity']:.2f} final={r['final_score']:.2f}" if show_scores else ""
        print(f"  {rank}. {r['id']:<48}{scores}{moved}")
        if show_scores and r["because"]:
            print(f"       because you read: {', '.join(r['because'])}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Search, then re-rank for one reader.")
    parser.add_argument("query", help="the search query")
    parser.add_argument("--user", help="a simulated user id, e.g. macro_watcher_00 (see run_personalization.py --list-users)")
    parser.add_argument("--history", help="OR a comma-separated list of article ids the reader has read, oldest first")
    parser.add_argument("--personalization", type=float, default=0.3, help="lambda 0..1: 0 = plain search, 1 = only what you like (default 0.3)")
    parser.add_argument("--half-life", type=float, default=None, help="recency decay of the profile, in reads (default: off)")
    parser.add_argument("--k", type=int, default=5, help="how many results to show")
    parser.add_argument("--fusion", default="rrf", help="search fusion algorithm (default rrf)")
    args = parser.parse_args()

    catalog = load_catalog()
    if args.history:
        history = [a.strip() for a in args.history.split(",")]
        unknown = [a for a in history if a not in catalog.index]
        if unknown:
            raise SystemExit(f"unknown article ids in --history: {unknown}")
        who = "custom history"
    elif args.user:
        world = simulate_world(catalog.item_ids, load_themes(), seed=0)
        matches = [u for u in world.users if u.user_id == args.user]
        if not matches:
            raise SystemExit(f"unknown user {args.user!r}; try --user macro_watcher_00 (all ids: run_personalization.py --list-users)")
        history, who = matches[0].history, f"{args.user} ({matches[0].persona})"
    else:
        raise SystemExit("give --user or --history (without a history there is nothing to personalize)")

    print(f"Query: {args.query!r}   reader: {who}   lambda={args.personalization}")
    print(f"Reader's history (oldest first): {', '.join(history)}\n")
    candidates = hybrid_search(args.query, "semantic", k_retrieve=20, k_final=20, fusion=args.fusion)
    plain = rerank(candidates, history, catalog, personalization=0.0)
    personal = rerank(candidates, history, catalog, args.personalization, args.half_life)
    _print_results("PLAIN search (lambda = 0):", plain[: args.k], show_scores=False)
    _print_results(f"PERSONALIZED (lambda = {args.personalization}):", personal[: args.k], show_scores=True)


if __name__ == "__main__":
    main()
