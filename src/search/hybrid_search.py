"""
Combines BM25 (lexical, bm25_index.py) and vector (semantic, vector_search.py)
search results into a single ranked list using Reciprocal Rank Fusion
(RRF) — a way to merge rankings from fundamentally different scoring
systems without needing their raw scores to be on comparable scales.

How to run:
    Prerequisites: an index must exist under data/<strategy>/ (run
    src/indexing/index.py) and corpus/*.txt must exist (run src/ingestion/fetch.py).

    From the project root, with no arguments, runs 4 built-in test
    queries chosen to cover different query styles, printing BM25-alone,
    vector-alone, and hybrid-fused top-3 results for each so you can see
    where fusion helps and where it doesn't:

        .venv/bin/python src/search/hybrid_search.py

    With a query string argument, runs just that one query instead:

        .venv/bin/python src/search/hybrid_search.py "what is quantitative easing"
"""

import argparse
import inspect
from functools import lru_cache
import sys
from pathlib import Path

# This script lives one folder below src/ (e.g. src/search/), so when you run it
# directly (`python src/search/vector_search.py`) Python puts ONLY this folder
# on its module search path — it couldn't find sibling packages like
# `chunking` or `embedding`. Adding src/ (this file's grandparent folder)
# fixes that. It's the Python equivalent of adding a project reference;
# the `noqa` markers tell the linter "yes, imports after code are intentional".
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chunking.chunker import ChunkStrategy  # noqa: E402
from search.bm25_index import bm25_search, build_bm25  # noqa: E402

# `fusion` is a sub-FOLDER of src/ (src/fusion/), imported as a package:
# `from fusion.fusion_algorithms import X` = "folder fusion, file
# fusion_algorithms.py". It works because src/ is on Python's module path
# (see the sys.path line above). Since Python 3.3 a folder
# needs no special marker file to be importable this way (older Pythons
# required an empty __init__.py) — a bit like namespaces mapping to folders
# in C#, except Python derives it from the folder layout alone.
from fusion.fusion_algorithms import FUSION_ALGORITHMS, get_fusion_algorithm  # noqa: E402
from search.vector_search import search  # noqa: E402


def reciprocal_rank_fusion(results_list: list[list[dict]], k: int = 60) -> list[dict]:
    """
    Merge several ranked result lists into one, by rank position alone.

    Args:
        results_list: a list of ranked result lists. Each inner list must
            already be normalized to the shape
            [{"id": ..., "score": ..., "rank": ...}, ...], sorted best-first,
            with rank starting at 1 (1 = top result of that particular
            list). "id" is whatever identifier the two methods share after
            normalization — see hybrid_search() for how BM25's article-level
            ids and vector search's chunk-level ids get reconciled into one
            shared id space before reaching this function.
        k: the RRF damping constant (see "Why k=60" below). Every result's
            contribution is 1 / (k + rank).

    Returns:
        A single list of dicts, one per unique id seen across all input
        lists, each shaped {"id": ..., "rrf_score": float, **extra_fields},
        sorted by rrf_score descending. extra_fields carries along whatever
        other keys (e.g. "text", "chunk_index") the first list to mention
        that id included, purely for display — RRF itself never looks at
        those fields, only at "rank".

    The formula — rrf_score(id) = sum over every list that contains id of
        1 / (k + rank_in_that_list):

    Why 1/(k+rank) rewards top ranks so heavily:
        This is a reciprocal (hyperbolic) function of rank: it decreases,
        but the *rate* of decrease shrinks as rank grows. Concretely, with
        k=60: rank 1 contributes 1/61 ≈ 0.01639, rank 2 contributes
        1/62 ≈ 0.01613, rank 20 contributes 1/80 = 0.01250, rank 50
        contributes 1/110 ≈ 0.00909. The gap between rank 1 and rank 2 is
        tiny in absolute terms here, but relatively, the top handful of
        ranks always carry far more weight than the tail — being ranked
        #1 or #2 by some method is a meaningfully stronger relevance
        signal than being ranked #47, and the 1/(k+rank) shape encodes
        exactly that "top ranks matter disproportionately, then it
        flattens out" intuition, rather than penalizing rank linearly.

    Why k=60 specifically (not arbitrary):
        k controls how much the top of a ranking dominates the fused
        score, and it's not a free tuning knob picked for this project —
        it's the empirically-tested default from the original RRF paper
        (Cormack, Clarke & Buettcher, 2009), which tested it across many
        different TREC retrieval systems and query sets and found k=60 to
        generalize robustly, without per-dataset tuning.

        Consider the extremes to see why an in-between value is needed:
          - k=0: the formula becomes exactly 1/rank. Rank 1 scores 1.0,
            rank 2 scores 0.5 — a single method's #1 pick would then
            usually dominate the fused ranking outright (roughly double
            the score of anything at rank 2, from *any* list), making the
            fusion extremely sensitive to whichever system happened to
            rank one idiosyncratic result first, even if that pick was
            noisy or lucky.
          - k → very large (e.g. 10,000): 1/(k+rank) ≈ 1/k for every
            plausible rank, since rank (1-20 here) becomes negligible
            next to k. Every result would contribute almost the same
            score regardless of whether it was ranked #1 or #20 — the
            fusion would stop being rank-*sensitive* at all, defeating
            the entire purpose of a *ranked* fusion method.
        k=60 sits in the middle: high enough that one system's top pick
        doesn't automatically steamroll the fusion, low enough that rank
        position still clearly matters. Since our retrieval lists here are
        short (k_retrieve=20 by default in hybrid_search()), k=60 also
        means every candidate we fuse gets a meaningfully-sized, non-tiny
        contribution — nothing in our lists is being pushed out to the
        "flat tail" where rank stops mattering.

    Why RRF instead of averaging raw scores:
        BM25 scores and cosine similarity scores are NOT on comparable
        scales, so averaging them directly would be comparing apples to
        oranges. Cosine similarity is bounded to [-1, 1] and, for this
        project's embeddings, real queries typically land around 0.3-0.9
        (see vector_search.py's test runs). BM25 scores are unbounded and swing
        wildly by query: a query containing a rare, highly distinctive
        term can spike scores past 8 or 9, while a query of common words
        might top out around 2-3 (see bm25_index.py's docstring on this).
        Averaging, say, a BM25 score of 6.9 with a cosine score of 0.75
        produces a number with no real meaning — and worse, since BM25's
        range varies query-to-query, the *relative weight* BM25 vs. vector
        search would have in that average shifts unpredictably from one
        query to the next, even if you tried to fix this with min-max
        normalization (which is itself fragile: sensitive to outliers, and
        has to be recomputed per query since the raw score range isn't
        fixed).

        RRF sidesteps the entire problem by throwing away raw scores and
        fusing on RANK POSITION instead — "1st place," "2nd place," etc.
        Rank is naturally on the same scale (1, 2, 3, ...) no matter what
        scoring function produced it, so a BM25 rank-1 result and a vector
        search rank-1 result are directly comparable in a way their raw
        scores never are. This is RRF's core insight: fuse on the one
        thing that's already mutually comparable across arbitrarily
        different ranking systems (ordinal position), not on the thing
        that isn't (score magnitude).
    """
    rrf_scores: dict[str, float] = {}
    extra_fields: dict[str, dict] = {}

    for results in results_list:
        for result in results:
            doc_id = result["id"]
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + result["rank"])
            # "score" is deliberately NOT summed or averaged anywhere here — see the
            # "Why RRF instead of averaging" note above for why that would be meaningless.
            # We keep any other fields (e.g. text, chunk_index) from whichever list
            # mentions this id first, purely so callers can display something useful
            # about the result — RRF's own math never reads these.
            if doc_id not in extra_fields:
                extra_fields[doc_id] = {
                    key: val for key, val in result.items() if key not in ("id", "rank", "score")
                }

    fused = [
        {"id": doc_id, "rrf_score": score, **extra_fields[doc_id]} for doc_id, score in rrf_scores.items()
    ]
    fused.sort(key=lambda r: r["rrf_score"], reverse=True)
    return fused


def _normalize_bm25_results(bm25_results: list[dict]) -> list[dict]:
    """Reshape bm25_search()'s output ({article_id, score, rank}) into RRF's {id, score, rank} schema."""
    return [{"id": r["article_id"], "score": r["score"], "rank": r["rank"]} for r in bm25_results]


def _normalize_vector_results(vector_results: list[dict]) -> list[dict]:
    """
    Reshape search()'s chunk-level output into RRF's {id, score, rank} schema.

    The id mismatch this exists to handle:
        BM25 only knows about whole articles — bm25_search() returns one
        result per article (article_id, e.g. "federal_reserve"). Vector
        search operates on chunks — search() returns one result per CHUNK,
        several of which can share the same article_id (e.g. three
        different chunks of "federal_reserve" all ranking in the top 20).
        RRF needs both input lists to speak the same identifier space to
        fuse them at all — you can't meaningfully compare "BM25 ranks
        article X at #2" against "vector search ranks chunk #47 of
        article X at #5" unless both statements are about the same kind
        of thing.

        The fix here is to collapse vector search's chunk-level results UP
        to article level: keep only each article's single best-ranked
        chunk (the first one encountered, since search() already returns
        results best-first) and drop any other chunks from that same
        article. This does throw away information — we can no longer tell
        RRF "this article matched at three different spots" — but it's
        the only reconciliation that keeps both lists comparable without
        inventing article-level scores for BM25 out of nowhere (which
        isn't possible; BM25 has no chunk concept to begin with). The
        winning chunk's text/chunk_index are kept as display metadata on
        the merged result, even though fusion itself only uses the id.

        After dropping duplicate articles, ranks are renumbered 1, 2, 3...
        based on the surviving order — reusing each chunk's *original*
        chunk-level rank here would leave gaps (e.g. 1, 4, 7 if the 2nd and
        3rd-ranked chunks both belonged to the same article as the 1st),
        and reciprocal_rank_fusion's formula assumes a clean, gap-free
        1-indexed rank within each list.
    """
    normalized = []
    seen_article_ids = set()
    for result in vector_results:
        article_id = result["article_id"]
        if article_id in seen_article_ids:
            continue
        seen_article_ids.add(article_id)
        normalized.append(
            {
                "id": article_id,
                "score": result["score"],
                "rank": len(normalized) + 1,  # renumbered, dense rank among surviving (deduped) results
                "text": result["text"],
                "chunk_index": result["chunk_index"],
            }
        )
    return normalized


@lru_cache(maxsize=None)
def _get_bm25_index():
    # Build once, reuse for every query in this process — same idea as a
    # lazily-initialized static field in C#. Without this, every call to
    # hybrid_search() would retokenize the whole corpus from scratch (see
    # bm25_index.py's build_bm25() docstring on why that rebuild is
    # necessary in the first place, since rank_bm25 has no update API).
    return build_bm25()


def hybrid_search(
    query: str,
    strategy: str = "semantic",
    k_retrieve: int = 20,
    k_final: int = 5,
    fusion: str = "rrf",
    fusion_params: dict | None = None,
) -> list[dict]:
    """
    Search with both BM25 and vector search, fuse the results with RRF,
    and return the top k_final.

    Args:
        query: the search query text.
        strategy: which vector index to search — a plain string
            ("fixed", "fixed_overlap", or "semantic") rather than a
            ChunkStrategy enum member, for convenience at call sites (and
            for the CLI in __main__ below, where argv gives us a string).
            Converted internally via ChunkStrategy(strategy), which looks
            up the enum member by its .value.
        k_retrieve: how many results to pull from EACH of BM25 and vector
            search before fusing. This is deliberately larger than
            k_final: RRF can only surface a result that appears in at
            least one input list, so retrieving a deeper candidate pool
            per method gives fusion more material to work with — e.g. a
            genuinely good result that BM25 ranks #15 (bad lexical match,
            outside a shallow top-5 retrieval) but vector search ranks #2
            can still surface near the top after fusion, but only if
            k_retrieve was large enough to include it in the BM25 list at
            all. Too shallow a k_retrieve defeats the point of combining
            two methods in the first place.
        k_final: how many fused results to return.
        fusion: OPTIONAL name of the fusion algorithm — one of the keys of
            FUSION_ALGORITHMS in src/fusion/fusion_algorithms.py ("rrf",
            "weighted_rrf", "minmax", "zscore", "combmnz",
            "intent_weighted"). Defaults to "rrf", so existing callers
            behave exactly as before. An unknown name raises ValueError
            listing the valid ones. See src/fusion/README.md for what each does.
        fusion_params: OPTIONAL constructor arguments for that algorithm,
            e.g. fusion="weighted_rrf", fusion_params={"weights": (2.0, 1.0)}
            ("BM25 counts double"). None means the algorithm's defaults.
            `dict | None` is Python 3.10+ syntax for "a dict or None" — like
            a nullable `Dictionary<string, object>?` in C#.

    Returns:
        Up to k_final dicts, sorted by "fused_score" descending, each
        shaped {"id": str, "fused_score": float, "text": ..., ...}
        ("text"/"chunk_index" come from whichever one of the two searches
        first mentioned that id). "fused_score" is the same key for every
        algorithm; scores from different algorithms are on different
        scales, so compare ORDER, not values. When fusion="rrf" the old
        "rrf_score" key is also present for backward compatibility.

    When hybrid tends to beat either method alone:
        - Queries with BOTH a literal/jargon component (exact abbreviations,
          tickers, numeric codes — BM25's strength) AND a conceptual
          component (paraphrase-tolerant meaning matching — vector search's
          strength). Neither method alone captures both axes; fusion can.
        - Queries where a result isn't the #1 pick of EITHER method
          individually, but ranks respectably (top 5-10) in both — RRF's
          summation rewards that consistent, cross-method agreement in a
          way neither ranking alone would surface at the top.
    When hybrid tends to NOT help (or can dilute a strong single method):
        - Pure exact-term/jargon queries (abbreviations, codes) where BM25
          alone is already precise — folding in vector search's fuzzier,
          more topically-broad matches can push less relevant-but-similar
          content into the mix and demote the exact match slightly.
        - Deeply vague/underspecified queries with little literal
          vocabulary overlap with any document — BM25 contributes close to
          pure noise there (see the EXPLORATORY test query below), so
          fusing it in adds little over vector search alone.
    See __main__ below for these patterns showing up concretely against
    the actual corpus.
    """
    strategy_enum = ChunkStrategy(strategy)

    bm25_model, article_ids = _get_bm25_index()
    bm25_raw = bm25_search(query, bm25_model, article_ids, k=k_retrieve)
    vector_raw = search(query, strategy_enum, k=k_retrieve)

    bm25_results = _normalize_bm25_results(bm25_raw)
    vector_results = _normalize_vector_results(vector_raw)

    # Build the chosen algorithm from its name (raises a clear ValueError on a typo).
    algorithm = get_fusion_algorithm(fusion, **(fusion_params or {}))

    # Only the intent-aware algorithm needs the query classified — and
    # classification is an LLM call (latency + cost), so we pay for it only
    # when asked. The import is lazy (inside the branch) because
    # classifier.py creates an Anthropic client at import time; importing it
    # unconditionally would make EVERY hybrid search depend on API setup.
    intent = None
    if algorithm.needs_intent:
        try:
            from classification.classifier import classify_query

            classification = classify_query(query)
            if classification["confidence"] == 0.0:
                # classify_query() never raises: on ANY failure (no API
                # credentials, network error, bad JSON) it returns a fallback
                # whose confidence is exactly 0.0 — that's its documented
                # "this wasn't a real classification" signal. Without this
                # check the failure would be invisible: intent_weighted would
                # quietly behave like plain RRF.
                print("warning: intent classifier unavailable (fallback result); fusing without intent", file=sys.stderr)
            else:
                intent = classification["intent"]
        except Exception as error:
            # Same philosophy as classify_query's own fallback: a broken
            # classifier degrades to the neutral default (intent=None ->
            # algorithms treat that as "factual"), it never kills the search.
            print(f"warning: intent classification failed ({error}); fusing without intent", file=sys.stderr)

    # Order matters: [BM25, vector] is the contract weighted algorithms rely
    # on (results_list[0] = lexical, [1] = semantic). See fusion_algorithms.py.
    fused = algorithm.fuse([bm25_results, vector_results], intent=intent)
    return fused[:k_final]


def _print_comparison(
    query: str, strategy: str = "semantic", fusion: str = "rrf", fusion_params: dict | None = None
) -> None:
    """Print BM25-alone, vector-alone, and hybrid-fused top-3 results side by side for one query."""
    strategy_enum = ChunkStrategy(strategy)
    bm25_model, article_ids = _get_bm25_index()

    # Re-run both individual searches here (separately from the ones
    # hybrid_search() runs internally) purely so we can print each
    # method's standalone top-3 for comparison — a small duplicated cost
    # (a few hundred ms at most, at this corpus size) traded for a script
    # that's simple to read, not one optimized to avoid a redundant call.
    bm25_raw = bm25_search(query, bm25_model, article_ids, k=20)
    vector_raw = search(query, strategy_enum, k=20)

    print(f"Query: {query!r}")

    print("  BM25 top 3:")
    for r in bm25_raw[:3]:
        print(f"    {r['rank']}. [{r['score']:.3f}] {r['article_id']}")

    print("  Vector top 3:")
    for i, r in enumerate(vector_raw[:3], start=1):
        print(f"    {i}. [{r['score']:.3f}] {r['article_id']} (chunk {r['chunk_index']})")

    fused = hybrid_search(query, strategy=strategy, k_retrieve=20, k_final=5, fusion=fusion, fusion_params=fusion_params)
    label = f"{fusion} {fusion_params}" if fusion_params else fusion
    print(f"  Hybrid top 3 (after {label} fusion):")
    for i, r in enumerate(fused[:3], start=1):
        print(f"    {i}. [fused={r['fused_score']:.4f}] {r['id']}")

    print()


if __name__ == "__main__":
    # argparse (Python's built-in CLI parser, like System.CommandLine) gives
    # us an optional positional `query`, an optional --fusion flag, and a
    # free --help. nargs="?" means "zero or one value" — omitted -> None.
    parser = argparse.ArgumentParser(description="Compare BM25, vector and fused (hybrid) search.")
    parser.add_argument("query", nargs="?", help="a single query to run (omit to run the built-in test queries)")
    parser.add_argument(
        "--fusion",
        default="rrf",
        choices=sorted(FUSION_ALGORITHMS),  # argparse rejects typos and lists valid names for us
        help="fusion algorithm to use (default: rrf); see src/fusion/README.md",
    )
    parser.add_argument(
        "--weights",
        help='per-retriever trust weights as "bm25,vector", e.g. --weights 2,1 ("BM25 counts double"); '
        "only for algorithms that take weights: weighted_rrf, minmax, zscore",
    )
    args = parser.parse_args()

    # Turn "--weights 2,1" into the {"weights": (2.0, 1.0)} dict that
    # hybrid_search(fusion_params=...) expects. Validate here, at the edge,
    # so mistakes produce a one-line CLI error instead of a stack trace.
    fusion_params = None
    if args.weights:
        # inspect.signature lets us ask a constructor "which parameters do you
        # accept?" — reflection, like typeof(T).GetConstructors() in C#. That way
        # this check stays correct automatically when new algorithms are added.
        accepted = inspect.signature(FUSION_ALGORITHMS[args.fusion].__init__).parameters
        if "weights" not in accepted:
            parser.error(f"--fusion {args.fusion} doesn't take weights (try weighted_rrf, minmax or zscore)")
        try:
            fusion_params = {"weights": tuple(float(w) for w in args.weights.split(","))}
        except ValueError:
            parser.error('--weights must be comma-separated numbers like "2,1"')

    if args.query:
        # `python src/search/hybrid_search.py "some query" --fusion zscore` -> just that one query.
        try:
            _print_comparison(args.query, fusion=args.fusion, fusion_params=fusion_params)
        except (NotImplementedError, ValueError) as error:
            # NotImplementedError = an algorithm that isn't written yet (the
            # Python twin of C#'s NotImplementedException); ValueError = bad
            # input such as the wrong NUMBER of weights (checked inside the
            # algorithm, which knows how many result lists it was given).
            # Either way: one-line message instead of a stack trace.
            sys.exit(f"fusion '{args.fusion}' failed: {error}")
    else:
        # No argument given -> 4 built-in queries, each chosen to stress a
        # different comparison between lexical (BM25) and semantic
        # (vector) retrieval — see hybrid_search()'s docstring for the
        # general pattern each of these is meant to illustrate.
        test_queries = [
            # SPECIFIC: names a concrete recurring event/entity. Verified
            # against this corpus: both methods independently rank
            # jerome_powell #1, and hybrid agrees — a case where fusion
            # simply reinforces a consensus both methods already reached,
            # doing no harm.
            ("SPECIFIC", "Jerome Powell press conference rates"),
            # FACTUAL: a definitional query with clear vocabulary overlap
            # to the target article's opening explanation. Verified: both
            # methods independently rank quantitative_easing #1; same
            # "fusion reinforces agreement" pattern as SPECIFIC above.
            ("FACTUAL", "what is quantitative easing"),
            # EXPLORATORY: vague, little shared vocabulary with any single
            # target passage. Verified: BM25's top 3 here is actually
            # artificial_intelligence/monetary_policy/machine_learning —
            # lexical noise, essentially unrelated to "the economy" beyond
            # incidental word overlap — while vector search's top 3
            # (economy_of_the_united_states/interest_rate/gross_domestic_product)
            # is squarely on-topic. Hybrid's #1 is vector search's pick,
            # not BM25's noisy one — a real example of RRF not being
            # derailed by a weak method's bad top rank, since the other
            # method's stronger, consistent signal outweighs it in the sum.
            ("EXPLORATORY", "something interesting about the economy"),
            # EXACT TOKEN: jargon/abbreviations ("bps") that a lexical
            # matcher should nail precisely, where an embedding model
            # might in principle treat the abbreviation less distinctly
            # than literal text search would. Verified against this
            # corpus: that divergence doesn't actually show up for this
            # query — both BM25 and vector search independently rank
            # federal_reserve #1 anyway, likely because "federal funds
            # rate" (spelled out, not just "bps") appears verbatim often
            # enough in that article for the embedding to capture it just
            # as precisely. So hybrid agrees with both here rather than
            # diluting anything; the theoretical BM25-uniquely-wins case
            # this query type is meant to probe would need a jargon term
            # with much sparser surrounding context to actually surface.
            ("EXACT TOKEN", "bps basis points federal funds rate"),
        ]
        for label, query in test_queries:
            print(f"[{label}]")
            _print_comparison(query, fusion=args.fusion, fusion_params=fusion_params)
