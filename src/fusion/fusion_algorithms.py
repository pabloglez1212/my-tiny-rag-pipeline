"""
All the ways we can FUSE several ranked result lists (BM25's, vector
search's, ...) into one final ranking — one class per algorithm, all behind
a common interface so hybrid_search() can swap them by NAME:

    hybrid_search("what is stagflation", fusion="weighted_rrf")

and the CLI:

    .venv/bin/python src/search/hybrid_search.py "what is stagflation" --fusion zscore

Read src/fusion/README.md first for the theory and a comparison table; this
file is the code side of it.

------------------------------------------------------------------------
Python patterns used here that differ from C#
------------------------------------------------------------------------
* `class FusionAlgorithm(ABC)` + `@abstractmethod` is Python's version of a
  C# `abstract class` with an `abstract` method: you can't instantiate it,
  and a subclass that forgets to implement fuse() fails at construction
  time. (Python has no `interface` keyword; ABCs and "duck typing" fill
  that role — if an object has a .fuse() method, it IS a fusion algorithm.)
* `FUSION_ALGORITHMS` (bottom of file) is a dict mapping a string name to a
  CLASS (not an instance). Classes are ordinary values in Python, so
  `FUSION_ALGORITHMS["rrf"]()` constructs one — a hand-rolled factory/DI
  registry, in about five lines.
* `**params` collects extra keyword arguments into a dict, and
  `cls(**params)` spreads one back out — like C# `params` plus object
  initializers, in one feature.

------------------------------------------------------------------------
The contract every algorithm follows
------------------------------------------------------------------------
INPUT  `results_list`: a list with one entry per retriever; each entry is
       that retriever's ranked results, best first, as dicts shaped
       {"id": str, "score": float, "rank": int (1-based), ...extra fields}.
       This is exactly the shape hybrid_search.py's _normalize_*() helpers
       produce, and the same shape reciprocal_rank_fusion() already takes.

       !! LIST ORDER IS PART OF THE CONTRACT !!  By convention
       results_list[0] is BM25 (lexical) and results_list[1] is vector
       (semantic). Weighted algorithms assign weights BY POSITION, so
       swapping the order silently swaps the weights. hybrid_search() is
       the only caller that builds this list; it keeps that order.

OUTPUT a single list of dicts, one per unique id seen in ANY input list,
       sorted best-first, each shaped {"id": str, "fused_score": float,
       ...extra fields}. "fused_score" is the one score name every
       algorithm uses, so callers (evals, printing) never need to know
       which algorithm ran. Scores from DIFFERENT algorithms are not
       comparable to each other (RRF scores are ~0.03, a z-score sum can
       be 4.2) — only the ORDER matters.
"""

from abc import ABC, abstractmethod

import numpy as np

# ---------------------------------------------------------------------------
# Shared plumbing. The algorithms below only have to compute {id: fused_score}.
# ---------------------------------------------------------------------------


def collect_extra_fields(results_list: list[list[dict]]) -> dict[str, dict]:
    """
    For every id, keep the display-only fields (text, chunk_index, ...)
    from the FIRST list that mentioned it — same policy as
    reciprocal_rank_fusion(). Fusion math never reads these fields; they
    ride along so callers can show something useful.
    """
    extras: dict[str, dict] = {}
    for results in results_list:
        for result in results:
            if result["id"] not in extras:
                # dict comprehension: "copy every key/value except these three".
                extras[result["id"]] = {k: v for k, v in result.items() if k not in ("id", "rank", "score")}
    return extras


def build_fused_results(scores: dict[str, float], results_list: list[list[dict]]) -> list[dict]:
    """
    Turn {id: fused_score} into the sorted list of result dicts the
    contract promises (id, fused_score, extra fields), best first.
    """
    extras = collect_extra_fields(results_list)
    fused = [{"id": doc_id, "fused_score": score, **extras[doc_id]} for doc_id, score in scores.items()]
    fused.sort(key=lambda r: r["fused_score"], reverse=True)
    return fused


class FusionAlgorithm(ABC):
    """
    Base class: "something that merges ranked lists into one ranked list".

    Class attributes (set by subclasses):
        name: the string used on the CLI / in hybrid_search(fusion=...).
        needs_intent: True if fuse() wants the query's intent
            ("navigational" / "factual" / "exploratory") from the LLM
            classifier. hybrid_search() only pays for that LLM call when
            this is True.
    """

    name: str = "base"
    needs_intent: bool = False

    @abstractmethod
    def fuse(self, results_list: list[list[dict]], intent: str | None = None) -> list[dict]:
        """
        Merge `results_list` into one ranked list. See the module docstring
        for the exact input/output contract. `intent` is None unless
        needs_intent is True (and may still be None if classification failed).
        """


# ---------------------------------------------------------------------------
# 1. RRF — already written by you in hybrid_search.py; we just adapt it.
# ---------------------------------------------------------------------------


class ReciprocalRankFusion(FusionAlgorithm):
    """
    Plain RRF: score(id) = sum over lists of 1 / (k + rank). Rank only,
    every list weighted equally. This class does NOT re-implement the
    math — it delegates to YOUR reciprocal_rank_fusion() in
    hybrid_search.py, so there is one RRF in the codebase, not two that can
    drift apart. It only renames the output key rrf_score -> fused_score to
    meet the shared contract.
    """

    name = "rrf"

    def __init__(self, k: int = 60):
        self.k = k

    def fuse(self, results_list, intent=None):
        # Import INSIDE the method on purpose: hybrid_search.py imports this
        # file at its top, so importing hybrid_search at the top of this
        # file would be a circular import (A needs B needs A) and crash at
        # startup. By the time fuse() runs, both modules are fully loaded,
        # so the late import is safe. (C# has no equivalent problem because
        # assemblies are compiled together; Python executes imports in order.)
        from search.hybrid_search import reciprocal_rank_fusion

        fused = reciprocal_rank_fusion(results_list, k=self.k)
        for r in fused:
            # Keep rrf_score too so older code that reads it keeps working.
            r["fused_score"] = r["rrf_score"]
        return fused


# ---------------------------------------------------------------------------
# Normalization helpers, shared by the score-based algorithms below.
#
# Each takes ONE retriever's result list and returns {id: normalized_score}.
# "Normalizing" = rescaling raw scores onto a common scale so BM25's
# (unbounded, query-dependent) numbers and cosine similarities (bounded,
# bunched in a narrow band) can be added without one drowning the other.
# ---------------------------------------------------------------------------


def _check_weights(weights: tuple, results_list: list[list[dict]]) -> None:
    """
    Weights are assigned BY POSITION (weights[i] <-> results_list[i]). If the
    counts differ, zip() would silently drop the extras — e.g. 3 weights for 2
    lists would just ignore the third and hide the bug. So we fail loudly.
    """
    if len(weights) != len(results_list):
        raise ValueError(f"got {len(weights)} weights for {len(results_list)} result lists; they must match")


def _min_max_normalize(results: list[dict]) -> dict[str, float]:
    """
    Rescale one list's scores to [0, 1]:  (s - min) / (max - min).

    The best result in the list becomes 1.0 and the WORST RETURNED result
    becomes 0.0 (a quirk worth knowing: "worst of what this retriever
    returned" scores the same as "not returned at all"; with top-20 lists
    that last-place item was still a respectable match).

    Edge case: if max == min (one result, or all scores identical) the
    formula divides by zero. Everything is then tied for best, so every id
    gets 1.0 — the usual convention. Empty list -> empty dict.
    """
    if not results:
        return {}
    scores = [r["score"] for r in results]
    low, high = min(scores), max(scores)
    if high == low:
        return {r["id"]: 1.0 for r in results}
    return {r["id"]: (r["score"] - low) / (high - low) for r in results}


def _z_normalize(results: list[dict]) -> dict[str, float]:
    """
    Standardize one list's scores:  (s - mean) / std.

    "How many standard deviations above this list's average result is this
    document?" — positive = better than this retriever's typical result for
    this query, negative = worse. We use the POPULATION standard deviation
    (divide by N, numpy's np.std default) rather than the sample std
    (divide by N-1): we are describing exactly these N returned scores, not
    estimating the spread of some bigger population they were sampled from.

    Edge case: std == 0 (one result, or all scores identical) would divide
    by zero; with no spread nobody is above or below average, so everyone
    gets z = 0.0. Empty list -> empty dict.
    """
    if not results:
        return {}
    scores = np.array([r["score"] for r in results])
    mean, std = scores.mean(), scores.std()
    if std == 0:
        return {r["id"]: 0.0 for r in results}
    return {r["id"]: float((r["score"] - mean) / std) for r in results}


# ---------------------------------------------------------------------------
# 2-6. The remaining algorithms.
# Run `.venv/bin/python src/fusion/selftest.py` for hand-computed checks of
# each one, and `.venv/bin/python evals/run_evals.py --breakdown` to see how
# they score on the evals.
# ---------------------------------------------------------------------------


class WeightedRRF(FusionAlgorithm):
    """
    RRF where each retriever gets a TRUST WEIGHT:

        score(id) = sum over lists i of  weights[i] / (k + rank_i(id))

    weights[i] belongs to results_list[i] — so weights=(2.0, 1.0) means
    "BM25 counts double, vector counts once" (list 0 = BM25, list 1 =
    vector; see the module docstring).

    Why it exists: plain RRF treats both retrievers as equally reliable on
    every query. The evals show they aren't — BM25 wins on rare terms,
    vector wins on vocabulary mismatch. A weight lets you encode a prior
    ("lexical matters more here") while keeping RRF's robustness to score
    scales. Weights are RELATIVE: (2, 1) and (1, 0.5) give the same order.

    Edge cases:
      * An id missing from a list simply contributes nothing for that list.
      * len(weights) != len(results_list) raises ValueError (see _check_weights).

    Worked example (k=60, weights=(2, 1)): doc "A" is BM25 rank 1 and absent
    from vector -> 2/61 = 0.0328. Doc "B" is BM25 rank 5 and vector rank 1
    -> 2/65 + 1/61 = 0.0307 + 0.0164 = 0.0471, so B beats A even though A
    topped BM25: agreement still wins unless the weights are extreme.
    """

    name = "weighted_rrf"

    def __init__(self, weights: tuple = (1.0, 1.0), k: int = 60):
        self.weights = weights
        self.k = k

    def fuse(self, results_list, intent=None):
        _check_weights(self.weights, results_list)

        scores: dict[str, float] = {}
        # zip(a, b) walks two sequences in lockstep, yielding (a[i], b[i])
        # pairs — here (weight for this retriever, that retriever's results).
        # Like LINQ's Zip().
        for weight, results in zip(self.weights, results_list):
            for result in results:
                # dict.get(key, 0.0) = "current total, or 0 if first time seen".
                # The only difference from plain RRF is `weight *` on the term.
                scores[result["id"]] = scores.get(result["id"], 0.0) + weight / (self.k + result["rank"])

        return build_fused_results(scores, results_list)


class MinMaxFusion(FusionAlgorithm):
    """
    "CombSUM with min-max normalization": rescale each retriever's RAW
    SCORES to the range [0, 1], then take a weighted sum.

        norm(s) = (s - min) / (max - min)        # min/max of THAT list, for THIS query
        score(id) = sum over lists i of weights[i] * norm_i(id)

    Why it exists: unlike RRF, this uses score MAGNITUDES — if BM25 says
    doc A is 3x better than doc B, that gap survives, while RRF only sees
    "1st vs 2nd". That can be a real advantage (a runaway winner stays a
    winner) and a real risk (one outlier score squashes everyone else
    toward 0, since min-max is sensitive to outliers).

    Edge cases:
      * max == min -> everyone gets 1.0 (see _min_max_normalize).
      * An id absent from a list gets 0 from that list (it didn't make that
        retriever's top-k at all) — a pessimistic but standard choice.
      * The vector list's scores are cosine similarities of the BEST CHUNK
        per article; BM25's are article-level — different distributions,
        which is exactly why we normalize.

    Worked example: BM25 scores {A: 9.0, B: 3.0, C: 1.0} -> min 1, max 9 ->
    {A: 1.0, B: 0.25, C: 0.0}. Vector cosines {B: 0.82, C: 0.80} -> {B: 1.0, C: 0.0}.
    Equal weights: A = 1.0, B = 1.25, C = 0.0 — B wins thanks to agreement.
    """

    name = "minmax"

    def __init__(self, weights: tuple = (1.0, 1.0)):
        self.weights = weights

    def fuse(self, results_list, intent=None):
        _check_weights(self.weights, results_list)

        scores: dict[str, float] = {}
        for weight, results in zip(self.weights, results_list):
            for doc_id, normalized in _min_max_normalize(results).items():
                # An id absent from a list is never visited for that list,
                # so it implicitly adds 0 there — the "absent = 0" policy
                # costs no extra code.
                scores[doc_id] = scores.get(doc_id, 0.0) + weight * normalized

        return build_fused_results(scores, results_list)


class ZScoreFusion(FusionAlgorithm):
    """
    Like MinMaxFusion, but normalize with the Z-SCORE (standard score):

        z(s) = (s - mean) / std      # mean/std of that list's scores for this query
        score(id) = sum over lists i of weights[i] * z_i(id)

    Why it exists: min-max depends only on the two extreme scores, so one
    outlier distorts everything. Z-score uses every score in the list
    (mean and spread), so it is more outlier-robust, and it answers "how
    many standard deviations above this retriever's typical result is
    this document?" — a notion of *surprisingly good for this query*.

    Differences from min-max worth noticing:
      * Output is not bounded to [0, 1]; values can be negative (below the
        list's mean).
      * Absent-document policy: z = 0 would mean "exactly average", which
        is too generous for a doc the retriever never returned. We instead
        give an absent doc that list's MINIMUM z-score — "no better than the
        worst result we did see". That keeps absence strictly worse than any
        presence, with no invented numbers beyond what the list contains.
      * std == 0 -> everyone gets z = 0 (see _z_normalize).

    Worked example: scores [9, 3, 1] -> mean 4.33, population std 3.40 ->
    z = [1.37, -0.39, -0.98].
    """

    name = "zscore"

    def __init__(self, weights: tuple = (1.0, 1.0)):
        self.weights = weights

    def fuse(self, results_list, intent=None):
        _check_weights(self.weights, results_list)

        # Unlike min-max, absent docs get a NON-zero value here, so we need
        # to know up front every id that appears in ANY list. The {... for
        # ... for ...} is a set comprehension with two loops (outer first),
        # like a LINQ SelectMany(...).ToHashSet().
        all_ids = {r["id"] for results in results_list for r in results}

        scores = {doc_id: 0.0 for doc_id in all_ids}
        for weight, results in zip(self.weights, results_list):
            z_scores = _z_normalize(results)
            # The z-score to charge a doc this retriever didn't return.
            # `default=0.0` handles an empty list (min() of nothing raises).
            floor = min(z_scores.values(), default=0.0)
            for doc_id in all_ids:
                scores[doc_id] += weight * z_scores.get(doc_id, floor)

        return build_fused_results(scores, results_list)


class CombMNZFusion(FusionAlgorithm):
    """
    CombMNZ ("MNZ" = "Multiply by the Number of non-Zero scores" — i.e.
    sum the scores, then multiply by how many lists found the doc):

        score(id) = (sum of min-max-normalized scores of id) * (number of lists containing id)

    Why it exists: it explicitly REWARDS AGREEMENT. A doc found by both
    retrievers has its summed score doubled; a doc found by only one gets
    no bonus. In the classic TREC fusion studies (Fox & Shaw, 1994; Lee,
    1997) this "multiple systems agree" signal was a strong relevance
    cue — it's the same intuition RRF captures implicitly by summing
    contributions from every list a doc appears in.

    Edge cases: same as MinMaxFusion. An absent doc contributes 0 to the
    sum AND doesn't count toward the multiplier. There are no weights on
    purpose: the multiplier already does the interesting work, and keeping
    it unweighted makes it a clean comparison against minmax. Quirk: a doc
    that is the WORST result in every list it appears in has normalized
    score 0 in each, so its product is 0 however many lists found it.

    Worked example: with the min-max numbers from MinMaxFusion's example,
    A (in BM25 only): 1.0 * 1 = 1.0; B (in both): 1.25 * 2 = 2.5;
    C (in both): 0.0 * 2 = 0.0. B's lead over A grows from 0.25 to 1.5.
    """

    name = "combmnz"

    def fuse(self, results_list, intent=None):
        sums: dict[str, float] = {}
        lists_containing: dict[str, int] = {}

        for results in results_list:
            for doc_id, normalized in _min_max_normalize(results).items():
                sums[doc_id] = sums.get(doc_id, 0.0) + normalized
                # Count one more list that found this doc. An id appears at
                # most once per list, so this counts lists, not mentions.
                lists_containing[doc_id] = lists_containing.get(doc_id, 0) + 1

        scores = {doc_id: sums[doc_id] * lists_containing[doc_id] for doc_id in sums}
        return build_fused_results(scores, results_list)


# Weights per query intent, as (bm25_weight, vector_weight). These are
# STARTING GUESSES with reasoning, to be tuned against the evals — treat
# them as hypotheses, not facts:
#   navigational — the user names a thing ("Jerome Powell", "Wordle");
#                  exact words are the strongest signal -> lean lexical.
#   factual      — mixed: some questions use the document's vocabulary,
#                  some paraphrase it -> trust both equally.
#   exploratory  — vague, little word overlap with any document (BM25 was
#                  near noise here in the baseline evals) -> lean semantic.
INTENT_WEIGHTS = {
    "navigational": (2.0, 1.0),
    "factual": (1.0, 1.0),
    "exploratory": (1.0, 2.0),
}


class IntentWeightedFusion(FusionAlgorithm):
    """
    Pick the fusion WEIGHTS from the query's intent (classifier.py's LLM
    call), then run weighted RRF with them.

    Why it exists: the one thing none of the other algorithms can do is
    adapt PER QUERY. The evals show BM25 and vector search have opposite
    strengths depending on the kind of query; this is the "router" idea
    from classifier.py cashed in — classify first, then choose how to
    retrieve/fuse.

    Missing or unknown intent (classifier failed, or returned a label not in
    INTENT_WEIGHTS) falls back to the "factual" row: equal trust is the
    neutral default, so a broken classifier degrades to plain RRF behavior
    rather than to a guess.

    `needs_intent = True` makes hybrid_search() call the classifier and pass
    the result in as `intent`. That's an LLM call per query (~hundreds of ms
    and a fraction of a cent), which is the real cost of this approach —
    worth weighing against the free algorithms in src/fusion/README.md.
    """

    name = "intent_weighted"
    needs_intent = True

    def __init__(self, k: int = 60):
        self.k = k

    def fuse(self, results_list, intent=None):
        weights = INTENT_WEIGHTS.get(intent, INTENT_WEIGHTS["factual"])
        # Reuse WeightedRRF rather than copying its math: if its formula is
        # ever fixed or changed, this class inherits the change for free.
        return WeightedRRF(weights=weights, k=self.k).fuse(results_list)


# ---------------------------------------------------------------------------
# Registry: name -> class. This dict is what makes `--fusion zscore` and
# hybrid_search(fusion="zscore") work. To add a new algorithm: write the
# class above, add ONE line here. (Keys must equal each class's .name.)
# ---------------------------------------------------------------------------
FUSION_ALGORITHMS: dict[str, type[FusionAlgorithm]] = {
    cls.name: cls
    for cls in (ReciprocalRankFusion, WeightedRRF, MinMaxFusion, ZScoreFusion, CombMNZFusion, IntentWeightedFusion)
}


def get_fusion_algorithm(name: str, **params) -> FusionAlgorithm:
    """
    Build a fusion algorithm from its string name, e.g.
    get_fusion_algorithm("weighted_rrf", weights=(3.0, 1.0)).

    Unknown names raise ValueError listing the valid ones — failing loudly
    at the boundary beats a KeyError deep inside a search call (a typo'd
    --fusion flag should tell you the valid choices, not show a stack trace).
    """
    if name not in FUSION_ALGORITHMS:
        raise ValueError(f"unknown fusion algorithm {name!r}; choose from {sorted(FUSION_ALGORITHMS)}")
    return FUSION_ALGORITHMS[name](**params)
