"""
The retrieval-quality metrics used by run_evals.py: hit@k, precision@k,
recall@k, reciprocal rank (the per-query ingredient of MRR), and nDCG@k.

Every function here is PURE: it takes a ranked list of ids plus the ground
truth and returns a number — no files, no models, no network. That makes
them trivially testable (see the asserts under __main__ at the bottom:
`.venv/bin/python evals/metrics.py` checks each metric against a tiny
example worked out by hand). It's the same reason you'd keep scoring logic
out of a controller in C#: pure functions are the easiest code to trust.

Shared vocabulary (all functions use these two arguments):

    ranked_ids: list[str]
        What the search system returned, BEST FIRST. Position 0 is rank 1.
        Here the ids are article_ids (e.g. "federal_reserve"), because our
        ground truth is labeled at the article level — see evals/README.md
        for why.

    relevance: dict[str, int]
        The ground truth for ONE query: article_id -> graded relevance.
            2 = the best answer(s) to the query
            1 = useful / partially relevant
            (any id not in the dict = 0 = not relevant)
        The binary metrics (hit, precision, recall, MRR) treat grade >= 1
        as "relevant". Only nDCG uses the grade itself.

Read evals/README.md for the theory behind each metric; the docstrings here
stay focused on the exact definition and the edge cases.
"""

import math


def relevant_ids(relevance: dict) -> set:
    """
    The set of ids with grade >= 1 — i.e. the answers that "count" for the
    binary metrics.

    Python note: `{... for ... if ...}` is a *set comprehension* — the
    C# equivalent is `relevance.Where(kv => kv.Value >= 1).Select(kv => kv.Key).ToHashSet()`.
    Using a set makes the later `id in relevant` checks O(1) instead of
    scanning a list each time.
    """
    return {doc_id for doc_id, grade in relevance.items() if grade >= 1}


def hit_at_k(ranked_ids: list, relevance: dict, k: int) -> float:
    """
    1.0 if at least ONE relevant id appears in the top k, else 0.0
    (also called "success@k"). Averaged over queries it answers: "for what
    fraction of queries did the user see *something* useful on page one?"
    It's the most forgiving metric — it ignores how many relevant items
    there were and where in the top k they sat.
    """
    relevant = relevant_ids(relevance)
    # any() short-circuits on the first True, like LINQ's .Any().
    return 1.0 if any(doc_id in relevant for doc_id in ranked_ids[:k]) else 0.0


def precision_at_k(ranked_ids: list, relevance: dict, k: int) -> float:
    """
    Of the k results shown, what fraction were relevant?

        precision@k = (# relevant in top k) / k

    We always divide by k, even when the system returned fewer than k
    results (a short list is penalized — showing 3 results when 5 were
    requested, all relevant, scores 3/5 rather than 3/3). This is the
    standard convention, and it keeps systems comparable.

    Ceiling caveat: if a query only has 2 relevant articles, precision@5
    can never exceed 2/5 = 0.4, even for a perfect system. Compare systems
    against each other, not against 1.0.
    """
    relevant = relevant_ids(relevance)
    hits = sum(1 for doc_id in ranked_ids[:k] if doc_id in relevant)
    return hits / k


def recall_at_k(ranked_ids: list, relevance: dict, k: int) -> float:
    """
    Of ALL the relevant articles that exist, what fraction showed up in
    the top k?

        recall@k = (# relevant in top k) / (# relevant in total)

    Returns 0.0 for a query with no relevant ids at all (instead of
    dividing by zero). run_evals.py rejects such queries up front, so this
    is just a safety net.

    Recall matters most in RAG: the LLM can only use passages the retriever
    handed it, so a relevant document missing from the top k is lost for
    good, no matter how smart the generator is.
    """
    relevant = relevant_ids(relevance)
    if not relevant:
        return 0.0
    hits = sum(1 for doc_id in ranked_ids[:k] if doc_id in relevant)
    return hits / len(relevant)


def reciprocal_rank(ranked_ids: list, relevance: dict) -> float:
    """
    1 / (rank of the FIRST relevant result), or 0.0 if none was returned.

        first relevant at rank 1 -> 1.0
        first relevant at rank 2 -> 0.5
        first relevant at rank 4 -> 0.25
        nothing relevant         -> 0.0

    The mean of this over all queries is MRR (Mean Reciprocal Rank) —
    computed in run_evals.py, not here, since "mean over queries" is
    aggregation, not scoring. It only looks at the first relevant hit, so
    it fits navigational/"I want THE answer" queries, and is blind to
    everything after that first hit.
    """
    relevant = relevant_ids(relevance)
    # enumerate(..., start=1) yields (1, first_item), (2, second_item), ...
    # — rank is 1-based, whereas list indexes are 0-based.
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def dcg_at_k(ranked_ids: list, relevance: dict, k: int) -> float:
    """
    Discounted Cumulative Gain: add up each result's grade, but discount
    it by how far down the list it sits.

        DCG@k = sum over ranks i = 1..k of  grade(i) / log2(i + 1)

    The discount 1/log2(i+1) is 1.0 at rank 1, 0.63 at rank 2, 0.5 at
    rank 3, 0.39 at rank 5, 0.30 at rank 10 — a gentle slope: later is
    worth less, but not worthless. We use the grade directly as the "gain"
    (the "linear gain" variant); some papers use 2^grade - 1 to reward
    top-grade documents more steeply — see "Further study" in the README.
    """
    total = 0.0
    for rank, doc_id in enumerate(ranked_ids[:k], start=1):
        grade = relevance.get(doc_id, 0)  # dict.get(key, default) — like TryGetValue with a fallback
        total += grade / math.log2(rank + 1)
    return total


def ndcg_at_k(ranked_ids: list, relevance: dict, k: int) -> float:
    """
    Normalized DCG: the system's DCG divided by the DCG of the IDEAL
    ranking for this query, so the score always lands in [0, 1].

        nDCG@k = DCG@k(system) / DCG@k(ideal)

    The ideal ranking = all the query's graded documents sorted by grade,
    best first (all the 2s, then the 1s). Normalizing is what lets us
    average across queries fairly: a query with five relevant documents
    has a much larger raw DCG than a query with one, and without dividing
    it out the "easy to score high" queries would dominate the mean.

    This is the only metric here that uses graded relevance, i.e. it knows
    that returning the grade-2 article first beats returning a grade-1
    article first. Returns 0.0 if the ideal DCG is 0 (no relevant docs).
    """
    ideal_ranking = sorted(relevance, key=lambda doc_id: relevance[doc_id], reverse=True)
    ideal_dcg = dcg_at_k(ideal_ranking, relevance, k)
    if ideal_dcg == 0.0:
        return 0.0
    return dcg_at_k(ranked_ids, relevance, k) / ideal_dcg


# ---------------------------------------------------------------------------
# Self-test. Run with:  .venv/bin/python evals/metrics.py
#
# Each expected value below is computed BY HAND in the comments, so if you
# ever doubt a formula you can redo the arithmetic yourself. Plain `assert`
# is Python's lightweight test statement — it raises AssertionError if the
# condition is False (a real project would use pytest, which builds on the
# same asserts). math.isclose avoids comparing floats with == (0.1+0.2 !=
# 0.3 in floating point, in Python exactly as in C#).
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Ground truth: "a" is the best answer (grade 2), "b" and "c" are useful (grade 1).
    truth = {"a": 2, "b": 1, "c": 1}
    # The system returned: x (irrelevant), a, y (irrelevant), b, z (irrelevant)
    ranking = ["x", "a", "y", "b", "z"]

    # Relevant ids in top 5 = {a, b} = 2 of 3 total relevant.
    assert math.isclose(precision_at_k(ranking, truth, 5), 2 / 5)
    assert math.isclose(recall_at_k(ranking, truth, 5), 2 / 3)
    # In the top 1 we only saw "x" -> nothing relevant.
    assert hit_at_k(ranking, truth, 1) == 0.0
    assert hit_at_k(ranking, truth, 2) == 1.0
    # First relevant result ("a") is at rank 2 -> 1/2.
    assert math.isclose(reciprocal_rank(ranking, truth), 0.5)

    # DCG@5: rank2 "a" grade 2 -> 2/log2(3) ; rank4 "b" grade 1 -> 1/log2(5)
    expected_dcg = 2 / math.log2(3) + 1 / math.log2(5)
    assert math.isclose(dcg_at_k(ranking, truth, 5), expected_dcg)
    # Ideal order is a, b, c -> 2/log2(2) + 1/log2(3) + 1/log2(4)
    ideal_dcg = 2 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)
    assert math.isclose(ndcg_at_k(ranking, truth, 5), expected_dcg / ideal_dcg)
    # A perfect ranking must score exactly 1.0.
    assert math.isclose(ndcg_at_k(["a", "b", "c"], truth, 5), 1.0)

    print("All metric self-tests passed.")
