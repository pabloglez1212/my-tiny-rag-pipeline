"""
Hand-computed checks for every fusion algorithm. Run from the project root:

    .venv/bin/python src/fusion/selftest.py

Every expected number below comes from the "Worked example" in the matching
class docstring in fusion_algorithms.py, so you can redo the arithmetic by
hand. Plain `assert` is Python's lightweight test statement (a real project
would use pytest, which is built on the same asserts); math.isclose compares
floats with a tolerance, because == on floats is unreliable in Python
exactly as in C# (0.1 + 0.2 != 0.3).
"""

import math
import sys
from pathlib import Path

# This file lives in src/fusion/, one level BELOW src/ — add src/ to the
# module search path so `from fusion.fusion_algorithms import ...` resolves
# the same way it does for the scripts that live directly in src/.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fusion.fusion_algorithms import (  # noqa: E402
    FUSION_ALGORITHMS,
    CombMNZFusion,
    IntentWeightedFusion,
    MinMaxFusion,
    ReciprocalRankFusion,
    WeightedRRF,
    ZScoreFusion,
    get_fusion_algorithm,
)


def hit(doc_id: str, score: float, rank: int) -> dict:
    """One result in the shape the algorithms expect (see fusion_algorithms.py's module docstring)."""
    return {"id": doc_id, "score": score, "rank": rank}


def scores_of(fused: list) -> dict:
    """{id: fused_score} — lets the asserts below ignore ordering details."""
    return {r["id"]: r["fused_score"] for r in fused}


def order_of(fused: list) -> list:
    return [r["id"] for r in fused]


# The two-list example used in the MinMax / CombMNZ docstrings.
BM25 = [hit("A", 9.0, 1), hit("B", 3.0, 2), hit("C", 1.0, 3)]
VECTOR = [hit("B", 0.82, 1), hit("C", 0.80, 2)]

# --- Weighted RRF (docstring example: A is BM25 rank 1 only; B is BM25 rank 5 + vector rank 1) ---
bm25_ab = [hit("A", 5.0, 1), hit("x", 4.0, 2), hit("y", 3.0, 3), hit("z", 2.0, 4), hit("B", 1.0, 5)]
vector_b = [hit("B", 0.9, 1)]
s = scores_of(WeightedRRF(weights=(2, 1), k=60).fuse([bm25_ab, vector_b]))
assert math.isclose(s["A"], 2 / 61)
assert math.isclose(s["B"], 2 / 65 + 1 / 61)  # B beats A despite A topping BM25
assert s["B"] > s["A"]
# Equal weights must reproduce plain RRF's arithmetic: 1/(k+rank) summed.
s = scores_of(WeightedRRF(weights=(1, 1)).fuse([bm25_ab, vector_b]))
assert math.isclose(s["B"], 1 / 65 + 1 / 61)

# --- Min-max: A=1.0, B=1.25, C=0.0 ---
fused = MinMaxFusion().fuse([BM25, VECTOR])
s = scores_of(fused)
assert math.isclose(s["A"], 1.0) and math.isclose(s["B"], 1.25) and math.isclose(s["C"], 0.0)
assert order_of(fused) == ["B", "A", "C"]
# Weights are applied: weighting BM25 x3 flips the winner to A (3.0 vs 3*0.25 + 1.0 = 1.75).
assert order_of(MinMaxFusion(weights=(3, 1)).fuse([BM25, VECTOR]))[0] == "A"

# --- Z-score. BM25 scores [9,3,1]: mean 13/3, population std sqrt(104/9) ---
mean, std = 13 / 3, math.sqrt(104 / 9)
z_a, z_b, z_c = (9 - mean) / std, (3 - mean) / std, (1 - mean) / std
assert math.isclose(z_a, 1.373, abs_tol=1e-3) and math.isclose(z_b, -0.392, abs_tol=1e-3)
# Vector [0.82, 0.80] -> z = +1 / -1 exactly (two points sit one std either side of the mean).
# A is ABSENT from the vector list -> gets that list's minimum z (-1).
s = scores_of(ZScoreFusion().fuse([BM25, VECTOR]))
assert math.isclose(s["A"], z_a + -1.0)
assert math.isclose(s["B"], z_b + 1.0)
assert math.isclose(s["C"], z_c + -1.0)
assert order_of(ZScoreFusion().fuse([BM25, VECTOR])) == ["B", "A", "C"]

# --- CombMNZ: A = 1.0*1, B = 1.25*2, C = 0.0*2 ---
s = scores_of(CombMNZFusion().fuse([BM25, VECTOR]))
assert math.isclose(s["A"], 1.0) and math.isclose(s["B"], 2.5) and math.isclose(s["C"], 0.0)

# --- Intent-weighted: navigational uses (2,1); unknown/None falls back to equal weights ---
nav = scores_of(IntentWeightedFusion().fuse([bm25_ab, vector_b], intent="navigational"))
assert math.isclose(nav["A"], 2 / 61) and math.isclose(nav["B"], 2 / 65 + 1 / 61)
exp = scores_of(IntentWeightedFusion().fuse([bm25_ab, vector_b], intent="exploratory"))  # (1, 2): vector counts double
assert math.isclose(exp["B"], 1 / 65 + 2 / 61)
for odd_intent in (None, "something_new"):
    got = scores_of(IntentWeightedFusion().fuse([bm25_ab, vector_b], intent=odd_intent))
    assert math.isclose(got["B"], 1 / 65 + 1 / 61)
assert IntentWeightedFusion.needs_intent and not WeightedRRF.needs_intent

# --- Edge cases ---
# One-result list: max == min -> min-max gives 1.0, z-score gives 0.0 (no division by zero).
assert scores_of(MinMaxFusion().fuse([[hit("A", 5.0, 1)], []])) == {"A": 1.0}
assert scores_of(ZScoreFusion().fuse([[hit("A", 5.0, 1)], []])) == {"A": 0.0}
# All-tied scores behave the same way.
assert scores_of(MinMaxFusion().fuse([[hit("A", 2.0, 1), hit("B", 2.0, 2)], []])) == {"A": 1.0, "B": 1.0}
# Both lists empty -> empty result, no crash.
for name in FUSION_ALGORITHMS:
    if name != "rrf":  # rrf is exercised below (it imports the heavy search stack)
        assert get_fusion_algorithm(name).fuse([[], []]) == []
# Wrong number of weights is rejected rather than silently truncated by zip().
try:
    WeightedRRF(weights=(1, 1, 1)).fuse([BM25, VECTOR])
    raise SystemExit("expected ValueError for mismatched weights")
except ValueError:
    pass
# Unknown algorithm name lists the valid ones.
try:
    get_fusion_algorithm("nope")
    raise SystemExit("expected ValueError for unknown algorithm")
except ValueError as error:
    assert "weighted_rrf" in str(error)
# Extra display fields (text, ...) ride along from the first list that has the id.
carried = MinMaxFusion().fuse([[{"id": "A", "score": 1.0, "rank": 1, "text": "hello"}], []])
assert carried[0]["text"] == "hello"

# --- RRF adapter: must match the original function and expose fused_score ---
rrf = ReciprocalRankFusion().fuse([bm25_ab, vector_b])
for r in rrf:
    assert r["fused_score"] == r["rrf_score"]
assert math.isclose(scores_of(rrf)["B"], 1 / 65 + 1 / 61)

print(f"All fusion self-tests passed ({len(FUSION_ALGORITHMS)} algorithms registered).")
