"""
Hand-computed checks for personalization. Run from the project root:

    .venv/bin/python src/personalization/selftest.py

Every expected number below is worked out in a comment so you can redo the
arithmetic. The recommenders are tested on TINY invented catalogs (3-5
articles, 2-D vectors) where the right answer can be computed by hand; the
simulation is tested on the real catalog. (`assert` raises an error when its
condition is False; math.isclose compares floats with a tolerance.)
"""

import math
import sys
from pathlib import Path

# This file is one folder below src/: put src/ on the module search path (and evals/ for the metrics).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "evals"))

import numpy as np  # noqa: E402

from clustering.data import load_themes  # noqa: E402
from personalization.personalized_search import min_max, rerank  # noqa: E402
from personalization.recommenders import (  # noqa: E402
    RECOMMENDERS,
    Catalog,
    ContentProfileRecommender,
    HybridRecommender,
    ItemKNNRecommender,
    PopularityRecommender,
    SVDRecommender,
    UserKNNRecommender,
    because_you_read,
    build_profile,
    get_recommender,
    load_catalog,
    similar_by_content,
)
from personalization.run_personalization import score_one  # noqa: E402
from personalization.simulation import PERSONAS, simulate_world, split_history  # noqa: E402


def toy_catalog(vectors: dict) -> Catalog:
    """A small invented catalog: {article_id: vector}. Vectors need not be 384-D here."""
    ids = list(vectors)
    return Catalog(ids, np.array([vectors[i] for i in ids], dtype=float), {a: i for i, a in enumerate(ids)})


# --- build_profile: weighted average of read vectors, rescaled to length 1 ---
reads = np.array([[1.0, 0.0], [0.0, 1.0]])  # a = (1,0) read first, b = (0,1) read last (newest)
# no decay: (0.5, 0.5)·... -> sum (1,1) -> normalised (0.7071, 0.7071)
assert np.allclose(build_profile(reads), [1 / math.sqrt(2), 1 / math.sqrt(2)])
# half_life = 1: weights a = 0.5 ** 1 = 0.5, b = 0.5 ** 0 = 1.0 -> sum (0.5, 1.0), length sqrt(1.25)
assert np.allclose(build_profile(reads, half_life=1), np.array([0.5, 1.0]) / math.sqrt(1.25))
assert np.allclose(build_profile(np.zeros((0, 2))), [0.0, 0.0])  # empty history: no profile

# --- min_max rescaling, and its constant-list edge case ---
assert min_max([3.0, 1.0, 2.0]) == [1.0, 0.0, 0.5]
assert min_max([5.0, 5.0]) == [1.0, 1.0] and min_max([]) == []

# --- personalized re-ranking: the lambda dial decides who wins when relevance and taste disagree ---
# X=(1,0), Y=(0,1); the reader read H=(0.6,0.8) -> profile = H.
# Raw affinity: X . H = 0.6, Y . H = 0.8 -> min-max -> X 0, Y 1.   Raw search scores X 1.0, Y 0.0 -> relevance X 1, Y 0.
toy = toy_catalog({"X": [1.0, 0.0], "Y": [0.0, 1.0], "H": [0.6, 0.8]})
pool = [{"id": "X", "fused_score": 1.0}, {"id": "Y", "fused_score": 0.0}]
first = lambda lam: rerank(pool, ["H"], toy, personalization=lam)[0]["id"]  # noqa: E731
assert first(0.0) == "X" and first(0.4) == "X"  # relevance wins: X = 0.6, Y = 0.4 at lambda 0.4
tie = rerank(pool, ["H"], toy, personalization=0.5)
assert math.isclose(tie[0]["final_score"], 0.5) and math.isclose(tie[1]["final_score"], 0.5)  # exact tie at 0.5
assert first(0.6) == "Y"  # taste wins: Y = 0.6, X = 0.4
assert [r["id"] for r in rerank(pool, [], toy, personalization=0.9)] == ["X", "Y"]  # no history -> search order kept
moved = rerank(pool, ["H"], toy, personalization=0.9)
assert moved[0]["id"] == "Y" and moved[0]["original_rank"] == 2 and moved[0]["because"] == ["H"]

# --- popularity / item-kNN / user-kNN on the worked example from the docstrings ---
# u1 read {A,B}, u2 read {A,B}, u3 read {A,C}.   Columns of R: A=(1,1,1) B=(1,1,0) C=(0,0,1)
abc = toy_catalog({"A": [1, 0, 0], "B": [0, 1, 0], "C": [0, 0, 1]})
histories = {"u1": ["A", "B"], "u2": ["A", "B"], "u3": ["A", "C"]}
assert PopularityRecommender().fit(histories, abc).score_items([]).tolist() == [3.0, 2.0, 1.0]

item_knn = ItemKNNRecommender().fit(histories, abc)
# sim(A,B) = 2 / (sqrt(3) sqrt(2)) = 0.8165    sim(A,C) = 1 / (sqrt(3) * 1) = 0.5774    sim(B,C) = 0
assert math.isclose(item_knn.item_similarity[0, 1], 2 / math.sqrt(6)) and math.isclose(item_knn.item_similarity[0, 2], 1 / math.sqrt(3))
assert item_knn.item_similarity[1, 2] == 0.0 and item_knn.item_similarity[0, 0] == 0.0  # B,C never co-read; diagonal zeroed
ranked = item_knn.recommend(["A"], k=None)
assert [a for a, _ in ranked] == ["B", "C"] and math.isclose(ranked[0][1], 2 / math.sqrt(6))
assert [a for a, _ in item_knn.similar_to("A", k=5)] == ["B", "C"]

user_knn = UserKNNRecommender().fit(histories, abc)
# reader history (1,0,0): cosine to u1 (1,1,0) = 1/sqrt(2) = 0.7071, same for u2 and u3 (1,0,1).
# score(B) = 0.7071 (u1) + 0.7071 (u2) = 1.4142;   score(C) = 0.7071 (u3)
scores = user_knn.score_items(["A"])
assert np.allclose(scores, [3 / math.sqrt(2), 2 / math.sqrt(2), 1 / math.sqrt(2)])  # A scores highest but is masked as already read
assert [a for a, _ in user_knn.recommend(["A"], k=None)] == ["B", "C"]
# Excluding the reader themself. Reader history (1,0,1) IS user u3's own row.
#   cosine to u1 (1,1,0) = 1/(sqrt2*sqrt2) = 0.5;  to u2 (1,1,0) = 0.5;  to u3 (1,0,1) = 1.0 (themself)
#   with u3 excluded:    score A = 0.5+0.5 = 1.0,  B = 0.5+0.5 = 1.0,  C = 0 (neither neighbour read C)
#   without exclusion:   score A = 2.0,            B = 1.0,            C = 1.0 (u3's own vote for their own reads)
assert np.allclose(user_knn.score_items(["A", "C"], user_id="u3"), [1.0, 1.0, 0.0])
assert np.allclose(user_knn.score_items(["A", "C"], user_id=None), [2.0, 1.0, 1.0])

# --- SVD fold-in on two perfectly separated taste groups ---
# users read {A,B} or {C,D}. Rank-2 factors are (1,1,0,0)/sqrt2 and (0,0,1,1)/sqrt2 (up to sign).
# history [A] -> taste = (1/sqrt2, 0) -> score = (0.5, 0.5, 0, 0): B gets 0.5, C and D get 0.
abcd = toy_catalog({"A": [1, 0, 0, 0], "B": [0, 1, 0, 0], "C": [0, 0, 1, 0], "D": [0, 0, 0, 1]})
two_groups = {"u1": ["A", "B"], "u2": ["A", "B"], "u3": ["C", "D"], "u4": ["C", "D"]}
svd_scores = SVDRecommender(rank=2).fit(two_groups, abcd).score_items(["A"])
assert np.allclose(svd_scores, [0.5, 0.5, 0.0, 0.0], atol=1e-9)

# --- content recommender, explanations, "more like this" ---
five = toy_catalog({"A": [1.0, 0.0], "B": [0.8, 0.6], "C": [0.0, 1.0], "D": [0.1, 0.995], "E": [0.9, 0.436]})
content = ContentProfileRecommender().fit({"u1": ["A"], "u2": ["C"]}, five)
assert [a for a, _ in content.recommend(["A"], k=None)][:2] == ["E", "B"]  # nearest to A=(1,0): E (0.9), B (0.8), then D, C
assert because_you_read("B", ["C", "A"], five, k=1) == ["A"]  # B resembles A (0.8) more than C (0.6)
assert similar_by_content("A", five, k=2)[0][0] == "E"
# a reader with no history has no profile: content falls back to popularity (A and C each read once; ties keep catalog order)
assert content.recommend([], k=2)[0][0] == "A"

# --- hybrid: a component with no information abstains ---
# D and E were never read by anyone, so item_knn scores every candidate 0 -> it abstains and the
# hybrid ranking must equal the content ranking exactly.
train = {"u1": ["A", "B"], "u2": ["A", "B"], "u3": ["C", "A"]}
hybrid = HybridRecommender([ContentProfileRecommender(), ItemKNNRecommender()]).fit(train, five)
solo = ContentProfileRecommender().fit(train, five)
assert [a for a, _ in hybrid.recommend(["A"], k=None, candidates=["D", "E"])] == [a for a, _ in solo.recommend(["A"], k=None, candidates=["D", "E"])]
# and with real signal from both, the fused list covers every candidate
assert {a for a, _ in hybrid.recommend(["A"], k=None)} == {"B", "C", "D", "E"}

# --- registry ---
assert set(RECOMMENDERS) == {"random", "popularity", "content", "item_knn", "user_knn", "svd", "hybrid"}
assert isinstance(get_recommender("content", half_life=3), ContentProfileRecommender)
try:
    get_recommender("nope")
    raise SystemExit("expected ValueError for an unknown recommender")
except ValueError as error:
    assert "item_knn" in str(error)

# --- per-reader metrics (borrowed from evals/metrics.py): test item "a" ranked 2nd ---
scored = score_one(["x", "a", "y"], ["a"], 3)
assert scored["hit"] == 1.0 and scored["recall"] == 1.0 and math.isclose(scored["mrr"], 0.5)

# --- the simulation ---
catalog = load_catalog()
assert len(catalog.item_ids) == 75 and np.allclose(np.linalg.norm(catalog.vectors, axis=1), 1.0)
themes = load_themes()
world = simulate_world(catalog.item_ids, themes, seed=0)
again = simulate_world(catalog.item_ids, themes, seed=0)
other = simulate_world(catalog.item_ids, themes, seed=1)
assert [u.history for u in world.users] == [u.history for u in again.users]  # same seed -> identical world
assert [u.history for u in world.users] != [u.history for u in other.users]  # different seed -> different world
assert len(world.users) == 8 * 20 and len({u.persona for u in world.users}) == len(PERSONAS)
assert all(len(u.history) == 14 and len(set(u.history)) == 14 for u in world.users)  # 14 reads, never the same article twice
assert all(math.isclose(u.interests.sum(), 1.0) for u in world.users)
assert math.isclose(sum(world.item_popularity.values()), 1.0)
train_part, test_part = split_history(world.users[0], 3)
assert train_part + test_part == world.users[0].history and len(test_part) == 3  # the TEST reads are the LAST three (time split)
# Readers follow their persona: ~90% of a non-drifting reader's early reads fall inside the persona's themes.
for persona in ("macro_watcher", "tech_builder"):
    steady = [u for u in world.users if u.persona == persona and not u.drifted]
    share = np.mean([np.mean([themes[a] in PERSONAS[persona] for a in u.history[:8]]) for u in steady])
    assert share > 0.8, (persona, share)

print(f"All personalization self-tests passed ({len(RECOMMENDERS)} recommenders registered).")
