"""
Hand-computed checks for the clustering code. Run from the project root:

    .venv/bin/python src/clustering/selftest.py

Every expected number is worked out in a comment so you can redo the
arithmetic yourself. (`assert` = raise an error if the condition is False;
math.isclose compares floats with a tolerance, because == is unreliable on
floating-point numbers in Python exactly as in C#.)
"""

import math
import sys
from pathlib import Path

# This file is one folder below src/: add src/ to the module search path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

from clustering.cluster_labels import describe_clusters, top_terms_per_cluster  # noqa: E402
from clustering.clustering_algorithms import (  # noqa: E402
    CLUSTERING_ALGORITHMS,
    KMeansScratch,
    get_clustering_algorithm,
    kmeans_plus_plus_init,
    squared_distances,
)
from clustering.clustering_metrics import (  # noqa: E402
    external_metrics,
    internal_metrics,
    n_clusters,
    noise_fraction,
    purity,
    stability,
)
from clustering.data import load_article_vectors, load_themes  # noqa: E402
from clustering.dimensionality import components_for_variance, pca_fit, pca_transform  # noqa: E402

# --- squared_distances: ||p - c||^2 for every (point, center) pair ---
# points (0,0) and (3,4); one center at (0,0): distances^2 = 0 and 3^2+4^2 = 25.
d2 = squared_distances(np.array([[0.0, 0.0], [3.0, 4.0]]), np.array([[0.0, 0.0]]))
assert d2.shape == (2, 1) and math.isclose(d2[0, 0], 0.0) and math.isclose(d2[1, 0], 25.0)

# --- k-means from scratch on two obvious blobs ---
# blob A: (0,0) (0,1) (1,0)    blob B: (10,10) (10,11) (11,10)
# centers: A -> (1/3, 1/3), B -> (31/3, 31/3).
# Within blob A: dist^2 to center = 2/9, 5/9, 5/9 -> sum 12/9 = 4/3. Same for B.
# Total inertia = 8/3 = 2.6667.
blobs = np.array([[0, 0], [0, 1], [1, 0], [10, 10], [10, 11], [11, 10]], dtype=float)
km = KMeansScratch(n_clusters=2, seed=0)
labels = km.fit_predict(blobs)
assert labels[0] == labels[1] == labels[2] and labels[3] == labels[4] == labels[5] and labels[0] != labels[3]
assert math.isclose(km.inertia_, 8 / 3)
centers_sorted = km.centers_[np.argsort(km.centers_[:, 0])]  # order the two centers left-to-right
assert np.allclose(centers_sorted, [[1 / 3, 1 / 3], [31 / 3, 31 / 3]])

# --- k-means++ picks K distinct, existing data points ---
chosen = kmeans_plus_plus_init(blobs, 2, np.random.default_rng(0))
assert chosen.shape == (2, 2) and all(any(np.array_equal(c, p) for p in blobs) for c in chosen)

# --- purity ---
# clusters [0,0,0,1,1,1], themes [a,a,b,b,b,a]: cluster 0's majority is a (2),
# cluster 1's majority is b (2) -> (2 + 2) / 6.
assert math.isclose(purity(list("aabbba"), [0, 0, 0, 1, 1, 1]), 4 / 6)

# --- ARI: identical grouping = 1 (even with renamed clusters); [0,0,1,1] vs [0,1,0,1] = -0.5 ---
assert math.isclose(external_metrics(["x", "x", "y", "y"], [1, 1, 0, 0])["ari"], 1.0)
assert math.isclose(adjusted_rand_score([0, 0, 1, 1], [0, 1, 0, 1]), -0.5)
# worked example in clustering_metrics.py: truth {A,B|C,D} vs found {A,B,C|D}: observed 1 pair, expected 2*3/6 = 1 -> ARI = 0
assert math.isclose(adjusted_rand_score([0, 0, 1, 1], [0, 0, 0, 1]), 0.0, abs_tol=1e-12)
assert math.isclose(external_metrics(["x", "x", "y", "y"], [0, 0, 1, 1])["nmi"], 1.0)

# --- silhouette, by hand, with Euclidean distance on a line ---
# cluster 0: A=(0,0) B=(1,0)   cluster 1: C=(10,0) D=(11,0)
# A: a = 1 (to B); b = mean(10, 11) = 10.5 -> s = (10.5-1)/10.5
# B: a = 1;        b = mean(9, 10)  = 9.5  -> s = (9.5-1)/9.5
# C: a = 1;        b = mean(10, 9)  = 9.5  -> same as B;  D: same as A.
line = np.array([[0, 0], [1, 0], [10, 0], [11, 0]], dtype=float)
expected = (2 * (1 - 1 / 10.5) + 2 * (1 - 1 / 9.5)) / 4
got = internal_metrics(line, [0, 0, 1, 1], metric="euclidean")
assert math.isclose(got["silhouette"], expected), (got, expected)
assert got["davies_bouldin"] < 0.2 and got["calinski_harabasz"] > 100  # tight, far-apart clusters

# --- internal metrics are undefined (NaN) for a single cluster ---
assert math.isnan(internal_metrics(line, [0, 0, 0, 0])["silhouette"])

# --- noise handling: label -1 is not a cluster, and is removed for internal metrics ---
noisy = [0, 0, 1, -1, -1, 1]
assert n_clusters(noisy) == 2 and math.isclose(noise_fraction(noisy), 2 / 6)

# --- every registered algorithm recovers two well-separated blobs perfectly ---
rng = np.random.default_rng(0)
two_blobs = np.vstack([rng.normal(0, 0.1, (20, 5)), rng.normal(5, 0.1, (20, 5))])
truth = [0] * 20 + [1] * 20
for name in CLUSTERING_ALGORITHMS:
    params = {"n_clusters": 2} if CLUSTERING_ALGORITHMS[name].needs_k else {"min_cluster_size": 5}
    found = get_clustering_algorithm(name, **params).fit_predict(two_blobs)
    assert math.isclose(adjusted_rand_score(truth, found), 1.0), (name, found)
# the from-scratch k-means and scikit-learn's agree
a = get_clustering_algorithm("kmeans_scratch", n_clusters=2).fit_predict(two_blobs)
b = get_clustering_algorithm("kmeans", n_clusters=2).fit_predict(two_blobs)
assert math.isclose(adjusted_rand_score(a, b), 1.0)

# --- stability: well-separated data gives the same answer for every seed ---
s = stability(lambda seed: get_clustering_algorithm("kmeans", n_clusters=2, seed=seed), two_blobs, [0, 1, 2])
assert math.isclose(s["mean_ari"], 1.0)

# --- cluster naming: the distinctive word wins ---
docs = [
    "inflation inflation prices inflation rates",
    "prices inflation rates",
    "galaxies telescope galaxies stars",
    "stars telescope galaxies",
    "football football goals football",
    "goals football match",
]
terms = top_terms_per_cluster(docs, [0, 0, 1, 1, 2, 2], n_terms=2)
assert terms[0][0] == "inflation" and terms[1][0] == "galaxies" and terms[2][0] == "football", terms

# --- describe_clusters: majority theme and share ---
rec = describe_clusters([0, 0, 0, 1], ["a1", "a2", "a3", "b1"], docs[:4], {"a1": "econ", "a2": "econ", "a3": "sports", "b1": "sports"})
big = rec[0]
assert big["size"] == 3 and big["majority_theme"] == "econ" and math.isclose(big["theme_share"], 2 / 3)

# --- data + themes: article vectors are unit length; every article has a theme ---
vectors, article_ids = load_article_vectors("fixed")
assert vectors.shape == (len(article_ids), 384) and len(article_ids) == 75
assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
themes = load_themes()
assert set(themes) == set(article_ids), "themes.json must cover every article exactly"

# --- PCA from scratch ---
# Points (2,0) (-2,0) (0,1) (0,-1): mean is the origin. Spread along x: (4+4)/(4-1) = 8/3;
# along y: (1+1)/(4-1) = 2/3. Shares of the total: (8/3)/(10/3) = 0.8 and 0.2.
# The first direction is the x axis, the second the y axis.
cross = np.array([[2.0, 0.0], [-2.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
fit = pca_fit(cross)
assert np.allclose(fit["variances"], [8 / 3, 2 / 3]) and np.allclose(fit["variance_ratio"], [0.8, 0.2])
assert np.allclose(fit["components"], [[1.0, 0.0], [0.0, 1.0]])
# Points on a diagonal line: ALL the spread is along (1,1)/sqrt(2); nothing along the other direction.
diagonal = pca_fit(np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]))
assert np.allclose(diagonal["variance_ratio"], [1.0, 0.0], atol=1e-12)
assert np.allclose(diagonal["components"][0], [1 / math.sqrt(2), 1 / math.sqrt(2)])
# components_for_variance: running totals of [0.5, 0.3, 0.2] are [0.5, 0.8, 1.0].
ratios = np.array([0.5, 0.3, 0.2])
assert components_for_variance(ratios, 0.5) == 1 and components_for_variance(ratios, 0.8) == 2 and components_for_variance(ratios, 0.81) == 3
# On the real article vectors our PCA agrees with scikit-learn's: same variance shares, same
# directions up to sign, and the projections match.
from sklearn.decomposition import PCA  # noqa: E402

mine = pca_fit(vectors, 10)
reference = PCA(n_components=10).fit(vectors)
assert np.allclose(mine["variance_ratio"], reference.explained_variance_ratio_, atol=1e-8)
assert np.allclose(np.abs(pca_transform(vectors, mine)), np.abs(reference.transform(vectors)), atol=1e-8)
assert np.allclose(mine["components"] @ mine["components"].T, np.eye(10), atol=1e-8)  # directions are perpendicular unit vectors
assert np.allclose(pca_transform(mine["mean"][None, :], mine), 0.0, atol=1e-10)  # the mean projects to the origin

print(f"All clustering self-tests passed ({len(CLUSTERING_ALGORITHMS)} algorithms registered).")
