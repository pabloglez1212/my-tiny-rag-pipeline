"""
How do you tell whether a clustering is any good? Clustering has no "right
answer" built in (it is UNSUPERVISED: nobody told the algorithm the
categories), so we use three families of checks. Read src/clustering/README.md
for the full explanation with examples; this file is the exact definitions.

1. INTERNAL metrics — use only the points and the cluster assignment.
   They measure geometry: are points close to their own cluster and far from
   the others? They cannot tell you whether the clusters are MEANINGFUL.
       silhouette (higher = better, range -1..1)
       Davies-Bouldin (LOWER = better, >= 0)
       Calinski-Harabasz (higher = better, no fixed upper limit)

2. EXTERNAL metrics — compare the clusters with known "true" groups (our
   draft themes in themes.json). They measure agreement with a human idea
   of the topics, which is only as good as that idea.
       ARI = Adjusted Rand Index (1 = identical grouping, ~0 = no better than
             random, can be slightly negative)
       NMI = Normalized Mutual Information (0..1, 1 = identical)
       purity (0..1, 1 = every cluster contains only one theme)

3. STABILITY — run the algorithm several times with different random seeds
   and see whether it keeps finding the same groups. A clustering that
   changes every run is not telling you anything real.

How NOISE (label -1, only from HDBSCAN) is handled — a deliberate choice:
  * Internal metrics: noise points are REMOVED before scoring (they don't
    belong to any cluster, so there is nothing to measure them against).
  * External metrics: noise is kept and treated as ONE extra group. That
    penalizes an algorithm that throws many points away, which is fair: an
    article left unassigned is an article not grouped with its theme.
  * Always read these metrics next to `noise_fraction`; a clustering that
    labels 60% of points as noise and groups the rest perfectly is not
    "perfect".
"""

import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)

NOISE = -1  # the label HDBSCAN gives to points that belong to no cluster


def n_clusters(labels) -> int:
    """Number of real clusters (the noise label -1 is not a cluster)."""
    return len(set(np.asarray(labels).tolist()) - {NOISE})


def noise_fraction(labels) -> float:
    """Fraction of points labelled noise (0.0 for algorithms that never emit noise)."""
    labels = np.asarray(labels)
    return float((labels == NOISE).mean())


def purity(true_labels, labels) -> float:
    """
    Purity: for each cluster, count the members that belong to that
    cluster's MOST COMMON true theme; add those counts up; divide by the
    number of points.

        purity = (1/N) * sum over clusters of  max over themes of |cluster ∩ theme|

    Example: cluster 0 holds [econ, econ, sports]; cluster 1 holds
    [sports, sports, sports]. Cluster 0's majority is econ (2 of 3);
    cluster 1's is sports (3 of 3). Purity = (2 + 3) / 6 = 0.83.

    Easy to read, but it has a flaw: it can be gamed by making MORE
    clusters. One cluster per point gives purity 1.0 while telling you
    nothing. That is why ARI and NMI (which account for the number of
    clusters) are reported beside it, and why purity should only be
    compared between clusterings with similar numbers of clusters.
    """
    true_labels = np.asarray(true_labels)
    labels = np.asarray(labels)
    majority_total = 0
    for cluster_id in np.unique(labels):  # includes the noise group (-1) as its own "cluster"
        members_true = true_labels[labels == cluster_id]
        # np.unique(..., return_counts=True) -> (distinct values, how many of each)
        _, counts = np.unique(members_true, return_counts=True)
        majority_total += counts.max()
    return float(majority_total / len(labels))


def internal_metrics(vectors: np.ndarray, labels, metric: str = "cosine") -> dict:
    """
    Silhouette, Davies-Bouldin and Calinski-Harabasz for one clustering.

    SILHOUETTE (the most useful of the three). For ONE point:
        a = its average distance to the other points in ITS OWN cluster
        b = its average distance to the points of the NEAREST OTHER cluster
        silhouette = (b - a) / max(a, b)
    Reading it: close to +1 means the point is much nearer its own cluster
    than any other (well placed); about 0 means it sits on the border between
    two clusters; negative means it is probably in the wrong cluster. The
    reported number is the average over all points. Rough rule of thumb:
    above 0.5 is strong structure, 0.25–0.5 is reasonable, below 0.25 is
    weak — but embeddings of related topics rarely look cleanly separated, so
    don't expect high values; use it to COMPARE settings, not to grade them.
    `metric="cosine"` measures distance as 1 - cosine similarity, matching
    how we compare embeddings everywhere else.

    DAVIES-BOULDIN (lower is better): for each cluster, find the other
    cluster it is most "confused" with (the ratio of the two clusters' sizes
    to the distance between their centers), then average those worst-case
    ratios. 0 would be perfectly compact, perfectly separated clusters.

    CALINSKI-HARABASZ (higher is better): the ratio of how spread out the
    cluster CENTERS are from each other to how spread out the points are
    WITHIN their clusters. Unlike the other two it grows as you add clusters,
    so it is mainly useful for comparing runs with the same K.

    Davies-Bouldin and Calinski-Harabasz use ordinary Euclidean distance (for
    our unit-length vectors this ranks pairs the same way cosine does).

    Returns NaN (not a number) for each metric when it is undefined: it needs
    at least 2 clusters, and fewer clusters than points. Noise points are
    removed first (see the module docstring).
    """
    vectors = np.asarray(vectors)
    labels = np.asarray(labels)
    keep = labels != NOISE  # boolean mask: True for every real-cluster point
    vectors, labels = vectors[keep], labels[keep]

    distinct = len(np.unique(labels))
    if distinct < 2 or distinct > len(labels) - 1:
        return {"silhouette": float("nan"), "davies_bouldin": float("nan"), "calinski_harabasz": float("nan")}
    return {
        "silhouette": float(silhouette_score(vectors, labels, metric=metric)),
        "davies_bouldin": float(davies_bouldin_score(vectors, labels)),
        "calinski_harabasz": float(calinski_harabasz_score(vectors, labels)),
    }


def external_metrics(true_labels, labels) -> dict:
    """
    Agreement between the found clusters and the known themes.

    ARI — ADJUSTED RAND INDEX. Look at every PAIR of points. A pair is
    "together" in a grouping if both points share a group. The (plain) Rand
    index is the fraction of pairs on which the two groupings AGREE (both
    say together, or both say apart). It is "adjusted" by subtracting the
    agreement you would get from random groupings of the same sizes, so:
        1.0  identical groupings (cluster NAMES don't matter, only who is
             with whom, so relabeling 0<->1 changes nothing)
        0.0  no better than random
        <0   worse than random (e.g. [0,0,1,1] vs [0,1,0,1] = -0.5)
    Worked example: truth = {A,B | C,D}; found = {A,B,C | D}.
      Count the pairs of points that are "together" (6 pairs in total):
        together in truth: AB, CD            (2 pairs)
        together in found: AB, AC, BC        (3 pairs)
        together in BOTH:  AB                (1 pair)
      If the two groupings were unrelated, we would EXPECT about
      2 * 3 / 6 = 1 pair to be together in both just by chance. We got 1.
      ARI = (observed - expected) / (maximum possible - expected)
          = (1 - 1) / (2.5 - 1) = 0.0
      So even though the found grouping looks "close", it is exactly as good
      as chance by this measure: ARI is a harsh judge on tiny examples.

    NMI — NORMALIZED MUTUAL INFORMATION. "How many bits of information does
    knowing a point's cluster give you about its theme?", scaled to 0..1.
    Like ARI it ignores cluster names. It is more forgiving than ARI when a
    theme is split into several sub-clusters (the sub-clusters still tell
    you the theme) — and so it tends to read higher than ARI.

    PURITY — see purity(). Reported alongside, with its caveat.
    """
    return {
        "ari": float(adjusted_rand_score(true_labels, labels)),
        "nmi": float(normalized_mutual_info_score(true_labels, labels)),
        "purity": purity(true_labels, labels),
    }


def stability(make_algorithm, vectors: np.ndarray, seeds: list[int]) -> dict:
    """
    How much does the answer change when only the random seed changes?

    Runs the algorithm once per seed, then computes the ARI between EVERY
    pair of runs. Returns {"mean_ari": ..., "min_ari": ...}: 1.0 means every
    seed gave the same grouping; lower means the result depends on luck.

    `make_algorithm` is a function that takes a seed and returns a fresh
    algorithm — like a C# `Func<int, IClusteringAlgorithm>` factory:
        stability(lambda seed: KMeansSklearn(n_clusters=13, seed=seed), vectors, [0, 1, 2])

    Deterministic algorithms (agglomerative, HDBSCAN) give identical runs by
    construction, so their stability is trivially 1.0 — the check is
    meaningful only for algorithms that use randomness (k-means, GMM).
    """
    runs = [make_algorithm(seed).fit_predict(vectors) for seed in seeds]
    pairwise = []
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            pairwise.append(adjusted_rand_score(runs[i], runs[j]))
    if not pairwise:
        return {"mean_ari": 1.0, "min_ari": 1.0}
    return {"mean_ari": float(np.mean(pairwise)), "min_ari": float(np.min(pairwise))}
