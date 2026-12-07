"""
Dimensionality reduction with PCA, written from scratch so you can read how
it works — plus two experiments on OUR data:

    1. How many of the 384 dimensions do our vectors really use?
    2. Does shrinking the vectors first help or hurt clustering?

Run from the project root:

    .venv/bin/python src/clustering/dimensionality.py

Read src/clustering/README.md section 5 for the theory (what "unsupervised"
means, what PCA does geometrically, and its limits). This file is the code.

------------------------------------------------------------------------
Why PCA is called UNSUPERVISED
------------------------------------------------------------------------
PCA looks only at the data matrix X (the vectors). It is never given labels,
themes or "right answers": it just asks "along which directions do these
points spread out the most?". Compare:
    supervised   — learns from (input, correct answer) pairs, e.g. a spam
                   classifier trained on emails labelled spam/not-spam.
    unsupervised — finds structure with no answers given: PCA, t-SNE,
                   k-means and the other clustering algorithms.
A consequence worth remembering: "most spread" is not the same as "most
useful for telling topics apart". PCA can't know which differences matter to
you; it keeps whatever varies the most.

------------------------------------------------------------------------
What PCA does, in four steps (see pca_fit)
------------------------------------------------------------------------
    1. CENTER: subtract the mean vector, so the cloud of points is centred on
       the origin. (Spread is measured around the middle.)
    2. FIND DIRECTIONS: find the direction in which the centred cloud is most
       spread out (component 1); then the most-spread direction PERPENDICULAR
       to that (component 2); and so on. These directions are the "principal
       components". We get them from the SVD (Singular Value Decomposition)
       of the centred matrix, a standard linear-algebra routine.
    3. MEASURE: each component's share of the total spread is its
       "explained variance ratio". They sum to 1 across all components.
    4. PROJECT: to reduce to d dimensions, describe every point by its
       coordinates along only the first d components.

Python note for C# readers: `np.linalg.svd` returns THREE arrays; `U, S, Vt =
...` unpacks them, as C# tuple deconstruction does `var (u, s, vt) = ...`.
"""

import sys
from pathlib import Path

# This file is one folder below src/: put src/ on the module search path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from clustering.clustering_algorithms import get_clustering_algorithm  # noqa: E402
from clustering.clustering_metrics import external_metrics, internal_metrics  # noqa: E402
from clustering.data import load_article_vectors, load_chunk_vectors, load_themes  # noqa: E402


def pca_fit(vectors: np.ndarray, n_components: int | None = None) -> dict:
    """
    Fit PCA to `vectors` (n_points, n_dims) and return everything you need.

    Returns a dict:
        mean            (n_dims,)              the centre of the cloud (subtracted in step 1)
        components      (n_components, n_dims) the principal directions, as unit-length rows,
                                               most important first
        variances       (n_components,)        the variance (spread) along each direction
        variance_ratio  (n_components,)        each direction's share of the TOTAL variance;
                                               over ALL components these sum to 1
        n_points, n_dims

    How the numbers come out of the SVD. Let Xc be the centred data
    (n_points x n_dims). SVD factorises Xc = U @ diag(S) @ Vt. The rows of Vt
    are the principal directions (already unit length and mutually
    perpendicular), and S holds how stretched the data is along each:
        variance along direction i = S[i]**2 / (n_points - 1)
    (dividing by n-1, not n, is the usual "sample variance"; the choice
    doesn't change the RATIOS, which is what we report).

    At most min(n_points - 1, n_dims) components carry any variance: after
    centring, n points span at most n-1 dimensions. With 75 articles that
    means at most 74 real components, however many dimensions the vectors
    have — a fact worth knowing before asking for "PCA to 100 dimensions".

    Sign: SVD may return a direction or its exact opposite (both are equally
    valid: "along the diagonal" has no preferred arrow). To make results
    repeatable we flip each direction so its largest-magnitude entry is
    positive.
    """
    n_points, n_dims = vectors.shape
    mean = vectors.mean(axis=0)
    centered = vectors - mean  # step 1

    # step 2: SVD. full_matrices=False asks for the compact version (we only need
    # min(n_points, n_dims) directions, not a full square basis).
    _, singular_values, directions = np.linalg.svd(centered, full_matrices=False)

    variances = singular_values**2 / (n_points - 1)  # step 3
    variance_ratio = variances / variances.sum()

    # Make signs deterministic (see docstring).
    for i in range(len(directions)):
        if directions[i][np.abs(directions[i]).argmax()] < 0:
            directions[i] = -directions[i]

    if n_components is not None:
        directions = directions[:n_components]
        variances = variances[:n_components]
        variance_ratio = variance_ratio[:n_components]
    return {
        "mean": mean,
        "components": directions,
        "variances": variances,
        "variance_ratio": variance_ratio,
        "n_points": n_points,
        "n_dims": n_dims,
    }


def pca_transform(vectors: np.ndarray, fitted: dict) -> np.ndarray:
    """
    Step 4: project points onto the fitted directions.

    Subtract the SAME mean that was used when fitting, then take the dot
    product with each direction: the coordinate of a point along a unit
    direction is just its dot product with it. `@` with the transposed
    components does all points and all directions in one matrix multiply.
    Returns shape (n_points, n_components).
    """
    return (vectors - fitted["mean"]) @ fitted["components"].T


def components_for_variance(variance_ratio: np.ndarray, target: float) -> int:
    """
    The smallest number of components whose combined share of the variance
    reaches `target` (e.g. 0.8 = "keep 80% of the spread").

    np.cumsum gives the running total [r1, r1+r2, r1+r2+r3, ...];
    np.searchsorted(running_total, target) finds where it first reaches the
    target (index 0-based, so +1 turns it into a count).
    """
    running_total = np.cumsum(variance_ratio)
    return int(np.searchsorted(running_total, target) + 1)


def print_variance_report(name: str, vectors: np.ndarray) -> None:
    """Experiment 1: how many dimensions do these vectors really use?"""
    fitted = pca_fit(vectors)
    ratio = fitted["variance_ratio"]
    cumulative = np.cumsum(ratio)
    print(f"{name}: {fitted['n_points']} points x {fitted['n_dims']} dims  (at most {min(fitted['n_points'] - 1, fitted['n_dims'])} real components)")
    print("  first components, each one's share of the total variance:")
    print("    " + "  ".join(f"PC{i + 1}={ratio[i]:.1%}" for i in range(5)))
    print("  cumulative share kept if we keep the first d components:")
    for d in (2, 5, 10, 20, 50):
        if d <= len(ratio):
            print(f"    d={d:<3} keeps {cumulative[d - 1]:.1%}")
    print("  components needed to keep:  " + "   ".join(f"{int(t * 100)}% -> {components_for_variance(ratio, t)}" for t in (0.5, 0.8, 0.9)))
    print()


def print_dimension_sweep(vectors: np.ndarray, article_ids: list[str]) -> None:
    """
    Experiment 2: cluster after reducing to d dimensions, for several d.

    For each d we PCA-reduce (with our own pca_fit), then run k-means
    (K=13) with 5 different seeds and report the AVERAGE ARI and silhouette.
    Averaging over seeds matters: a single k-means run can be lucky or
    unlucky (see README section 9.2). `d = all` clusters the original 384
    dimensions for comparison. Scores are measured against the draft themes
    (themes.json), so they inherit that file's caveats.
    """
    themes = load_themes()
    truth = [themes[a] for a in article_ids]
    fitted = pca_fit(vectors)

    print("Does reducing dimensions first help k-means? (articles, K=13, mean of 5 seeds)")
    print(f"  {'dims':>6}{'variance kept':>15}{'mean ARI':>10}{'min ARI':>9}{'max ARI':>9}{'silhouette':>12}")
    for d in (2, 3, 5, 10, 20, 50, None):
        if d is None:
            reduced, kept, label = vectors, 1.0, "all"
        else:
            reduced = pca_transform(vectors, pca_fit(vectors, d))
            kept = float(fitted["variance_ratio"][:d].sum())
            label = str(d)
        aris, silhouettes = [], []
        for seed in range(5):
            labels = get_clustering_algorithm("kmeans", n_clusters=13, seed=seed).fit_predict(reduced)
            aris.append(external_metrics(truth, labels)["ari"])
            silhouettes.append(internal_metrics(reduced, labels, metric="euclidean")["silhouette"])
        print(f"  {label:>6}{kept:>15.1%}{np.mean(aris):>10.3f}{min(aris):>9.3f}{max(aris):>9.3f}{np.mean(silhouettes):>12.3f}")
    print("  Do NOT compare the silhouette column between rows: silhouette rises as dimensions fall for reasons unrelated to cluster")
    print("  quality (distances behave differently in different dimensionalities). Compare the ARI columns instead.")
    print()


if __name__ == "__main__":
    article_vectors, article_ids = load_article_vectors("fixed")
    chunk_vectors, _, _ = load_chunk_vectors("fixed", sample_size=3000)
    print_variance_report("articles", article_vectors)
    print_variance_report("chunks (3,000 sampled)", chunk_vectors)
    print_dimension_sweep(article_vectors, article_ids)
