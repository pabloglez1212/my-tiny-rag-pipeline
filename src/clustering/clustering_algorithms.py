"""
All the clustering algorithms behind one interface, so they can be swapped
by NAME exactly like the fusion algorithms (src/fusion/):

    algo = get_clustering_algorithm("kmeans", n_clusters=13)
    labels = algo.fit_predict(vectors)      # one integer per row of `vectors`

Read src/clustering/README.md first for the theory; this file is the code.

------------------------------------------------------------------------
The contract
------------------------------------------------------------------------
INPUT   `vectors`: float array, shape (n_points, n_dims) — one row per thing
        being clustered (an article or a chunk embedding).
OUTPUT  `labels`: integer array, shape (n_points,) — labels[i] is the
        cluster id of vectors[i]. Ids are arbitrary names (cluster 3 is not
        "bigger" or "better" than cluster 7). The special id -1 means
        "NOISE": the algorithm decided this point belongs to no cluster.
        Only HDBSCAN ever says that; the others force every point into a
        cluster.

Class attributes on every algorithm:
    name    — the string used on the command line / in the registry.
    needs_k — True if you must tell it how many clusters you want
              (k-means, agglomerative, GMM); False if it decides by itself
              (HDBSCAN).

Python notes for a C# reader:
  * `ABC` + `@abstractmethod` = abstract class + abstract method.
  * `self.x_` with a trailing underscore is scikit-learn's naming
    convention for "a value that exists only AFTER fit() has run" (e.g.
    centers_, inertia_) — a signal, not enforced by the language.
"""

import warnings
from abc import ABC, abstractmethod

import numpy as np
from sklearn.cluster import HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture


# On this machine (macOS arm64, numpy 2.0.2 + Apple's Accelerate BLAS), matrix
# multiplications emit spurious "divide by zero / overflow / invalid value
# encountered in matmul" RuntimeWarnings even though every result is finite
# and correct — the same quirk noted in src/search/vector_search.py. We checked
# that distances and metrics here are finite. Rather than let hundreds of
# identical lines bury the real output, we silence ONLY warnings whose text
# ends with "encountered in matmul"; any other warning still shows.
warnings.filterwarnings("ignore", message=r".*encountered in matmul", category=RuntimeWarning)


class ClusteringAlgorithm(ABC):
    """Base class: "something that assigns a cluster id to every row of a matrix"."""

    name: str = "base"
    needs_k: bool = True

    @abstractmethod
    def fit_predict(self, vectors: np.ndarray) -> np.ndarray:
        """Cluster `vectors` and return one integer label per row (-1 = noise)."""

    @abstractmethod
    def describe(self) -> str:
        """Short human-readable parameter summary, for printing in tables."""


def reduce_with_pca(vectors: np.ndarray, n_components: int | None, seed: int = 0) -> np.ndarray:
    """
    Shrink vectors from 384 dimensions down to `n_components` with PCA
    (Principal Component Analysis), or return them unchanged if None.

    What PCA does: it finds the directions along which the data varies the
    MOST and keeps only the first few. Picture 75 points floating in 384-D
    space: most of the spread is along a handful of directions, and the
    rest is mostly small-scale noise. Keeping the top ~10 directions
    preserves the big structure and throws the noise away.

    Why it matters: in very high dimensions, distances between points
    become less informative (all points look about equally far apart — the
    "curse of dimensionality"), which hurts density-based methods (HDBSCAN)
    and makes Gaussian models (GMM) estimate far too many parameters from
    too little data. Reducing first is the standard remedy.

    `min(...)` guards tiny datasets: PCA cannot return more components than
    (points - 1) or dimensions.
    """
    if n_components is None:
        return vectors
    n_components = min(n_components, vectors.shape[0] - 1, vectors.shape[1])
    return PCA(n_components=n_components, random_state=seed).fit_transform(vectors)


# ---------------------------------------------------------------------------
# Helpers for the from-scratch k-means
# ---------------------------------------------------------------------------


def squared_distances(points: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """
    Squared Euclidean distance from EVERY point to EVERY center.

    Returns a matrix of shape (n_points, n_centers) where entry [i, j] is
    ||points[i] - centers[j]||^2.

    The trick: expand the square. For vectors p and c,
        ||p - c||^2 = ||p||^2 - 2 * (p . c) + ||c||^2
    The middle term for ALL pairs at once is a single matrix multiplication
    (points @ centers.T), which numpy runs in optimized native code. The
    obvious alternative — subtracting every pair and squaring — would build
    a huge (n_points, n_centers, n_dims) intermediate array. Same answer,
    far less memory and time.

    np.maximum(..., 0.0): rounding error can make a tiny true distance come
    out as -1e-16; a squared distance can't be negative, so clamp at zero.
    """
    point_norms = (points**2).sum(axis=1, keepdims=True)  # shape (n_points, 1)
    center_norms = (centers**2).sum(axis=1)  # shape (n_centers,)
    cross = points @ centers.T  # shape (n_points, n_centers)
    return np.maximum(point_norms - 2.0 * cross + center_norms, 0.0)


def kmeans_plus_plus_init(points: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """
    Choose k starting centers with the GREEDY "k-means++" rule (Arthur &
    Vassilvitskii, 2007, plus the greedy refinement scikit-learn uses).

    Plain random starts can drop two centers inside the same blob and leave
    another blob uncovered; Lloyd's loop then often can't recover. k-means++
    spreads the starts out:
      1. First center: a uniformly random data point.
      2. Each next center: draw a few CANDIDATE points at random, with
         probability PROPORTIONAL TO their squared distance to the nearest
         center chosen so far (far-away points are much more likely, so
         candidates land in uncovered regions). Then keep the candidate that
         would reduce the total "squared distance of every point to its
         nearest center" the most.

    The "keep the best of several candidates" part is the greedy refinement.
    Measured on this project's 75 articles (K=13, 5 seeds, 10 restarts each,
    average final inertia — lower is better):
        single candidate per step (original k-means++)   ~7.85
        greedy candidates (this function)                ~7.66
        scikit-learn's KMeans                            ~7.57
    So the greedy step closes most of the gap but not all of it; scikit-learn
    still finds slightly better groupings (~1% lower inertia) and we did not
    chase the remaining difference. Starting positions matter because
    Lloyd's loop only ever finds the LOCAL optimum nearest its start. (We
    also confirmed the loop itself is correct: started from scikit-learn's
    final centers it stays there.)

    How many candidates: 2 + ln(k), the same rule scikit-learn uses.
    """
    n_points = points.shape[0]
    n_candidates = 2 + int(np.log(k))

    first = rng.integers(n_points)
    centers = [points[first]]
    # squared distance from every point to its nearest chosen center so far
    nearest_d2 = squared_distances(points, points[first : first + 1]).ravel()

    for _ in range(1, k):
        total = nearest_d2.sum()
        # Probabilities proportional to distance. If every point already sits on a center
        # (duplicates), total is 0 and we fall back to uniform choice.
        probabilities = nearest_d2 / total if total > 0 else None
        candidate_ids = rng.choice(n_points, size=n_candidates, p=probabilities)

        # For each candidate: how far is every point from it? shape (n_points, n_candidates)
        candidate_d2 = squared_distances(points, points[candidate_ids])
        # If we added candidate c, every point's nearest-center distance becomes min(old, distance to c).
        # The candidate's "total cost" is the sum of that over all points; lower = better coverage.
        costs = np.minimum(nearest_d2[:, None], candidate_d2).sum(axis=0)
        best = int(costs.argmin())

        centers.append(points[candidate_ids[best]])
        nearest_d2 = np.minimum(nearest_d2, candidate_d2[:, best])
    return np.array(centers)


class KMeansScratch(ClusteringAlgorithm):
    """
    k-means written from scratch with numpy (Lloyd's algorithm), so you can
    read exactly what it does. Checked against scikit-learn's version in
    selftest.py.

    The idea: split the data into K groups, each represented by its CENTER
    (the average position of its members). Repeat two steps until nothing
    changes:
        ASSIGN  — give every point to its nearest center.
        UPDATE  — move each center to the mean of the points just assigned
                  to it.
    Every round can only keep the total "squared distance of points to their
    centers" (called INERTIA) the same or lower, so it must settle. It
    settles on a LOCAL optimum — not necessarily the best split — which is
    why the whole procedure is restarted `n_init` times from different
    k-means++ starting points and the run with the lowest inertia wins.

    Parameters:
        n_clusters — K, how many groups to find. You must choose it.
        n_init     — number of restarts (default 10).
        max_iter   — safety cap on Lloyd's rounds per restart.
        tol        — stop when the centers move less than this in total.
        seed       — random seed: same seed, same answer, every time.

    After fit_predict(): .centers_ (K, dims) and .inertia_ (float).

    Note on our data: the vectors have length 1, so squared Euclidean
    distance equals 2 - 2*cosine. Minimizing it therefore groups by cosine
    similarity as well. Strictly "spherical k-means" would also re-scale
    each center back to length 1 after every update; plain k-means (as
    here) is the simpler, standard version and works well in practice.

    Empty clusters: if a center ends up with no points (possible with
    unlucky starts), we re-place it on the point currently FARTHEST from its
    own center, which is the point the model fits worst. Without this, K
    would silently shrink.
    """

    name = "kmeans_scratch"
    needs_k = True

    def __init__(self, n_clusters: int = 13, n_init: int = 10, max_iter: int = 100, tol: float = 1e-6, seed: int = 0):
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.seed = seed

    def _run_once(self, points: np.ndarray, rng: np.random.Generator):
        """One full Lloyd's run from one k-means++ start. Returns (labels, centers, inertia)."""
        centers = kmeans_plus_plus_init(points, self.n_clusters, rng)
        for _ in range(self.max_iter):
            # ASSIGN: nearest center for every point.
            d2 = squared_distances(points, centers)
            labels = d2.argmin(axis=1)

            # UPDATE: each center moves to the mean of its members.
            new_centers = centers.copy()
            for j in range(self.n_clusters):
                members = points[labels == j]
                if len(members) > 0:
                    new_centers[j] = members.mean(axis=0)
                else:
                    # Empty cluster -> re-seed on the worst-fitted point (see class docstring).
                    worst_point = d2[np.arange(len(points)), labels].argmax()
                    new_centers[j] = points[worst_point]

            moved = np.linalg.norm(new_centers - centers)  # how far did the centers travel this round?
            centers = new_centers
            if moved < self.tol:  # converged: centers stopped moving
                break

        # Final assignment against the final centers, and the quality score.
        d2 = squared_distances(points, centers)
        labels = d2.argmin(axis=1)
        inertia = float(d2[np.arange(len(points)), labels].sum())
        return labels, centers, inertia

    def fit_predict(self, vectors):
        rng = np.random.default_rng(self.seed)
        best = None
        for _ in range(self.n_init):
            labels, centers, inertia = self._run_once(vectors, rng)
            if best is None or inertia < best[2]:  # keep the restart with the lowest inertia
                best = (labels, centers, inertia)
        self.labels_, self.centers_, self.inertia_ = best
        return self.labels_

    def describe(self):
        return f"K={self.n_clusters}, n_init={self.n_init}"


class KMeansSklearn(ClusteringAlgorithm):
    """
    scikit-learn's KMeans: the same algorithm as KMeansScratch, but a
    battle-tested, optimized implementation (also k-means++ starts and
    restarts). Use this one for real work; KMeansScratch exists so you can
    see inside it. On well-separated data the two agree (see selftest.py).
    """

    name = "kmeans"
    needs_k = True

    def __init__(self, n_clusters: int = 13, n_init: int = 10, seed: int = 0):
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.seed = seed

    def fit_predict(self, vectors):
        model = KMeans(n_clusters=self.n_clusters, n_init=self.n_init, random_state=self.seed)
        labels = model.fit_predict(vectors)
        self.inertia_ = float(model.inertia_)
        self.centers_ = model.cluster_centers_
        return labels

    def describe(self):
        return f"K={self.n_clusters}, n_init={self.n_init}"


class Agglomerative(ClusteringAlgorithm):
    """
    Agglomerative (hierarchical) clustering, bottom-up.

    Start with EVERY point as its own cluster, then repeatedly merge the two
    closest clusters until only K remain. The sequence of merges forms a
    tree (a "dendrogram"); asking for K clusters means cutting the tree at
    the level where K branches remain.

    "Closest" needs a definition, called the LINKAGE:
        ward     — merge the pair whose union increases total within-cluster
                   variance the least. Tends to give compact, similar-sized
                   clusters; behaves like k-means in spirit. (default)
        average  — mean distance between all cross-pairs of points.
        complete — distance between the two FARTHEST points.
        single   — distance between the two CLOSEST points; prone to
                   "chaining" (long stringy clusters).

    Differences from k-means: it is deterministic (no random starts), and
    the merge tree is informative on its own (which articles join first?).
    Cost grows with the square of the number of points, which is why chunk
    level uses a sample.

    ward requires Euclidean distance, which for our unit vectors is
    equivalent to cosine distance for ordering purposes.
    """

    name = "agglomerative"
    needs_k = True

    def __init__(self, n_clusters: int = 13, linkage: str = "ward"):
        self.n_clusters = n_clusters
        self.linkage = linkage

    def fit_predict(self, vectors):
        return AgglomerativeClustering(n_clusters=self.n_clusters, linkage=self.linkage).fit_predict(vectors)

    def describe(self):
        return f"K={self.n_clusters}, linkage={self.linkage}"


class GaussianMixtureClustering(ClusteringAlgorithm):
    """
    Gaussian Mixture Model (GMM), fitted with the EM algorithm.

    Model the data as a blend of K bell-curve ("Gaussian") blobs, each with
    its own center and spread, and find the blobs that make the data most
    likely. EM alternates two steps:
        E — for each point, compute how responsible each blob is for it
            (a probability, e.g. "70% blob 2, 25% blob 5, 5% blob 1").
        M — re-fit each blob to the points, weighted by those
            responsibilities.

    Difference from k-means: k-means gives HARD assignments ("this point is
    in cluster 2") and implicitly assumes round, equal-size blobs; a GMM
    gives SOFT assignments and lets blobs be differently sized/stretched.
    We still output the single most likely blob per point (predict()), but
    the soft probabilities are available through scikit-learn if you want
    them (predict_proba) — handy for articles that straddle two themes.

    Why we reduce dimensions first (reduce_to, default 10): a full Gaussian
    in 384 dimensions has ~74,000 numbers to estimate PER blob. With 75
    articles that is hopeless. After PCA to 10 dimensions, and with
    covariance_type="diag" (each blob has a separate spread per axis but no
    tilt between axes), the model becomes estimable. Even so, 75 points for
    13 blobs is thin data — expect GMM to be the least stable at article
    level.

    Can pick K itself via BIC (see the README): fit several K and choose the
    one with the lowest Bayesian Information Criterion.
    """

    name = "gmm"
    needs_k = True

    def __init__(self, n_clusters: int = 13, reduce_to: int | None = 10, seed: int = 0):
        self.n_clusters = n_clusters
        self.reduce_to = reduce_to
        self.seed = seed

    def fit_predict(self, vectors):
        reduced = reduce_with_pca(vectors, self.reduce_to, self.seed)
        model = GaussianMixture(
            n_components=self.n_clusters, covariance_type="diag", n_init=3, random_state=self.seed
        )
        labels = model.fit_predict(reduced)
        self.bic_ = float(model.bic(reduced))  # lower = better balance of fit vs. complexity
        return labels

    def describe(self):
        return f"K={self.n_clusters}, PCA->{self.reduce_to}d, diag cov"


class HDBSCANClustering(ClusteringAlgorithm):
    """
    HDBSCAN: Hierarchical Density-Based Spatial Clustering of Applications
    with Noise (Campello, Moulavi & Sander, 2013).

    The idea: clusters are DENSE regions separated by sparse ones. It looks
    at how tightly packed the points are, builds a hierarchy of clusters at
    every density level, and keeps the groups that stay together the
    longest ("most stable"). Consequences:
        * You do NOT choose K — it finds however many dense groups exist.
        * Points in sparse regions are labelled -1 = NOISE, not forced into
          a cluster. For a search corpus that is a feature: "this article
          doesn't belong to any topic cluster" is a legitimate answer.
        * Clusters can have any shape (k-means assumes blobs).

    Parameters:
        min_cluster_size — the smallest group HDBSCAN will call a cluster.
            THE main knob: raise it for fewer, bigger clusters and more
            noise; lower it for more, smaller ones. There is no "right"
            value; it encodes how small a topic can be and still count.
        min_samples — how many neighbours a point needs to count as "dense"
            (None = same as min_cluster_size). Higher = more conservative =
            more noise.
        reduce_to — PCA dimensions first (default 10), because density is
            hard to measure in 384 dimensions (see reduce_with_pca).

    Honest caveat: with only 75 articles, a min_cluster_size of 3 is already
    small, and results swing a lot between settings.
    """

    name = "hdbscan"
    needs_k = False

    def __init__(self, min_cluster_size: int = 3, min_samples: int | None = None, reduce_to: int | None = 10, seed: int = 0):
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.reduce_to = reduce_to
        self.seed = seed

    def fit_predict(self, vectors):
        reduced = reduce_with_pca(vectors, self.reduce_to, self.seed)
        # copy=True: scikit-learn warns that its default will change in a future version; being explicit keeps the output clean and the behaviour stable.
        model = HDBSCAN(min_cluster_size=self.min_cluster_size, min_samples=self.min_samples, copy=True)
        return model.fit_predict(reduced)

    def describe(self):
        return f"min_cluster_size={self.min_cluster_size}, PCA->{self.reduce_to}d"


# ---------------------------------------------------------------------------
# Registry: name -> class (same pattern as src/fusion/). To add an
# algorithm: write the class above, add it to this tuple.
# ---------------------------------------------------------------------------
CLUSTERING_ALGORITHMS: dict[str, type[ClusteringAlgorithm]] = {
    cls.name: cls for cls in (KMeansScratch, KMeansSklearn, Agglomerative, GaussianMixtureClustering, HDBSCANClustering)
}


def get_clustering_algorithm(name: str, **params) -> ClusteringAlgorithm:
    """
    Build an algorithm from its name, e.g.
    get_clustering_algorithm("kmeans", n_clusters=10, seed=1).
    Unknown names raise ValueError listing the valid ones.
    """
    if name not in CLUSTERING_ALGORITHMS:
        raise ValueError(f"unknown clustering algorithm {name!r}; choose from {sorted(CLUSTERING_ALGORITHMS)}")
    return CLUSTERING_ALGORITHMS[name](**params)
