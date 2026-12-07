"""
Recommenders: given what a reader has read, rank the articles they have NOT
read by how likely they are to want them. Seven algorithms behind one
interface (swap them by name, as in src/fusion/ and src/clustering/):

    random        floor baseline: a shuffle
    popularity    non-personalised baseline: what everyone reads
    content       CONTENT-BASED: match the reader's PROFILE (average of what
                  they read) against each article's embedding
    item_knn      COLLABORATIVE: "readers of X also read Y" (item-based CF)
    user_knn      COLLABORATIVE: "readers like you read Z" (user-based CF)
    svd           COLLABORATIVE, latent factors (matrix-factorisation style)
    hybrid        FUSES the rankings of other recommenders (reusing src/fusion/)

Read src/personalization/README.md first for the concepts; this file is the
code. The key distinction:

  * CONTENT-BASED methods use what an article IS (its embedding). They can
    recommend a brand-new article nobody has read yet, and they work for a
    single user alone — but they only find "more of the same".
  * COLLABORATIVE methods use who read what (the interaction matrix) and
    know nothing about article text. They can find surprising links
    ("people who read about the Fed also read about Bitcoin"), but they are
    BLIND to new articles (nobody has read them yet: the "item cold-start"
    problem) and need many users.

Data shapes used throughout:
    catalog          the articles: ids + embedding vectors (Catalog below)
    history          list of article ids, OLDEST FIRST, what one reader read
    train_histories  {user_id: history} for the whole population (used by
                     the collaborative methods to learn who reads what)
    R                the INTERACTION MATRIX: R[u, i] = 1 if user u read item
                     i, else 0. Shape (n_users, n_items). With 160 users x
                     75 items it is small and dense; real systems have
                     millions x millions and store it sparsely.

Python notes for C# readers: `ABC`/`@abstractmethod` = abstract class/method;
`dict[str, list]` is a Dictionary<string, List<...>>; `np.argsort(-x)` sorts
indices by descending value (the minus flips ascending into descending).
"""

import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

# This file is one folder below src/: put src/ on the module search path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import warnings  # noqa: E402

import numpy as np  # noqa: E402

from clustering.data import load_article_vectors  # noqa: E402
from fusion.fusion_algorithms import get_fusion_algorithm  # noqa: E402


# Same narrow filter as src/clustering/clustering_algorithms.py: on this machine (macOS arm64,
# numpy 2.0.2 + Accelerate) matrix multiplications emit spurious "encountered in matmul"
# RuntimeWarnings although results are finite and correct. We silence ONLY those.
warnings.filterwarnings("ignore", message=r".*encountered in matmul", category=RuntimeWarning)


@dataclass
class Catalog:
    """The articles that can be recommended: ids, one unit-length embedding each, and an id -> row lookup."""

    item_ids: list
    vectors: np.ndarray  # shape (n_items, 384); vectors[i] is the embedding of item_ids[i]
    index: dict  # article_id -> row number

    def rows(self, article_ids: list) -> list:
        """Row numbers for a list of article ids (silently skips ids not in the catalog)."""
        return [self.index[a] for a in article_ids if a in self.index]


def load_catalog(strategy: str = "fixed") -> Catalog:
    """Build the catalog from the same article vectors the clustering code uses (average of each article's chunk vectors)."""
    vectors, item_ids = load_article_vectors(strategy)
    return Catalog(item_ids, vectors, {a: i for i, a in enumerate(item_ids)})


def build_profile(history_vectors: np.ndarray, half_life: float | None = None) -> np.ndarray:
    """
    A reader's PROFILE: one vector summarising their taste = the weighted
    average of the embeddings of what they read, rescaled to length 1.

        profile = normalise( sum_i  w_i * vector_i )

    Weights w_i, with history ordered OLDEST FIRST and "age" = how many reads
    ago (the newest read has age 0):
        half_life = None   w_i = 1                      every read counts equally
        half_life = h      w_i = 0.5 ** (age / h)       EXPONENTIAL DECAY: a read
                           h reads ago counts half as much as the newest one
                           ("half-life", as in radioactive decay)

    Why decay: tastes drift, and in news, interest in a story fades fast.
    With decay, recent reads dominate the profile. Without it, a reader who
    changed interests keeps being recommended their old topics.

    Worked example (checked in selftest.py): two orthogonal reads a=(1,0),
    b=(0,1) with b newest.
        no decay:       (0.5, 0.5)  -> normalised (0.707, 0.707)
        half_life = 1:  weights a=0.5, b=1.0 -> (0.5, 1.0) -> normalised (0.447, 0.894)
    Returns a zero vector if the history is empty (no profile exists yet).
    """
    n = len(history_vectors)
    if n == 0:
        return np.zeros(history_vectors.shape[1] if history_vectors.ndim == 2 else 0)
    ages = np.arange(n - 1, -1, -1)  # oldest read has the largest age, newest has age 0
    weights = np.ones(n) if half_life is None else 0.5 ** (ages / half_life)
    profile = weights @ history_vectors  # weighted sum of the rows
    norm = np.linalg.norm(profile)
    return profile / norm if norm > 0 else profile


def interaction_matrix(histories: dict, catalog: Catalog):
    """
    Turn {user_id: history} into the interaction matrix R (users x items) of
    0/1 values. Returns (user_ids, R). Row order follows the dict order, so
    R[row] belongs to user_ids[row].
    """
    user_ids = list(histories)
    matrix = np.zeros((len(user_ids), len(catalog.item_ids)))
    for row, user_id in enumerate(user_ids):
        for item in histories[user_id]:
            if item in catalog.index:
                matrix[row, catalog.index[item]] = 1.0
    return user_ids, matrix


def history_vector(history: list, catalog: Catalog) -> np.ndarray:
    """One user's reads as a 0/1 vector over the items (the same shape as a row of R)."""
    vector = np.zeros(len(catalog.item_ids))
    vector[catalog.rows(history)] = 1.0
    return vector


def cosine_to_rows(vector: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """
    Cosine similarity between `vector` and every ROW of `matrix`:
        dot(vector, row) / (|vector| * |row|)
    A zero-length vector or row has no direction, so its similarity is 0
    (rather than the NaN you'd get from dividing by zero).
    """
    row_norms = np.linalg.norm(matrix, axis=1)
    denominator = np.linalg.norm(vector) * row_norms
    dots = matrix @ vector
    return np.divide(dots, denominator, out=np.zeros_like(dots, dtype=float), where=denominator > 0)


class Recommender(ABC):
    """
    Base class. A subclass implements `score_items`; this class provides
    fitting, hiding already-read articles, restricting to candidates, and
    returning a sorted top-k list.

    Ties (equal scores) are broken by catalog order via a STABLE sort, so
    results are deterministic — but arbitrary: when many items tie at zero
    (e.g. a collaborative method asked about a brand-new item) their order
    carries no information.
    """

    name = "base"
    collaborative = False  # True if it learns from other users' histories

    def fit(self, train_histories: dict, catalog: Catalog) -> "Recommender":
        """Learn from the population's TRAINING histories. Returns self so calls can chain."""
        self.catalog = catalog
        self.user_ids, self.R = interaction_matrix(train_histories, catalog)
        self.item_popularity = self.R.sum(axis=0)  # how many users read each item
        self._fit()
        return self

    def _fit(self) -> None:
        """Hook for subclasses to precompute things (similarity matrices, factors...). Optional."""

    @abstractmethod
    def score_items(self, history: list, user_id: str | None = None) -> np.ndarray:
        """Return one score per catalog item (higher = more recommended). Seen items are masked later."""

    def recommend(self, history: list, k: int | None = 10, candidates: list | None = None, user_id: str | None = None) -> list:
        """
        Rank unread articles for a reader.

        history:    ids the reader has read, oldest first (these are never recommended).
        k:          how many to return (None = all).
        candidates: if given, ONLY rank these ids (used for the "new content" scenario).
        user_id:    the reader's id, so methods that look at other users can exclude the reader themself.
        Returns a list of (article_id, score), best first.
        """
        scores = np.asarray(self.score_items(history, user_id), dtype=float)
        allowed = np.ones(len(scores), dtype=bool)
        if candidates is not None:
            allowed[:] = False
            allowed[self.catalog.rows(candidates)] = True
        allowed[self.catalog.rows(history)] = False  # never recommend what they already read

        order = np.argsort(-scores, kind="stable")  # indices from best to worst score
        ranked = [(self.catalog.item_ids[i], float(scores[i])) for i in order if allowed[i]]
        return ranked if k is None else ranked[:k]


class RandomRecommender(Recommender):
    """The floor: a random shuffle. Any real method must beat this, or it learned nothing."""

    name = "random"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def _fit(self):
        self.rng = np.random.default_rng(self.seed)

    def score_items(self, history, user_id=None):
        return self.rng.random(len(self.catalog.item_ids))


class PopularityRecommender(Recommender):
    """
    The non-personalised baseline: everyone gets the articles read by the
    most users. Embarrassingly hard to beat on real sites, because
    popularity is a strong signal (and because popular items are popular
    for everyone). Every personalised method must beat THIS, not just
    random, to justify its complexity.
    """

    name = "popularity"
    collaborative = True  # it counts other users' reads

    def score_items(self, history, user_id=None):
        return self.item_popularity.copy()


class ContentProfileRecommender(Recommender):
    """
    CONTENT-BASED: score = cosine similarity between the reader's PROFILE
    and each article's embedding (see build_profile).

        score(item) = profile . vector(item)      (dot product = cosine; all vectors have length 1)

    Strengths: works for a brand-new article the moment it is embedded (no
    reads needed) and for one reader alone. Weakness: "more of the same" — it
    can never suggest a topic you haven't touched, and it only knows what the
    embedding model thinks is similar.

    A reader with no history has no profile, so we fall back to popularity
    (the "user cold start" problem; see the learning curve in the README).

    Parameters: half_life — recency decay of the profile (None = off).
    """

    name = "content"

    def __init__(self, half_life: float | None = None):
        self.half_life = half_life

    def score_items(self, history, user_id=None):
        rows = self.catalog.rows(history)
        if not rows:
            return self.item_popularity.copy()  # cold-start user: no profile -> popularity
        profile = build_profile(self.catalog.vectors[rows], self.half_life)
        return self.catalog.vectors @ profile


class ItemKNNRecommender(Recommender):
    """
    ITEM-BASED COLLABORATIVE FILTERING ("readers of this also read...").

    Two items are SIMILAR if the same people read them. Treat each item as
    its column of R (who read it) and take the cosine between columns:

        sim(i, j) = (readers of both) / ( sqrt(readers of i) * sqrt(readers of j) )

    A reader's score for an unread item is the sum of its similarities to
    everything they HAVE read:

        score(i) = sum over j in history of  sim(i, j)

    Worked example (checked in selftest.py): u1 read {A,B}, u2 read {A,B},
    u3 read {A,C}. Column A = (1,1,1), B = (1,1,0), C = (0,0,1).
        sim(A,B) = 2 / (sqrt(3)*sqrt(2)) = 0.816      sim(A,C) = 1 / (sqrt(3)*1) = 0.577
        sim(B,C) = 0
    A reader who read only A: score(B) = 0.816 > score(C) = 0.577 — B is
    recommended first, because more people who read A also read B.

    This is the idea behind "customers who bought this also bought" (Amazon,
    Linden et al. 2003). Item similarities change slowly, so they can be
    precomputed (we do it once in `_fit`).
    """

    name = "item_knn"
    collaborative = True

    def _fit(self):
        norms = np.linalg.norm(self.R, axis=0)  # sqrt(number of readers) per item, since entries are 0/1
        co_reads = self.R.T @ self.R  # [i, j] = how many users read both i and j
        denominator = np.outer(norms, norms)
        self.item_similarity = np.divide(co_reads, denominator, out=np.zeros_like(co_reads), where=denominator > 0)
        np.fill_diagonal(self.item_similarity, 0.0)  # an item is not "similar to itself" for recommending

    def score_items(self, history, user_id=None):
        rows = self.catalog.rows(history)
        return self.item_similarity[:, rows].sum(axis=1) if rows else np.zeros(len(self.catalog.item_ids))

    def similar_to(self, article_id: str, k: int = 5) -> list:
        """"Readers who read this also read...": the k items with the highest co-readership similarity to `article_id`."""
        sims = self.item_similarity[self.catalog.index[article_id]]
        order = np.argsort(-sims, kind="stable")[:k]
        return [(self.catalog.item_ids[i], float(sims[i])) for i in order if sims[i] > 0]


class UserKNNRecommender(Recommender):
    """
    USER-BASED COLLABORATIVE FILTERING ("readers like you also read...").

    1. Find the readers whose histories are most SIMILAR to yours (cosine
       between 0/1 history vectors): your "neighbours".
    2. Score each article by how much your neighbours read it, weighted by
       how similar each neighbour is:

        score(i) = sum over neighbours n of  sim(you, n) * R[n, i]

    Parameter n_neighbors: how many neighbours vote (default 20). Too few =
    noisy; too many = you average in people who are nothing like you and
    drift toward popularity.

    Differences from item_knn: it needs the whole population at query time
    (a similarity to every user, per request), whereas item similarities
    can be precomputed once — which is why production systems prefer
    item-based or factor models at scale. It excludes the reader's own row
    (otherwise the most similar "neighbour" would be themselves).
    """

    name = "user_knn"
    collaborative = True

    def __init__(self, n_neighbors: int = 20):
        self.n_neighbors = n_neighbors

    def score_items(self, history, user_id=None):
        mine = history_vector(history, self.catalog)
        similarity = cosine_to_rows(mine, self.R)
        if user_id in self.user_ids:
            similarity[self.user_ids.index(user_id)] = 0.0  # exclude the reader themself
        neighbours = np.argsort(-similarity, kind="stable")[: self.n_neighbors]
        neighbours = neighbours[similarity[neighbours] > 0]  # only readers with something in common
        return similarity[neighbours] @ self.R[neighbours] if len(neighbours) else np.zeros(len(self.catalog.item_ids))


class SVDRecommender(Recommender):
    """
    LATENT-FACTOR COLLABORATIVE FILTERING via a truncated SVD — the
    simplest member of the matrix-factorisation family that won the Netflix
    Prize.

    Idea: the 160 x 75 matrix R is "really" explained by a handful of hidden
    TASTES (latent factors): "macro-economics", "tech", "geopolitics"...
    Nobody labels them; the SVD discovers them from who-read-what. Each
    factor is a direction in ITEM space (a weighted bundle of articles that
    tend to be read together). Keeping only the top `rank` factors throws
    away idiosyncratic noise and keeps the shared structure.

    How we score a reader (the "fold-in" trick — a new reader isn't in the
    factorisation, so we project them into it):
        h      = the reader's 0/1 history vector over items
        taste  = Vr @ h            how strongly the reader loads on each of `rank` factors
        score  = Vr.T @ taste      reconstruct: items that share factors with their history
    where Vr is the top-`rank` rows of Vt from  R = U * diag(S) * Vt.

    This is the same maths as PCA (src/clustering/README.md section 5) applied
    to the reader-by-article matrix instead of to embeddings — you are doing
    PCA on "who read what". Without centring the data (usual for 0/1
    implicit feedback), the strongest factor tends to be plain popularity.

    Parameter rank: number of hidden tastes (default 8). Too low = blurs
    distinct tastes together; too high = memorises individual histories.
    """

    name = "svd"
    collaborative = True

    def __init__(self, rank: int = 8):
        self.rank = rank

    def _fit(self):
        _, _, vt = np.linalg.svd(self.R, full_matrices=False)  # rows of vt = latent factors over items
        self.factors = vt[: self.rank]

    def score_items(self, history, user_id=None):
        h = history_vector(history, self.catalog)
        taste = self.factors @ h
        return self.factors.T @ taste


class HybridRecommender(Recommender):
    """
    HYBRID: combine several recommenders by FUSING their rankings with the
    same algorithms as search (src/fusion/): "reciprocal rank fusion", weighted
    RRF, z-score, ...

    Why: the two families fail in opposite situations (see the class
    docstrings), and fusing ranks — not raw scores, which live on different
    scales — is exactly the problem fusion already solves. The default
    combines CONTENT (covers new items and new readers) with ITEM_KNN
    (finds links the text can't see).

    Parameters:
        components: list of already-configured Recommender instances.
        fusion: name of a fusion algorithm (see src/fusion/README.md).
        fusion_params: e.g. {"weights": (2.0, 1.0)} for weighted algorithms.

    It overrides `recommend` (not `score_items`) because fusion works on
    ranked lists. Each component ranks ALL candidate items (k=None), so the
    fused list covers everything. A component that gives every candidate the
    same score ABSTAINS (it has no information), see `recommend`.
    """

    name = "hybrid"
    collaborative = True

    def __init__(self, components: list | None = None, fusion: str = "rrf", fusion_params: dict | None = None):
        self.components = components if components is not None else [ContentProfileRecommender(), ItemKNNRecommender()]
        self.fusion = fusion
        self.fusion_params = fusion_params or {}

    def _fit_components(self, train_histories, catalog):
        for component in self.components:
            component.fit(train_histories, catalog)

    def fit(self, train_histories, catalog):
        super().fit(train_histories, catalog)
        self._fit_components(train_histories, catalog)
        return self

    def score_items(self, history, user_id=None):
        # Not used (recommend is overridden), but required by the abstract base class.
        raise NotImplementedError("HybridRecommender ranks via recommend(), not score_items()")

    def recommend(self, history, k=10, candidates=None, user_id=None):
        result_lists = []
        for component in self.components:
            ranked = component.recommend(history, k=None, candidates=candidates, user_id=user_id)
            # A component whose scores are all identical cannot tell the candidates apart (e.g. a
            # collaborative method asked about brand-new articles nobody has read: every score is 0).
            # Its "ranking" is just catalog order, which is noise; fusing it in would dilute the
            # components that DO know something. So it abstains.
            if len({score for _, score in ranked}) <= 1:
                continue
            # Reshape to the {id, score, rank} dicts every fusion algorithm expects (rank starts at 1).
            result_lists.append([{"id": a, "score": s, "rank": r} for r, (a, s) in enumerate(ranked, start=1)])
        if not result_lists:  # every component abstained: nothing to fuse
            ranked = self.components[0].recommend(history, k=None, candidates=candidates, user_id=user_id)
            return ranked if k is None else ranked[:k]
        fused = get_fusion_algorithm(self.fusion, **self.fusion_params).fuse(result_lists)
        ranked = [(r["id"], float(r["fused_score"])) for r in fused]
        return ranked if k is None else ranked[:k]


# Registry: name -> class (same pattern as src/fusion/ and src/clustering/).
RECOMMENDERS = {
    cls.name: cls
    for cls in (RandomRecommender, PopularityRecommender, ContentProfileRecommender, ItemKNNRecommender, UserKNNRecommender, SVDRecommender, HybridRecommender)
}


def get_recommender(name: str, **params) -> Recommender:
    """Build a recommender by name, e.g. get_recommender("content", half_life=3). Unknown names list the valid ones."""
    if name not in RECOMMENDERS:
        raise ValueError(f"unknown recommender {name!r}; choose from {sorted(RECOMMENDERS)}")
    return RECOMMENDERS[name](**params)


def because_you_read(item_id: str, history: list, catalog: Catalog, k: int = 2) -> list:
    """
    EXPLANATION for a content-based recommendation: which of the reader's
    past reads is `item_id` most similar to? ("Because you read X and Y".)
    Explanations build trust and help debugging — you can SEE why something
    was recommended. Returns up to k article ids from `history`, most
    similar first.
    """
    present = [a for a in history if a in catalog.index]  # keep only reads that exist in the catalog, in order
    if not present:
        return []
    sims = catalog.vectors[[catalog.index[a] for a in present]] @ catalog.vectors[catalog.index[item_id]]  # cosine to each past read
    order = np.argsort(-sims, kind="stable")[:k]
    return [present[i] for i in order]


def similar_by_content(item_id: str, catalog: Catalog, k: int = 5) -> list:
    """
    "More like this" by CONTENT: the k articles whose embeddings are nearest to
    `item_id`'s. Needs no readers at all, so it works for a brand-new article.
    Returns [(article_id, cosine_similarity), ...], best first (the article
    itself excluded).
    """
    sims = catalog.vectors @ catalog.vectors[catalog.index[item_id]]
    order = np.argsort(-sims, kind="stable")
    return [(catalog.item_ids[i], float(sims[i])) for i in order if catalog.item_ids[i] != item_id][:k]
