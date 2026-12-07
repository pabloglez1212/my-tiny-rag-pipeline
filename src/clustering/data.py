"""
Loads the things clustering works on: embedding vectors (one point per
ARTICLE or one point per CHUNK), the article texts (to name the clusters
later), and the draft theme labels (to judge the clusters against).

Two "levels" of clustering, because they answer different questions:

  article level — 75 points. Each article becomes ONE vector: the average
      of its chunks' vectors, re-scaled to length 1. Small enough to
      understand and plot point-by-point; asks "which ARTICLES belong
      together?"
  chunk level — thousands of points (we sample, see `sample_size`). Each
      chunk is its own point. Asks "which PASSAGES belong together?", and a
      cluster can mix passages from several articles (e.g. every passage
      about the Fed's balance sheet, whatever article it sits in).

Why the default chunking strategy here is "fixed", not "semantic": we
average a document's chunk vectors to represent it. With "fixed", every
chunk is ~100 tokens, so each contributes about equally. "semantic" chunks
range from a few tokens to 2,900 and ~10% are truncated by the embedding
model (see src/chunking/README.md), so a plain average would over-weight
some paragraphs. "fixed_overlap" would count overlapping text twice.
"""

import json
import sys
from pathlib import Path

# This script lives one folder below src/, so put src/ on Python's module
# search path to be able to import sibling packages (search, chunking, ...).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from chunking.chunker import ChunkStrategy  # noqa: E402
from search.vector_search import load_index  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # file -> clustering/ -> src/ -> project root
THEMES_PATH = Path(__file__).resolve().parent / "themes.json"


def load_chunk_vectors(strategy: str = "fixed", sample_size: int | None = None, seed: int = 0):
    """
    Load one vector per CHUNK.

    Returns (vectors, article_ids, texts):
        vectors     — float array (n, 384), every row has length 1
        article_ids — list of n slugs: which article each chunk came from
        texts       — list of n strings: the chunk text (used to name clusters)

    sample_size: if set (and smaller than the number of chunks), pick that
        many chunks AT RANDOM instead of all of them. Why: several steps
        compare every point with every other point (silhouette score,
        agglomerative clustering, t-SNE), so cost grows with n squared;
        3,000 points keeps every command interactive. A fixed `seed` makes
        the "random" pick identical on every run, so results are repeatable
        (a random sample is still a fair picture of the whole).
    """
    embeddings, metadata = load_index(ChunkStrategy(strategy))
    article_ids = [m["article_id"] for m in metadata]
    texts = [m["text"] for m in metadata]

    indices = np.arange(len(article_ids))
    if sample_size is not None and sample_size < len(indices):
        rng = np.random.default_rng(seed)  # numpy's modern random generator, seeded for repeatability
        indices = np.sort(rng.choice(indices, size=sample_size, replace=False))

    # embeddings[indices] = "give me just these rows" (fancy indexing).
    # .astype(np.float64) because the .npy file stores float32 and several
    # numerical routines (distances, PCA) behave more precisely in float64.
    vectors = embeddings[indices].astype(np.float64)
    return vectors, [article_ids[i] for i in indices], [texts[i] for i in indices]


def load_article_vectors(strategy: str = "fixed"):
    """
    Load one vector per ARTICLE: the mean of that article's chunk vectors,
    re-normalized to length 1.

    Returns (vectors, article_ids): vectors has shape (75, 384); article_ids
    is the matching list of slugs, sorted alphabetically (a fixed order, so
    results don't depend on the order chunks happen to sit in the index).

    Why re-normalize: averaging unit vectors gives a vector SHORTER than 1
    (opposite directions partly cancel). Re-scaling to length 1 restores
    the "dot product == cosine similarity" property every other module
    relies on (see src/embedding/README.md).
    """
    chunk_vectors, chunk_article_ids, _ = load_chunk_vectors(strategy)
    article_ids = sorted(set(chunk_article_ids))

    chunk_article_ids = np.array(chunk_article_ids)  # numpy array so we can build a True/False mask below
    centroids = []
    for article_id in article_ids:
        mask = chunk_article_ids == article_id  # True for this article's chunks, False for the rest
        mean_vector = chunk_vectors[mask].mean(axis=0)
        centroids.append(mean_vector / np.linalg.norm(mean_vector))
    return np.vstack(centroids), article_ids


def load_article_texts(article_ids: list[str]) -> list[str]:
    """Full text of each article from corpus/, in the order given."""
    return [(PROJECT_ROOT / "corpus" / f"{a}.txt").read_text(encoding="utf-8") for a in article_ids]


def load_themes() -> dict[str, str]:
    """
    Read themes.json and return {article_id: theme_name}, e.g.
    {"federal_reserve": "central_banking", ...}.

    Reverses the file's {theme: [articles]} layout into a lookup by article,
    which is what the metrics need. These are DRAFT labels (see the
    "_about" note in themes.json).
    """
    with open(THEMES_PATH, encoding="utf-8") as f:
        raw = json.load(f)
    return {article: theme for theme, articles in raw["themes"].items() for article in articles}


def theme_labels_for(article_ids: list[str]) -> list[str]:
    """Theme name for each entry of `article_ids` (chunks inherit their article's theme)."""
    themes = load_themes()
    return [themes[a] for a in article_ids]
