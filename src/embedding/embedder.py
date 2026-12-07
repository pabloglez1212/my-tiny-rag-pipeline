"""
Turns chunks of text into embedding vectors using bge-small-en-v1.5.
This module exposes exactly one public function, embed(), so the rest of
the pipeline never has to know which model is loaded, how batching works,
or that normalization is happening — it just calls embed(texts) and gets
vectors back.
"""

import math

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"
BATCH_SIZE = 32  # how many texts get embedded per model.encode() call — see embed()'s docstring for the tradeoffs

# Loaded once, at import time, and reused by every embed() call. A leading
# underscore is Python's convention for "internal, don't touch this from
# outside the module" — unlike C#'s `private` keyword, it isn't enforced by
# the language, just a signal to other developers (and to you, later).
_model = SentenceTransformer(MODEL_NAME)


def embed(texts: list[str]) -> np.ndarray:
    """
    Embed a list of strings into a 2D array of unit-length vectors.

    Args:
        texts: the strings to embed (e.g. Chunk.text values). Can be any
            length list — internally this is split into batches so large
            corpora don't need to fit through the model all at once.

    Returns:
        np.ndarray of shape (len(texts), 384) — one 384-dimensional
        embedding row per input string, in the same order they were given.
        Every row has unit length (see normalization note below).

    Batching:
        Texts are embedded BATCH_SIZE (32) at a time instead of all at once.
        A single model.encode() call over thousands of chunks would try to
        hold all of their intermediate activations in memory simultaneously,
        which is where "out of memory" crashes come from on large corpora.
        Batching trades a bit of speed (repeated Python-level overhead per
        batch) for a fixed, predictable memory ceiling — the model only
        ever has to process 32 texts' worth of activations at once,
        regardless of whether `texts` has 3 items or 3 million.

    Normalization:
        Each output vector is divided by its own L2 norm (Euclidean length),
        making every vector exactly length 1 — this is what "unit length"
        means. We do this because cosine similarity is defined as:

            cosine_similarity(a, b) = dot(a, b) / (norm(a) * norm(b))

        If norm(a) and norm(b) are both already 1, that denominator becomes
        1 * 1 = 1, which means the formula collapses to just dot(a, b).
        In other words: once vectors are normalized, a plain dot product
        IS the cosine similarity — no division needed at search time. This
        matters a lot at scale, because dot products over a whole corpus
        can be computed as one fast matrix multiplication (or handed to an
        approximate-nearest-neighbor index like FAISS's IndexFlatIP), while
        recomputing norms for every comparison would be wasted, repeated
        work — each corpus vector's norm never changes, so normalizing it
        once here (rather than at every query) is strictly cheaper.
    """
    if not texts:
        # np.vstack requires at least one array to concatenate, so an empty
        # input needs its own early return rather than falling through.
        return np.empty((0, 384))

    num_batches = math.ceil(len(texts) / BATCH_SIZE)
    batch_embeddings_list = []

    for batch_num, start in enumerate(range(0, len(texts), BATCH_SIZE), start=1):
        batch = texts[start : start + BATCH_SIZE]
        print(f"Embedding batch {batch_num}/{num_batches}...")

        # convert_to_numpy=True gives us a plain (len(batch), 384) ndarray
        # rather than a torch.Tensor — simpler to work with via numpy below,
        # and it's what the rest of this pipeline (numpy-based search) expects.
        batch_embeddings = _model.encode(batch, convert_to_numpy=True)

        # L2-normalize each row: divide every vector by its own length so
        # every row ends up with length 1. axis=1 computes one norm per row
        # (per sentence) rather than one norm for the whole batch; keepdims=True
        # keeps the result as a (batch_size, 1) column so it broadcasts
        # correctly against the (batch_size, 384) embeddings during division —
        # without it, numpy's broadcasting rules would fail (shape mismatch)
        # since a 1D norms array doesn't line up with a 2D embeddings array
        # the way we need it to.
        norms = np.linalg.norm(batch_embeddings, axis=1, keepdims=True)
        batch_embeddings = batch_embeddings / norms

        batch_embeddings_list.append(batch_embeddings)

    # Stack the list of (batch_size, 384) arrays into one (len(texts), 384)
    # array — numpy's equivalent of concatenating several List<float[]>
    # segments into one contiguous array, row-wise.
    return np.vstack(batch_embeddings_list)


if __name__ == "__main__":
    # Same idiom as fetch.py: only runs when this file is executed directly
    # (`python src/embedding/embedder.py`), not when embed() is imported elsewhere.
    sample_sentences = [
        "The Federal Reserve raised interest rates to combat inflation.",
        "Jerome Powell testified before Congress about monetary policy.",
        "The recipe calls for two cups of flour and a teaspoon of salt.",
    ]

    vectors = embed(sample_sentences)
    print("Shape:", vectors.shape)
    print("First 5 values of vector 0:", vectors[0][:5])
