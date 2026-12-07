# Python has no "using" statement for imports — `from X import Y` pulls Y
# directly into this file's namespace, so we call it as `SentenceTransformer(...)`
# rather than `sentence_transformers.SentenceTransformer(...)`.
from sentence_transformers import SentenceTransformer

# numpy is Python's array/linear-algebra library — think of it as the thing
# that gives you fast, vectorized math (dot products, norms) over arrays
# without writing manual for-loops, similar in spirit to System.Numerics
# but far more central to how numeric Python code is written.
import numpy as np

# Downloads (and caches locally) the bge-small-en-v1.5 weights, then loads them
# onto CPU/GPU. Note: no "new" keyword — Python constructors are just called
# like functions. This happens once; the model object is reused below.
model = SentenceTransformer("BAAI/bge-small-en-v1.5")

# A Python list literal — closest C# equivalent is `new List<string> { ... }`,
# but there's no type annotation required; Python figures out it's a list of str.
sentences = [
    "The cat sat on the windowsill watching birds outside.",  # topic A
    "A small kitten curled up on the sunny window ledge.",  # topic A (same idea, different words)
    "The stock market rallied sharply after the interest rate announcement.",  # unrelated topic B
]

# encode() batches all three sentences through the model in one call (more
# efficient than calling it per-sentence) and returns a numpy array of shape
# (3, 384) — one 384-dimensional embedding vector per sentence, in order.
embeddings = model.encode(sentences)

# len() on a numpy row gives the vector's dimensionality (384 for this model) —
# think of it like `embeddings[0].Length` on a float[] in C#.
print("Embedding length:", len(embeddings[0]))

# [:5] is Python slice syntax meaning "elements 0 through 4" — roughly
# `embeddings[0].Take(5)` in LINQ terms, but built into the language/numpy
# rather than a library call.
print("First 5 values:", embeddings[0][:5])


def cosine_similarity(a, b):
    """
    Compute cosine similarity between two embedding vectors.

    Cosine similarity measures the angle between two vectors, ignoring their
    magnitude — this matters because embedding models care about *direction*
    (semantic meaning) not vector length. Formula:

        cosine_similarity(a, b) = dot(a, b) / (norm(a) * norm(b))

    Args:
        a: first embedding vector (numpy array)
        b: second embedding vector (numpy array)

    Returns:
        float in [-1, 1], where 1 means identical direction (very similar),
        0 means orthogonal (unrelated), -1 means opposite.
    """
    # np.dot(a, b) is the dot product: sum(a[i] * b[i] for all i).
    # np.linalg.norm(a) is the vector's magnitude (Euclidean length),
    # i.e. sqrt(sum(a[i]**2)). Dividing by both norms cancels out
    # magnitude, leaving only the directional (angular) similarity.
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# Sanity-check: the two "cat" sentences (index 0 and 1) should score
# noticeably higher than either does against the unrelated stock-market
# sentence (index 2), since cosine similarity should track semantic meaning.
similarity_related = cosine_similarity(embeddings[0], embeddings[1])
similarity_unrelated = cosine_similarity(embeddings[0], embeddings[2])

print("Similarity (cat vs kitten):", similarity_related)
print("Similarity (cat vs stock market):", similarity_unrelated)
