"""
Searches a pre-built index (see index.py) for the chunks most similar to a
query string.

How to run:
    Prerequisite: an index must already exist under data/<strategy>/ — run
    src/indexing/index.py first if it doesn't.

    From the project root, with no arguments, runs the 10 built-in test
    queries (see __main__ below) against one strategy and prints the
    top-5 matches for each:

        .venv/bin/python src/search/vector_search.py

    With a query string argument, runs just that one query instead:

        .venv/bin/python src/search/vector_search.py "what is the federal funds rate"
"""

import json
from functools import lru_cache
import sys
from pathlib import Path

# This script lives one folder below src/ (e.g. src/search/), so when you run it
# directly (`python src/search/vector_search.py`) Python puts ONLY this folder
# on its module search path — it couldn't find sibling packages like
# `chunking` or `embedding`. Adding src/ (this file's grandparent folder)
# fixes that. It's the Python equivalent of adding a project reference;
# the `noqa` markers tell the linter "yes, imports after code are intentional".
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from chunking.chunker import ChunkStrategy  # noqa: E402
from embedding.embedder import embed  # noqa: E402

DATA_DIR = Path(__file__).resolve().parents[2] / "data"  # parents[2]: vector_search.py -> search/ -> src/ -> project root


@lru_cache(maxsize=None)
def load_index(strategy: ChunkStrategy) -> tuple[np.ndarray, tuple[dict, ...]]:
    """
    Load embeddings.npy + metadata.json for one strategy from disk.

    @lru_cache memoizes this by `strategy` — the Python equivalent of a
    lazily-populated Dictionary<ChunkStrategy, (…)> cache. The first
    search() call for a given strategy pays the disk-read cost; every
    later call for that same strategy reuses the already-loaded arrays
    instead of re-reading the files, which matters here since __main__
    below calls search() 10 times in a row.

    Returns:
        (embeddings, metadata) where embeddings has shape (n_chunks, 384)
        and metadata is a tuple of {text, article_id, chunk_index} dicts,
        aligned by position: metadata[i] describes embeddings[i].
    """
    index_dir = DATA_DIR / strategy.value
    embeddings = np.load(index_dir / "embeddings.npy")
    # Note: lru_cache hands back this *same* array object on every repeated
    # call rather than a copy, so in principle a caller mutating it would
    # silently corrupt the cache for every future call. numpy has a way to
    # guard against that (embeddings.setflags(write=False), making writes
    # raise) — but on this machine it made the BLAS backend behind `@`
    # (matrix multiply) throw spurious "divide by zero"/"overflow" runtime
    # warnings on every search, even though results came out identical
    # either way. Not worth the alarming noise for a guard against a bug
    # that isn't happening — just don't mutate what load_index() returns.

    with open(index_dir / "metadata.json", encoding="utf-8") as f:
        metadata = tuple(json.load(f))  # tuple rather than list, for the same read-only-cache reason as above

    return embeddings, metadata


def cosine_similarity(query_vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """
    Score one query vector against every row of a matrix of chunk embeddings.

    Args:
        query_vec: shape (384,) — a single embedding vector (the query).
        matrix: shape (n_chunks, 384) — one embedding row per chunk.

    Returns:
        np.ndarray of shape (n_chunks,) — one similarity score per row of
        `matrix`, in the same order as those rows, so scores[i] corresponds
        to matrix[i] (and therefore to metadata[i] from load_index()).
        Cosine similarity ranges from -1 to 1 in theory; in practice,
        embeddings from the same model rarely land in negative territory
        against each other. Higher = more similar.

    The dot-product shortcut:
        The full formula (see cosine_similarity(a, b) in
        src/embedding/explore_embeddings.py, which computes it the "long way" for two
        individual vectors) is:

            cosine_similarity(a, b) = dot(a, b) / (norm(a) * norm(b))

        embed() (embedder.py) already L2-normalizes every vector it
        produces to unit length (norm == 1) before returning it, and both
        query_vec and every row of `matrix` here were built by embed(). So
        norm(a) == norm(b) == 1 always holds, the denominator collapses to
        1 * 1 = 1, and the formula reduces to just dot(a, b) — no norm
        computation needed at all.

        That lets this function skip straight to a dot product, and doing
        it against the *whole matrix at once* (matrix @ query_vec) hands
        the work to numpy's vectorized matrix-vector multiply — one fast
        C-level operation over all n_chunks rows, instead of a Python for
        loop calling dot() once per chunk.

        This function does NOT re-normalize its inputs; it trusts the
        assumption above rather than re-checking it. Feed it a vector that
        didn't come from embed() (not unit length) and it will return a
        number silently — just not a correct cosine similarity.
    """
    # On this machine, numpy 2.x's `@` is backed by Apple's Accelerate BLAS
    # (np.show_config() confirms it), which has a documented quirk: it can
    # raise spurious "divide by zero"/"overflow"/"invalid value" runtime
    # warnings on ordinary matmuls, unrelated to whether the actual data
    # contains any bad values. Verified this is cosmetic here — the output
    # never actually contains NaN/Inf and matches a plain-numpy computation
    # exactly — so these three specific warning categories are suppressed
    # right around the multiply, rather than left to alarm you on every
    # search for a problem that isn't happening.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return matrix @ query_vec


def search(query: str, strategy: ChunkStrategy, k: int = 5) -> list[dict]:
    """
    Find the top-k chunks most similar to `query` in a given strategy's index.

    Args:
        query: the search query text.
        strategy: which prebuilt index (data/<strategy>/) to search.
        k: how many results to return, highest-scoring first.

    Returns:
        A list of up to k dicts, sorted by score descending, each shaped
        {"score": float, "text": str, "article_id": str, "chunk_index": int}.
    """
    embeddings, metadata = load_index(strategy)

    # Embed the query using embed() from embedder.py — the exact same
    # function, and therefore the exact same model (BAAI/bge-small-en-v1.5),
    # that produced every vector in `embeddings` when the index was built.
    # This isn't optional: embeddings from two different models live in
    # unrelated vector spaces, even when they happen to share a dimension
    # count. Dimension #42 of one model's output has no relationship to
    # dimension #42 of another model's — nothing stops the math below from
    # running anyway, but the "similarity" scores it produces would be
    # meaningless noise, not an error you'd get warned about. Swapping in a
    # different (or differently configured) model just for query-time
    # embedding would silently return garbage results with no crash.
    query_vec = embed([query])[0]  # embed() takes/returns a batch; we only want the one row for our single query

    scores = cosine_similarity(query_vec, embeddings)

    # np.argsort sorts ascending (lowest first) and returns the *indices*
    # that would produce that order, not the sorted values themselves.
    # [::-1] reverses to descending, [:k] keeps the top k. Roughly
    # `scores.OrderByDescending(x => x).Take(k)` in LINQ terms, except
    # argsort hands you index positions to look up in both `scores` and
    # `metadata`, rather than handing back the values directly.
    top_k_indices = np.argsort(scores)[::-1][:k]

    return [
        {
            "score": float(scores[i]),  # cast off numpy's float32 so callers/printing aren't tied to numpy types
            "text": metadata[i]["text"],
            "article_id": metadata[i]["article_id"],
            "chunk_index": metadata[i]["chunk_index"],
        }
        for i in top_k_indices
    ]


def _print_results(query: str, strategy: ChunkStrategy, k: int = 5) -> None:
    """Run one query and print its top-k results — shared by both CLI modes below."""
    print(f"Query: {query!r}")
    for rank, result in enumerate(search(query, strategy, k=k), start=1):
        snippet = result["text"][:80].replace("\n", " ")
        print(
            f"  {rank}. [{result['score']:.3f}] "
            f"{result['article_id']} (chunk {result['chunk_index']}): {snippet}..."
        )
    print()


if __name__ == "__main__":
    strategy = ChunkStrategy.FIXED_OVERLAP  # arbitrary pick for this demo — swap to FIXED or SEMANTIC to compare

    # sys.argv is Python's equivalent of C#'s `string[] args` in Main — with
    # one difference to know: sys.argv[0] is always the script's own path
    # (here, "vector_search.py"), so any actual arguments start at sys.argv[1], not
    # sys.argv[0] like they would in C#.
    if len(sys.argv) > 1:
        # `python src/search/vector_search.py "some query"` -> run just that one query.
        _print_results(sys.argv[1], strategy)
    else:
        # No argument given -> fall back to the 10 built-in test queries,
        # covering three levels of query specificity.
        test_queries = [
            # specific / navigational — names a concrete entity/event;
            # there's usually one clearly "right" chunk to find.
            "Jerome Powell inflation speech",
            "OpenAI ChatGPT release",
            "Supreme Court abortion ruling",
            # factual — answerable by a definition or explanation; tests
            # whether the chunk that actually explains the concept ranks top.
            "what is the federal funds rate",
            "what causes inflation",
            "how is GDP calculated",
            # exploratory / vague — no single "right" chunk; tests how
            # gracefully retrieval degrades when the query is underspecified,
            # rather than what exact answer it returns.
            "something about the economy recently",
            "AI news",
            "is a recession coming",
            "climate change impact",
        ]
        for query in test_queries:
            _print_results(query, strategy)
