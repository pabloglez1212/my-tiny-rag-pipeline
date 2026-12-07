"""
Builds a search index from the corpus: reads every article in corpus/,
chunks it with a given strategy, embeds all chunks, and writes the results
to data/<strategy>/ so later scripts (search, eval) can just load a
prebuilt index from disk instead of re-chunking and re-embedding the whole
corpus on every run — chunking is cheap, but embedding is the expensive
step (a model forward pass per chunk), so caching it here matters.

How to run:
    Prerequisite: corpus/*.txt must already exist — run src/ingestion/fetch.py first
    if it doesn't.

    From the project root, using the venv's Python (not your system
    Python, since sentence-transformers/numpy are only installed there):

        .venv/bin/python src/indexing/index.py

    This builds all three strategies in one go (fixed, fixed_overlap,
    semantic), writing to data/fixed/, data/fixed_overlap/, data/semantic/.
    Each run overwrites that strategy's embeddings.npy and metadata.json —
    safe to re-run any time the corpus or chunker logic changes.

    To build (or inspect) just one strategy instead of all three, import
    build_index directly. PYTHONPATH=src tells Python to also look for
    modules in src/ (so `indexing.index`, `chunking.chunker`, ... resolve):

        PYTHONPATH=src .venv/bin/python -c "from indexing.index import build_index, ChunkStrategy; build_index(ChunkStrategy.SEMANTIC)"
"""

import json
import time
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

from chunking.chunker import Chunk, ChunkStrategy, chunk  # noqa: E402
from embedding.embedder import embed  # noqa: E402

# .parents[i] walks up the folder tree: [0]=indexing/, [1]=src/, [2]=project root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = PROJECT_ROOT / "corpus"
DATA_DIR = PROJECT_ROOT / "data"


def build_index(strategy: ChunkStrategy) -> None:
    """
    Build and save a full index for one chunking strategy.

    Args:
        strategy: which ChunkStrategy to chunk every article with. Running
            this once per strategy (see __main__ below) is what lets you
            later compare FIXED vs FIXED_OVERLAP vs SEMANTIC retrieval
            quality against each other, since each gets its own directory.

    Side effects (writes to data/<strategy.value>/):
        embeddings.npy — a numpy array of shape (n_chunks, 384): one
            384-dim row per chunk, in the same order as metadata.json.
        metadata.json — a JSON list of {text, article_id, chunk_index}
            dicts, one per chunk, in that same order.

    Why two separate files instead of one:
        embeddings.npy and metadata.json serve different purposes and are
        best handled by different tools. The embeddings are a dense,
        fixed-shape numeric matrix — np.load reads that format directly
        into a fast, contiguous array ready for vectorized math (dot
        products for similarity search). The metadata is a list of small,
        variable-length text records you'll want to read, grep, or debug
        like ordinary data. Cramming both into one file would mean either
        JSON-encoding a 384-column float matrix as text (slow to parse,
        much larger on disk) or packing article titles into a binary
        format (unreadable without code to decode it). Keeping them apart
        also mirrors how you'll use them: load embeddings.npy for math,
        load metadata.json to find out what a given row actually says.

    IMPORTANT invariant: row i of embeddings.npy must always describe the
        same chunk as metadata.json[i]. Both are built from the same
        all_chunks list, in the same order, and never re-sorted afterward —
        if you ever modify this function, preserve that alignment, since
        nothing here re-checks it at load time.
    """
    start_time = time.time()

    txt_files = sorted(CORPUS_DIR.glob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(f"No .txt files found in {CORPUS_DIR} — run src/ingestion/fetch.py first")

    # Chunk every article first and collect everything into one flat list,
    # rather than embedding article-by-article — see the embedding step
    # below for why that matters.
    all_chunks: list[Chunk] = []
    for txt_file in txt_files:
        article_id = txt_file.stem  # filename without extension, e.g. "federal_reserve"
        text = txt_file.read_text(encoding="utf-8")
        all_chunks.extend(chunk(text, article_id=article_id, strategy=strategy))

    # One embed() call over ALL chunks from ALL articles, instead of one
    # call per article. embed() already batches internally in groups of 32
    # (see embedder.py) — feeding it everything at once lets those batches
    # be filled efficiently across article boundaries, rather than leaving
    # a small, underfilled batch at the end of every single article.
    texts = [c.text for c in all_chunks]
    embeddings = embed(texts)  # shape: (len(all_chunks), 384)

    out_dir = DATA_DIR / strategy.value
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "embeddings.npy", embeddings)

    metadata = [
        {"text": c.text, "article_id": c.article_id, "chunk_index": c.chunk_index}
        for c in all_chunks
    ]
    # ensure_ascii=False keeps non-ASCII characters (accents, curly quotes
    # pulled from Wikipedia text) as literal UTF-8 rather than \uXXXX escapes
    # — purely a readability choice for anyone opening this file by hand.
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False)

    elapsed = time.time() - start_time
    avg_len = sum(len(c.text) for c in all_chunks) / len(all_chunks)

    print(f"[{strategy.value}] {len(all_chunks)} chunks from {len(txt_files)} articles")
    print(f"[{strategy.value}] avg chunk length: {avg_len:.0f} chars")
    print(f"[{strategy.value}] embeddings shape: {embeddings.shape}")
    print(f"[{strategy.value}] took {elapsed:.1f}s")
    print()


if __name__ == "__main__":
    # Build all three strategies in one run so their outputs (data/fixed/,
    # data/fixed_overlap/, data/semantic/) are all available to compare.
    for strategy in ChunkStrategy:
        build_index(strategy)
