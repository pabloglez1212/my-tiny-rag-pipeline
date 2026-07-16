"""
Splits article text into smaller pieces ("chunks") for embedding and
retrieval. Whole articles are too big and too topically diverse to embed as
a single vector — a 10,000-word Wikipedia article covers many sub-topics,
and cramming it into one embedding would blur all of them together, making
retrieval imprecise. Chunking trades that off against chunks that are too
small to carry enough context on their own.

Three strategies are implemented here so they can be compared against each
other later using the corpus in corpus/:
  - FIXED:          naive fixed-size character windows, no overlap
  - FIXED_OVERLAP:  fixed-size windows with overlapping boundaries
  - SEMANTIC:       splits on paragraph boundaries instead of a fixed size
"""

from dataclasses import dataclass
from enum import Enum


class ChunkStrategy(Enum):
    """
    Which chunking algorithm produced a given Chunk. Python's Enum is the
    equivalent of a C# enum, but note: values here are plain strings rather
    than auto-numbered ints, so strategy.value is directly usable as a
    filesystem-safe, human-readable folder name (see index.py, which builds
    paths like data/fixed/, data/semantic/ from strategy.value). Members are
    still compared by identity (ChunkStrategy.FIXED), not by that string.
    """
    FIXED = "fixed"
    FIXED_OVERLAP = "fixed_overlap"
    SEMANTIC = "semantic"


@dataclass
class Chunk:
    """
    One piece of an article, ready to be embedded.

    @dataclass auto-generates __init__, __repr__, and __eq__ from the field
    list below — the Python equivalent of a C# record, but mutable by
    default (we rely on that mutability in chunk() below to fill in
    article_id after the fact).
    """
    text: str  # the chunk's actual text content, what gets embedded
    article_id: str  # which article (slug) this chunk came from
    chunk_index: int  # 0-based position of this chunk within its article
    strategy: ChunkStrategy  # which algorithm produced this chunk
    char_start: int  # offset (in characters) into the original article text where this chunk begins


def chunk_fixed(text: str, chunk_size: int = 500) -> list[Chunk]:
    """
    Naive fixed-size chunking: cut `text` into consecutive, non-overlapping
    windows of `chunk_size` characters each, with no regard for word or
    sentence boundaries.

    This is the simplest possible strategy and a useful baseline, but it
    will frequently cut words and sentences in half at chunk boundaries,
    which can hurt embedding quality (a chunk ending mid-word carries less
    coherent meaning) and can split a fact across two chunks so neither one
    retrieves well on its own.

    Args:
        text: the full article text to split.
        chunk_size: how many characters go in each chunk.
            - Too small (e.g. 50): you get many tiny, low-context chunks;
              embeddings become noisy/generic, and the index balloons with
              vectors that don't carry enough meaning to match real queries.
            - Too big (e.g. 5000): each chunk mixes multiple sub-topics into
              one embedding (semantic dilution), retrieval gets less
              precise, and you risk exceeding the embedding model's max
              input length (bge-small-en-v1.5 truncates past 512 tokens).

    Returns:
        A list of Chunk objects in order, each with article_id left as ""
        (the chunk() dispatcher fills this in — see its docstring).
    """
    chunks: list[Chunk] = []
    chunk_index = 0
    for start in range(0, len(text), chunk_size):
        piece = text[start : start + chunk_size]
        if piece.strip():  # skip chunks that are pure whitespace
            chunks.append(
                Chunk(
                    text=piece,
                    article_id="",
                    chunk_index=chunk_index,
                    strategy=ChunkStrategy.FIXED,
                    char_start=start,
                )
            )
            chunk_index += 1
    return chunks


def chunk_fixed_overlap(text: str, chunk_size: int = 500, overlap: int = 100) -> list[Chunk]:
    """
    Fixed-size chunking with overlapping windows: like chunk_fixed, but each
    window shares `overlap` characters with the previous one instead of
    starting immediately after it ends.

    The overlap exists so that content sitting right at a chunk boundary
    still appears in full in at least one chunk. Without it, a sentence
    that straddles a cut gets split across two chunks and may not retrieve
    well from either.

    Args:
        text: the full article text to split.
        chunk_size: how many characters go in each chunk (same tradeoffs
            as in chunk_fixed — too small loses context, too big dilutes
            meaning and risks exceeding the embedding model's token limit).
        overlap: how many characters of the previous chunk are repeated at
            the start of the next one.
            - Too small (e.g. 0): same boundary-splitting problem as
              chunk_fixed — no protection for content that straddles a cut.
            - Too big (close to chunk_size): consecutive chunks become
              near-duplicates of each other, wasting embedding/storage cost
              and often returning redundant, repetitive results at query
              time instead of diverse ones.

    Returns:
        A list of Chunk objects in order, each with article_id left as ""
        (the chunk() dispatcher fills this in — see its docstring).
    """
    if overlap >= chunk_size:
        # A step of zero or negative would mean the window never advances
        # (or silently produces zero chunks, since range() with a
        # non-positive step and start < stop yields nothing) — fail loudly
        # instead of returning a confusing empty/infinite result.
        raise ValueError("overlap must be smaller than chunk_size")

    step = chunk_size - overlap  # how far the window slides forward each iteration
    chunks: list[Chunk] = []
    chunk_index = 0
    for start in range(0, len(text), step):
        piece = text[start : start + chunk_size]
        if piece.strip():
            chunks.append(
                Chunk(
                    text=piece,
                    article_id="",
                    chunk_index=chunk_index,
                    strategy=ChunkStrategy.FIXED_OVERLAP,
                    char_start=start,
                )
            )
            chunk_index += 1
    return chunks


def chunk_semantic(text: str) -> list[Chunk]:
    """
    Splits `text` on paragraph boundaries ("\\n\\n") instead of a fixed
    character count, so each chunk is a whole paragraph rather than an
    arbitrary slice.

    This tends to produce more semantically coherent chunks than the fixed
    strategies (a paragraph is usually "about" one thing), but at the cost
    of unpredictable chunk sizes: Wikipedia paragraphs vary wildly — a
    "History" section paragraph might be 800 words while a lead sentence is
    15 — so some chunks will be far too big for a focused embedding and
    others too small to carry much meaning on their own. (A more complete
    implementation would merge tiny paragraphs together and further split
    oversized ones; not done here.)

    Args:
        text: the full article text to split. No size parameter — the
            paragraph boundaries in the source text entirely determine
            chunk sizes.

    Returns:
        A list of Chunk objects in order, each with article_id left as ""
        (the chunk() dispatcher fills this in — see its docstring).
    """
    chunks: list[Chunk] = []
    chunk_index = 0
    search_from = 0  # where in `text` to resume searching for the next paragraph's position
    for para in text.split("\n\n"):
        # str.split() discards the "\n\n" delimiters it split on, so we've
        # lost each paragraph's original offset — recover it by searching
        # forward from where the previous paragraph ended. This is
        # necessary because consecutive blank lines (e.g. "\n\n\n\n") would
        # otherwise throw off a naive running character count.
        para_start = text.find(para, search_from)
        stripped = para.strip()
        if stripped:
            chunks.append(
                Chunk(
                    text=stripped,
                    article_id="",
                    chunk_index=chunk_index,
                    strategy=ChunkStrategy.SEMANTIC,
                    char_start=para_start,
                )
            )
            chunk_index += 1
        search_from = para_start + len(para)
    return chunks


def chunk(text: str, article_id: str, strategy: ChunkStrategy) -> list[Chunk]:
    """
    Dispatches to the right chunking function based on `strategy`, then
    stamps `article_id` onto every resulting Chunk.

    The three strategy functions above don't take article_id themselves —
    they're pure text-in, chunks-out functions with no notion of which
    article they came from, which keeps them independently testable (e.g.
    `chunk_fixed("some string")` works with no article context at all).
    This function is the one place that connects a chunking result back to
    a specific article.

    Args:
        text: the full article text to chunk.
        article_id: identifier (e.g. the corpus slug, like "federal_reserve")
            to attach to every chunk produced from this text.
        strategy: which ChunkStrategy enum member to use.

    Returns:
        A list of Chunk objects, in order, each with article_id set.
    """
    if strategy is ChunkStrategy.FIXED:
        chunks = chunk_fixed(text)
    elif strategy is ChunkStrategy.FIXED_OVERLAP:
        chunks = chunk_fixed_overlap(text)
    elif strategy is ChunkStrategy.SEMANTIC:
        chunks = chunk_semantic(text)
    else:
        raise ValueError(f"Unknown chunk strategy: {strategy}")

    for c in chunks:
        c.article_id = article_id
    return chunks
