# Chunking — cutting articles into retrievable pieces

**Code:** `chunker.py` · **Used by:** `src/indexing/index.py` (and `ChunkStrategy` is passed around by search and evals)

## Why chunk at all?

An embedding model squeezes a text into **one** fixed-size vector (384 numbers here). Three problems follow if you embed whole articles:

1. **Dilution.** A 10,000-word article covers dozens of sub-topics; one vector is a blurry average of all of them, so it matches none of them sharply. A query about *one* paragraph should be able to find *that paragraph*.
2. **Hard input limit.** `bge-small-en-v1.5` reads at most **512 tokens** (~2,000 characters). Anything beyond is **silently cut off** — not an error, the model just never sees it.
3. **RAG needs passages.** In retrieval-augmented generation the retrieved text is pasted into an LLM prompt. You want the *relevant passage*, not a whole article that wastes context window.

But chunks that are too small fail the other way: a 100-character slice has no surrounding context ("it rose 3% that year" — what rose? which year?). **Chunk size is a trade-off between precision (small) and context (big)**, and every chunking strategy is a different way of navigating it.

## The three strategies

| Strategy | How it cuts | Strength | Weakness |
|---|---|---|---|
| `FIXED` | Every 500 characters, no overlap | Trivial, predictable size, cheap | Cuts mid-word/sentence; a fact straddling a boundary is split across two chunks and may retrieve well from neither |
| `FIXED_OVERLAP` | 500-character windows sliding by 400 (100-char overlap) | Content at a boundary appears whole in at least one chunk | ~25% more chunks to embed/store; near-duplicate neighbours can crowd results |
| `SEMANTIC` | Splits on paragraph breaks (`\n\n`) | Each chunk is a coherent unit about one thing | **Wildly uneven sizes** — and ~10% overflow the model's 512-token limit (see below) |

(The name "semantic" here means *structure-aware* — it respects paragraph boundaries. True semantic chunking would use embeddings to detect topic shifts; see further study.)

### Measured on this corpus (75 articles)

| Strategy | Chunks | Avg chars | Tokens (mean / p95 / max) | Chunks over 512 tokens |
|---|---|---|---|---|
| `fixed` | 8,784 | 498 | 102 / 121 / 262 | 0 |
| `fixed_overlap` | 10,974 | 498 | 102 / 121 / 267 | 0 |
| `semantic` | 3,506 | 1,245 | 250 / 671 / **2,914** | **359 (10.2%)** |

**That last cell matters.** One in ten `semantic` chunks is longer than the model can read, so the model embeds only the *first 512 tokens* and the rest of the paragraph is invisible to vector search (BM25 still sees it, since it works on the full article). The longest paragraph is ~2,900 tokens — more than five times the limit. A production chunker would split oversized paragraphs and merge tiny ones (noted in `chunk_semantic()`'s docstring as not done here).

## Does the strategy change retrieval quality? (honest answer: not visibly, here)

nDCG@5 on the 56-query suite, `evals/run_evals.py --strategy <name>`:

| Strategy | vector | hybrid_rrf |
|---|---|---|
| `fixed` | 0.854 | 0.879 |
| `fixed_overlap` | 0.858 | 0.867 |
| `semantic` | 0.846 | 0.869 |

These gaps (≤ 0.03) are within the noise of a 56-query eval, so **do not read "fixed beats semantic" into this.** There is a structural reason the eval is blunt for this question too: our labels are at the *article* level, and vector results are collapsed to "best chunk per article" before scoring — so the eval can only ask "did you land in the right article?", never "did you retrieve the *right passage*?". Passage precision is exactly what chunking affects most. Measuring it properly needs chunk/passage-level relevance labels (future work), which is also why chunking is much easier to *argue* about than to *measure*.

## How it works in the code

- `Chunk` (a `@dataclass`, like a C# record) carries `text`, `article_id`, `chunk_index`, `strategy`, and `char_start` (offset into the original article — useful for highlighting or fetching surrounding context later).
- `chunk(text, article_id, strategy)` is the dispatcher: picks the strategy function, then stamps `article_id` on every chunk.
- `chunk_fixed(text, chunk_size=500)`, `chunk_fixed_overlap(text, chunk_size=500, overlap=100)`, `chunk_semantic(text)`. The overlap must be smaller than the size (else the window wouldn't advance) — enforced with a `ValueError`.
- `ChunkStrategy` is an `Enum` whose values are strings (`"fixed"`...), reused as folder names under `data/`.

Try it:

```
PYTHONPATH=src .venv/bin/python -c "
from chunking.chunker import chunk, ChunkStrategy
text = open('corpus/inflation.txt').read()
for c in chunk(text, 'inflation', ChunkStrategy.FIXED_OVERLAP)[:3]:
    print(c.chunk_index, c.char_start, repr(c.text[:50]))"
```

Output (note `char_start` advancing by 400, not 500 — that's the 100-char overlap):

```
0 0 'In economics, inflation is an increase in the aver'
1 400 ', a decrease in the general price level of goods a'
2 800 'able supplies such as during energy crises (also k'
```

`PYTHONPATH=src` makes Python also search `src/` for modules, which is why `chunking.chunker` resolves; it is the same effect as the `sys.path` line at the top of the runnable scripts.

## Choosing parameters

- **Size (500 chars ≈ 100 tokens):** small enough to stay well inside the 512-token limit and keep one idea per chunk. Typical RAG systems use 200–1,000 tokens; the right size depends on your queries (fact lookup → smaller, summarisation → larger) and is found by *evaluating*, not guessing.
- **Overlap (100 chars = 20%):** common rule of thumb is 10–20%. Too much and neighbouring chunks are near-duplicates (redundant results, wasted storage).
- **Changing either means rebuilding the index** (`src/indexing/`), because the stored vectors correspond to the old chunk boundaries.

## Further study

- **Recursive character splitting** (LangChain's `RecursiveCharacterTextSplitter`): try paragraph, then sentence, then word boundaries until pieces fit — the usual practical default; fixes the oversize problem above.
- **Structure-aware chunking:** split on headings/sections (needs markup our plain-text corpus lacks).
- **Semantic chunking proper:** embed sentences and start a new chunk where adjacent-sentence similarity drops (Greg Kamradt's "5 levels of text splitting" is a good walkthrough).
- **Parent-document / small-to-big retrieval:** match on small precise chunks, but hand the LLM the larger parent passage around the match (that is what `char_start` could enable here).
- **Late chunking** (Jina, 2024): embed the whole document first, then pool per chunk, so each chunk's vector keeps document-level context.
- **Propositional chunking:** LLM-rewritten, self-contained single-fact statements ("Dense X Retrieval", Chen et al. 2023).
