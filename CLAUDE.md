# MyTinyRagPipeline

## What this is
A learning project: a miniature RAG search pipeline over a small public
article corpus. I'm preparing for a search/RAG role at NYT.

## Stack
macOS (arm64, M4 Pro), Python 3.11, venv in .venv,
sentence-transformers (bge-small-en-v1.5) for local embeddings,
numpy for brute-force vector search.

## How I want you to work with me
- I'm an experienced developer but new to Python and to RAG.
  I come from C#/.NET — use that as a reference when explaining things.
- EXPLAIN your choices. I'm here to learn, not just to ship.
- IMPLEMENT everything, including the core algorithms (fusion, eval
  scorers, clustering, personalization, etc.). I study the code AFTER it's
  written, so the explanatory comments and docstrings matter even more:
  put the formula, the reasoning, the edge cases and a worked example in
  them. (History: I wrote cosine_similarity, the chunker and
  reciprocal_rank_fusion myself early on — leave those as they are unless
  I ask for changes.)
- When an implementation has a result I could misread (small sample, a
  silent fallback, a tie that's really a default), say so plainly.
- Each feature area gets its own folder with a README that explains the
  theory, how to run it, the parameters, and a comparison/results table
  (see evals/ and src/fusion/). Add a self-test with hand-computed
  expected values where practical.
- I handle git commits and pushes myself — never commit.
- Always add comments to every function and non-obvious line explaining
  WHAT it does and WHY — not just what the code says, but the reasoning.
  Assume I'm reading this to learn RAG, not just to run it.
- Prefer simple, readable code over clever code.
- When you introduce a Python pattern I might not know from C#,
  call it out explicitly with a comment or a note.