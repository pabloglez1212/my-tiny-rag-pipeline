# MyTinyRagPipeline

## What this is
A learning project: a miniature RAG search pipeline over a small public
article corpus. I'm preparing for a search/RAG role at NYT.

## Stack
macOS (arm64, M4 Pro), Python 3, venv in .venv,
sentence-transformers (bge-small-en-v1.5) for local embeddings,
numpy for brute-force vector search.

## How I want you to work with me
- I'm an experienced developer but new to Python and to RAG.
  I come from C#/.NET — use that as a reference when explaining things.
- EXPLAIN your choices. I'm here to learn, not just to ship.
- DO NOT write these for me — leave a TODO and a docstring instead:
  cosine_similarity, the chunker, the RRF fusion function, the eval scorers.
- Always add comments to every function and non-obvious line explaining
  WHAT it does and WHY — not just what the code says, but the reasoning.
  Assume I'm reading this to learn RAG, not just to run it.
- Prefer simple, readable code over clever code.
- When you introduce a Python pattern I might not know from C#,
  call it out explicitly with a comment or a note.