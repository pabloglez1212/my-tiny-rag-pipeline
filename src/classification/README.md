# Classification — the query "router"

**Code:** `classifier.py` · **Needs:** Anthropic API credentials (no corpus or index)

## What it does

Before retrieving, look at the *query* and decide what kind of request it is. `classify_query(query)` makes one LLM call and returns structured data:

```python
{"intent": "navigational" | "factual" | "exploratory",
 "entities": ["Jerome Powell"],                   # named people/orgs/places/dates
 "rewritten_query": "Jerome Powell press conference",   # cleaned/expanded query
 "confidence": 0.9}                               # 0.0 means "fallback, not a real classification"
```

| Intent | Meaning | Example | What a router could do |
|---|---|---|---|
| navigational | wants a *specific known* article/source | "Maggie Haberman Trump article" | trust exact words → lean lexical (BM25) |
| factual | wants a precise fact/explanation | "what is quantitative easing" | balanced retrieval |
| exploratory | browsing, no single answer | "something interesting about the economy" | lean semantic, broader/more diverse results |

This is the **router pattern** used in production search/RAG systems: classify first, then dispatch to different retrieval strategies, rather than treating every query identically. Our evals show *why* it could help — BM25 and vector search win on different query types.

## Where it is wired in today

- `intent_weighted` fusion (`src/fusion/`) calls it and maps intent → BM25/vector weights.
- Nothing uses `entities` or `rewritten_query` yet (query rewriting/expansion and entity-boosting are natural next steps).

## Run it

```
.venv/bin/python src/classification/classifier.py "what is quantitative easing"   # one query
.venv/bin/python src/classification/classifier.py                                  # 9 built-in queries
```

## Design choices (the *why*)

- **Cheapest capable model (`claude-haiku-4-5`).** This runs on *every* query, on the critical path, so cost and latency multiply by traffic. Classifying intent doesn't need deep reasoning.
- **The prompt is the contract.** "ONLY JSON" instruction + explicit definitions of each intent + a few-shot example showing the exact output shape. Examples beat prose for pinning down format, especially with small fast models.
- **Defensive parsing.** Models sometimes wrap JSON in markdown fences despite instructions; the code strips them, then validates that all required keys exist (a missing key would otherwise surface as a confusing `KeyError` far downstream).
- **Never raises — falls back instead.** On *any* failure (network, API error, malformed output) it returns `{"intent": "factual", "entities": [], "rewritten_query": <original query>, "confidence": 0.0}`. A classifier hiccup then degrades to "search the raw query, balanced", not to a crashed search. `confidence == 0.0` is the signal "this was a fallback".

### The silent-fallback trap (important)

Because failures return a normal-looking dict, **a missing API key does not raise anything** — you simply get `intent: factual, confidence: 0.00` for every query. Callers that depend on a real classification must check `confidence`:

- `hybrid_search()` prints a warning when the classifier returns a fallback while an intent-aware fusion was requested.
- `evals/run_evals.py` skips `hybrid_intent_weighted` entirely in that case, rather than reporting a row that would secretly equal plain RRF.

**Status in this environment:** no credentials are configured, so no live classifier output has been produced or evaluated here. The numbers for `intent_weighted` are therefore still unmeasured.

## Authentication

Code never hardcodes a key — keys committed to a file end up in git history forever. `anthropic.Anthropic()` resolves credentials from the environment, in order:

1. **`ANTHROPIC_API_KEY`** env var (a real, billed key from console.anthropic.com), or
2. an **`ant auth login`** profile — install the CLI (`brew install anthropics/tap/ant`; on macOS also `xattr -d com.apple.quarantine "$(brew --prefix)/bin/ant"`), run `ant auth login` once (browser flow), and a token is stored under `~/.config/anthropic/` and picked up automatically. Check with `ant auth status`.

Either way usage is **billed per token** (Haiku-tier, tiny per call). It is *not* covered by a Claude.ai Pro/Max subscription, which doesn't grant API access.

## Cost & latency

One call per query, ~hundreds of ms and a fraction of a cent. Only paid when something asks for intent (currently `intent_weighted` fusion). Worth weighing against free alternatives: if plain `weighted_rrf` captures most of the gain, the LLM call may not pay for itself.

## Further study

- Anthropic docs: structured outputs / tool use for *guaranteed* JSON (instead of "please output JSON" + defensive parsing).
- Query understanding in production search: intent taxonomies, query classification with small fine-tuned models (cheaper and faster than an LLM call), and caching classifications for repeated queries.
- **HyDE** (Gao et al., 2022) and query rewriting/expansion: use an LLM to transform the query before retrieval.
- Learning-to-route: choosing among retrieval strategies per query based on observed performance.
