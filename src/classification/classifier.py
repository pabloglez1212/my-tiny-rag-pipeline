"""
Classifies a search query into structured intent data using an LLM call —
the "router" stage of the pipeline: decide WHAT KIND of query this is
before deciding HOW to retrieve for it (e.g. a navigational query might skip
retrieval entirely and jump straight to an article; an exploratory query
might want a broader, more diverse set of results than a focused factual
one). This mirrors the general "router" pattern used in production RAG/
search systems (including ones Spotify's engineering team has written about
publicly): classify intent first, then dispatch to different retrieval
strategies downstream, rather than treating every query identically.

How to run:
    Prerequisite: Anthropic API credentials must be available — see
    "Authentication" below. No corpus/index needed; this module only calls
    the LLM, it doesn't search anything.

    From the project root, with no arguments, classifies 9 built-in test
    queries (3 navigational, 3 factual, 3 exploratory):

        .venv/bin/python src/classification/classifier.py

    With a query string argument, classifies just that one query instead:

        .venv/bin/python src/classification/classifier.py "what is quantitative easing"

Authentication:
    This code NEVER hardcodes an API key — API keys are secrets, and a key
    committed to a file (even a "private" one) ends up in git history,
    shared screens, and copy-pasted Slack messages forever. Credentials
    always come from the environment instead, resolved automatically by
    `anthropic.Anthropic()` with no arguments, in this order:

        1. ANTHROPIC_API_KEY env var (a real, billed API key from
           console.anthropic.com), or
        2. an `ant auth login` profile (see below) — no key to manage at
           all, just a one-time browser login.

    If you don't have a separate Anthropic API key: install the `ant` CLI
    (`brew install anthropics/tap/ant` on macOS) and run `ant auth login`
    once — it opens a browser, authenticates, and stores a token under
    `~/.config/anthropic/` that `anthropic.Anthropic()` picks up
    automatically from then on, with nothing to set in this file or in
    your shell's environment variables.

    Worth knowing: this still authenticates against the Anthropic API/
    Console (the same product `ANTHROPIC_API_KEY` uses), which is billed
    per token — `ant auth login` just removes the step of generating and
    copy-pasting a key, it doesn't make usage free. It is a genuinely
    different thing from a Claude.ai chat subscription (Pro/Max) — those
    don't grant API access on their own. Run one real classify_query() call
    and check console.anthropic.com for the (tiny — Haiku-tier) cost if
    you're unsure whether your account is provisioned for this.
"""

import json
import sys

import anthropic

# claude-haiku-4-5 (current alias for "cheapest, fastest Claude model" —
# ancestor to the retired "claude-3-haiku" naming). This function runs on
# EVERY incoming search query, before any retrieval happens — it sits on
# the critical path of every request, unlike a one-off batch job. That
# makes both cost and latency multiply by query volume in a way they
# wouldn't for an occasional task, which is why the cheapest capable model
# is the right default here rather than a larger, slower, pricier one:
# classifying intent (navigational vs factual vs exploratory) and pulling
# out a few named entities doesn't need deep reasoning, so paying for it
# would mostly buy latency you don't want on a hot path.
MODEL = "claude-haiku-4-5"

# The system prompt is the entire contract for this function's output.
# Three things make it reliable enough to json.loads() unattended:
#   1. An explicit "ONLY JSON, nothing else" instruction — LLMs left
#      unconstrained default to conversational preamble ("Sure, here's
#      the classification:") or markdown code fences, both of which break
#      a naive json.loads() call.
#   2. Concrete definitions of the three intent categories, so "navigational
#      vs. exploratory" isn't left to the model's own judgment call about
#      what those words mean.
#   3. Few-shot examples showing the EXACT output shape. Instructions alone
#      ("return JSON with an intent field") leave the model guessing at
#      formatting details — field order, whether entities is a list of
#      strings vs. objects, whether confidence is a float or a string like
#      "high". A worked example removes that ambiguity entirely: the model
#      pattern-matches against a concrete shape instead of inferring one
#      from prose, which is far more reliable for small/fast models like
#      Haiku that have less capacity for keeping abstract formatting rules
#      in mind across a whole response.
SYSTEM_PROMPT = """You classify search queries for a news search engine. Given a query, output ONLY a single valid JSON object — no preamble, no markdown code fences, no explanation, nothing before or after the JSON.

The JSON object must have exactly these fields:
- "intent": one of "navigational", "factual", or "exploratory"
- "entities": a list of named entities mentioned in the query (people, organizations, places, dates) — empty list if none
- "rewritten_query": a cleaner or expanded version of the query, resolving abbreviations and vague phrasing into something more useful for a search index
- "confidence": a number between 0.0 and 1.0 for how confident you are in the intent classification

Intent definitions:
- navigational: the user wants a SPECIFIC known article, author, or source — they already know what they're looking for and just need to find it. Example query shapes: "Maggie Haberman latest article", "Roe v Wade NYT".
- factual: the user wants a specific fact, definition, or explanation answered — a question with a fairly precise right answer. Example query shapes: "what is quantitative easing", "when did the Fed raise rates".
- exploratory: the user wants to browse or discover — no single correct answer, no specific source in mind, just a general topic they want to see coverage of. Example query shapes: "something about the economy", "interesting Fed news".

Entities are named people, organizations, places, or dates mentioned explicitly in the query — not general topics. "Jerome Powell" is an entity; "inflation" is a topic, not an entity.

Example 1 (navigational):
Query: "Maggie Haberman Trump article"
{"intent": "navigational", "entities": ["Maggie Haberman", "Trump"], "rewritten_query": "Maggie Haberman's recent reporting on Donald Trump", "confidence": 0.9}

Example 2 (exploratory):
Query: "something interesting about the economy lately"
{"intent": "exploratory", "entities": [], "rewritten_query": "recent notable economic news and developments", "confidence": 0.85}"""

# Loaded once, at import time, and reused by every classify_query() call —
# same reasoning as _model in embedder.py: avoid paying client setup cost
# per call. anthropic.Anthropic() with no arguments is what resolves
# credentials automatically (env var, then ant auth login profile) — see
# the "Authentication" section in this file's module docstring.
_client = anthropic.Anthropic()


def classify_query(query: str) -> dict:
    """
    Classify a search query's intent using an LLM call.

    Args:
        query: the raw search query text.

    Returns:
        {"intent": "navigational" | "factual" | "exploratory",
         "entities": [...], "rewritten_query": "...", "confidence": 0.0-1.0}

        On any failure (network error, API error, or a response that isn't
        valid JSON), returns a safe fallback instead of raising:
        {"intent": "factual", "entities": [], "rewritten_query": query,
         "confidence": 0.0}

        The fallback matters because this function sits upstream of every
        search request — if it raised on a bad API response, one LLM
        hiccup (a timeout, a rate limit, a model returning slightly
        malformed JSON) would take down the entire search pipeline, not
        just the classification step. Falling back to "factual" (the most
        neutral, least presumptuous intent) with the original query intact
        as rewritten_query lets the rest of the pipeline degrade gracefully
        — worst case, you searched the exact query the user typed, exactly
        as you would have with no classifier at all. confidence=0.0 is the
        signal to downstream code that this was a fallback, not a real
        classification, in case it wants to treat the two differently.
    """
    try:
        response = _client.messages.create(
            model=MODEL,
            max_tokens=512,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": query}],
        )
        raw_text = response.content[0].text.strip()

        # Models sometimes wrap JSON in markdown code fences (```json ... ```)
        # even when explicitly instructed not to — this is a well-known LLM
        # reliability quirk (fenced code blocks are extremely common in
        # training data for "here's some JSON" responses, so the pattern
        # leaks through despite instructions). Strip them defensively rather
        # than trusting the instruction to always work.
        if raw_text.startswith("```"):
            raw_text = raw_text.strip("`")
            if raw_text.startswith("json"):
                raw_text = raw_text[4:]
            raw_text = raw_text.strip()

        result = json.loads(raw_text)

        # Validate the shape rather than trusting it blindly — a
        # syntactically valid JSON object that's missing a key would
        # otherwise cause a confusing KeyError somewhere downstream,
        # far from where the actual problem (a malformed LLM response)
        # occurred.
        required_keys = {"intent", "entities", "rewritten_query", "confidence"}
        if not required_keys.issubset(result.keys()):
            raise ValueError(f"missing keys: {required_keys - result.keys()}")

        return result

    except Exception:
        # Deliberately broad: network errors, API errors, JSON parse
        # errors, and the ValueError above are all "the classifier didn't
        # work this time" from the caller's perspective, and all get the
        # same safe fallback rather than propagating up and crashing
        # search for this query.
        return {
            "intent": "factual",
            "entities": [],
            "rewritten_query": query,
            "confidence": 0.0,
        }


def pretty_print_classification(query: str, result: dict) -> None:
    """Print a query and its classification result in a readable format."""
    print(f"Query: {query!r}")
    print(f"  intent:          {result['intent']}")
    print(f"  entities:        {result['entities']}")
    print(f"  rewritten_query: {result['rewritten_query']!r}")
    print(f"  confidence:      {result['confidence']:.2f}")
    print()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # `python src/classification/classifier.py "some query"` -> classify just that one query.
        query = sys.argv[1]
        pretty_print_classification(query, classify_query(query))
    else:
        test_queries = [
            # NAVIGATIONAL — a specific known article, author, or event
            "Jerome Powell press conference today",
            "Maggie Haberman Trump article",
            "Federal Reserve announcement Wednesday",
            # FACTUAL — a specific fact or explanation, fairly precise answer
            "what is quantitative easing",
            "how does the federal funds rate work",
            "what happened to inflation in 2023",
            # EXPLORATORY — browsing/discovery, no single correct answer
            "something interesting about the economy lately",
            "I want to learn about how the Fed works",
            "what should I know about interest rates",
        ]
        for query in test_queries:
            pretty_print_classification(query, classify_query(query))
