"""
Downloads a small corpus of Wikipedia articles as plain-text files, to be
chunked and embedded later in the pipeline. Re-running this script is safe:
articles already saved to disk are skipped.
"""

import re
from pathlib import Path

import wikipediaapi

# The topics you're prepping around (Fed/economy/markets, NYT, AI, climate,
# Supreme Court, Ukraine war) mapped to concrete Wikipedia article titles.
# Titles must match Wikipedia's exact page names, capitalization included —
# the API does a lookup by title, not a search, so "interest rate" (lowercase)
# would 404 even though "Interest rate" resolves fine.
ARTICLE_TITLES = [
    # Federal Reserve / monetary policy
    "Federal Reserve",
    "Federal Open Market Committee",
    "Jerome Powell",
    "Monetary policy",
    # Inflation, rates, and broader economy
    "Inflation",
    "Interest rate",
    "Consumer price index",
    "Economy of the United States",
    "Gross domestic product",
    "Recession",
    "Unemployment",
    "Quantitative easing",
    # Markets
    "Stock market",
    "Bond (finance)",
    "Dow Jones Industrial Average",
    # NYT / AI
    "The New York Times",
    "OpenAI",
    "Artificial intelligence",
    "Machine learning",
    "Large language model",
    "ChatGPT",
    # Climate
    "Climate change",
    "Global warming",
    # Supreme Court
    "Supreme Court of the United States",
    # Ukraine war
    "Russian invasion of Ukraine",
    # ------------------------------------------------------------------
    # Corpus expansion (25 -> 75 articles), added for clustering + evals.
    #
    # WHY more articles: with only 25 articles, a clustering algorithm
    # would mostly rediscover the article boundaries (each article = one
    # cluster), which teaches you nothing. With ~75 articles spread over
    # ~8 themes, clusters have to be *discovered* from meaning. Themes are
    # deliberately OVERLAPPING (e.g. "Nvidia" sits between AI and markets,
    # "Misinformation" between media and AI) because real corpora have fuzzy
    # topic borders — that fuzziness is what makes clustering, fusion and
    # eval results interesting rather than trivially perfect.
    # ------------------------------------------------------------------
    # Finance / economic history
    "Great Depression",
    "Great Recession",
    "Subprime mortgage crisis",
    "Stagflation",
    "Federal funds rate",
    "Bitcoin",
    "Cryptocurrency",
    # AI / tech / information retrieval (the topic you're studying!)
    "Deep learning",
    "Neural network (machine learning)",
    "Natural language processing",
    "Transformer (deep learning architecture)",
    "Generative artificial intelligence",
    "Information retrieval",
    "Search engine",
    "Nvidia",
    "Google Search",
    # Climate / energy
    "Renewable energy",
    "Solar power",
    "Nuclear power",
    "Paris Agreement",
    "Greenhouse gas",
    "Electric vehicle",
    # US politics / law
    "United States Congress",
    "Donald Trump",
    "Joe Biden",
    "Roe v. Wade",
    "First Amendment to the United States Constitution",
    "Constitution of the United States",
    # Geopolitics
    "NATO",
    "European Union",
    "Vladimir Putin",
    "Volodymyr Zelenskyy",
    "Israel–Hamas war",
    "China",
    # Health / science
    "COVID-19 pandemic",
    "Vaccine",
    "CRISPR",
    "NASA",
    "James Webb Space Telescope",
    "Mental health",
    # Media / culture
    "Journalism",
    "Newspaper",
    "Social media",
    "Misinformation",
    "The Washington Post",
    "Netflix",
    "Wordle",
    # Sports
    "FIFA World Cup",
    "Olympic Games",
    "National Basketball Association",
]

# corpus/ lives at the project root, one level up from src/. __file__ is this
# script's own path; .resolve() makes it absolute, .parent walks up a
# directory. This is the Python equivalent of building a path off
# AppDomain.CurrentDomain.BaseDirectory in C# rather than hardcoding a
# relative path that breaks depending on your current working directory.
CORPUS_DIR = Path(__file__).resolve().parents[2] / "corpus"  # parents[2]: fetch.py -> ingestion/ -> src/ -> project root


def slugify(title: str) -> str:
    """
    Convert an article title like "Federal Reserve" into a filename-safe
    slug like "federal_reserve". We can't just use the raw title as a
    filename because titles can contain spaces, parentheses, slashes, etc.
    (e.g. "Bond (finance)") which are awkward or illegal in file paths.
    """
    lowered = title.lower()
    # Replace any run of characters that isn't a-z or 0-9 with a single
    # underscore, then trim leading/trailing underscores left over from
    # things like the "(finance)" suffix.
    slug = re.sub(r"[^a-z0-9]+", "_", lowered).strip("_")
    return slug


def fetch_and_save_article(wiki: wikipediaapi.Wikipedia, title: str, corpus_dir: Path) -> None:
    """
    Fetch one article's full text and write it to corpus/<slug>.txt.

    Skips the network call entirely if the file already exists, so you can
    re-run this script after interrupting it (or after adding new titles)
    without re-downloading everything — similar in spirit to a build system
    skipping up-to-date targets.
    """
    slug = slugify(title)
    out_path = corpus_dir / f"{slug}.txt"

    if out_path.exists():
        print(f"skip  {title!r} (already saved as {out_path.name})")
        return

    # wiki.page(title) doesn't hit the network by itself — wikipedia-api
    # fetches lazily, the first time you access an attribute like .text or
    # call .exists(). That's why checking .exists() below is what actually
    # triggers the HTTP request.
    page = wiki.page(title)
    if not page.exists():
        print(f"MISSING  {title!r} — no such Wikipedia page, skipping")
        return

    # page.text is the full plain-text article body (no wiki markup/HTML).
    out_path.write_text(page.text, encoding="utf-8")

    word_count = len(page.text.split())
    print(f"saved {title!r} -> {out_path.name} ({word_count} words)")


def main() -> None:
    # Create corpus/ if it doesn't exist yet. parents=True makes any missing
    # intermediate directories too; exist_ok=True means "don't error if it's
    # already there" — the Python equivalent of Directory.CreateDirectory in
    # C#, which is likewise a no-op if the directory already exists.
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    # One Wikipedia client is created and reused for every article, rather
    # than constructing a new one per request — the same reason you'd reuse
    # a single HttpClient instance in C# instead of `new HttpClient()` in a
    # loop: connection/session setup has overhead worth amortizing.
    wiki = wikipediaapi.Wikipedia(user_agent="nyt-mini-rag/1.0", language="en")

    for title in ARTICLE_TITLES:
        fetch_and_save_article(wiki, title, CORPUS_DIR)


# This check is Python's idiom for "only run main() when this file is
# executed directly (e.g. `python src/ingestion/fetch.py`), not when it's imported
# from another module." There's no dedicated entry-point method like C#'s
# `static void Main` — every top-level statement in a .py file runs on
# import, so this guard is how Python scripts opt out of that for reusable
# code.
if __name__ == "__main__":
    main()
