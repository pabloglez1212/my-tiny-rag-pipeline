"""
Builds and queries a BM25 lexical (keyword-based) index over the same
corpus/ used by the vector-search pipeline (index.py + vector_search.py) — a
second, independent way to search the same articles, useful for comparing
against embedding-based semantic search later (e.g. for hybrid/RRF fusion).

How to run:
    Prerequisite: corpus/*.txt must already exist — run src/ingestion/fetch.py first
    if it doesn't.

    From the project root, with no arguments, builds the index and runs 5
    built-in test queries, printing the top 3 results for each:

        .venv/bin/python src/search/bm25_index.py

    With a query string argument, runs just that one query instead:

        .venv/bin/python src/search/bm25_index.py "Federal Reserve interest rates"
"""

import string
import sys
from pathlib import Path

from rank_bm25 import BM25Okapi


def tokenize(text: str) -> list[str]:
    """
    Split `text` into a list of lowercased, punctuation-stripped word tokens.

    This is intentionally simple: lowercase everything, split on whitespace,
    then strip leading/trailing punctuation from each resulting word. Only
    punctuation at a token's edges is removed, not punctuation embedded
    inside it — e.g. "U.S." (lowercased "u.s.") loses its trailing period
    but keeps the embedded one, becoming "u.s"; "don't" is untouched since
    its apostrophe isn't at either edge. This is a basic word splitter, not
    a full NLP tokenizer.

    THIS FUNCTION MUST BE USED BY BOTH build_bm25() AND bm25_search() — see
    the comment in bm25_search() for why that's not just a style preference
    but a correctness requirement.
    """
    tokens = []
    for word in text.lower().split():
        cleaned = word.strip(string.punctuation)
        if cleaned:  # drop tokens that were pure punctuation (e.g. "--" or "...")
            tokens.append(cleaned)
    return tokens


def build_bm25(corpus_dir: str = "corpus/") -> tuple[BM25Okapi, list[str]]:
    """
    Build a BM25 index over every article in `corpus_dir`.

    What BM25Okapi is:
        BM25 ("Best Matching 25") is a classic lexical ranking function —
        the algorithm behind decades of keyword search engines, and the
        direct ancestor of the TF-IDF-style scoring you may have heard of.
        It ranks a document as relevant to a query if it contains the
        query's exact words often (term frequency), while discounting
        words that are common across the whole corpus anyway (inverse
        document frequency — e.g. "the" scores for nothing, since every
        document contains it), and normalizing for document length so a
        long document doesn't win purely by containing more words overall.
        It also *saturates* term frequency: a word appearing 20 times
        isn't treated as 20x more relevant than appearing once — the
        marginal value of each repeat diminishes.

        "Okapi" specifically names one particular formula/tuning of BM25
        (from the Okapi information retrieval system, City University
        London, late 1980s/1990s) — there are other variants (BM25L,
        BM25+, BM25-Adpt) that tweak the length-normalization math
        differently. rank_bm25's BM25Okapi class implements this original,
        most common variant, with two tunable constants baked into the
        formula: k1 (controls term-frequency saturation, default 1.5) and
        b (controls how strongly document length is penalized, default
        0.75). This is unrelated to, and much older than, the embedding
        models used elsewhere in this pipeline — BM25 has no notion of
        "meaning," only exact word overlap.

    Args:
        corpus_dir: path to the directory of .txt files to index. Note
            this is a plain relative path, unlike CORPUS_DIR in
            fetch.py/index.py (which resolve via __file__ so they work
            regardless of your current directory) — this function assumes
            it's being run from the project root, where "corpus/" resolves
            correctly.

    Returns:
        (bm25_model, article_ids) — bm25_model is the fitted BM25Okapi
        index; article_ids is the list of article slugs (filenames minus
        the .txt extension, matching the article_id convention used by
        index.py/search.py) in the same order as the documents fed into
        BM25Okapi, so results[i] from get_scores() always corresponds to
        article_ids[i].
    """
    txt_files = sorted(Path(corpus_dir).glob("*.txt"))
    if not txt_files:
        raise FileNotFoundError(f"No .txt files found in {corpus_dir} — run src/ingestion/fetch.py first")

    article_ids = []
    tokenized_docs = []
    for txt_file in txt_files:
        tokenized_docs.append(tokenize(txt_file.read_text(encoding="utf-8")))
        article_ids.append(txt_file.stem)  # filename without extension, e.g. "federal_reserve"

    # What BM25Okapi(tokenized_docs) actually does with this data:
    # it does NOT keep the token lists we're handing it. For each document
    # it collapses the ordered token list into a {term: count} dict (e.g.
    # {"artificial": 50, "intelligence": 65, "ai": 222, ...}) — inspect
    # bm25_model.doc_freqs[i] and you'll see exactly that, no sequence
    # information, just counts. Alongside that it stores, per document,
    # doc_len[i] (word count) and, once across the whole corpus, avgdl
    # (average document length) and idf (one inverse-document-frequency
    # float per term, corpus-wide). tokenized_docs itself is discarded once
    # this call returns — nothing downstream needs the raw token order
    # again, since BM25's scoring formula only ever needs counts and
    # lengths, never token position. This is the same "counts, not raw
    # tokens" principle behind real inverted indexes (what an index in
    # Elasticsearch/Lucene, or a production code-search index, actually
    # persists per document) — we're just seeing it appear for free as an
    # implementation detail of this library, not something we designed.
    #
    # Consequence: BM25Okapi has no update API (no add_document/
    # remove_document) — idf and avgdl are aggregates over the WHOLE
    # corpus, so changing even one article technically shifts the correct
    # value of both, and this library has no incremental path for that.
    # The only option here is to call build_bm25() again from scratch,
    # which is why this function retokenizes everything every time it
    # runs rather than trying to update anything in place. A production
    # system instead persists doc_freqs/doc_len/idf to disk and updates
    # them incrementally: retokenize only the changed file, diff its old
    # vs. new term counts, and apply that delta to the stored postings and
    # aggregates — or, Lucene/Elasticsearch-style, write the change as a
    # new immutable "segment" and merge/compact segments in the
    # background, rather than editing a live index in place.
    bm25_model = BM25Okapi(tokenized_docs)
    print(f"Indexed {len(article_ids)} documents")
    return bm25_model, article_ids


def bm25_search(query: str, bm25_model: BM25Okapi, article_ids: list[str], k: int = 10) -> list[dict]:
    """
    Score every document in `bm25_model` against `query` and return the top-k.

    Args:
        query: the search query text.
        bm25_model: a BM25Okapi index, as returned by build_bm25().
        article_ids: the article_ids list returned alongside bm25_model —
            must be the exact same list/order used to build it.
        k: how many results to return, highest-scoring first.

    Returns:
        A list of up to k dicts, sorted by score descending:
        {"article_id": str, "score": float, "rank": int} (rank is 1-based).

    What the score means:
        A BM25 score is NOT a probability or a 0-1 confidence — it's an
        unbounded, relative number that only makes sense compared against
        other scores from the SAME query on the SAME index. Higher = more
        relevant. A score of 8.2 doesn't mean "very relevant" by itself;
        it means "more relevant than the doc that scored 3.1, for this
        specific query." Different queries can produce wildly different
        score scales (a rare, highly-specific term can spike scores much
        higher than a query of common words), so scores are only
        meaningful for ranking within one query's results, never for
        comparing relevance *across* different queries.

    Article-level results here, vs. chunk-level in vector search — why:
        This function returns one score per whole ARTICLE (25 documents in
        the index), while vector_search.py's vector search returns scores per
        small CHUNK (thousands of pieces per corpus). That's not an
        oversight — the two techniques have different length tolerances.
        BM25 is literal word-counting: term frequency and document-length
        normalization stay meaningful even over a long document, so
        indexing whole articles works fine and is simpler. An embedding
        model, in contrast, has to compress an entire text into ONE fixed
        384-number vector — cram a 10,000-word article into a single
        vector and it blurs every sub-topic in that article together
        (semantic dilution, discussed in chunker.py/embedder.py), which is
        exactly why the vector pipeline had to split articles into small
        chunks first, each getting its own focused vector. BM25 doesn't
        have that failure mode, so it doesn't need that step.
    """
    # IMPORTANT: this MUST use the exact same tokenize() function that
    # build_bm25() used on the documents. BM25Okapi's internal scoring
    # (term frequencies, document frequencies) is keyed on the literal
    # token strings it saw at build time — if the query were tokenized
    # differently (e.g. not lowercased, or punctuation handled
    # differently), a token like "Fed" vs "fed" would be treated as a
    # completely unknown word with zero matches in the index, not an
    # error. The query would silently get scored as if that word weren't
    # in it at all — no crash, just wrong (and probably lower) results.
    # Sharing one tokenize() function for both build and search eliminates
    # that entire class of bug by construction.
    query_tokens = tokenize(query)

    # get_scores() returns a numpy array with one score per document, in
    # the same order the documents were indexed in — so scores[i] lines up
    # with article_ids[i], same alignment convention as embeddings.npy /
    # metadata.json in the vector pipeline.
    scores = bm25_model.get_scores(query_tokens)

    # argsort sorts ascending by default; [::-1] reverses to descending
    # (highest score first), [:k] keeps only the top k — see vector_search.py's
    # cosine_similarity()-based search() for the same pattern explained in
    # more LINQ-flavored detail.
    ranked_indices = scores.argsort()[::-1][:k]

    return [
        {"article_id": article_ids[i], "score": float(scores[i]), "rank": rank}
        for rank, i in enumerate(ranked_indices, start=1)
    ]


def _print_results(query: str, bm25_model: BM25Okapi, article_ids: list[str], k: int = 3) -> None:
    """Run one query and print its top-k results — shared by both __main__ modes below."""
    print(f"Query: {query!r}")
    for result in bm25_search(query, bm25_model, article_ids, k=k):
        print(f"  {result['rank']}. [{result['score']:.3f}] {result['article_id']}")
    print()


if __name__ == "__main__":
    bm25_model, article_ids = build_bm25()

    if len(sys.argv) > 1:
        # `python src/search/bm25_index.py "some query"` -> run just that one query.
        _print_results(sys.argv[1], bm25_model, article_ids, k=3)
    else:
        # No argument given -> fall back to 5 built-in test queries.
        test_queries = [
            "Federal Reserve interest rates",
            "Jerome Powell inflation",
            "stock market rally",
            "Supreme Court decision",
            "artificial intelligence OpenAI",
        ]
        for query in test_queries:
            _print_results(query, bm25_model, article_ids, k=3)
