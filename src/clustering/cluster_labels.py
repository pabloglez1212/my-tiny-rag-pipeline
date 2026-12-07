"""
Names the clusters. An algorithm returns "cluster 7"; a human needs "rates,
inflation, fed". We get that by finding the words that are DISTINCTIVE for
each cluster — frequent inside it, rare in the other clusters.

The technique (a simplified cousin of c-TF-IDF, used by the BERTopic
library): treat each CLUSTER as one big document made by gluing its members'
texts together, then run ordinary TF-IDF across those cluster-documents.

    TF  (term frequency)          — how often a word appears in this cluster's text.
                                    Words that dominate the cluster score higher.
    IDF (inverse doc frequency)   — down-weights words that appear in MANY clusters
                                    ("united", "states", "also" show up everywhere,
                                    so they say nothing about THIS cluster).
    score = TF x IDF              — high only for words that are common here AND
                                    uncommon elsewhere: exactly "distinctive".

This is the same TF-IDF idea that underlies BM25's IDF term
(src/search/README.md), applied to clusters instead of articles.

It is a cheap, deterministic, no-API-key way to label clusters. An LLM could
write nicer names ("U.S. interest-rate policy") but needs credentials and
can hallucinate; top words are honest about what the text actually contains.
"""

from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

NOISE = -1


def top_terms_per_cluster(texts: list[str], labels, n_terms: int = 6) -> dict[int, list[str]]:
    """
    The `n_terms` most distinctive words of each cluster.

    Args:
        texts:  one text per clustered point (article text, or chunk text).
        labels: cluster id per point, same length as `texts` (-1 = noise;
                noise is skipped — it isn't a topic).
        n_terms: how many words to return per cluster.

    Returns {cluster_id: [word, ...]}, best word first.

    Details of the vectorizer settings (each is a small decision):
      * stop_words="english": drop "the", "of", "and"... which carry no topic.
      * sublinear_tf=True: use 1 + log(count) instead of the raw count, so a
        word repeated 500 times isn't 500x "more important" than one used
        once; stops very long clusters from being dominated by repetition.
      * token_pattern: only words of 3+ letters, so numbers, "ii", "x" and
        citation debris don't make the list.
      * max_df=0.8: ignore any word present in more than 80% of the cluster
        documents (a word everywhere can't distinguish anything). Skipped
        when there are fewer than 3 clusters, because with 1-2 documents
        every word would exceed the limit and nothing would be left.
    """
    labels = np.asarray(labels)
    cluster_ids = sorted(set(labels.tolist()) - {NOISE})
    if not cluster_ids:
        return {}

    # One long "document" per cluster: all member texts joined together.
    cluster_documents = [" ".join(t for t, lab in zip(texts, labels) if lab == cid) for cid in cluster_ids]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        sublinear_tf=True,
        token_pattern=r"(?u)\b[a-zA-Z]{3,}\b",
        max_df=0.8 if len(cluster_documents) >= 3 else 1.0,
    )
    tfidf = vectorizer.fit_transform(cluster_documents)  # sparse matrix: (n_clusters, n_words)
    vocabulary = np.array(vectorizer.get_feature_names_out())  # column index -> the actual word

    result = {}
    for row, cid in enumerate(cluster_ids):
        weights = tfidf[row].toarray().ravel()  # this cluster's score for every word
        best = weights.argsort()[::-1][:n_terms]  # indices of the highest-scoring words
        result[cid] = [str(vocabulary[i]) for i in best if weights[i] > 0]
    return result


def describe_clusters(labels, article_ids: list[str], texts: list[str], themes: dict[str, str], n_terms: int = 6) -> list[dict]:
    """
    One summary record per cluster: size, distinctive words, which articles
    are in it, and which true theme dominates it. This is the "table view"
    of a clustering — the readable alternative to the picture.

    Returns a list of dicts (largest cluster first), each with:
        id, size, terms, articles ({article_id: how many points}),
        majority_theme, theme_share (fraction of members in that theme).

    For article-level clustering each article appears once; for chunk-level
    an article's count is how many of its chunks landed in the cluster.
    """
    labels = np.asarray(labels)
    terms = top_terms_per_cluster(texts, labels, n_terms)

    records = []
    for cid in sorted(set(labels.tolist())):
        member_articles = [a for a, lab in zip(article_ids, labels) if lab == cid]
        theme_counts = Counter(themes[a] for a in member_articles)  # Counter = dict of value -> occurrences
        majority_theme, majority_count = theme_counts.most_common(1)[0]
        records.append(
            {
                "id": cid,
                "size": len(member_articles),
                "terms": terms.get(cid, []),
                "articles": dict(Counter(member_articles).most_common()),
                "majority_theme": majority_theme,
                "theme_share": majority_count / len(member_articles),
            }
        )
    records.sort(key=lambda r: r["size"], reverse=True)
    return records
