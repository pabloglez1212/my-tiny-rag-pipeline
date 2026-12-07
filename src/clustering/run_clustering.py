"""
Runs clustering algorithms on the corpus and prints a comparison table.

Run from the project root (needs corpus/ and an index: src/ingestion/ then
src/indexing/). Examples:

    # compare all algorithms on the 75 articles (K = the number of themes in themes.json)
    .venv/bin/python src/clustering/run_clustering.py

    # try a different K, or pick algorithms
    .venv/bin/python src/clustering/run_clustering.py --k 8 --algorithms kmeans,hdbscan

    # read what the clusters CONTAIN (names + members), and save the 2-D maps
    .venv/bin/python src/clustering/run_clustering.py --algorithms kmeans --show kmeans --plot

    # how should I choose K?  (sweeps K = 2..20, prints tables, saves a figure with --plot)
    .venv/bin/python src/clustering/run_clustering.py --sweep --plot

    # does the answer depend on the random seed?
    .venv/bin/python src/clustering/run_clustering.py --stability

    # cluster passages (chunks) instead of articles (a random sample of 3,000)
    .venv/bin/python src/clustering/run_clustering.py --level chunk

Pictures are written to data/clustering/ (gitignored). Read
src/clustering/README.md for what every column and metric means.
"""

import argparse
import inspect
import sys
import time
from pathlib import Path

# This file is one folder below src/: put src/ on the module search path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from clustering.cluster_labels import describe_clusters, top_terms_per_cluster  # noqa: E402
from clustering.clustering_algorithms import CLUSTERING_ALGORITHMS, get_clustering_algorithm  # noqa: E402
from clustering.clustering_metrics import external_metrics, internal_metrics, n_clusters, noise_fraction, stability  # noqa: E402
from clustering.data import (  # noqa: E402
    PROJECT_ROOT,
    load_article_texts,
    load_article_vectors,
    load_chunk_vectors,
    load_themes,
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "clustering"


def build_algorithm(name: str, k: int, min_cluster_size: int, seed: int):
    """
    Construct an algorithm from CLI settings, passing each constructor only
    the settings it actually accepts (k-means has no `min_cluster_size`;
    agglomerative has no `seed`).

    inspect.signature(...).parameters lists a function's argument names —
    reflection, like typeof(T).GetConstructors() in C#. That keeps this
    function correct when new algorithms are added to the registry.
    """
    wanted = {"n_clusters": k, "min_cluster_size": min_cluster_size, "seed": seed}
    accepted = inspect.signature(CLUSTERING_ALGORITHMS[name].__init__).parameters
    return get_clustering_algorithm(name, **{key: val for key, val in wanted.items() if key in accepted})


def print_table(rows: list[dict]) -> None:
    """Print the comparison table: one line per algorithm."""
    header = f"{'algorithm':<15}{'settings':<34}{'clusters':>9}{'noise':>7}{'silh.':>7}{'DB':>7}{'CH':>8}{'ARI':>7}{'NMI':>7}{'purity':>8}{'sec':>6}"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['name']:<15}{r['settings']:<34}{r['clusters']:>9}{r['noise']:>7.0%}"
            f"{r['silhouette']:>7.3f}{r['davies_bouldin']:>7.2f}{r['calinski_harabasz']:>8.1f}"
            f"{r['ari']:>7.3f}{r['nmi']:>7.3f}{r['purity']:>8.3f}{r['seconds']:>6.1f}"
        )
    print()


def evaluate(algorithm, vectors, true_themes):
    """Run one algorithm and score it. Returns (labels, one table row)."""
    start = time.perf_counter()
    labels = algorithm.fit_predict(vectors)
    seconds = time.perf_counter() - start
    row = {
        "name": algorithm.name,
        "settings": algorithm.describe(),
        "clusters": n_clusters(labels),
        "noise": noise_fraction(labels),
        "seconds": seconds,
        **internal_metrics(vectors, labels),
        **external_metrics(true_themes, labels),
    }
    return labels, row


def run_sweep(names, vectors, true_themes, args):
    """
    The "how many clusters?" experiment.

    For algorithms that need K: try K = k_min..k_max and record silhouette,
    ARI vs the draft themes, and (k-means) inertia. For HDBSCAN: try several
    min_cluster_size values and record how many clusters/noise it finds.
    Returns the results dict for plotting.
    """
    results = {}
    for name in names:
        if not CLUSTERING_ALGORITHMS[name].needs_k:
            continue
        rows = []
        for k in range(args.k_min, args.k_max + 1):
            algorithm = build_algorithm(name, k, args.min_cluster_size, args.seed)
            labels = algorithm.fit_predict(vectors)
            rows.append(
                {
                    "k": k,
                    "silhouette": internal_metrics(vectors, labels)["silhouette"],
                    "ari": external_metrics(true_themes, labels)["ari"],
                    "inertia": getattr(algorithm, "inertia_", None),
                }
            )
        results[name] = rows

        print(f"K sweep — {name}")
        print(f"  {'K':>3}{'silhouette':>12}{'ARI':>8}{'inertia':>10}")
        for r in rows:
            inertia = f"{r['inertia']:.2f}" if r["inertia"] is not None else "-"
            print(f"  {r['k']:>3}{r['silhouette']:>12.3f}{r['ari']:>8.3f}{inertia:>10}")
        best_sil = max(rows, key=lambda r: r["silhouette"] if not np.isnan(r["silhouette"]) else -9)
        best_ari = max(rows, key=lambda r: r["ari"])
        print(f"  best silhouette: K={best_sil['k']} ({best_sil['silhouette']:.3f})   best ARI: K={best_ari['k']} ({best_ari['ari']:.3f})\n")

    if "hdbscan" in names:
        print("HDBSCAN sweep — min_cluster_size (it chooses the number of clusters itself)")
        print(f"  {'min_size':>9}{'clusters':>10}{'noise':>8}{'ARI':>8}")
        for mcs in [2, 3, 4, 5, 6, 8, 10, 15]:
            if mcs >= len(vectors):
                continue
            labels = build_algorithm("hdbscan", args.k, mcs, args.seed).fit_predict(vectors)
            print(f"  {mcs:>9}{n_clusters(labels):>10}{noise_fraction(labels):>8.0%}{external_metrics(true_themes, labels)['ari']:>8.3f}")
        print()
    return results


def run_stability(names, vectors, true_themes, args):
    """
    How much does the answer depend on the random seed?

    Re-runs each randomized algorithm with 10 seeds and reports two things:
      * agreement BETWEEN runs (mean/worst pairwise ARI): 1.0 = the same groups every time.
      * the spread of ARI vs the draft themes across seeds (mean, min, max).
    The second part is the important one for reading the main table: that
    table shows ONE run (seed 0), and a single run can be unusually lucky or
    unlucky. The mean over seeds is the fairer headline number.
    """
    print("Stability across 10 random seeds (K and settings as given)")
    print(f"  {'algorithm':<15}{'agree: mean':>12}{'agree: worst':>13}   {'ARI vs themes: mean':>20}{'min':>7}{'max':>7}{'seed 0':>8}")
    for name in names:
        # Only algorithms with a `seed` parameter are random; the others always return the same answer.
        if "seed" not in inspect.signature(CLUSTERING_ALGORITHMS[name].__init__).parameters:
            labels = build_algorithm(name, args.k, args.min_cluster_size, 0).fit_predict(vectors)
            print(f"  {name:<15}{'deterministic: the same answer every run':>46}   ARI {external_metrics(true_themes, labels)['ari']:.3f}")
            continue
        factory = lambda seed, n=name: build_algorithm(n, args.k, args.min_cluster_size, seed)  # noqa: E731
        agree = stability(factory, vectors, list(range(10)))
        aris = [external_metrics(true_themes, factory(seed).fit_predict(vectors))["ari"] for seed in range(10)]
        print(f"  {name:<15}{agree['mean_ari']:>12.3f}{agree['min_ari']:>13.3f}   {np.mean(aris):>20.3f}{min(aris):>7.3f}{max(aris):>7.3f}{aris[0]:>8.3f}")
    print()


def show_clusters(name, labels, article_ids, texts, themes):
    """Print each cluster: size, distinctive words, dominant theme, members."""
    print(f"Clusters found by {name}  (largest first; 'theme' = the most common draft theme inside, with its share)")
    for rec in describe_clusters(labels, article_ids, texts, themes):
        tag = "NOISE" if rec["id"] == -1 else f"#{rec['id']}"
        members = ", ".join(f"{a}" + (f"×{c}" if c > 1 else "") for a, c in list(rec["articles"].items())[:8])
        more = f" (+{len(rec['articles']) - 8} more)" if len(rec["articles"]) > 8 else ""
        print(f"  {tag:<6} size={rec['size']:<4} theme={rec['majority_theme']} ({rec['theme_share']:.0%})")
        if rec["terms"]:
            print(f"         words: {', '.join(rec['terms'])}")
        print(f"         members: {members}{more}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Cluster the corpus and compare algorithms.")
    parser.add_argument("--level", choices=["article", "chunk"], default="article", help="what is one point: a whole article (75) or a chunk (thousands, sampled)")
    parser.add_argument("--strategy", default="fixed", choices=["fixed", "fixed_overlap", "semantic"], help="which chunk index the vectors come from (default fixed; see data.py for why)")
    parser.add_argument("--algorithms", default=",".join(CLUSTERING_ALGORITHMS), help=f"comma-separated subset of: {', '.join(CLUSTERING_ALGORITHMS)}")
    parser.add_argument("--k", type=int, default=None, help="number of clusters for algorithms that need it (default: the number of themes in themes.json, i.e. we TELL it the answer; use --sweep to see what happens otherwise)")
    parser.add_argument("--min-cluster-size", type=int, default=None, help="HDBSCAN's main knob (default 3 for articles, 15 for chunks)")
    parser.add_argument("--sample", type=int, default=3000, help="chunk level only: how many random chunks to cluster (default 3000)")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    parser.add_argument("--show", default=None, help="algorithm whose clusters to print in detail (names + members)")
    parser.add_argument("--plot", action="store_true", help="save 2-D cluster maps (and the sweep figure) to data/clustering/")
    parser.add_argument("--projection", choices=["tsne", "pca"], default="tsne", help="how to squash to 2-D for the maps (default tsne)")
    parser.add_argument("--sweep", action="store_true", help="try many K (and HDBSCAN min sizes) instead of one setting")
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=20)
    parser.add_argument("--stability", action="store_true", help="check how much results change with the random seed")
    args = parser.parse_args()
    if args.min_cluster_size is None:
        args.min_cluster_size = 3 if args.level == "article" else 15

    names = [n.strip() for n in args.algorithms.split(",")]
    for n in names:
        if n not in CLUSTERING_ALGORITHMS:
            parser.error(f"unknown algorithm {n!r}; choose from {sorted(CLUSTERING_ALGORITHMS)}")

    # --- load the points, their article ids, texts (for naming clusters) and true themes ---
    themes = load_themes()
    if args.k is None:
        args.k = len(set(themes.values()))  # follows themes.json: merge or add a theme and the default K follows
    if args.level == "article":
        vectors, article_ids = load_article_vectors(args.strategy)
        texts = load_article_texts(article_ids)
    else:
        vectors, article_ids, texts = load_chunk_vectors(args.strategy, sample_size=args.sample, seed=args.seed)
    true_themes = [themes[a] for a in article_ids]
    print(f"level={args.level}  strategy={args.strategy}  points={len(vectors)}  dims={vectors.shape[1]}  draft themes={len(set(true_themes))}")
    if args.level == "chunk":
        print(f"(random sample of {args.sample} chunks, seed {args.seed}; each chunk inherits its article's theme)")
    print()

    # --- three modes: a K sweep, a stability check, or (default) one run of each algorithm ---
    if args.sweep:
        sweep_results = run_sweep(names, vectors, true_themes, args)
        if args.plot and sweep_results:
            from clustering.visualize import plot_k_sweep

            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            out = OUTPUT_DIR / f"{args.level}_k_sweep.png"
            plot_k_sweep(sweep_results, out, f"Choosing K — {args.level} level, {len(vectors)} points",
                         f"K from {args.k_min} to {args.k_max}; the draft themes number {len(set(true_themes))}")
            print(f"saved {out.relative_to(PROJECT_ROOT)}")
    if args.stability:
        run_stability(names, vectors, true_themes, args)
    if not args.sweep and not args.stability:
        single_run(args, names, vectors, article_ids, texts, themes, true_themes)


def single_run(args, names, vectors, article_ids, texts, themes, true_themes) -> None:
    """Run every chosen algorithm once, print the table, and optionally show cluster contents / save maps."""
    all_labels, rows = {}, []
    for name in names:
        labels, row = evaluate(build_algorithm(name, args.k, args.min_cluster_size, args.seed), vectors, true_themes)
        all_labels[name] = labels
        rows.append(row)
    print_table(rows)

    if args.show:
        if args.show not in all_labels:
            raise SystemExit(f"--show {args.show!r} must be one of the algorithms being run: {names}")
        show_clusters(args.show, all_labels[args.show], article_ids, texts, themes)

    if args.plot:
        from clustering.visualize import plot_cluster_map, project_2d

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        print(f"projecting to 2-D with {args.projection} ...")
        coords = project_2d(vectors, args.projection, args.seed)
        is_dense = args.level == "chunk"  # thousands of points: small markers, no rings (see visualize.py)
        for name in names:
            labels = all_labels[name]
            terms = top_terms_per_cluster(texts, labels, n_terms=4)
            sizes = {cid: int((labels == cid).sum()) for cid in set(labels.tolist())}
            # Legend text per cluster; noise (-1) is listed last.
            found_names = {cid: f"{', '.join(terms.get(cid, []))}  (n={sizes[cid]})" for cid in sorted(sizes) if cid != -1}
            if -1 in sizes:
                found_names[-1] = f"noise: in no cluster  (n={sizes[-1]})"
            row = next(r for r in rows if r["name"] == name)
            out = OUTPUT_DIR / f"{args.level}_{name}_{args.projection}.png"
            plot_cluster_map(
                coords, labels, true_themes, found_names, out,
                title=f"{name} on {len(vectors)} {args.level}s: {row['clusters']} clusters ({row['settings']})",
                subtitle=(f"ARI vs draft themes {row['ari']:.2f} · silhouette {row['silhouette']:.2f} · noise {row['noise']:.0%} · "
                          f"{args.projection.upper()} projection: distances between islands are not meaningful"),
                point_size=14 if is_dense else 70,
                ring=not is_dense,
            )
            print(f"  saved {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
