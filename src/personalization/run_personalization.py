"""
The command-line tool for personalization: evaluate recommenders on the
simulated readers, run the cold-start learning curve, measure what
personalized SEARCH costs and gains, and try recommendations yourself.

Run from the project root (needs corpus + index, see src/ingestion/ and
src/indexing/). Read src/personalization/README.md for what every number means.

    # 1. "What will this reader read next?"  — compare all recommenders (5 simulated worlds)
    .venv/bin/python src/personalization/run_personalization.py

    # 2. NEW CONTENT: recommend articles nobody has read yet (collaborative methods are blind to these)
    .venv/bin/python src/personalization/run_personalization.py --scenario new-content

    # 3. COLD START: how many reads does a reader need before personalization pays off?
    .venv/bin/python src/personalization/run_personalization.py --learning-curve

    # 4. PERSONALIZED SEARCH: relevance cost vs personalization gain as lambda grows
    .venv/bin/python src/personalization/run_personalization.py --search-eval

    # 5. Try it as a reader
    .venv/bin/python src/personalization/run_personalization.py --list-users
    .venv/bin/python src/personalization/run_personalization.py --recommend macro_watcher_00
    .venv/bin/python src/personalization/run_personalization.py --similar jerome_powell

WHAT "EVALUATION" MEANS HERE — read this: the readers are SIMULATED
(simulation.py). So every table answers "can this algorithm recover the
interests I invented?", NOT "would real readers like it?". Use the numbers
to compare algorithms with each other and to understand trade-offs; never
quote them as expected real-world performance. The offline/online gap is
discussed in the README.
"""

import argparse
import json
import sys
from pathlib import Path

# This file is one folder below src/: put src/ on the module search path. We also borrow the
# ranking metrics from evals/ (hit@k, recall@k, nDCG, reciprocal rank) instead of rewriting them:
# a recommender's output is just a ranked list, like a search result.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(PROJECT_ROOT / "evals"))

import numpy as np  # noqa: E402

import metrics as ir_metrics  # noqa: E402  (evals/metrics.py)
from clustering.data import load_themes  # noqa: E402
from personalization.personalized_search import rerank  # noqa: E402
from personalization.recommenders import (  # noqa: E402
    ContentProfileRecommender,
    HybridRecommender,
    ItemKNNRecommender,
    PopularityRecommender,
    RandomRecommender,
    SVDRecommender,
    UserKNNRecommender,
    because_you_read,
    load_catalog,
    similar_by_content,
)
from personalization.simulation import simulate_world, split_history  # noqa: E402
from search.hybrid_search import hybrid_search  # noqa: E402


def build_recommenders() -> dict:
    """The line-up compared in the tables. Instances are configured here so you can edit one line to try a variant."""
    return {
        "random": RandomRecommender(),
        "popularity": PopularityRecommender(),
        "content": ContentProfileRecommender(),
        "content+decay(3)": ContentProfileRecommender(half_life=3),
        "item_knn": ItemKNNRecommender(),
        "user_knn": UserKNNRecommender(),
        "svd": SVDRecommender(),
        "hybrid(content+item_knn)": HybridRecommender([ContentProfileRecommender(), ItemKNNRecommender()]),
    }


def score_one(ranked_ids: list, test_items: list, k: int) -> dict:
    """All ranking metrics for one reader. Held-out reads are the relevant items (grade 1)."""
    relevance = {item: 1 for item in test_items}
    return {
        "hit": ir_metrics.hit_at_k(ranked_ids, relevance, k),
        "recall": ir_metrics.recall_at_k(ranked_ids, relevance, k),
        "ndcg": ir_metrics.ndcg_at_k(ranked_ids, relevance, k),
        "mrr": ir_metrics.reciprocal_rank(ranked_ids, relevance),
    }


def oracle_ranking(user, world, catalog, history: list) -> list:
    """
    The ceiling: rank by the user's TRUE hidden interest in each article's theme
    (ties broken by popularity). No real recommender can see this; it shows how
    well ANY method could do in this simulation, because reads are still partly
    random (curiosity) and popularity-driven.
    """
    theme_index = {t: i for i, t in enumerate(world.theme_names)}
    seen = set(history)
    items = [a for a in catalog.item_ids if a not in seen]
    items.sort(key=lambda a: (-user.interests[theme_index[world.theme_of[a]]], -world.item_popularity[a]))
    return items


def evaluate_world(world, catalog, recommenders: dict, k: int, scenario: str, n_test: int = 3, history_length: int | None = None, n_new: int = 15):
    """
    Fit every recommender on this world's TRAINING histories and score it on the
    held-out reads. Returns {name: {metric: mean over readers}} (+ the oracle).

    scenario "next-read":    hide each reader's last `n_test` reads; rank every unread article.
    scenario "new-content":  hide `n_new` randomly chosen articles from EVERYONE's history (they
        are "published after the fact": no reader has read them as far as training knows); then
        rank ONLY those new articles. Collaborative methods have no data about them.
    history_length: if set, tell the recommender only the reader's last N training reads
        (the cold-start learning curve); fitting still uses everyone's full training history,
        and the pool of recommendable articles stays fixed (see the comment in the loop).
    """
    rng = np.random.default_rng(world.seed + 1000)
    new_items = sorted(rng.choice(catalog.item_ids, size=n_new, replace=False).tolist()) if scenario == "new-content" else None

    train_histories, test_sets = {}, {}
    for user in world.users:
        if scenario == "next-read":
            train, test = split_history(user, n_test)
        else:
            train = [a for a in user.history if a not in new_items]
            test = [a for a in user.history if a in new_items]
        train_histories[user.user_id] = train
        test_sets[user.user_id] = test

    for recommender in recommenders.values():
        recommender.fit(train_histories, catalog)

    results = {}
    rankings = {name: [] for name in list(recommenders) + ["oracle (knows true interests)"]}
    per_user = {name: [] for name in rankings}
    for user in world.users:
        test = test_sets[user.user_id]
        if not test:
            continue  # nothing to predict for this reader in this scenario
        history = train_histories[user.user_id]
        if history_length is not None:
            history = history[-history_length:] if history_length > 0 else []
        # Which articles may be recommended. new-content: only the new ones. Learning curve: every article
        # the reader has NOT read in their FULL training history, even though the recommender is only
        # TOLD about the last N reads — so the candidate pool is identical at every N and only the
        # information used to personalize changes. (Without this, truncating the history would let
        # already-read articles back into the list, where they can never be hits, and even a
        # non-personalized method's score would change with N.)
        candidates = new_items
        if history_length is not None:
            read = set(train_histories[user.user_id])
            candidates = [a for a in catalog.item_ids if a not in read]
        for name, recommender in recommenders.items():
            ranked = [a for a, _ in recommender.recommend(history, k=k, candidates=candidates, user_id=user.user_id)]
            rankings[name].append(ranked)
            per_user[name].append(score_one(ranked, test, k))
        oracle = [a for a in oracle_ranking(user, world, catalog, history) if new_items is None or a in new_items][:k]
        rankings["oracle (knows true interests)"].append(oracle)
        per_user["oracle (knows true interests)"].append(score_one(oracle, test, k))

    catalog_size = len(new_items) if new_items else len(catalog.item_ids)
    for name, rows in per_user.items():
        results[name] = {m: float(np.mean([r[m] for r in rows])) for m in ("hit", "recall", "ndcg", "mrr")}
        # COVERAGE@k: how much of the catalog ever gets recommended to anyone. Low coverage = everyone is steered to the same few articles.
        results[name]["coverage"] = len({a for ranked in rankings[name] for a in ranked}) / catalog_size
    return results


def run_seeds(args, scenario: str, history_length: int | None = None, k: int | None = None):
    """Repeat the whole experiment over several simulated worlds (seeds) and aggregate: mean and spread."""
    catalog = load_catalog()
    themes = load_themes()
    k = k or args.k
    per_seed = []
    for seed in range(args.seeds):
        world = simulate_world(catalog.item_ids, themes, seed=seed)
        per_seed.append(evaluate_world(world, catalog, build_recommenders(), k, scenario, history_length=history_length))
    names = list(per_seed[0])
    summary = {}
    for name in names:
        summary[name] = {}
        for metric in ("hit", "recall", "ndcg", "mrr", "coverage"):
            values = [r[name][metric] for r in per_seed]
            summary[name][metric] = (float(np.mean(values)), float(np.std(values)))
    return summary


def print_summary(summary: dict, k: int, title: str) -> None:
    print(title)
    header = f"  {'recommender':<27}{f'hit@{k}':>13}{f'recall@{k}':>11}{f'nDCG@{k}':>14}{'MRR':>8}{f'coverage@{k}':>13}"
    print(header)
    for name, row in summary.items():
        print(
            f"  {name:<27}{row['hit'][0]:>7.3f} ±{row['hit'][1]:.3f}{row['recall'][0]:>10.3f}"
            f"{row['ndcg'][0]:>9.3f} ±{row['ndcg'][1]:.3f}{row['mrr'][0]:>8.3f}{row['coverage'][0]:>12.0%}"
        )
    print("  (± = standard deviation across the simulated worlds; the oracle is a ceiling no real method can see)\n")


def learning_curve(args) -> None:
    """How many reads does a reader need? Evaluate with only the last N training reads."""
    print("COLD START — hit@10 as the reader's history grows (reads known: 0 = brand-new reader)")
    lengths = [0, 1, 2, 3, 5, 8, 11]
    names = ["popularity", "content", "item_knn", "user_knn", "svd", "hybrid(content+item_knn)"]
    table = {n: [] for n in names}
    for length in lengths:
        summary = run_seeds(args, "next-read", history_length=length)
        for n in names:
            table[n].append(summary[n]["hit"][0])
    print(f"  {'reads known':<27}" + "".join(f"{l:>7}" for l in lengths))
    for n in names:
        print(f"  {n:<27}" + "".join(f"{v:>7.3f}" for v in table[n]))
    print("  (a brand-new reader has no history: content falls back to popularity; the collaborative methods have nothing to go on)\n")


def search_eval(args) -> None:
    """
    Personalized search: sweep lambda and measure BOTH sides of the trade-off.

        nDCG@5 vs the GOLDEN relevance labels (evals/queries.json): did we hurt answers?
        alignment@5: share of the top 5 results whose theme is among the reader's TRUE top-3 interests
        distinct themes@5: how many different themes appear in the top 5 (low = a "filter bubble")

    Readers: every 4th simulated user (40 readers); queries: all 56 golden queries.
    """
    catalog = load_catalog()
    themes = load_themes()
    world = simulate_world(catalog.item_ids, themes, seed=0)
    readers = world.users[::4]
    theme_index = {t: i for i, t in enumerate(world.theme_names)}

    with open(PROJECT_ROOT / "evals" / "queries.json", encoding="utf-8") as f:
        queries = json.load(f)
    print(f"Retrieving candidates for {len(queries)} golden queries ...")
    pools = [hybrid_search(q["query"], "semantic", k_retrieve=20, k_final=20) for q in queries]

    print(f"\nPERSONALIZED SEARCH — {len(readers)} simulated readers x {len(queries)} queries, k=5")
    print(f"  {'lambda':>7}{'nDCG@5 (golden)':>17}{'alignment@5':>13}{'distinct themes@5':>19}")
    baseline = None
    for lam in (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0):
        ndcgs, aligns, diversity = [], [], []
        for user in readers:
            top3 = set(np.argsort(-user.interests)[:3].tolist())
            for query, pool in zip(queries, pools):
                top = rerank(pool, user.history, catalog, personalization=lam, explain=False)[:5]
                ids = [r["id"] for r in top]
                ndcgs.append(ir_metrics.ndcg_at_k(ids, query["relevance"], 5))
                aligns.append(np.mean([theme_index[world.theme_of[a]] in top3 for a in ids]))
                diversity.append(len({world.theme_of[a] for a in ids}))
        row = (float(np.mean(ndcgs)), float(np.mean(aligns)), float(np.mean(diversity)))
        baseline = baseline or row
        print(f"  {lam:>7.1f}{row[0]:>17.3f}{row[1]:>13.3f}{row[2]:>19.2f}")
    print("  lambda 0 = ordinary search. Watch nDCG fall and alignment rise: that is the price of personalization.\n")


def list_users(world) -> None:
    print("Simulated readers (every persona, first 2 each). Use any id with --recommend / personalized_search.py --user")
    shown = set()
    for u in world.users:
        if sum(1 for s in shown if s.startswith(u.persona)) >= 2:
            continue
        shown.add(u.user_id)
        top = [world.theme_names[i] for i in np.argsort(-u.interests)[:3]]
        print(f"  {u.user_id:<22} top interests: {', '.join(top)}{'   (drifted)' if u.drifted else ''}")
        print(f"  {'':<22} last reads: {', '.join(u.history[-4:])}")
    print(f"  ... {len(world.users)} readers in total, ids look like <persona>_<00-19>\n")


def recommend_for(args, world, catalog) -> None:
    user = next((u for u in world.users if u.user_id == args.recommend), None)
    if user is None:
        raise SystemExit(f"unknown user {args.recommend!r}; see --list-users")
    recommender = build_recommenders()[args.algorithm] if args.algorithm in build_recommenders() else None
    if recommender is None:
        raise SystemExit(f"unknown --algorithm {args.algorithm!r}; choose from {list(build_recommenders())}")
    recommender.fit({u.user_id: u.history for u in world.users}, catalog)  # everyone's full history = "what we know today"

    top3 = [world.theme_names[i] for i in np.argsort(-user.interests)[:3]]
    print(f"Reader {user.user_id}  (persona: {user.persona}{', drifted' if user.drifted else ''})")
    print(f"  true top interests (hidden from the algorithm): {', '.join(top3)}")
    print(f"  has read ({len(user.history)}), oldest first: {', '.join(user.history)}\n")
    print(f"Top {args.k} recommendations — algorithm: {args.algorithm}")
    for rank, (article, score) in enumerate(recommender.recommend(user.history, k=args.k, user_id=user.user_id), start=1):
        fits = "✓" if world.theme_of[article] in top3 else " "
        why = ", ".join(because_you_read(article, user.history, catalog, k=2))
        print(f"  {rank:>2}. {fits} {article:<46} [{world.theme_of[article]}]   similar to: {why}")
    print("  (✓ = the article's theme is one of the reader's true top-3 interests — only knowable because the reader is simulated)\n")


def similar_for(args, world, catalog) -> None:
    if args.similar not in catalog.index:
        raise SystemExit(f"unknown article {args.similar!r}")
    item_knn = ItemKNNRecommender().fit({u.user_id: u.history for u in world.users}, catalog)
    print(f"More like  {args.similar}  [{world.theme_of[args.similar]}]\n")
    print("  by CONTENT (embedding similarity — works for brand-new articles):")
    for article, sim in similar_by_content(args.similar, catalog, k=args.k):
        print(f"    {sim:.3f}  {article:<46} [{world.theme_of[article]}]")
    print("\n  by CO-READERSHIP (\"readers of this also read\" — needs readers):")
    for article, sim in item_knn.similar_to(args.similar, k=args.k):
        print(f"    {sim:.3f}  {article:<46} [{world.theme_of[article]}]")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate and explore personalization on simulated readers.")
    parser.add_argument("--scenario", choices=["next-read", "new-content"], default="next-read", help="what to predict (default next-read)")
    parser.add_argument("--k", type=int, default=None, help="list length for the metrics (default 10 for next-read, 5 for new-content)")
    parser.add_argument("--seeds", type=int, default=5, help="how many simulated worlds to average over (default 5)")
    parser.add_argument("--learning-curve", action="store_true", help="cold start: accuracy vs number of known reads")
    parser.add_argument("--search-eval", action="store_true", help="personalized search: relevance cost vs personalization gain")
    parser.add_argument("--list-users", action="store_true", help="show some simulated readers")
    parser.add_argument("--recommend", metavar="USER_ID", help="recommend articles for one simulated reader")
    parser.add_argument("--algorithm", default="hybrid(content+item_knn)", help="algorithm for --recommend (default: the hybrid)")
    parser.add_argument("--similar", metavar="ARTICLE_ID", help="show 'more like this' for one article")
    args = parser.parse_args()
    if args.k is None:
        args.k = 10 if args.scenario == "next-read" else 5

    if args.list_users or args.recommend or args.similar:
        catalog = load_catalog()
        world = simulate_world(catalog.item_ids, load_themes(), seed=0)
        if args.list_users:
            list_users(world)
        if args.recommend:
            recommend_for(args, world, catalog)
        if args.similar:
            similar_for(args, world, catalog)
        return
    if args.learning_curve:
        learning_curve(args)
        return
    if args.search_eval:
        search_eval(args)
        return

    n_catalog = len(load_catalog().item_ids)
    summary = run_seeds(args, args.scenario)
    where = "all unread articles" if args.scenario == "next-read" else "the 15 NEW articles only"
    print(f"{args.scenario.upper()}: rank {where}; catalog = {n_catalog} articles; 160 readers x {args.seeds} simulated worlds; k={args.k}\n")
    print_summary(summary, args.k, f"Results (mean over {args.seeds} worlds):")


if __name__ == "__main__":
    main()
