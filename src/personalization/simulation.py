"""
Simulated readers. We have NO real users, so to study personalization we
invent some whose behaviour we fully control — a "world" with known
interests. That is a legitimate way to LEARN how recommenders behave (you
can check an algorithm against the truth), but it is NOT evidence of how
they behave on real people. Read the caveats in src/personalization/README.md.

What a simulated reader is:
  * a PERSONA ("macro_watcher", "tech_builder", ...): a recipe of how much
    they like each THEME (themes come from src/clustering/themes.json — the
    same draft labels used for clustering, so inherit their caveats).
  * individual variation: each user's actual interests are a random
    perturbation of their persona's, so two macro_watchers are similar but
    not identical.
  * a reading HISTORY: an ordered list of article ids (oldest first), the
    "implicit feedback" a news site would log: we only know what they READ,
    never whether they liked it.

How one read is generated (see _next_read):
  1. with probability `curiosity` they read a random unread article
     (people don't only read their favourite topics — and without this
     noise, recommending would be trivially easy);
  2. otherwise pick a THEME in proportion to their interests, then pick an
     unread article in that theme in proportion to its POPULARITY (some
     articles are simply read more, as on any real site).

Interest DRIFT: a fraction of users change interests part-way through their
history (they "switch" to another persona's interests for the last 40% of
their reads), like a reader who suddenly follows an election or a war. This
is what makes RECENCY matter: an algorithm that weights recent reads more
should beat one that treats the whole history equally.

Python notes for C# readers:
  * `@dataclass` generates the constructor/repr/equality from the field list
    (like a C# record).
  * `np.random.default_rng(seed)` is a seeded random generator: the same
    seed always produces the same numbers, so every experiment is
    repeatable. The generator is passed around explicitly rather than using
    a global (like passing a `Random` instance in C#).
"""

from dataclasses import dataclass

import numpy as np

# Persona -> {theme: weight}. Themes are the keys of src/clustering/themes.json.
# Weights need not sum to 1 (they are normalised); themes not listed get only
# a tiny baseline interest. These are INVENTED for the simulation.
PERSONAS = {
    "macro_watcher": {"central_banking": 0.30, "macro_indicators": 0.25, "economic_crises": 0.20, "markets_and_crypto": 0.20, "us_politics_and_law": 0.05},
    "tech_builder": {"ai_and_machine_learning": 0.50, "search_and_retrieval": 0.20, "space": 0.10, "markets_and_crypto": 0.10, "media_and_culture": 0.10},
    "climate_advocate": {"climate_and_energy": 0.55, "us_politics_and_law": 0.15, "geopolitics_and_war": 0.10, "health_and_medicine": 0.10, "macro_indicators": 0.10},
    "world_affairs": {"geopolitics_and_war": 0.50, "us_politics_and_law": 0.25, "economic_crises": 0.10, "media_and_culture": 0.15},
    "civic_law": {"us_politics_and_law": 0.55, "media_and_culture": 0.20, "geopolitics_and_war": 0.15, "central_banking": 0.10},
    "science_health": {"health_and_medicine": 0.40, "space": 0.30, "ai_and_machine_learning": 0.15, "climate_and_energy": 0.15},
    "culture_sports": {"media_and_culture": 0.45, "sports": 0.40, "ai_and_machine_learning": 0.15},
    "generalist": {},  # empty = equal interest in every theme: the hard case, nothing to learn
}


@dataclass
class SimUser:
    user_id: str
    persona: str
    interests: np.ndarray  # the user's TRUE interest per theme at the END of their history (sums to 1); hidden from recommenders
    history: list  # article ids, oldest first
    drifted: bool  # did this user change interests part-way through?


@dataclass
class World:
    users: list  # list of SimUser
    theme_names: list  # theme order used by every `interests` vector
    theme_of: dict  # article_id -> theme
    item_popularity: dict  # article_id -> popularity weight (sums to 1)
    seed: int


def _interest_vector(persona: str, theme_names: list, rng: np.random.Generator) -> np.ndarray:
    """
    One individual's interests over `theme_names`: the persona recipe plus
    random personal variation.

    base   = the persona's weights (or equal weights for "generalist"), plus
             a small constant so no theme is exactly zero (nobody has literally
             zero interest in anything), then normalised to sum to 1.
    sample = a draw from a DIRICHLET distribution centred on `base`. A
             Dirichlet is a distribution over probability vectors (lists of
             non-negative numbers summing to 1) — exactly what an "interest
             profile" is. `concentration` controls how closely individuals
             follow the persona: high = nearly identical, low = very varied.
    """
    recipe = PERSONAS[persona]
    base = np.array([recipe.get(t, 0.0) for t in theme_names], dtype=float)
    if base.sum() == 0:  # the generalist: equal interest everywhere
        base = np.ones(len(theme_names))
    base = base + 0.02 * base.sum() / len(theme_names)  # tiny baseline for every theme
    base = base / base.sum()
    concentration = 30.0
    return rng.dirichlet(base * concentration)


def _next_read(interests, theme_names, articles_by_theme, unread, popularity, curiosity, rng) -> str:
    """Choose the next article this user reads (see the module docstring for the two-step rule)."""
    unread_list = sorted(unread)  # sorted: deterministic order, so the seed fully determines the result
    if rng.random() < curiosity:
        return str(rng.choice(unread_list))  # curiosity: any unread article, uniformly

    # Only themes that still have unread articles can be chosen; re-normalise their interests.
    open_themes = [i for i, t in enumerate(theme_names) if any(a in unread for a in articles_by_theme[t])]
    weights = np.array([interests[i] for i in open_themes])
    theme = theme_names[open_themes[rng.choice(len(open_themes), p=weights / weights.sum())]]

    candidates = [a for a in articles_by_theme[theme] if a in unread]
    pop = np.array([popularity[a] for a in candidates])
    return candidates[rng.choice(len(candidates), p=pop / pop.sum())]


def simulate_world(
    article_ids: list,
    theme_of: dict,
    n_per_persona: int = 20,
    reads_per_user: int = 14,
    seed: int = 0,
    drift_fraction: float = 0.25,
    curiosity: float = 0.15,
    popularity_skew: float = 0.7,
) -> World:
    """
    Create the whole simulated population.

    Args:
        article_ids / theme_of: the catalog and each article's theme.
        n_per_persona: users per persona (8 personas -> 160 users by default).
        reads_per_user: how many articles each user has read in total.
        seed: the random seed; the same seed gives the identical world.
        drift_fraction: share of users whose interests change at 60% of
            their history.
        curiosity: probability that a read ignores interests (random article).
        popularity_skew: how unequal article popularity is. 0 = all articles equally
            popular; larger = a few articles dominate. 0.7 is a moderate skew.

    Item popularity: articles get a "Zipf-like" popularity — the r-th most
    popular has weight 1 / r**popularity_skew (default 0.7) — assigned to a random permutation of the
    catalog, so a few articles are read much more than the rest, as on real
    sites. (Which articles are popular is random, NOT tied to theme.)
    """
    rng = np.random.default_rng(seed)
    theme_names = sorted(set(theme_of[a] for a in article_ids))
    articles_by_theme = {t: [a for a in article_ids if theme_of[a] == t] for t in theme_names}

    ranks = rng.permutation(len(article_ids))  # a random popularity rank (0 = most popular) per article
    raw = 1.0 / (ranks + 1.0) ** popularity_skew
    popularity = {a: float(w / raw.sum()) for a, w in zip(article_ids, raw)}

    switch_at = int(0.6 * reads_per_user)  # drifters change interests after this many reads
    persona_names = list(PERSONAS)
    users = []
    for persona in persona_names:
        for i in range(n_per_persona):
            interests = _interest_vector(persona, theme_names, rng)
            drifted = bool(rng.random() < drift_fraction)
            later_interests = interests
            if drifted:
                other = rng.choice([p for p in persona_names if p != persona])
                later_interests = _interest_vector(str(other), theme_names, rng)

            unread = set(article_ids)
            history = []
            for step in range(reads_per_user):
                active = later_interests if (drifted and step >= switch_at) else interests
                article = _next_read(active, theme_names, articles_by_theme, unread, popularity, curiosity, rng)
                history.append(article)
                unread.discard(article)
            users.append(SimUser(f"{persona}_{i:02d}", persona, later_interests, history, drifted))
    return World(users, theme_names, dict(theme_of), popularity, seed)


def split_history(user: SimUser, n_test: int = 3):
    """
    The standard "predict the next reads" split: the LAST `n_test` reads are
    hidden as the test, everything before is the training history.
    Returns (train_history, test_items). Splitting by TIME (not at random) is
    deliberate: a real recommender only ever knows the past, and a random
    split would leak the future into training.
    """
    return user.history[:-n_test], user.history[-n_test:]
