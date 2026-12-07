# Personalization — recommending and searching *for a particular reader*

**Code:** `simulation.py` · `recommenders.py` · `personalized_search.py` · `run_personalization.py` · `selftest.py`

> Written for someone new to recommender systems. Section 1 defines every word used later. **Everything here runs on SIMULATED readers** (we have no real ones): the numbers compare algorithms and show trade-offs; they are *not* predictions of real-world performance. Section 10 says exactly what that does and doesn't allow you to conclude.

## Contents
1. [Words you need](#1-words-you-need) · 2. [What personalization is](#2-what-personalization-is-and-what-is-different-about-news) · 3. [The sub-features](#3-the-sub-features-and-how-to-try-each) · 4. [The simulated readers](#4-the-data-simulated-readers) · 5. [The algorithms](#5-the-algorithms) · 6. [Personalized search](#6-personalized-search) · 7. [How we evaluate](#7-how-we-evaluate) · 8. [How to run](#8-how-to-run-it) · 9. [Results](#9-results) · 10. [Reading honestly](#10-how-to-read-these-results-honestly) · 11. [Next](#11-where-this-goes-next) · 12. [Code tour](#12-code-tour-reverse-engineering-two-commands) · 13. [Files](#13-files) · 14. [Further study](#14-further-study)

---

## 1. Words you need

| Word | Plain meaning | In this project |
|---|---|---|
| **User / reader** | A person using the site | 160 simulated readers |
| **Item** | A thing that can be recommended | One of the 75 articles |
| **Interaction** | A record that a user did something with an item | "reader u read article a" |
| **Implicit vs explicit feedback** | *Implicit*: behaviour you observe (reads, clicks, time spent). *Explicit*: ratings the user gives (stars, likes) | We only have **implicit** reads: we know what they read, never whether they *liked* it. Reading ≠ liking, and *not* reading ≠ disliking (they may never have seen it) |
| **History** | The ordered list of a user's interactions | oldest read first |
| **Profile** | A compact summary of someone's taste | here: one embedding vector = the average of the articles they read |
| **Candidate** | An item that is allowed to be recommended | all articles the reader hasn't read (or just the new ones) |
| **Content-based** | Recommends by what items *are* (their text/embedding) | `content` |
| **Collaborative filtering (CF)** | Recommends by *who interacted with what*; ignores item text entirely | `item_knn`, `user_knn`, `svd` |
| **Hybrid** | Combines the two | `hybrid` |
| **Cold start** | Not enough data to personalize. *User* cold start: a new reader with no history. *Item* cold start: a new article nobody has read | sections 9.2 and 9.3 |
| **Popularity bias** | Recommenders drift toward what's already popular, so popular things get more popular | measured by *coverage* |
| **Coverage** | The share of the catalog that ever gets recommended to anyone | column `coverage@k` |
| **Offline vs online evaluation** | *Offline*: score an algorithm on logged past data (what we do). *Online*: show it to real users and measure what they do (A/B test) | section 10 |
| **Filter bubble** | A reader is shown only more of what they already like and stops seeing anything else | discussed in sections 2 and 9.4 |
| **Oracle** | A cheating baseline that knows the hidden truth; a *ceiling* | the `oracle` row |

## 2. What personalization is, and what is different about news

Personalization means *the same request gets different answers for different people*, using what we know about them. Three kinds of request exist on a news site, and each gets a different tool:

| Request | Example | Personalization tool |
|---|---|---|
| **"Show me something"** (no query) | home feed, newsletter, "what to read next" | **recommender** (section 5) |
| **"Show me more like this"** (anchored on an article) | "related articles" | **item-to-item similarity** (section 3) |
| **"Find me this"** (a query) | search box | **personalized re-ranking** (section 6): same retrieval, adjusted order |

News is not like movies or shopping, and a good design has to respect that:

- **Freshness dominates.** An article's value decays in hours or days. A collaborative method is *blind to new articles* (nobody has read them yet), so for news the cold-start path (content-based) isn't an edge case, it's the main case. Section 9.2 measures it.
- **Editorial values.** A newsroom may want some stories shown to everyone regardless of taste ("must-read" / important public-interest news). Pure personalization would bury them. Practical designs reserve slots for editorial picks and for diversity.
- **Filter bubbles and trust.** Optimising for "what you'll click" can narrow what people see over time. Our offline numbers cannot measure that (it needs repeated exposure over weeks); section 9.4 shows what we *can* and can't say.
- **Privacy and transparency.** Reading history is sensitive. Good practice: collect the minimum, let users see *why* something was recommended ("because you read…" — implemented here as `because_you_read`) and control it.

## 3. The sub-features, and how to try each

| Your idea | Technical name | Algorithm | Try it |
|---|---|---|---|
| "More content similar to what I'm reading" | **item-to-item**, by content | nearest articles by embedding (`similar_by_content`) | `run_personalization.py --similar jerome_powell` |
| "Others who read this also read…" | **item-to-item**, by co-readership | `item_knn.similar_to` | same command, second list |
| "New content arrives that's similar to what I like" | **content-based recommendation** with a **profile**; works on brand-new articles | `content` | `--scenario new-content` (section 9.2) |
| "People like me read these" | **user-based CF** | `user_knn` | `--recommend <user> --algorithm user_knn` |
| "Hidden tastes shared by many readers" | **latent factors** (matrix factorisation) | `svd` | `--algorithm svd` |
| Best of both | **hybrid**, fusing rankings with `src/fusion/` | `hybrid` | `--recommend <user>` (default) |
| Search that knows me | **personalized re-ranking** | `rerank`, λ dial | `personalized_search.py "Volcker" --user macro_watcher_00` |
| "How soon does it learn me?" | **cold-start learning curve** | any | `--learning-curve` |
| Explanations | "because you read…" | `because_you_read` | shown by `--recommend` and the search command |

The more the merrier, so here are extensions that fit the same structure but are *not* built yet: diversity-aware re-ranking (MMR, using the clusters from `src/clustering/`), exploration (bandits), session-based "what's next in this visit", and editorial-slot mixing. See section 11.

## 4. The data: simulated readers

We cannot recommend to real people, so `simulation.py` invents 160 readers whose behaviour we control. That is a legitimate way to **learn** how algorithms behave — you can check an algorithm against the truth — and a poor way to **predict** real behaviour.

- **8 personas** (20 readers each), each a recipe of how much one likes each of the 13 themes in `src/clustering/themes.json`. For example `macro_watcher` = 30% central banking, 25% macro indicators, 20% economic crises, 20% markets, 5% US politics. `generalist` likes everything equally (nothing to learn: a deliberately hard case).
- **Individual variation:** each reader's actual interests are a random perturbation of their persona (a *Dirichlet* draw: a random list of weights summing to 1, centred on the recipe).
- **A read** (14 per reader): with 15% probability ("curiosity") a random unread article; otherwise pick a theme in proportion to interests, then an unread article in that theme in proportion to its **popularity** (articles have a Zipf-like popularity: a few are read much more).
- **Interest drift:** 25% of readers switch to another persona's interests for the last 40% of their reads. This is what makes *recency* matter (section 9.5).
- **The split:** the **last 3 reads are hidden** as the test; everything before is training. A split by *time* (never at random) is deliberate: a real system only ever knows the past.
- Worlds are generated from a **seed**: the same seed gives the identical world. We average results over 5 worlds (seeds 0–4).

Two properties of this simulation that shape every result, said up front:

1. **Readers choose by theme, and the themes are *my draft labels*.** So any method that can see "who reads together" learns my themes almost perfectly (it is reading the generator's own structure), while a method that depends on embeddings only recovers them as far as the embeddings happen to agree with my labels. Section 9.5 measures this.
2. **Readers are rational and stationary** (except the drift): real readers are impulsive, are influenced by what the page *shows them* (position bias), and react to news events.

## 5. The algorithms

All seven sit behind one interface (`recommenders.py`, registry by name, like `src/fusion/` and `src/clustering/`): `fit(training_histories, catalog)`, then `recommend(history, k, candidates)`. Already-read articles are never recommended. Equal scores are broken by catalog order (a stable sort), so ties are deterministic but **arbitrary**.

### The interaction matrix (the data CF works on)
`R` has one row per reader and one column per article; `R[u, i] = 1` if reader `u` read article `i`. With 160 × 75 it's tiny; real systems have millions × millions and store it sparsely. Collaborative methods use *only* `R`; content-based methods use *only* the embeddings and the reader's own history.

### Baselines: `random` and `popularity`
`random` is a shuffle: the floor. `popularity` ranks by how many readers read each article: **non-personalized**, and surprisingly hard to beat in real life. A personalized method that can't beat popularity isn't earning its complexity.

### `content` — content-based with a profile
The reader's **profile** is the weighted average of the embeddings of what they read, rescaled to length 1; each unread article is scored by cosine similarity to it (= a dot product, since all vectors have length 1):

```
profile = normalise( Σ  w_i · vector(article_i) )        score(article) = profile · vector(article)
```

Weights: all 1 (every read equal), or **exponential decay** with `half_life = h`: `w = 0.5 ** (age / h)`, where `age` is how many reads ago (newest = 0), so a read `h` reads ago counts half as much.

> **Worked example** (`selftest.py`). Reads a = (1,0), then b = (0,1) (newest). No decay: sum (1,1) → profile (0.707, 0.707). `half_life = 1`: weights a = 0.5, b = 1 → (0.5, 1) → profile (0.447, 0.894): leans toward the recent read.

*Strengths:* works the instant an article is embedded (no readers needed) and for one reader alone; explainable ("similar to X you read"). *Weaknesses:* only finds "more of the same"; limited by how well the embedding model's idea of similarity matches reader taste. *No history* → no profile → falls back to popularity.

### `item_knn` — "readers of this also read" (item-based CF)
Two articles are **similar if the same people read them**: the cosine between their columns of `R`:
`sim(i, j) = (readers of both) / ( √readers(i) · √readers(j) )`. A reader's score for an unread article is the **sum of its similarity to everything they read**.

> **Worked example.** u1 read {A,B}, u2 read {A,B}, u3 read {A,C}. `sim(A,B) = 2 / (√3·√2) = 0.816`; `sim(A,C) = 1 / (√3·1) = 0.577`; `sim(B,C) = 0`. Someone who read only A gets B (0.816) before C (0.577): more A-readers also read B.

This is the idea behind "customers who bought this also bought…". Item similarities change slowly, so they are precomputed once. *Weakness:* an article nobody has read has an empty column, so **it can never be recommended** (item cold start).

### `user_knn` — "readers like you read…" (user-based CF)
Find the readers whose histories are most similar to yours (cosine of their 0/1 vectors): your **neighbours** (default 20). Score each article by `Σ similarity(you, neighbour) · R[neighbour, article]`. It excludes your own row, otherwise your closest "neighbour" would be you. *Compared with item_knn:* needs similarity to every user at request time, which is why large systems prefer item-based or factor models.

> **Worked example.** Same data; a reader who read {A} has cosine 1/√2 = 0.707 with each of u1, u2, u3. Score(B) = 0.707 + 0.707 = 1.414 (u1 and u2 read B); score(C) = 0.707 (only u3). B first.

### `svd` — latent factors (the matrix-factorisation family)
The 160 × 75 matrix is "really" explained by a few hidden **tastes** (macro-economics, tech, geopolitics…) that nobody labelled. A truncated **SVD** of `R` discovers them: each factor is a direction in item space (a bundle of articles read together). To score a reader (they aren't in the factorisation, so we *fold them in*): `taste = Vr · h` (how strongly their history loads on each factor), `score = Vrᵀ · taste` (articles that share factors with their history). With `rank = 8` factors.

> **Worked example.** Readers either read {A,B} or {C,D}. The two factors are (A+B) and (C+D) directions. A reader of {A} loads 1/√2 on the first factor and 0 on the second, so scores come out A = 0.5, B = 0.5, C = D = 0: B recommended, C and D not.

This is the **same maths as PCA** (`src/clustering/README.md` section 5) applied to the reader × article matrix: "PCA on who-read-what". Production systems use matrix factorisation tuned for implicit data (e.g. ALS) rather than a plain SVD, but the idea is this.

### `hybrid` — fuse the rankings
The two families fail in opposite situations (content can't see co-reading patterns; CF can't see new articles), so combine them. Our `hybrid` **reuses `src/fusion/`**: each component ranks all candidates and the lists are merged with reciprocal rank fusion (or any other algorithm: `fusion="zscore"`, `fusion_params={"weights": (2, 1)}`). A component that gives every candidate the **same score abstains**: its "ranking" would be just catalog order, i.e. noise. This is the same problem as merging BM25 with vector search, in a different costume.

### Side by side

| | needs other readers | handles a new article | handles a new reader | explainable | main weakness |
|---|---|---|---|---|---|
| random | no | yes | yes | – | useless |
| popularity | yes | no | yes | trivially | not personalized |
| content | no | **yes** | needs a few reads | **yes** | "more of the same" |
| item_knn | yes | **no** | needs a few reads | somewhat | blind to new items |
| user_knn | yes | **no** | needs a few reads | somewhat | slow at scale; blind to new items |
| svd | yes | **no** | needs a few reads | hard (latent) | blind to new items; needs tuning |
| hybrid | yes | yes (via content) | needs a few reads | partly | not automatically better (section 9.1) |

## 6. Personalized search

Search answers a *query*; personalization must not wreck that. So `personalized_search.py` keeps retrieval exactly as it is and only **re-orders** the results:

1. **Retrieve:** `hybrid_search` returns the top 20 candidates (nothing can be added that the query didn't find).
2. **Score each candidate twice:** *relevance* (the search's fused score) and *affinity* (cosine between the reader's profile and the article).
3. **Rescale both to 0–1** with min-max over the candidate list. Raw they live on different scales (an RRF score ~0.03; a cosine ~0.8), so adding them raw would let the bigger numbers decide everything: the same trap as in `src/fusion/`.
4. **Blend:** `final = (1 − λ) · relevance + λ · affinity`. λ ("personalization") is the dial: **0 = ordinary search, 1 = only what you like**. With no history there is no profile, so you get ordinary search.

> **Worked example** (`selftest.py`). Candidates X and Y with relevance 1 and 0; reader affinities (after rescaling) 0 and 1. At λ = 0.4 X wins (0.6 vs 0.4); at λ = 0.5 they tie (0.5 each); at λ = 0.6 Y wins. The dial decides who wins *only when the two signals disagree*.

Real output for the query `Volcker`, same candidates, two different readers (`personalized_search.py "Volcker" --user ...`):

```
macro_watcher_00 (λ=0.3)                         tech_builder_00 (λ=0.5)
 1. stagflation            (was #1)               1. generative_artificial_intelligence (was #3 ▲)
 2. inflation              (was #2)               2. information_retrieval              (was #4 ▲)
 3. generative_artificial… (was #3)               3. inflation                          (was #2 ▼)
 4. information_retrieval  (was #4)               4. stagflation                        (was #1 ▼)
 5. monetary_policy        (was #6 ▲)             5. large_language_model               (was #20 ▲)   rel=0.00 aff=1.00
```

The macro reader keeps the economics on top; the tech reader gets the AI articles promoted. But look at the last line: **`large_language_model` jumps from search rank #20 to #5** for a query about a central banker, purely because it matches the reader's taste (its rescaled relevance is 0.00, i.e. the weakest of the 20). That is the danger of a high λ over a deep candidate pool, quantified in section 9.4. Two more things worth noticing: in search, showing an article the reader *already read* (`monetary_policy` for the macro reader) is legitimate, since people re-find things, whereas a *recommendation* list hides read articles; and min-max stretches even tiny relevance differences among the weak candidates to the full 0–1 range, which makes the blend more aggressive than λ suggests.

## 7. How we evaluate

**Protocol (next-read).** Fit every recommender on the population's *training* histories; for each reader, give it their training history and ask for a ranked top-k of unread articles; the three hidden reads are the "right answers". Metrics are the ones from `evals/README.md` (hit@k, recall@k, nDCG@k, MRR), reused from `evals/metrics.py`; a recommender's output is just a ranked list, like a search result. **Coverage@k** (share of the catalog ever recommended) is added because accuracy alone hides a recommender that sends everyone to the same ten articles.

**Anchors.** `random` (the floor) and the **oracle** (ranks by the reader's *true hidden* interests: a ceiling, since reads are still partly random). Sanity check on the floor: with ~64 unread articles, 3 hidden, and k = 10, a random list hits at least one with probability 1 − C(61,10)/C(64,10) ≈ **0.405**; we measure 0.409 for `random`. 

**Scenarios.** `next-read` (rank all unread articles); `new-content` (15 articles are hidden from *everyone's* training history, as if published afterward, and only those are ranked); `learning curve` (the recommender is told only the last N training reads; the pool of candidates is held fixed so only the *information used* changes).

**Averaging.** Every number is a mean over 160 readers per world and 5 worlds; `±` is the standard deviation *across worlds*, which captures how much the result depends on the random world.

## 8. How to run it

Prerequisites: corpus + index (`src/ingestion/`, `src/indexing/`). From the project root:

```
.venv/bin/python src/personalization/run_personalization.py                       # next-read: compare all recommenders
.venv/bin/python src/personalization/run_personalization.py --scenario new-content
.venv/bin/python src/personalization/run_personalization.py --learning-curve
.venv/bin/python src/personalization/run_personalization.py --search-eval         # personalized search: the λ trade-off
.venv/bin/python src/personalization/run_personalization.py --list-users
.venv/bin/python src/personalization/run_personalization.py --recommend tech_builder_03 --algorithm "content+decay(3)"
.venv/bin/python src/personalization/run_personalization.py --similar jerome_powell
.venv/bin/python src/personalization/personalized_search.py "Volcker" --user macro_watcher_00 --personalization 0.3
.venv/bin/python src/personalization/personalized_search.py "transformer" --history chatgpt,openai,nvidia --personalization 0.5
.venv/bin/python src/personalization/selftest.py
```

| Flag | Default | Meaning |
|---|---|---|
| `--scenario` | `next-read` | `next-read` or `new-content` |
| `--k` | 10 (next-read) / 5 (new-content) | list length the metrics look at |
| `--seeds` | 5 | simulated worlds to average over |
| `--learning-curve`, `--search-eval` | off | the other two experiments |
| `--recommend USER`, `--algorithm NAME` | – , the hybrid | recommend for one simulated reader (`--list-users` shows ids) |
| `--similar ARTICLE` | – | "more like this", by content and by co-readership |
| `personalized_search.py --personalization` | 0.3 | λ in [0, 1] |
| `personalized_search.py --half-life` | off | recency decay of the profile, in reads |
| `personalized_search.py --history a,b,c` | – | use your own reading history instead of `--user` |

The knobs inside the code (edit and re-run): `n_neighbors` (user_knn, default 20), `rank` (svd, default 8), `half_life` (content), `fusion`/`fusion_params` (hybrid and search), and the simulation's `drift_fraction`, `curiosity`, `popularity_skew`, `reads_per_user`.

## 9. Results

All numbers are produced by the commands in section 8. **Simulated readers, 75 articles; read section 10 before quoting any of this.**

### 9.1 Next-read: who recommends best? (k = 10, 5 worlds)

| Recommender | hit@10 | recall@10 | nDCG@10 | MRR | coverage |
|---|---|---|---|---|---|
| random | 0.409 ±0.026 | 0.154 | 0.099 ±0.008 | 0.126 | 100% |
| popularity | 0.491 ±0.021 | 0.203 | 0.133 ±0.012 | 0.165 | 24% |
| content | 0.718 ±0.026 | 0.402 | 0.295 ±0.023 | 0.359 | 87% |
| content + decay(3) | 0.749 ±0.035 | 0.415 | 0.298 ±0.019 | 0.358 | 91% |
| **item_knn** | **0.869 ±0.015** | **0.535** | **0.415 ±0.012** | **0.496** | 98% |
| user_knn | 0.839 ±0.023 | 0.535 | 0.414 ±0.016 | 0.487 | 99% |
| svd | 0.845 ±0.022 | 0.530 | 0.413 ±0.011 | 0.490 | 99% |
| hybrid (content + item_knn) | 0.823 ±0.019 | 0.501 | 0.375 ±0.020 | 0.438 | 96% |
| *oracle (ceiling)* | *0.936 ±0.019* | *0.649* | *0.520 ±0.018* | *0.606* | *100%* |

- Every personalized method beats `popularity`, which beats `random`: **personalization works in the simulation**, and the collaborative family comes within ~0.1 nDCG of the oracle.
- **Popularity covers only 24% of the catalog**: it sends everyone to the same few articles. Every personalized method reaches 87–99%.
- **The hybrid is *worse* than item_knn alone** (nDCG 0.375 vs 0.415; the gap exceeds the world-to-world spread). Fusing a strong method with a weaker one dragged the result toward the weaker. A hybrid is not automatically better; its value here is mostly robustness, which the next two tables show.
- `item_knn`, `user_knn` and `svd` are statistically indistinguishable (0.413–0.415).
- Content + decay(3) ≈ content here (0.298 vs 0.295, inside the noise); see 9.5 for when decay matters.

### 9.2 New content: recommending articles nobody has read (k = 5, 15 new articles)

| Recommender | hit@5 | recall@5 | nDCG@5 | coverage |
|---|---|---|---|---|
| random | 0.691 ±0.047 | 0.335 | 0.273 ±0.017 | 100% |
| popularity | 0.662 ±0.035 | 0.300 | 0.246 ±0.029 | 33% |
| **content** | **0.877 ±0.031** | **0.568** | **0.503 ±0.033** | 91% |
| content + decay(3) | 0.867 ±0.049 | 0.551 | 0.491 ±0.033 | 93% |
| item_knn | 0.662 ±0.035 | 0.300 | 0.246 ±0.029 | 33% |
| user_knn | 0.662 ±0.035 | 0.300 | 0.246 ±0.029 | 33% |
| svd | 0.729 ±0.060 | 0.351 | 0.279 ±0.032 | 91% |
| hybrid (content + item_knn) | 0.877 ±0.031 | 0.568 | 0.503 ±0.033 | 91% |
| *oracle (ceiling)* | *0.932 ±0.030* | *0.730* | *0.679 ±0.034* | *100%* |

**The collaborative methods collapse**: nobody has read these articles, so they have no information. **Content-based works** (0.877 vs random 0.691). This is the single most important result for news, where *most* of the interesting content is new.

Three rows here are **not what they look like**:
- `popularity`, `item_knn` and `user_knn` have *identical* numbers. They are not "equally good": all three give every new article a score of **0**, so the tie is broken by catalog (alphabetical) order and they return the *same arbitrary list*. Their 0.662 is just how well that alphabetical order happens to do, and it is below random's 0.691 by chance.
- `svd`'s 0.729 comes from floating-point noise in tiny factor values acting as a different arbitrary order; it is within the spread of random (±0.060), not a signal.
- The `hybrid` equals `content` *exactly*, because the abstention rule (section 5) dropped the all-zero item_knn list.

### 9.3 Cold start: how many reads does it take? (hit@10, 5 worlds)

| reads known | 0 | 1 | 2 | 3 | 5 | 8 | 11 |
|---|---|---|---|---|---|---|---|
| popularity | 0.491 | 0.491 | 0.491 | 0.491 | 0.491 | 0.491 | 0.491 |
| content | 0.491 | 0.669 | 0.699 | 0.728 | 0.729 | 0.731 | 0.718 |
| item_knn | 0.411 | 0.721 | 0.792 | 0.816 | 0.851 | 0.865 | 0.869 |
| user_knn | 0.411 | 0.713 | 0.741 | 0.790 | 0.851 | 0.831 | 0.839 |
| svd | 0.411 | 0.706 | 0.765 | 0.794 | 0.828 | 0.839 | 0.845 |
| hybrid | 0.491 | 0.720 | 0.768 | 0.799 | 0.830 | 0.832 | 0.823 |

- `popularity` is flat, as a non-personalized baseline must be (a sanity check on the protocol).
- A **brand-new reader** (0 reads) gets popularity from `content` and the hybrid (0.491); the collaborative methods have nothing, so they return an arbitrary order (0.411, about random).
- **A single known read is a big jump for every method**: content goes 0.491 → 0.669 (+0.18) and the collaborative methods 0.411 → 0.71–0.72 (+0.30), all landing at 0.67–0.72. Most of the learning happens in the first 1–3 reads; the curve then flattens, and `content` plateaus at ~0.73 around 3–5 reads.
- *Caveat specific to this simulation:* with 75 articles in 13 clean themes, one read already tells you the theme. Real readers, real catalogs and noisy behaviour need many more reads.

### 9.4 Personalized search: what λ costs and buys (40 readers × 56 golden queries, k = 5)

| λ | nDCG@5 vs golden labels | alignment@5 | distinct themes@5 |
|---|---|---|---|
| 0.0 (plain search) | 0.869 | 0.251 | 2.61 |
| 0.1 | 0.838 | 0.290 | 2.64 |
| 0.2 | 0.785 | 0.331 | 2.72 |
| 0.3 | 0.742 | 0.347 | 2.75 |
| 0.5 | 0.672 | 0.365 | 2.83 |
| 0.7 | 0.380 | 0.451 | 3.12 |
| 1.0 | 0.121 | 0.482 | 3.28 |

*nDCG@5 vs golden*: how well the top 5 match the human relevance labels of `evals/queries.json` (did we hurt the answers?). *alignment@5*: share of the top 5 whose theme is among the reader's true top-3 interests.

- **Personalization is not free.** Even λ = 0.1 costs 0.03 nDCG (0.869 → 0.838); λ = 0.3 costs 0.13 for +0.10 alignment; past λ = 0.5 relevance collapses (0.380 at 0.7). The `large_language_model`-for-a-Volcker-query example in section 6 is this effect.
- **My prediction was wrong, and the reason matters.** I expected "distinct themes" to *fall* with λ (the filter bubble: only your own topics). It *rose* (2.61 → 3.28). The likely reading: plain search results cluster in one theme because they answer one topic; personalizing away from the query pulls in articles from the reader's *several* interests, so the list becomes a scattered mix as relevance collapses (consistent with the nDCG collapse in the same rows). So **this column measures "how off-topic did the list get", not "how bubble-like"**. A real filter-bubble measurement needs a *feedback loop* (what you read today shapes what you're shown tomorrow, over many days), which this experiment does not simulate. We have not measured filter bubbles.
- A practical reading: keep λ small (≈ 0.1–0.2) and/or re-rank only a shallow pool; but this is one simulated population, *not tuned and not a recommendation*.

### 9.5 Two experiments that test my own explanations

**Why does collaborative beat content-based here?** My first guess was popularity: readers pick articles within a theme by popularity, which only collaborative methods can see. I tested it by setting `popularity_skew = 0` (all articles equally popular). **Refuted:** the gap barely moved (item_knn 0.395 vs content 0.288 nDCG, against 0.415 vs 0.295). Second guess: collaborative methods learn the simulation's themes *exactly* from co-reading (readers choose by theme), while content-based must infer them through embedding geometry, which only partly matches my draft themes. I tested it by giving the content recommender **one-hot theme vectors** instead of embeddings: its nDCG jumped from 0.295 to **0.401** (item_knn 0.415). **Supported:** most of the gap is "the embeddings don't match my theme labels", not "collaborative is better than content". In a world where taste follows what articles are *about* in a way embeddings capture, the gap would be smaller; in a world with taste patterns text can't see, larger.

**When does recency decay help?** Content with and without `half_life = 3`, 8 worlds, nDCG@10, varying how many readers drift:

| readers who drift | content | content + decay(3) | gain | decay wins in |
|---|---|---|---|---|
| 0% | 0.338 | 0.321 | **−0.016** | 0 of 8 worlds |
| 25% (default) | 0.287 | 0.294 | +0.007 | 6 of 8 |
| 60% | 0.216 | 0.253 | **+0.037** | 8 of 8 |

Decay is a *bet that tastes change*: it hurts when nobody drifts (it throws away useful old evidence), helps when they do. In news, where interest is short-lived, the bet usually pays; here it depends entirely on the drift we put in.

## 10. How to read these results honestly

- **Simulated readers answer "can the algorithm recover the interests I invented?", not "would real readers like it?".** Real data brings noise, position bias (people click what is shown first), popularity feedback loops, bots, and tastes that text can't see. Offline numbers on real logs correlate only loosely with online A/B results.
- **The ranking of methods inherits my simulation.** Readers choose by *my draft themes*; collaborative methods see that structure directly (section 9.5). Don't conclude "item_knn beats content" in general.
- **Small world:** 75 articles, 160 readers, 14 reads each. A catalog this small makes hit@10 generous (10 of ~64 candidates is 16% of the catalog); compare methods, not absolute numbers. `±` covers world-to-world variation only.
- **The hidden reads are *random draws* from interests**, so even the oracle isn't perfect (hit@10 0.94). A gap to the oracle isn't all "the algorithm's fault".
- **Ties are arbitrary** (9.2). Whenever several methods show *identical* numbers, check whether they are returning the same default order.
- **Implicit feedback is ambiguous:** a read isn't a like.
- **Not measured at all:** filter bubbles, long-term effects, freshness, editorial slots, fairness, latency, and any real user's satisfaction.
- **The λ evaluation uses my invented interests *and* the golden search labels together**; it shows a trade-off's *shape*, not a recommended setting.

## 11. Where this goes next

Natural follow-ups (none built yet), roughly by how much each teaches:

1. **Diversity-aware re-ranking (MMR).** After scoring, pick results one at a time by "relevance minus similarity to what's already chosen", or take the best from each cluster of `src/clustering/`. This is the direct answer to the filter-bubble worry and to the λ trade-off in 9.4.
2. **Exploration (bandits).** Recommending only what's predicted best never learns about the rest. Epsilon-greedy or Thompson sampling reserve some slots for trying things: the *explore vs exploit* trade-off.
3. **A feedback-loop simulation.** Let recommendations influence what simulated readers read next, over many rounds, and *then* measure filter bubbles and popularity concentration for real.
4. **Better collaborative models for implicit data:** ALS (alternating least squares) and BPR (Bayesian personalized ranking) are the standard step up from the plain SVD here.
5. **Freshness-aware ranking:** decay article scores with age, essential for news.
6. **Editorial slots and business rules:** mix curated "must-read" items into every list.
7. **Session-based and real-time:** use what the reader did *in this visit*.
8. **Learning to rank / two-tower models:** learn the blend (instead of a fixed λ) from click data; the architecture behind large production recommenders.

## 12. Code tour: reverse-engineering two commands

Names below are functions (they survive line-number changes).

### Command A: `run_personalization.py --recommend tech_builder_03`

| Step | What happens | Where |
|---|---|---|
| 1 | Load the 75 article vectors (average of each article's chunk vectors) into a `Catalog` | `recommenders.py: load_catalog` → `clustering/data.py: load_article_vectors` |
| 2 | Invent the readers: personas → individual interests (Dirichlet) → 14 reads each, with curiosity, popularity and drift | `simulation.py: simulate_world` → `_interest_vector`, `_next_read` |
| 3 | Build the chosen recommender and **fit** it on everyone's history: builds the interaction matrix `R`, article popularity, and (item_knn) the item-similarity matrix | `run_personalization.py: build_recommenders` → `recommenders.py: Recommender.fit` → `interaction_matrix`, `ItemKNNRecommender._fit` |
| 4 | Ask for recommendations. For the hybrid: each component ranks **all** unread articles… | `HybridRecommender.recommend` → each component's `Recommender.recommend` → `score_items` |
| 5 | …`Recommender.recommend` masks already-read articles and sorts by score (stable) | `recommenders.py: Recommender.recommend` |
| 6 | The component rankings are reshaped to `{id, score, rank}` and merged by the fusion algorithm; components with all-equal scores abstain | `HybridRecommender.recommend` → `fusion/fusion_algorithms.py: get_fusion_algorithm(...).fuse` |
| 7 | Print each recommendation with the past reads it resembles | `run_personalization.py: recommend_for` → `recommenders.py: because_you_read` |

### Command B: `personalized_search.py "Volcker" --user macro_watcher_00`

| Step | What happens | Where |
|---|---|---|
| 1 | Resolve the reader's history (the same simulated world, seed 0) | `personalized_search.py: main` → `simulation.py: simulate_world` |
| 2 | **Ordinary search**: BM25 + vector search fused (20 candidates) | `search/hybrid_search.py: hybrid_search` |
| 3 | **Profile** = (decay-weighted) average of the reader's article vectors | `recommenders.py: build_profile` |
| 4 | For each candidate: relevance (fused score), affinity (cosine to the profile); both rescaled 0–1 | `personalized_search.py: rerank` → `min_max` |
| 5 | Blend `(1-λ)·relevance + λ·affinity`, sort, attach "because you read…" | `rerank` |
| 6 | Print plain vs personalized, with each result's old rank | `personalized_search.py: _print_results` |

**Ways to explore it** (predict the result, then check):
- Run Command B with `--personalization 0`, then `0.3`, then `0.9`, and watch where `original_rank` and `rel`/`aff` disagree: find the exact λ at which the first reorder happens.
- Run `--recommend macro_watcher_01 --algorithm item_knn` and `--algorithm "content+decay(3)"`: that reader *drifted* (see `--list-users`); which one follows the new interests?
- Edit `n_neighbors` in `UserKNNRecommender` (try 3 and 100) and re-run the evaluation: too few neighbours is noisy; too many drifts toward popularity.
- In `simulate_world` set `curiosity=0.5`: with half the reads random, how much does the gap to `popularity` shrink? (I haven't run this one.)
- Put `breakpoint()` as the first line of `ItemKNNRecommender.score_items`, run `--recommend`, and inspect `self.item_similarity[:, rows]`.
- `selftest.py` recomputes every worked example above by hand; change an expected number and watch it fail.

## 13. Files

| File | Role |
|---|---|
| `simulation.py` | the invented readers: personas, interests, reads with curiosity/popularity/drift, time split |
| `recommenders.py` | the 7 recommenders + registry, the profile, "because you read", "more like this" |
| `personalized_search.py` | search + re-ranking (`rerank`, `personalized_search`) and its command-line tool |
| `run_personalization.py` | evaluation harness (next-read, new-content, learning curve, search λ sweep) and interactive commands |
| `selftest.py` | hand-computed checks (`.venv/bin/python src/personalization/selftest.py`) |

Reused from the rest of the project: `evals/metrics.py` (ranking metrics), `src/fusion/` (the hybrid), `src/search/hybrid_search.py` (retrieval), `src/clustering/data.py` and `themes.json` (article vectors and themes).

## 14. Further study

- **Overview:** Ricci, Rokach & Shapira (eds.), *Recommender Systems Handbook*; Jannach et al., *Recommender Systems: An Introduction*. Aggarwal, *Recommender Systems: The Textbook*.
- **Item-based CF:** Sarwar, Karypis, Konstan & Riedl (2001), *Item-based collaborative filtering recommendation algorithms*; Linden, Smith & York (2003), *Amazon.com recommendations: item-to-item collaborative filtering*.
- **Matrix factorisation:** Koren, Bell & Volinsky (2009), *Matrix Factorization Techniques for Recommender Systems*; for implicit feedback, Hu, Koren & Volinsky (2008), *Collaborative Filtering for Implicit Feedback Datasets* (ALS); Rendle et al. (2009), *BPR: Bayesian Personalized Ranking from Implicit Feedback*.
- **Deep recommenders:** Covington, Adams & Sargin (2016), *Deep Neural Networks for YouTube Recommendations* (candidate generation then ranking, "two-stage").
- **Diversity:** Carbonell & Goldstein (1998), *The use of MMR, diversity-based reranking* (also in `src/clustering/README.md`).
- **Evaluation:** Herlocker et al. (2004), *Evaluating collaborative filtering recommender systems*; and on why offline metrics mislead, the literature on *position bias*, *counterfactual / off-policy evaluation* and *interleaving*.
- **Filter bubbles and their critics:** Pariser (2011), *The Filter Bubble*; later empirical work finds the effects smaller and more nuanced than the popular claim, so treat both the claim and the rebuttals with care.
- **Exploration:** Li et al. (2010), *A contextual-bandit approach to personalized news article recommendation* (a news-specific classic).
- **Cold start:** content-based and hybrid approaches; "meta-learning" for new users and items.
