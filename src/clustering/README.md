# Clustering — finding groups nobody told us about

**Code:** `clustering_algorithms.py` · `clustering_metrics.py` · `cluster_labels.py` · `dimensionality.py` · `visualize.py` · `run_clustering.py` · `data.py` · `selftest.py` · **Data:** `themes.json` (draft labels) · **Pictures:** `data/clustering/*.png` (generated)

> Written for someone new to machine learning. Section 1 defines every word used later; skim it first and come back to it.

## Contents
1. [Words you need](#1-words-you-need) · 2. [What and why](#2-what-clustering-is-and-why-a-search-system-wants-it) · 3. [What we cluster](#3-what-we-cluster) · 4. [The algorithms](#4-the-algorithms) · 5. [Dimensionality reduction: PCA and t-SNE (unsupervised)](#5-dimensionality-reduction-an-unsupervised-technique-pca-and-t-sne) · 6. [Choosing K](#6-choosing-k-how-many-clusters) · 7. [Judging a clustering](#7-judging-a-clustering-metrics-from-zero) · 8. [How to run](#8-how-to-run-it) · 9. [Results](#9-results-on-our-corpus) · 10. [Reading honestly](#10-how-to-read-these-results-honestly) · 11. [Next: use it in search](#11-where-this-goes-next) · 12. [Code tour](#12-code-tour-reverse-engineering-what-run_clusteringpy-does) · 13. [Files](#13-files) · 14. [Further study](#14-further-study)

---

## 1. Words you need

| Word | Plain meaning | In this project |
|---|---|---|
| **Vector** | A list of numbers; a point in space | An embedding: 384 numbers for an article or chunk (`src/embedding/README.md`) |
| **Distance / similarity** | How far apart / how alike two points are | **Cosine similarity**: 1 = same direction (same meaning), 0 = unrelated. Distance ≈ 1 − similarity |
| **Cluster** | A group of points that are close to each other | e.g. all the articles about the Fed |
| **Centroid / center** | The average position of a cluster's points | The "middle" of a topic |
| **K** | How many clusters you ask for | The knob for k-means, agglomerative, GMM. *Not* the "top-k" of search — a different thing with the same letter |
| **Unsupervised** | Nobody provides the right answer | We never tell the algorithm the topics; it must find structure. (Compare *supervised* classification, where you train on labelled examples.) |
| **Hard vs soft assignment** | "this point is in cluster 3" vs "70% cluster 3, 25% cluster 5" | k-means is hard; GMM can be soft |
| **Noise** | A point that belongs to no cluster | Only HDBSCAN produces it (label `-1`) |
| **Variance** | How spread out numbers are around their average | PCA keeps the directions with the most variance |
| **Principal component** | One direction of greatest spread found by PCA | Section 5 |
| **Dimension** | One number in a vector | 384 per embedding — impossible to picture, hence section 5 |
| **Local optimum** | A solution that can't be improved by small steps, though a better one exists elsewhere | Why k-means is restarted from several starting points |
| **Random seed** | A number that fixes "random" choices so a run is repeatable | Same seed → identical result; different seed → possibly different clusters |
| **Ground truth / labels** | The answer you compare against | Our draft theme per article (`themes.json`) |

## 2. What clustering is, and why a search system wants it

Clustering groups similar items **without being told the groups**. For search it answers questions that retrieval alone can't:

- *What topics does my corpus contain?* (explore an unfamiliar collection)
- *Are these ten results ten different things, or one thing ten times?* (diversify results)
- *Which topic is this query about?* (route a query to a section of the index)
- *What does this reader like?* (personalization: a profile as a weighted mix of clusters — the planned next feature)

**Status:** this folder builds and evaluates the clusterings. Wiring them into search (grouping/diversifying results, routing) is *not* built yet — see [section 11](#11-where-this-goes-next).

## 3. What we cluster

Two **levels**, because they ask different questions (`--level`):

| Level | A point is | Count | Question | Notes |
|---|---|---|---|---|
| `article` (default) | one article's vector = the **average** of its chunk vectors, re-scaled to length 1 | 75 | Which *articles* belong together? | small enough to inspect point by point |
| `chunk` | one chunk's vector | 3,000 (random sample of 8,784) | Which *passages* belong together? | a cluster can mix passages from different articles; sampled because several steps compare every point with every other |

Vectors come from the `fixed` chunk index by default (`--strategy`). Why: averaging chunk vectors to represent an article works best when chunks are equal-sized; `semantic` chunks vary from a few tokens to 2,900 (and ~10% are truncated by the model — see `src/chunking/README.md`), and `fixed_overlap` counts overlapping text twice.

The **draft themes** (`themes.json`) assign each of the 75 articles to one of 13 themes (central banking, AI & machine learning, climate & energy, ...). They are the yardstick for the "external" metrics in section 7. **I wrote them from topic knowledge; they are not reviewed by a human**, each article gets exactly one theme although many straddle two, and `themes.json` lists the debatable ones under `"uncertain"` (e.g. `nvidia`, `misinformation`, `china`, `wordle`). Treat every score against these themes as "agreement with a first draft", not as accuracy. To change a label, move the article's id to another list inside `themes` (see the note at the top of `themes.json`).

## 4. The algorithms

All five share one interface (`clustering_algorithms.py`): `fit_predict(vectors)` returns one integer per point, `-1` meaning noise — the same registry-by-name pattern as `src/fusion/`.

### k-means — `kmeans` (scikit-learn) and `kmeans_scratch` (written from scratch, so you can read it)

The idea: represent each cluster by a **center**, and repeat two steps until nothing changes (this is *Lloyd's algorithm*):

```
1. ASSIGN  every point to its nearest center
2. UPDATE  each center to the average of the points just assigned to it
```

Each round can only lower the total squared distance from points to their centers (called **inertia**), so it must settle — but only into a *local* optimum that depends on where the centers started. Two defences, both in the code: start the centers well apart (**k-means++**: pick each new starting center at random, with probability proportional to its squared distance from the centers already chosen, and in our version keep the best of a few candidates) and **restart** `n_init=10` times, keeping the lowest-inertia run.

- *You choose* K. Assumes roughly round, similar-sized clusters. Gives hard assignments.
- On our unit-length vectors, squared distance = 2 − 2·cosine, so minimising it also groups by cosine similarity.
- **Scratch vs scikit-learn:** the from-scratch loop is correct (started from scikit-learn's final centers it stays there, and it converges in 2–6 rounds), but its *starting points* are a little worse, so it settles in slightly worse optima. Measured on our 75 articles (K=13, 5 seeds × 10 restarts, average inertia, lower is better): single-candidate k-means++ **7.85** → greedy candidates (what the code does) **7.66** → scikit-learn **7.57**. We did not chase the last 1%.

### Agglomerative (hierarchical) — `agglomerative`

Start with every point as its own cluster; repeatedly **merge the two closest clusters** until K remain. The merge history is a tree (a *dendrogram*); asking for K clusters cuts the tree. "Closest" is the *linkage*: `ward` (merge the pair that increases within-cluster spread least — compact, similar-sized clusters; our default), `average`, `complete` (farthest pair), `single` (nearest pair; prone to long stringy "chains").

- Deterministic: no seed, same answer every run. Cost grows with points², hence the chunk sample.
- You choose K (or cut the tree at a distance).

### Gaussian Mixture Model — `gmm`

Model the data as a blend of K bell-curve blobs, each with its own center and spread, and find the blobs that make the data most likely, using **EM** (Expectation-Maximization): *E* — work out how responsible each blob is for each point (a probability); *M* — re-fit each blob to the points, weighted by those probabilities; repeat.

- **Soft** clustering: a point can be 60% one blob, 40% another (good for articles straddling two topics; we output only the most likely one, but probabilities are available).
- Needs far more data than k-means: a full blob in 384 dimensions has ~74,000 parameters. So we first reduce to 10 dimensions with PCA and use `covariance_type="diag"` (spread per axis, no tilt between axes). With 75 points and 13 blobs it is still thin data.
- Can choose K itself by **BIC** (Bayesian Information Criterion: fit quality minus a penalty for complexity); the code records `bic_` but the runner does not sweep it yet.

### HDBSCAN — `hdbscan`

Clusters are **dense regions** separated by sparse ones. HDBSCAN builds a hierarchy of clusters across all density levels and keeps the groups that stay together the longest.

- You do **not** choose K. It finds however many dense groups exist, in any shape.
- Points in sparse regions are labelled **noise** (`-1`) instead of being forced into a cluster — for a corpus, "this article belongs to no topic group" is a legitimate answer, and a safeguard against junk clusters.
- Main knob: `min_cluster_size` — the smallest group that counts. Too large → everything is noise (at 15 on our 75 articles it finds *zero* clusters); too small → many tiny clusters.
- PCA to 10 dimensions first, because density is hard to measure in 384.

### Side by side

| | k-means | Agglomerative | GMM | HDBSCAN |
|---|---|---|---|---|
| You choose K? | yes | yes (or a cut) | yes (or BIC) | **no** |
| Cluster shape | round blobs | compact (ward) | ellipses | **any** |
| Noise points? | no | no | no | **yes** |
| Assignment | hard | hard | **soft** available | hard |
| Random? | yes (seed) | no | yes (seed) | no |
| Needs lots of data? | no | no | **yes** | moderate |
| Main weakness | must pick K; local optima | cost ∝ n²; no re-assignment once merged | unstable on small data | sensitive to `min_cluster_size`; can label most points noise |

## 5. Dimensionality reduction: an unsupervised technique (PCA and t-SNE)

Embeddings have 384 numbers per item; screens have 2, and several algorithms (GMM, HDBSCAN) work badly in hundreds of dimensions. **Dimensionality reduction** replaces each item's 384 numbers with a few, keeping as much of the structure as possible.

### 5.1 Supervised vs unsupervised — where PCA sits

| | Supervised learning | Unsupervised learning |
|---|---|---|
| Learns from | examples **with the right answer** (input → label) | the data **alone**, no answers |
| Typical question | "Is this email spam?" "Which intent is this query?" | "What groups exist?" "What are the main directions of variation?" |
| In this project | training the embedding model itself used (query, relevant passage) *pairs*, a form of supervision; a learned re-ranker would be supervised (not built) | **PCA, t-SNE, k-means, agglomerative, GMM, HDBSCAN** |

So yes: **PCA is an unsupervised algorithm.** It sees only the matrix of vectors; it is never told the themes. (BM25 and TF-IDF are not "machine learning" at all — they are fixed statistical formulas with nothing to learn.) The practical consequence: PCA keeps whatever *varies the most*, which is not necessarily what *matters most* to you. A supervised cousin, LDA (Linear Discriminant Analysis), instead picks directions that best separate known classes.

Why reduce at all: (1) **visualisation** — you can only plot 2 numbers; (2) **fewer, steadier numbers** — drop directions that carry mostly noise; (3) **help other algorithms** — density and Gaussian models behave better in ~10 dimensions than in 384 (the "curse of dimensionality": in very high dimensions all points look roughly equally far apart, so "nearby" loses meaning); (4) **speed and storage**.

### 5.2 PCA step by step

**Idea:** find the directions along which the cloud of points is most spread out, and describe each point using only its position along the first few. Picture a cigar-shaped cloud in 3-D: its first direction runs along the cigar, its second across the thick part, and the third (thin) direction is nearly noise.

1. **Centre** the data (subtract the mean vector) so the cloud sits on the origin.
2. **Find directions.** The first *principal component* is the direction of greatest spread; the second is the direction of greatest spread *perpendicular* to the first; and so on. Linear algebra delivers all of them at once: the **SVD** (Singular Value Decomposition) of the centred matrix.
3. **Measure.** Each direction's share of the total spread is its **explained variance ratio**; the shares sum to 1 over all components.
4. **Project.** To reduce to d dimensions, keep each point's coordinates along the first d components only (a coordinate along a unit direction is just a dot product).

> **Worked example** (checked in `selftest.py`). Four points: (2,0), (−2,0), (0,1), (0,−1). Their mean is the origin. Spread (variance) along x = (4+4)/3 = 8/3; along y = (1+1)/3 = 2/3. Total = 10/3, so x carries 0.8 and y carries 0.2 of the variance. The first component is therefore the x axis, the second the y axis. Reducing to **one** dimension keeps each point's x coordinate and keeps 80% of the spread.

Also checked there: points on a diagonal line keep 100% of their spread in a single direction, and **our from-scratch `pca_fit` matches scikit-learn's `PCA`** on the real article vectors (same variance shares, same directions up to sign, same projections).

### 5.3 What PCA reveals about *our* vectors (`.venv/bin/python src/clustering/dimensionality.py`)

| | Articles (75 points) | Chunks (3,000 sampled) |
|---|---|---|
| Share of variance in PC1 / PC2 | 14.7% / 12.6% | 5.6% / 5.0% |
| Kept by the first **2** components (a 2-D map) | **27.3%** | **10.6%** |
| Kept by the first 10 | 64.2% | 28.9% |
| Components needed to keep 50% / 80% / 90% | 6 / 20 / 32 | 34 / 135 / 212 |
| Most components that can exist | **74** (75 points − 1) | 384 |

Two lessons. **(a)** Our embeddings do not live in a few dimensions: meaning is spread over many directions, so every 2-D map throws away most of the structure (73% for articles, 89% for chunks) — one more reason to read maps as hints, never as proof. **(b)** With 75 points you can never have more than 74 real components, whatever the vector size; "PCA to 100 dimensions" would be meaningless here.

### 5.4 Does reducing first help clustering? (an experiment)

k-means with K=13 on the 75 articles, after PCA to d dimensions, mean over 5 seeds, ARI against the draft themes:

| dims d | variance kept | mean ARI | min – max over seeds |
|---|---|---|---|
| 2 | 27.3% | 0.316 | 0.285 – 0.364 |
| 3 | 36.5% | 0.422 | 0.392 – 0.455 |
| 5 | 47.2% | 0.484 | 0.436 – 0.520 |
| 10 | 64.2% | 0.540 | 0.497 – 0.572 |
| **20** | 80.8% | **0.584** | 0.440 – 0.654 |
| 50 | 97.1% | 0.555 | 0.490 – 0.688 |
| all 384 | 100% | 0.506 | 0.437 – 0.592 |

Reading it: **too aggressive hurts** (d = 2–3 throws away too much), and **moderate reduction (10–20) looks mildly better than using everything** (0.54–0.58 vs 0.506). But only five seeds on 75 points, with ranges that overlap (e.g. d=20 spans 0.44–0.65), make this *suggestive, not proven*. A plausible reason is that the discarded low-variance directions are mostly noise — an untested hypothesis. Do not compare the silhouette column between rows: it shifts with dimensionality for reasons unrelated to cluster quality.

### 5.5 Limits of PCA

- **Linear:** it finds straight directions only; curved structure (a "Swiss roll") is missed. t-SNE and UMAP handle curves but are less faithful and harder to interpret.
- **Variance ≠ usefulness** (section 5.1): a direction can carry a lot of spread yet say nothing about topic (style, length).
- **Components are blends:** each one mixes all 384 embedding dimensions, so you cannot read "PC3 = finance".
- **Scale-sensitive:** if features have different units (dollars vs years) you must standardise first. Our 384 dimensions are comparable, so we do not.

### 5.6 t-SNE — for pictures only

**t-SNE** (*t-distributed Stochastic Neighbour Embedding*, also unsupervised) places points in 2-D so each point's *nearest neighbours* stay near it. It produces crisp islands, but: **distances between islands and island sizes mean nothing**; the layout changes with the seed and the `perplexity` setting (roughly, how many neighbours each point cares about); and it can invent apparent clusters. Use maps to spot oddities and form hypotheses, never to conclude "these topics are related". **UMAP** is a popular newer alternative with the same caveats.

### 5.7 Where each lives in the code

| Need | Function | File |
|---|---|---|
| Learn PCA from scratch (read this one) | `pca_fit`, `pca_transform`, `components_for_variance` | `dimensionality.py` |
| PCA inside the pipeline (GMM, HDBSCAN) | `reduce_with_pca` (scikit-learn) | `clustering_algorithms.py` |
| 2-D pictures | `project_2d` (`tsne` or `pca`) | `visualize.py` |
| The experiments above | `python src/clustering/dimensionality.py` | `dimensionality.py` |

## 6. Choosing K (how many clusters?)

There is no universally correct K; here are the tools, and what they told us (`--sweep`, section 9):

| Tool | How to read it |
|---|---|
| **Elbow plot** (k-means inertia vs K) | Inertia *always* falls as K grows; look for the bend where gains become small. Ours is a smooth curve with **no clear elbow** |
| **Silhouette vs K** | Look for a peak. Ours wanders between 0.22 and 0.36 and **the best K differs by algorithm** (6, 11, 11, 15) — a weak signal |
| **BIC** (GMM) | Lowest = best trade-off. Recorded, not yet swept |
| **Match to something you know** | ARI vs the draft themes peaks near K=12–13 — **but this is circular**: the themes number 13 because I chose 13 |
| **What you'll use it for** | A routing feature may want ~10–15 topics; a "diversify results" feature may want only 4–6 coarse groups |

The honest conclusion for this corpus: **the data does not shout a K.** 75 articles in overlapping topics have a fuzzy, hierarchical structure (e.g. "monetary policy" sits inside "economy"), so several K values are defensible. Decide K from the *purpose*, then check the clusters read sensibly (`--show`).

## 7. Judging a clustering (metrics from zero)

A clustering has no built-in right answer, so we use three families of checks (code: `clustering_metrics.py`).

### 7.1 Internal metrics — geometry only, no labels

**Silhouette** (the one to learn). For one point: `a` = its average distance to the others in *its own* cluster; `b` = its average distance to the points of the *nearest other* cluster; `silhouette = (b − a) / max(a, b)`. Reading it: near **+1** = clearly nearer its own cluster than any other; near **0** = on the border between two clusters; **negative** = probably in the wrong cluster. The reported score is the average over all points.

> Worked example (checked in `selftest.py`): points A=(0,0), B=(1,0) in one cluster; C=(10,0), D=(11,0) in another. For A: a = 1 (distance to B), b = (10+11)/2 = 10.5, so s = (10.5−1)/10.5 = 0.905. B and C give 0.895, D gives 0.905; the average is **0.8997**.

Rule of thumb: >0.5 strong structure, 0.25–0.5 reasonable, <0.25 weak. **But text embeddings of related topics rarely separate cleanly** — our best clusterings score 0.29–0.35 at article level and ~0.10 at chunk level, so use silhouette to *compare settings*, not to grade a result.

**Davies–Bouldin** (*lower* is better): for each cluster, find the other cluster it is most easily confused with (a ratio of the two clusters' sizes to the distance between their centers), then average those worst cases. **Calinski–Harabasz** (higher is better): spread *between* cluster centers divided by spread *within* clusters; it rises with K, so compare it only between runs with the same K. Neither says whether the clusters are *meaningful*.

### 7.2 External metrics — agreement with our draft themes

- **ARI** (*Adjusted Rand Index*). Look at every **pair** of points: are they together or apart? ARI measures how often the two groupings agree on pairs, **adjusted** by subtracting the agreement random groupings would reach. **1.0** = identical grouping (cluster *names* don't matter, only who is with whom); **0** = no better than chance; **negative** = worse than chance.
  > Worked example: truth {A,B | C,D}; found {A,B,C | D}. Pairs together in truth: AB, CD (2). In found: AB, AC, BC (3). In both: AB (1). Chance would give 2×3/6 = 1 pair in both. ARI = (1 − 1) / (2.5 − 1) = **0.0** — a harsh judge on tiny examples.
- **NMI** (*Normalized Mutual Information*, 0–1): how much knowing a point's cluster tells you about its theme. More forgiving than ARI when a theme is split into several clusters, so it reads higher.
- **Purity** (0–1): for each cluster take its most common theme, count those members, divide by all points. Easy to read but **gameable**: one cluster per point scores 1.0. Compare purity only between runs with similar cluster counts.

### 7.3 Stability

Re-run with different random seeds. If k-means finds different groups each time, the groups are partly luck. We report the ARI *between* seed runs and the spread of ARI vs the themes. Deterministic algorithms (agglomerative, HDBSCAN) are trivially stable.

### 7.4 How noise is scored
Internal metrics drop noise points (nothing to measure them against). External metrics treat noise as **one extra group**, which penalises throwing points away. Always read scores next to the `noise` column.

## 8. How to run it

Prerequisites: corpus + index (`src/ingestion/`, `src/indexing/`). From the project root:

```
.venv/bin/python src/clustering/run_clustering.py                          # compare all algorithms, 75 articles, K=13
.venv/bin/python src/clustering/run_clustering.py --k 8 --algorithms kmeans,hdbscan
.venv/bin/python src/clustering/run_clustering.py --algorithms kmeans --show kmeans   # print each cluster's words + members
.venv/bin/python src/clustering/run_clustering.py --plot                   # save 2-D maps to data/clustering/
.venv/bin/python src/clustering/run_clustering.py --sweep --plot           # how should I choose K? (tables + figure)
.venv/bin/python src/clustering/run_clustering.py --stability              # does the seed matter?
.venv/bin/python src/clustering/run_clustering.py --level chunk --plot     # cluster passages instead of articles
.venv/bin/python src/clustering/dimensionality.py                           # PCA from scratch + how many dimensions our vectors use
.venv/bin/python src/clustering/selftest.py                                # hand-computed checks
```

| Flag | Default | Meaning |
|---|---|---|
| `--level` | `article` | what one point is: `article` (75) or `chunk` (3,000 sampled) |
| `--strategy` | `fixed` | which chunk index supplies the vectors |
| `--algorithms` | all five | comma-separated: `kmeans_scratch,kmeans,agglomerative,gmm,hdbscan` |
| `--k` | number of themes in `themes.json` (13 now) | clusters for algorithms that need K. The default *tells* the algorithm the answer; use `--sweep` to see what happens otherwise |
| `--min-cluster-size` | 3 (article) / 15 (chunk) | HDBSCAN's main knob |
| `--sample` | `3000` | chunk level: how many chunks to sample |
| `--seed` | `0` | random seed |
| `--show NAME` | off | print each cluster of that algorithm: size, distinctive words, dominant theme, members |
| `--plot` | off | save 2-D maps (or the sweep figure with `--sweep`) |
| `--projection` | `tsne` | `tsne` or `pca` for the maps |
| `--sweep`, `--k-min`, `--k-max` | off, 2, 20 | try many K (and HDBSCAN `min_cluster_size` values) |
| `--stability` | off | 10 seeds per randomized algorithm |

**Table columns:** `clusters` found · `noise` share · `silh.` silhouette · `DB` Davies–Bouldin · `CH` Calinski–Harabasz · `ARI` / `NMI` / `purity` vs draft themes · `sec` runtime.

**Cluster names** (`--show`, legends) come from `cluster_labels.py`: glue each cluster's texts into one document and run TF-IDF *across clusters*, so a word scores high only if it is frequent here and rare elsewhere ("distinctive", not merely common). Cheap, deterministic, no API key; an LLM could write nicer names but needs credentials.

## 9. Results on our corpus

All numbers below were produced by the commands in section 8 (`fixed` strategy, K=13 unless stated). Differences between algorithms are small and the data is small — read section 10 before drawing conclusions.

### 9.1 Article level (75 points), one run, seed 0

| Algorithm | Clusters | Noise | Silhouette | Davies–Bouldin ↓ | ARI | NMI | Purity |
|---|---|---|---|---|---|---|---|
| kmeans_scratch | 13 | 0% | 0.262 | 1.65 | 0.452 | 0.757 | 0.707 |
| kmeans | 13 | 0% | 0.294 | 1.54 | 0.592 | 0.814 | 0.787 |
| agglomerative (ward) | 13 | 0% | **0.345** | **1.43** | 0.546 | **0.834** | 0.760 |
| gmm | 13 | 0% | 0.290 | 1.60 | 0.579 | 0.811 | 0.787 |
| hdbscan (min size 3) | 7 | **20%** | 0.354* | 1.40* | 0.362 | 0.680 | 0.547 |

\* HDBSCAN's silhouette and Davies–Bouldin look best only because 20% of the points (the hard ones) were removed as noise before scoring.

### 9.2 …but one run is not the truth: stability over 10 seeds

| Algorithm | Agreement between runs (mean ARI) | Worst pair | ARI vs themes: mean | min | max | seed 0 |
|---|---|---|---|---|---|---|
| kmeans_scratch | 0.573 | 0.451 | 0.493 | 0.450 | 0.537 | 0.452 |
| kmeans | 0.638 | 0.444 | 0.494 | 0.393 | 0.592 | **0.592** |
| gmm | 0.656 | 0.514 | 0.534 | 0.445 | 0.611 | 0.579 |
| agglomerative | deterministic | – | 0.546 | – | – | 0.546 |
| hdbscan | deterministic | – | 0.362 | – | – | 0.362 |

The k-means row in 9.1 (ARI 0.592) is the **best of its ten seeds**; its average is 0.494. So the table above flatters k-means: by the seed-averaged ARI the ranking is agglomerative (0.546) > gmm (0.534) > kmeans ≈ scratch (~0.49) > hdbscan (0.362). And two k-means runs that differ only in the seed agree with each other only moderately (ARI 0.64, worst pair 0.44): **a lot of the structure is soft.**

### 9.3 Choosing K (`--sweep`, K = 2…20; figure: `data/clustering/article_k_sweep.png`)

- **Inertia** falls smoothly from 14.9 (K=2) to 5.6 (K=20): no elbow.
- **Silhouette** is noisy (0.22–0.36). Best K by silhouette: kmeans_scratch 6, kmeans 11, gmm 11, agglomerative 15 — no agreement.
- **ARI vs themes** peaks around K = 12–13 for kmeans (0.592 at 13) and gmm (0.630 at 12), and reaches 0.60 for agglomerative only at K=19–20; circular, as noted in section 6. These are single-seed values.
- With only **K=6**: kmeans ARI 0.49, agglomerative 0.45, gmm 0.43 — coarser groups still recover much of the structure.

**HDBSCAN sweep** (it picks the number itself; `min_cluster_size` is the knob):

| min_cluster_size | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 15 |
|---|---|---|---|---|---|---|---|---|
| clusters found | 17 | 7 | 4 | 4 | 3 | 2 | 2 | 0 |
| noise | 7% | 20% | 25% | 25% | 37% | 36% | 49% | 100% |
| ARI | 0.441 | 0.362 | 0.322 | 0.314 | 0.231 | 0.149 | 0.106 | 0.000 |

With so few points, HDBSCAN trades cluster count against noise steeply; it was never competitive with the K-given algorithms here.

### 9.4 What the clusters actually contain (`--show kmeans`, K=13, seed 0)

Mostly the clusters read like topics, with distinctive words that confirm it:

| Cluster | Distinctive words | Members |
|---|---|---|
| AI/ML (9 articles, 89% one theme) | neural, encoder, decoder, embedding, transformer | artificial_intelligence, deep_learning, large_language_model, … |
| Climate/energy (8, 100%) | evs, fission, reactors, solar, ipcc | climate_change, nuclear_power, paris_agreement, … |
| Geopolitics (6, 100%) | zelenskyy, donbas, gaza, kyiv, nato | nato, putin, israel_hamas_war, … |
| U.S. law (5, 100%) | roe, justices, blackmun, abortion | roe_v_wade, supreme_court, constitution, … |
| Crypto (2, 100%) | bitcoin, blockchain, miners | bitcoin, cryptocurrency |

**The instructive "mistakes"** — where the algorithm and my draft themes disagree (every one is a place to ask whether the *theme file* or the *algorithm* is wrong):

- **`jerome_powell` clusters with `donald_trump` and `joe_biden`.** Not a bug: the Powell article names Trump 49 times and Biden 7 (I counted the mentions; I did not read why — presumably the presidents' roles in nominating and criticising him), and by embedding the article's nearest neighbours are `federal_reserve` (0.906), `federal_open_market_committee` (0.898) and `donald_trump` (0.893) — almost a tie. The article straddles two themes and a hard clustering must pick one. (A soft method such as GMM could report "55% / 40%".)
- **A catch-all cluster** (13 articles: `china`, `mental_health`, `great_depression`, `consumer_price_index`, `dow_jones_industrial_average`, …; distinctive words `unemployed, mortgages, recessions, stagflation`). K-means must put every point somewhere, so leftovers with no strong theme get gathered together. `mental_health`'s nearest articles are `social_media`, `covid_19_pandemic` and `unemployment` (~0.82), i.e. it genuinely has no close sibling in this corpus — HDBSCAN labelling such articles *noise* is the more honest answer.
- **`nasa` and `james_webb_space_telescope` cluster with `openai`, `nvidia`, `chatgpt`** (distinctive words nasa, telescope, openai, webb). The two space articles only have each other as strong neighbours (similarity 0.926; the next, `openai`, is 0.824), and *why* they attach to the tech companies I have not established — a plausible but **untested** guess is shared "large organisation / funding / technology" vocabulary.
- **Small topics get absorbed:** two of the three `search_and_retrieval` articles (`google_search`, `search_engine`) land with `netflix` and `wordle` in one 4-article cluster (words: netflix, wordle, dvd, query) — consumer web products rather than a "search" topic — while the third (`information_retrieval`) joins the AI cluster. A 3-article theme is hard for any algorithm to isolate.

### 9.5 Chunk level (3,000 sampled passages, K=13, `fixed` index)

| Algorithm | Clusters | Noise | Silhouette | Davies–Bouldin ↓ | ARI | NMI | Purity |
|---|---|---|---|---|---|---|---|
| kmeans | 13 | 0% | 0.103 | 3.62 | 0.500 | 0.670 | 0.700 |
| agglomerative | 13 | 0% | 0.088 | 3.82 | **0.524** | **0.711** | **0.726** |
| gmm | 13 | 0% | 0.077 | 3.91 | 0.425 | 0.582 | 0.622 |
| hdbscan (min size 15) | 8 | **68%** | 0.200* | 2.55* | 0.033 | 0.301 | 0.327 |

- Silhouette is only ~0.1: passages inside one topic are diffuse, and passages of neighbouring topics overlap. The ARI is nonetheless comparable to article level, since each chunk inherits its article's theme.
- HDBSCAN at `min_cluster_size=15` labels **68% of passages noise** — a bad setting for this data, not a finding about HDBSCAN; it would need re-tuning (a *lower* value, or fewer PCA dimensions).
- **Chunk clusters are different in kind from article clusters.** They split topics by *sub-topic* and merge across articles: k-means separated climate into an *energy* cluster (solar, reactors, electricity — from `renewable_energy`, `nuclear_power`, `electric_vehicle`) and a *warming* cluster (greenhouse, emissions, ecosystems — from `global_warming`, `climate_change`, `paris_agreement`); one cluster is about **companies** (`nvidia`, `netflix`, `openai`, `bitcoin`: words nvidia, netflix, openai, dvd) rather than any subject; and the largest (435 passages) is "finance mechanics" (bond, mortgage, easing, monetary) pulling from `subprime_mortgage_crisis`, `inflation`, `federal_reserve`, `quantitative_easing`, `bond_finance`, … — so a single article's passages are spread across several clusters. This is exactly the structure article-level clustering cannot show.

### 9.6 Reading the pictures (`data/clustering/*.png`)

Each map shows the same 2-D positions twice: left coloured by the **clusters found**, right by the **draft themes**. Where an island has one colour on the right and one on the left, the algorithm agrees with the theme; where an island is multi-coloured on one side, it disagrees. Rules the plots follow (from the chart-design guide used for this project):

- **Colour is never the only carrier of identity.** The 8-colour palette was checked with the guide's validator: it passes for *adjacent* pairs (bars/lines) but **fails for scatter plots** (worst pair, all pairs: ΔE 3.6 for colour-blind viewers, 9.4 for normal vision). So each group is a **hue + a marker shape** (groups 9–13 reuse the hues as squares), carries a **number** drawn next to one of its points, and appears in a legend with its name and size. The printed table (`--show`) is the full-precision alternative.
- The two panels have **separate legends**: the same colour left and right is a coincidence, not a match.
- Chunk maps (3,000 points) use small markers without rings — a dense cloud is read as texture, not point by point.
- t-SNE caveat from section 5 applies to every map.

## 10. How to read these results honestly

- **75 articles is tiny.** One article moving cluster changes ARI by several hundredths. Differences like 0.546 vs 0.534 are not findings.
- **One seed flatters k-means** (9.2). Prefer the seed-averaged figures.
- **The yardstick is a draft.** `themes.json` is mine, unreviewed, one label per article. Several "errors" above are really *the themes being debatable* (Powell, NASA, search). ARI/NMI/purity measure agreement with my idea of the topics, not truth.
- **Telling K=13 is a hint.** The default `--k 13` equals the number of draft themes, so it favours k-means/agglomerative/GMM relative to HDBSCAN, which is not told. The K sweep is the fair comparison.
- **Silhouette is weak evidence on embeddings** (best ~0.35): topics overlap. Compare, don't grade.
- **Internal metrics can mislead about HDBSCAN** (9.1 footnote): remove the hard points as noise and the rest look cleaner.
- **Averaging chunk vectors into an article vector** is a modelling choice (a long article's mean is dominated by its most common sub-topic).
- **We have not tried `fixed_overlap`/`semantic` vectors, other `linkage` options, other PCA sizes, or spherical k-means** — each is a cheap experiment via the flags and a good exercise.

## 11. Where this goes next

Not built yet. This is the list of search features that clustering enables; the order is a suggestion, and each row says what you would learn by building it.

| # | Feature | What it does | What it teaches |
|---|---|---|---|
| 1 | **Diversify / group results** | A query for "Fed" returns ten Fed passages; instead take the best from each of several clusters (or re-rank with MMR, *Maximal Marginal Relevance*: reward relevance, penalise similarity to results already chosen). | Relevance vs diversity trade-off; exploratory queries were the weakest category in `evals/README.md`, and diversity is the standard remedy |
| 2 | **Route a query to its nearest cluster** | Embed the query, find the closest cluster centre, boost or restrict retrieval to it. | Query understanding without an LLM; cheaper than the classifier in `src/classification/` |
| 3 | **Soft assignments** | For articles that straddle topics (Powell), use GMM probabilities or distances to several centres instead of one label. | Hard vs soft clustering in practice |
| 4 | **Personalization** | Represent a reader as a weighted mix of clusters (what they read → cluster weights) and re-rank results by cluster affinity. | User profiles; the cold-start problem; evaluating with simulated users |

### How each feature will be documented (so you can study it by reverse-engineering)

Every one of these will get, in its own README, the same seven parts, ordered from *what you can observe* down to *how it works*:

1. **One command to run** and **real output** (before/after, e.g. a query's results with and without diversification).
2. **A call trace**: the path from the command line down to the core function, by function name (the style of section 12 below).
3. **The core function explained**: formula, edge cases, and a worked example with numbers small enough to check by hand.
4. **Parameters**: what each one does and what you will see if you change it.
5. **Experiments to try**: concrete changes ("set `lambda` to 0 and 1 and compare") with the result I observed.
6. **A self-test** with hand-computed expected values, plus how it is measured in `evals/` ("did diversifying help exploratory queries without hurting the others?").
7. **Honest caveats**: sample sizes, silent fallbacks, what was *not* tested.

This is the same shape as the fusion README (`src/fusion/README.md`) and this one: start from a result you can reproduce, then peel it back to the code.

## 12. Code tour: reverse-engineering what `run_clustering.py` does

Follow one command all the way down. Names below are functions, so they stay correct when line numbers move.

```
.venv/bin/python src/clustering/run_clustering.py --algorithms kmeans --show kmeans --plot
```

| Step | What happens | Where |
|---|---|---|
| 1 | Parse flags (`argparse`). If `--k` is absent it becomes the number of themes in `themes.json` | `run_clustering.py: main` |
| 2 | Load the draft themes, `{article_id: theme}` | `data.py: load_themes` |
| 3 | Load one vector per article: read `data/fixed/embeddings.npy` + `metadata.json` (cached), average each article's chunk vectors, rescale to length 1 | `data.py: load_article_vectors` → `load_chunk_vectors` → `search/vector_search.py: load_index` |
| 4 | Load article texts (for naming clusters later) | `data.py: load_article_texts` |
| 5 | Build the algorithm *by name*, passing only the settings its constructor accepts | `run_clustering.py: build_algorithm` → `clustering_algorithms.py: get_clustering_algorithm` (the registry dict `CLUSTERING_ALGORITHMS`) |
| 6 | **Cluster**: `fit_predict(vectors)` returns one integer per article. For `kmeans_scratch` this is where Lloyd's loop lives: `kmeans_plus_plus_init` picks starting centres, then `_run_once` alternates assign (`squared_distances` + `argmin`) and update (mean of members) until the centres stop moving | `clustering_algorithms.py: KMeansSklearn.fit_predict` / `KMeansScratch._run_once` |
| 7 | **Score**: internal metrics (silhouette, Davies–Bouldin, Calinski–Harabasz) and external ones (ARI, NMI, purity vs the themes) | `run_clustering.py: evaluate` → `clustering_metrics.py: internal_metrics`, `external_metrics` |
| 8 | Print the comparison table | `run_clustering.py: print_table` |
| 9 | `--show`: name each cluster by its most distinctive words (TF-IDF across clusters), list members and the dominant theme | `run_clustering.py: show_clusters` → `cluster_labels.py: describe_clusters`, `top_terms_per_cluster` |
| 10 | `--plot`: squash 384 → 2 dimensions with t-SNE, then draw clusters-found next to themes | `visualize.py: project_2d` → `plot_cluster_map` → `_draw_groups` |

**Ways to explore it yourself** (each takes a minute; pick one and predict the result before running):

- **Pause inside the algorithm.** Put `breakpoint()` on the first line of `KMeansScratch._run_once` and run with `--algorithms kmeans_scratch`. Python's built-in `breakpoint()` opens the debugger, like `Debugger.Break()` in C#; type `p centers.shape`, `n` to step, `c` to continue. VS Code's debugger works too.
- **Watch k-means converge.** Add `print(round(float(moved), 6))` after the line computing `moved` in `_run_once`: the centres' movement should shrink toward zero in 2–6 rounds on our data.
- **Break the starting points.** In `KMeansScratch.fit_predict` set `n_init=1` (via `--algorithms kmeans_scratch` and editing the default) and run `--stability`: results should become *less* repeatable.
- **Change the data, not the code.** Run `--strategy semantic` or `--level chunk` and compare the tables.
- **Prove the maths.** `selftest.py` recomputes silhouette, ARI, purity and PCA by hand; read a test, change an expected number, watch it fail.

## 13. Files

| File | Role |
|---|---|
| `clustering_algorithms.py` | the five algorithms (`ClusteringAlgorithm` base class + name registry), incl. from-scratch k-means |
| `clustering_metrics.py` | silhouette, Davies–Bouldin, Calinski–Harabasz, ARI, NMI, purity, stability |
| `cluster_labels.py` | names clusters from distinctive words (TF-IDF across clusters) |
| `dimensionality.py` | PCA from scratch (`pca_fit`), plus the "how many dimensions do we use / does reducing help" experiments |
| `visualize.py` | 2-D projection (PCA/t-SNE), cluster maps, K-sweep figure |
| `data.py` | loads vectors, texts, themes |
| `run_clustering.py` | the command-line tool |
| `selftest.py` | hand-computed checks (`.venv/bin/python src/clustering/selftest.py`) |
| `themes.json` | draft ground-truth themes (unreviewed) |

## 14. Further study

- **k-means:** Lloyd (1982); Arthur & Vassilvitskii (2007), *k-means++: the advantages of careful seeding*. scikit-learn's *Clustering* user guide compares every method used here on toy datasets.
- **HDBSCAN:** Campello, Moulavi & Sander (2013); the `hdbscan` library's "How HDBSCAN works" page is an excellent plain-language walk-through.
- **GMM / EM:** Bishop, *Pattern Recognition and Machine Learning*, ch. 9. **BIC** for choosing K.
- **Silhouette:** Rousseeuw (1987). **ARI:** Hubert & Arabie (1985). **NMI** and clustering evaluation overview: Vinh, Epps & Bailey (2010).
- **t-SNE:** van der Maaten & Hinton (2008), and Wattenberg et al., *How to Use t-SNE Effectively* (distill.pub, 2016) — essential reading on how these pictures mislead. **UMAP** (McInnes et al., 2018) is the popular alternative.
- **Topic modelling on embeddings:** *BERTopic* (Grootendorst, 2022) — the pipeline "embed → reduce (UMAP) → cluster (HDBSCAN) → name (c-TF-IDF)" is exactly this folder's recipe, productised.
- **Curse of dimensionality:** Beyer et al. (1999), *When is "nearest neighbor" meaningful?*
- **Clustering for search:** cluster-based retrieval (Croft, 1980s onwards); result diversification (Carbonell & Goldstein, 1998, *MMR — Maximal Marginal Relevance*), the standard technique for item 1 in section 11.
