"""
Draws clusterings as pictures. Two figures:

  plot_cluster_map — the data squashed to 2-D, shown twice side by side: once
      coloured by the clusters the algorithm FOUND, once by the draft THEMES.
      Same positions in both panels, so you can see at a glance where the
      algorithm agrees with the themes and where it doesn't.
  plot_k_sweep     — quality scores as K (number of clusters) changes.

READ THIS BEFORE TRUSTING A 2-D MAP: our points live in 384 dimensions. Any
2-D picture is a lossy shadow of that — it must throw away 382 dimensions.
Two points that look close on the map may be far apart in the real space and
vice versa. Use the map to form hypotheses and to spot oddities; use the
numbers (clustering_metrics.py) to decide anything.

How we squash 384 dimensions to 2 (project_2d):
  PCA   — keeps the 2 directions of greatest spread. Fast, deterministic,
          faithful to LARGE-scale layout (which groups are far apart), but
          tends to pile up clusters on top of each other.
  t-SNE — "t-distributed Stochastic Neighbour Embedding". Tries to keep each
          point's NEAREST NEIGHBOURS together in 2-D. Makes visually crisp
          islands, BUT: distances BETWEEN islands and island sizes are not
          meaningful, and the result changes with the seed and the
          `perplexity` setting. Never read "these two islands are close, so
          the topics are related" off a t-SNE plot.

Colour and chart-design rules used (from the 'dataviz' chart-design guide,
with its palette checked by that guide's validator script): the 8-hue
palette is only guaranteed distinguishable for adjacent bars/lines, NOT for
scatter plots, where any two groups can neighbour each other. So here
identity never rests on colour alone: each group is a hue + a marker SHAPE
(groups 9-16 reuse the hues with squares, 17+ triangles), each cluster
carries a number drawn at its centre, and a legend lists every group with
its name and size. Text uses text colours (never series colours); markers
have a white ring so overlapping points stay readable.
"""

import matplotlib

matplotlib.use("Agg")  # "Agg" renders straight to image files: no window/display needed (works over SSH, in scripts)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402

# --- Design tokens (light surface). Series colours are the validated 8-hue categorical palette, in fixed order. ---
SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#efefef"
NOISE_COLOR = "#9c9c9c"  # a neutral gray: "no group", deliberately not one of the series hues
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SHAPES = ["o", "s", "^", "D", "v", "P", "X", "*"]  # circle, square, triangle, diamond, ...


# Fixed colour per ALGORITHM (not per position in the list being plotted): "colour follows the entity".
# If you plot only two algorithms, each keeps the colour it has in a plot of all five.
ALGORITHM_ORDER = ["kmeans_scratch", "kmeans", "agglomerative", "gmm", "hdbscan"]


def style_for(group_index: int) -> tuple[str, str]:
    """
    (colour, marker shape) for the n-th group. Colours are assigned in the
    palette's fixed order; once the 8 hues are used up the SHAPE changes
    (composite encoding) instead of inventing a ninth colour.
    """
    return SERIES[group_index % len(SERIES)], SHAPES[(group_index // len(SERIES)) % len(SHAPES)]


def project_2d(vectors: np.ndarray, method: str = "tsne", seed: int = 0) -> np.ndarray:
    """
    Squash `vectors` (n, 384) to 2-D coordinates (n, 2) for plotting. See the
    module docstring for what PCA and t-SNE each preserve.

    t-SNE settings: perplexity ~ "how many neighbours each point cares
    about"; it must be smaller than the number of points, so we use at most
    30 and at most a third of the points (the guideline in the t-SNE
    literature). init="pca" starts from the PCA layout, which makes the
    result far more reproducible than a random start. metric="cosine"
    matches how we compare embeddings everywhere else.
    """
    if method == "pca":
        return PCA(n_components=2, random_state=seed).fit_transform(vectors)
    if method == "tsne":
        perplexity = min(30.0, (len(vectors) - 1) / 3)
        return TSNE(n_components=2, perplexity=perplexity, init="pca", metric="cosine", random_state=seed).fit_transform(vectors)
    raise ValueError(f"unknown projection {method!r}; use 'tsne' or 'pca'")


def _draw_groups(ax, coords, group_of_point, group_names, point_size, ring):
    """
    Scatter every group on `ax` with its own hue+shape, write each group's
    number at the centre of its points, and return legend handles.

    group_of_point: one group key per point (cluster id or theme name).
    group_names: {group key: legend text}; the dict's ORDER fixes each
        group's colour/shape slot, so the same group always looks the same.
    """
    group_of_point = np.asarray(group_of_point)
    handles = []
    slot = 0  # next free (colour, shape) slot; noise doesn't use one
    for number, (key, legend_text) in enumerate(group_names.items()):
        mask = group_of_point == key
        is_noise = key == -1
        color, marker = (NOISE_COLOR, "x") if is_noise else style_for(slot)
        if not is_noise:
            slot += 1
        if is_noise:
            # "x" is an UNFILLED marker (just two strokes): it has no edge/ring, only a line width.
            ax.scatter(coords[mask, 0], coords[mask, 1], s=point_size, c=color, marker=marker, linewidths=1.6, zorder=3)
        else:
            ax.scatter(
                coords[mask, 0],
                coords[mask, 1],
                s=point_size,
                c=color,
                marker=marker,
                edgecolors=SURFACE if ring else "none",  # the white "ring" around each marker
                linewidths=1.2 if ring else 0,
                zorder=3,
            )
        if not is_noise:
            # The group's number goes NEXT TO a real member point: the member nearest the
            # group's median position. (Writing it at the median itself would put it in empty
            # space whenever a group is split across several islands of the map, which
            # misleads.) The offset nudges the text off the marker; the white halo keeps it legible.
            members = coords[mask]
            median = np.median(members, axis=0)
            anchor = members[((members - median) ** 2).sum(axis=1).argmin()]
            ax.annotate(str(number), anchor, xytext=(7, 7), textcoords="offset points", fontsize=9, fontweight="bold",
                        color=TEXT, ha="left", va="bottom", zorder=5, path_effects=[_halo()])
        handles.append(
            Line2D([0], [0], marker=marker, linestyle="", markersize=7, markerfacecolor=color,
                   markeredgecolor=SURFACE if not is_noise else color, color=color, label=(f"{number}  {legend_text}" if not is_noise else f"–  {legend_text}"))
        )
    return handles


def _halo():
    """A white outline for text (matplotlib "path effect"), so labels stay legible over dots."""
    import matplotlib.patheffects as pe

    return pe.withStroke(linewidth=3, foreground=SURFACE)


def _style_map_axes(ax, title):
    """Quiet axes: t-SNE/PCA coordinates have no units, so hide ticks; keep a light frame."""
    ax.set_title(title, fontsize=12, color=TEXT, loc="left", pad=10)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.set_facecolor(SURFACE)


def plot_cluster_map(coords, found_labels, true_themes, found_names, out_path, title, subtitle, point_size=70, ring=True):
    """
    Save the two-panel map: clusters found (left) vs draft themes (right).

    coords:        (n, 2) positions from project_2d().
    found_labels:  cluster id per point (-1 = noise).
    true_themes:   theme name per point.
    found_names:   {cluster id: legend text}, e.g. {3: "inflation, prices, cpi  (n=6)"}.
    point_size:    marker area in points^2. 70 (~11 px across) for 75 articles;
                   pass something small for thousands of chunk points, where
                   the design guide's 8px minimum and white rings can't
                   apply to a dense cloud (chunk maps are a texture, not a
                   per-point read).
    """
    theme_counts = {t: int((np.asarray(true_themes) == t).sum()) for t in sorted(set(true_themes))}
    theme_names = {t: f"{t}  (n={c})" for t, c in theme_counts.items()}

    fig, (ax_found, ax_true) = plt.subplots(1, 2, figsize=(18, 9.6), facecolor=SURFACE)
    handles_found = _draw_groups(ax_found, coords, found_labels, found_names, point_size, ring)
    handles_true = _draw_groups(ax_true, coords, true_themes, theme_names, point_size, ring)
    _style_map_axes(ax_found, "Clusters found by the algorithm")
    _style_map_axes(ax_true, "Draft themes (src/clustering/themes.json)")

    for ax, handles in ((ax_found, handles_found), (ax_true, handles_true)):
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=1, frameon=False,
                  fontsize=8.5, labelcolor=TEXT, handletextpad=0.6, labelspacing=0.45)

    fig.suptitle(title, fontsize=15, color=TEXT, x=0.015, ha="left", y=0.985)
    fig.text(0.015, 0.943, subtitle + "\nEach panel has its OWN legend: the same colour on the left and right does not mean the same group.", fontsize=10, color=TEXT_SECONDARY, ha="left", va="top", linespacing=1.5)
    fig.subplots_adjust(left=0.02, right=0.99, top=0.855, bottom=0.31, wspace=0.06)
    fig.savefig(out_path, dpi=110, facecolor=SURFACE)
    plt.close(fig)


def plot_k_sweep(results: dict, out_path, title, subtitle):
    """
    Save the K-sweep figure: three small panels sharing the K axis.

    results: {algorithm name: [{"k", "silhouette", "ari", "inertia"}, ...]}

    Panels (separate panels, never one chart with two y-axes, because the
    three measures live on different scales):
      1. Inertia ("elbow" plot, k-means only): total squared distance from
         points to their centers. ALWAYS falls as K grows (more centers =
         everyone closer to one), so you look for the "elbow" where the
         curve stops falling steeply, not for its minimum.
      2. Silhouette: higher is better; a PEAK suggests a natural K.
      3. ARI vs the draft themes: higher is better; shows which K best
         matches the human themes (only meaningful to the extent the draft
         themes are right!).
    """
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), facecolor=SURFACE)
    panels = [("inertia", "Inertia (k-means) — look for the elbow"), ("silhouette", "Silhouette — higher is better"), ("ari", "ARI vs draft themes — higher is better")]

    for ax, (metric, panel_title) in zip(axes, panels):
        for slot, (name, rows) in enumerate(results.items()):
            rows = [r for r in rows if r.get(metric) is not None and not np.isnan(r[metric])]
            if not rows:
                continue
            color = SERIES[(ALGORITHM_ORDER.index(name) if name in ALGORITHM_ORDER else slot) % len(SERIES)]
            xs, ys = [r["k"] for r in rows], [r[metric] for r in rows]
            ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5, label=name)
        ax.set_title(panel_title, fontsize=11, color=TEXT, loc="left", pad=8)
        ax.set_xlabel("K (number of clusters)", fontsize=9, color=TEXT_SECONDARY)
        ax.grid(True, color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))  # K is a whole number: no 2.5, 7.5 ticks
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
        ax.set_facecolor(SURFACE)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="best")

    fig.suptitle(title, fontsize=14, color=TEXT, x=0.012, ha="left", y=1.02)
    fig.text(0.012, 0.955, subtitle, fontsize=10, color=TEXT_SECONDARY, ha="left")
    fig.subplots_adjust(top=0.82, wspace=0.28, right=0.97, left=0.05, bottom=0.15)
    fig.savefig(out_path, dpi=110, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
