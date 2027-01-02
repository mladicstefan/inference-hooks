# %% [markdown]
# # Model diffing: base Qwen4 35B-A3B against Swift
# Reads the tables of `interp/score.py`, `interp/diff.py`, `interp/where.py`, `interp/weights.py` and
# `interp/split.py`. The commands are in the README.
# Both models answered the same problems. Every answer was then replayed through both models, and a
# third time through base with other numerics, which gives the noise floor (the control).
#
# Everything here is about the reasoning tokens unless it says otherwise. Intervals are 95% bootstrap
# intervals over problems, because the tokens of one problem depend on each other.

# %%
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.ticker import PercentFormatter

RUN = Path("../runs/bench")  # 3 bits. 8 bits: ../runs/q8/all
WEIGHTS = Path("../runs/base-swift/clean/weights.parquet")
CONTROL, SWIFT = "control: base vs base", "base vs Swift"
FOLDER = {CONTROL: "noise", SWIFT: "diff"}
FOLDER = {kind: f for kind, f in FOLDER.items() if (RUN / f).exists()}  # the control comes last
COLOR = {CONTROL: "#8a8a8a", SWIFT: "#257de0"}
NOTE = "lines: 95% interval of the value over all problems, not the range of single problems"
SETS = {"aime": ("AIME 2026", "o"), "lcb": ("LiveCodeBench", "s"), "gpqa": ("GPQA Diamond", "^")}
sys.path.append("../interp")
from penalty import WORDS as MARKERS
from where import ALTERNATIVES, CHECKS  # written into the test plan before the replays

HESITATIONS = ["but", "wait", "hmm", "actually"]  # fixed before the answers were generated

INK, SOFT, LINE = "#191919", "#666666", "#c2c2c2"
plt.rcParams.update(
    {
        "figure.dpi": 110,
        "figure.constrained_layout.use": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": LINE,
        "axes.labelcolor": SOFT,
        "axes.titlelocation": "left",
        "axes.titlecolor": INK,
        "xtick.color": SOFT,
        "ytick.color": SOFT,
        "grid.color": "#e7e7e7",
        "axes.axisbelow": True,
        "legend.frameon": False,
        "legend.labelcolor": SOFT,
    }
)


def tables(name):
    """This table of both comparisons, for the problems with both answers. A text is called
    SET.PROBLEM.AUTHOR. The control may cover fewer problems than Swift."""
    out = {}
    for kind, folder in FOLDER.items():
        problem = pl.col("text").str.replace(r"\.[^.]*$", "")
        texts = pl.read_parquet(RUN / folder / "texts.parquet").with_columns(problem=problem)
        texts = texts.filter(pl.len().over("problem") == 2)["text"]
        out[kind] = (
            pl.scan_parquet(RUN / folder / f"{name}.parquet")
            .filter(pl.col("text").is_in(texts.implode()))
            .with_columns(problem=problem, author=pl.col("text").str.extract(r"([^.]*)$"))
        )
    return out


def matrix(table, row, column, value):
    """[rows, columns] of the summed values, 0 where there is none, and the names of both."""
    t = table.group_by(row, column).agg(pl.col(value).sum())
    rows, columns = (t[c].unique().sort() for c in (row, column))
    out = np.zeros((len(rows), len(columns)))
    out[rows.search_sorted(t[row]), columns.search_sorted(t[column])] = t[value].fill_nan(0)
    return out, rows, columns


def interval(top, bottom=None, tries=2000):
    """sum(top) / sum(bottom) over the problems, which are the first axis, and its interval"""
    bottom = np.ones_like(top) if bottom is None else bottom
    draws = np.random.default_rng(0).integers(len(top), size=(tries, len(top)))
    with np.errstate(invalid="ignore", divide="ignore"):
        many = np.stack([top[d].sum(0) / bottom[d].sum(0) for d in draws])
        return top.sum(0) / bottom.sum(0), *np.nanquantile(many, [0.025, 0.975], axis=0)


def count(table):
    n = table.select(pl.col("problem").n_unique(), pl.col("text").n_unique()).lazy().collect()
    return "{} problems, {} texts".format(*n.row(0))


# %% [markdown]
# ## Reasoning length and hesitation words in each model's own answers
# A dot is one problem. A dot below the diagonal means that Swift has the lower value.


# %%
def pairs(answers):
    """One row per problem. The columns of Swift end in _swift."""
    return answers.filter(model="base").join(
        answers.filter(model="swift"), on=["set", "id"], suffix="_swift", validate="1:1"
    )


answers = pl.read_parquet(RUN / "answers.parquet").with_columns(
    rate=1000 * pl.col("hesitations") / pl.col("thinking_tokens").clip(1)
)
# At 3 bits, llama-server lost this answer after 43,858 tokens. The new one is shorter, so the length of
# the lost one counts, as a lower bound.
lost = (
    (pl.col("id") == "lcb-arc192_a")
    & (pl.col("model") == "base")
    & (pl.col("thinking_tokens") < 43_858)
)
answers = answers.with_columns(
    thinking_tokens=pl.when(lost).then(43_858).otherwise("thinking_tokens")
)
both = pairs(answers)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
for ax, column, title in (
    (axes[0], "thinking_tokens", "Reasoning tokens per answer"),
    (axes[1], "rate", "Hesitation words per 1,000 reasoning tokens"),
):
    for name, (label, marker) in SETS.items():
        t = both.filter(set=name)
        if t.is_empty():
            continue
        x, y = t[column].to_numpy(), t[f"{column}_swift"].to_numpy()
        ratio, low, high = interval(y.astype(float), x.astype(float))
        ax.scatter(
            x,
            y,
            s=38,
            marker=marker,
            color=COLOR[SWIFT] if marker == "o" else "white" if marker == "s" else INK,
            edgecolor=COLOR[SWIFT] if marker == "s" else "white",
            linewidth=1.3 if marker == "s" else 0.8,
            label=f"{label}, {len(t)} problems: lower in {(y < x).sum()}, higher in {(y > x).sum()}"
            f"{f', equal in {(y == x).sum()}' if (y == x).any() else ''}\n"
            f"mean {ratio - 1:+.0%}, 95% interval of the mean {low - 1:+.0%} to {high - 1:+.0%}",
            zorder=2,
            clip_on=False,
        )
    if column == "thinking_tokens":
        cut = both.filter((pl.col("stop") == "limit") | (pl.col("stop_swift") == "limit"))
        ax.scatter(
            cut[column],
            cut[f"{column}_swift"],
            s=130,
            marker="x",
            color="#f47230",
            linewidth=1.8,
            clip_on=False,
            zorder=3,
            label=f"truncated at 131,072 tokens in one or both, {len(cut)} problems",
        )
        ax.set(xscale="log", yscale="log")
    ends = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ends[0] = max(ends[0], 0)
    ax.plot(ends, ends, color=LINE, linewidth=1, zorder=1)
    ax.set(xlim=ends, ylim=ends, xlabel="base", ylabel="Swift", title=title, aspect="equal")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.13), fontsize=9, handletextpad=0.2)
plt.show()

# %% [markdown]
# ## Vocabulary shift on the same text
# Among the reasoning positions where one of the two models gives a token more than 1%: the share
# where the probability at least doubles minus the share where it at least halves. Upper and lower
# case and a leading space are merged. The four hesitation words were fixed before the test. The
# others are the largest net shifts that pass a sign-flip test over problems against the control, at a
# false discovery rate of 5% (Benjamini-Hochberg).

# %%
vocab = {
    kind: t.filter(part="thinking")
    .with_columns(
        word=pl.col("piece").str.replace("^Ġ", "").str.to_lowercase(),
        net=pl.col("up").cast(pl.Int64) - pl.col("down"),
    )
    .collect()
    for kind, t in tables("vocab").items()
}
every = pl.concat(vocab.values()).select("problem", "word").unique()
# every problem and word in both tables, so that the matrices have the same shape
every = every.select("problem").unique().join(every.select("word").unique(), how="cross")
every = every.with_columns(net=pl.lit(0, pl.Int64), seen=pl.lit(0, pl.Int64))
shift, seen = {}, {}
for kind, t in vocab.items():
    full = pl.concat([t.select("problem", "word", "net", pl.col("seen").cast(pl.Int64)), every])
    shift[kind], problems, words = matrix(full, "problem", "word", "net")
    seen[kind], _, _ = matrix(full, "problem", "word", "seen")

often = (seen[SWIFT] > 0).sum(0) >= max(5, len(problems) // 4)
covered = {kind: seen[kind].sum(1) > 0 for kind in FOLDER}  # problems
excess = (shift[SWIFT] - shift[CONTROL])[covered[CONTROL]][:, often]
signs = np.random.default_rng(0).choice([-1.0, 1.0], size=(10000, len(excess)))
p = (1 + (np.abs(signs @ excess) >= np.abs(excess.sum(0)) - 1e-9).sum(0)) / (1 + len(signs))
order = np.argsort(p)
passed = p[order] <= 0.05 * np.arange(1, len(p) + 1) / len(p)
kept = np.flatnonzero(often)[order[: passed.nonzero()[0].max() + 1 if passed.any() else 0]]
total = shift[SWIFT].sum(0)
fixed = [i for w in HESITATIONS if (i := words.index_of(w)) is not None]
others = sorted(set(kept) - set(fixed), key=lambda i: total[i])
rising, falling = (
    [i for i in others[::-1] if total[i] > 0][:14],
    [i for i in others if total[i] < 0],
)
groups = {"hesitation words": fixed, "largest rise": rising, "largest fall": falling[:14]}
print(f"{often.sum()} words tested, {len(kept)} differ from the control")

fig, axes = plt.subplots(
    1, 3, figsize=(11, 5.2), sharex=True, gridspec_kw={"width_ratios": [1, 1, 1]}
)
for ax, (title, chosen) in zip(axes, groups.items()):
    for kind in FOLDER if len(chosen) else ():
        rows = np.ix_(covered[kind], chosen)
        middle, low, high = interval(shift[kind][rows], seen[kind][rows])
        y = np.arange(len(chosen))
        ax.hlines(y, low, high, color=COLOR[kind], linewidth=2, alpha=0.5)
        label = f"{kind}\n{count(vocab[kind])}"
        ax.scatter(middle, y, s=42, color=COLOR[kind], edgecolor="white", label=label, zorder=3)
    names = [words[i].replace("ċ", "\\n").replace("ġ", " ") or "space" for i in map(int, chosen)]
    names = [f"{n}  ({seen[SWIFT][:, i].sum():,.0f})" for n, i in zip(names, chosen)]
    ax.axvline(0, color=LINE, linewidth=1)
    ax.set(yticks=range(len(chosen)), yticklabels=names, title=title, ylim=(13.6, -0.6))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="x")
axes[0].legend(loc="lower left", fontsize=8)
fig.supxlabel(
    "less likely in Swift  <  net share of positions  >  more likely in Swift\n" + NOTE,
    color=SOFT,
    fontsize=10,
)
plt.show()

# %% [markdown]
# ## Every word, over all reasoning positions
# The mean change of the log-probability over all reasoning positions, also where nobody would write
# the word, so it does not depend on the context. Black: the 50 overthinking markers of Lotfi et al.
# (arXiv:2606.00206), a list that does not come from this data. Orange: words that verify. The
# prediction from older texts was that words that open an alternative fall, and that these do not.

# %%
markers = {w.lower() for w in MARKERS}
is_check, is_marker = pl.col("word").is_in(CHECKS), pl.col("word").is_in(markers)
KINDS_OF_WORDS = {
    "overthinking markers": is_marker,
    "words that open an alternative": pl.col("word").is_in(ALTERNATIVES),
    "words that verify": is_check,
}
common = words.gather(np.flatnonzero(often))
change = {}
for kind, t in vocab.items():
    t = t.filter(pl.col("word").is_in(common.implode()))
    # forms of a word, such as "But" and " but", count by how often they are likely
    t = t.group_by("problem", "word").agg(
        (pl.col("logp") * pl.col("seen")).sum() / pl.col("seen").sum(), pl.col("seen").sum()
    )
    rest = pl.col("logp").filter(~is_marker & ~is_check).mean()
    gap = t.group_by("problem").agg(
        (pl.col("logp").filter(which).mean() - rest).alias(name)
        for name, which in KINDS_OF_WORDS.items()
    )
    for name in KINDS_OF_WORDS:
        middle, low, high = interval(gap[name].drop_nulls().to_numpy().astype(float))
        print(f"{kind}: {name} minus others {middle:+.3f} nats ({low:+.3f} to {high:+.3f})")
    change[kind] = t.group_by("word").agg(pl.col("logp").mean(), pl.col("seen").sum())

fig, axes = plt.subplots(
    1,
    len(change),
    figsize=(12, 5.4),
    sharey=True,
    squeeze=False,
    width_ratios=[2.4, 1][: len(change)],
)
axes = axes[0]
for ax, kind in zip(axes, sorted(change)):  # Swift first
    for label, which, color, size in (
        ("other words", ~is_marker & ~is_check, COLOR[kind], 14),
        ("overthinking markers", is_marker, INK, 30),
        ("words that verify", is_check, "#f47230", 30),
    ):
        x = change[kind].filter(which)
        ax.scatter(
            x["seen"],
            x["logp"],
            s=size,
            color=color,
            alpha=1 if size > 14 else 0.45,
            linewidth=0,
            label=f"{label} ({len(x)})",
        )
    ax.axhline(0, color=LINE, linewidth=1)
    ax.grid(axis="y")
    ax.set(xscale="log", xlabel="reasoning positions where the word is likely")
    ax.set_title(f"{kind}\n{count(vocab[kind])}", fontsize=11)
    ax.legend(loc="upper right", fontsize=8)
t = change[SWIFT]
BESIDE = {
    "might": ("right", -6, 0),
    "perhaps": ("left", 6, 4),
    "possibly": ("right", -6, 0),
    "could": ("right", -6, -3),
}
for word, y, x in t.filter(pl.col("word").is_in(ALTERNATIVES + CHECKS)).rows():
    side, *offset = BESIDE.get(word, ("left", 6, 0))
    style = {"ha": side, "va": "center", "fontsize": 9, "color": INK}
    axes[0].annotate(word, (x, y), offset, textcoords="offset points", **style)
axes[0].set(ylabel="mean change of the log-probability, nats", ylim=(None, 0.66))
plt.show()

# %% [markdown]
# ## Where the words fall: position in the reasoning, and uncertainty of base
# The probability of the 12 words that open an alternative and of the 4 words that verify, summed over
# the reasoning positions. Adaptive Entropy-Sparing (arXiv:2611.11901) penalizes high-entropy tokens
# late in long answers. If that left a trace, the 12 words fall more late and where base is uncertain.

# %%
where = {kind: t.collect() for kind, t in tables("where").items()}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, width_ratios=[1.7, 1])
for kind, t in where.items():
    for name, marker, label in (
        ("alternatives", "o", "12 words that open an alternative"),
        ("verify", "s", "4 words that verify"),
    ):
        for ax, column in zip(axes, ("fifth", "uncertain")):
            some = t.filter(words=name)
            old, _, groups = matrix(some, "problem", column, "base")
            new, _, _ = matrix(some, "problem", column, "new")
            middle, low, high = (v - 1 for v in interval(new, old))
            x = np.arange(len(groups)) + (0.06 if name == "verify" else -0.06)
            color = COLOR[kind] if name == "alternatives" or kind == CONTROL else "#f47230"
            ax.vlines(x, low, high, color=color, linewidth=2, alpha=0.5)
            ax.plot(
                x, middle, marker, color=color, markersize=7, label=f"{label}, {kind}, {count(t)}"
            )
for ax in axes:
    ax.axhline(0, color=LINE, linewidth=1)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y")
axes[0].set(
    xticks=range(5),
    xticklabels=["first", "2nd", "3rd", "4th", "last"],
    xlabel="fifth of the reasoning",
    ylabel="change of the summed probability",
    title="By position",
)
axes[1].set(
    xticks=range(2),
    xlim=(-0.6, 1.6),
    xticklabels=["other 90%", "10% with the\nhighest entropy"],
    xlabel="positions, by the entropy of base",
    title="By uncertainty",
)
axes[0].legend(
    loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=9, title=NOTE, title_fontsize=9
)
plt.show()

# %% [markdown]
# ## Where the reasoning differs: KL divergence and entropy by the entropy of base
# UkisAI trained Swift against high-entropy tokens. If that shows on the same text, the KL divergence
# and the loss of entropy have to be concentrated in the right-hand bins.

# %%
EDGES = [0.001, 0.01, 0.1, 0.3, 0.7, 1.2, 2]
labels = ["0", *map(str, EDGES)]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for kind, t in tables("tokens").items():
    t = t.filter(part="thinking").with_columns(
        bin=pl.sum_horizontal(pl.col("base_entropy") >= e for e in EDGES),
        entropy=pl.col("new_entropy") - pl.col("base_entropy"),
        one=pl.lit(1.0),
    )
    t = t.group_by("problem", "bin").agg(pl.col("kl", "entropy", "one").sum()).collect()
    number, _, bins = matrix(t, "problem", "bin", "one")
    for ax, column in zip(axes, ("kl", "entropy")):
        middle, low, high = interval(matrix(t, "problem", "bin", column)[0], number)
        ax.plot(bins, middle, "o-", color=COLOR[kind], linewidth=2, markersize=6, label=kind)
        ax.fill_between(bins, low, high, color=COLOR[kind], alpha=0.15, linewidth=0)
    if kind == SWIFT:
        share = number.sum(0) / number.sum()
for ax in axes:
    ticks = [f"{name}\n{x:.1%}" for name, x in zip(labels, share)]
    ax.set(
        xticks=range(len(labels)),
        xlabel="entropy of base from this value (nats), share of positions",
    )
    ax.set_xticklabels(ticks, fontsize=8)
    ax.grid(axis="y")
axes[0].set(yscale="log", ylabel="mean KL(new || base), nats", title="KL divergence")
axes[1].axhline(0, color=LINE, linewidth=1)
axes[1].set(ylabel="mean change, nats", title="Entropy, new minus base")
axes[0].legend(loc="upper left")
plt.show()

# %% [markdown]
# ## The end of the reasoning
# The probability of `</think>`, summed over all reasoning positions of the same text and divided by the
# sum in base. The last position is left out, because the author of the text stopped there.

# %%
stops = {}
for kind, t in tables("tokens").items():
    t = t.filter(part="thinking").filter(
        pl.int_range(pl.len()).over("text") < pl.len().over("text") - 1
    )
    stops[kind] = (
        t.group_by("problem", "author")
        .agg(new=pl.col("new_end_logp").exp().sum(), base=pl.col("base_end_logp").exp().sum())
        .with_columns(set=pl.col("problem").str.extract(r"^([^.]*)"))
        .sort("problem", "author")  # the same bootstrap draws every time
        .collect()
    )
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True, sharex=True)
for ax, author, name in zip(axes, ("base", "swift"), ("base", "Swift")):
    for shift, (kind, t) in zip((0.14, -0.14), stops.items()):
        t = t.filter(author=author)
        parts = [t, *(t.filter(set=s) for s in SETS)]
        x = [interval(p["new"].to_numpy(), p["base"].to_numpy()) for p in parts]
        middle, low, high = np.array(x).T - 1
        y = np.arange(len(parts)) + shift
        ax.hlines(y, low, high, color=COLOR[kind], linewidth=2)
        ax.scatter(middle, y, s=45, color=COLOR[kind], edgecolor="white", zorder=3, label=kind)
    ax.axvline(0, color=LINE, linewidth=1)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="x")
    ax.set(title=f"Reasoning written by {name}", xlabel="change of the summed probability")
n = [stops[SWIFT]["problem"].n_unique()]
n += [stops[SWIFT].filter(set=s)["problem"].n_unique() for s in SETS]
labels = ["all", *(label for label, _ in SETS.values())]
axes[0].set(yticks=range(len(n)), yticklabels=[f"{a}\n{b} problems" for a, b in zip(labels, n)])
axes[0].invert_yaxis()
handles, names = axes[0].get_legend_handles_labels()
fig.legend(
    handles, names, loc="outside lower center", ncols=2, title=NOTE, title_fontsize=9, fontsize=9
)
plt.show()

# %% [markdown]
# ## The shared direction of the change
# The size of the change per token is at the noise floor (next chart), but its direction is not random.
# This is the length of the mean difference of `resid_post` over all problems, relative to the norm of
# the activation. Changes without a common direction cancel out. Only products of different problems
# count, so that noise gives 0 on average. The reasoning of every text is cut into 20 equal parts.


# %%
def mean_length(vectors, weight):
    """The length of the mean of [problems, ..., sums], without the products of a problem with itself.
    `weight` says how often each problem counts: [draws, problems]"""
    total = np.tensordot(weight, vectors, 1)
    own = np.tensordot(weight**2, (vectors**2).sum(-1), 1)
    pairs = weight.sum(1) ** 2 - (weight**2).sum(1)
    with np.errstate(invalid="ignore"):
        square = ((total**2).sum(-1) - own) / pairs.reshape(-1, *[1] * (own.ndim - 1))
    return np.sqrt(square.clip(0))  # nan if a draw holds one problem only


directions = {}
for kind, t in tables("directions").items():
    t = t.sort("problem", "text", "layer", "step").collect()
    shape = t["text"].n_unique(), t["layer"].n_unique(), t["step"].n_unique(), -1
    x = t["mean"].to_numpy().astype(float).reshape(shape)
    names = t.group_by("text", maintain_order=True).agg(pl.col("problem").first())["problem"]
    directions[kind] = np.stack([x[(names == n).to_numpy()].mean(0) for n in names.unique().sort()])

fig = plt.figure(figsize=(12.5, 5.2))
ax = fig.add_subplot(1, 2, 1, projection="3d", computed_zorder=False)
for kind, x in directions.items():
    z = mean_length(x, np.ones((1, len(x))))[0]
    step, layer = np.meshgrid((np.arange(z.shape[1]) + 0.5) / z.shape[1], np.arange(len(z)))
    ax.plot_surface(
        step,
        layer,
        z,
        color=COLOR[kind],
        edgecolor="white",
        linewidth=0.3,
        alpha=1 if kind == CONTROL else 0.8,
        rstride=1,
        cstride=1,
    )
ax.view_init(24, -58)
ax.set_box_aspect(None, zoom=0.86)
ax.set(xlabel="position in the reasoning", zlim=0)
ax.set_ylabel("layer", labelpad=8)
ax.set_title("Length of the mean difference of resid_post")
ax.xaxis.set_major_formatter(PercentFormatter(1))
ax.zaxis.set_major_formatter(PercentFormatter(1))
for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
    axis.pane.set_facecolor("white")
    axis.pane.set_edgecolor("#e7e7e7")
handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[k]) for k in (SWIFT, CONTROL)]
ax.legend(handles, (SWIFT, CONTROL), loc="upper left")
ax = fig.add_subplot(1, 2, 2)
for kind, x in directions.items():
    x = x.mean(2)
    draws = np.random.default_rng(0).multinomial(len(x), np.full(len(x), 1 / len(x)), 2000)
    low, high = np.nanquantile(mean_length(x, draws.astype(float)), [0.025, 0.975], axis=0)
    ax.plot(mean_length(x, np.ones((1, len(x))))[0], color=COLOR[kind], linewidth=2, label=kind)
    ax.fill_between(range(len(low)), low, high, color=COLOR[kind], alpha=0.15, linewidth=0)
ax.set(xlabel="layer", ylim=0, title="Over the whole reasoning")
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.grid(axis="y")
plt.show()

# %% [markdown]
# ## Inside the model, by layer
# Means over the reasoning. Routers and experts are identical in both files, so the routing differs
# only through the residual stream. Gated DeltaNet values are missing at the full-attention layers.

# %%
summary = {kind: t.collect() for kind, t in tables("summary").items()}
# short texts fit into one forward pass with both settings, so their control is 0 and shows no noise
exact = summary[CONTROL].group_by("text").agg(pl.col("change").max()).filter(change=0)["text"]
summary = {kind: t.filter(~pl.col("text").is_in(exact.implode())) for kind, t in summary.items()}
print(f"left out: {len(exact)} texts. {count(summary[SWIFT])}")


def by_layer(table, block, column):
    """[problems, layers], the mean of the texts of a problem, and the layers"""
    t = table.filter(pl.col("block") == block).drop_nulls(column)
    t = t.group_by("problem", "layer").agg(pl.col(column).mean())
    values, _, layers = matrix(t, "problem", "layer", column)
    return values, layers


PANELS = [
    ("ffn", "change", "resid_post", "relative L2 distance", 1),
    ("ffn", "constant", "Explained by the mean of a text", "share of the squared difference", 1),
    ("ffn", "same_experts", "Top-8 experts", "Jaccard index", 1),
    ("attention", "memory_keep_change", "Gated DeltaNet decay", "mean absolute difference", None),
    ("attention", "memory_write_change", "Gated DeltaNet write", "mean absolute difference", None),
    ("attention", "write_change", "Attention output", "relative L2 distance", 1),
]
fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), sharex=True)
for ax, (block, column, title, label, percent) in zip(axes.flat, PANELS):
    for kind, t in summary.items():
        values, layers = by_layer(t, block, column)
        middle, low, high = interval(values)
        ax.plot(layers, middle, color=COLOR[kind], linewidth=2, label=kind)
        ax.fill_between(layers, low, high, color=COLOR[kind], alpha=0.15, linewidth=0)
    ax.set(title=title, ylabel=label)
    ax.grid(axis="y")
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    if column != "same_experts":
        ax.set_ylim(0)
for ax in axes[1]:
    ax.set(xlabel="layer")
axes[0, 0].legend(fontsize=8)
plt.show()

# %% [markdown]
# ## A linear probe for words that open an alternative
# One probe per layer, fitted on `resid_post` of base, predicts whether the next token of the text is one
# of the 12 words. The same probe then reads Swift on the same text. All values are from problems that
# the probe has not seen.

# %%
curve = pl.read_parquet(RUN / "diff/probe-auc.parquet")
scores = pl.read_parquet(RUN / "diff/probe.parquet").filter(pl.col("layer") >= 0)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
simple = curve.filter(layer=-1, model="base").row(0, named=True)
axes[0].axhspan(simple["low"], simple["high"], color=LINE, alpha=0.35, linewidth=0)
axes[0].axhline(
    simple["auc"], color=SOFT, linewidth=1.5, linestyle=":", label="token and position only"
)
for name, label, color, style in (
    ("base", "base", INK, "-"),
    ("new", "Swift", COLOR[SWIFT], (0, (4, 3))),
):
    t = curve.filter(pl.col("layer") >= 0, model=name).sort("layer")
    axes[0].plot(t["layer"], t["auc"], color=color, linewidth=2, linestyle=style, label=label)
    if name == "base":
        axes[0].fill_between(t["layer"], t["low"], t["high"], color=INK, alpha=0.1, linewidth=0)
for name, kind in (("control", CONTROL), ("new", SWIFT)):
    for before, style, label in (
        (True, "-", "before one of the words"),
        (False, "--", "elsewhere"),
    ):
        t = scores.filter(before_a_word=before).with_columns(move=pl.col(name) - pl.col("base"))
        move, _, layers = matrix(t, "problem", "layer", "move")
        number, _, _ = matrix(t, "problem", "layer", "positions")
        middle, low, high = interval(move, number)
        label = f"{kind}, {label}"
        axes[1].plot(layers, middle, color=COLOR[kind], linewidth=2, linestyle=style, label=label)
        axes[1].fill_between(layers, low, high, color=COLOR[kind], alpha=0.15, linewidth=0)
axes[0].set(xlabel="layer", ylabel="AUC", title="The probe finds the words equally well")
axes[1].set(
    xlabel="layer",
    ylabel="change of the score, log-odds",
    title="Its score falls in the last layers",
)
for ax in axes:
    ax.grid(axis="y")
    ax.legend(loc="lower left", fontsize=8.5)
axes[0].legend(loc="lower right", fontsize=8.5)
plt.show()

# %% [markdown]
# ## One fixed shift per token
# How much of the KL divergence disappears if a fixed vector is added to the logits of base. The vector
# is fitted on half of the problems and tested on the other half. The divergence above the control is
# what the fine-tuning adds to the numerics.

# %%
t = pl.read_parquet(RUN / "diff/shift.parquet")
kl, floor, number = (t[c].to_numpy() for c in ("kl", "control", "positions"))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), width_ratios=(1, 1.1))
bars = {
    "no shift": ("kl", COLOR[SWIFT]),
    "12 words\nand </think>": ("kl_few", COLOR[SWIFT]),
    "all tokens": ("kl_all", COLOR[SWIFT]),
    CONTROL.replace(": ", ":\n"): ("control", COLOR[CONTROL]),
}
for i, (column, color) in enumerate(bars.values()):
    middle, low, high = interval(t[column].to_numpy(), number)
    axes[0].bar(i, middle, 0.6, color=color)
    axes[0].errorbar(i, middle, [[middle - low], [high - middle]], color=INK, linewidth=1.2)
    note = f"{middle:.4f}"
    if column in ("kl_few", "kl_all"):
        note += f"\n-{interval(kl - t[column].to_numpy(), kl - floor)[0]:.0%} of the part\nabove the control"
    axes[0].annotate(note, (i, high), (0, 4), textcoords="offset points", ha="center", fontsize=8.5)
axes[0].set_xticks(range(len(bars)), bars)
axes[0].set(
    ylabel="KL divergence, nats per token", title="A fixed shift removes a third of the change"
)
axes[0].set_ylim(0, 0.0098)
axes[0].grid(axis="y")

shifts = pl.read_parquet(RUN / "diff/shift-tokens.parquet")
x, y = (shifts[f"all tokens, half {half}"].to_numpy() for half in (0, 1))
piece = shifts["piece"].to_list()
main = np.array([p.removeprefix("Ġ").lower() in ALTERNATIVES for p in piece])
axes[1].scatter(x[~main], y[~main], s=6, color=SOFT, alpha=0.35, linewidth=0, label="other tokens")
axes[1].scatter(x[main], y[main], s=26, color=INK, label="the 12 words, all spellings")
end = piece.index("</think>")
axes[1].scatter(x[end], y[end], s=60, color=COLOR[SWIFT], marker="D", label="</think>")
for word, dx, dy in (
    ("Ġbut", 8, -3),
    ("ĠBut", 8, -4),
    ("Ġhmm", -32, 0),
    ("Ġwait", 9, -13),
    ("Ġcould", 9, -13),
):
    at = piece.index(word)
    axes[1].annotate(word[1:], (x[at], y[at]), (dx, dy), textcoords="offset points", fontsize=8.5)
axes[1].axline((0, 0), slope=1, color=LINE, linewidth=1, zorder=0)
axes[1].set(xlabel="shift fitted on one half, nats", ylabel="shift fitted on the other half, nats")
axes[1].set(
    title="The shifts of the 12 words repeat in both halves", xlim=(-1.1, 0.7), ylim=(-1.1, 0.7)
)
axes[1].legend(loc="upper left", fontsize=8.5)
plt.show()

# %% [markdown]
# ## Repeated answers to AIME 2026
# 28 problems, 4 answers each by both checkpoints, at most 131,072 tokens. Each dot is one problem.


# %%
def repeats(table, second, label):
    """Every problem, base against the answers where `second` is true"""
    rate = 1000 * pl.col("words") / pl.col("thinking")
    table = table.with_columns(second=second)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, value, title in (
        (axes[0], rate.mean(), "The 12 words per 1,000 reasoning tokens"),
        (axes[1], pl.col("thinking").log().mean(), "Reasoning tokens, geometric mean of 4 answers"),
    ):
        each = table.group_by("id", "second").agg(
            value.alias("value"), cut=(~pl.col("finished")).any()
        )
        each = each.filter(second=False).join(each.filter(second=True), on="id", validate="1:1")
        each = each.sort("id")
        x, y = each["value"].to_numpy(), each["value_right"].to_numpy()
        draws = np.random.default_rng(0).integers(len(x), size=(10000, len(x)))
        change = np.array([(y - x).mean(), *np.quantile((y - x)[draws].mean(1), [0.025, 0.975])])
        note = f"{len(x)} problems, lower in {(y < x).sum()}\n"
        if ax is axes[1]:
            note += "mean change {:+.0%} ({:+.0%} to {:+.0%})".format(*np.expm1(change))
            x, y = np.exp(x), np.exp(y)
            ax.set(xscale="log", yscale="log")
            cut = (each["cut"] | each["cut_right"]).to_numpy()
            name = f"truncated answers, {cut.sum()} of {len(x)} problems"
            ax.scatter(x[cut], y[cut], s=130, marker="x", color="#f47230", label=name, zorder=3)
        else:
            note += "mean change {:+.1f} ({:+.1f} to {:+.1f})".format(*change)
        ax.scatter(x, y, s=38, color=INK, alpha=0.7, linewidth=0, label=note, zorder=2)
        ends = (0, 1.06 * max(*x, *y)) if ax is axes[0] else (min(*x, *y) / 1.3, 180_000)
        ax.plot(ends, ends, color=LINE, linewidth=1, zorder=1)
        ax.set(xlim=ends, ylim=ends, xlabel="base", ylabel=label)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.legend(loc="upper left", fontsize=9)
    plt.show()


repeats(pl.read_parquet(RUN / "rounds.parquet"), pl.col("model") == "swift", "Swift")

# %% [markdown]
# ## The 12 words lowered in base, 3 bits only
# Base answers 28 problems of AIME 2026 four times with a logit bias on the 12 words and four times
# without it, with the same seeds. The bias is the fitted shift from above and ends at `</think>`.

# %%
lowered = pl.read_parquet("../runs/bench/bias/answers.parquet")
repeats(lowered, pl.col("lowered"), "base with the 12 words lowered")

# %% [markdown]
# ## Planted errors
# One intermediate result in a correct answer is replaced by a wrong one, and both checkpoints continue
# the text. `corrected`: the continuation gives the right value for the same quantity within 1,024 tokens.

# %%
plant = pl.read_parquet(RUN / "plant.parquet")
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
draws = np.random.default_rng(0)
for ax, text, value, scale, title in (
    (axes[0], "wrong", pl.col("corrected").mean(), 100, "Planted errors corrected, %"),
    (
        axes[1],
        "right",
        1000 * pl.col("doubt_words").sum() / pl.col("tokens").sum(),
        1,
        "The 12 words per 1,000 tokens, no error planted",
    ),
):
    each = plant.filter(text=text).group_by("problem", "item", "model").agg(value.alias("value"))
    each = each.group_by("problem", "model").agg(pl.col("value").mean() * scale)
    each = each.pivot(on="model", index="problem", values="value").sort("problem")
    x, y = each["base"].to_numpy(), each["swift"].to_numpy()
    spots = each.group_by("base", "swift").len()
    ax.scatter(
        spots["base"], spots["swift"], s=28 * spots["len"], color=INK, alpha=0.55, linewidth=0
    )
    means = (y - x)[draws.integers(len(x), size=(10000, len(x)))].mean(1)
    low, high = np.quantile(means, [0.025, 0.975])
    note = (
        f"mean {x.mean():.1f} to {y.mean():.1f}\n{(y - x).mean():+.1f} ({low:+.1f} to {high:+.1f})"
    )
    ax.scatter(x.mean(), y.mean(), s=90, color=COLOR[SWIFT], marker="D", label=note, zorder=3)
    top = 1.06 * max(x.max(), y.max())
    ax.axline((0, 0), slope=1, color=LINE, linewidth=1, zorder=0)
    ax.set(
        xlim=(-0.04 * top, top), ylim=(-0.04 * top, top), xlabel="base", ylabel="Swift", title=title
    )
    ax.set_aspect("equal")
    ax.legend(loc="upper left", fontsize=9)
plt.show()

# %% [markdown]
# ## Weight diff
# The 100 tensors that differ, both sides in BF16. All others are identical.

# %%
KINDS = {
    "attn_q": "attention Q",
    "attn_k": "attention K",
    "attn_v": "attention V",
    "attn_output": "attention output",
    "attn_qkv_gate": "DeltaNet QKV and gate",
    "ssm_out": "DeltaNet output",
}
weights = pl.read_parquet(WEIGHTS).filter(~pl.col("same"))
kinds = weights["tensor"].str.extract(r"blk\.\d+\.(\w+)")
assert set(kinds) == set(KINDS)
fig, axes = plt.subplots(2, 1, figsize=(11, 4.6), sharex=True)
for ax, column, title in (
    (axes[0], "change", "Relative Frobenius norm of the difference"),
    (axes[1], "stable_rank", "Stable rank of the difference"),
):
    grid = np.full((len(KINDS), weights["layer"].max() + 1), np.nan)
    grid[[list(KINDS).index(k) for k in kinds], weights["layer"]] = weights[column]
    image = ax.imshow(grid, aspect="auto", cmap="Blues", vmin=0, interpolation="none")
    ax.set(yticks=range(len(KINDS)), yticklabels=KINDS.values(), title=title)
    ax.set_xticks(np.arange(-0.5, grid.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, len(KINDS)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    bar = fig.colorbar(image, ax=ax)
    if column == "change":
        bar.ax.yaxis.set_major_formatter(PercentFormatter(1, 2))
axes[1].set(xlabel="layer")
plt.show()

# %% [markdown]
# ## First divergent token
# Greedy decoding, 512 tokens per prompt. The curve is the share of prompts for which both runs still
# have the same text. A prompt that ends early in both runs with the same text stays the same.

# %%
NEW = 512
fig, ax = plt.subplots(figsize=(8, 4))
for kind, name in ((CONTROL, "control"), (SWIFT, "swift")):
    t = pl.read_parquet(RUN / f"live/{name}.parquet")
    after = (t["split"] - t["prompt"]).fill_null(NEW).to_numpy()
    same = (after[:, None] >= np.arange(NEW + 1)).astype(float)
    middle, low, high = interval(same)
    ax.step(range(NEW + 1), middle, where="post", color=COLOR[kind], linewidth=2, label=kind)
    ax.fill_between(
        range(NEW + 1), low, high, color=COLOR[kind], alpha=0.15, linewidth=0, step="post"
    )
    print(
        f"{kind}: median {np.median(after):.0f}, {(after < NEW).sum()} of {len(t)} prompts diverge"
    )
ax.set(
    xlim=(0, NEW),
    ylim=(0, 1.02),
    xlabel="generated tokens",
    ylabel="share of prompts with the same text",
    title=f"First divergence under greedy decoding, {len(t)} prompts",
)
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.grid(axis="y")
ax.legend(loc="upper right")
plt.show()

# %% [markdown]
# ## Output control
# Paired by problem. A truncated answer hit the limit of 131,072 tokens and has no result. AIME I-12 and
# II-12 count only here, because the hesitation words were chosen on older answers to them.

# %%
extra = pl.read_parquet(RUN / "extra/answers.parquet")
both = pairs(pl.concat([answers.select(extra.columns), extra]))
rows = []
for name, label in [(None, "all"), *((name, label) for name, (label, _) in SETS.items())]:
    t = both.filter(set=name) if name else both
    row = {"benchmark": label, "problems": len(t)}
    for who, end in (("base", ""), ("Swift", "_swift")):
        right, done = t[f"correct{end}"], t[f"finished{end}"]
        row |= {f"{who} correct": right.sum(), f"{who} wrong": (done & ~right).sum()}
        row |= {f"{who} truncated": (~done).sum()}
    row |= {"only base": (t["correct"] & ~t["correct_swift"]).sum()}
    rows.append(row | {"only Swift": (t["correct_swift"] & ~t["correct"]).sum()})
pl.DataFrame(rows)

# %% [markdown]
# ## Numbers per part of the text and per author of the text

# %%
pl.concat(
    t.group_by("text", "problem", "author", "part")
    .agg(pl.len(), pl.col("kl", "same_first").mean(), over=(pl.col("kl") > 0.1).mean())
    .group_by("author", "part")
    .agg(
        pl.len().alias("texts"),
        pl.col("len").sum().alias("tokens"),
        pl.col("kl").mean().alias("mean KL, nats"),
        pl.col("over").mean().alias("KL > 0.1"),
        pl.col("same_first").mean().alias("top-1 agreement"),
    )
    .select(pl.lit(kind).alias("comparison"), pl.all())
    .collect()
    for kind, t in tables("tokens").items()
).sort("author", "part", "comparison")
