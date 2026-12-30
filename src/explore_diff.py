# %% [markdown]
# # What did the fine-tune change?
# Run the cells in VS Code or Jupyter. Every comparison is a folder made by `diff.py`. Both models
# read the same tokens, so token 500 of one is compared with token 500 of the other.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.ticker import PercentFormatter

RUN = Path("../runs/base-swift")
TEXT = "aime-2025-I-12"
NEW = 512  # tokens each model wrote on its own in the live runs

INK, SOFT, GRID = "#191919", "#666666", "#e7e7e7"
# name: folder of the diff, weight table, split table, colour
COMPARE = {
    "same model, other batch size": ("noise", None, "splits-again.parquet", "#8a8a8a"),
    "Swift as downloaded": ("diff", "weights.parquet", "splits.parquet", "#f47230"),
    "Swift, training only": (
        "clean/diff",
        "clean/weights.parquet",
        "clean/splits.parquet",
        "#257de0",
    ),
}
plt.rcParams.update(
    {
        "figure.dpi": 110,
        "figure.constrained_layout.use": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#c2c2c2",
        "axes.labelcolor": SOFT,
        "axes.titlelocation": "left",
        "axes.titlecolor": INK,
        "xtick.color": SOFT,
        "ytick.color": SOFT,
        "grid.color": GRID,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "legend.labelcolor": SOFT,
    }
)


def tables(column, file=""):
    """{comparison: (table, colour)} of the comparisons that have this file."""
    found = {}
    for name, entry in COMPARE.items():
        if entry[column] and (path := RUN / entry[column] / file).exists():
            found[name] = (pl.read_parquet(path), entry[3])
    return found


summary, tokens = tables(0, "summary.parquet"), tables(0, "tokens.parquet")
weights, splits = tables(1), tables(2)
print("found:", ", ".join(summary))

# %% [markdown]
# ## How different are the predictions?
# The KL divergence compares the chances of all 248,320 tokens. 0 means the same prediction. The
# interval comes from redrawing whole texts, because the tokens of one text depend on each other.


# %%
def interval(table, value, tries=2000):
    x = table.group_by("text").agg(value.mean())[:, 1].to_numpy()
    draws = np.random.default_rng(0).integers(len(x), size=(tries, len(x)))
    low, high = np.quantile(x[draws].mean(1), [0.025, 0.975])
    return f"{x.mean():.4f} ({low:.4f} to {high:.4f})"


pl.DataFrame(
    [
        {
            "comparison": name,
            "texts": t["text"].n_unique(),
            "tokens": len(t),
            "mean KL, nats": interval(t, pl.col("kl")),
            "median KL": round(t["kl"].median(), 5),
            "same first choice": interval(t, pl.col("same_first").cast(pl.Float64)),
        }
        for name, (t, _) in tokens.items()
    ]
)

# %%
fig, ax = plt.subplots(figsize=(8, 4.2))
for name, (t, color) in tokens.items():
    kl = np.sort(t["kl"].to_numpy().clip(1e-7))
    ax.plot(kl, 1 - np.arange(len(kl)) / len(kl), color=color, linewidth=2, label=name)
ax.set(
    xscale="log",
    xlim=(1e-5, 10),
    ylim=(0, 1),
    xlabel="KL divergence, nats (further right: the predictions differ more)",
    ylabel="share of tokens with a larger KL divergence",
    title="How often the predictions differ by more than this",
)
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.grid(axis="y")
ax.legend()
plt.show()


# %% [markdown]
# ## Where in the model does the change grow?
# The band is the 95% interval over the texts. The grey line is the noise of the calculation: a
# change that is not above it says nothing about the training.


# %%
def by_layer(ax, column, block, scale=1):
    for name, (t, color) in summary.items():
        t = t.filter(pl.col("block") == block).drop_nulls(column)
        x, y = t["layer"], t[column] * scale
        ax.plot(x, y, color=color, linewidth=2, label=name)
        if f"{column}_low" in t.columns:
            low, high = t[f"{column}_low"] * scale, t[f"{column}_high"] * scale
            ax.fill_between(x, low, high, color=color, alpha=0.15, linewidth=0)
    ax.grid(axis="y")
    ax.set(xlabel="layer")


fig, ax = plt.subplots(figsize=(8, 4.2))
by_layer(ax, "change", "ffn")
ax.set(
    ylim=0, ylabel="distance / length", title="Distance between the two states after every layer"
)
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.legend()
plt.show()

# %% [markdown]
# ## The same, token by token
# One text. A dark column is a token where the two models are in a different state. This needs
# `layers.parquet`, which is too large for the repository.

# %%
maps = {n: RUN / COMPARE[n][0] / "layers.parquet" for n in summary}
maps = {n: p for n, p in maps.items() if p.exists()}
if maps:
    fig, axes = plt.subplots(
        len(maps), 1, figsize=(10, 0.6 + 2.3 * len(maps)), sharex=True, squeeze=False
    )
    for ax, (name, path) in zip(axes[:, 0], maps.items()):
        t = pl.scan_parquet(path).filter(
            (pl.col("text") == TEXT) & (pl.col("block") == "ffn") & (pl.col("position") > 0)
        )
        t = (
            t.group_by("layer", (pl.col("position") // 32).alias("bin"))
            .agg(pl.col("change").mean())
            .sort("layer", "bin")
            .collect()
        )
        grid = t["change"].to_numpy().reshape(t["layer"].n_unique(), -1)
        image = ax.imshow(
            grid,
            aspect="auto",
            origin="lower",
            cmap="Blues",
            vmin=0,
            vmax=0.3,
            interpolation="none",
            extent=(0, grid.shape[1] * 32, -0.5, len(grid) - 0.5),
        )
        ax.set(ylabel="layer", title=name)
    axes[-1, 0].set(xlabel=f"token of {TEXT}, mean of every 32")
    fig.colorbar(image, ax=axes, label="distance / length", shrink=0.7, extend="max")
    plt.show()
else:
    print("no layers.parquet here, see docs/diff-tokens.png")

# %% [markdown]
# ## Which blocks cause the change at the end?
# The parts of all blocks add up to 100%. A part below 0 works against the final change.

# %%
name = list(summary)[-1]
t, color = summary[name]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, block, title in zip(axes, ("attention", "ffn"), ("Attention", "FFN (experts)")):
    x = t.filter(pl.col("block") == block)
    ax.bar(x["layer"], x["part"], color=color, width=0.8)
    if "part_low" in x.columns:
        ax.vlines(x["layer"], x["part_low"], x["part_high"], color=INK, linewidth=1)
    ax.axhline(0, color="#c2c2c2", linewidth=0.8)
    ax.grid(axis="y")
    ax.set(xlabel="layer", title=f"{title}: {x['part'].sum():.0%} of the change")
axes[0].yaxis.set_major_formatter(PercentFormatter(1))
axes[0].set(ylabel="part of the final change")
fig.suptitle(name, x=0.01, ha="left", color=INK)
plt.show()

# %% [markdown]
# ## Do the tokens take the same route?
# Every layer sends a token to 8 of 256 experts. The experts and the routers are the same in both
# files, so another route can only come from a changed residual stream.

# %%
fig, ax = plt.subplots(figsize=(8, 4.2))
by_layer(ax, "same_experts", "ffn")
ax.set(
    ylim=(0, 1),
    ylabel="shared / all used experts",
    title="Experts that both models use for a token",
)
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.legend(loc="lower left")
plt.show()

# %% [markdown]
# ## Does linear attention remember differently?
# Every head decides how much of its memory it keeps and how strongly it writes, both from 0 to 1.
# Full-attention layers have no such memory.

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
by_layer(axes[0], "memory_keep_change", "attention")
by_layer(axes[1], "memory_write_change", "attention")
axes[0].set(ylim=0, ylabel="mean difference", title="Share of the memory it keeps")
axes[1].set(ylim=0, title="How strongly it writes")
axes[0].legend()
plt.show()

# %% [markdown]
# ## Is it one direction?
# 100% would mean that the fine-tune adds the same vector to every token, 0% that the change has
# nothing in common between tokens. Methods that read a fine-tune from its mean difference need a
# value well above the grey line.

# %%
fig, ax = plt.subplots(figsize=(8, 4.2))
by_layer(ax, "constant", "ffn")
ax.set(ylim=0, ylabel="share of the change", title="Change that is the same for every token")
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.legend()
plt.show()

# %% [markdown]
# ## What changed in the weights?
# Only the tensors that differ. The downloaded files are rounded to a few bits, each on its own, and
# the rounding differs more than the training.

# %%
fig, ax = plt.subplots(figsize=(8, 4.2))
for name, (t, color) in weights.items():
    t = t.filter(~pl.col("same"))
    x = t["layer"] + np.random.default_rng(0).uniform(-0.25, 0.25, len(t))
    ax.scatter(x, t["change"], s=36, color=color, edgecolor="white", linewidth=0.8, label=name)
ax.set(
    yscale="log",
    xlabel="layer",
    ylabel="change / length",
    title="Change of every weight matrix that differs",
)
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.grid(axis="y")
ax.legend()
plt.show()

# %%
pl.concat(
    t.filter(~pl.col("same"))
    .with_columns(kind=pl.col("tensor").str.replace(r"blk\.\d+\.", ""))
    .group_by("kind")
    .agg(
        pl.len().alias("matrices"),
        pl.col("change", "stable_rank", "noise_rank", "top10").median(),
    )
    .sort("kind")
    .select(pl.lit(name).alias("comparison"), pl.all())
    for name, (t, _) in weights.items()
)

# %% [markdown]
# ## Where do their own answers split?
# Here every model wrote its own answer, always with the likeliest token. A dot is one problem.

# %%
fig, ax = plt.subplots(figsize=(8, 0.9 + 0.6 * len(splits)))
labels = []
for y, (name, (t, color)) in enumerate(splits.items()):
    split = t.filter(pl.col("split").is_not_null())
    after = split["split"] - (split["base_tokens"] - NEW)
    ax.scatter(
        after,
        y + np.linspace(-0.25, 0.25, len(after)),
        s=40,
        color=color,
        edgecolor="white",
        linewidth=0.8,
    )
    labels.append(f"{name}\n{len(split)} of {len(t)} split")
ax.set(
    yticks=range(len(splits)),
    yticklabels=labels,
    ylim=(len(splits) - 0.5, -0.5),
    xlim=0,
    xlabel="answer tokens before the first different one",
    title="Where the answers split",
)
ax.grid(axis="x")
plt.show()

# %% [markdown]
# ## On which tokens do they disagree?
# `up` counts how often Swift makes a token at least twice as likely as base, `down` at most half as
# likely, among the tokens that had a chance of over 1%.

# %%
words, _ = tables(0, "vocab.parquet")[list(summary)[-1]]
words.with_columns(
    total=pl.col("up") + pl.col("down"), piece=pl.col("piece").str.replace_all("Ġ", " ")
).sort("total", descending=True).head(20)
