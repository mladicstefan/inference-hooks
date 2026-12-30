# %% [markdown]
# # Model diffing: base against its fine-tune
# Run the cells in VS Code or Jupyter. Every comparison is a folder made by `diff.py`, from
# teacher-forced runs on the same token ids. The noise floor is base against itself with another
# batch size.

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
DISTANCE = "relative L2 distance"
# name: folder of the diff, weight table, split table, colour
COMPARE = {
    "control: base vs base (batch size 256 vs 512)": (
        "noise",
        None,
        "splits-again.parquet",
        "#8a8a8a",
    ),
    "base vs Swift (IQ3_XXS)": ("diff", "weights.parquet", "splits.parquet", "#f47230"),
    "base vs Swift (changed tensors in BF16)": (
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
# ## Output distribution
# KL(new || base) over the full vocabulary. 95% intervals from a cluster bootstrap over texts.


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
            "top-1 agreement": interval(t, pl.col("same_first").cast(pl.Float64)),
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
    xlabel="KL divergence (nats)",
    ylabel="fraction of tokens with KL > x",
    title="Per-token KL divergence, complementary CDF",
)
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.grid(axis="y")
ax.legend()
plt.show()


# %% [markdown]
# ## Residual stream distance by layer
# Relative L2 distance of `resid_post`, mean over tokens, with a 95% bootstrap interval.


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
ax.set(ylim=0, ylabel=DISTANCE, title="Relative L2 distance of resid_post")
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.legend()
plt.show()

# %% [markdown]
# ## Residual stream distance by layer and position
# One text. This needs `layers.parquet`, which is too large for the repository.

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
    axes[-1, 0].set(xlabel=f"token position in {TEXT}, windows of 32")
    fig.colorbar(image, ax=axes, label=DISTANCE, shrink=0.7, extend="max")
    plt.show()
else:
    print("no layers.parquet here, see docs/diff-tokens.png")

# %% [markdown]
# ## Per-block attribution
# The difference in each block's write, projected onto the final residual difference. The sum over all
# blocks is 100%.

# %%
name = list(summary)[-1]
t, color = summary[name]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, block, title in zip(axes, ("attention", "ffn"), ("Attention", "MoE")):
    x = t.filter(pl.col("block") == block)
    ax.bar(x["layer"], x["part"], color=color, width=0.8)
    if "part_low" in x.columns:
        ax.vlines(x["layer"], x["part_low"], x["part_high"], color=INK, linewidth=1)
    ax.axhline(0, color="#c2c2c2", linewidth=0.8)
    ax.grid(axis="y")
    ax.set(xlabel="layer", title=f"{title}: {x['part'].sum():.0%}")
axes[0].yaxis.set_major_formatter(PercentFormatter(1))
axes[0].set(ylabel="share of the final residual difference")
fig.suptitle(name, x=0.01, ha="left", color=INK)
plt.show()

# %% [markdown]
# ## Expert overlap
# Jaccard index of the top-8 expert sets. Routers and experts are identical in both files, so the
# routing differs only through the residual stream.

# %%
fig, ax = plt.subplots(figsize=(8, 4.2))
by_layer(ax, "same_experts", "ffn")
ax.set(
    ylim=(0, 1),
    ylabel="Jaccard index",
    title="Overlap of the top-8 experts",
)
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.legend(loc="lower left")
plt.show()

# %% [markdown]
# ## Gated DeltaNet gates
# Mean absolute difference per head. Full-attention layers have no recurrent state.

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
by_layer(axes[0], "memory_keep_change", "attention")
by_layer(axes[1], "memory_write_change", "attention")
axes[0].set(ylim=0, ylabel="mean absolute difference", title="Gated DeltaNet decay")
axes[1].set(ylim=0, title="Gated DeltaNet write strength")
axes[0].legend()
plt.show()

# %% [markdown]
# ## Mean activation difference
# Share of the squared norm of the difference that its mean over tokens explains. Methods that use
# the difference-in-means direction need a value well above the noise floor.

# %%
fig, ax = plt.subplots(figsize=(8, 4.2))
by_layer(ax, "constant", "ffn")
ax.set(ylim=0, ylabel="explained by the mean", title="Share of the mean activation difference")
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.legend()
plt.show()

# %% [markdown]
# ## Weight diff
# Only the tensors that differ. At IQ3_XXS, the quantization error is larger than the update.

# %%
fig, ax = plt.subplots(figsize=(8, 4.2))
for name, (t, color) in weights.items():
    t = t.filter(~pl.col("same"))
    x = t["layer"] + np.random.default_rng(0).uniform(-0.25, 0.25, len(t))
    ax.scatter(x, t["change"], s=36, color=color, edgecolor="white", linewidth=0.8, label=name)
ax.set(
    yscale="log",
    xlabel="layer",
    ylabel="relative Frobenius norm of the difference",
    title="Weight diff of every changed tensor",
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
# ## First divergent token
# Free-running generation with greedy decoding. A dot is one prompt.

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
    # the control of this chart is a second run with the same batch size
    name = name.replace("batch size 256 vs 512", "same settings")
    labels.append(f"{name}\n{len(split)} of {len(t)} diverge")
ax.set(
    yticks=range(len(splits)),
    yticklabels=labels,
    ylim=(len(splits) - 0.5, -0.5),
    xlim=0,
    xlabel="generated tokens before the first divergent token",
    title="First divergence under greedy decoding",
)
ax.grid(axis="x")
plt.show()

# %% [markdown]
# ## Largest shifts by vocabulary entry
# `up` counts how often Swift makes a token at least twice as likely as base, `down` at most half as
# likely, among the tokens that had a chance of over 1%.

# %%
words, _ = tables(0, "vocab.parquet")[list(summary)[-1]]
words.with_columns(
    total=pl.col("up") + pl.col("down"), piece=pl.col("piece").str.replace_all("Ġ", " ")
).sort("total", descending=True).head(20)
