# %% [markdown]
# # Where does a model overthink?
# Run the cells in VS Code or Jupyter. Every run is a folder with `answers.parquet`,
# one row per answer from `settled.py`, and any number of token files from `read.py`, one row per
# token.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from settled import settled, warning

RUNS = {"high": Path("../runs/high"), "xhigh": Path("../runs/xhigh")}
SHOW = "xhigh"
TOKEN_FILE = None
SURE, K, STUCK = 0.9, 3, 12288

INK, SOFT, GRID = "#191919", "#666666", "#e7e7e7"
COLOR = {"right": "#257de0", "wrong": "#f47230", "unfinished": "#00b894"}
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
    }
)

answers = {
    name: pl.read_parquet(path / "answers.parquet")
    for name, path in RUNS.items()
    if (path / "answers.parquet").exists()
}
SHOW = SHOW if SHOW in answers else next(iter(answers))

# %% [markdown]
# ## How long, and how good

# %%
pl.concat(
    df.select(pl.lit(name).alias("run"), "label", "thinking") for name, df in answers.items()
).group_by("run", maintain_order=True).agg(
    pl.len().alias("answers"),
    *((pl.col("label") == x).sum().alias(x) for x in COLOR),
    pl.col("thinking").median().alias("median tokens"),
    pl.col("thinking").mean().round().alias("mean tokens"),
)

# %%
groups = [
    (f"{name}, {label}", df.filter(pl.col("label") == label)["thinking"], color)
    for name, df in answers.items()
    for label, color in COLOR.items()
]
fig, ax = plt.subplots(figsize=(9, 0.8 + 0.45 * len(groups)))
for y, (_, x, color) in enumerate(groups):
    ax.scatter(
        x, y + np.linspace(-0.3, 0.3, len(x)), s=30, color=color, edgecolor="white", linewidth=0.8
    )
ax.set(
    yticks=range(len(groups)),
    yticklabels=[f"{name} ({len(x)})" for name, x, _ in groups],
    ylim=(len(groups) - 0.5, -0.5),
    xlim=0,
    xlabel="thinking tokens",
    title="Every answer",
)
ax.grid(axis="x")
plt.show()

# %% [markdown]
# ## What the model would have answered at every point
# Each row is one answer. The colour is the model's confidence in its trial
# answer at that token. The dot is the first warning.


# %%
order = list(COLOR)
rows = sorted(answers[SHOW].to_dicts(), key=lambda r: (order.index(r["label"]), r["thinking"]))
every = min(t["token"] for r in rows for t in r["trials"])
grid = np.full((len(rows), max(len(r["trials"]) for r in rows)), np.nan)
for y, r in enumerate(rows):
    grid[y, : len(r["trials"])] = [t["confidence"] if t["answer"] else 0 for t in r["trials"]]

fig, ax = plt.subplots(figsize=(9, 0.13 * len(rows) + 1.2))
image = ax.imshow(
    grid,
    aspect="auto",
    cmap="Blues",
    vmin=0,
    vmax=1,
    interpolation="none",
    extent=(every / 2, (grid.shape[1] + 0.5) * every, len(rows), 0),
)
hits = [(w[0], y + 0.5) for y, r in enumerate(rows) if (w := warning(r["trials"], K, SURE, STUCK))]
if hits:
    ax.scatter(
        *zip(*hits), s=16, color="#f47230", edgecolor="white", linewidth=0.8, label="first warning"
    )
    ax.legend(frameon=False, labelcolor=SOFT, loc="lower right", bbox_to_anchor=(1, 1))
edges = np.cumsum([0, *(sum(r["label"] == x for r in rows) for x in order)])
for a, b, label in zip(edges, edges[1:], order):
    if b > a:
        ax.axhline(a, color=INK, linewidth=0.8)
        ax.text(
            -0.01,
            (a + b) / 2,
            f"{label}, {b - a}",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            color=INK,
        )
ax.set(yticks=[], xlabel="thinking tokens", title=f"Confidence of the trial answers, {SHOW}")
fig.colorbar(image, ax=ax, label="confidence", shrink=0.6)
plt.show()

# %% [markdown]
# ## What each stop rule would have done
# `lost` are right answers the rule cuts at a wrong trial answer. `won` are the others it cuts at
# the right one.


# %%
def cut(trials, limit):
    return next((t for t in trials if t["token"] == limit), None)


RULES = {
    f"settled, {K} in a row": lambda t: settled(t, K, SURE),
    "the same, after 12,288": lambda t: settled([x for x in t if x["token"] > 12288], K, SURE),
    "fixed limit of 20,480": lambda t: cut(t, 20480),
    "fixed limit of 12,288": lambda t: cut(t, 12288),
}


def score(df, rule):
    lost = won = saved = 0
    for r in df.iter_rows(named=True):
        if t := rule(r["trials"]):
            lost += r["label"] == "right" and t["answer"] != r["gold"]
            won += r["label"] != "right" and t["answer"] == r["gold"]
            saved += r["thinking"] - t["token"]
    right = (df["label"] == "right").sum()
    return {
        "lost": lost,
        "won": won,
        "right before": right,
        "right after": right - lost + won,
        "thinking saved": f"{saved / df['thinking'].sum():.0%}",
    }


pl.DataFrame(
    [
        {"run": name, "rule": rule, **score(df, f)}
        for name, df in answers.items()
        for rule, f in RULES.items()
    ]
)

# %% [markdown]
# ## Inside one answer
# The entropy comes from the 20 saved tokens, so it is a lower bound. The second picture compares
# the model's state in every stretch of the answer with every other stretch. Blocks far from the
# diagonal mean that the model came back to an earlier state.

# %%
files = (
    [Path(TOKEN_FILE)]
    if TOKEN_FILE
    else sorted(p for p in RUNS[SHOW].glob("*.parquet") if p.name != "answers.parquet")
)
if files:
    df = pl.read_parquet(files[0])
    tap = next(c for c in df.columns if c not in ("token", "top_id", "top_lp"))
    lp = df["top_lp"].to_numpy()
    entropy = -(np.exp(lp) * lp).sum(1)
    size = max(1, len(df) // 128)
    n = len(df) // size
    blocks = df[tap].to_numpy()[: n * size].astype(np.float32).reshape(n, size, -1).mean(1)
    blocks -= blocks.mean(0)  # what all stretches share would make every pair look alike
    blocks /= np.linalg.norm(blocks, axis=1, keepdims=True)

    fig, (top, low) = plt.subplots(2, 1, figsize=(7, 8.6), height_ratios=(1, 3), sharex=True)
    top.plot(
        (np.arange(n) + 0.5) * size,
        entropy[: n * size].reshape(n, size).mean(1),
        color="#257de0",
        linewidth=2,
    )
    top.grid(axis="y")
    top.set(
        ylim=0,
        ylabel="entropy, nats",
        title=f"{files[0].stem}: mean entropy of every {size} tokens",
    )
    image = low.imshow(
        blocks @ blocks.T,
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        extent=(0, n * size, n * size, 0),
        interpolation="none",
    )
    low.set(xlabel="token", ylabel="token", title=f"Similarity of the state at {tap}")
    fig.colorbar(image, ax=low, label="cosine similarity", shrink=0.6)
    plt.show()
