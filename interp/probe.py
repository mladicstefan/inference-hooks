"""uv run interp/probe.py BASE_DIR NEW_DIR CONTROL_DIR DIFF_DIR

At which layer does a model know that it is about to open an alternative? One linear probe per layer
reads the residual stream of BASE in the reasoning, and predicts whether the next token of the text is
one of the 12 words in where.py. The same probe then reads NEW, and CONTROL, which is BASE with other
numerics, on the same text. The probes are fitted on half of the problems and tested on the other half,
then the other way round.

The input is what `capture ... all` keeps of resid_post: its exact norm and 64 sums of a sketch. A
probe on the full vector may be better. The baseline knows the current token and the position only.

Takes all positions before one of the words, and 3 times as many others. Prints the AUC and the shift
of the score with 95% intervals over problems, and writes to DIFF_DIR:

probe.parquet      the summed scores in log-odds, one row per problem, layer and kind of position
probe-auc.parquet  the AUC and its interval, one row per layer and model

Layer -1 is the baseline.
"""

import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from read import records
from shift import folds
from where import ALTERNATIVES

OTHERS, RIDGE, DRAWS = 3, 1.0, 500


def fit(x, y, steps=12):
    """Logistic regression with Newton's method. The last weight is the constant."""
    x = np.c_[x, np.ones(len(x))]
    w = np.zeros(x.shape[1])
    ridge = np.diag(np.r_[np.full(x.shape[1] - 1, RIDGE), 0])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(x @ w)))
        slope = x.T @ (y - p) - ridge @ w
        w += np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + ridge, slope)
    return w


def auc(score, y, weight):
    """[draws]: the chance that a position before one of the words has the higher score. `weight` says
    how often each position counts: [draws, positions]"""
    order = np.argsort(score, kind="stable")
    y, weight = y[order], weight[:, order]
    no = np.where(y, 0, weight)
    below = np.cumsum(no, 1) - no / 2
    return (np.where(y, weight, 0) * below).sum(1) / (np.where(y, weight, 0).sum(1) * no.sum(1))


def baseline(token, place, y, train):
    """How often one of the words follows this token in the training half, and the position"""
    n = token.max() + 1
    hit, seen = (np.bincount(token[train], w, n) for w in (y[train], np.ones(train.sum())))
    # a training row must not see its own answer
    hit, seen = hit[token] - train * y, seen[token] - train
    mean = y[train].mean()
    p = (hit + 5 * mean) / (seen + 5)
    return np.c_[np.log(p / (1 - p)), place, np.log1p(seen)]


def streams(folder, positions):
    """[positions, layers, norm and 64 sums] after every layer, text after text"""

    def one(item):
        first, rows = records(Path(folder) / f"{item[0]}.cap")
        names = [n for n in rows.dtype.names if re.fullmatch(r"l_(out|last)-\d+", n)]
        names.sort(key=lambda n: int(n.split("-")[1]))
        return np.stack([np.stack([rows[i - first][n] for n in names]) for i in item[1]])

    with ThreadPoolExecutor(12) as pool:
        return np.concatenate(list(pool.map(one, positions))).astype("f4")


def main():
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    out = Path(sys.argv[4])
    word = pl.col("piece").shift(-1).over("text").str.replace("^Ġ", "").str.to_lowercase()
    tokens = (
        pl.scan_parquet(out / "tokens.parquet")
        .select("text", "position", "token", "part", y=word.is_in(ALTERNATIVES))
        .filter(part="thinking")
        .with_columns(place=pl.int_range(pl.len()).over("text") / pl.len().over("text"))
        .collect()
    )
    some = tokens.filter("y")
    rest = tokens.filter(~pl.col("y")).sample(OTHERS * len(some), seed=0)
    tokens = pl.concat([some, rest]).sort("text", "position")
    problem = tokens["text"].str.replace(r"\.[^.]*$", "")
    half = folds(problem.unique())
    half = np.array([half[p] for p in problem])
    y = tokens["y"].to_numpy()
    print(f"{y.sum()} positions before one of the words, {(~y).sum()} others", flush=True)
    positions = tokens.group_by("text", maintain_order=True).agg("position").rows()
    names = "base", "new", "control"
    x = {name: streams(folder, positions) for name, folder in zip(names, sys.argv[1:4])}
    layers = x["base"].shape[1]

    # [layers and the baseline, positions], in log-odds
    score = {name: np.zeros((layers + 1, len(y))) for name in names}
    for test in (0, 1):
        train = half != test
        for layer in range(layers):
            here = x["base"][train, layer]
            middle, size = here.mean(0), here.std(0) + 1e-9
            w = fit((here - middle) / size, y[train])
            for name in names:
                rows = (x[name][~train, layer] - middle) / size
                score[name][layer, ~train] = rows @ w[:-1] + w[-1]
        easy = baseline(tokens["token"].to_numpy(), tokens["place"].to_numpy(), y, train)
        w = fit(easy[train], y[train])
        for name in names:
            score[name][-1, ~train] = easy[~train] @ w[:-1] + w[-1]

    unique, index = np.unique(problem.to_numpy(), return_inverse=True)
    draws = np.random.default_rng(0).multinomial(
        len(unique), np.full(len(unique), 1 / len(unique)), DRAWS
    )
    weight = np.r_[np.ones((1, len(unique))), draws].astype("f4")

    def text(v, form="{:.3f}"):
        low, high = np.quantile(v[1:], [0.025, 0.975])
        return " to ".join(form.format(e) for e in (low, high)).join(
            (form.format(v[0]) + " (", ")")
        )

    def area(row):
        # the two halves have their own probes, so their scores are not mixed
        parts = [auc(row[half == h], y[half == h], weight[:, index[half == h]]) for h in (0, 1)]
        return sum(parts) / 2

    known = area(score["base"][-1])
    print(f"baseline, current token and position: AUC {text(known)}")
    table, curve = [], []
    for layer in range(-1, layers):
        areas = {n: area(score[n][layer]) for n in names}
        for name, v in areas.items():
            low, high = np.quantile(v[1:], [0.025, 0.975])
            curve.append({"layer": layer, "model": name, "auc": v[0], "low": low, "high": high})
        for before in (True, False):
            kept = y == before
            sums = {n: np.bincount(index[kept], score[n][layer][kept], len(unique)) for n in names}
            table.append(
                pl.DataFrame(
                    {
                        "problem": unique,
                        "layer": np.full(len(unique), layer),
                        "before_a_word": np.full(len(unique), before),
                        "positions": np.bincount(index[kept], minlength=len(unique)),
                        **sums,
                    }
                )
            )
        if layer < 0:
            continue
        line = [f"layer {layer:2}: AUC base {text(areas['base'])}"]
        for name in names[1:]:
            line.append(f"{name} {text(areas[name] - areas['base'], '{:+.4f}')}")
            for t, kind in zip(table[-2:], ("before a word", "elsewhere")):
                n, a, b = (weight @ t[c].to_numpy() for c in ("positions", "base", name))
                line.append(f"score {kind} {text((b - a) / n, '{:+.3f}')}")
        print(" | ".join(line), flush=True)
    pl.concat(table).write_parquet(out / "probe.parquet")
    pl.DataFrame(curve).write_parquet(out / "probe-auc.parquet")


if __name__ == "__main__":
    main()
