"""uv run interp/shift.py MODEL.gguf BASE_DIR NEW_DIR CONTROL_DIR DIFF_DIR [POSITIONS]

How much of the change from BASE to NEW is one fixed shift per token of the vocabulary, the same in
every context? Adds a vector to the logits of BASE that brings its predictions as close as possible to
those of NEW. It is fitted on half of the problems and tested on the other half, then the other way
round. The same is done for CONTROL, which is BASE with other numerics.

Without a penalty on the shift, a rare token gets a shift from a single text, which does not hold for
other problems. The fit therefore runs with several penalties on 80% of the training half, and the one
that is best on the other 20% counts.

Reads the .cap files of diff.py and its tokens.parquet in DIFF_DIR, and draws POSITIONS (600,000) of the
reasoning. All models need the output matrix of MODEL. Writes to DIFF_DIR:

shift.parquet         per problem: positions, and the sum of the KL divergence before and after
shift-tokens.parquet  the shift of a token from either half, in nats, if one of them is at least 0.02
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl
from diff import logits, q6_k, read_model
from gpu import jax
from jax import numpy as jnp
from read import records
from where import ALTERNATIVES

STEPS, BATCH, END = 10, 1024, "</think>"
PENALTIES = 1.0, 10.0, 100.0, 1000.0  # expected occurrences per nat


@jax.jit
def expected(state, head, shifts):
    """Per shift: the summed probability of every token"""
    x = logits(state.astype("f4"), head)

    def one(shift):
        return jax.nn.softmax(x + shift).sum(0, dtype="f8")

    return jax.lax.map(one, shifts)


@jax.jit
def divergence(base, new, head, shifts):
    """KL(new || base + shift) of every position: [shifts, positions]"""
    x, y = logits(base.astype("f4"), head), jax.nn.log_softmax(logits(new.astype("f4"), head))
    return jax.lax.map(
        lambda s: (jnp.exp(y) * (y - jax.nn.log_softmax(x + s))).sum(1, dtype="f8"), shifts
    )


def batches(*states):
    """The last batch is filled up with rows that count 0 times in no result, so it stays shorter"""
    for i in range(0, len(states[0]), BATCH):
        yield [s[i : i + BATCH] for s in states]


@jax.jit
def move(goal, total, shift, penalty):
    """The step x of every token that solves total * exp(x) + penalty * (shift + x) = goal"""
    x = jnp.log((goal + 1e-9) / (total + 1e-9)).clip(-10, 10)
    for _ in range(30):
        now = total * jnp.exp(x)
        x -= ((now + penalty * (shift + x) - goal) / (now + penalty + 1e-9)).clip(-2, 2)
    return x


def fit(base, goals, free, penalty, head, steps=STEPS, say=print):
    """Generalized iterative scaling with a Gaussian prior. Every step brings the summed probability
    of every token closer to the one in the goal, and the fit never gets worse. `goals`: summed
    probabilities [fits, vocabulary]. `free`: which tokens have their own shift, the others stay at 0.
    `penalty`: [fits]"""
    shifts = jnp.zeros(goals.shape)
    for step in range(steps):
        total = sum(expected(state, head, shifts.astype("f4")) for (state,) in batches(base))
        gap = jnp.abs(jnp.where(free, goals - total, 0)).sum(1) / len(base)
        say(f"step {step}: distance of the summed probabilities {np.asarray(gap).round(5)}")
        rest = jnp.where(free, 0, goals).sum(1) / jnp.where(free, 0, total).sum(1).clip(1e-9)
        rest = jnp.where(free.all(1), 1, rest)  # tokens that are not free share one factor
        x = move(goals, total, shifts, penalty[:, None]) - jnp.log(rest)[:, None]
        shifts += jnp.where(free, x, 0)
    return shifts


def folds(problems, n=2):
    """The problems of every benchmark in n equal parts, drawn at random. Part % 2 is the half."""
    out, rng = {}, np.random.default_rng(0)
    for name in sorted({p.split(".")[0] for p in problems}):
        some = rng.permutation(sorted(p for p in problems if p.split(".")[0] == name))
        out |= {p: i % n for i, p in enumerate(some)}
    return out


def states(folder, positions):
    """The last hidden state at these positions of every text, text after text"""

    def one(item):
        first, rows = records(Path(folder) / f"{item[0]}.cap")
        return np.stack([rows[i - first]["result_norm"] for i in item[1]])

    with ThreadPoolExecutor(8) as pool:
        return np.concatenate(list(pool.map(one, positions)))


def main():
    if len(sys.argv) not in (6, 7):
        sys.exit(__doc__)
    out, number = Path(sys.argv[5]), int(sys.argv[6]) if len(sys.argv) == 7 else 600_000
    tokens = pl.read_parquet(out / "tokens.parquet", columns=["text", "position", "part", "kl"])
    tokens = tokens.filter(part="thinking").sample(number, seed=0).sort("text", "position")
    problem = tokens["text"].str.replace(r"\.[^.]*$", "")
    part = folds(problem.unique(), 10)
    part = np.array([part[p] for p in problem])
    half, held = part % 2, part < 2  # `held` chooses the penalty
    positions = tokens.group_by("text", maintain_order=True).agg("position").rows()
    base, new, control = (states(folder, positions) for folder in sys.argv[2:5])
    head, vocab, _ = read_model(sys.argv[1])
    if head.dtype == jnp.uint8:
        head = jax.jit(q6_k)(head)

    words = np.array([piece.removeprefix("Ġ").lower() for piece in vocab])
    few = np.isin(words, ALTERNATIVES) | (np.array(vocab) == END)
    every, k = np.ones(len(vocab), bool), len(PENALTIES)
    free = jnp.array([few] + [every] * 2 * k)
    penalty = jnp.array([0, *PENALTIES, *PENALTIES])
    nothing = jnp.zeros((1, len(vocab)), "f4")
    names = f"the 12 words and {END}", "all tokens", "control"
    result, found = {}, []

    def test(state, rows, shifts):
        """The divergence without a shift and with each: [1 + shifts, positions]"""
        some = jnp.concatenate([nothing, shifts])
        some = [divergence(a, b, head, some) for a, b in batches(base[rows], state[rows])]
        return np.concatenate([np.asarray(x) for x in some], 1)

    for other in (0, 1):
        train = (half != other) & ~held
        choose, unseen = (half != other) & held, half == other
        print(f"fit on {train.sum()} positions, choose on {choose.sum()}, test on {unseen.sum()}")
        goals = [
            sum(expected(s, head, nothing)[0] for (s,) in batches(state[train]))
            for state in (new, control)
        ]
        goals = jnp.stack([goals[0]] * (1 + k) + [goals[1]] * k)
        shifts = fit(base[train], goals, free, penalty, head, say=partial(print, flush=True))
        shifts = shifts.astype("f4")
        best = [0]
        for name, state, at in (("new", new, 1), ("control", control, 1 + k)):
            loss = test(state, choose, shifts[at : at + k]).mean(1)
            print(f"{name}: KL without a shift {loss[0]:.5f}, per penalty {loss[1:].round(5)}")
            best.append(at + int(loss[1:].argmin()))
        found.append(np.asarray(shifts[jnp.array(best)]))
        for name, state, some in (("new", new, best[:2]), ("control", control, best[2:])):
            rows = test(state, unseen, shifts[jnp.array(some)])
            result.setdefault(name, np.zeros((len(rows), len(tokens))))[:, unseen] = rows

    gap = np.abs(result["new"][0] - tokens["kl"].to_numpy())
    assert np.median(gap) < 1e-4 and gap.mean() < 1e-3, "tokens.parquet has other divergences"
    columns = {
        "kl": result["new"][0],
        "kl_few": result["new"][1],
        "kl_all": result["new"][2],
        "control": result["control"][0],
        "control_all": result["control"][1],
    }
    table = pl.DataFrame({"problem": problem, "half": half, **columns})
    table = table.group_by("problem", "half").agg(pl.len().alias("positions"), pl.all().sum())
    table.sort("problem").write_parquet(out / "shift.parquet")
    shifts = pl.DataFrame({"token": np.arange(len(vocab)), "piece": vocab}).with_columns(
        pl.Series(f"{name}, half {k}", found[k][i]) for i, name in enumerate(names) for k in (0, 1)
    )
    moved = pl.any_horizontal(pl.col("^.*, half .$").abs() >= 0.02)
    shifts.filter(moved).write_parquet(out / "shift-tokens.parquet")
    print(table.select(pl.col("positions", *columns).sum()))


if __name__ == "__main__":
    main()
