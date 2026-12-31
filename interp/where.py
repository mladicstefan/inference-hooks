"""uv run interp/where.py MODEL.gguf BASE_DIR NEW_DIR DIFF_DIR

Where in the reasoning do two models give another probability to two groups of words? Reads the same
.cap files as diff.py and its tokens.parquet in DIFF_DIR. Writes DIFF_DIR/where.parquet: the
probability of the words, summed over the positions, one row per text, group of words, fifth of the
reasoning and uncertainty. The 10% of positions with the highest entropy in base are uncertain.

A word counts if it is among the 20 most likely tokens. Texts with less than 50 reasoning tokens are
left out.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl
from read import Model, records

ALTERNATIVES = "but or wait hmm maybe could might either perhaps possibly alternatively instead"
ALTERNATIVES, CHECKS = ALTERNATIVES.split(), ["check", "verify", "confirm", "double"]
WORDS = {"alternatives": ALTERNATIVES, "verify": CHECKS}


def cells(entropy):
    """[fifth, uncertain] of every position"""
    fifth = 5 * np.arange(len(entropy)) // len(entropy)
    return fifth, (entropy >= np.quantile(entropy, 0.9)).astype(int)


def sums(path, position, cell, masks):
    """[group of words, fifth, uncertain]"""
    first, rows = records(path)
    ids = np.asarray(rows["top_id"][position - first])
    chance = np.exp(np.asarray(rows["top_lp"][position - first], "f8"))
    out = np.zeros((len(masks), 5, 2))
    for total, mask in zip(out, masks):
        np.add.at(total, cell, np.where(mask[ids], chance, 0).sum(1))
    return out


def one(base_dir, new_dir, masks, text):
    name, position, entropy = text
    cell = cells(entropy)
    base, new = (sums(d / f"{name}.cap", position, cell, masks) for d in (base_dir, new_dir))
    number = np.zeros((5, 2), int)
    np.add.at(number, cell, 1)
    return [
        {
            "text": name,
            "words": words,
            "fifth": f + 1,
            "uncertain": bool(u),
            "positions": int(number[f, u]),
            "base": base[i, f, u],
            "new": new[i, f, u],
        }
        for (i, words), f, u in product(enumerate(WORDS), range(5), range(2))
    ]


def main():
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    base_dir, new_dir, out = map(Path, sys.argv[2:])
    vocab = Model(sys.argv[1]).fields["tokenizer.ggml.tokens"].contents()
    vocab = np.array([piece.removeprefix("Ġ").lower() for piece in vocab])
    masks = [np.isin(vocab, words) for words in WORDS.values()]
    tokens = pl.scan_parquet(out / "tokens.parquet").filter(part="thinking")
    tokens = tokens.group_by("text").agg("position", "base_entropy").sort("text").collect()
    texts = [
        (name, np.array(position), np.array(entropy))
        for name, position, entropy in tokens.rows()
        if len(position) >= 50
    ]
    # polars has threads, which a forked process would lose
    with ProcessPoolExecutor(4, get_context("spawn")) as pool:
        rows = [r for t in pool.map(partial(one, base_dir, new_dir, masks), texts) for r in t]
    pl.DataFrame(rows).write_parquet(out / "where.parquet")
    print(f"{len(texts)} of {len(tokens)} texts -> {out / 'where.parquet'}")


if __name__ == "__main__":
    main()
