"""uv run interp/diff.py BASE.gguf NEW.gguf BASE_DIR NEW_DIR OUT_DIR

Compares two models that read the same tokens. Every x.cap in BASE_DIR is compared with the x.cap in
NEW_DIR, both made by `capture MODEL ids.txt x.cap all`. Writes to OUT_DIR:

tokens.parquet   one row per token: KL divergence, entropy, first choice of both models
layers.parquet   one row per token and block: change of the residual stream, experts, linear attention
summary.parquet  the mean of layers.parquet per block, with a 95% interval over the texts
experts.parquet  how often each expert is used
vocab.parquet    how often NEW makes a token at least twice (up) or at most half as likely (down)
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # outputs() has its own threads
import numpy as np
import polars as pl
from gguf import GGUFReader
from gguf.quants import dequantize
from read import load

# the residual stream in the order the model writes it, by tensor name
BLOCKS = {
    "inp_embd": "start",
    "hc_init": "start",
    "ffn_inp": "attention",
    "hc_combine": "attention",
    "l_out": "ffn",
    "l_last": "ffn",
}
CHUNK, THREADS = 64, 12  # about 6 GB with a vocabulary of 248,320


def read_model(path):
    """The matrix that turns the last hidden state into logits, the vocabulary, the expert count."""
    model = GGUFReader(path)
    tensors = {t.name: t for t in model.tensors}
    # some models use the embedding for both
    t = tensors.get("output.weight") or tensors["token_embd.weight"]
    text = model.fields["tokenizer.ggml.tokens"].contents()
    count = [f.contents() for name, f in model.fields.items() if name.endswith(".expert_count")]
    return dequantize(t.data, t.tensor_type).astype("f4"), text, int(count[0]) if count else 0


def log_softmax(x):
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


def outputs(base, new, base_head, new_head):
    """Exact numbers over the whole vocabulary, from the last hidden state. Also counts, per token of
    the vocabulary, how often NEW makes it at least twice and at most half as likely."""
    following = np.r_[base["token"].to_numpy()[1:], 0]
    pairs = [
        (df["result_norm"].to_numpy(), head, df["top_lp"].to_numpy()[:, 0])
        for df, head in ((base, base_head), (new, new_head))
    ]

    def part(i):
        here = slice(i, i + CHUNK)
        p, q = (log_softmax(x[here].astype("f4") @ head.T) for x, head, _ in pairs)
        for lp, (*_, saved) in zip((p, q), pairs):
            gap = np.median(np.abs(lp.max(1) - saved[here]))
            assert gap < 0.05, f"the logits do not follow from result_norm, off by {gap:.3f}"
        P, Q, shift, rows = np.exp(p), np.exp(q), q - p, np.arange(len(p))
        likely = np.maximum(P, Q) > 0.01  # tokens that one of the models may really pick
        return (
            {
                "kl": (Q * shift).sum(1),
                "base_entropy": -(P * p).sum(1),
                "new_entropy": -(Q * q).sum(1),
                "base_logp": p[rows, following[here]],
                "new_logp": q[rows, following[here]],
            },
            ((shift > np.log(2)) & likely).sum(0),
            ((shift < -np.log(2)) & likely).sum(0),
        )

    with ThreadPoolExecutor(THREADS) as pool:
        parts = list(pool.map(part, range(0, len(following), CHUNK)))
    out = pl.DataFrame({k: np.concatenate([x[0][k] for x in parts]) for k in parts[0][0]})
    last = pl.int_range(pl.len()) == pl.len() - 1  # its next token is unknown
    out = out.with_columns(
        pl.when(~last).then(pl.col(c)).alias(c) for c in ("base_logp", "new_logp")
    )
    return out, sum(x[1] for x in parts), sum(x[2] for x in parts)


def stream(df):
    """[(layer, block, lengths, sketches)] in the order the model writes the residual stream."""
    found = []
    for name in df.columns:
        kind, _, layer = name.partition("-")
        if kind in BLOCKS and df[name].dtype.inner == pl.Float32:
            x = df[name].to_numpy()
            found.append((int(layer or -1), BLOCKS[kind], x[:, 0], x[:, 1:]))
    return sorted(found, key=lambda x: (x[0], list(BLOCKS.values()).index(x[1])))


def dot(a, b):
    return (a * b).sum(1)


def cosine(a, b):
    return dot(a, b) / np.sqrt(dot(a, a) * dot(b, b))


def routes(base, new, layer, experts):
    """Experts are only comparable if both models have the same ones, so not between families."""
    ids, weights = f"ffn_moe_topk-{layer}", f"ffn_moe_weights-{layer}"
    if ids not in base.columns:
        return {}
    full = []
    for df in (base, new):
        w = np.zeros((len(df), experts), "f4")
        np.put_along_axis(w, df[ids].to_numpy().astype(int), df[weights].to_numpy(), 1)
        full.append(w / w.sum(1, keepdims=True))
    a, b = full
    both = ((a > 0) & (b > 0)).sum(1)
    return {
        "same_experts": both / ((a > 0) | (b > 0)).sum(1),
        "same_route": np.minimum(a, b).sum(1),
        "_used": [(x > 0).sum(0) for x in full],
    }


def memory(base, new, layer):
    keep, write = f"gate-{layer}", f"beta_sigmoid-{layer}"
    if keep not in base.columns:
        return {}
    (ka, kb), (wa, wb) = (
        [f(df[c].to_numpy().astype("f4")) for df in (base, new)]
        for c, f in ((keep, np.exp), (write, np.asarray))
    )
    return {
        "base_keep": ka.mean(1),
        "new_keep": kb.mean(1),
        "memory_keep_change": np.abs(ka - kb).mean(1),
        "base_write": wa.mean(1),
        "new_write": wb.mean(1),
        "memory_write_change": np.abs(wa - wb).mean(1),
    }


def layers(base, new, experts):
    """The change of the residual stream after every block, and what each block added to it."""
    a, b = stream(base), stream(new)
    assert [x[:2] for x in a] == [x[:2] for x in b], "the models have different layers"
    final = b[-1][3] - a[-1][3]
    tables, used = [], {}
    old_a = old_b = np.zeros_like(a[0][3])
    for (layer, block, length_a, sa), (_, _, length_b, sb) in zip(a, b):
        change, added = sb - sa, (sb - old_b) - (sa - old_a)
        extra = routes(base, new, layer, experts) if block == "ffn" else {}
        if "_used" in extra:
            used[layer] = extra.pop("_used")
        if block == "attention":
            extra = memory(base, new, layer)
        # divided by the length, so that a few huge tokens do not decide the means
        unit = change / length_a[:, None]
        mean, size = unit.mean(0), dot(unit, unit).mean()
        tables.append(
            pl.DataFrame(
                {
                    "position": np.arange(len(sa)),
                    "layer": np.full(len(sa), layer),
                    "block": [block] * len(sa),
                    "base_length": length_a,
                    "new_length": length_b,
                    "change": np.sqrt(dot(change, change)) / length_a,
                    "cosine": cosine(sa, sb),
                    # the change of what this block wrote, compared with what it wrote
                    "write_change": np.sqrt(dot(added, added) / dot(sa - old_a, sa - old_a)),
                    # its part in the change at the end of the model, the parts add up to all of it
                    "part": dot(added, final) / a[-1][2] ** 2,
                    "base_step": np.r_[np.nan, cosine(sa[1:], sa[:-1])],
                    "new_step": np.r_[np.nan, cosine(sb[1:], sb[:-1])],
                    **extra,
                }
            ).with_columns(
                # 1: the change is the same for every token, 0: it has no common direction
                constant=pl.lit(mean @ mean / size if size else None, pl.Float64)
            )
        )
        old_a, old_b = sa, sb
    return pl.concat(tables, how="diagonal").with_columns(
        pl.selectors.float().cast(pl.Float32)
    ), used


def summarize(table, tries=2000):
    """Tokens of one text depend on each other, so the interval comes from redrawing whole texts."""
    keys = ["layer", "block"]
    metrics = [c for c in table.columns if c not in ("text", "position", *keys)]
    means = table.group_by("text", *keys, maintain_order=True).agg(
        pl.col(metrics).fill_nan(None).mean()
    )
    # as a share of the change at the end of the model
    means = means.with_columns(pl.col("part") / pl.col("part").sum().over("text"))
    order = means.select(keys).unique(maintain_order=True)
    cube = np.stack(
        [t[metrics].to_numpy() for t in means.partition_by("text", maintain_order=True)]
    )
    draws = np.random.default_rng(0).integers(len(cube), size=(tries, len(cube)))
    low, high = np.quantile(cube[draws].mean(1), [0.025, 0.975], axis=0)
    out = {}
    for i, m in enumerate(metrics):
        out[m] = cube.mean(0)[:, i]
        if len(cube) > 1:
            out[f"{m}_low"], out[f"{m}_high"] = low[:, i], high[:, i]
    return order.hstack(pl.DataFrame(out).fill_nan(None))


def main():
    if len(sys.argv) != 6:
        sys.exit(__doc__)
    base_dir, new_dir, out = map(Path, sys.argv[3:])
    names = sorted(p.stem for p in base_dir.glob("*.cap") if (new_dir / p.name).exists())
    if not names:
        sys.exit(f"{base_dir} and {new_dir} have no .cap file with the same name")
    (base_head, text, experts), (new_head, *_) = map(read_model, sys.argv[1:3])
    up = down = 0
    tokens, blocks, used = [], [], {}
    for name in names:
        base, new = load(base_dir / f"{name}.cap"), load(new_dir / f"{name}.cap")
        if not base["token"].equals(new["token"]):
            sys.exit(f"{name}: the models read different tokens, replay the same ids in both")
        first = [df["top_id"].to_numpy()[:, 0] for df in (base, new)]
        exact, more, less = outputs(base, new, base_head, new_head)
        up, down = up + more, down + less
        tokens.append(
            base.select(pl.lit(name).alias("text"), "position", "token")
            .with_columns(
                piece=pl.Series([text[t] for t in base["token"]]),
                base_first=pl.Series([text[t] for t in first[0]]),
                new_first=pl.Series([text[t] for t in first[1]]),
                same_first=pl.Series(first[0] == first[1]),
            )
            .hstack(exact)
        )
        table, count = layers(base, new, experts)
        blocks.append(table.select(pl.lit(name).alias("text"), pl.all()))
        for layer, pair in count.items():
            used[layer] = [x + y for x, y in zip(used.get(layer, (0, 0)), pair)]
        t = tokens[-1]
        print(
            f"{name}: {len(t)} tokens, mean KL {t['kl'].mean():.4f}, "
            f"same first choice {t['same_first'].mean():.1%}",
            flush=True,
        )
    out.mkdir(parents=True, exist_ok=True)
    pl.concat(tokens).write_parquet(out / "tokens.parquet")
    blocks = pl.concat(blocks, how="diagonal")
    blocks.write_parquet(out / "layers.parquet")
    summarize(blocks).write_parquet(out / "summary.parquet")
    pl.DataFrame({"token": np.arange(len(text)), "piece": text, "up": up, "down": down}).filter(
        pl.col("up") + pl.col("down") > 0
    ).sort("up", descending=True).write_parquet(out / "vocab.parquet")
    if used:
        pl.concat(
            pl.DataFrame({"expert": np.arange(len(a)), "base": a, "new": b}).select(
                pl.lit(layer).alias("layer"), pl.all()
            )
            for layer, (a, b) in used.items()
        ).write_parquet(out / "experts.parquet")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
