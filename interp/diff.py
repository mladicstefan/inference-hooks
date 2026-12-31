"""uv run interp/diff.py BASE.gguf NEW.gguf BASE_DIR NEW_DIR OUT_DIR

Compares two models that read the same tokens. Every x.cap in BASE_DIR is compared with the x.cap in
NEW_DIR, both made by `capture MODEL ids.txt x.cap all`. Writes to OUT_DIR:

texts.parquet    one row per text: number of tokens, sha256 of the token ids
tokens.parquet   one row per token: KL divergence, entropy, first choice of both models
layers.parquet   one row per token and block: change of the residual stream, experts, linear attention
summary.parquet  the mean of layers.parquet over the thinking, one row per text and block
directions.parquet  one row per text, layer and step, which is one of 20 equal parts of the thinking: the
                 mean change of the residual stream after the layer, as 64 sums of a sketch
experts.parquet  how often each expert is used
vocab.parquet    per text and part: how often a token is likely in one of the models (seen), and how
                 often NEW makes it at least twice (up) or at most half as likely (down). logp is the
                 mean change of its log-probability over all positions, likely or not

"part" is prompt, thinking or answer, by the token that the row predicts, which is the next one.
"""

import math
import sys
import tempfile
from collections import OrderedDict  # jax sorts the keys of a dict
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl
from gguf import GGMLQuantizationType
from gguf.quants import dequantize
from gpu import jax
from jax import numpy as jnp
from read import Model, records, sha256

jax.config.update("jax_enable_x64", True)  # for sums over the whole vocabulary

# the residual stream in the order the model writes it, by tensor name
BLOCKS = {
    "inp_embd": "start",
    "hc_init": "start",
    "ffn_inp": "attention",
    "hc_combine": "attention",
    "l_out": "ffn",
    "l_last": "ffn",
}
EXTRA = [  # what else is compared: the name here, the block it belongs to, the tensor name
    ("keep", "attention", "gate"),
    ("write", "attention", "beta_sigmoid"),
    ("ids", "ffn", "ffn_moe_topk"),
    ("weights", "ffn", "ffn_moe_weights"),
]
PARTS = ["prompt", "thinking", "answer"]
STEPS = 20  # equal parts of the thinking
CHUNK = 256  # tokens at once. With a vocabulary of 248,320 the GPU then needs 2 GB


def q6_k(rows):
    """The same numbers as gguf.quants.dequantize. A block of 210 bytes holds 256 values."""
    low, high, scales, scale = jnp.split(rows.reshape(-1, 210), [128, 192, 208], axis=1)
    low = low.reshape(-1, 2, 1, 64) >> jnp.array([[0], [4]], "u1") & 15
    high = high.reshape(-1, 2, 1, 32) >> jnp.array([[0], [2], [4], [6]], "u1") & 3
    values = (low.reshape(-1, 16, 16) | high.reshape(-1, 16, 16) << 4).astype("f4") - 32
    scales = scale.view("f2").astype("f4") * scales.view("i1")
    return (scales[..., None] * values).reshape(*rows.shape[:-1], -1)


def read_model(path):
    """The matrix that turns the last hidden state into logits, the vocabulary, the expert count."""
    model = Model(path)
    tensors = {t.name: t for t in model.tensors}
    # some models use the embedding for both
    t = tensors.get("output.weight") or tensors["token_embd.weight"]
    text = model.fields["tokenizer.ggml.tokens"].contents()
    count = [f.contents() for name, f in model.fields.items() if name.endswith(".expert_count")]
    if t.tensor_type == GGMLQuantizationType.Q6_K:
        # the usual type. A GPU unpacks it part by part in logits(): 0.8 GB for two models, not 4
        head = jax.device_put(np.asarray(t.data))
        if jax.default_backend() == "cpu":
            head = jax.jit(q6_k)(head)
    else:
        head = jax.device_put(dequantize(t.data, t.tensor_type).astype("f4"))
    return head, text, int(count[0]) if count else 0


def logits(state, head):
    """[tokens, vocabulary]"""
    # by default a GPU multiplies float32 with 10 bits of precision
    product = partial(jnp.matmul, precision="highest")
    if head.dtype != jnp.uint8:
        return product(state, head.T)
    size, blocks = min(8192, len(head)), head.shape[1] // 210

    def add(n, x):
        # a sum of 256 products at a time, which also rounds less than one of 2048. The last rows
        # overlap with the ones before, because dynamic_slice moves them back into the matrix
        row, block = n // blocks * size, n % blocks
        some = q6_k(jax.lax.dynamic_slice(head, (row, block * 210), (size, 210)))
        part = product(jax.lax.dynamic_slice_in_dim(state, block * 256, 256, 1), some.T)
        before = jax.lax.dynamic_slice_in_dim(x, row, size, 1)
        part += jnp.where(block == 0, 0, before)
        return jax.lax.dynamic_update_slice_in_dim(x, part, row, 1)

    x = jnp.zeros((len(state), len(head)), "f4")
    return jax.lax.fori_loop(0, -(-len(head) // size) * blocks, add, x)


def log_softmax(x):
    x = x - x.max(1, keepdims=True)
    return x - jnp.log(jnp.exp(x).sum(1, keepdims=True, dtype="f8")).astype("f4")


def outputs(base, new, base_head, new_head, following, part, end):
    """Exact numbers over the whole vocabulary, from the last hidden state. Also counts, per part and
    token of the vocabulary, how often it is likely, and how often NEW makes it at least twice and at
    most half as likely, and adds up the change of its log-probability."""

    def few(sums, rows):
        x, y, following, part = rows
        p, q = log_softmax(x), log_softmax(y)
        P, Q, shift, row = jnp.exp(p), jnp.exp(q), q - p, jnp.arange(len(p))
        likely = jnp.maximum(p, q) > math.log(0.01)  # tokens that one of the models may really pick
        kinds = likely, likely & (shift > math.log(2)), likely & (shift < -math.log(2))
        # [seen up down, part, vocabulary]
        inside = [(part == k)[:, None] for k in range(3)]
        found = [[(x & k).sum(0, dtype="i4") for k in inside] for x in kinds]
        moved = [jnp.where(k, shift, 0).sum(0, dtype="f8") for k in inside]
        return (sums[0] + jnp.array(found), sums[1] + jnp.array(moved)), OrderedDict(
            kl=(Q * shift).sum(1, dtype="f8"),
            base_entropy=-(P * p).sum(1, dtype="f8"),
            new_entropy=-(Q * q).sum(1, dtype="f8"),
            base_logp=p[row, following],
            new_logp=q[row, following],
            base_end_logp=p[:, end],
            new_end_logp=q[:, end],
            base_top=p.max(1),
            new_top=q.max(1),
        )

    x, y = logits(base.astype("f4"), base_head), logits(new.astype("f4"), new_head)
    # 8 tokens at a time stay in the cache of a CPU, which is twice as fast
    rows = jax.tree.map(lambda x: x.reshape(-1, 8, *x.shape[1:]), (x, y, following, part))
    zeros = jnp.zeros((3, 3, len(base_head)), "i4"), jnp.zeros((3, len(base_head)))
    sums, numbers = jax.lax.scan(few, zeros, rows)
    return jax.tree.map(jnp.ravel, numbers), sums


def dot(a, b):
    return (a * b).sum(-1)


def cosine(a, b):
    return dot(a, b) / jnp.sqrt(dot(a, a) * dot(b, b))


def stream(base, new, step):
    """The change of the residual stream after every block, and what each block added to it. The
    first row is the token before the others."""
    length_a, length_b = base[1:, :, 0], new[1:, :, 0]
    (old_a, a), (old_b, b) = ((x[:-1, :, 1:], x[1:, :, 1:]) for x in (base, new))
    wrote_a, wrote_b = (jnp.diff(x, axis=1, prepend=jnp.zeros_like(x[:, :1])) for x in (a, b))
    change, added = b - a, wrote_b - wrote_a
    numbers = OrderedDict(
        base_length=length_a,
        new_length=length_b,
        change=jnp.sqrt(dot(change, change)) / length_a,
        cosine=cosine(a, b),
        # the change of what this block wrote, compared with what it wrote
        write_change=jnp.sqrt(dot(added, added) / dot(wrote_a, wrote_a)),
        # its share of the change at the end of the model, the shares add up to 1
        share=dot(added, change[:, -1:]) / length_a[:, -1:] ** 2,
        base_step=cosine(a, old_a),
        new_step=cosine(b, old_b),
    )
    # divided by the length, so that a few huge tokens do not decide the means
    unit = jnp.where((step >= 0)[:, None, None], change / length_a[..., None], 0)
    sums = jnp.zeros((STEPS, *unit.shape[1:])).at[step].add(unit)
    return numbers, (sums, dot(unit, unit).sum(0, dtype="f8"))


def memory(base, new):
    ka, kb = (jnp.exp(x["keep"].astype("f4")) for x in (base, new))
    wa, wb = (x["write"].astype("f4") for x in (base, new))
    return OrderedDict(
        base_keep=ka.mean(-1),
        new_keep=kb.mean(-1),
        memory_keep_change=jnp.abs(ka - kb).mean(-1),
        base_write=wa.mean(-1),
        new_write=wb.mean(-1),
        memory_write_change=jnp.abs(wa - wb).mean(-1),
    )


def routes(base, new, experts):
    """Experts are only comparable if both models have the same ones, so not between families."""
    ids_a, ids_b = (x["ids"].astype("i4") for x in (base, new))
    a, b = (x["weights"].astype("f4") for x in (base, new))
    layer = jnp.arange(ids_a.shape[1])[:, None]
    used = [
        jnp.zeros((len(layer), experts), "i4").at[layer, ids].add(w > 0)
        for ids, w in ((ids_a, a), (ids_b, b))
    ]
    # each expert of one model against each expert of the other
    same = ids_a[..., None] == ids_b[..., None, :]
    a = (a / a.sum(-1, keepdims=True))[..., None]
    b = (b / b.sum(-1, keepdims=True))[..., None, :]
    count = partial(jnp.sum, axis=(-1, -2))
    both = count(same & (a > 0) & (b > 0))
    numbers = OrderedDict(
        same_experts=both / (count(a > 0) + count(b > 0) - both),
        same_route=count(jnp.where(same, jnp.minimum(a, b), 0)),
    )
    return numbers, used


@partial(jax.jit, static_argnames="experts")
def compare(base, new, base_head, new_head, following, part, step, end, experts):
    """One chunk: the numbers per token, the numbers per token and layer, and sums over the tokens."""
    exact, vocabulary = outputs(
        base["state"], new["state"], base_head, new_head, following, part, end
    )
    every, unit = stream(base["sketch"], new["sketch"], step)
    attention = memory(base, new) if "keep" in base else {}
    ffn, used = routes(base, new, experts) if "ids" in base else ({}, None)
    rows = jax.tree.map(lambda x: x.astype("f4"), (exact, every, attention, ffn))
    return rows, (vocabulary, unit, used)


def parts(token, think, end):
    """For each token the index in PARTS of the token after it. The last <think> starts the thinking
    and still belongs to the prompt, the first </think> after it is the last token of the thinking."""
    out = np.zeros(len(token) + 1, "i4")
    if len(start := np.flatnonzero(token == think)):
        out[start[-1] + 1 :] = PARTS.index("thinking")
        if len(stop := np.flatnonzero(token[start[-1] :] == end)):
            out[start[-1] + stop[0] + 1 :] = PARTS.index("answer")
    return out[1:]


def places(rows):
    """{(layer, block): tensor name} in the order the model writes the residual stream."""
    found = {}
    for name in rows.dtype.names:
        kind, _, layer = name.partition("-")
        if kind in BLOCKS and rows.dtype[name].base == np.float32:
            found[int(layer or -1), BLOCKS[kind]] = name
    order = list(BLOCKS.values())
    return dict(sorted(found.items(), key=lambda x: (x[0][0], order.index(x[0][1]))))


def cut(rows, names, start, count):
    """These tensors for `count` tokens, as [count, names, values]. nan where the text has no token:
    every chunk has the same shape, so that jax compiles only once."""
    part, dtype = rows[max(start, 0) : start + count], rows.dtype[names[0]]
    out = np.full((count, len(names), *dtype.shape), np.nan, dtype.base)
    np.stack([part[name] for name in names], 1, out=out[max(-start, 0) :][: len(part)])
    return out


def differences(base, new, heads, experts, think=-1, end=-1):
    """For one text: a table with one row per token, a table with one row per token and block, a table
    with one row per layer and step, how often each expert is used, and for the vocabulary
    [seen up down, part, token] and the mean change of the log-probability [part, token]. `think`
    and `end` are the ids of <think> and </think>, or -1."""
    n, names = len(base), [places(rows) for rows in (base, new)]
    keys = list(names[0])
    assert keys == list(names[1]), "the models have different layers"
    where = {
        what: [
            i
            for i, (layer, b) in enumerate(keys)
            if b == block and f"{tensor}-{layer}" in base.dtype.names
        ]
        for what, block, tensor in EXTRA
    }
    part = parts(base["token"], think, end)
    # what a row predicts, with nothing after the last token
    following = np.r_[base["token"][1:], np.zeros(CHUNK, "i4")]
    part_of = np.r_[part, np.full(CHUNK, -1, "i4")]
    thinking = part == PARTS.index("thinking")
    # -1 outside the thinking, where the change counts as 0
    step = np.full(n + CHUNK, -1, "i4")
    step[:n][thinking] = np.arange(thinking.sum()) * STEPS // max(thinking.sum(), 1)
    chunks, sums = [], None
    for i in range(0, n, CHUNK):
        models = [
            {
                "state": cut(rows, ["result_norm"], i, CHUNK)[:, 0],
                "sketch": cut(rows, list(stream.values()), i - 1, CHUNK + 1),
            }
            | {
                what: cut(rows, [f"{tensor}-{keys[k][0]}" for k in where[what]], i, CHUNK)
                for what, _, tensor in EXTRA
                if where[what]
            }
            for rows, stream in zip((base, new), names)
        ]
        here = slice(i, i + CHUNK)
        rows, more = compare(
            *models, *heads, following[here], part_of[here], step[here], end, experts
        )
        sums = more if sums is None else jax.tree.map(jnp.add, sums, more)
        chunks.append(rows)
        if len(chunks) > 2:  # do not fill the GPU with chunks that wait
            chunks[-3] = jax.device_get(chunks[-3])
    chunks, ((counts, moved), (unit, size), used) = jax.device_get((chunks, sums))
    moved = moved / np.bincount(part, minlength=3).clip(1)[:, None]
    counts, used = jax.tree.map(lambda x: x.astype("i8"), (counts, used))
    exact, every, attention, ffn = jax.tree.map(lambda *x: np.concatenate(x)[:n], *chunks)

    for name, rows in (("base", base), ("new", new)):
        gap = np.median(np.abs(exact.pop(f"{name}_top") - rows["top_lp"][:, 0]))
        assert gap < 0.05, f"the logits do not follow from result_norm, off by {gap:.3f}"
    last = pl.int_range(pl.len()) == pl.len() - 1  # its next token is unknown
    part_names = pl.Series(PARTS).gather(part)
    tokens = pl.DataFrame({"part": part_names, **exact}).with_columns(
        *(pl.when(~last).then(pl.col(c)).alias(c) for c in ("base_logp", "new_logp")),
        *(pl.when(end >= 0).then(pl.col(c)).alias(c) for c in ("base_end_logp", "new_end_logp")),
    )

    with np.errstate(invalid="ignore", divide="ignore"):
        # 1: the change is the same for every token, 0: it has no common direction
        constant = ((unit.sum(0) / thinking.sum()) ** 2).sum(1) / (size / thinking.sum())
    every["constant"] = np.where(thinking[:, None], constant, np.nan)
    columns = {
        "position": np.tile(np.arange(n), len(keys)),
        "part": part_names.gather(np.tile(np.arange(n), len(keys))),
        "layer": np.repeat([layer for layer, _ in keys], n),
        "block": pl.Series([b for _, b in keys]).gather(np.repeat(np.arange(len(keys)), n)),
    }
    for numbers, at in ((every, slice(None)), (attention, where["keep"]), (ffn, where["ids"])):
        for name, x in numbers.items():
            full = np.full((len(keys), n), np.nan, "f4")
            full[at] = x.T
            columns[name] = full.ravel()
    blocks = pl.DataFrame(columns).with_columns(
        pl.col("constant", *attention, *ffn).fill_nan(None)  # not every row has them
    )
    length = np.bincount(step[step >= 0], minlength=STEPS)
    at = [(i, layer) for i, (layer, block) in enumerate(keys) if block == "ffn"]
    directions = (
        pl.concat(
            pl.DataFrame(
                {"step": np.arange(STEPS), "tokens": length, "mean": unit[:, i] / length[:, None]},
                schema_overrides={"mean": pl.Array(pl.Float32, unit.shape[2])},
            ).select(pl.lit(layer).alias("layer"), pl.all())
            for i, layer in at
        )
        if length.all()
        else None
    )  # with less than one token per step there is no mean
    used = {keys[k][0]: pair for k, *pair in zip(where["ids"], *used or ())}
    return tokens, blocks, directions, used, (counts, moved)


def thinking_means(blocks):
    """The mean of every column over the thinking of one text, per block."""
    keys = ["layer", "block"]
    means = (
        blocks.filter(part="thinking")
        .group_by(keys, maintain_order=True)
        .agg(pl.exclude("position", "part", *keys).fill_nan(None).mean())
    )
    # as a share of the change at the end of the model
    return means.with_columns(pl.col("share") / pl.col("share").sum())


def main():
    if len(sys.argv) != 6:
        sys.exit(__doc__)
    base_dir, new_dir, out = map(Path, sys.argv[3:])
    names = sorted(p.stem for p in base_dir.glob("*.cap") if (new_dir / p.name).exists())
    if not names:
        sys.exit(f"{base_dir} and {new_dir} have no .cap file with the same name")
    (base_head, text, experts), (new_head, *_) = map(read_model, sys.argv[1:3])
    think, end = (text.index(t) if t in text else -1 for t in ("<think>", "</think>"))
    out.mkdir(parents=True, exist_ok=True)
    texts, tokens, means, ways, words, used = [], [], [], [], [], {}
    # one file per text, because layers.parquet has 80 rows per token and may not fit into memory
    with tempfile.TemporaryDirectory(dir=out) as folder:
        for i, name in enumerate(names):
            (start, base), (_, new) = (records(d / f"{name}.cap") for d in (base_dir, new_dir))
            hashes = [sha256(rows["token"]) for rows in (base, new)]
            if hashes[0] != hashes[1]:
                sys.exit(
                    f"{name}: the models read different tokens, replay the same ids in both. "
                    f"sha256 {hashes[0]} in {base_dir}, {hashes[1]} in {new_dir}"
                )
            texts.append({"text": name, "tokens": len(base), "sha256": hashes[0]})
            exact, blocks, way, count, ((seen, up, down), moved) = differences(
                base, new, (base_head, new_head), experts, think, end
            )
            first = [rows["top_id"][:, 0] for rows in (base, new)]
            tokens.append(
                pl.DataFrame(
                    {
                        "text": [name] * len(base),
                        "position": np.arange(start, start + len(base), dtype="u4"),
                        "token": base["token"],
                        "piece": [text[t] for t in base["token"]],
                        "base_first": [text[t] for t in first[0]],
                        "new_first": [text[t] for t in first[1]],
                        "same_first": first[0] == first[1],
                    }
                ).hstack(exact)
            )
            blocks.select(pl.lit(name).alias("text"), pl.all()).write_parquet(
                f"{folder}/{i:06}.parquet"
            )
            means.append(thinking_means(blocks).select(pl.lit(name).alias("text"), pl.all()))
            if way is not None:
                ways.append(way.select(pl.lit(name).alias("text"), pl.all()))
            part, token = np.nonzero(seen)
            words.append(
                pl.DataFrame(
                    {
                        "text": [name] * len(token),
                        "part": [PARTS[k] for k in part],
                        "token": token,
                        "piece": [text[t] for t in token],
                        "seen": seen[part, token],
                        "up": up[part, token],
                        "down": down[part, token],
                        "logp": moved[part, token].astype("f4"),
                    }
                )
            )
            for layer, pair in count.items():
                used[layer] = [x + y for x, y in zip(used.get(layer, (0, 0)), pair)]
            t = tokens[-1]
            print(
                f"{name}: {len(t)} tokens, mean KL {t['kl'].mean():.4f}, "
                f"same first choice {t['same_first'].mean():.1%}",
                flush=True,
            )
        pl.scan_parquet(f"{folder}/*.parquet").sink_parquet(out / "layers.parquet")
    pl.DataFrame(texts).write_parquet(out / "texts.parquet")
    pl.concat(tokens).write_parquet(out / "tokens.parquet")
    pl.concat(words).write_parquet(out / "vocab.parquet")
    pl.concat(means).write_parquet(out / "summary.parquet")
    if ways:
        pl.concat(ways).write_parquet(out / "directions.parquet")
    if used:
        pl.concat(
            pl.DataFrame({"expert": np.arange(len(a)), "base": a, "new": b}).select(
                pl.lit(layer).alias("layer"), pl.all()
            )
            for layer, (a, b) in used.items()
        ).write_parquet(out / "experts.parquet")
    print(f"-> {out}")


if __name__ == "__main__":
    try:
        main()
    except jax.errors.JaxRuntimeError as error:
        if "RESOURCE_EXHAUSTED" not in str(error):
            raise
        sys.exit(
            "The GPU has too little free memory. Stop other programs or set JAX_PLATFORMS=cpu."
        )
