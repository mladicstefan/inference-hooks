import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
from diff import STEPS, differences, main, parts, read_model, thinking_means
from gguf import GGMLQuantizationType, GGUFReader, GGUFWriter
from gguf.quants import dequantize
from read import Model
from split import split

rng = np.random.default_rng(0)
T, V, D = 300, 9000, 512  # not a whole number of chunks of tokens, nor of parts of the vocabulary


def sketched(x):
    return np.c_[np.linalg.norm(x, axis=1), x].astype("f4")


# output matrices in Q6_K: random bytes, then the scale of each block
packed = [rng.integers(0, 256, (V, D // 256, 210), "u1") for _ in range(2)]
for x in packed:
    x[..., 208:] = np.array([2e-4], "f2").view("u1")
packed = [x.reshape(V, -1) for x in packed]
heads = [dequantize(x, GGMLQuantizationType.Q6_K) for x in packed]
states = [rng.standard_normal((T, D)).astype("f2") for _ in range(2)]
logits = [x.astype("f8") @ h.T for x, h in zip(states, heads)]
p, q = (x - np.log(np.exp(x).sum(1, keepdims=True)) for x in logits)
token = rng.integers(10, V, T).astype("i4")
THINK, END = 7, 8
token[[3, 20, 270]] = THINK, THINK, END  # the thinking ends in the second chunk
rows = {"prompt": slice(0, 20), "thinking": slice(20, 270), "answer": slice(270, T)}


def capture(writes, experts, keep, state, lp):
    """The records of a .cap file."""
    stream = np.cumsum(writes, axis=0)
    names = ["inp_embd", "ffn_inp-0", "l_out-0", "ffn_inp-1", "l_out-1"]
    columns = {name: sketched(x) for name, x in zip(names, stream)} | {
        "token": token,
        "top_lp": lp.max(1, keepdims=True).astype("f4"),
        "result_norm": state,
        "ffn_moe_topk-1": np.tile(experts, (T, 1)).astype("f2"),
        "ffn_moe_weights-1": np.tile([0.75, 0.25], (T, 1)).astype("f2"),
        "gate-0": np.full((T, 3), np.log(keep), "f2"),
        "beta_sigmoid-0": np.full((T, 3), 0.5, "f2"),
    }
    out = np.empty(T, [(name, x.dtype, x.shape[1:]) for name, x in columns.items()])
    for name, x in columns.items():
        out[name] = x
    return out


# the FFN of layer 0 adds the same vector for every token, everything else is equal
writes = rng.standard_normal((5, T, 64))
moved = writes.copy()
moved[2] += rng.standard_normal(64)
base = capture(writes, [3, 5], 0.9, states[0], p)
new = capture(moved, [3, 7], 0.8, states[1], q)
exact, table, directions, used, (counts, moved) = differences(base, new, heads, 8, THINK, END)
row = table.drop("part").group_by("layer", "block").mean().to_dicts()
row = {(r["layer"], r["block"]): r for r in row}
assert row[0, "attention"]["change"] == 0 and row[0, "attention"]["share"] == 0
assert row[0, "attention"]["constant"] is None, "nothing changed"
assert np.isclose(row[0, "ffn"]["constant"], 1, atol=0.1), "one vector for all tokens"
total = sum(r["share"] for r in row.values())
assert np.isclose(row[0, "ffn"]["share"], total, rtol=1e-3), (
    "all of the change is made in one block"
)
assert row[1, "ffn"]["write_change"] < 1e-5 < row[1, "ffn"]["change"], "carried on, not added to"
assert np.isclose(row[1, "ffn"]["same_experts"], 1 / 3) and np.isclose(
    row[1, "ffn"]["same_route"], 0.75
)
assert np.isclose(row[0, "attention"]["memory_keep_change"], 0.1, atol=1e-3)
assert row[1, "attention"]["base_keep"] is None and row[0, "ffn"]["same_route"] is None
assert [x[5] for x in used[1]] == [T, 0] and [x[7] for x in used[1]] == [0, T]

# the whole text against its definition, also where one chunk ends and the next begins
a, b = (x["l_out-0"].astype("f8") for x in (base, new))
unit = (b - a)[:, 1:] / a[:, :1]
step = (b[1:, 1:] * b[:-1, 1:]).sum(1) / np.linalg.norm(b[1:, 1:], axis=1)
block = table.filter(layer=0, block="ffn")
assert (block["position"] == np.arange(T)).all() and np.isnan(block["new_step"][0])
assert np.allclose(block["new_step"][1:], step / np.linalg.norm(b[:-1, 1:], axis=1), atol=1e-6)
assert np.allclose(block["change"], np.linalg.norm(unit, axis=1), rtol=1e-5)

# a row belongs to the part of the token that it predicts
for df in (exact, block):
    assert [df["part"][x].unique().to_list() for x in rows.values()] == [[k] for k in rows]
assert parts(np.array([1, 7, 2, 7, 3, 8, 4, 8]), 7, 8).tolist() == [0, 0, 0, 1, 1, 2, 2, 2]
assert parts(np.array([1, 7, 2]), 7, 8).tolist() == [0, 1, 1], "the thinking is not finished"
assert parts(np.array([1, 8, 2]), 7, 8).tolist() == [0, 0, 0], "no <think>"
assert parts(np.array([1, 8, 2]), -1, -1).tolist() == [0, 0, 0], "not in the vocabulary"

# the common direction and the summary only look at the thinking
inside = unit[rows["thinking"]]
constant = (inside.mean(0) ** 2).sum() / (inside**2).sum(1).mean()
assert np.allclose(block["constant"][rows["thinking"]], constant, rtol=1e-5)
assert block["constant"].null_count() == T - len(inside)
third = directions.filter(layer=0, step=3).to_dicts()[0]
part = np.arange(250) * STEPS // 250 == 3
assert third["tokens"] == part.sum() and np.allclose(third["mean"], inside[part].mean(0), atol=1e-6)
assert len(directions) == directions["layer"].n_unique() * STEPS
means = thinking_means(table)
row = means.filter(layer=0, block="ffn").to_dicts()[0]
assert np.isclose(row["share"], 1, rtol=1e-3)
assert np.isclose(row["change"], np.linalg.norm(inside, axis=1).mean(), rtol=1e-5)

# KL against its definition, with two different output matrices, both as they are in the file
# (for a GPU) and unpacked
likely = np.maximum(np.exp(p), np.exp(q)) > 0.01
wanted = {
    "kl": (np.exp(q) * (q - p)).sum(1),
    "base_entropy": -(np.exp(p) * p).sum(1),
    "new_entropy": -(np.exp(q) * q).sum(1),
    "base_logp": p[np.arange(T - 1), token[1:]],  # row i predicts token i + 1
    "new_logp": q[np.arange(T - 1), token[1:]],
    "base_end_logp": p[:, END],
    "new_end_logp": q[:, END],
}
kinds = [likely, likely & (q - p > np.log(2)), likely & (q - p < -np.log(2))]
right = [[x[part].sum(0) for part in rows.values()] for x in kinds]
for out, *_, (found, shift) in (
    (exact, table, directions, used, (counts, moved)),
    differences(base, new, packed, 8, THINK, END),
):
    for name, x in wanted.items():
        assert np.allclose(out[name][: len(x)], x, atol=1e-5), name
    assert out["base_logp"][-1] is None and out["kl"].min() >= 0
    assert (found == right).all() and (found.sum((1, 2)) > 0).all()
    assert np.allclose(shift, [(q - p)[part].mean(0) for part in rows.values()], atol=1e-5)

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)
    # the header of a model file, read the short way and the way of the library
    text = [f"\u0120{i}" for i in range(V)]
    text[THINK], text[END] = "<think>", "</think>"
    for name, x in zip("ab", packed):
        writer = GGUFWriter(folder / f"{name}.gguf", "test")
        writer.add_expert_count(8)
        writer.add_array("tokenizer.ggml.tokens", text)
        writer.add_array("tokenizer.ggml.token_type", [1] * V)
        writer.add_tensor("output.weight", x, raw_dtype=GGMLQuantizationType.Q6_K)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
    path = folder / "a.gguf"
    fields = [{k: f.contents() for k, f in m(path).fields.items()} for m in (GGUFReader, Model)]
    assert fields[0] == fields[1] and len(fields[0]) > 5
    head, words, experts = read_model(path)
    assert words == text and experts == 8
    assert (np.asarray(head) == (packed if head.dtype == "u1" else heads)[0]).all()

    # the output files, from two texts of different length
    for name, x in (("base", base), ("new", new)):
        (folder / name).mkdir()
        for file, n in (("one", T), ("two", 100)):  # the second text ends while thinking
            names = [k for k in x.dtype.names if k not in ("token", "top_lp")]
            cap = np.empty(n, [("token", "<i4"), ("top_id", "<i4", 1), ("top_lp", "<f4", 1)]
                           + [(k, x.dtype[k].base, x.dtype[k].shape) for k in names])  # fmt: skip
            for k in x.dtype.names:
                cap[k] = x[k][:n]
            cap["top_id"] = 5
            kinds = [(k, x.dtype[k].shape[0], x.dtype[k].base == "f4") for k in names]
            kinds = np.array(kinds, [("name", "S64"), ("width", "<i4"), ("sketch", "<i4")])
            header = np.array([0x50414351, 3, 1, len(kinds), 0], "<i4")
            (folder / name / f"{file}.cap").write_bytes(
                header.tobytes() + kinds.tobytes() + cap.tobytes()
            )
    models = [str(folder / f"{x}.gguf") for x in "ab"]
    sys.argv = ["diff.py", *models, *(str(folder / x) for x in ("base", "new", "out"))]
    main()
    files = {x.stem: pl.read_parquet(x) for x in (folder / "out").iterdir()}
    assert sorted(files) == [
        "directions",
        "experts",
        "layers",
        "summary",
        "texts",
        "tokens",
        "vocab",
    ]
    hashes = [hashlib.sha256(token[:n].astype("<i4").tobytes()).hexdigest() for n in (T, 100)]
    assert files["texts"].rows() == [("one", T, hashes[0]), ("two", 100, hashes[1])]
    assert files["layers"]["text"].unique(maintain_order=True).to_list() == ["one", "two"]
    assert files["layers"].filter(text="one").drop("text").equals(table)
    assert files["summary"].filter(text="one").drop("text").equals(means)
    assert files["summary"]["text"].unique(maintain_order=True).to_list() == ["one", "two"]
    assert len(files["layers"]) == 5 * (T + 100) and len(files["tokens"]) == T + 100
    assert set(files["tokens"].filter(text="two")["part"]) == {"prompt", "thinking"}
    vocab = files["vocab"]
    assert vocab.select("text", "part", "token").is_unique().all() and vocab["seen"].min() == 1
    row = vocab.filter(text="one", part="thinking").sort("seen")[-1].to_dicts()[0]
    assert [row[k] for k in ("seen", "up", "down")] == counts[:, 1, row["token"]].tolist()
    assert row["piece"] == text[row["token"]]
    assert vocab.filter(text="one")["up"].sum() == counts[1].sum()

    # one other token id in one of the two files, the last record of the second text
    changed = bytearray((folder / "new" / "two.cap").read_bytes())
    changed[-cap.dtype.itemsize] ^= 1
    (folder / "new" / "two.cap").write_bytes(changed)
    try:
        main()
        raise AssertionError("different tokens were compared")
    except SystemExit as stop:
        assert str(stop).startswith("two: the models read different tokens") and hashes[1] in str(
            stop
        )

assert split(np.array([1, 2, 3, 4]), np.array([1, 2, 9])) == 2
assert split(np.array([1, 2, 3]), np.array([1, 2])) is None

print("ok")
