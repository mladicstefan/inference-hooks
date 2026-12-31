import sys
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
import weights
from gguf import GGML_QUANT_SIZES, GGMLQuantizationType, GGUFWriter
from gguf.quants import dequantize

rng = np.random.default_rng(0)


def random_blocks(kind, rows, blocks):
    return rng.integers(0, 256, (rows, blocks * GGML_QUANT_SIZES[kind][1]), dtype="u1")


assert len(weights.UNPACKERS) > 20
for kind in weights.UNPACKERS:
    raw = random_blocks(kind, 64, 4)
    with np.errstate(invalid="ignore"):  # some random scales are infinite
        want = dequantize(raw, kind)
    got = np.asarray(weights.unpack(raw, kind))
    exact = (want.view("u4") == got.view("u4")) | (np.isnan(want) & np.isnan(got))
    assert exact.all() and got.dtype == "f4", kind.name


def plain(x, y):
    x, y = x.astype("f8"), y.astype("f8")
    d, (m, n) = y - x, x.shape
    size, power = (d**2).sum(), np.linalg.svd(d, compute_uv=False) ** 2
    return {
        "change": np.sqrt(size / (x**2).sum()),
        "cosine": (x * y).sum() / np.sqrt((x**2).sum() * (y**2).sum()),
        "sign_flips": (np.sign(x) != np.sign(y)).mean(),
        "stable_rank": size / power[0],
        "noise_rank": m * n / (np.sqrt(m) + np.sqrt(n)) ** 2,
        "top10": power[:10].sum() / size,
    }


base = {
    "blk.0.tall": rng.standard_normal((300, 40), "f4"),
    "blk.1.wide": rng.standard_normal((40, 300), "f4"),
    "few": rng.standard_normal((4, 300), "f4"),
    "row": rng.standard_normal((1, 300), "f4"),
    "vector": rng.standard_normal(300, "f4"),
    "images": rng.standard_normal((5, 3, 8, 8), "f4"),
    "blk.0.tuned": rng.standard_normal((200, 300), "f4"),
    "blk.0.rounded": rng.standard_normal((200, 300), "f4"),
    "equal": rng.standard_normal((30, 40), "f4"),
    "blk.12.experts": rng.standard_normal((7, 20, 40), "f4"),
}
new = {k: x + 1e-3 * rng.standard_normal(x.shape, "f4") for k, x in base.items()}
new["blk.0.tuned"] += np.outer(rng.standard_normal(200), rng.standard_normal(300)).astype("f4")
new["equal"] = base["equal"]
new["blk.12.experts"][3] = base["blk.12.experts"][3]
quant = GGMLQuantizationType.Q8_0
# a small finite scale in front of the 32 weights of every block
blocks = [random_blocks(quant, 64, 2) for _ in "ab"]
for raw in blocks:
    raw.reshape(-1, 34)[:, :2] = np.frombuffer(np.float16(0.01).tobytes(), "u1")

weights.PIECE = 1600  # the tall matrix takes several pieces, and two experts fit in one
with tempfile.TemporaryDirectory() as folder:
    for name, tensors, raw in (("a", base, blocks[0]), ("b", new, blocks[1])):
        writer = GGUFWriter(f"{folder}/{name}-00001-of-00001.gguf", "test")
        for key, x in tensors.items():
            writer.add_tensor(key, x)
        writer.add_tensor("quantized", raw, raw_dtype=quant)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
    Path(f"{folder}/a-clean-00001-of-00001.gguf").write_text("another model")
    paths = [f"{folder}/{name}-00001-of-00001.gguf" for name in "ab"]
    sys.argv = ["weights.py", *paths, f"{folder}/out.parquet"]
    weights.main()
    df = pl.read_parquet(f"{folder}/out.parquet")

base["quantized"], new["quantized"] = (dequantize(raw, quant) for raw in blocks)
assert df["tensor"].unique(maintain_order=True).to_list() == list(base)
assert df.filter(tensor="blk.12.experts")["expert"].to_list() == list(range(7))
assert df["layer"].drop_nulls().unique().sort().to_list() == [0, 1, 12]
assert df.filter("same")["tensor"].to_list() == ["equal"]
tuned, rounded = (
    df.row(by_predicate=pl.col("tensor") == f"blk.0.{t}", named=True) for t in ("tuned", "rounded")
)
assert np.isclose(tuned["stable_rank"], 1, atol=1e-3), "fine-tuning changes few directions"
assert np.isclose(rounded["stable_rank"], rounded["noise_rank"], rtol=0.1), "rounding, almost all"
for row in df.filter(~pl.col("same")).iter_rows(named=True):
    x, y = (m[row["tensor"]] for m in (base, new))
    if row["expert"] is not None:
        x, y = x[row["expert"]], y[row["expert"]]
    assert row["weights"] == x.size
    want = plain(x.reshape(len(x), -1), y.reshape(len(y), -1)) if (x != y).any() else {"change": 0}
    if row["tensor"] in ("vector", "images"):
        assert row["stable_rank"] is None
        want = {k: want[k] for k in ("change", "cosine", "sign_flips")}
    for key, value in want.items():
        assert np.isclose(row[key], value, rtol=1e-5, atol=0), (row["tensor"], key, row[key], value)
print("ok")
