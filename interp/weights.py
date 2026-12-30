"""uv run interp/weights.py BASE.gguf NEW.gguf out.parquet

Compares the weights of two models of the same shape, one row per matrix. Every expert is a matrix.
The weights are all known, so nothing here is a sample and no number has an interval.

shortcut: numpy unpacks the IQ types slowly, about 30 seconds per expert tensor of Qwen4 35B. Use
ggml's own to_float when comparing two quants of one model becomes a habit.
"""

import os
import re
import sys
from pathlib import Path

os.environ.setdefault(
    "OPENBLAS_NUM_THREADS", "4"
)  # with all 16 the eigenvalues take 20 times longer
import numpy as np
import polars as pl
from gguf import GGUFReader
from gguf.quants import dequantize


def tensors(path):
    """All tensors with their file, also those in the other parts of a split model."""
    parts = sorted(Path(path).parent.glob(re.sub(r"-00001-of-", "-*-of-", Path(path).name)))
    return {t.name: (p, t) for p in parts for t in GGUFReader(p).tensors}


def same(a, b, step=4096):
    return a.shape == b.shape and all(
        np.array_equal(a[i : i + step], b[i : i + step]) for i in range(0, len(a), step)
    )


def matrix_stats(a, b):
    a, b = a.astype("f8"), b.astype("f8")
    d = b - a
    size = (d**2).sum()
    out = {
        "change": np.sqrt(size / (a**2).sum()),
        "cosine": (a * b).sum() / np.sqrt((a**2).sum() * (b**2).sum()),
        "sign_flips": np.mean(np.sign(a) != np.sign(b)),
    }
    if d.ndim == 2 and size:
        m, n = d.shape
        power = np.linalg.eigvalsh(d @ d.T if m < n else d.T @ d)[::-1]  # squared singular values
        # how many directions the change has. Fine-tuning gives few, rounding gives almost as many
        # as pure noise of the same shape, which has noise_rank
        out["stable_rank"] = size / power[0]
        out["noise_rank"] = m * n / (np.sqrt(m) + np.sqrt(n)) ** 2
        out["top10"] = power[:10].sum() / size  # part of the change in its 10 main directions
    return out


def compare(base, new):
    (path, a), (other, b) = base, new
    layer = re.match(r"blk\.(\d+)\.", a.name)
    row = {
        "tensor": a.name,
        "layer": int(layer[1]) if layer else None,
        "expert": None,
        "base_type": a.tensor_type.name,
        "new_type": b.tensor_type.name,
        "weights": int(a.n_elements),
        "same": path.samefile(other) or (a.tensor_type == b.tensor_type and same(a.data, b.data)),
    }
    if row["same"]:
        return [row]
    x, y = (dequantize(t.data, t.tensor_type) for t in (a, b))
    if x.ndim < 3:
        return [row | matrix_stats(x, y)]
    return [
        row | {"expert": i, "weights": x[i].size} | matrix_stats(x[i], y[i]) for i in range(len(x))
    ]


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    base, new = map(tensors, sys.argv[1:3])
    only = base.keys() ^ new.keys()
    shapes = [
        n for n in base.keys() & new.keys() if tuple(base[n][1].shape) != tuple(new[n][1].shape)
    ]
    if only or shapes:
        sys.exit(f"the models have different tensors, such as {[*only, *shapes][:3]}")
    rows = []
    for name in base:
        rows += compare(base[name], new[name])
        if not rows[-1]["same"]:
            print(name, f"change {rows[-1]['change']:.3f}", flush=True)
    df = pl.DataFrame(rows, infer_schema_length=None)
    df.write_parquet(sys.argv[3])
    kept = df.filter("same")
    print(
        f"{len(kept)} of {len(base)} tensors are identical, "
        f"{kept['weights'].sum() / df['weights'].sum():.1%} of all weights -> {sys.argv[3]}"
    )


if __name__ == "__main__":
    main()
