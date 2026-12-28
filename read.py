"""python3 read.py out.cap writes out.parquet, one row per token, and prints a sanity check."""
import sys
from pathlib import Path

import numpy as np
import polars as pl


def load(path):
    magic, version, E, L, K, R, size, _, *layers = np.fromfile(path, "<i4", 16).tolist()
    assert (magic, version) == (0x50414351, 1), "not a capture file"
    dt = np.dtype([("token", "<i4"), ("top_id", "<i4", K), ("top_lp", "<f4", K),
                   ("norm_attn", "<f4", L), ("norm_ffn", "<f4", L), ("norm_resid", "<f4", L),
                   *((f"resid_{il}", "<f2", E) for il in layers[:R])])
    assert dt.itemsize == size
    return pl.DataFrame(np.memmap(path, dt, "r", 64))


def check(df):
    c = {s.name: s.to_numpy() for s in df}
    for name, x in c.items():
        if bad := np.sum(~np.isfinite(x)):
            print(f"{name}: {bad} non-finite values")
        if name.startswith("resid_"):
            want = c["norm_resid"][:, int(name.removeprefix("resid_"))]
            diff = np.max(np.abs(np.linalg.norm(x.astype("f4"), axis=1) - want) / want)
            print(f"{name}: max rel diff to norm_resid {diff:.1e} (float16 rounding, expect < 1e-3)")
    hit = c["top_id"][:-1] == c["token"][1:, None]
    print(f"next token in top-20: {hit.any(1).mean():.1%}, median top-1 prob {np.median(np.exp(c['top_lp'][:, 0])):.3f}")


if __name__ == "__main__":
    path = Path(sys.argv[1])
    df = load(path)
    out = path.with_suffix(".parquet")
    df.write_parquet(out)
    print(f"{len(df)} tokens -> {out}")
    check(df)
