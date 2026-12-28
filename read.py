"""python3 read.py out.cap writes out.parquet, one row per token, and prints a sanity check."""
import sys
from pathlib import Path

import numpy as np
import polars as pl


def load(path):
    magic, version, K, n = np.fromfile(path, "<i4", 4).tolist()
    assert (magic, version) == (0x50414351, 2), "not a version 2 capture file"
    taps = np.fromfile(path, [("name", "S64"), ("width", "<i4")], n, offset=16)
    dt = np.dtype([("token", "<i4"), ("top_id", "<i4", K), ("top_lp", "<f4", K),
                   *((t["name"].decode(), "<f2", int(t["width"])) for t in taps)])
    return pl.DataFrame(np.memmap(path, dt, "r", 16 + taps.nbytes))


def check(df):
    for s in df:
        if bad := np.sum(~np.isfinite(s.to_numpy())):
            print(f"{s.name}: {bad} non-finite values")
    top_id, top_lp, token = (df[c].to_numpy() for c in ("top_id", "top_lp", "token"))
    hit = top_id[:-1] == token[1:, None]
    print(f"next token in top-20: {hit.any(1).mean():.1%}, median top-1 prob {np.median(np.exp(top_lp[:, 0])):.3f}")


if __name__ == "__main__":
    path = Path(sys.argv[1])
    df = load(path)
    out = path.with_suffix(".parquet")
    df.write_parquet(out)
    print(f"{len(df)} tokens -> {out}")
    check(df)
