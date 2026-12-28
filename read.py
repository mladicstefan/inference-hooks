"""Read a .cap file written by capture.cpp. python3 read.py out.cap prints a sanity check."""
import sys

import numpy as np


def load(path):
    """-> (records, residual layer ids). records is a memmap; a truncated file raises ValueError."""
    h = np.fromfile(path, "<i4", 16)
    assert h[0] == 0x50414351 and h[1] == 1, "not a capture file"
    _, _, E, L, K, R, size, _ = map(int, h[:8])
    dt = np.dtype([("token", "<i4"), ("top_id", "<i4", (K,)), ("top_lp", "<f4", (K,)),
                   ("norm", "<f4", (3, L)),      # [attn, ffn, resid][layer]
                   ("resid", "<f2", (R, E))])    # [slot][n_embd], slot -> layer id below
    assert dt.itemsize == size
    return np.memmap(path, dt, "r", 64), h[8:8 + R].tolist()


if __name__ == "__main__":
    r, layers = load(sys.argv[1])
    n = np.linalg.norm(r["resid"].astype("f4"), axis=2)
    want = r["norm"][:, 2, layers]
    hit = r["top_id"][:-1] == r["token"][1:, None]
    print(f"{len(r)} tokens, {r.dtype.itemsize} B/token, residual layers {layers}")
    print(f"stored residual vs stored norm: max rel diff {np.max(np.abs(n - want) / want):.1e} (float16 rounding, expect < 1e-3)")
    print(f"non-finite: resid {np.sum(~np.isfinite(r['resid']))}, norms {np.sum(~np.isfinite(r['norm']))}")
    print(f"next token in top-20: {hit.any(1).mean():.1%}, median top-1 prob {np.median(np.exp(r['top_lp'][:, 0])):.3f}")
