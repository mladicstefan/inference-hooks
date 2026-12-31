"""Writes a Parquet file next to the input.

uv run interp/read.py out.cap        one row per token, and prints a sanity check
uv run interp/read.py answers.jsonl  one row per answer, for the output of loops.py and settled.py
"""

import hashlib
import struct
import sys
from pathlib import Path

import numpy as np
import polars as pl
from gguf import GGUFReader, GGUFValueType


class Model(GGUFReader):
    """GGUFReader makes several memory maps for every word of the vocabulary, which takes 10 s."""

    def _get_field_parts(self, offs, raw_type):
        if raw_type != GGUFValueType.ARRAY:
            return super()._get_field_parts(offs, raw_type)
        data = self.data.view(np.ndarray)
        kind, count = struct.unpack_from("<IQ", data, offs)
        parts, at = [], offs + 12
        if kind == GGUFValueType.STRING:
            for _ in range(count):
                (size,) = struct.unpack_from("<Q", data, at)
                parts.append(data[at + 8 : at + 8 + size])
                at += 8 + size
        else:
            parts.append(np.frombuffer(data, self.gguf_scalar_to_np[kind], count, at))
            at += parts[0].nbytes
        return at - offs, parts, list(range(len(parts))), [raw_type, GGUFValueType(kind)]


def sha256(ids):
    """Two texts are the same if this hash of their token ids is the same."""
    return hashlib.sha256(np.asarray(ids, "<i4").tobytes()).hexdigest()


def records(path):
    """The position of the first token and one record per token, which stays on the disk. A sketched
    tensor holds its exact length, then 64 sums (see taps.cpp)."""
    magic, version, K, n, first = np.fromfile(path, "<i4", 5).tolist()
    assert (magic, version) == (0x50414351, 3), "not a version 3 capture file"
    taps = np.fromfile(path, [("name", "S64"), ("width", "<i4"), ("sketch", "<i4")], n, offset=20)
    dt = np.dtype(
        [
            ("token", "<i4"),
            ("top_id", "<i4", K),
            ("top_lp", "<f4", K),
            *((t["name"].decode(), "<f4" if t["sketch"] else "<f2", int(t["width"])) for t in taps),
        ]
    )
    return first, np.memmap(path, dt, "r", 20 + taps.nbytes)


def load(path):
    first, rows = records(path)
    return pl.DataFrame(rows).with_row_index("position", first)


def check(df):
    for s in df:
        if bad := np.sum(~np.isfinite(s.to_numpy())):
            print(f"{s.name}: {bad} non-finite values")
    top_id, top_lp, token = (df[c].to_numpy() for c in ("top_id", "top_lp", "token"))
    hit = top_id[:-1] == token[1:, None]
    print(
        f"next token in top-20: {hit.any(1).mean():.1%}, "
        f"median top-1 prob {np.median(np.exp(top_lp[:, 0])):.3f}"
    )


if __name__ == "__main__":
    path = Path(sys.argv[1])
    answers = path.suffix == ".jsonl"
    df = pl.read_ndjson(path, infer_schema_length=None) if answers else load(path)
    out = path.with_suffix(".parquet")
    df.write_parquet(out)
    print(f"{len(df)} {'answers' if answers else 'tokens'} -> {out}")
    if not answers:
        check(df)
