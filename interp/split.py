"""uv run interp/split.py MODEL.gguf IDS_DIR BASE_DIR NEW_DIR out.parquet

Finds where two models that answer the same prompt on their own first write a different token. Every
x.cap in BASE_DIR is compared with the x.cap in NEW_DIR, both made from the prompt IDS_DIR/x.txt by
`capture ... result_norm -n N`. "split" counts from the first token of the prompt.
"""

import sys
from pathlib import Path

import numpy as np
import polars as pl
from read import Model, load


def split(a, b):
    """The first place where the tokens differ, or None if one text contains the other."""
    n = min(len(a), len(b))
    different = np.flatnonzero(a[:n] != b[:n])
    return int(different[0]) if len(different) else None


def chance(df, row, token):
    hit = df["top_id"][row].to_numpy() == token
    return float(np.exp(df["top_lp"][row].to_numpy()[hit][0])) if hit.any() else 0.0


def main():
    if len(sys.argv) != 6:
        sys.exit(__doc__)
    text = Model(sys.argv[1]).fields["tokenizer.ggml.tokens"].contents()
    rows = []
    for path in sorted(Path(sys.argv[3]).glob("*.cap")):
        if not (other := Path(sys.argv[4]) / path.name).exists():
            continue
        base, new = load(path), load(other)
        at = split(base["token"].to_numpy(), new["token"].to_numpy())
        prompt = len((Path(sys.argv[2]) / f"{path.stem}.txt").read_text().split())
        row = {"text": path.stem, "prompt": prompt}
        row |= {"base_tokens": len(base), "new_tokens": len(new), "split": at}
        if at:
            x, y = base["token"][at], new["token"][at]
            row |= {"base_piece": text[x], "new_piece": text[y]}
            # record at - 1 predicts token `at`
            row |= {f"base_{k}": chance(base, at - 1, t) for k, t in (("own", x), ("other", y))}
            row |= {f"new_{k}": chance(new, at - 1, t) for k, t in (("own", y), ("other", x))}
        rows.append(row)
    if not rows:
        sys.exit("no .cap file with the same name in both folders")
    df = pl.DataFrame(rows, infer_schema_length=None)
    df.write_parquet(sys.argv[5])
    with pl.Config(tbl_rows=-1, tbl_cols=-1):
        print(df)


if __name__ == "__main__":
    main()
