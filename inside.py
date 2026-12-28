"""python3 inside.py loops.jsonl model.gguf TENSOR[,TENSOR...] [capture options]

Replays every answer that loops.py marked as a loop and compares the copies of the repeated block.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from loops import REPEATS, longest_run
from read import load

COPIES = 8  # rows to print


def token_loop(ids):
    """(start, period, copies) of the block of tokens that repeats for longest."""
    p = max(range(1, len(ids) // REPEATS + 1), key=lambda p: longest_run(ids, p)[1])
    start, run = longest_run(ids, p)
    return start, p, (run + p) / p


def signals(cap, a, b):
    """Top-1 probability, entropy of the top 20 in nats, and the chance of sampling tokens a to b exactly, at temperature 1."""
    lp, ids = cap["top_lp"][a - 1:b - 1], cap["top_id"][a - 1:b - 1]  # row i predicts token i + 1
    hit = ids == cap["token"][a:b, None]
    logp = np.where(hit.any(1), (lp * hit).sum(1), lp[:, -1])  # a token outside the top 20 is at most as likely as the 20th
    return np.exp(lp[:, 0]).mean(), -(np.exp(lp) * lp).sum(1).mean(), np.exp(logp.sum())


def similarity(x, a, b, p, mean):
    """Mean cosine between each row and the row one block earlier, after subtracting the mean row before the loop."""
    u, v = x[a:b].astype("f4") - mean, x[a - p:b - p].astype("f4") - mean
    return ((u * v).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(v, axis=1)).mean()


def report(cap, names, prompt):
    start, p, copies = token_loop(cap["token"][prompt:])
    print(f"the loop starts at answer token {start}: a block of {p} tokens, {copies:.1f} copies")
    start += prompt
    print(f"{'':8}{'top-1 prob':>12}{'entropy20':>11}{'chance':>9}" + "".join(f"{n:>14}" for n in names))
    mean = {n: cap[n][prompt:start].astype("f4").mean(0) for n in names}
    for c in range(min(int(copies), COPIES) + 1):
        a, b = (prompt, start) if c == 0 else (start + (c - 1) * p, start + c * p)
        prob, entropy, chance = signals(cap, a, b)
        print(f"{f'copy {c}' if c else 'before':8}{prob:12.3f}{entropy:11.3f}" + (f"{chance:9.1%}" if c else f"{'':9}")
              + "".join(f"{similarity(cap[n], a, b, p, mean[n]):14.3f}" for n in names if c > 1))


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    path, model, tensors, *options = sys.argv[1:]
    capture = Path(__file__).with_name("capture")
    if not capture.exists():
        sys.exit("build capture first, with build.sh")
    rows = [r for r in map(json.loads, open(path)) if r["end"] == "loop"]
    print(f"{len(rows)} answers looped in {path}")
    for row in rows:
        out = Path(path).with_suffix(f".{row['task'].replace(' ', '-')}-{row['i']}.cap")
        ids = out.with_suffix(".ids")
        ids.write_text(json.dumps(row["tokens"]))
        print(f"\n{row['task']} {row['i']}, saved in {out}")
        if subprocess.run([capture, model, ids, out, tensors, *options]).returncode:
            sys.exit("capture stopped, see the error above")
        df = load(out)
        report({c: df[c].to_numpy() for c in df.columns}, tensors.split(","), row["prompt_tokens"])


if __name__ == "__main__":
    main()
