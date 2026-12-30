"""uv run interp/test_batch.py model.gguf [capture options]

Captures four texts at once and one by one, and checks that every text got its own activations.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from read import load

capture = Path(__file__).parents[1] / "build/capture"
model, *options = sys.argv[1:]
LENGTHS, NEW = (150, 40, 97, 210), 20

with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)

    def run(names, folder):
        (tmp / folder).mkdir(exist_ok=True)
        ids = ",".join(f"{tmp}/{n}.txt" for n in names)
        caps = [f"{tmp}/{folder}/{n}.cap" for n in names]
        command = [capture, model, ids, ",".join(caps), "all", "-ub", "128", "-n", str(NEW)]
        subprocess.run([*command, *options], check=True, stdout=subprocess.DEVNULL)
        return [load(c) for c in caps]

    names = list("abcd")
    for k, (name, n) in enumerate(zip(names, LENGTHS, strict=True)):
        (tmp / f"{name}.txt").write_text(
            " ".join(str(100 + (i + 50 * k) ** 2 % 977) for i in range(n))
        )
    together = run(names, "together")
    alone = [run([n], "alone")[0] for n in names]


def distance(a, b, column):
    a, b = (x[column].to_numpy().astype("f8") for x in (a, b))
    return np.median(np.linalg.norm(a - b, axis=1) / np.linalg.norm(a, axis=1))


columns = [c for c in alone[0].columns if c[-1].isdigit() or c == "result_norm"]
columns = [c for c in columns if not c.startswith(("top", "ffn_moe_topk"))]
worst = 0.0
for k, n in enumerate(LENGTHS):
    a, b = alone[k], together[k]
    assert a["token"][:n].equals(b["token"][:n]) and len(b) > n, f"text {k} has other tokens"
    same = a["token"][: len(b)] == b["token"][: len(a)]
    n = len(same) if same.all() else same.arg_min()  # greedy answers may split
    other = alone[(k + 1) % 4]
    m = min(n, len(other))
    for c in columns:
        own, wrong = distance(a[:n], b[:n], c), distance(a[:m], other[:m], c)
        worst = max(worst, own / wrong)
        # another batch size alone moves the numbers, in Qwen4 by up to a quarter of this distance
        assert own < wrong / 2, (
            f"text {k}, {c}: {own:.3f} from its own run, {wrong:.3f} from another text"
        )
print(f"ok, at most {worst:.1%} of the distance to another text")
