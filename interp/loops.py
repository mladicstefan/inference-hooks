"""uv run interp/loops.py http://localhost:8080 out.jsonl measures how often the model behind a
llama-server loops.

The seven tasks follow LoopBench (Duan et al., arXiv:2601.05693), whose data is not published.
Greedy decoding is the default because models loop most at low temperature (Pipis et al.,
arXiv:2512.12895). That paper gives each answer 30K tokens. A small limit cuts answers off before
they loop.
"""

import argparse
import json
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

import numpy as np

RULES = (
    "Work step by step. Do not skip a step or leave out an intermediate quantity, "
    "and show how each digit or step is derived.\n\n"
)
DIGITS = 200  # far below SPAN, so a correct answer cannot count as a loop
REPEATS, SPAN = 4, 500


def long_period(rng, _):
    while True:
        d = rng.randrange(10007, 99991, 2)
        if d % 5 and all(pow(10, k, d) != 1 for k in range(1, SPAN)):
            return d


TASKS = {
    "square root": (
        lambda r, i: r.randrange(10**7, 10**8) * 10 + 7,  # no square ends in 7
        (
            f"Compute the square root of {{x}} with the digit-by-digit algorithm to {DIGITS} "
            "decimal digits. Show the trial digit and the remainder at every step."
        ),
    ),
    "long division": (
        long_period,
        (
            f"Compute 1 / {{x}} by long division to {DIGITS} decimal digits. "
            "Record the remainder and the next quotient digit at every step."
        ),
    ),
    "newton": (
        lambda r, i: r.randrange(10**8, 10**9),
        (
            f"Use Newton's method to compute the fifth root of {{x}} to {DIGITS} decimal digits, "
            "starting from x0 = 50. Show how every iterate is derived."
        ),
    ),
    "hanoi": (
        lambda r, i: 8 + i,
        (
            "Solve the Tower of Hanoi with {x} disks, moving them from rod A to rod C with rod B "
            "as the spare. List every move of the shortest solution."
        ),
    ),
    "truth tellers": (
        lambda r, i: 12 + i,
        (
            "{x} people C1 to C{x} stand in a circle. Each is a truth-teller or a liar. Every "
            "person Ci says: exactly two of the next three people are lying. Find every assignment "
            "that is consistent with all statements, and verify each one."
        ),
    ),
    "logicians": (
        lambda r, i: 10 + i,
        (
            "Sixteen perfect logicians L1 to L16 stand in a 4 x 4 grid. Each has a hidden integer "
            "from 1 to 20, all distinct, and sees only the other numbers in their own row and "
            "column. They are told that every row, column and main diagonal sums to 50 and that "
            "the four corners are prime. Each round, everyone says whether they know their number. "
            "Nobody does until round {x}, when L1 does. Find the grid and explain how L1 knew."
        ),
    ),
    # has no solution: each move changes the sum by 1, so every path
    # crosses a blocked multiple of 3, as in the paper's example
    "path": (
        lambda r, i: 6 + i,
        (
            "On the 4-dimensional grid of integer points with coordinates from 0 to {x}, a move "
            "changes one coordinate by 1. Points whose coordinates sum to a multiple of 3 are "
            "blocked, except the start (0,0,0,0) and the goal ({x},{x},{x},{x}). Find a shortest "
            "path from the start to the goal."
        ),
    ),
}


def make_prompt(task, i):
    draw, text = TASKS[task]
    return RULES + text.format(x=draw(random.Random(f"{task} {i}"), i))


def longest_run(s, p):
    breaks = np.flatnonzero(np.r_[True, s[:-p] != s[p:], True])
    run = np.diff(breaks) - 1
    i = run.argmax()
    return int(breaks[i]), int(run[i])


def find_loop(text):
    s = np.frombuffer(text.encode("utf-32-le"), "<u4")
    for p in range(1, len(s) // REPEATS + 1):
        need = max(SPAN, REPEATS * p) - p
        # a run this long covers three samples in a row, and most periods have no three that match
        hit = s[: -p : need // 3] == s[p :: need // 3]
        if not (hit[:-2] & hit[1:-1] & hit[2:]).any():
            continue
        start, run = longest_run(s, p)
        if run >= need:
            return start, p
    return None


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("-n", type=int, default=10, help="prompts per task")
    ap.add_argument("-temp", type=float, default=0)
    ap.add_argument("-max", type=int, default=32768, help="tokens per answer")
    ap.add_argument("-parallel", type=int, default=4, help="the server's slot count")
    a = ap.parse_args()
    a.url = a.url.rstrip("/")
    try:
        with urlopen(a.url + "/props") as r:
            slot = json.load(r)["default_generation_settings"]["n_ctx"]
    except OSError as e:
        sys.exit(f"no answer from {a.url}: {e}. Is llama-server running and the model loaded?")
    if slot < a.max + 256:
        sys.exit(
            f"each server slot holds {slot} tokens, -max {a.max} needs {a.max + 256}: "
            "raise -c or lower -max"
        )

    def post(path, **body):
        with urlopen(
            Request(a.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        ) as r:
            return json.load(r)

    def tokenize(text, special):
        return post("/tokenize", content=text, add_special=special)["tokens"]

    def run(job):
        task, i = job
        messages = [{"role": "user", "content": make_prompt(task, i)}]
        ids = tokenize(post("/apply-template", messages=messages)["prompt"], True)
        r = post(
            "/completion",
            prompt=ids,
            n_predict=a.max,
            temperature=a.temp,
            seed=i,
            return_tokens=True,
        )
        loop = find_loop(r["content"])
        onset = loop and len(ids) + len(tokenize(r["content"][: loop[0]], False))
        end = "loop" if loop else "finished" if r["stop_type"] == "eos" else "cut off"
        return {
            "task": task,
            "i": i,
            "end": end,
            "prompt_tokens": len(ids),
            "loop_token": onset,
            "tokens": ids + r["tokens"],
            "text": r["content"],
        }

    jobs = [(task, i) for i in range(a.n) for task in TASKS]
    count = Counter()
    with open(a.out, "w") as f, ThreadPoolExecutor(a.parallel) as pool:
        for row in pool.map(run, jobs):
            print(json.dumps(row), file=f, flush=True)
            count[row["task"], row["end"]] += 1
            print(f"{row['task']} {row['i']}: {row['end']}", flush=True)
    ends = ("loop", "cut off", "finished")
    print(f"{'task':15}" + "".join(f"{e:>10}" for e in ends))
    for task in TASKS:
        print(f"{task:15}" + "".join(f"{count[task, e]:10}" for e in ends))
    print(f"{'all':15}" + "".join(f"{sum(count[t, e] for t in TASKS):10}" for e in ends))


if __name__ == "__main__":
    main()
