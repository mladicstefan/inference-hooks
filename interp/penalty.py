"""Makes the words that reopen the reasoning less likely, but only after the first warning.

uv run interp/penalty.py URL answers.jsonl out.jsonl
    continues every answer from its first warning
uv run interp/penalty.py URL answers.jsonl out.jsonl -always
    writes every answer again, with the penalty from the first token
uv run interp/penalty.py URL answers.jsonl out.jsonl -by 0
    the control: continues from the same points without a penalty

answers.jsonl is the output of settled.py, with "gold". An answer without a warning stays as it is.
A second run goes on where the first one stopped. The penalty and the 50 words are from Lotfi et
al., arXiv:2606.00206. They list each word with a leading space. This adds the word without one,
because a model often starts a line with "Wait".
"""

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from settled import warning

WORDS = """perhaps maybe wait Wait actually hold Hmm hmm Alternatively alternatively However however
instead Instead But but though although yet rather unless otherwise nonetheless nevertheless
regardless still anyway Or or either whether uncertain unsure possibly might could another different
reconsider rethink backtrack retry recheck revisit doubt confused wrong mistake error
incorrect""".split()


def label(answer, gold):
    # shortcut: at most two levels of braces inside the box, count braces if answers nest deeper
    boxes = re.findall(r"\\boxed\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}", answer)
    return (
        "unfinished"
        if not boxes
        else "right"
        if boxes[-1].strip().lstrip("0") == str(gold).lstrip("0")
        else "wrong"
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("url")
    ap.add_argument("answers", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("-always", action="store_true")
    ap.add_argument(
        "-by", type=float, default=2, help="how much to take off the logit of each word"
    )
    ap.add_argument(
        "-max", type=int, default=32768, help="tokens per answer, with the part before the warning"
    )
    ap.add_argument("-parallel", type=int, default=4, help="the server's slot count")
    ap.add_argument("-end", default="</think>", help="how the model closes its thinking")
    ap.add_argument(
        "-sampling",
        type=json.loads,
        default={},
        help='JSON for the server, for example {"temperature": 1, "top_k": 20}',
    )
    a = ap.parse_args()

    def post(path, **body):
        with urlopen(
            Request(
                a.url.rstrip("/") + path,
                json.dumps(body).encode(),
                {"Content-Type": "application/json"},
            )
        ) as r:
            return json.load(r)

    end = post("/tokenize", content=a.end, add_special=False)["tokens"]

    def judge(written, gold):
        stop = next(
            (i for i in range(len(written)) if written[i : i + len(end)] == end), len(written)
        )
        return {
            "label": label(post("/detokenize", tokens=written[stop:])["content"], gold),
            "thinking": stop,
        }

    ids = [
        post("/tokenize", content=w, add_special=False)["tokens"]
        for word in WORDS
        for w in (" " + word, word)
    ]
    # part of a longer word would hit other words too
    bias = [[i[0], -a.by] for i in ids if len(i) == 1]

    # samples of one problem share a prompt, so each answer needs its own seed
    def go_on(seed, row):
        start = row["prompt_tokens"]
        w = (0, "always") if a.always else warning(row["trials"])
        before = judge(row["tokens"][start:], row["gold"])
        new = {**row, **before, "from": w and w[0], "before": before}
        if w:
            keep = row["tokens"][: start + w[0]]
            r = post(
                "/completion",
                prompt=keep,
                n_predict=a.max - w[0],
                logit_bias=bias,
                return_tokens=True,
                seed=seed,
                **a.sampling,
            )
            new |= {
                "tokens": keep + r["tokens"],
                **judge(keep[start:] + r["tokens"], row["gold"]),
                "trials": [t for t in row["trials"] if t["token"] <= w[0]],
            }
        return new

    rows = [json.loads(line) for line in a.answers.open()]
    done = [json.loads(line) for line in a.out.open()] if a.out.exists() else []
    print(
        f"{len(bias)} tokens get {-a.by:g}, {len(done)} of {len(rows)} answers are done", flush=True
    )
    with a.out.open("a") as f, ThreadPoolExecutor(a.parallel) as pool:
        for new in pool.map(go_on, range(len(done), len(rows)), rows[len(done) :]):
            done.append(new)
            print(json.dumps(new), file=f, flush=True)
            print(
                f"from {new['from']}: {new['before']['label']}, {new['before']['thinking']} "
                f"-> {new['label']}, {new['thinking']}",
                flush=True,
            )

    hit = [r for r in done if r["from"] is not None]
    print(f"\n{'':32}{'right':>6}{'wrong':>6}{'unfinished':>12}{'mean thinking':>15}")
    for name, part in (
        ("all, before", [r["before"] for r in done]),
        ("all, with the penalty", done),
        ("continued ones, before", [r["before"] for r in hit]),
        ("continued ones, with the penalty", hit),
    ):
        n = [sum(r["label"] == x for r in part) for x in ("right", "wrong", "unfinished")]
        print(
            f"{name:32}{n[0]:6}{n[1]:6}{n[2]:12}"
            f"{sum(r['thinking'] for r in part) / max(1, len(part)):15,.0f}"
        )


if __name__ == "__main__":
    main()
