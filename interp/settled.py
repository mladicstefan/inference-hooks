"""Warns when a model keeps thinking although its answer has settled, or without getting to one.

uv run interp/settled.py URL -ask "question"
    warns while the model writes, needs a server with two slots (-np 2)
uv run interp/settled.py URL answers.jsonl out.jsonl
    replays saved answers and saves every trial answer

Every -every tokens it closes the thinking and lets the model write a trial answer on the side. The
original text goes on without it. The answer has settled when the last -k trial answers are equal
and the model was sure of each one. The model is stuck when it was not sure of any trial answer for
-stuck tokens. Trial answers and their confidence follow DEER (Yang et al., arXiv:2504.15895), equal
answers follow Liu and Wang (arXiv:2506.02536).
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from math import exp
from queue import Queue
from urllib.request import Request, urlopen


def settled(trials, k, sure):
    run, last = 0, None
    for t in trials:
        answer = t["answer"] if t["confidence"] >= sure else None
        run, last = run + 1 if answer == last else 1, answer
        if run >= k and last:
            return t
    return None


def stuck(trials, sure, tokens):
    last = 0
    for t in trials:
        if t["answer"] and t["confidence"] >= sure:
            last = t["token"]
        elif t["token"] - last >= tokens:
            return t
    return None


def warning(trials, k=3, sure=0.9, tokens=12288):
    found = [
        (t["token"], why)
        for t, why in (
            (settled(trials, k, sure), f"the same answer {k} times in a row"),
            (stuck(trials, sure, tokens), f"no sure answer in the last {tokens} tokens"),
        )
        if t
    ]
    return min(found, default=None)


def summary(rows, sure):
    total = sum(r["thinking"] for r in rows)
    print(f"{'k':>2}{'warned':>8}{'trial right':>13}{'tokens after the warning':>26}")
    for k in range(2, 7):
        hits = [(r, t) for r in rows if (t := settled(r["trials"], k, sure))]
        right = sum(t["answer"] == r["gold"] for r, t in hits)
        print(
            f"{k:2}{len(hits):8}{right:13}"
            f"{sum(r['thinking'] - t['token'] for r, t in hits) / total:26.0%}"
        )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("url")
    ap.add_argument("files", nargs="*", help="answers.jsonl out.jsonl")
    ap.add_argument("-ask")
    ap.add_argument("-every", type=int, default=512, help="tokens between trial answers")
    ap.add_argument("-k", type=int, default=3, help="equal trial answers in a row")
    ap.add_argument("-sure", type=float, default=0.9, help="lowest confidence that counts")
    ap.add_argument("-stuck", type=int, default=12288, help="tokens without a sure answer")
    ap.add_argument("-max", type=int, default=32768, help="tokens to think with -ask")
    ap.add_argument("-parallel", type=int, default=4, help="the server's slot count")
    ap.add_argument("-end", default="</think>", help="how the model closes its thinking")
    ap.add_argument(
        "-form",
        default="\n\nThe final answer is \\boxed{",
        help="how a trial answer starts, up to a closing brace",
    )
    a = ap.parse_args()
    if bool(a.ask) == bool(a.files) or len(a.files) not in (0, 2):
        ap.error("give -ask, or answers.jsonl and out.jsonl")
    a.url = a.url.rstrip("/")

    def post(path, **body):
        with urlopen(
            Request(a.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        ) as r:
            return json.load(r)

    def tokenize(text):
        return post("/tokenize", content=text, add_special=False)["tokens"]

    end, form = tokenize(a.end), tokenize("\n" + a.end + a.form)

    def closed(ids):
        return next((i for i in range(len(ids)) if ids[i : i + len(end)] == end), None)

    def trial(ids, slot, start):
        # shortcut: an answer ends at its first closing brace, so \frac{1}{2} is cut.
        # Count braces if answers are not numbers
        r = post(
            "/completion",
            prompt=ids + form,
            n_predict=32,
            temperature=0,
            stop=["}"],
            n_probs=1,
            id_slot=slot,
        )
        lp = [p["logprob"] for p in r["completion_probabilities"]]
        return {
            "token": len(ids) - start,
            "answer": r["content"].strip(),
            "confidence": exp(sum(lp) / max(1, len(lp))),
        }

    if a.ask:
        ids = post(
            "/tokenize",
            content=post("/apply-template", messages=[{"role": "user", "content": a.ask}])[
                "prompt"
            ],
            add_special=True,
        )["tokens"]
        start, trials, warned, stop = len(ids), [], False, None
        while len(ids) - start < a.max:
            # trials use slot 1, so slot 0 keeps its state
            r = post("/completion", prompt=ids, n_predict=a.every, return_tokens=True, id_slot=0)
            ids += r["tokens"]
            stop = closed(ids[start:])
            if stop is not None or r["stop_type"] == "eos":
                break
            trials.append(trial(ids, 1, start))
            t = trials[-1]
            print(
                f"token {t['token']:6}: would answer {t['answer']} "
                f"(confidence {t['confidence']:.2f})",
                flush=True,
            )
            if not warned and (w := warning(trials, a.k, a.sure, a.stuck)):
                warned = True
                print(f"WARNING: {w[1]}, the model may be overthinking", flush=True)
        print(
            f"still thinking after {len(ids) - start} tokens"
            if stop is None
            else f"thinking ended after {stop} tokens"
        )
        return

    slots = Queue()
    for s in range(a.parallel):
        slots.put(s)

    def replay(row):
        slot, start = slots.get(), row["prompt_tokens"]
        try:
            stop = closed(row["tokens"][start:])
            row["thinking"] = len(row["tokens"]) - start if stop is None else stop
            row["trials"] = [
                trial(row["tokens"][: start + n], slot, start)
                for n in range(a.every, row["thinking"], a.every)
            ]
        finally:
            slots.put(slot)
        return row

    with open(a.files[0]) as f:
        rows = [json.loads(line) for line in f]
    with open(a.files[1], "w") as f, ThreadPoolExecutor(a.parallel) as pool:
        for row in pool.map(replay, rows):
            print(json.dumps(row), file=f, flush=True)
            w = warning(row["trials"], a.k, a.sure, a.stuck)
            print(
                f"{row['thinking']:6} tokens of thinking, "
                + (f"warning at token {w[0]}: {w[1]}" if w else "no warning"),
                flush=True,
            )
    if all("gold" in r for r in rows):
        summary(rows, a.sure)


if __name__ == "__main__":
    main()
