"""Builds the prompts of the benchmark and lets the model behind a llama-server answer them.

uv run interp/bench.py aime train-00000-of-00001.parquet aime.prompts.jsonl
    AIME 2026, from the dataset MathArena/aime_2026, without I-12 and II-12
uv run interp/bench.py lcb test6.jsonl lcb.prompts.jsonl
    50 random problems of LiveCodeBench, from livecodebench/code_generation_lite
uv run interp/bench.py gpqa gpqa_diamond.csv gpqa.prompts.jsonl
    50 random questions of GPQA Diamond, from Idavidrein/gpqa. Its authors ask not to publish them
uv run interp/bench.py http://localhost:8080 aime.prompts.jsonl aime/base.jsonl
    one answer per prompt, 4 at a time, at most 131,072 tokens each. A rerun continues

Prompts, option order and sampling are those of UkisAI, who trained Swift. score.py checks the
answers.
"""

import argparse
import csv
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from urllib.request import Request, urlopen

import polars as pl

LIMIT = 131072  # tokens per answer
SAMPLING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repeat_penalty": 1.0,
}
THINKING = {"enable_thinking": True, "reasoning_effort": "xhigh"}

AIME = (
    "Put your final answer within \\boxed{{}}.\n"
    "The answer is an integer between 0 and 999 inclusive.\n\n{}"
)
LCB_SYSTEM = (
    "You are an expert Python programmer. You will be given a question (problem specification) "
    "and will generate a correct Python program that matches the specification and passes all "
    "tests."
)
LCB = (
    "### Question:\n{}\n\n### Format: {}\n```python\n{}\n```\n\n"
    "### Answer: (use the provided format with backticks)\n\n"
)
LCB_FUNCTION = (
    "You will use the following starter code to write the solution to the problem and enclose "
    "your code within delimiters."
)
LCB_STDIN = (
    "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly "
    "test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when "
    "the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT."
)
GPQA = (
    "Answer the following multiple choice question. The last line of your response must be "
    "exactly:\nAnswer: $LETTER\nwhere $LETTER is one of A, B, C, D.\n\n"
    "{}\n\nA) {}\nB) {}\nC) {}\nD) {}"
)


def read_lines(path):
    """The rows of a file that may still grow. A last line without its end does not count yet."""
    lines = path.read_bytes().split(b"\n")[:-1] if path.exists() else []
    return [json.loads(line) for line in lines]


def draw(rows):
    return [(i, rows[i]) for i in sorted(random.Random(0).sample(range(len(rows)), 50))]


def aime(path):
    for r in pl.read_parquet(path).iter_rows(named=True):
        part, number = divmod(r["problem_idx"] - 1, 15)
        if number + 1 != 12:
            yield {
                "id": f"aime-2026-{'I' * (part + 1)}-{number + 1:02}",
                "gold": str(r["answer"]),
                "messages": [{"role": "user", "content": AIME.format(r["problem"])}],
            }


def lcb(path):
    for _, r in draw(sorted(read_lines(path), key=lambda r: r["question_id"])):
        code = r["starter_code"]
        how = (LCB_FUNCTION, code) if code else (LCB_STDIN, "# YOUR CODE HERE")
        yield {
            "id": f"lcb-{r['question_id']}",
            "difficulty": r["difficulty"],
            "messages": [
                {"role": "system", "content": LCB_SYSTEM},
                {"role": "user", "content": LCB.format(r["question_content"], *how)},
            ],
        }


def gpqa(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for i, r in draw(rows):
        options = [r["Correct Answer"], *(r[f"Incorrect Answer {n}"] for n in (1, 2, 3))]
        order = [0, 1, 2, 3]
        random.Random(i * 1000).shuffle(order)
        text = GPQA.format(r["Question"].strip(), *(options[j].strip() for j in order))
        yield {
            "id": f"gpqa-{i:03}",
            "gold": "ABCD"[order.index(0)],
            "messages": [{"role": "user", "content": text}],
        }


def post(url, **body):
    request = Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urlopen(request, timeout=4 * 3600) as r:
        return json.load(r)


def ask(url, prompts, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():  # a stopped run may have left half a line
        os.truncate(out, out.read_bytes().rfind(b"\n") + 1)
    done = {r["id"] for r in read_lines(out)}
    jobs = [p for p in read_lines(prompts) if p["id"] not in done]
    lock = Lock()

    def run(job):
        text = post(
            url + "/apply-template", messages=job["messages"], chat_template_kwargs=THINKING
        )["prompt"]
        ids = post(url + "/tokenize", content=text, add_special=True, parse_special=True)["tokens"]
        r = post(
            url + "/completion",
            prompt=ids,
            n_predict=LIMIT,
            seed=0,
            return_tokens=True,
            cache_prompt=False,
            **SAMPLING,
        )
        row = {
            "id": job["id"],
            "prompt": ids,
            "tokens": r["tokens"],
            "stop": r["stop_type"],
            "text": r["content"],
        }
        with lock, open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"{job['id']}: {len(r['tokens'])} tokens, {r['stop_type']}", flush=True)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(run, jobs))


SETS = {"aime": aime, "lcb": lcb, "gpqa": gpqa}


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("what", help="aime, lcb, gpqa or the URL of a llama-server")
    ap.add_argument("source", type=Path, help="the downloaded data, or the prompts for the server")
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    if a.what in SETS:
        rows = [json.dumps(p) + "\n" for p in SETS[a.what](a.source)]
        a.out.write_text("".join(rows))
        print(f"{len(rows)} prompts -> {a.out}")
    elif a.what.startswith("http"):
        ask(a.what.rstrip("/"), a.source, a.out)
    else:
        ap.error(f"{a.what} is not aime, lcb, gpqa or a URL")


if __name__ == "__main__":
    main()
