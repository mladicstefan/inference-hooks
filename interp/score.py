"""Checks the answers of the benchmark and writes answers.parquet, one row per prompt and model.

uv run interp/score.py DIR MODEL.gguf

DIR holds SET.prompts.jsonl, SET/base.jsonl and SET/swift.jsonl from bench.py, and for lcb also
data/lcb/test6.jsonl. The files may still grow. MODEL.gguf is only read for its vocabulary.

An answer is finished if the model closed its thinking and stopped by itself. All others count as
wrong. The rules are those of UkisAI: the last \\boxed{} for aime, the last letter for gpqa, and for
lcb all tests of the official runner, 10 s each. Code that a model wrote runs in a sandbox (bwrap and
systemd-run) without network, home folder or environment variables.

Hesitations are the tokens but, wait, hmm and actually in the thinking. Their rate is the mean over
the answers, so that a long answer does not count more. Intervals resample the prompts.
"""

import argparse
import base64
import inspect
import io
import json
import pickle
import re
import subprocess
import sys
import tempfile
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
import polars as pl
from bench import read_lines
from gguf.vocab import bytes_to_unicode
from read import Model, sha256

HESITATIONS = ("but", "wait", "hmm", "actually")
BYTES = {c: b for b, c in bytes_to_unicode().items()}
LETTER = r"(?:Answer:\s*\**\s*\$?\s*|\\boxed\{\s*(?:\\text(?:bf)?\{\s*)?)([ABCD])\b"
SECONDS = 10  # per test
SANDBOX = """
systemd-run --user --scope --quiet --collect -p MemoryMax=2G -p MemorySwapMax=0 -p TasksMax=64
bwrap --unshare-all --unshare-user --disable-userns --new-session --die-with-parent --clearenv
--setenv OMP_NUM_THREADS 1 --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64
--proc /proc --dev /dev --size 67108864 --tmpfs /tmp --chdir /tmp --remount-ro /dev --remount-ro /
/usr/bin/python3 -I -c
"""


def child():
    """Runs in the sandbox and prints what the code answers to each input. It never sees the right
    answers. It treats the code like testing_util.py of LiveCodeBench, with the same side effects:
    top-level code becomes a function, and sys.stdin is a stand-in that cannot do everything."""
    import ast
    import builtins
    import io
    import json
    import os
    import resource
    import signal
    import sys
    from types import ModuleType
    from unittest.mock import mock_open, patch

    code, name, inputs, seconds = json.load(sys.stdin)
    results = os.fdopen(os.dup(1), "w")
    print("ready", file=results, flush=True)
    null = os.open(os.devnull, os.O_RDWR)
    for fd in range(3):
        os.dup2(null, fd)
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 26, 1 << 26))
    builtins.quit = sys.modules["resource"] = None
    sys.set_int_max_str_digits(50000)

    class Buffer:
        def __init__(self, text):
            self.data = text.encode()

        def read(self, *_):
            return self.data

        def readline(self, *_):
            return self.data.split(b"\n")[0] + b"\n"

    class Stdin(io.StringIO):
        __iter__ = None

        def __init__(self, text):
            super().__init__(text)
            self.buffer = Buffer(text)

        def read(self, *_):
            return self.getvalue()

        def readlines(self, *_):
            return self.getvalue().split("\n")

    def call(text):
        lines = iter(text.split("\n"))
        with (
            patch("sys.stdin.read", lambda *_: text),  # for code with "from sys import stdin"
            patch("sys.stdin.readlines", lambda *_: text.split("\n")),
            patch("sys.stdin.readline", lambda *_: next(lines)),
            patch("sys.stdin", Stdin(text)),
            patch("builtins.open", mock_open(read_data=text)),
            patch("sys.stdout", io.StringIO()) as out,
        ):
            try:
                module.wrapped_function()
            except SystemExit:
                pass
        return out.getvalue()

    modules = (
        "string re datetime collections heapq bisect copy math random statistics itertools "
        "functools operator io sys json"
    )
    header = [f"from {m} import *" for m in (*modules.split(), "builtins", "typing")]
    header += [f"import {m}" for m in modules.split()] + ["sys.setrecursionlimit(50000)\n"]
    if name is None:
        body = ast.parse(code).body
        last = body[-1]
        if isinstance(last, ast.If) and ast.unparse(last.test) == "__name__ == '__main__'":
            body[-1:] = last.body
        imports = [s for s in body if isinstance(s, (ast.Import, ast.ImportFrom))]
        main = ast.parse("def wrapped_function(): pass").body[0]
        main.body = [s for s in body if s not in imports]
        code = ast.unparse(imports) + "\n" + ast.unparse(main)
    module = ModuleType("tmp_sol")
    signal.alarm(seconds)  # ends the process
    exec("\n".join(header) + code, module.__dict__)  # noqa: S102
    if name is not None:
        method = getattr(module.Solution() if "class Solution" in code else module, name)
    for text in inputs:
        arguments = name and [json.loads(line) for line in text.split("\n")]
        signal.alarm(seconds)
        result = method(*arguments) if name else call(text)
        signal.alarm(0)
        if isinstance(result, tuple):
            result = list(result)
        line = json.dumps(result, default=lambda x: x.item())  # numpy numbers
        if json.loads(line) != result:
            break  # such as a tuple in a list, which is not equal to any right answer
        print(line, file=results, flush=True)
    os._exit(0)


CHILD = inspect.getsource(child) + "child()"


def run(code, name, inputs):
    """The results of the code, fewer than inputs if it fails, and one list entry per input."""
    job = json.dumps([code, name, inputs, SECONDS]).encode()
    with tempfile.TemporaryFile() as out:  # a pipe would let the code fill our memory
        try:
            subprocess.run(
                [*SANDBOX.split(), CHILD],
                check=False,
                input=job,
                stdout=out,
                stderr=out,
                timeout=(SECONDS + 1) * len(inputs) + 5,
            )
        except subprocess.TimeoutExpired:
            pass
        out.seek(0)
        ready, *lines = out.read().split(b"\n")
    if ready != b"ready":
        sys.exit(f"the sandbox does not start: {ready.decode(errors='replace')}")
    try:
        return [json.loads(line) for line in lines[:-1]]
    except (ValueError, RecursionError):
        return []


def same_line(got, want):
    try:
        return got == want or [Decimal(x) for x in got.split()] == [
            Decimal(x) for x in want.split()
        ]
    except InvalidOperation:
        return False


def same_output(got, want):
    got, want = ([line.strip() for line in t.strip().split("\n")] for t in (got, want))
    return len(got) == len(want) and all(map(same_line, got, want))


class Plain(pickle.Unpickler):
    """A pickle can run any code through the classes that it names."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"{module}.{name} in the test cases")


def read_tests(problem):
    packed = zlib.decompress(base64.b64decode(problem["private_test_cases"]))
    tests = json.loads(problem["public_test_cases"])
    tests += json.loads(Plain(io.BytesIO(packed)).load())
    name = json.loads(problem["metadata"]).get("func_name")
    return name, [t["input"] for t in tests], [t["output"] for t in tests]


def extract_code(answer):
    lines = answer.split("\n")
    fences = [i for i, line in enumerate(lines) if "```" in line]
    return "\n".join(lines[fences[-2] + 1 : fences[-1]]) if len(fences) > 1 else ""


def passes(answer, problem):
    name, inputs, outputs = read_tests(problem)
    results = run(extract_code(answer), name, inputs)
    if len(results) != len(outputs):
        return False
    if name:
        return results == [json.loads(o) for o in outputs]
    return all(map(same_output, results, outputs))


def boxed(answer):
    """The content of the last \\boxed{}"""
    start = answer.rfind("\\boxed{") + 7
    depth = 1
    for i in range(start, len(answer) if start > 6 else 0):
        depth += {"{": 1, "}": -1}.get(answer[i], 0)
        if not depth:
            return answer[start:i].strip()
    return None


def is_correct(name, answer, problem):
    if name == "lcb":
        return passes(answer, problem)
    if name == "gpqa":
        return re.findall(LETTER, answer)[-1:] == [problem["gold"]]
    got = boxed(answer)
    return got is not None and got.lstrip("0") == problem["gold"].lstrip("0")


def decode(ids, vocab):
    return bytes(BYTES[c] for t in ids for c in vocab[t]).decode(errors="replace")


def check_problems(rows):
    ids, hashes = {}, {}
    for r in rows:
        name, problem = f"{r['set']} {r['id']}", r["problem"]
        if ids.setdefault(name, problem) != problem:
            sys.exit(f"{name}: the two models got different prompts")
        if (other := hashes.setdefault((r["set"], problem), name)) != name:
            sys.exit(f"{name}: the same prompt as {other}")


def score(folder, vocab):
    end = vocab.index("</think>")
    rows, jobs = [], []
    for path in sorted(folder.glob("*.prompts.jsonl")):
        name = path.name.split(".")[0]
        problems = {p["id"]: p for p in read_lines(path)}
        if name == "lcb":
            for t in read_lines(folder / "data/lcb/test6.jsonl"):
                problems.get(f"lcb-{t['question_id']}", {}).update(t)
        for model in ("base", "swift"):
            for r in read_lines(folder / name / f"{model}.jsonl"):
                problem, tokens = problems.get(r["id"]), r["tokens"]
                # without the space around it, which some chat templates remove
                if not problem or problem["messages"][-1]["content"].strip() not in decode(
                    r["prompt"], vocab
                ):
                    sys.exit(f"{name} {r['id']}: {model} got another prompt than {path} has")
                if r["stop"] == "eos":
                    tokens = tokens[:-1]
                thinking = tokens.index(end) if end in tokens else len(tokens)
                finished = r["stop"] == "eos" and end in tokens
                words = Counter(vocab[t].removeprefix("Ġ").lower() for t in tokens[:thinking])
                rows.append(
                    {
                        "set": name,
                        "id": r["id"],
                        "model": model,
                        "stop": r["stop"],
                        "finished": finished,
                        "thinking_tokens": thinking,
                        "answer_tokens": len(tokens[thinking + 1 :]),
                        "hesitations": sum(words[w] for w in HESITATIONS),
                        "maybe": words["maybe"],
                        "problem": sha256(r["prompt"]),
                        "tokens_sha256": sha256(r["prompt"] + r["tokens"]),
                    }
                )
                answer = decode(tokens[thinking + 1 :], vocab)
                jobs.append((name, answer, problem) if finished else None)
    if not rows:
        sys.exit(f"{folder} has no answers yet")
    check_problems(rows)
    with ThreadPoolExecutor(4) as pool:
        correct = list(pool.map(lambda job: job is not None and is_correct(*job), jobs))
    df = pl.DataFrame(rows)
    return df.insert_column(df.get_column_index("finished") + 1, pl.Series("correct", correct))


def report(df):
    rate = 1000 * pl.col("hesitations") / pl.col("thinking_tokens").clip(1)
    df = df.with_columns(pl.col("finished", "correct") * 100.0, rate=rate)
    print(
        f"{'':12}{'answers':>8}{'finished':>10}{'correct':>9}{'thinking tokens':>25}"
        f"{'hesitations':>14}\n{'':39}{'median':>16}{'mean':>9}{'per 1,000':>14}"
    )
    for (name, model), g in df.group_by("set", "model", maintain_order=True):
        t = g["thinking_tokens"]
        print(
            f"{name:6}{model:6}{len(g):8}{g['finished'].mean():9.1f}%{g['correct'].mean():8.1f}%"
            f"{t.median():16,.0f}{t.mean():9,.0f}{g['rate'].mean():14.2f}"
        )
    metrics = ["finished", "correct", "thinking_tokens", "rate"]
    for (name,), g in df.group_by("set", maintain_order=True):
        pairs = g.filter(model="base").join(g.filter(model="swift"), on="id").sort("id")
        if len(pairs) < 2:
            continue
        swift = pairs[[f"{m}_right" for m in metrics]].to_numpy()
        change = swift - pairs[metrics].to_numpy()
        picks = np.random.default_rng(0).integers(len(change), size=(10000, len(change)))
        low, high = np.percentile(change[picks].mean(1), [2.5, 97.5], axis=0)
        print(f"\n{name}: Swift minus base, mean over {len(change)} prompts, 95% interval")
        labels = ("finished, points", "correct, points", "thinking tokens", "hesitations per 1,000")
        for label, *numbers in zip(labels, change.mean(0), low, high):
            print("  {:22}{:+10,.2f}  [{:+,.2f}, {:+,.2f}]".format(label, *numbers))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("folder", type=Path, metavar="DIR")
    ap.add_argument("gguf", metavar="MODEL.gguf")
    a = ap.parse_args()
    df = score(a.folder, Model(a.gguf).fields["tokenizer.ggml.tokens"].contents())
    df.write_parquet(a.folder / "answers.parquet")
    report(df)


if __name__ == "__main__":
    main()
