import base64
import io
import json
import pickle
import socket
import tempfile
import zlib
from contextlib import redirect_stdout
from pathlib import Path

import score
from read import sha256


def stops(message, *args):
    try:
        score.score(*args)
    except SystemExit as e:
        assert message in str(e), e
    else:
        raise AssertionError(f"not caught: {message}")


def problem(outputs, inputs=("1",), name=None):
    tests = [{"input": i, "output": o} for i, o in zip(inputs, outputs, strict=True)]
    packed = base64.b64encode(zlib.compress(pickle.dumps(json.dumps(tests[1:])))).decode()
    return {
        "public_test_cases": json.dumps(tests[:1]),
        "private_test_cases": packed,
        "metadata": json.dumps({"func_name": name} if name else {}),
    }


def passes(code, *args, **kwargs):
    return score.passes(f"Text\n```python\n{code}\n```\nmore", problem(*args, **kwargs))


# the final answer
assert score.boxed("\\boxed{1} and \\boxed{\\frac{1}{2}} end") == "\\frac{1}{2}"
assert score.boxed("no box") is None and score.boxed("\\boxed{1") is None
for text, right in (("\\boxed{007}", True), ("\\boxed{70}", False), ("7", False)):
    assert score.is_correct("aime", text, {"gold": "7"}) == right, text
assert score.is_correct("aime", "\\boxed{0}", {"gold": "0"})
for text in ("Answer: B", "Answer: A\n**Answer: $B**", "\\boxed{\\text{B}}"):
    assert score.is_correct("gpqa", text, {"gold": "B"}), text
assert not score.is_correct("gpqa", "B", {"gold": "B"})
assert score.extract_code("```\na\n```\n```python\nb\nc\n```") == "b\nc"
assert score.extract_code("```python\nnever closed") == ""

# the comparison
assert score.same_output("1 2.0 \n3\n\n", "1 2\n3")
assert score.same_output("Yes", "Yes") and not score.same_output("yes", "Yes")
assert not score.same_output("50000000000000001", "50000000000000000")
assert not score.same_output("1\n2", "1 2")
assert not score.same_output("0.33333", "0.333333")
assert not score.same_output("sNaN", "1")

# a pickle that would run code
try:
    score.Plain(io.BytesIO(pickle.dumps(print))).load()
except pickle.UnpicklingError:
    pass
else:
    raise AssertionError("the unpickler loads a class")

# programs that read stdin
double = "n = int(input())\nprint(2 * n)"
assert passes(double, ["2", "6"], ["1", "3"])
assert not passes(double, ["2", "7"], ["1", "3"])
main = "import sys\ndef main():\n    print(sum(map(int, sys.stdin.read().split())))\n"
assert passes(main + "if __name__ == '__main__':\n    main()", ["6", "3"], ["1 2\n3\n", "3"])
assert passes("from sys import stdin\nprint(stdin.readline())\nexit()", ["1"])
assert passes("import numpy as np\nprint(np.arange(3).sum())", ["3"])
assert not passes("print(1)\n1 / 0", ["1"]), "an error after the output"
assert not passes("print(1", ["1"])
assert not passes("", ["1"])

# functions
solution = "class Solution:\n    def f(self, a: List[int], b):\n        return {}"
two = {"inputs": ["[1, 2]\n3", "[]\n0"], "name": "f"}
assert passes(solution.format("a + [b]"), ["[1, 2, 3]", "[0]"], **two)
assert passes(solution.format("tuple(a + [b])"), ["[1, 2, 3]", "[0]"], **two)
assert not passes(solution.format("a"), ["[1, 2, 3]", "[0]"], **two)
one = {"inputs": ["[1, 2]\n3"], "name": "f"}
assert not passes(solution.format("[(1, 2)]"), ["[[1, 2]]"], **one), "a tuple in a list"
assert passes(solution.format("__import__('numpy').int64(3)"), ["3"], **one)
assert not passes(solution.format("1").replace("f(", "g("), ["1"], **one)

# the sandbox. Each program would print 1 without it
score.SECONDS = 2
attack = "import os\ntry:\n    {}\n    print(1)\nexcept OSError as e:\n    print(type(e).__name__)"
with socket.create_server(("127.0.0.1", 0)) as server:
    socket.create_connection(server.getsockname(), 1).close()
    connect = f"__import__('socket').create_connection({server.getsockname()}, 1)"
    escapes = {
        connect: "ConnectionRefusedError",
        f"os.stat({str(Path(__file__).resolve())!r})": "FileNotFoundError",
        f"os.listdir({str(Path.home())!r})": "FileNotFoundError",
        "os.mkdir('/new')": "OSError",
        "os.mkdir('/usr/new')": "OSError",
        "os.mkdir('/dev/shm/new')": "OSError",
        "open('/tmp/big', 'wb').write(bytes(1 << 27))": "OSError",
    }
    for code, error in escapes.items():
        assert not passes(attack.format(code), ["1"]), code
        assert score.run(attack.format(code), None, ["1"]) == [f"{error}\n"], code
assert passes(attack.format("open('/tmp/small', 'w').write('1')"), ["1"])
assert passes("import os\nprint(len(os.environ) < 5)", ["True"]), "our variables stay outside"
bombs = {
    "endless loop": "while True:\n    pass",
    "endless loop without the alarm": "import signal\nsignal.alarm(0)\nwhile True:\n    pass",
    "fork bomb": "import os\nwhile True:\n    try:\n        os.fork()\n    except OSError:\n"
    "        pass",
    "one fork too many": "import os\nfor i in range(100):\n    if not os.fork():\n"
    "        __import__('time').sleep(9)",
    "memory": "len(bytearray(3 << 30))",
    "output": "print('1' * (1 << 27))",
}
for name, code in bombs.items():
    assert not passes(f"{code}\nprint(1)", ["1"]), name
assert passes("print(1)", ["1"]), "the sandbox still works"

# the answer files
vocab = [
    "<think>",
    "</think>",
    "<end>",
    "But",
    "Ġwait",
    "ĠHmm",
    "Ġmaybe",
    "Ġbutter",
    "Ġ\\",
    "boxed",
]
vocab += ["{", "}", "7", "8", "Find", "Ġseven", "Ġeight", "Ċ", "Ã", "©"]
piece = {v: i for i, v in enumerate(vocab)}
seven = [piece[p] for p in ("Find", "Ġseven", "Ã", "©", "Ċ", "<think>")]
eight = [piece[p] for p in ("Find", "Ġeight", "Ċ", "<think>")]
thinking = [piece[p] for p in ("But", "Ġwait", "ĠHmm", "Ġmaybe", "Ġbutter")]


def box(n):
    return [piece[p] for p in ("</think>", "Ġ\\", "boxed", "{", n, "}", "<end>")]


def answer(name, prompt, tokens, stop="eos"):
    return json.dumps({"id": name, "prompt": prompt, "tokens": tokens, "stop": stop}) + "\n"


with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)
    (folder / "aime").mkdir()
    base, swift = (folder / f"aime/{m}.jsonl" for m in ("base", "swift"))
    (folder / "aime.prompts.jsonl").write_text(
        "".join(
            json.dumps({"id": n, "gold": g, "messages": [{"role": "user", "content": text}]}) + "\n"
            for n, g, text in (("a", "7", "Find sevené\n\n"), ("b", "8", "Find eight"))
        )
    )
    stops("no answers yet", folder, vocab)
    base.write_text(
        answer("a", seven, thinking + box("7"))
        + answer("b", eight, [*thinking, *thinking, piece["8"]], "limit")
        + '{"id": "b", "pro'
    )
    swift.write_text(answer("b", eight, box("7")) + answer("a", seven, thinking[1:] + box("7")))
    df = score.score(folder, vocab)
    with redirect_stdout(io.StringIO()) as printed:
        score.report(df)
    # a: 600 against 500 per 1,000 tokens, b: 545.45 against 0
    assert "-322.73  [-545.45, -100.00]" in printed.getvalue(), printed.getvalue()
    assert df.drop("problem", "tokens_sha256").rows() == [
        ("aime", "a", "base", "eos", True, True, 5, 5, 3, 1),
        ("aime", "b", "base", "limit", False, False, 11, 0, 6, 2),
        ("aime", "b", "swift", "eos", True, False, 0, 5, 0, 0),
        ("aime", "a", "swift", "eos", True, True, 4, 5, 2, 1),
    ]
    assert df["problem"][0] == df["problem"][3] == sha256(seven)
    assert df["tokens_sha256"][0] == sha256(seven + thinking + box("7"))

    good = swift.read_text()
    swift.write_text(answer("a", eight, box("7")) + answer("b", seven, box("8")))
    stops("aime a: swift got another prompt", folder, vocab)
    swift.write_text(answer("a", [piece["Ġeight"], *seven], box("7")))
    stops("aime a: the two models got different prompts", folder, vocab)
    swift.write_text(good + answer("c", seven, box("7")))
    stops("aime c: swift got another prompt", folder, vocab)
    both = [*seven, *eight]
    swift.write_text("")
    base.write_text(answer("a", both, box("7")) + answer("b", both, box("8")))
    stops("aime b: the same prompt as aime a", folder, vocab)
print("ok")
