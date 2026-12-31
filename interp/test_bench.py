import csv
import json
import tempfile
from pathlib import Path

import bench
import polars as pl

with tempfile.TemporaryDirectory() as tmp:
    data, out = Path(tmp) / "data", Path(tmp) / "aime/base.jsonl"

    pl.DataFrame(
        {
            "problem_idx": range(1, 31),
            "answer": range(30),
            "problem": [f"Find ${{{i}}}$." for i in range(30)],
        }
    ).write_parquet(data)
    rows = list(bench.aime(data))
    assert len(rows) == 28
    assert not {"aime-2026-I-12", "aime-2026-II-12"} & {r["id"] for r in rows}
    assert (rows[0]["id"], rows[-1]["id"]) == ("aime-2026-I-01", "aime-2026-II-15")
    assert rows[-1]["gold"] == "29"
    assert rows[0]["messages"][0]["content"] == (
        "Put your final answer within \\boxed{}.\n"
        "The answer is an integer between 0 and 999 inclusive.\n\nFind ${0}$."
    )

    problems = [
        {
            "question_id": f"q{i:02}",
            "question_content": f"Task {i}",
            "starter_code": "class Solution:" if i % 2 else "",
            "difficulty": "easy",
        }
        for i in range(60)
    ]
    data.write_text("".join(json.dumps(p) + "\n" for p in problems))
    rows = list(bench.lcb(data))
    data.write_text("".join(json.dumps(p) + "\n" for p in reversed(problems)))
    assert rows == list(bench.lcb(data)), "the order of the file does not matter"
    assert len({r["id"] for r in rows}) == 50
    for r in rows:
        i, text = int(r["id"][-2:]), r["messages"][1]["content"]
        assert text.startswith(f"### Question:\nTask {i}\n\n### Format: ")
        assert ("```python\nclass Solution:\n```" in text) == (i % 2 == 1)
        assert ("stdin" in text and "# YOUR CODE HERE" in text) == (i % 2 == 0)

    names = ["Question", "Correct Answer", *(f"Incorrect Answer {n}" for n in (1, 2, 3))]
    with open(data, "w", newline="") as f:
        csv.writer(f).writerows(
            [names, *([f" made up {i}\n", f"right {i} ", "x", "y", "z"] for i in range(198))]
        )
    rows = list(bench.gpqa(data))
    assert len({r["id"] for r in rows}) == 50
    assert {r["gold"] for r in rows} == set("ABCD")
    for r in rows:
        i, text = int(r["id"][-3:]), r["messages"][0]["content"]
        assert f"one of A, B, C, D.\n\nmade up {i}\n\nA) " in text
        assert f"\n{r['gold']}) right {i}" in text

    def post(url, **body):
        kind = url.rpartition("/")[2]
        calls.append(kind)
        if kind == "apply-template":
            assert body["chat_template_kwargs"]["reasoning_effort"] == "xhigh"
            return {"prompt": body["messages"][0]["content"]}
        if kind == "tokenize":
            return {"tokens": [len(body["content"])]}
        assert body["n_predict"] == 131072 and body["temperature"] == 1
        return {"tokens": [7], "stop_type": "eos", "content": "text"}

    bench.post, calls = post, []
    data.write_text(
        "".join(
            json.dumps({"id": i, "messages": [{"role": "user", "content": i}]}) + "\n"
            for i in ("a", "bb", "ccc")
        )
    )
    old = {"id": "a", "prompt": [1], "tokens": [9], "stop": "limit", "text": "old"}
    out.parent.mkdir()
    out.write_text(json.dumps(old) + '\n{"id": "bb", "pro')
    assert bench.read_lines(out) == [old], "half a line does not count"
    bench.ask("http://test", data, out)
    rows = {r["id"]: r for r in bench.read_lines(out)}
    assert calls.count("completion") == 2 and rows.pop("a") == old, "a rerun continues"
    assert rows["bb"] == {"id": "bb", "prompt": [2], "tokens": [7], "stop": "eos", "text": "text"}
    assert set(rows) == {"bb", "ccc"}
    assert bench.read_lines(Path(tmp) / "nothing") == []
print("ok")
