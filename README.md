# inference-hooks

These scripts save the activations of any GGUF model that llama.cpp runs, warn when the model may be overthinking, and test what happens when you act on the warning.

![The two warning rules, then the trial answers and first warnings of 64 answers](docs/settled.gif)

## Run

You need [uv](https://docs.astral.sh/uv/) and a build of llama.cpp:

```sh
git clone --depth 1 --branch b13759 https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build --target llama llama-server -j
src/build.sh llama.cpp "$PWD/llama.cpp/build/bin"
```

**Get warnings while the model thinks:**

```sh
llama.cpp/build/bin/llama-server -m model.gguf -np 2 -c 8192 --temp 0 --port 8080 &
uv run src/settled.py http://localhost:8080 -ask "Grace weighs 125 pounds. Alex weighs 2 pounds less than 4 times what Grace weighs. What are their combined weights in pounds?" -every 128 -max 1400
```

**Save activations:**

```sh
src/capture model.gguf ids.txt out.cap l_out-5,l_out-23
uv run src/read.py out.cap
```

`ids.txt` holds token ids, for example `[2, 90448, 6982]`. `out.parquet` gets one row per token, with the tensors you named and the 20 most likely next tokens. A wrong tensor name prints all the names the model has. Do not mix activations of continued text (`-n`) and replayed text in one dataset, because they differ by about 5% in the last layer of Qwen3.5-0.8B.

| Other scripts | What they do |
|---|---|
| `penalty.py` | Makes 50 words such as "wait" less likely after the first warning [1] |
| `loops.py` | Counts how often a model repeats itself, on tasks like those of LoopBench [2, 3] |
| `inside.py` | Compares the activations of each copy of a repeated block |
| `explore.py` | Draws the charts below, as a notebook in `# %%` cells. Run `uv sync --group notebook` first |

The notebook reads `runs/NAME/answers.parquet`, which `read.py` makes from the output of `settled.py`. `runs/high` is included.

## What 64 answers show

Swift Qwen4 35B-A3B (IQ2_S) answered 16 hard AIME problems 4 times each, at reasoning effort `high` and with at most 32,768 tokens. 36 answers ended right, 5 ended wrong and 23 were unfinished at that limit.

Every 1,024 tokens, `settled.py` asked for a trial answer on the side [4]. It warns after 3 equal trial answers in a row with a confidence of at least 0.9 [5], or after 12,288 tokens without a confident one.

![Confidence of every trial answer, with the first warnings](docs/confidence.png)

Each row is one answer. Dark means that the model was sure of its trial answer. The dot is the first warning.

- **The warning does not separate overthinking from hard work.** Among answers longer than 12,288 tokens, it fires on 22 of the 23 unfinished ones, and also on 8 of the 10 that end right.
- **A settled answer does not tell you when the model will stop.** Right answers went on for 51 to 22,708 tokens after it.
- **Sure does not mean right.** Of the trial answers with a confidence of at least 0.9, 46% were right.

![Trial answers in the long answers, coloured by right, same wrong answer and new wrong answer](docs/types.png)

The same trial answers, coloured by what the model answered. Of the 23 unfinished answers, 7 had the right answer and kept thinking, 3 gave one wrong answer the whole time, and 13 moved between wrong answers. The colours need the correct answer, so they cannot warn during a run.

A plain limit is still the better stopping rule. Cutting every answer at 20,480 tokens gives 40 right answers with 26% fewer tokens. Stopping at a settled answer gives 36 with 24% fewer.

## Limitations

- **Our token limit is low.** UkisAI allows 250,000 tokens for each AIME 2026 answer [6], and we allow 32,768. An unfinished answer is one that we cut off, which does not prove overthinking. 20 of the 23 come from 5 problems where all 4 tries hit the limit.

## Test

```sh
for t in src/test_*.py; do uv run "$t"; done
```

## References

1. Lotfi et al., Quantized Reasoning Models Think They Need to Think Longer, but They Do Not. [arXiv:2606.00206](https://arxiv.org/abs/2606.00206)
2. Duan et al., Circular Reasoning: Understanding Self-Reinforcing Loops in Large Reasoning Models. [arXiv:2601.05693](https://arxiv.org/abs/2601.05693)
3. Pipis et al., Wait, Wait, Wait... Why Do Reasoning Models Loop? [arXiv:2512.12895](https://arxiv.org/abs/2512.12895)
4. Yang et al., Dynamic Early Exit in Reasoning Models. [arXiv:2504.15895](https://arxiv.org/abs/2504.15895)
5. Liu and Wang, Answer Convergence as a Signal for Early Stopping in Reasoning. [arXiv:2506.02536](https://arxiv.org/abs/2506.02536)
6. UkisAI, Swift Qwen4-35B-A3B. [Model card](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B)
