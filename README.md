# inference-hooks

These scripts save the activations of any GGUF model that llama.cpp runs, warn when the model may be overthinking, and test what happens when you act on the warning.

![The two warning rules, then the trial answers and first warnings of 64 answers by each model version](docs/settled.gif)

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

The notebook reads `runs/NAME/answers.parquet`, which `read.py` makes from the output of `settled.py`. The two demo runs below are included, `runs/xhigh` (IQ2_S) and `runs/xhigh-iq3xxs` (IQ3_XXS).

## What the demo runs show

Two low-bit versions of Swift Qwen4 35B-A3B answered 16 hard AIME problems 4 times each, at reasoning effort `xhigh` and with at most 65,536 tokens. We chose IQ2_S (13.4 GB) and IQ3_XXS (15.5 GB), because the full weights (113.6 GB) do not fit on a normal graphics card.

| | IQ2_S | IQ3_XXS |
|---|---|---|
| Right | 49 | 53 |
| Wrong | 5 | 3 |
| Unfinished at the limit | 10 | 8 |
| Mean thinking tokens | 26,563 | 23,956 |

IQ3_XXS is ahead everywhere, but not clearly. The 95% interval of its 4 extra right answers is -2 to +10.

Every 1,024 tokens, `settled.py` asked for a trial answer on the side [4]. It warns after 3 equal trial answers in a row with a confidence of at least 0.9 [5], or after 12,288 tokens without a confident one.

![Confidence of every trial answer, with the first warnings, IQ2_S on the left and IQ3_XXS on the right](docs/confidence.png)

IQ2_S is on the left, IQ3_XXS on the right. Each row is one answer. Dark means that the model was sure of its trial answer. The dot is the first warning.

- **Both versions overthink.** In the right answers, 26% (IQ2_S) and 29% (IQ3_XXS) of the thinking came after the trial answer was already right and stayed right.
- **The warning does not separate that from hard work.** Among answers longer than 12,288 tokens, it fires on all 18 unfinished ones, and also on 46 of the 47 that end right.
- **Sure does not mean right.** Of the trial answers with a confidence of at least 0.9, 47% (IQ2_S) and 79% (IQ3_XXS) were right. Two problems cause most of this gap, so it needs a test on new problems.

![Trial answers in the long answers, coloured by right, same wrong answer and new wrong answer](docs/types.png)

The same trial answers, coloured by what the model answered. Blue at the end of a row is thinking after the right answer. The colours need the correct answer, so they cannot warn during a run.

Every stopping rule we tried loses right answers, and the warning is not clearly better than a plain limit:

| Stop at | IQ2_S right | Thinking saved | IQ3_XXS right | Thinking saved |
|---|---|---|---|---|
| nothing, as run | 49 | | 53 | |
| a settled answer | 42 | 33% | 50 | 27% |
| a settled answer after 12,288 tokens | 46 | 26% | 52 | 22% |
| 32,768 tokens | 45 | 31% | 49 | 29% |
| 20,480 tokens | 39 | 49% | 44 | 49% |
| 12,288 tokens | 29 | 65% | 33 | 65% |

**Penalising words such as "wait" after the warning did not help [1].** We continued the 44 IQ2_S answers that got a warning within 32,768 tokens from that point to the same limit, once with the penalty and once without. The penalty made the words 61% rarer. 22 answers ended right with it and 23 without it, and the mean thinking was 24,066 and 23,980 tokens. A test of this size only shows large effects.

## Limitations

- **Our token limit is low.** UkisAI allows 250,000 tokens for each AIME 2026 answer [6], and we allowed 65,536. The limit matters. At 32,768 tokens, 22 answers of each version were unfinished. When we let them go on, 10 (IQ2_S) and 13 (IQ3_XXS) of them ended right. So an unfinished answer does not prove overthinking.
- **We tested low-bit weights only.** In one study, overthinking caused 52% of the errors at 3 bits and 26% at full precision [1], so the full weights may behave differently. We focus on low-bit versions because they are what people download. In the 30 days before 28 December 2026, UkisAI's [2 to 4-bit files](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF) had 766,018 downloads and the [full weights](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) had 11,736.
- **The sample is small.** With 16 problems, the 95% interval of the right answers is 37 to 59 for IQ2_S and 43 to 61 for IQ3_XXS.
- **The rules have seen half of the problems.** We chose the 12,288 tokens on an earlier run of the 8 problems from 2025.
- **The score cannot be compared with UkisAI's.** We used only problems 12 to 15 of each exam, which are among the hardest.
- **Only short answers work.** The rules compare trial answers as text, which suits a number but not code or an essay.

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
