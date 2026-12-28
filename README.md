# inference-hooks

![Rule 1: warning after 3 equal trial answers, each with confidence of at least 0.9. Rule 2: warning after 12,288 tokens without such a confidence. Then the trial answers and first warnings of all 64 answers](docs/settled.gif)

`settled.py -every 1024 -k 3 -sure 0.9 -stuck 12288`, Swift Qwen4 35B-A3B (IQ2_S), 16 AIME problems with 4 answers each, at most 32,768 tokens.

- Trial answer: what the model answers if its thinking is closed at that token. The thinking itself goes on without it.
- Confidence: exp(mean logprob) of the trial answer's tokens, from 0 to 1. It is how sure the model is, not the chance that the answer is right.

`capture` runs token ids through a GGUF in llama.cpp and saves the tensors you name, one row per token, including the reasoning tokens. The output is the input for feature finding. The hook is llama.cpp's eval callback, so llama.cpp needs no patch and `capture` knows nothing about the model.

| Saved for each token | Where it comes from |
|---|---|
| The tensors you name, as float16 | the eval callback |
| The 20 most likely next tokens and their logprobs | the logits, read after decode |

## Run

The Python scripts run with [uv](https://docs.astral.sh/uv/), which installs what they need.

```sh
git clone --depth 1 --branch b13759 https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build --target llama llama-server -j
src/build.sh llama.cpp "$PWD/llama.cpp/build/bin"

src/capture model.gguf ids.txt out.cap l_out-5,l_out-23
uv run src/read.py out.cap
```

`ids.txt` holds the token ids, for example `[2, 90448, 6982]`. `read.py` writes `out.parquet` with one row per token and one column per tensor.

The names are llama.cpp's own, a tensor and its layer. Most architectures call the residual after layer 5 `l_out-5`. Qwen4 calls it `l_last-5` and keeps several streams in it. To list the names of layer 5, ask for one that does not exist:

```sh
src/capture model.gguf ids.txt out.cap x 2>&1 | grep -- '-5$' | sort -u
```

Keep the residual of the last layer. On Qwen3.5-0.8B, applying the model's output norm and head to it reproduces the full logits closely, so the file stores only the top 20.

To run the tests, after the clone and build above:

```sh
for t in src/test_*.py; do uv run "$t"; done
g++ -O3 -march=native -fopenmp -std=c++17 src/test.cpp -o llama.cpp/build/test-capture \
    -Illama.cpp/include -Illama.cpp/ggml/include -Lllama.cpp/build/bin -lllama -lggml -lggml-base \
    -Wl,-rpath,"$PWD/llama.cpp/build/bin" && llama.cpp/build/test-capture
```

## Read a reasoning trace

`from read import load` needs a Python started in `src/`.

```python
from read import load

df = load("../out.cap")
start, end = df["token"].index_of(THINK), df["token"].index_of(END_THINK)  # the model's own ids for <think> and </think>
X = df["l_out-23"].to_numpy()[start + 1:end]  # tokens x embedding
```

`ids.txt` can hold a finished trace, or a prompt that the model continues with `-n 2000 -temp 0.7`, up to the end of its answer. Do not mix the two in one dataset. On Qwen3.5-0.8B, generated rows differ from a replay of the same tokens by about 5% in the last residual, because llama.cpp computes a one-token batch with different kernels.

## Make a model loop

```sh
llama.cpp/build/bin/llama-server -m model.gguf -np 4 -c 8192 --port 8080 &
curl --retry 60 --retry-all-errors --retry-delay 1 -sf http://localhost:8080/health
uv run src/loops.py http://localhost:8080 loops.jsonl -n 1 -max 1500
```

This sends one prompt for each of 7 long, repetitive tasks, which is enough to make a small model loop. `loops.py` counts the answers that loop, that run out of tokens, and that finish. The tasks follow LoopBench [8], whose data is not published. A loop is a block of text that repeats at least 4 times back to back and covers at least 500 characters. Decoding is greedy unless you set `-temp`, because models loop most at low temperature [9]. Without `-n` and `-max` it sends 70 prompts and gives each answer up to 32,768 tokens. That takes hours on a CPU, and each server slot needs about 34,000 tokens of context (`-c 136000`). Each line of the output has the token ids for `capture` and the position of the token where the loop starts.

## Warn while the model writes

The warnings only print. They do not stop the model, because some answers still end right after a warning.

**The answer has settled.** Training methods such as Adaptive Entropy-Sparing [10] make a model overthink less. `settled.py` looks for the overthinking that is left, without training. Every 512 tokens it closes the thinking on the side and lets the model write a trial answer. It warns after 3 equal trial answers in a row, each with a confidence of at least 0.9. The trial answers and their confidence follow DEER [11], and waiting for equal answers follows Liu and Wang [12].

```sh
llama.cpp/build/bin/llama-server -m model.gguf -np 2 -c 8192 --temp 0 --port 8080 &
uv run src/settled.py http://localhost:8080 -ask "Grace weighs 125 pounds. Alex weighs 2 pounds less than 4 times what Grace weighs. What are their combined weights in pounds?" -every 128 -max 1400
```

This is Qwen3.5-0.8B on a GPU. The answer is 623:

```
token    128: would answer 147 (confidence 0.44)
token    256: would answer 220 (confidence 0.37)
token    384: would answer 623 (confidence 0.99)
token    512: would answer 623 (confidence 0.98)
token    640: would answer 623 (confidence 0.99)
WARNING: the same answer 3 times in a row, the model may be overthinking
...
still thinking after 1408 tokens
```

`uv run src/settled.py URL answers.jsonl out.jsonl` does the same for saved answers. Each line needs `tokens`, `prompt_tokens`, and for the summary table the correct answer as `gold`.

A warning is a hint, not a stopping rule. This is what stopping at a settled answer would have done to 64 answers of Swift Qwen4 35B-A3B (IQ2_S) to 16 hard AIME problems, at reasoning effort `high`, with at most 32,768 tokens each. The settings come from the 8 problems of 2025:

| | Right, 2025 | Right, 2026 | Tokens |
|---|---|---|---|
| As it ran | 17 of 32 | 19 of 32 | 1,173,371 |
| Trial answer at the warning | 17 | 19 | 887,215 |
| Trial answer at 20,480 tokens for every answer | 18 | 22 | 867,864 |

A fixed limit does at least as well as the warning, partly because it forces an answer where the model was cut off. Confidence matters more than repetition: 55% of the trial answers above 0.97 were right, and none of the 419 below 0.5.

**There is no answer.** `settled.py` also warns when no trial answer reached a confidence of 0.9 in the last 12,288 tokens (`-stuck`). This catches models that go in circles or keep starting over. On the same 64 answers, with `-stuck` chosen on the problems of 2025:

| Warning | Caught, of 23 unfinished answers | Too early, of 36 right answers |
|---|---|---|
| Settled | 13 | 4 |
| Settled or no answer | 22 | 8 |
| Fixed limit of 12,288 tokens | 23 | 6 |

Too early means before the trial answers stay right. The fixed limit catches all 23 because every unfinished answer ran to 32,768 tokens. It does not say whether the model has an answer.

**Act on the warning.** Lotfi et al. make 50 words such as "wait" and "but" less likely at every token, without any training [13]. `penalty.py` does that only from the first warning on. `-by 0` continues from the same points without a penalty, as the control, and `-always` penalises from the first token:

```sh
uv run src/penalty.py http://localhost:8080 answers.jsonl penalty.jsonl -sampling '{"temperature": 1, "top_k": 20, "top_p": 0.95}'
```

**The text repeats.** Entropy-Sparing targets uncertain tokens and leaves out repetitive loops, whose entropy is low [10]. `capture` warns about those when it generates (`-n`), as soon as the last 40 tokens already appeared earlier in the answer.

## Look at a run

`src/explore.py` is a notebook in `# %%` cells, for VS Code or Jupyter. Put one folder per run in `runs/`, in the repository root next to `src/`, for example `runs/high`. That one is included, without the token ids: it holds the 64 answers from the tables above.

| File | Rows | Made by |
|---|---|---|
| `answers.parquet` | one per answer, with its trial answers | `uv run src/read.py answers.jsonl`, on the output of `settled.py` |
| any other `.parquet` | one per token | `uv run src/read.py out.cap` |

```sh
uv sync --group notebook
```

It plots the length of every answer, the confidence of its trial answers, what each stop rule would have done, and the entropy and the similarity of the model's state within one answer. The answers need `gold` and `label` (`right`, `wrong` or `unfinished`).

## Look inside a loop

```sh
uv run src/inside.py loops.jsonl model.gguf l_out-23
```

`inside.py` replays every answer that looped through `capture` and compares the copies of the repeated block. For each copy it prints the mean probability of the most likely token, the mean entropy of the 20 saved tokens in nats, the chance of sampling the whole copy word for word at temperature 1, and the cosine similarity between the residual at each token and the residual one copy earlier. The entropy is a lower bound, because it leaves out the rest of the vocabulary. In the example below the full value is 0.970 before the loop, and the same as in the table from copy 3 on.

This is Qwen3.5-0.8B on the Tower of Hanoi with 8 disks, greedy, with 1,500 tokens per answer. It repeats a block of 144 tokens:

| | Top-1 probability | Entropy, top 20 | Chance of the copy | Similarity, layer 23 |
|---|---|---|---|---|
| Before the loop | 0.732 | 0.800 | | |
| Copy 1 | 0.798 | 0.605 | 0.0% | |
| Copy 2 | 0.940 | 0.195 | 0.0% | 0.855 |
| Copy 3 | 0.993 | 0.029 | 34.4% | 0.924 |
| Copy 4 | 0.996 | 0.016 | 52.3% | 0.985 |
| Copy 7 | 0.998 | 0.007 | 77.8% | 0.997 |

## Find features

1. Label the tokens or sentences where a behavior happens, such as a self-correction. To find the sentences that change the final answer, sample new endings with and without each sentence and compare the answers [1]. Do not use entropy as the label. On Qwen3-8B, 47.9% of the tokens after which the success rate drops sharply were near-certain greedy picks [2].
2. Subtract the mean residual of the other tokens from the mean residual of the labelled tokens. The result is a direction for that behavior [3]. Start here before you train a sparse autoencoder. On Gemma-2 the difference of means detected concepts with a mean AUROC of 0.942, against 0.917 for sparse autoencoder features picked with the same labels [4].
3. Score the direction on problems it was not fitted on. Compare it with scores that need no activations, such as the position in the trace and the saved logprobs. One probe scored an AUROC of 0.849 across problems, but 0.496 within a problem, which is chance [5]. On Qwen3-4B no single probe found the failing step better than a rule that reads only the trace length [6].
4. Add the direction to the residual and check that the behavior changes. A direction can predict errors and still not repair them [7]. `capture` only reads activations. llama.cpp adds a direction with `llama_set_adapter_cvec`.

## References

1. Bogdan et al., Thought Anchors: Which LLM Reasoning Steps Matter? [arXiv:2506.19143](https://arxiv.org/abs/2506.19143)
2. Ko et al., Cliff Tokens: Analyzing Failure Trigger Tokens in LLM Mathematical Reasoning. [arXiv:2606.25524](https://arxiv.org/abs/2606.25524)
3. Venhoff et al., Understanding Reasoning in Thinking Language Models via Steering Vectors. [arXiv:2506.18167](https://arxiv.org/abs/2506.18167)
4. Wu et al., AxBench: Steering LLMs? Even Simple Baselines Outperform Sparse Autoencoders. [arXiv:2501.17148](https://arxiv.org/abs/2501.17148)
5. Bulut, It's the Problem, Not the Path: Budget and Difficulty Confounds in LLM Reasoning Trajectories. [arXiv:2609.03436](https://arxiv.org/abs/2609.03436)
6. Subhnil et al., Effectiveness of Hidden-State Probes for Localizing Reasoning Failures. [arXiv:2610.22046](https://arxiv.org/abs/2610.22046)
7. Yuan et al., Hidden Error Awareness in Chain-of-Thought Reasoning: The Signal Is Diagnostic, Not Causal. [arXiv:2605.09502](https://arxiv.org/abs/2605.09502)
8. Duan et al., Circular Reasoning: Understanding Self-Reinforcing Loops in Large Reasoning Models. [arXiv:2601.05693](https://arxiv.org/abs/2601.05693)
9. Pipis et al., Wait, Wait, Wait... Why Do Reasoning Models Loop? [arXiv:2512.12895](https://arxiv.org/abs/2512.12895)
10. Jiang et al., Adaptive Entropy-Sparing for Efficient Reasoning. [arXiv:2611.11901](https://arxiv.org/abs/2611.11901)
11. Yang et al., Dynamic Early Exit in Reasoning Models. [arXiv:2504.15895](https://arxiv.org/abs/2504.15895)
12. Liu and Wang, Answer Convergence as a Signal for Early Stopping in Reasoning. [arXiv:2506.02536](https://arxiv.org/abs/2506.02536)
13. Lotfi et al., Quantized Reasoning Models Think They Need to Think Longer, but They Do Not. [arXiv:2606.00206](https://arxiv.org/abs/2606.00206)
