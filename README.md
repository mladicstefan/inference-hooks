# inference-hooks

Reasoning models often keep thinking after they have the answer. These scripts hook a GGUF model in llama.cpp, warn when that may be happening, and save the activations.

![The two warning rules, then the trial answers and first warnings of 64 answers by each model version](docs/settled.gif)

## Approach

1. **Force an answer.** Every 1,024 tokens, close the thinking in a second slot and let the model complete `The final answer is \boxed{`. This is a trial answer. Its confidence is the geometric mean of its token probabilities ([DEER](https://arxiv.org/abs/2504.15895)).
2. **Warn.** Fire after 3 equal trial answers in a row with a confidence of at least 0.9 ([Liu and Wang](https://arxiv.org/abs/2506.02536)), or after 12,288 tokens without a sure one. This needs no training and no answer key.
3. **Save the state.** Write any tensor you name and the top 20 next tokens to Parquet, for every token. The warning does not use these yet.

## What we found

We ran UkisAI's Swift Qwen4 35B-A3B at 2.75 bits (IQ2_S) and 3.25 bits (IQ3_XXS) on 16 hard AIME problems, 4 tries each. IQ2_S got 53 of 64 right and IQ3_XXS got 55. We forced the trial answers afterwards, from the saved tokens.

### Confidence finds long thinking, not overthinking

![Confidence of every trial answer, IQ2_S on the left and IQ3_XXS on the right](docs/confidence.png)

One row per answer, one cell per trial answer. Dark is sure, the dot is the first warning. Past 12,288 tokens, it fires on all 10 unfinished answers, but also on 52 of the 53 that end right.

### A quarter to a third of the thinking comes after the right answer

![Trial answers in the long answers, coloured by right, same wrong answer and new wrong answer](docs/types.png)

The same trial answers, coloured with the answer key. Blue at the end of a row is thinking after the right answer: 23% (IQ2_S) and 34% (IQ3_XXS) of all thinking in right answers. Stopping early still costs right answers, and our rules are not clearly better than a fixed token limit.

### In one answer, the activations show the model starting over

<img src="docs/heatmap.png" width="620" alt="Entropy over one answer, and the similarity of the model's state between all parts of it">

One IQ2_S answer compared with itself. Each cell is the cosine similarity of the last hidden state between two stretches of 240 tokens. Red far from the diagonal means that the model came back to an earlier state.

The first 6,000 tokens are a search for an approach. The trial answer is right from about token 19,500. Near 28,500 the state looks like that search again, the entropy rises, and the next trial answer is wrong. The answer still ends right.

This is one answer. The next step is to test on all 64 whether such a restart predicts a changed trial answer better than confidence does.

## Limits

- We stopped at 131,072 tokens. UkisAI allows [250,000](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B), and right answers were still rising with the limit.
- We tested only low-bit weights, because those are what people download.
- 16 problems only show large differences.

All numbers are in [results.MD](results.MD).

## Run

You need [uv](https://docs.astral.sh/uv/), CMake 3.20, GCC 15 or newer, and llama.cpp:

```sh
git clone --depth 1 --branch b13759 https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build --target llama llama-server -j
cmake -B build -DLLAMA_CPP="$PWD/llama.cpp" && cmake --build build -j
```

### Warn while the model thinks

```sh
llama.cpp/build/bin/llama-server -m model.gguf -np 2 -c 8192 --temp 0 --port 8080 &
uv run interp/settled.py http://localhost:8080 -ask "Grace weighs 125 pounds. Alex weighs 2 pounds less than 4 times what Grace weighs. What are their combined weights in pounds?" -every 128 -max 1400
```

### Save activations

```sh
# ids.txt holds token ids such as [2, 90448, 6982]
build/capture model.gguf ids.txt out.cap l_out-5,l_out-23
uv run interp/read.py out.cap   # writes out.parquet

# Qwen4 has four residual streams and calls them l_last-5, 8,192 values per token for all four
build/capture qwen4.gguf ids.txt out.cap l_last-5,l_last-23

# several texts at once, each with its own file
build/capture model.gguf a.txt,b.txt,c.txt,d.txt a.cap,b.cap,c.cap,d.cap all

# then run the cells of src/explore.py to draw the charts
uv sync --group notebook
```

### Go back to any token

```sh
# -every 1024 also saves checkpoints to out.state, -n generates new tokens
build/capture model.gguf ids.txt out.cap all -every 1024 -n 500

# replay from token 700 and save other tensors, or generate 200 other tokens from there
build/capture model.gguf out.state deep.cap l_out-23 -at 700
build/capture model.gguf out.state other.cap all -at 700 -n 200 -temp 1

# checks on your model that a restored state gives the same numbers, bit for bit
uv run interp/test_restore.py model.gguf
```

### Compare two models

An example with charts: [base Qwen4 against its fine-tune Swift](base-vs-swift.MD).

```sh
# the same token ids for both, one file per text
for x in ids/*.txt; do
    build/capture base.gguf $x base/$(basename $x .txt).cap all
    build/capture new.gguf $x new/$(basename $x .txt).cap all
done
uv run interp/diff.py base.gguf new.gguf base new out   # activations, experts, KL divergence
uv run interp/weights.py base.gguf new.gguf out/weights.parquet

# where they first write a different token on their own: capture with -n first, without shared text
uv run interp/split.py base.gguf live-base live-new out/splits.parquet
```

`all` saves these for every token, in about 30 KB for Qwen4 35B:

| What | Tensors | Saved as |
|---|---|---|
| Residual stream after every attention and FFN block | `ffn_inp`, `l_out` (Qwen4: `hc_combine`, `l_last`) | exact length and a sketch of 64 numbers |
| Experts of every token and their weights | `ffn_moe_topk`, `ffn_moe_weights` | in full |
| How much linear attention keeps and writes, per head | `gate`, `beta_sigmoid` | in full |
| Last hidden state, which gives all logits | `result_norm` | in full |

For linear probes and SAEs, name the layer (`l_out-20`, or `l_last-20` for Qwen4) to save the full vectors. Train and test on replayed tokens of the same file, because generated tokens give slightly different activations.

A sketch adds every value to one of 64 sums with a random sign. The difference of two sketches is the sketch of the difference, so two files can be compared without the full vectors, which would take 1.6 MB per token. One length from a sketch is off by about 9%, a mean over many tokens is not.
