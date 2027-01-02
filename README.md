# inference-hooks

Activation capture and model diffing for GGUF models in llama.cpp, and an early-exit monitor for overthinking in chain-of-thought (CoT) models. It hooks the ggml graph through the public eval callback, so llama.cpp needs no patches.

| | |
|---|---|
| **Activation capture** | Per-token caching of any tensor in the graph: `resid_mid` and `resid_post` at every layer, MoE routing, Gated DeltaNet gates, final hidden state |
| **State checkpointing** | Bit-exact restore of the KV cache and the recurrent state at any token, to replay with other hook points or to resample the continuation |
| **Model diffing** | Teacher-forced comparison of two checkpoints: KL divergence, residual stream distance, per-block attribution, expert overlap, weight diff |
| **Early-exit monitor** | Forced trial answers and an answer-convergence rule, without training or labels |

All outputs are Parquet. SAEs, activation steering, directional ablation and weight editing are not implemented.

## Results

### Model diffing: base Qwen4 35B-A3B against Swift

> [!IMPORTANT]
> **Disclaimer. The full benchmarks were not run, and nothing was repeated many times.** The answers cover all 30 problems of AIME 2026, but only 50 of the 198 problems of GPQA Diamond and 50 of the 1,055 problems of LiveCodeBench. The 50 LiveCodeBench problems come from the newest 175. Each model answered each problem once at each precision. Only 28 of the AIME problems got more answers per model, three more at 8 bits and four more at about 3 bits. Accuracy and reasoning length are therefore rough estimates from a small sample. They are not benchmark scores and cannot be compared directly with the scores that UkisAI or others report.

Swift is UkisAI's fine-tune of Qwen4. Only 100 of 912 tensors differ, all of them attention and Gated DeltaNet projections. Embeddings, routers and experts are identical. The update has a relative Frobenius norm of about 0.1% and a median stable rank of 21.

The comparison uses two files made for this test. Both contain the Q8_0 weights of Swift, and all 100 tensors that the fine-tuning changed are stored in BF16, with the published values of base in one file and those of Swift in the other. The other 812 tensors are identical, so the fine-tuning update is the only difference. Neither file is a released model, and neither is the full BF16 model. All figures, methods and limitations at 8 bits are in [base-vs-swift-8bit.MD](base-vs-swift-8bit.MD).

An earlier comparison used weights of about 3 bits and the same 100 tensors in BF16. Its page is [base-vs-swift.MD](base-vs-swift.MD). All findings on the same text hold at both precisions, with nearly the same size.

**The update lowers words that open an alternative.** Both checkpoints were teacher-forced on the same 256 answers to 128 problems of AIME 2026, GPQA Diamond and LiveCodeBench. The log-probability of 12 words such as "but", "or", "wait" and "maybe" falls by 0.48 nats (0.46 to 0.49) relative to the other words. The drop has about the same size on all three benchmarks. In the control, base against base on all 256 answers, the change is 0.001 (0.000 to 0.003). "Check" and "verify" do not fall. This was a prediction from older data, written down before the first new replay at 3 bits.

One fixed logit shift for these words and `</think>`, fitted on half of the problems, removes 29% (27% to 30%) of the KL divergence above the control on the other half. The rest of the change depends on the context.

![Mean change of the log-probability of 1,607 words from base to Swift at 8 bits](docs/q8-words.png)

**The update makes an earlier stop more likely.** On the same text, the probability of `</think>`, summed over the reasoning, is 34% higher in Swift (28% to 42%). The control gives 2% (-1% to 5%).

![Change of the summed probability of the end of the reasoning at 8 bits, by benchmark and author of the text](docs/q8-end.png)

**The residual stream shifts in a direction that the problems share.** The mean difference over the problems does not cancel out. It reaches 2.16% of the activation norm at the last layer (2.12% to 2.20%), against 0.07% (0.03% to 0.10%) in the control.

![Length of the mean difference of resid_post at 8 bits, by layer and position](docs/q8-direction.png)

**Swift reasons for fewer tokens in its own answers.** Over 130 problems it writes 34% fewer reasoning tokens than base (22% to 46%) and 27% fewer hesitation words per 1,000 reasoning tokens (17% to 37%). Hesitation words are "but", "wait", "hmm" and "actually". The length differs clearly on GPQA Diamond and LiveCodeBench. On AIME 2026, with four answers per problem, it is 13% shorter per problem (4% to 22%), but the total number of tokens is not clearly lower.

![Reasoning tokens and hesitation words per problem at 8 bits, base against Swift](docs/q8-own.png)

**The accuracy does not clearly change.** Of 130 problems, base has 115 correct, 12 wrong and 3 truncated. Swift has 109 correct, 20 wrong and 1 truncated (exact p = 0.15). On AIME 2026, with four answers to 28 of the problems, Swift solves 107 of 112 and base 105, which is not a clear difference (-2.7 to +7.1 points).

**It is open whether Swift loses useful doubt.** One digit of an intermediate result was changed in 35 places of correct answers, and both checkpoints continued the text. Swift corrects 73% of these errors and base 77%, a difference of -4.1 points (-9.6 to +0.7). At 3 bits it is 75% against 71%, a difference of +3.6 points (-1.2 to +9.1). On the same texts without an error, Swift writes 15% fewer of the 12 words (5% to 24%). The test covers wrong digits, not wrong ideas.

![Share of planted errors that each checkpoint corrects at 8 bits, and the 12 words per 1,000 tokens](docs/q8-plant.png)

**A linear probe finds the same signal in both checkpoints.** One logistic probe per layer reads the residual stream of base and predicts whether the next token is one of the 12 words. It is trained on half of the problems and tested on the other half. The AUC is 0.93 at the best layer, and 0.89 for the current token and its position alone. The same probe, without new training, has the same AUC on Swift within 0.001 at every layer. Swift writes these words less often, but this gives no sign that it judges better when an alternative is useful.

![AUC of a linear probe for the 12 words by layer at 8 bits, and the change of its score](docs/q8-probe.png)

**What this does not show.**

- The overall change is small. The mean KL divergence in the reasoning is 1.55 times that of the control. Under greedy decoding, the texts of base and Swift first differ after a median of 15.5 tokens, and the control does so after 24. This difference is not clear.
- Nothing here shows why the reasoning is shorter. At 3 bits, base with the 12 words lowered by the same amount writes 25% fewer of them, but its reasoning on AIME 2026 is not clearly shorter, -10% (-22% to +3%).
- GPQA Diamond and LiveCodeBench have one answer per problem. This is too few to show a small difference in accuracy.
- The word test covers math, science and competitive programming. It does not cover agentic tasks or everyday chat.
- 8 bits are not full precision. Only the 100 changed tensors and the n-gram table are in BF16.

### Overthinking in Swift at IQ2_S and IQ3_XXS

![The two warning rules, then the trial answers and first warnings of 64 answers by each model version](docs/settled.gif)

16 AIME problems with 4 rollouts each, at 2.75 and 3.25 bits per weight. IQ2_S solves 53 of 64 and IQ3_XXS 55. All numbers are in [results.MD](results.MD).

**Method.** Every 1,024 tokens, a second slot closes the CoT and forces `The final answer is \boxed{`. The confidence of this trial answer is the geometric mean of its token probabilities ([DEER](https://arxiv.org/abs/2504.15895)). The monitor fires after 3 equal trial answers in a row with a confidence of at least 0.9 ([Liu and Wang](https://arxiv.org/abs/2506.02536)), or after 12,288 tokens without a confident one.

**Confidence tracks CoT length, not overthinking.** Past 12,288 tokens, the monitor fires on all 10 unfinished rollouts, but also on 52 of the 53 that end correct.

![Confidence of every trial answer, IQ2_S on the left and IQ3_XXS on the right](docs/confidence.png)

**23% (IQ2_S) and 34% (IQ3_XXS) of the CoT in correct rollouts comes after answer convergence.** Early exit still loses correct answers, and the rules are not clearly better than a fixed token budget.

![Trial answers in the long rollouts, coloured by correct, same wrong answer and new wrong answer](docs/types.png)

**One rollout restarts its search.** The figure shows the cosine self-similarity of the final hidden state between windows of 240 tokens in one IQ2_S rollout. The trial answer is correct from about token 19,500. Near token 28,500 the state returns to the region of the opening search, the next-token entropy rises, and the next trial answer is wrong. The rollout still ends correct.

<img src="docs/heatmap.png" width="620" alt="Next-token entropy over one rollout, and the cosine self-similarity of the final hidden state">

### Limitations

- The token budget was 131,072. UkisAI allows [250,000](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B), and accuracy was still rising with the budget.
- Only low-bit quantizations were tested.
- 16 problems have the power to show large effects only.
- The restart is one rollout, found after the fact.

## Next

None of this is implemented yet.

1. **Feature localization.** Find the layers and directions that separate loops and restarts from normal reasoning, with linear probes and difference-in-means directions. Test on all 64 rollouts whether they predict a changed trial answer better than confidence does.
2. **Causal validation.** Intervene on these directions at inference time with activation steering and directional ablation.
3. **Weight editing.** If ablation helps, make it permanent with weight orthogonalization.

## Setup

You need [uv](https://docs.astral.sh/uv/), CMake 3.20, GCC 15 or newer, and llama.cpp:

```sh
git clone --depth 1 --branch b13759 https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build --target llama llama-server -j
cmake -B build -DLLAMA_CPP="$PWD/llama.cpp" && cmake --build build -j
```

## Usage

### Activation capture

```sh
# ids.txt holds token ids such as [2, 90448, 6982]
build/capture model.gguf ids.txt out.cap l_out-5,l_out-23
uv run interp/read.py out.cap   # writes out.parquet

# Qwen4 has 4 hyper-connection streams: resid_post is l_last-N with d = 4 x 2,048
build/capture qwen4.gguf ids.txt out.cap l_last-5,l_last-23

# batched, one output file per sequence
build/capture model.gguf a.txt,b.txt,c.txt,d.txt a.cap,b.cap,c.cap,d.cap all

# one after the other, with the model loaded once
build/capture model.gguf a.txt,b.txt a.cap,b.cap all -each

# a MoE model that does not fit on the GPU: experts in RAM, 4,500 MiB of them cached on the GPU
build/capture model.gguf ids.txt out.cap all -moe 4500 -ub 2048
```

An unknown tensor name prints all hook points of the model. `all` caches this set, about 30 KB per token for Qwen4 35B:

| Activation | Tensors | Stored as |
|---|---|---|
| `resid_mid`, `resid_post` | `ffn_inp`, `l_out` (Qwen4: `hc_combine`, `l_last`) | L2 norm and a 64-bucket count sketch, float32 |
| Top-k experts and their routing weights | `ffn_moe_topk`, `ffn_moe_weights` | float16 |
| Gated DeltaNet decay (log) and write strength, per head | `gate`, `beta_sigmoid` | float16 |
| Final hidden state after the norm | `result_norm` | float16 |

Count sketches are linear, so activation differences can be computed across files. The relative standard error of one norm is about 9%. The full residual stream would take 1.6 MB per token.

For linear probes and SAEs, name the layer to cache the full vectors. Train and evaluate on teacher-forced activations of the same quantization. Activations from generation differ slightly because of the batch size.

`src/explore.py` and `src/explore_diff.py` are the notebooks for the figures. They need `uv sync --group notebook`.

### State checkpointing

```sh
# checkpoint every 1,024 tokens into out.state, and generate 500 tokens
build/capture model.gguf ids.txt out.cap all -every 1024 -n 500

# replay from token 700 with another hook point, or resample the continuation
build/capture model.gguf out.state deep.cap l_out-23 -at 700
build/capture model.gguf out.state other.cap all -at 700 -n 200 -temp 1

# checks that restored activations are bit-exact
uv run interp/test_restore.py model.gguf
```

If `-ngl` leaves layers on the CPU, two identical runs can differ by rounding errors, and then this check can fail. With `-moe`, every repeated run was identical.

### Model diffing

```sh
# teacher-force both checkpoints on the same token ids
for x in ids/*.txt; do
    build/capture base.gguf $x base/$(basename $x .txt).cap all
    build/capture new.gguf $x new/$(basename $x .txt).cap all
done
uv run interp/diff.py base.gguf new.gguf base new out                 # activations, routing, KL
uv run interp/where.py base.gguf base new out                         # word groups by position and entropy
uv run interp/shift.py base.gguf base new control out                 # one fixed logit shift per token
uv run interp/probe.py base new control out                           # linear probe per layer, control is base with another -ub
uv run interp/weights.py base.gguf new.gguf out/weights.parquet       # weight diff
# with an NVIDIA GPU: uv run --extra gpu interp/weights.py ...

# first divergent token under greedy decoding, from free-running captures made with -n
uv run interp/split.py base.gguf prompts live-base live-new out/splits.parquet
```

Both checkpoints need the same architecture and tokenizer. To get a noise floor, diff one checkpoint against itself with another `-ub`. `diff.py` splits every text into prompt, thinking and answer. It stops if the SHA-256 of the token ids differs between the two captures of a text.

To let both models answer the same problems first (AIME 2026, LiveCodeBench or GPQA Diamond):

```sh
uv run interp/bench.py aime train-00000-of-00001.parquet bench/aime.prompts.jsonl   # downloaded from MathArena/aime_2026
uv run interp/bench.py http://localhost:8080 bench/aime.prompts.jsonl bench/aime/base.jsonl
uv run interp/score.py bench base.gguf   # accuracy, reasoning length and hesitation words, in answers.parquet
```

`score.py` runs the code of LiveCodeBench answers in a sandbox, which needs `bwrap` and `systemd-run`.

### Early-exit monitor

```sh
llama.cpp/build/bin/llama-server -m model.gguf -np 2 -c 8192 --temp 0 --port 8080 &
uv run interp/settled.py http://localhost:8080 -ask "Grace weighs 125 pounds. Alex weighs 2 pounds less than 4 times what Grace weighs. What are their combined weights in pounds?" -every 128 -max 1400
```
