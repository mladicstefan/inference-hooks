# Model diffing: base Qwen4 35B-A3B against Swift

Swift is UkisAI's fine-tune of Qwen4 35B-A3B. This page compares the two checkpoints in weight space, in activation space and in their output distributions.

This is a first version. Charts 1 to 7 cover 4 of the 16 sequences, with 18,338 tokens. The runs that separate the fine-tuning update from the quantization error are still going.

## Setup

Both checkpoints are quantized to IQ3_XXS. Activations are teacher-forced on the same token ids: 16 AIME problems with CoT rollouts sampled from Swift, truncated at 8,192 tokens.

The main comparison is base against Swift, in orange. Base against base, in grey, is a control. It gives the noise floor, the difference that appears without any change to the model.

| Colour | Comparison | Isolates |
|---|---|---|
| Orange | Base against Swift, both IQ3_XXS | Fine-tuning update and quantization error together |
| Grey, control | Base against base | Noise floor of the inference numerics |
| Blue | Base against Swift, with the 100 changed tensors in BF16 | Fine-tuning update alone, so far in chart 8 and in the section on suppressed words |

The control does not involve Swift. Weights and token ids are the same in both runs. The only difference is the prefill chunk size (`-ub`), 256 tokens per forward pass against 512. In exact arithmetic the difference would be 0. An effect in orange counts only where it is above grey.

Intervals are 95% cluster bootstrap intervals over sequences. With 4 sequences they are a rough guide.

## Results

- **Suppressed words.** The fine-tuning update lowers words that open an alternative, such as "but", "or", "wait" and "maybe". It does not lower "check" and "verify". Details are in [Suppressed words](#suppressed-words).
- **Weights.** 100 of 912 tensors differ, all of them attention and Gated DeltaNet projections. Embeddings, routers and experts are identical.
- **Update size.** The update has a relative Frobenius norm of about 0.1%. At IQ3_XXS, the 80 quantized tensors differ by 2% to 12%, so quantization error dominates the weight diff.
- **Residual stream.** The relative L2 distance of the final `resid_post` is 16%, against a noise floor of 9%.
- **Output distribution.** Top-1 agreement is 96.3%, against 98.1% for the noise floor.
- **Generation.** Under greedy decoding, all 16 prompts diverge after 2 to 56 generated tokens.

Orange does not show how much of an effect comes from the fine-tuning update. The BF16 runs will show that.

## Suppressed words

![Mean change of the log-probability of 382 words, base against Swift on the left and the control on the right](docs/diff-words.png)

Each dot is one word. The height is the mean change of its log-probability from base to Swift, over all CoT positions.

| Words | Change minus that of the other words, nats | Control |
|---|---|---|
| 21 overthinking markers, black | -0.315 (-0.331 to -0.300) | +0.001 (-0.002 to +0.005) |
| 12 of them that open an alternative | -0.404 (-0.423 to -0.385) | +0.001 (-0.003 to +0.006) |
| "check", "verify", "double", orange | +0.033 (+0.021 to +0.043) | +0.003 (-0.004 to +0.009) |

**Method.**

1. The two checkpoints differ only in the 100 tensors that the fine-tuning changed, stored in BF16. All other tensors are byte-identical, so they have the same quantization error.
2. Both are teacher-forced on the same 7 AIME rollouts by Swift, with 48,877 CoT tokens.
3. At every CoT position, the log-probability in base is subtracted from the one in Swift, for the full vocabulary. The mean over positions is taken per rollout, then over rollouts.
4. The chart shows the 382 words that have a probability above 1% in one of the checkpoints at least once in 5 or more rollouts. Upper case, lower case and a leading space are merged.
5. The control compares base with base on 4 rollouts with 14,263 CoT tokens. No word changes by more than 0.06 nats there.

**Reading.** The median of the other words is +0.30 nats, and "but" is at -0.47. A word is unlikely at most positions, so this metric mostly reflects low probabilities. The distance from the other words matters, not the sign.

**The list is independent of this data.** The black dots are the words of [Lotfi et al.](https://arxiv.org/abs/2606.00206), who published 50 overthinking markers. All 21 that occur often enough lie below 355 of the 358 other words. UkisAI [describes the training](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) as a penalty on high-entropy tokens that were linked to overthinking, without naming them.

**Not tested yet.** The groups in the last two rows of the table were chosen after looking at these rollouts. They are now fixed for a test on new rollouts by both checkpoints, on AIME 2026, GPQA Diamond and LiveCodeBench. This section does not show that these words are the reason for Swift's shorter CoT.

## Charts

### 1. KL divergence

![Complementary CDF of the per-token KL divergence](docs/diff-kl.png)

KL(Swift ‖ base) at every token position, over the full vocabulary of 248,320. 5.3% of the positions have a KL divergence above 0.1 nats, against 1.3% for the noise floor.

| | Mean KL, nats | Top-1 agreement |
|---|---|---|
| Base against base (control) | 0.012 (0.008 to 0.015) | 98.1% (97.9% to 98.3%) |
| Base against Swift | 0.030 (0.023 to 0.036) | 96.3% (95.7% to 96.8%) |

### 2. Residual stream distance by layer

![Relative L2 distance of resid_post at every layer](docs/diff-layers.png)

L2 distance between the two `resid_post` activations, divided by the norm in base and averaged over tokens. It peaks at layer 24, with 21% against a noise floor of 12%. The norms match: at layer 24 the mean is 39.5 in base and 39.6 in Swift. The difference is in direction, with a mean cosine similarity of 0.97.

### 3. Residual stream distance by layer and position

![Relative L2 distance at every layer and token position of one sequence](docs/diff-tokens.png)

The metric of chart 2 for one sequence. The two maps correlate with r = 0.83 over 233 windows of 32 tokens, averaged over layers 20 to 39. Most positions with a large difference are therefore sensitive to any perturbation, and not specific to Swift.

### 4. Per-block attribution

![Attribution of the final residual difference to every block](docs/diff-blocks.png)

The difference in each block's write to the residual stream, projected onto the final residual difference. The shares sum to 100%. Attention at layers 36, 33 and 29 and the MoE block at layer 39 account for 58%. The MoE weights are identical, so their share is a downstream effect of changed inputs.

### 5. Mean activation difference

![Share of the residual difference explained by its mean](docs/diff-constant.png)

Share of the squared norm of the `resid_post` difference that its mean over tokens explains. It peaks at 14% at layer 11, and the noise floor stays below 0.3%. Most of the difference depends on the context, so a constant steering vector would not reproduce it.

### 6. Expert overlap

![Jaccard index of the top-8 experts at every layer](docs/diff-experts.png)

Jaccard index of the top-8 expert sets, out of 256 experts per layer. The mean over layers is 0.88, against 0.93 for the noise floor. The routers are identical, so the routing differs only through the residual stream.

### 7. Gated DeltaNet gates

![Mean absolute difference of decay and write strength](docs/diff-memory.png)

Mean absolute difference per head of the decay and the write strength, in the 30 Gated DeltaNet layers. The maximum over layers is 0.010 for the decay and 0.022 for the write strength. The noise floor reaches 0.006 and 0.013.

### 8. Weight diff

![Relative Frobenius norm of the difference for every changed tensor](docs/diff-weights.png)

Relative Frobenius norm of the difference for each of the 100 changed tensors, on a log scale. The median stable rank of the update is 21, about 3% of the value for a Gaussian random matrix of the same shape. 20 tensors are stored in BF16 in both IQ3_XXS files, so their orange dots are hidden behind the blue ones.

### 9. First divergent token

![Generated tokens before the first divergence for every prompt](docs/diff-splits.png)

Free-running generation of 512 tokens per prompt with greedy decoding. This run is separate from the teacher-forced activations. The control in this chart is a different one: base generated 4 of the prompts twice with the same settings, and the outputs were identical. It does not cover another chunk size, so this chart has no noise floor. Base may also diverge from itself with another chunk size.

## Limitations

- The rollouts were sampled from Swift, so they are off-policy for base.
- The sequences cover one domain, with 16 prompts and only the first 8,192 tokens of each rollout.
- The base file came with an n-gram table at a lower precision. Both checkpoints use Swift's table here.
- Charts 2 to 5 are computed from 64-bucket count sketches of the residual stream. The relative standard error of one norm is about 9%, and it averages out over tokens.
- The BF16 tensors come from the files of unsloth for base and bartowski for Swift. The 20 tensors that are BF16 in the IQ3_XXS files are identical there.

## Further research

**On-policy rollouts for both models.** All rollouts here were sampled from Swift. Sample one rollout from base for each of the same 16 prompts, with the same sampling settings and the same limit of 8,192 tokens. Then teacher-force both checkpoints on this second set, together with the control, and report every metric separately for each set.

- A difference that appears on both sets does not depend on which of the two models wrote the text.
- A difference that appears on one set only depends on the author of the text.
- Both sets are still AIME problems, so this does not test other domains.

The estimated GPU time is at most 8 minutes for the rollouts, with llama-server at 292 tokens/s over four requests, and 13 minutes for the 32 replays without the control. The rollouts need no activation capture, because the replays do that.

## Reproduce

[`src/explore_diff.py`](src/explore_diff.py) draws the charts from the tables in `runs/base-swift/`. `interp/diff.py`, `interp/weights.py` and `interp/split.py` write the tables. The commands are in the [README](README.md#model-diffing).
