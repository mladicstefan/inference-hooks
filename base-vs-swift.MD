# Model diffing: base Qwen4 35B-A3B against Swift

Swift is UkisAI's fine-tune of Qwen4 35B-A3B. This page compares the two checkpoints in weight space, in activation space and in their output distributions. The main subject is the reasoning tokens. The final answers only show whether the accuracy fell.

The runs are not finished. This page gets an update after each step.

| Step | State on 2026-12-31, 02:50 |
|---|---|
| Answers of both checkpoints to 130 problems of AIME 2026, GPQA Diamond and LiveCodeBench | Done |
| Replay of 256 answers to 128 of these problems through both checkpoints | Done |
| Control for the replay | Done for 26 of the 128 problems. The rest is running |
| Activation charts for the new answers | Not started, the charts below are from an [earlier comparison](#earlier-comparison-at-iq3_xxs) |

## Results so far

- **Suppressed words.** On the same text, the fine-tuning update lowers words that open an alternative, such as "but", "or", "wait" and "maybe". It does not lower "check" and "verify". This was a prediction from older data. The drop has about the same size in math, science and code, and shows in all 123 problems where these words are likely. In the control the same words do not move.
- **Size of the change.** The mean KL divergence in the reasoning is only 1.5 times that of the control. The fine-tuning update is small, and the word shift stands out because it always has the same direction.
- **Own answers.** Swift writes fewer hesitation words per 1,000 reasoning tokens on all three benchmarks. Its mean reasoning length is 54% lower on GPQA Diamond, although 13 of the 50 answers are longer. On AIME 2026 and LiveCodeBench the sample is too small to show a difference in length.
- **Accuracy.** Of 130 problems, Swift has 103 correct, 24 wrong and 3 truncated. Base has 114 correct, 13 wrong and 3 truncated. Swift is behind on all three benchmarks, and no single benchmark shows a significant difference. This points to a lower accuracy of Swift at about 3 bits, but one answer per problem does not settle it.
- **Weights.** 100 of 912 tensors differ, all of them attention and Gated DeltaNet projections. Embeddings, routers and experts are identical.

These results do not show that the suppressed words are the reason for the shorter reasoning.

## Setup

**Checkpoints.** Both start from ISTA-DASLab's IQ3_XXS quantization of base. The 100 tensors that the fine-tuning changed are stored in BF16, once from base and once from Swift. All other tensors are byte-identical, so the fine-tuning update is the only difference.

**Answers.** All 30 problems of AIME 2026, 50 random problems of GPQA Diamond and 50 random problems of LiveCodeBench. Each checkpoint answers each problem once, with reasoning effort xhigh, temperature 1, top-p 0.95, top-k 20 and at most 131,072 tokens.

**Left out.** I-12 and II-12 were excluded before the first new answer. The four hesitation words had been chosen on older rollouts by Swift, and two of those were on these problems. This reason concerns the word test and not the accuracy. Both checkpoints therefore answered these two problems later, after the results of the other 28 were known. They count for the accuracy, which covers all 30 problems. The word test, the hesitation words and the reasoning length cover the other 28.

**Replay.** Both checkpoints are teacher-forced on both answers to 28 problems of AIME 2026, 50 of GPQA Diamond and 50 of LiveCodeBench. These 256 answers have 3,666,432 reasoning tokens. The SHA-256 of the token ids is compared for every answer, so both checkpoints read the same text.

**Control.** Base against base on the same token ids. The only difference is the prefill chunk size (`-ub`), 256 tokens per forward pass against 512. In exact arithmetic the difference would be 0. The control gives the noise floor of the inference numerics. The answers to LiveCodeBench are replayed with 2,048 tokens per forward pass and with the experts in RAM, which is faster. Their control uses 1,024. Base and Swift always have the same settings for the same answer.

So far the control covers both answers to 26 problems, 9 of AIME 2026 and 17 of GPQA Diamond, with 702,158 reasoning tokens. They are a random third of the 78 problems of these two benchmarks. LiveCodeBench has no control yet. This order was chosen to get a result sooner, before any control result except for one answer. That answer, I-15 by Swift, is not part of the draw and is left out. All results with the control are preliminary until the other 102 problems are done.

**Statistics.** Intervals are 95% bootstrap intervals over problems. They give the uncertainty of a mean or a total, not the range of single problems. The two answers to one problem are always drawn together. The main test was written down before the first new answer, and the word groups before the first new replay. An early look at 37 of the answers to AIME 2026 and GPQA Diamond changed neither. LiveCodeBench was replayed last, after the result on the other two was known, with the same word groups.

## Suppressed words

![Mean change of the log-probability of 1,578 words from base to Swift](docs/diff-words.png)

Each dot is one word. The height is the mean change of its log-probability from base to Swift, over all reasoning positions.

| Words | Change minus that of the other words, nats | Problems with this sign | Control, nats |
|---|---|---|---|
| 30 overthinking markers, black | -0.372 (-0.388 to -0.357) | 123 of 123 | -0.005 (-0.012 to +0.002) |
| 12 of them that open an alternative, black with a label | -0.485 (-0.501 to -0.472) | 123 of 123 | -0.004 (-0.012 to +0.002) |
| "check", "verify", "confirm", "double", orange | +0.046 (+0.040 to +0.052) | 106 of 113 | -0.001 (-0.008 to +0.006) |

The control moves none of the three groups. On the same 26 problems, Swift gives -0.355, -0.475 and +0.045. The problems that are missing in the third column have no position where a word of the group is likely.

| 12 words that open an alternative, by origin of the text | Change, nats |
|---|---|
| AIME 2026 | -0.444 (-0.463 to -0.425) |
| GPQA Diamond | -0.505 (-0.532 to -0.483) |
| LiveCodeBench | -0.489 (-0.512 to -0.469) |
| Answers by base | -0.479 (-0.492 to -0.466) |
| Answers by Swift | -0.481 (-0.495 to -0.468) |

**Reading.** The median of the other words is +0.33 nats, and "but" is at -0.50. A word is unlikely at most positions, so this metric mostly reflects low probabilities. The distance from the other words matters, not the sign.

**Word groups.** The black dots are words of [Lotfi et al.](https://arxiv.org/abs/2606.00206), who published 50 overthinking markers. That list does not depend on this data. The other two groups were chosen on 7 older rollouts by Swift, and then tested here on new problems.

**Selection.** The chart shows every word that has a probability above 1% in one of the checkpoints at least once in 32 or more problems. Upper case, lower case and a leading space are merged. Words that the tokenizer splits are not covered.

### Where the words are likely

![Net share of positions where Swift doubles or halves the probability of a word](docs/diff-vocabulary.png)

This chart covers only the positions where a word has a probability above 1% in one of the checkpoints. Their number is in brackets. The value is the share of positions where Swift at least doubles the probability, minus the share where Swift at least halves it.

The main test used four hesitation words and gives -21.5% (-23.0 to -20.2). It is -22.1% on AIME 2026, -17.8% on GPQA Diamond and -22.8% on LiveCodeBench. The control gives 0.0% (-0.2 to 0.0). On the same 26 problems, Swift minus control is -20.7 points (-24.5 to -16.4). The four words do not behave alike.

| Word | Net share | Control |
|---|---|---|
| but | -54.8% (-56.3 to -53.5) | -0.1% (-0.4 to +0.1) |
| hmm | -10.5% (-12.7 to -9.0) | 0.0% (-0.2 to +0.2) |
| wait | -7.9% (-8.5 to -7.3) | -0.2% (-0.4 to 0.0) |
| actually | +2.0% (+1.7 to +2.2) | +0.1% (0.0 to +0.3) |

"Actually" rises, so it did not belong in this group. "But" accounts for most of the effect.

The other two panels show the largest shifts that pass a sign-flip test over problems, at a false discovery rate of 5% (Benjamini-Hochberg). The test compares Swift with the control on the 26 problems that have both, and 79 of 1,578 words pass. These problems contain no code, so words that are typical of code cannot pass yet. The right panel shows all words that fall. All 8 of them belong to the 12 words that open an alternative.

### Position and uncertainty

![Change of the summed probability by fifth of the reasoning and by entropy of base](docs/diff-where.png)

UkisAI [says](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) that the training includes [adaptive entropy-sparing](https://arxiv.org/abs/2611.11901). That method penalizes high-entropy tokens in the late part of answers that are too long. A direct trace of it would be a larger drop late in the reasoning, and a larger drop where base is uncertain.

| Reasoning positions | 12 words that open an alternative | Control | 4 words that verify | Control |
|---|---|---|---|---|
| First fifth | -23.5% (-24.6 to -22.1) | +0.1% (-0.2 to +0.4) | +2.1% (+1.5 to +2.6) | -0.5% (-1.5 to +0.2) |
| Last fifth | -18.4% (-21.0 to -16.4) | +0.1% (-0.1 to +0.3) | +2.9% (+2.5 to +3.4) | +0.5% (0.0 to +1.0) |
| 10% with the highest entropy in base | -30.9% (-31.9 to -29.7) | +0.1% (-0.1 to +0.4) | +6.1% (+5.5 to +6.8) | +0.9% (+0.1 to +1.8) |
| Other 90% | -15.6% (-17.2 to -14.3) | 0.0% (-0.1 to +0.2) | +1.6% (+1.4 to +1.9) | 0.0% (-0.5 to +0.3) |

Only the second part fits. The drop is larger where base is uncertain. Late in the reasoning it is smaller than at the start, by 5.1 points (3.2 to 6.7). Among the uncertain positions alone, this gap is 0.1 points (-1.7 to +1.7). This does not rule the method out, because a late penalty can spread to the whole answer. It does not confirm it either. A constant logit shift per word would also have more effect at uncertain positions.

The four words that verify rise more in the last fifth than in the first. On the 26 problems with a control, that gap is 1.8 points (0.3 to 3.3) for Swift and 1.0 points (0.0 to 2.3) for the control. This trend may be noise.

The values are changes of the summed probability, from the 20 most likely tokens at each position. The 23 answers with fewer than 50 reasoning tokens are left out, 21 of them to LiveCodeBench.

### Size of the change

| Tokens | Mean KL divergence, base vs Swift | Control | Ratio |
|---|---|---|---|
| Reasoning | 0.0074 (0.0060 to 0.0095) | 0.0048 (0.0040 to 0.0060) | 1.54 (1.49 to 1.60) |
| Final answer | 0.0100 (0.0084 to 0.0121) | 0.0043 (0.0035 to 0.0054) | 2.31 (2.13 to 2.56) |
| Prompt | 0.196 (0.151 to 0.245) | 0.174 (0.143 to 0.208) | 1.12 (1.00 to 1.24) |

Both columns cover the 26 problems with a control. The top-1 token differs at 2.4% of the reasoning positions for Swift and at 1.9% for the control. Swift has the higher KL divergence in the reasoning of all 26 problems, but the numerics alone reach about two thirds of its value. The mean KL divergence is therefore a weak measure of this fine-tuning. The word test is less affected, because the numerics move a word up about as often as down.

## Own answers

![Reasoning tokens and hesitation words per problem, base against Swift](docs/diff-own.png)

Each dot is one problem. Below the diagonal, Swift has the lower value. The legend counts the problems on each side and gives the change of the mean with its 95% interval. A cross marks a truncated answer, whose length is a lower bound.

| Mean per answer | Base | Swift | Difference |
|---|---|---|---|
| Hesitation words per 1,000 reasoning tokens, AIME 2026 | 10.67 | 7.55 | -3.11 (-5.33 to -0.96) |
| Hesitation words per 1,000 reasoning tokens, GPQA Diamond | 13.43 | 11.10 | -2.33 (-4.35 to -0.32) |
| Hesitation words per 1,000 reasoning tokens, LiveCodeBench | 8.59 | 5.73 | -2.87 (-4.90 to -1.02) |
| Reasoning tokens, AIME 2026 | 15,244 | 14,334 | -910 (-5,856 to +4,229) |
| Reasoning tokens, GPQA Diamond | 9,593 | 4,437 | -5,156 (-10,644 to -1,575) |
| Reasoning tokens, LiveCodeBench | 24,109 | 19,190 | -4,919 (-11,493 to +1,341) |

Hesitation words are "but", "wait", "hmm" and "actually". Swift's reasoning is shorter in 19 of 28 AIME problems, 37 of 50 GPQA problems and 29 of 50 LiveCodeBench problems. It is longer in 9, 13 and 15. Single GPQA problems go from 86% fewer tokens to 28.5 times as many. A few very long answers dominate the means. The medians fall from 3,444 to 2,289 tokens on AIME, from 1,105 to 770 on GPQA Diamond and from 4,710 to 4,576 on LiveCodeBench.

**Lost answers.** llama-server ran out of GPU memory while base answered LiveCodeBench, and three unfinished answers were lost. They were generated again from the start. This favours short answers. In arc192_a the lost answer had 43,858 tokens and the new one has 15,379 reasoning tokens. The table and the chart use 43,858 for it, as a lower bound. With the new answer, the difference is -4,349 (-11,308 to +2,637).

## Accuracy

An answer is wrong if the checkpoint finished it and the result is not correct. It is truncated if it reached the limit of 131,072 tokens. All truncated answers were still in the reasoning, so they have no result.

| | Checkpoint | Correct | Wrong | Truncated |
|---|---|---|---|---|
| AIME 2026, 30 problems | Base | 30 | 0 | 0 |
| | Swift | 25 | 4 | 1 |
| GPQA Diamond, 50 problems | Base | 46 | 3 | 1 |
| | Swift | 45 | 5 | 0 |
| LiveCodeBench, 50 problems | Base | 38 | 10 | 2 |
| | Swift | 33 | 15 | 2 |
| All, 130 problems | Base | 114 | 13 | 3 |
| | Swift | 103 | 24 | 3 |

Both checkpoints have 3 truncated answers. The gap between them comes from wrong answers.

| | Only base correct | Only Swift correct | Exact p |
|---|---|---|---|
| AIME 2026 | 5 | 0 | 0.063 |
| GPQA Diamond | 3 | 2 | 1.0 |
| LiveCodeBench | 10 | 5 | 0.30 |
| All, not planned | 18 | 7 | 0.043 |

| | Base | Swift |
|---|---|---|
| AIME 2026, wrong | none | I-03, II-06, II-12, II-15 |
| AIME 2026, truncated | none | I-15 |
| GPQA Diamond, wrong | 010, 079, 113 | 079, 085, 102, 113, 130 |
| GPQA Diamond, truncated | 090 | none |
| LiveCodeBench, wrong | 3795, abc388_f, abc389_e, abc390_e, abc392_g, abc393_e, abc396_e, abc397_d, arc191_c, arc192_a | 3674, 3795, abc387_f, abc388_f, abc389_g, abc390_d, abc391_e, abc396_e, abc397_b, abc397_d, abc399_f, abc400_b, arc191_c, arc195_a, arc196_a |
| LiveCodeBench, truncated | arc190_c, arc193_d | arc190_c, arc193_d |

GPQA Diamond numbers are the rows of `gpqa_diamond.csv`, counted from 0.

**The two added problems.** On I-12 both checkpoints are correct. On II-12 base is correct and Swift is wrong. Without these two, AIME 2026 is 28 against 24 of 28 (exact p = 0.125), and the pooled numbers are 17 and 7 (exact p = 0.064).

**Errors of the LiveCodeBench tests.** Every rejected program was run again and checked. In abc397_d the test data has a wrong expected output, and both programs are right. In arc191_c several outputs are valid, but the tests accept only one. Swift's program is right there, and the one by base is too slow. The tables above do not include these corrections. With them, base has 39 correct and 9 wrong answers and Swift has 35 and 13, and the pooled numbers are 18 and 8 (exact p = 0.076).

UkisAI reports 94.0% for base and 95.3% for Swift on AIME 2026, 87.1% and 87.2% on GPQA Diamond, and 65.0% and 72.2% on LiveCodeBench. Those are means over three to five seeds with other token limits, on the full weights. The sample here points the other way, but it has one answer per problem and weights of about 3 bits.

## Earlier comparison at IQ3_XXS

This part is older and uses other files. Both checkpoints are plain IQ3_XXS quantizations, and each has its own quantization error. Charts 1 to 7 cover 4 rollouts by Swift on problems I-12 and II-12 of AIME 2025 and AIME 2026, with 18,338 tokens. New charts will replace them when the control for the new answers is finished.

| Colour | Comparison | Isolates |
|---|---|---|
| Orange | Base against Swift, both IQ3_XXS | Fine-tuning update and quantization error together |
| Grey, control | Base against base | Noise floor of the inference numerics |
| Blue | Base against Swift, with the 100 changed tensors in BF16 | Fine-tuning update alone, only in chart 8 |

An effect in orange counts only where it is above grey. Orange does not show how much of an effect comes from the fine-tuning update. Intervals are bootstrap intervals over 4 sequences, so they are a rough guide.

- **Update size.** The update has a relative Frobenius norm of about 0.1%. At IQ3_XXS, the 80 quantized tensors differ by 2% to 12%, so quantization error dominates the weight diff.
- **Residual stream.** The relative L2 distance of the final `resid_post` is 16%, against a noise floor of 9%.
- **Output distribution.** Top-1 agreement is 96.3%, against 98.1% for the noise floor.
- **Generation.** Under greedy decoding, all 16 prompts diverge after 2 to 56 generated tokens.

#### 1. KL divergence

![Complementary CDF of the per-token KL divergence](docs/diff-kl.png)

KL(Swift ‖ base) at every token position, over the full vocabulary of 248,320. 5.3% of the positions have a KL divergence above 0.1 nats, against 1.3% for the noise floor.

| | Mean KL, nats | Top-1 agreement |
|---|---|---|
| Base against base (control) | 0.012 (0.008 to 0.015) | 98.1% (97.9% to 98.3%) |
| Base against Swift | 0.030 (0.023 to 0.036) | 96.3% (95.7% to 96.8%) |

#### 2. Residual stream distance by layer

![Relative L2 distance of resid_post at every layer](docs/diff-layers.png)

L2 distance between the two `resid_post` activations, divided by the norm in base and averaged over tokens. It peaks at layer 24, with 21% against a noise floor of 12%. The norms match: at layer 24 the mean is 39.5 in base and 39.6 in Swift. The difference is in direction, with a mean cosine similarity of 0.97.

#### 3. Residual stream distance by layer and position

![Relative L2 distance at every layer and token position of one sequence](docs/diff-tokens.png)

The metric of chart 2 for one sequence. The two maps correlate with r = 0.83 over 233 windows of 32 tokens, averaged over layers 20 to 39. Most positions with a large difference are therefore sensitive to any perturbation, and not specific to Swift.

#### 4. Per-block attribution

![Attribution of the final residual difference to every block](docs/diff-blocks.png)

The difference in each block's write to the residual stream, projected onto the final residual difference. The shares sum to 100%. Attention at layers 36, 33 and 29 and the MoE block at layer 39 account for 58%. The MoE weights are identical, so their share is a downstream effect of changed inputs.

#### 5. Mean activation difference

![Share of the residual difference explained by its mean](docs/diff-constant.png)

Share of the squared norm of the `resid_post` difference that its mean over tokens explains. It peaks at 14% at layer 11, and the noise floor stays below 0.3%. Most of the difference depends on the context, so a constant steering vector would not reproduce it.

#### 6. Expert overlap

![Jaccard index of the top-8 experts at every layer](docs/diff-experts.png)

Jaccard index of the top-8 expert sets, out of 256 experts per layer. The mean over layers is 0.88, against 0.93 for the noise floor. The routers are identical, so the routing differs only through the residual stream.

#### 7. Gated DeltaNet gates

![Mean absolute difference of decay and write strength](docs/diff-memory.png)

Mean absolute difference per head of the decay and the write strength, in the 30 Gated DeltaNet layers. The maximum over layers is 0.010 for the decay and 0.022 for the write strength. The noise floor reaches 0.006 and 0.013.

#### 8. Weight diff

![Relative Frobenius norm of the difference for every changed tensor](docs/diff-weights.png)

Relative Frobenius norm of the difference for each of the 100 changed tensors, on a log scale. The median stable rank of the update is 21, about 3% of the value for a Gaussian random matrix of the same shape. 20 tensors are stored in BF16 in both IQ3_XXS files, so their orange dots are hidden behind the blue ones.

#### 9. First divergent token

![Generated tokens before the first divergence for every prompt](docs/diff-splits.png)

Free-running generation of 512 tokens per prompt with greedy decoding. This run is separate from the teacher-forced activations. The control in this chart is a different one. Base generated 4 of the prompts twice with the same settings, and the outputs were identical. This chart therefore has no noise floor. Base may also diverge from itself under other numerics.

## Limitations

New answers:

- The control covers 26 of the 128 problems so far, and none of LiveCodeBench.
- The control measures only the noise of the inference numerics. It does not show whether another fine-tune would lower the same words.
- The word test shows what the update does to the next-token distribution. It does not show that these words cause the shorter reasoning, or that Swift reasons better.
- There is one answer per problem and checkpoint, so a single long answer has a large effect on the means.
- The word test covers math, science and competitive programming. It does not cover agentic tasks or everyday chat.
- Outside the 100 BF16 tensors, the weights are quantized to about 3 bits. Full precision may behave differently.

Earlier comparison:

- All rollouts were sampled from Swift, so they are off-policy for base.
- There are 16 prompts from one domain, and only the first 8,192 tokens of each rollout.
- The base file came with an n-gram table at a lower precision. Both checkpoints use Swift's table here.
- Charts 2 to 5 are computed from 64-bucket count sketches of the residual stream. The relative standard error of one norm is about 9%, and it averages out over tokens.

The BF16 tensors come from the files of unsloth for base and bartowski for Swift. The 20 tensors that are BF16 in the IQ3_XXS files are identical there.

## Further research

1. **Constant logit shift.** Fit one shift per token on half of the problems, add it to base, and measure on the other half how much of the KL divergence to Swift disappears. The rest depends on the context.
2. **Linear probes.** Train a probe per layer on base to predict that one of the 12 words comes next. Then apply it to Swift, to see at which layer the signal changes.
3. **Planted errors.** Change one intermediate result in a correct answer, and measure how often each checkpoint corrects it.
4. **Lowered words.** Lower the 12 words in base with a logit bias. This tests whether they are enough to make the reasoning shorter.

## Reproduce

`interp/bench.py` and `interp/score.py` write and score the answers. `interp/diff.py`, `interp/weights.py` and `interp/split.py` write the other tables. The commands are in the [README](README.md#model-diffing).

[`src/explore_diff.py`](src/explore_diff.py) draws the charts of the earlier comparison from the tables in `runs/base-swift/`. The notebook for the new charts follows when the runs are finished.
