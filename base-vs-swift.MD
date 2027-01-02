# Model diffing: base Qwen4 35B-A3B against Swift

> [!IMPORTANT]
> **Disclaimer. The full benchmarks were not run, and nothing was repeated many times.** The answers cover all 30 problems of AIME 2026, but only 50 of the 198 problems of GPQA Diamond and 50 of the 1,055 problems of LiveCodeBench. The 50 LiveCodeBench problems come from the newest 175. Each model answered each problem once. Only 28 of the AIME problems got four more answers per model. Accuracy and reasoning length are therefore rough estimates from a small sample. They are not benchmark scores and cannot be compared directly with the scores that UkisAI or others report.

Swift is UkisAI's fine-tune of Qwen4 35B-A3B. This page compares the two checkpoints in weight space, in activation space and in their output distributions. The main subject is the reasoning tokens. The final answers only show whether the accuracy fell.

The weights here have about 3 bits. A later run repeats the comparison with [8-bit weights](base-vs-swift-8bit.MD), and its results are the more important ones. All findings on the same text hold at both precisions.

## Results

- **Suppressed words.** On the same text, the fine-tuning update lowers words that open an alternative, such as "but", "or", "wait" and "maybe". It does not lower "check" and "verify". This was a prediction from older data. The drop has about the same size in math, science and code, and shows in all 123 problems where these words are likely. In the control the same words do not move.
- **Earlier stop.** On the same text, the update raises the probability of `</think>`, summed over the reasoning, by 34% (28% to 42%). The control gives 0% (-1% to +2%). At positions where base gives `</think>` a probability of 3% to 10%, Swift doubles it. Other tokens with the same probability rise by 6%.
- **Size of the change.** The mean KL divergence in the reasoning is only 1.6 times that of the control, and the distance between the residual streams only 1.1 times. The fine-tuning update is small. The word shift stands out because it always has the same direction. Under greedy decoding, the texts of base and Swift first differ after a median of 14 tokens, and the control does so after 16.
- **Constant bias.** One fixed logit shift for 12 words and `</think>`, fitted on half of the problems, removes 33% (31% to 34%) of the KL divergence above the control on the other half. A shift for every token of the vocabulary removes 37%. The rest of the change depends on the context.
- **Own answers.** Swift writes fewer hesitation words per 1,000 reasoning tokens on all three benchmarks. Its mean reasoning length is 54% lower on GPQA Diamond, although 13 of the 50 answers are longer. On LiveCodeBench the sample is too small to show a difference in length. On AIME 2026 the single answers show none, but with four more answers per problem Swift's reasoning is 16% shorter (2% to 30%).
- **Linear probe.** A probe on the residual stream of base predicts whether the next token opens an alternative, with an AUC of 0.93 at the best layer. The same probe works equally well on Swift, within 0.001 at every layer. Swift therefore writes these words less often, but its activations separate the same positions as before. This gives no sign of a better judgment about when doubt is useful.
- **Planted errors.** Swift corrects a wrong digit in the reasoning about as often as base, 75% against 71%, a difference of +3.6 points (-1.2 to +9.1). It does so with 27% fewer of the 12 words on the same texts without an error. At [8 bits](base-vs-swift-8bit.MD#planted-errors) the difference is -4.1 points (-9.6 to +0.7), so a small loss is possible.
- **Accuracy.** Of 130 problems, Swift has 103 correct, 24 wrong and 3 truncated. Base has 114 correct, 13 wrong and 3 truncated. Swift is behind on all three benchmarks, and no single benchmark shows a significant difference. One answer per problem does not settle it. On AIME 2026 the gap does not repeat. With four more answers to 28 of the problems, Swift solves 107 of 112 and base 102, which is not a clear difference (-0.9 to +9.8 points).
- **Lowered words.** Base with the 12 words lowered by the fitted shift writes 25% fewer of them. Its reasoning is not clearly shorter, -10% (-22% to +3%) on AIME 2026.
- **Weights.** 100 of 912 tensors differ, all of them attention and Gated DeltaNet projections. Embeddings, routers and experts are identical.

These results do not show why Swift's reasoning is shorter. Lowering the 12 words in base gives no clear effect on the length. The higher probability of `</think>` was not tested in this way.

## Setup

**Checkpoints.** Both start from ISTA-DASLab's IQ3_XXS quantization of base. The 100 tensors that the fine-tuning changed are stored in BF16, once from base and once from Swift. All other tensors are byte-identical, so the fine-tuning update is the only difference.

| Tensors | Number | In the base file | In the Swift file |
|---|---|---|---|
| `attn_qkv_gate`, `ssm_out` in the 30 Gated DeltaNet layers | 60 | BF16 of base | BF16 of Swift |
| `attn_q`, `attn_k`, `attn_v`, `attn_output` in the 10 sparse attention layers | 40 | BF16 of base | BF16 of Swift |
| All others except the n-gram table, with the experts, routers and token embeddings | 811 | from the IQ3_XXS release of base | the same bytes |
| N-gram table | 1 | BF16 | the same file |

The BF16 values are the published weights. They are not reconstructed from quantized ones. The released IQ3_XXS files store 80 of the 100 tensors with 4 to 6 bits and 20 in BF16. These two files are not suited for this comparison. Each has its own quantization error, which changes the 80 quantized tensors by 2% to 12%. The update itself is about 0.1%.

Both files are therefore made for this test, and neither is a released model. The released IQ3_XXS file of Swift quantizes 80 of the fine-tuned tensors, so its accuracy may differ from the one on this page.

**Answers.** All 30 problems of AIME 2026, 50 random problems of GPQA Diamond and 50 random problems of LiveCodeBench. Each checkpoint answers each problem once, with reasoning effort xhigh, temperature 1, top-p 0.95, top-k 20 and at most 131,072 tokens.

**Left out.** I-12 and II-12 were excluded before the first new answer. The four hesitation words had been chosen on older rollouts by Swift, and two of those were on these problems. This reason concerns the word test and not the accuracy. Both checkpoints therefore answered these two problems later, after the results of the other 28 were known. They count for the accuracy, which covers all 30 problems. The word test, the hesitation words and the reasoning length cover the other 28.

**Replay.** Both checkpoints are teacher-forced on both answers to 28 problems of AIME 2026, 50 of GPQA Diamond and 50 of LiveCodeBench. These 256 answers have 3,666,432 reasoning tokens. The SHA-256 of the token ids is compared for every answer, so both checkpoints read the same text.

**Control.** Base against base on the same token ids. The only difference is the prefill chunk size (`-ub`), 256 tokens per forward pass against 512. In exact arithmetic the difference would be 0. The control gives the noise floor of the inference numerics. The answers to LiveCodeBench are replayed with 2,048 tokens per forward pass and with the experts in RAM, which is faster. Their control uses 1,024. Base and Swift always have the same settings for the same answer.

For AIME 2026 and GPQA Diamond, 3 to 8 of the 40 layers run on the CPU, the same number for base, Swift and the control. Such a run does not always repeat exactly. In a test with 40 identical runs, 2 differed from the first. The difference starts as a rounding error in one layer and reaches about 1% of the activation norm at the last layer. The control has 9% there, so it covers this effect. With all layers on the GPU and the experts in RAM, every repeated run was identical.

The control covers all 256 answers. In 28 short answers to LiveCodeBench, all tokens fit into one forward pass with both settings, so the control is exactly 0 and shows no noise. These answers are left out of the KL table and of the averages per layer, for Swift as well. They hold 2,023 of the 3,666,432 reasoning tokens.

**Statistics.** Intervals are 95% bootstrap intervals over problems. They give the uncertainty of a mean or a total, not the range of single problems. The two answers to one problem are always drawn together. The main test was written down before the first new answer, and the word groups before the first new replay. An early look at 37 of the answers to AIME 2026 and GPQA Diamond changed neither. LiveCodeBench was replayed last, after the result on the other two was known, with the same word groups. The probability of `</think>`, the KL divergence by entropy and the change per layer were secondary measures in the plan. The shared direction in the residual stream, the fixed shift and the linear probe were added later.

## Suppressed words

![Mean change of the log-probability of 1,578 words from base to Swift](docs/diff-words.png)

Each dot is one word. The height is the mean change of its log-probability from base to Swift, over all reasoning positions.

| Words | Change minus that of the other words, nats | Problems with this sign | Control, nats |
|---|---|---|---|
| 30 overthinking markers, black | -0.372 (-0.388 to -0.357) | 123 of 123 | -0.002 (-0.003 to 0.000) |
| 12 of them that open an alternative, black with a label | -0.485 (-0.500 to -0.472) | 123 of 123 | -0.001 (-0.004 to +0.001) |
| "check", "verify", "confirm", "double", orange | +0.046 (+0.040 to +0.052) | 106 of 113 | -0.001 (-0.004 to +0.002) |

The control moves none of the three groups. The problems that are missing in the third column have no position where a word of the group is likely.

| 12 words that open an alternative, by origin of the text | Change, nats | Control, nats |
|---|---|---|
| AIME 2026 | -0.444 (-0.463 to -0.425) | +0.001 (-0.002 to +0.003) |
| GPQA Diamond | -0.505 (-0.531 to -0.483) | -0.004 (-0.009 to 0.000) |
| LiveCodeBench | -0.489 (-0.512 to -0.468) | 0.000 (-0.001 to +0.002) |
| Answers by base | -0.479 (-0.492 to -0.467) | 0.000 (-0.002 to +0.002) |
| Answers by Swift | -0.481 (-0.495 to -0.468) | -0.002 (-0.006 to +0.001) |

**Reading.** The median of the other words is +0.33 nats, and "but" is at -0.50. A word is unlikely at most positions, so this metric mostly reflects low probabilities. The distance from the other words matters, not the sign.

**Word groups.** The black dots are words of [Lotfi et al.](https://arxiv.org/abs/2606.00206), who published 50 overthinking markers. That list does not depend on this data. The other two groups were chosen on 7 older rollouts by Swift, and then tested here on new problems.

**Selection.** The chart shows every word that has a probability above 1% in one of the checkpoints at least once in 32 or more problems. Upper case, lower case and a leading space are merged. Words that the tokenizer splits are not covered.

### Where the words are likely

![Net share of positions where Swift doubles or halves the probability of a word](docs/diff-vocabulary.png)

This chart covers only the positions where a word has a probability above 1% in one of the checkpoints. Their number is in brackets. The value is the share of positions where Swift at least doubles the probability, minus the share where Swift at least halves it.

The main test used four hesitation words and gives -21.5% (-23.1 to -20.2). It is -22.1% on AIME 2026, -17.8% on GPQA Diamond and -22.8% on LiveCodeBench. The control gives 0.0% (-0.1 to 0.0). The four words do not behave alike.

| Word | Net share | Control |
|---|---|---|
| but | -54.8% (-56.3 to -53.4) | 0.0% (-0.1 to +0.1) |
| hmm | -10.5% (-12.7 to -8.9) | 0.0% (-0.1 to 0.0) |
| wait | -7.9% (-8.5 to -7.3) | 0.0% (-0.1 to +0.1) |
| actually | +2.0% (+1.7 to +2.2) | 0.0% (-0.1 to 0.0) |

"Actually" rises, so it did not belong in this group. "But" accounts for most of the effect.

The other two panels show the largest shifts that pass a sign-flip test over problems, Swift against the control, at a false discovery rate of 5% (Benjamini-Hochberg). Of 1,578 words, 655 pass. Most of them rise a little, by a median of 2%. Besides "but", "hmm" and "wait", only 27 words fall, and 19 of these are overthinking markers. The other 8 are "differently", "again", "potentially", "possibilities", "depending", "except", a "but" after a dash and a question mark with a comma. "Check", "verify" and "double" rise.

### Position and uncertainty

![Change of the summed probability by fifth of the reasoning and by entropy of base](docs/diff-where.png)

UkisAI [says](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) that the training includes [adaptive entropy-sparing](https://arxiv.org/abs/2611.11901). That method penalizes high-entropy tokens in the late part of answers that are too long. A direct trace of it would be a larger drop late in the reasoning, and a larger drop where base is uncertain.

| Reasoning positions | 12 words that open an alternative | Control | 4 words that verify | Control |
|---|---|---|---|---|
| First fifth | -23.5% (-24.6 to -22.1) | 0.0% (-0.1 to +0.1) | +2.1% (+1.5 to +2.6) | -0.1% (-0.6 to +0.3) |
| Last fifth | -18.4% (-21.0 to -16.4) | 0.0% (-0.1 to +0.1) | +2.9% (+2.5 to +3.4) | 0.0% (-0.2 to +0.3) |
| 10% with the highest entropy in base | -30.9% (-31.9 to -29.7) | 0.0% (-0.1 to 0.0) | +6.1% (+5.5 to +6.8) | 0.0% (-0.5 to +0.6) |
| Other 90% | -15.6% (-17.2 to -14.3) | 0.0% (-0.1 to 0.0) | +1.6% (+1.4 to +1.9) | 0.0% (-0.2 to +0.1) |

Only the second part fits. The drop is larger where base is uncertain. Late in the reasoning it is smaller than at the start, by 5.1 points (3.2 to 6.7). Among the uncertain positions alone, this gap is 0.1 points (-1.7 to +1.7). This does not rule the method out, because a late penalty can spread to the whole answer. It does not confirm it either. A constant logit shift per word would also have more effect at uncertain positions.

The four words that verify rise by 0.9 points (0.2 to 1.7) more in the last fifth than in the first. In the control, this gap is 0.2 points (-0.3 to +0.7).

The values are changes of the summed probability, from the 20 most likely tokens at each position. The 23 answers with fewer than 50 reasoning tokens are left out, 21 of them to LiveCodeBench.

## End of the reasoning

![Change of the summed probability of the end of the reasoning, by benchmark and author of the text](docs/diff-end.png)

The probability of `</think>`, summed over all reasoning positions of the same text except the last one, relative to base. The last position is left out because the author of the text stopped there.

| Origin of the text | Change | Problems with a rise | Control |
|---|---|---|---|
| All | +34% (+28 to +42) | 123 of 128 | 0% (-1 to +2) |
| AIME 2026 | +31% (+22 to +49) | 28 of 28 | -1% (-3 to +2) |
| GPQA Diamond | +24% (+17 to +32) | 48 of 50 | +1% (-2 to +5) |
| LiveCodeBench | +50% (+36 to +73) | 47 of 50 | 0% (-2 to +4) |

Swift is more likely than base to end the reasoning at the same point of the same text. The absolute values are small. In base, the sum over the two answers to a problem is 0.39 on average, so most texts pass few points where a stop is likely.

Swift also raises unlikely tokens in general. The rise of `</think>` is much larger than that of other tokens with the same probability in base.

| Probability in base | `</think>` | Other tokens |
|---|---|---|
| 1% to 3% | +128% (+99 to +161) | +11% (+10 to +12) |
| 3% to 10% | +102% (+83 to +124) | +6% (+5 to +6) |
| 10% to 30% | +45% (+37 to +53) | +1% (+1 to +1) |
| 30% to 100% | +10% (+7 to +14) | -1% (-1 to -1) |

This check covers the 227 answers with 2 to 40,000 reasoning tokens. In the control, all eight values are between -1% and +4%. The check was added after the result above was known.

## Size of the change

| Tokens | Mean KL divergence, base vs Swift | Control | Ratio |
|---|---|---|---|
| Reasoning | 0.0078 (0.0073 to 0.0083) | 0.0049 (0.0046 to 0.0053) | 1.58 (1.55 to 1.60) |
| Final answer | 0.0079 (0.0071 to 0.0088) | 0.0034 (0.0030 to 0.0039) | 2.29 (2.17 to 2.42) |
| Prompt | 0.322 (0.289 to 0.354) | 0.309 (0.274 to 0.341) | 1.05 (1.02 to 1.07) |

The table covers 228 answers to 115 problems, without the 28 answers whose control is 0. The top-1 token differs at 2.7% of the reasoning positions for Swift and at 2.1% for the control. Swift has the higher KL divergence in the reasoning of 114 problems, but the numerics alone reach 63% of its value. The mean KL divergence is therefore a weak measure of this fine-tuning. The word test is less affected, because the numerics move a word up about as often as down.

![KL divergence and change of the entropy, by the entropy of base](docs/diff-entropy.png)

**KL divergence.** It rises with the entropy of base in the same way in both comparisons. The ratio stays between 1.5 and 1.9 in all bins except the first, where both values are close to 0. Uncertain positions react to any perturbation, so this rise is not specific to Swift.

**Entropy.** Swift is slightly less certain than base on the same text. The mean entropy in the reasoning rises by 0.0135 nats (0.0125 to 0.0147), from 0.433. The control gives 0.0001 (0.0000 to 0.0003), and Swift is above it in 114 of 115 problems. The rise is about 0.03 nats at the most uncertain positions, where the control falls by up to 0.01.

### One fixed shift per token

![KL divergence with and without a fixed logit shift, and the shifts from both halves of the problems](docs/diff-shift.png)

This test adds one vector to the logits of base, the same at every position, and asks how close base then gets to Swift. The vector is fitted on half of the problems and tested on the other half, with 600,000 random reasoning positions of 126 problems.

| Tokens with a shift | Share of the KL divergence above the control that disappears |
|---|---|
| The 12 words in all spellings and `</think>`, 51 tokens | 33% (31% to 34%) |
| All 248,320 tokens | 37% (36% to 39%) |

The 51 tokens alone give 87% of the effect of the full vector. The strongest shift is that of " but", with -0.97 nats from one half of the problems and -0.96 from the other. `</think>` has the largest increase that repeats, with +0.33 and +0.43. The shifts of most other tokens do not repeat between the halves. For the control, the same fit finds no shift above 0.003 nats and removes 0% of its KL divergence.

About a third of the measured change is therefore a constant logit bias, mostly on these 51 tokens. The other two thirds depend on the context. The split assumes that the noise of the numerics adds to the effect of the fine-tuning. The test does not show that base with this bias would write answers like those of Swift.

**Fit.** Without a penalty, rare tokens overfit, and the full vector was worse than the 51 tokens. The size of the penalty is therefore chosen on a part of the training half. Both times the smallest of four values won, and the next one was nearly as good.

### First divergent token

![Share of prompts for which both texts are still the same, by number of generated tokens](docs/diff-splits.png)

Both checkpoints also answer the 128 prompts on their own with greedy decoding, up to 512 tokens. The text of Swift leaves that of base after a median of 14 tokens (9 to 21). In the control, base leaves its own text after 16 tokens (9 to 26). For 3 prompts, Swift gives the same text to the end, and the control does so for 4. Swift diverges earlier than the control in 53 prompts and later in 33, with 42 ties. A sign test gives p = 0.04, but this test was not planned.

The first divergent token therefore says little about this fine-tuning. Most of these early changes come from the numerics alone. In half of the prompts, base prefers its token to the one of Swift by less than 12 points of probability at that place. At most 4 of the 125 divergences involve one of the 12 words.

## Inside the model

![Length of the mean difference of resid_post, by layer and position](docs/diff-direction.png)

**Shared direction.** The chart shows the length of the mean difference of `resid_post` over 124 problems, relative to the norm of the activation. Differences without a common direction cancel out. Products of a problem with itself are left out, so noise gives 0 on average. Swift reaches 2.20% (2.16 to 2.24) at the last layer, and the control 0.00% (0.00 to 0.06). The length grows with depth, with its largest step at layer 36, and is nearly constant over the reasoning. The fine-tuning therefore adds a small vector that does not depend on the problem or the position. This chart does not show what that vector does to the output.

![Six measures of the difference by layer](docs/diff-layers.png)

**Per token.** The relative L2 distance of `resid_post` is 1.10 times (1.10 to 1.11) that of the control, averaged over layers. The decay and the write strength of Gated DeltaNet and the output of attention have the same ratio, between 1.10 and 1.11. The mean Jaccard index of the top-8 experts is 0.933 for Swift and 0.939 for the control. The routers and experts are identical, so the routing differs only through the residual stream. A distance per token mostly measures the numerics here, as with the KL divergence.

**Explained by the mean.** The second panel is the exception. The mean difference of a text explains 5.5% (5.1 to 6.1) of the squared difference at the last layer, against 1.7% (1.3 to 2.1) in the control. Most of the difference still depends on the context.

![AUC of a linear probe for the 12 words by layer, and the change of its score](docs/diff-probe.png)

**Linear probe.** One logistic probe per layer predicts from `resid_post` of base whether the next token of the text is one of the 12 words that open an alternative. It is trained on half of the problems and read on the other half, and then the halves are swapped. The AUC is highest at layers 33 and 34, with 0.932 (0.923 to 0.940). The current token and its position alone reach 0.898 (0.886 to 0.908).

**Training of the probe.** The input is what the recordings keep of `resid_post` at one layer, its norm and 64 sums of a random sketch. These 65 numbers are standardized on the training half. The label comes from the text, so it is the same for both checkpoints. The data are all 50,654 reasoning positions before one of the 12 words and three times as many random other positions. The probe is a logistic regression with an L2 penalty of 1, fitted with 12 Newton steps. The penalty was not tuned. The best layer was picked on the same data that gives its AUC. No probe is trained on Swift.

The same probe is then applied to Swift on the same text. Its AUC stays within 0.001 of base at every layer. Its score falls in the last layers. At layer 39 it is lower by 0.164 log-odds (0.159 to 0.169) before one of the words and by 0.143 (0.140 to 0.145) elsewhere. In the control it does not move. In layers 29 to 35 the score falls 2 to 4 times as much before the words as elsewhere. This narrows the distance between the two groups by about 1%, for example by 0.043 (0.038 to 0.049) of 4.24 log-odds at layer 34.

The residual stream of Swift therefore separates these positions nearly as well as that of base, and not better. This gives no sign of a new judgment about when an alternative is useful. The probe reads 64 sums and the norm, not the full vector, and it predicts the word, not whether the doubt is justified. A probe on full activations may find a difference that this one misses.

The attribution of the final difference to single blocks is not shown. The largest gap between Swift and the control is 0.7 points, at the attention block of layer 33.

![Relative Frobenius norm and stable rank of the difference for every changed tensor](docs/diff-weights.png)

**Weights.** Each cell is one of the 100 changed tensors, with both sides in BF16. The relative Frobenius norm of the update is between 0.07% and 0.17%, with the maximum at `blk.39.attn_q`. The median stable rank is 21, and it falls with depth, from 35 in layers 0 to 13 to 10 in layers 27 to 39. The [model card](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) says "in the routed MoE/MLP blocks we push for aggressive token reduction" and that the attention layers were anchored to base. In the files compared here it is the other way round. The MoE blocks are identical, and only attention and Gated DeltaNet tensors differ. We have not asked UkisAI about this.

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

## Lowered words in base

![The 12 words per 1,000 reasoning tokens and the reasoning length, base with and without the lowered words](docs/diff-lowered.png)

This test asks whether fewer of the 12 words are enough to make the reasoning shorter. Base answers 28 problems of AIME 2026 with a logit bias on the 12 words, and also without it. The bias is the fitted shift from above, for example -0.96 for " but". It ends at `</think>`, and `</think>` itself gets no bias. Each version gives 4 answers per problem, with the same seeds and at most 131,072 tokens. Each dot is one problem.

| | Base | 12 words lowered | Change |
|---|---|---|---|
| The 12 words per 1,000 reasoning tokens | 12.3 | 9.3 | -3.1 (-4.5 to -1.9) |
| Reasoning tokens, geometric mean | 4,054 | 3,653 | -10% (-22% to +3%) |
| Reasoning tokens, total | 1,640,560 | 1,638,506 | -0.1% |
| Correct answers | 102 of 112 | 105 of 112 | +2.7 points (-1.8 to +7.1) |
| Truncated answers | 3 | 3 | |

**Reading.** The words fall by a quarter, but the reasoning is not clearly shorter. It is shorter in 12 of 28 problems. A small effect is still possible, because 28 problems only show a change of roughly 20% or more. All truncated answers belong to I-15 and count with their length, as a lower bound.

## Proof sentence after the first answer

This test asks whether base corrects a wrong first answer more often if it starts a proof right there. The texts are 24 answers of base to AIME 2026, cut right after the first answer that base had calculated in its reasoning. In 12 texts from 8 problems that answer is wrong, and in 12 texts from 12 other problems it is right. Base continues each text 4 times in three versions, with the same seeds and at most 32,768 new tokens:

- **Nothing** inserted.
- **Proof:** "Before I go on, let me prove that this answer is correct, step by step."
- **Neutral:** "Before I go on, let me write down where I am at this point, line by line."

| 48 continuations per cell | Nothing | Proof | Neutral |
|---|---|---|---|
| First answer wrong: final answer right | 11 | 15 | 13 |
| First answer wrong: final answer wrong | 21 | 20 | 27 |
| First answer wrong: truncated | 16 | 13 | 8 |
| First answer right: final answer right | 47 | 46 | 45 |
| First answer right: truncated | 1 | 2 | 3 |

**Reading.** There is no clear effect. The proof sentence gives 10 points more right answers than nothing (-5 to +28) and 6 points more than the neutral sentence (-9 to +28). With 8 problems, only a difference of roughly 30 points would show.

**Base rarely writes a proof after the sentence.** A new derivation or a real check starts within 300 tokens in 28 of 96 continuations with the proof sentence, and also in 28 of 96 with nothing inserted. With the neutral sentence it is 18 of 96. In most of the others, base goes through the same steps again or ends the reasoning. So this test shows that one inserted sentence does not make base prove its answer. It does not show whether a real proof would help.

Language models (Claude Sonnet) read the 288 excerpts in random order, without the version. A second reading of 24 excerpts agreed on 22.

## Planted errors

![Share of planted errors that each checkpoint corrects, and the 12 words per 1,000 tokens](docs/diff-plant.png)

This test asks whether Swift loses useful doubt together with the 12 words. It takes correct answers and changes one digit of an intermediate result in the reasoning, for example 243 to 283. The text is cut right after the wrong number, and both checkpoints continue it 8 times, with up to 1,024 tokens. The control text has the right number and is continued 4 times. There are 35 planted errors in 26 problems, 29 from AIME 2026 and 6 from GPQA Diamond. Each dot is one problem, and larger dots are several problems with the same values.

| Mean over 26 problems | Base | Swift | Difference |
|---|---|---|---|
| Planted errors corrected | 71.2% | 74.8% | +3.6 points (-1.2 to +9.1) |
| The 12 words per 1,000 tokens, right number | 16.8 | 12.2 | -4.6 (-7.0 to -2.6) |
| The 12 words per 1,000 tokens, wrong number | 15.6 | 12.3 | -3.3 (-5.0 to -1.8) |

**Reading.** Swift corrects the planted errors about as often as base and uses 27% fewer of the 12 words on the texts without an error. In this run, a loss of more than about 1 point is unlikely for this kind of error. By the reading that was fixed before the run, the doubt became more selective. The later run at [8 bits](base-vs-swift-8bit.MD#planted-errors) does not confirm this. Swift corrects 4.1 points fewer errors than base there (-9.6 to +0.7). The 12 words do not become more frequent after a wrong number in either checkpoint, so they are not a good measure of error detection.

**Scoring.** An error counts as corrected if the continuation gives the right value for the same quantity. A script finds the right number in 412 of 560 continuations. The places were then read without the name of the checkpoint, and 402 count as corrected. Counting all 412 gives +3.4 points. An AI model did the reading, and no person has checked it.

**Limits.** All planted errors are wrong digits right after a calculation, which are easy to recompute. The test does not cover wrong ideas or wrong assumptions, and Swift makes more mistakes than base in its own answers. The errors were placed only where the wrong number is used again later. 24 of the 35 texts were written by base.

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

### Repeated answers to AIME 2026

![The 12 words per 1,000 reasoning tokens and the reasoning length in the repeated answers, base against Swift](docs/diff-repeats.png)

Both checkpoints answer 28 of the AIME problems 4 more times, with the same seeds and at most 131,072 tokens. The answers of base are those without a bias from the test with lowered words. Each dot is one problem.

| 28 problems, 4 answers each | Base | Swift | Change |
|---|---|---|---|
| Correct answers | 102 of 112 | 107 of 112 | +4.5 points (-0.9 to +9.8) |
| Correct in each round, of 28 | 26, 25, 25, 26 | 27, 27, 26, 27 | |
| Wrong answers | 7 | 4 | |
| Truncated answers | 3 | 1 | |
| Reasoning tokens, geometric mean | 4,054 | 3,404 | -16% (-30% to -2%) |
| Reasoning tokens, total | 1,640,560 | 1,382,660 | -16% (-30% to -3%) |
| The 12 words per 1,000 reasoning tokens | 12.3 | 9.1 | -3.2 (-5.2 to -1.6) |

**Accuracy.** The gap of the single answers does not repeat. There, base solved 28 of these 28 problems and Swift 24. In the repeats, Swift is ahead in every round, but the interval contains 0. With all 5 answers per problem, base has 130 of 140 correct and Swift 131. If AIME 2026 counts with these 5 answers, Swift solves 5.2 points fewer of the 130 problems (from 12.2 fewer to 1.5 more), against 8.5 points with the single answers. This was not planned. The rest of the gap is on LiveCodeBench and GPQA Diamond, which have one answer per problem.

**Length.** Swift's reasoning is shorter in 17 of 28 problems and in the mean of every round. The single answers were too few to show this. Base with the 12 words lowered writes about as few of these words as Swift, and its reasoning is 10% shorter (from 22% shorter to 3% longer).

**I-15.** Swift never solves this problem. It writes 77 twice and 87 once, and one answer is truncated. The correct answer is 83. Base solves it once in 4 attempts, and the other three are truncated.

UkisAI reports 94.0% for base and 95.3% for Swift on AIME 2026, 87.1% and 87.2% on GPQA Diamond, and 65.0% and 72.2% on LiveCodeBench. Those are means over three to five seeds with other token limits, on the full weights. The sample here points the other way, but it has one answer per problem outside AIME 2026 and weights of about 3 bits.

## Limitations

- The control measures only the noise of the inference numerics. It does not show whether another fine-tune would lower the same words.
- The word test shows what the update does to the next-token distribution. It does not show that these words cause the shorter reasoning, or that Swift reasons better.
- GPQA Diamond and LiveCodeBench have one answer per problem and checkpoint, so a single long answer has a large effect on the means.
- The word test covers math, science and competitive programming. It does not cover agentic tasks or everyday chat.
- Outside the 100 BF16 tensors, the weights are quantized to about 3 bits. Full precision may behave differently.
- The measures of the residual stream come from sums over 64 buckets, not from the full vectors. The length of a single vector has a relative standard error of about 9%. This averages out over tokens, but not for the shared direction, which is one vector per layer.

The BF16 tensors come from the files of unsloth for base and bartowski for Swift. The 20 tensors that are BF16 in the IQ3_XXS files are identical there.

## Further research

1. **Wrong ideas.** Plant a wrong assumption or a wrong approach instead of a wrong digit.
2. **Early proof.** One inserted sentence does not start a proof. Test it with a written proof attempt or with training.

## Reproduce

`interp/bench.py` and `interp/score.py` write and score the answers. `interp/diff.py`, `interp/where.py`, `interp/weights.py` and `interp/split.py` write the other tables. The commands are in the [README](README.md#model-diffing).

[`src/explore_diff.py`](src/explore_diff.py) draws all charts. The tables per token are not in the repository, because they contain the questions of GPQA Diamond. The scripts for the planted errors, for the lowered words, for the proof sentence and for the table of `</think>` by probability are not in the repository either. The first comparison, on 4 rollouts and with two IQ3_XXS files, is in the [history of this page](https://github.com/mladicstefan/inference-hooks/blob/0032213/base-vs-swift.MD#earlier-comparison-at-iq3_xxs).
