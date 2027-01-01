# Model diffing at 8 bits: base Qwen4 35B-A3B against Swift

Swift is UkisAI's fine-tune of Qwen4 35B-A3B. This page compares the two checkpoints with 8-bit weights. The [first comparison](base-vs-swift.MD) used weights of about 3 bits and explains every method in detail.

**This page is not finished.** The runs started on 2026-12-31. The results on the same text are done for all three benchmarks. The models' own answers at 8 bits, the planted errors and the first divergent token are still running.

## Results so far

- **Suppressed words.** On the same text, Swift lowers 12 words that open an alternative, such as "but", "or", "wait" and "maybe", by 0.48 nats (0.46 to 0.49) relative to the other words. This holds in all 123 problems where these words are likely. The control does not move them.
- **Earlier stop.** The probability of `</think>`, summed over the reasoning, is 34% higher in Swift (28% to 42%). The control gives +2% (-1% to +5%).
- **Constant bias.** One fixed logit shift for the 12 words and `</think>` removes 29% (27% to 30%) of the KL divergence above the control on problems that were not used for the fit.
- **Shared direction.** The mean difference of the residual stream reaches 2.16% (2.12% to 2.20%) of the activation norm at the last layer, against 0.07% (0.03% to 0.10%) in the control.
- **Linear probe.** A probe for the 12 words, trained on base, reads Swift equally well. The AUC differs by less than 0.001 at every layer.
- **3 bits against 8 bits.** All of these findings hold at both precisions, with nearly the same size.

These results describe the next-token distribution on given text. They do not show how well the models answer at 8 bits.

## Setup

**Checkpoints.** Both files contain the Q8_0 release of Swift. The 100 tensors that the fine-tuning changed are stored in BF16, with the values of base in one file and those of Swift in the other. The fine-tuning did not change the other tensors, so they are also those of base. The fine-tuning update is the only difference between the files. Neither file is a released model.

**Texts.** The 256 answers of both checkpoints to 28 problems of AIME 2026, 50 of GPQA Diamond and 50 of LiveCodeBench, with 3,666,432 reasoning tokens. The 3-bit checkpoints wrote them. They are the same texts as in the first comparison, so that only the weights change. The SHA-256 of the token ids was compared for every recording.

**Control.** Base against base on the same token ids, with a prefill chunk size (`-ub`) of 1,024 tokens instead of 2,048. In exact arithmetic the difference would be 0. All runs have the experts in RAM and all layers on the GPU.

**Statistics.** Intervals are 95% bootstrap intervals over problems. The criteria for "holds at 8 bits" were written down before any comparison at 8 bits.

## Compared with 3 bits

| Measure, same 256 texts | 8 bits | 3 bits | Difference, paired by problem |
|---|---|---|---|
| 12 words that open an alternative, nats | -0.476 (-0.489 to -0.464) | -0.485 (-0.500 to -0.471) | +0.009 (+0.002 to +0.018) |
| "Check", "verify", "confirm", "double", nats | +0.045 (+0.036 to +0.052) | +0.046 (+0.040 to +0.052) | -0.002 (-0.009 to +0.005) |
| `</think>`, summed probability | +34% (+28 to +42) | +34% (+27 to +42) | 0 points (-4 to +5) |
| KL divergence in the reasoning, ratio to the control | 1.55 (1.52 to 1.57) | 1.58 (1.55 to 1.61) | -0.03 (-0.05 to -0.02) |
| Shared direction at the last layer | 2.16% (2.12 to 2.20) | 2.20% (2.16 to 2.24) | -0.03 points (-0.07 to +0.01) |
| KL above the control removed by one fixed shift for the 12 words and `</think>`, 156 texts | 29% (27 to 30) | 30% (28 to 31) | -1.0 points (-2.0 to -0.2) |

At 8 bits the drop of the 12 words is 2% smaller, the KL ratio is 2% lower, and the fixed shift removes 1 point less. These three intervals do not contain 0. The other three rows show no difference. The fixed shift was fitted on AIME 2026 and GPQA Diamond only, so its 3-bit value differs from the 33% on the first page.

On LiveCodeBench alone, relative to the words that are common in these 100 texts, the 12 words fall by 0.481 nats at 8 bits and by 0.490 at 3 bits. The paired difference is +0.009 (-0.003 to +0.027).

The effect of the fine-tuning on this text therefore does not come from the 3-bit weights. The 100 changed tensors are in BF16 at both precisions, so this comparison only tests the precision of the other tensors.

## Suppressed words

![Mean change of the log-probability of 1,607 words from base to Swift at 8 bits](docs/q8-words.png)

Each dot is one word. The height is the mean change of its log-probability from base to Swift, over all reasoning positions.

| Words | Change minus that of the other words, nats | Problems with this sign | Control, nats |
|---|---|---|---|
| 31 overthinking markers, black | -0.363 (-0.376 to -0.350) | 123 of 123 | 0.000 (-0.002 to +0.001) |
| 12 of them that open an alternative, black with a label | -0.476 (-0.489 to -0.464) | 123 of 123 | +0.001 (0.000 to +0.003) |
| "Check", "verify", "confirm", "double", orange | +0.045 (+0.037 to +0.052) | 108 of 116 | -0.004 (-0.008 to -0.001) |

| 12 words that open an alternative, by origin of the text | Change, nats | Control, nats |
|---|---|---|
| AIME 2026 | -0.443 (-0.464 to -0.423) | +0.001 (-0.003 to +0.004) |
| GPQA Diamond | -0.494 (-0.517 to -0.473) | -0.001 (-0.003 to +0.001) |
| LiveCodeBench | -0.478 (-0.500 to -0.459) | +0.003 (0.000 to +0.005) |
| Answers by base | -0.472 (-0.486 to -0.459) | +0.002 (0.000 to +0.004) |
| Answers by Swift | -0.473 (-0.486 to -0.460) | +0.001 (-0.002 to +0.003) |

The control moves the four words that verify by -0.004 nats, and this interval does not contain 0. The change in Swift is ten times larger and has the opposite sign.

The distance from the other words matters, not the sign. The median of the other words is +0.32 nats, and "but" is at -0.48.

![Change of the summed probability by fifth of the reasoning and by entropy of base, at 8 bits](docs/q8-where.png)

The 12 words fall more where base is uncertain, by 30.6% (29.5% to 31.7%) at the 10% of positions with the highest entropy, against 15.5% (14.2% to 17.2%) elsewhere. Late in the reasoning the drop is not larger. It is 18.3% in the last fifth and 23.1% in the first. The control stays within 0.2% in all of these groups.

## End of the reasoning

![Change of the summed probability of the end of the reasoning at 8 bits, by benchmark and author of the text](docs/q8-end.png)

| Origin of the text | Change | Problems with a rise | Control |
|---|---|---|---|
| All | +34% (+28 to +42) | 125 of 128 | +2% (-1 to +5) |
| AIME 2026 | +30% (+19 to +49) | 28 of 28 | 0% (-4 to +4) |
| GPQA Diamond | +20% (+16 to +27) | 49 of 50 | +3% (-2 to +10) |
| LiveCodeBench | +57% (+43 to +78) | 48 of 50 | +2% (-2 to +5) |

## Size of the change

| Tokens | Mean KL divergence, base vs Swift | Control | Ratio |
|---|---|---|---|
| Reasoning | 0.0079 (0.0074 to 0.0084) | 0.0051 (0.0048 to 0.0055) | 1.54 (1.51 to 1.56) |
| Final answer | 0.0077 (0.0070 to 0.0086) | 0.0035 (0.0031 to 0.0039) | 2.23 (2.09 to 2.40) |

The table covers 192 answers to 100 problems. In the other 64 answers all tokens fit into one forward pass, so their control is exactly 0. With them the ratio for the reasoning is 1.55. The top-1 token differs at 2.7% of the reasoning positions for Swift and at 2.1% for the control.

![KL divergence with and without a fixed logit shift at 8 bits, and the shifts from both halves of the problems](docs/q8-shift.png)

One vector is added to the logits of base, the same at every position. It is fitted on half of the problems and tested on the other half, with 600,000 random reasoning positions from AIME 2026 and GPQA Diamond.

| Tokens with a shift | Share of the KL divergence above the control that disappears |
|---|---|
| The 12 words in all spellings and `</think>` | 29% (27% to 30%) |
| All 248,320 tokens | 33% (31% to 35%) |

The strongest shift is that of " but", with -0.93 nats from both halves. For the control, the same fit finds no shift above 0.004 nats.

## Inside the model

![Length of the mean difference of resid_post at 8 bits, by layer and position](docs/q8-direction.png)

The chart shows the length of the mean difference of `resid_post` over 245 answers to 124 problems, relative to the norm of the activation. Differences without a common direction cancel out. The length grows with depth, with its largest step at layer 36, and is nearly constant over the reasoning.

![AUC of a linear probe for the 12 words by layer at 8 bits, and the change of its score](docs/q8-probe.png)

The probe is trained again on the 8-bit activations of base, one per layer, and predicts whether the next token is one of the 12 words. The training data are from AIME 2026 and GPQA Diamond, 19,857 positions before one of the words and three times as many others. The AUC is highest at layer 34, with 0.929 (0.909 to 0.943). The current token and its position alone reach 0.893 (0.871 to 0.907). On Swift the AUC stays within 0.001 of base at every layer. At layer 39 the score is lower by 0.158 log-odds (0.148 to 0.167) before one of the words and by 0.146 (0.138 to 0.152) elsewhere. The control does not move it.

## Limitations

- The texts were written by the 3-bit checkpoints. The own answers at 8 bits are still running.
- The probe and the fixed shift at 8 bits cover AIME 2026 and GPQA Diamond, not LiveCodeBench. The recordings of LiveCodeBench take 207 GB, so they were deleted in batches after the tables were made.
- 8 bits are not full precision. Only the 100 changed tensors and the n-gram table are in BF16.
- The control measures only the noise of the inference numerics. It does not show whether another fine-tune would lower the same words.
