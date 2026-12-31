# Model diffing at 8 bits: base Qwen4 35B-A3B against Swift

Swift is UkisAI's fine-tune of Qwen4 35B-A3B. This page compares the two checkpoints with 8-bit weights. The [first comparison](base-vs-swift.MD) used weights of about 3 bits and explains every method in detail.

**This page is not finished.** The runs started on 2026-12-31. The results on the same text are done for AIME 2026 and GPQA Diamond. LiveCodeBench, the models' own answers at 8 bits, the planted errors and the first divergent token are still running.

## Results so far

- **Suppressed words.** On the same text, Swift lowers 12 words that open an alternative, such as "but", "or", "wait" and "maybe", by 0.47 nats (0.46 to 0.49) relative to the other words. This holds in all 76 problems where these words are likely. The control does not move them.
- **Earlier stop.** The probability of `</think>`, summed over the reasoning, is 24% higher in Swift (19% to 31%). The control gives +2% (-2% to +7%).
- **Constant bias.** One fixed logit shift for the 12 words and `</think>` removes 29% (27% to 30%) of the KL divergence above the control on problems that were not used for the fit.
- **Shared direction.** The mean difference of the residual stream reaches 2.10% (2.06% to 2.14%) of the activation norm at the last layer, against 0.05% (0.00% to 0.08%) in the control.
- **Linear probe.** A probe for the 12 words, trained on base, reads Swift equally well. The AUC differs by less than 0.001 at every layer.
- **3 bits against 8 bits.** All of these findings hold at both precisions, with nearly the same size.

These results describe the next-token distribution on given text. They do not show how well the models answer at 8 bits.

## Setup

**Checkpoints.** Both files contain the Q8_0 release of Swift. The 100 tensors that the fine-tuning changed are stored in BF16, with the values of base in one file and those of Swift in the other. The fine-tuning did not change the other tensors, so they are also those of base. The fine-tuning update is the only difference between the files. Neither file is a released model.

**Texts.** The 156 answers of both checkpoints to 28 problems of AIME 2026 and 50 of GPQA Diamond, with 1,529,855 reasoning tokens. The 3-bit checkpoints wrote them. They are the same texts as in the first comparison, so that only the weights change. The SHA-256 of the token ids was compared for every recording.

**Control.** Base against base on the same token ids, with a prefill chunk size (`-ub`) of 1,024 tokens instead of 2,048. In exact arithmetic the difference would be 0. All runs have the experts in RAM and all layers on the GPU.

**Statistics.** Intervals are 95% bootstrap intervals over problems. The criteria for "holds at 8 bits" were written down before any comparison at 8 bits.

## Compared with 3 bits

| Measure, same 156 texts | 8 bits | 3 bits | Difference, paired by problem |
|---|---|---|---|
| 12 words that open an alternative, nats | -0.474 (-0.492 to -0.458) | -0.482 (-0.501 to -0.465) | +0.008 (+0.001 to +0.018) |
| "Check", "verify", "confirm", "double", nats | +0.044 (+0.036 to +0.054) | +0.045 (+0.038 to +0.052) | -0.001 (-0.008 to +0.007) |
| `</think>`, summed probability | +24% (+19 to +31) | +27% (+21 to +34) | -3 points (-7 to +2) |
| KL divergence in the reasoning, ratio to the control | 1.53 (1.50 to 1.58) | 1.55 (1.52 to 1.59) | -0.02 (-0.04 to 0.00) |
| Shared direction at the last layer | 2.10% (2.06 to 2.14) | 2.14% (2.10 to 2.18) | -0.04 points (-0.09 to +0.01) |
| KL above the control removed by one fixed shift for the 12 words and `</think>` | 29% (27 to 30) | 30% (28 to 31) | -1.0 points (-2.0 to -0.2) |

At 8 bits the drop of the 12 words is 2% smaller, and the fixed shift removes 1 point less. These two intervals do not contain 0. The other four rows show no difference. The 3-bit values differ from the first comparison because that one also covers LiveCodeBench.

The effect of the fine-tuning on this text therefore does not come from the 3-bit weights. The 100 changed tensors are in BF16 at both precisions, so this comparison only tests the precision of the other tensors.

## Suppressed words

![Mean change of the log-probability of 1,163 words from base to Swift at 8 bits](docs/q8-words.png)

Each dot is one word. The height is the mean change of its log-probability from base to Swift, over all reasoning positions.

| Words | Change minus that of the other words, nats | Problems with this sign | Control, nats |
|---|---|---|---|
| 30 overthinking markers, black | -0.362 (-0.377 to -0.348) | 76 of 76 | -0.001 (-0.002 to +0.001) |
| 12 of them that open an alternative, black with a label | -0.474 (-0.492 to -0.458) | 76 of 76 | 0.000 (-0.002 to +0.002) |
| "Check", "verify", "confirm", "double", orange | +0.044 (+0.036 to +0.054) | 67 of 72 | -0.003 (-0.007 to +0.002) |

| 12 words that open an alternative, by origin of the text | Change, nats | Control, nats |
|---|---|---|
| AIME 2026 | -0.442 (-0.462 to -0.423) | +0.001 (-0.003 to +0.004) |
| GPQA Diamond | -0.493 (-0.517 to -0.471) | 0.000 (-0.003 to +0.001) |
| Answers by base | -0.473 (-0.488 to -0.458) | +0.001 (-0.002 to +0.003) |
| Answers by Swift | -0.476 (-0.495 to -0.459) | 0.000 (-0.002 to +0.001) |

The distance from the other words matters, not the sign. The median of the other words is +0.34 nats, and "but" is at -0.45.

![Change of the summed probability by fifth of the reasoning and by entropy of base, at 8 bits](docs/q8-where.png)

The 12 words fall more where base is uncertain, by 29.6% (27.6% to 31.2%) at the 10% of positions with the highest entropy, against 14.6% (12.7% to 17.0%) elsewhere. Late in the reasoning the drop is not larger. It is 18.7% in the last fifth and 21.4% in the first. The control stays within 0.1% in all of these groups.

## End of the reasoning

![Change of the summed probability of the end of the reasoning at 8 bits, by benchmark and author of the text](docs/q8-end.png)

| Origin of the text | Change | Problems with a rise | Control |
|---|---|---|---|
| All | +24% (+19 to +31) | 77 of 78 | +2% (-2 to +7) |
| AIME 2026 | +30% (+19 to +49) | 28 of 28 | 0% (-4 to +4) |
| GPQA Diamond | +20% (+16 to +27) | 49 of 50 | +3% (-2 to +10) |

## Size of the change

The mean KL divergence in the reasoning is 0.0078 nats per token for Swift and 0.0051 for the control. In 36 short texts all tokens fit into one forward pass, so their control is exactly 0. Without them the ratio is 1.52 instead of 1.53.

![KL divergence with and without a fixed logit shift at 8 bits, and the shifts from both halves of the problems](docs/q8-shift.png)

One vector is added to the logits of base, the same at every position. It is fitted on half of the problems and tested on the other half, with 600,000 random reasoning positions.

| Tokens with a shift | Share of the KL divergence above the control that disappears |
|---|---|
| The 12 words in all spellings and `</think>` | 29% (27% to 30%) |
| All 248,320 tokens | 33% (31% to 35%) |

The strongest shift is that of " but", with -0.93 nats from both halves. For the control, the same fit finds no shift above 0.004 nats.

## Inside the model

![Length of the mean difference of resid_post at 8 bits, by layer and position](docs/q8-direction.png)

The chart shows the length of the mean difference of `resid_post` over 78 problems, relative to the norm of the activation. Differences without a common direction cancel out. The length grows with depth, with its largest step at layer 36, and is nearly constant over the reasoning.

![AUC of a linear probe for the 12 words by layer at 8 bits, and the change of its score](docs/q8-probe.png)

The probe is trained again on the 8-bit activations of base, one per layer, and predicts whether the next token is one of the 12 words. The training data are 19,857 positions before one of the words and three times as many others. The AUC is highest at layer 34, with 0.929 (0.909 to 0.943). The current token and its position alone reach 0.893 (0.871 to 0.907). On Swift the AUC stays within 0.001 of base at every layer. At layer 39 the score is lower by 0.158 log-odds (0.148 to 0.167) before one of the words and by 0.146 (0.138 to 0.152) elsewhere. The control does not move it.

## Limitations

- The texts were written by the 3-bit checkpoints. The own answers at 8 bits are still running.
- LiveCodeBench is not included yet.
- 8 bits are not full precision. Only the 100 changed tensors and the n-gram table are in BF16.
- The control measures only the noise of the inference numerics. It does not show whether another fine-tune would lower the same words.
