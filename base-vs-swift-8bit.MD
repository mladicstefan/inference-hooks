# Model diffing at 8 bits: base Qwen4 35B-A3B against Swift

> [!IMPORTANT]
> **Disclaimer. The full benchmarks were not run, and nothing was repeated many times.** The answers cover all 30 problems of AIME 2026, but only 50 of the 198 problems of GPQA Diamond and 50 of the 1,055 problems of LiveCodeBench. The 50 LiveCodeBench problems come from the newest 175. Each model answered each problem once. Only 28 of the AIME problems got three more answers per model. Accuracy and reasoning length are therefore rough estimates from a small sample. They are not benchmark scores and cannot be compared directly with the scores that UkisAI or others report.

Swift is UkisAI's fine-tune of Qwen4 35B-A3B. This page compares the two checkpoints with 8-bit weights. The [first comparison](base-vs-swift.MD) used weights of about 3 bits and explains every method in detail.

## Results

- **Suppressed words.** On the same text, Swift lowers 12 words that open an alternative, such as "but", "or", "wait" and "maybe", by 0.48 nats (0.46 to 0.49) relative to the other words. This holds in all 123 problems where these words are likely. The control does not move them.
- **Earlier stop.** The probability of `</think>`, summed over the reasoning, is 34% higher in Swift (28% to 42%). The control gives +2% (-1% to +5%).
- **Constant bias.** One fixed logit shift for the 12 words and `</think>` removes 29% (27% to 30%) of the KL divergence above the control on problems that were not used for the fit.
- **Shared direction.** The mean difference of the residual stream reaches 2.16% (2.12% to 2.20%) of the activation norm at the last layer, against 0.07% (0.03% to 0.10%) in the control.
- **Linear probe.** A probe for the 12 words, trained on base, reads Swift equally well. The AUC differs by less than 0.001 at every layer.
- **3 bits against 8 bits.** All of these findings hold at both precisions, with nearly the same size.

The results above describe the next-token distribution on given text. The next four are about text that the models wrote themselves at 8 bits.

- **Shorter reasoning.** Over 130 problems, Swift writes 34% fewer reasoning tokens than base (22% to 46%) and 27% fewer hesitation words per 1,000 reasoning tokens (17% to 37%). On AIME 2026, with four answers per problem, its reasoning is 13% shorter per problem (4% to 22%), but the total number of tokens is not clearly lower.
- **Accuracy.** Base solves 115 of 130 problems and Swift 109. This sample is too small to show a difference (exact p = 0.15). With four answers to 28 of the AIME problems, Swift solves 107 of 112 and base 105, which is not a clear difference (-2.7 to +7.1 points).
- **Planted errors.** Swift corrects 73% of the wrong digits planted in the reasoning and base 77%. The difference of -4.1 points (-9.6 to +0.7) is not clear. At 3 bits it was +3.6 points.
- **First divergent token.** Under greedy decoding, the texts of base and Swift first differ after a median of 15.5 tokens, and the control does so after 24. The difference between the medians is not clear (-17 to 0 tokens).

## Setup

**Checkpoints.** Both files contain the Q8_0 release of Swift. The 100 tensors that the fine-tuning changed are stored in BF16, with the values of base in one file and those of Swift in the other. The fine-tuning did not change the other tensors, so they are also those of base. The fine-tuning update is the only difference between the files. Neither file is a released model.

**Texts.** The 256 answers of both checkpoints to 28 problems of AIME 2026, 50 of GPQA Diamond and 50 of LiveCodeBench, with 3,666,432 reasoning tokens. The 3-bit checkpoints wrote them. They are the same texts as in the first comparison, so that only the weights change. The SHA-256 of the token ids was compared for every recording.

**Control.** Base against base on the same token ids, with a prefill chunk size (`-ub`) of 1,024 tokens instead of 2,048. The greedy texts for the first divergent token use 256 instead of 512. In exact arithmetic the difference would be 0. All runs have the experts in RAM and all layers on the GPU.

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

## Own answers

Both checkpoints answered all 130 problems at 8 bits, with one answer per problem. The prompts, the sampling and the limit of 131,072 tokens are the same as at 3 bits.

![Reasoning tokens and hesitation words per problem at 8 bits, base against Swift](docs/q8-own.png)

Each dot is one problem. Below the diagonal, Swift has the lower value. A cross marks a truncated answer, whose length is a lower bound. On GPQA 090 Swift writes no reasoning at all, so that dot is missing on the log axis.

| Mean per answer | Base | Swift | Difference |
|---|---|---|---|
| Reasoning tokens, AIME 2026 | 14,915 | 11,206 | -3,710 (-9,437 to +973) |
| Reasoning tokens, GPQA Diamond | 7,909 | 4,661 | -3,249 (-6,062 to -893) |
| Reasoning tokens, LiveCodeBench | 22,501 | 14,571 | -7,929 (-12,986 to -3,592) |
| Hesitation words per 1,000 reasoning tokens, AIME 2026 | 11.30 | 8.73 | -2.57 (-4.35 to -0.48) |
| Hesitation words per 1,000 reasoning tokens, GPQA Diamond | 11.80 | 9.05 | -2.75 (-4.68 to -0.74) |
| Hesitation words per 1,000 reasoning tokens, LiveCodeBench | 9.45 | 5.94 | -3.51 (-5.60 to -1.54) |

Hesitation words are "but", "wait", "hmm" and "actually". The table and the chart use 28 problems of AIME 2026, as on the first page. Swift's reasoning is shorter in 19 of 28 AIME problems, 35 of 50 GPQA problems and 32 of 50 LiveCodeBench problems. It is longer in 9, 15 and 15. The medians fall from 2,546 to 2,323 tokens, from 1,064 to 730 and from 6,448 to 1,992.

The difference on AIME 2026 is not clear with one answer per problem. The [repeated answers](#repeated-answers-to-aime-2026) show a small one. Over all 130 problems, Swift writes 34% fewer reasoning tokens (22% to 46%). At 3 bits it was 25% (7% to 41%). The paired difference between the two precisions is -9 points (-31 to +11), so no difference is seen.

**Three answers were started again.** The run stopped once because the RAM was full, while base was writing I-11, I-15 and II-15 of AIME 2026. These three answers were generated again from the start. This favours short answers. The new ones have 69,802, 131,072 and 67,228 tokens, so they are long as well.

## Planted errors

![Share of planted errors that each checkpoint corrects at 8 bits, and the 12 words per 1,000 tokens](docs/q8-plant.png)

The 35 planted errors, the texts and the sampling are the same as in the [first comparison](base-vs-swift.MD#planted-errors). One digit of an intermediate result is changed, and both checkpoints continue the text 8 times at 8 bits, with up to 1,024 tokens. They continue the text with the right number 4 times. Each dot is one problem, and larger dots are several problems with the same values.

| Mean over 26 problems | Base | Swift | Difference | Difference at 3 bits |
|---|---|---|---|---|
| Planted errors corrected | 76.7% | 72.6% | -4.1 points (-9.6 to +0.7) | +3.6 points (-1.2 to +9.1) |
| The 12 words per 1,000 tokens, right number | 16.4 | 14.0 | -2.5 (-4.3 to -0.7) | -4.6 (-7.0 to -2.6) |
| The 12 words per 1,000 tokens, wrong number | 17.0 | 13.1 | -3.9 (-5.5 to -2.5) | -3.3 (-5.0 to -1.8) |

**Reading.** This test does not settle whether Swift loses useful doubt together with the 12 words. Swift corrects fewer errors, but the interval contains 0. A loss of up to about 10 points is possible. One problem alone, with 12.5% in Swift against 62.5% in base, makes up almost half of the difference. Swift writes 15% fewer of the 12 words on the texts without an error (5% to 24%).

**The two precisions disagree.** The difference between Swift and base is 7.7 points lower at 8 bits than at 3 bits (0.7 to 15.6). Base corrects 5.5 points more at 8 bits than at 3 bits (0.5 to 11.8), and Swift 2.2 points fewer (from 7.9 fewer to 3.1 more). The mean difference over both precisions is -0.2 points (-4.1 to +3.2). The 3-bit result alone made a loss look unlikely. The 8-bit result does not confirm that.

**Scoring.** The rule is the same as at 3 bits. A script finds the right number in 422 of 560 continuations. The places were then read without the name of the checkpoint, and 415 count as corrected, 212 by base and 203 by Swift. Of the 7 that do not count, 5 are by base and 2 by Swift. Counting all 422 gives -5.3 points (-10.6 to -0.7), and this interval does not contain 0. So the result depends on these few decisions. An AI model did the reading, and no person has checked it.

**Limits.** All planted errors are wrong digits right after a calculation. The test does not cover wrong ideas or wrong assumptions.

## First divergent token

![Share of prompts for which both texts are still the same at 8 bits, by number of generated tokens](docs/q8-splits.png)

Both checkpoints continue the 128 prompts with greedy decoding, up to 512 tokens, as at 3 bits. The band is the 95% interval over prompts.

| 128 prompts | 8 bits | 3 bits |
|---|---|---|
| Median tokens until Swift leaves the text of base | 15.5 (9 to 24) | 14 (9 to 21) |
| Median tokens until the control leaves it | 24 (18 to 32) | 16 (9 to 26) |
| Same text to the end, Swift and control | 5 and 3 | 3 and 4 |
| Swift diverges earlier than the control, later, at the same token | 55, 36, 37 | 53, 33, 42 |
| Sign test | p = 0.06 | p = 0.04 |

Swift leaves the text of base somewhat earlier than the control at both precisions, but neither result is strong. The same prompts were used twice, so the two tests are not independent. The control alone changes the text of 125 of the 128 prompts within 512 tokens.

The first divergent token says little about this fine-tuning, as at 3 bits. In half of the prompts where the texts differ, base prefers its own token to the one of Swift by less than 13 points of probability at that place. Only 5 of the 123 divergences involve one of the 12 words, and 1 of 125 in the control.

## Accuracy

An answer is wrong if the checkpoint finished it and the result is not correct. It is truncated if it reached the limit of 131,072 tokens. All truncated answers were still in the reasoning.

| | Checkpoint | Correct | Wrong | Truncated |
|---|---|---|---|---|
| AIME 2026, 30 problems | Base | 28 | 1 | 1 |
| | Swift | 28 | 2 | 0 |
| GPQA Diamond, 50 problems | Base | 45 | 5 | 0 |
| | Swift | 42 | 8 | 0 |
| LiveCodeBench, 50 problems | Base | 42 | 6 | 2 |
| | Swift | 39 | 10 | 1 |
| All, 130 problems | Base | 115 | 12 | 3 |
| | Swift | 109 | 20 | 1 |

| | Only base correct | Only Swift correct | Exact p |
|---|---|---|---|
| AIME 2026 | 1 | 1 | 1.0 |
| GPQA Diamond | 3 | 0 | 0.25 |
| LiveCodeBench | 5 | 2 | 0.45 |
| All | 9 | 3 | 0.15 |

Swift solves 4.6 points fewer problems, with an interval from 10.0 fewer to 0.8 more. At 3 bits it was 8.5 points fewer (0.8 to 16.2). The gap differs by 3.8 points between the precisions (-4.6 to +12.3), so no difference is seen. Base solves 115 problems at 8 bits and 114 at 3 bits, Swift 109 and 103.

| | Base | Swift |
|---|---|---|
| AIME 2026, wrong | I-14 | I-01, I-15 |
| AIME 2026, truncated | I-15 | none |
| GPQA Diamond, wrong | 079, 098, 102, 113, 130 | 037, 079, 085, 091, 098, 102, 113, 130 |
| LiveCodeBench, wrong | 3795, abc387_b, abc396_e, abc397_d, abc398_d, arc191_c | 3743, 3795, abc388_f, abc389_e, abc389_g, abc396_e, abc397_d, arc190_c, arc191_c, arc196_a |
| LiveCodeBench, truncated | arc190_c, arc193_d | arc193_d |

**Errors of the LiveCodeBench tests.** Every rejected program was run again and checked. In abc397_d the test data has a wrong expected output, and both programs are right. In arc191_c several outputs are valid, but the tests accept only one. The program by base is right there, and the one by Swift is too slow. The tables above do not include these corrections. With them, base has 44 correct and 4 wrong answers on LiveCodeBench and Swift has 40 and 9. The pooled numbers are then 10 and 3 (exact p = 0.09).

UkisAI reports 7 points more for Swift on LiveCodeBench with the full weights, as a mean over several seeds. This sample does not show such a gain. It has one answer per problem, so it does not rule one out on other seeds or problems.

**UkisAI's token limit.** This check was added after the results were known. UkisAI stops its LiveCodeBench answers at 32,768 tokens, and the runs here allow 131,072. If every answer with more than 32,768 tokens counts as not solved, base has 32 of 50 correct and Swift 37. Five problems are then solved only by Swift and none only by base (exact p = 0.06). At 3 bits the same limit gives 32 for base and 27 for Swift (p = 0.23). The two precisions disagree, so this does not show that Swift solves more problems under a short limit. UkisAI's other limits do not change any count here.

### Repeated answers to AIME 2026

![The 12 words per 1,000 reasoning tokens and the reasoning length in the repeated answers at 8 bits, base against Swift](docs/q8-repeats.png)

Both checkpoints answer 28 of the AIME problems 3 more times, with the same seeds and at most 131,072 tokens. The first answer from above is the first round, so there are 4 answers per problem. Each dot is one problem.

| 28 problems, 4 answers each | Base | Swift | Change |
|---|---|---|---|
| Correct answers | 105 of 112 | 107 of 112 | +1.8 points (-2.7 to +7.1) |
| Correct in each round, of 28 | 26, 27, 26, 26 | 26, 27, 27, 27 | |
| Wrong answers | 4 | 3 | |
| Truncated answers | 3 | 2 | |
| Reasoning tokens, geometric mean | 3,873 | 3,360 | -13% (-22% to -4%) |
| Reasoning tokens, total | 1,655,178 | 1,502,717 | -9% (-28% to +19%) |
| The 12 words per 1,000 reasoning tokens | 12.4 | 9.5 | -2.9 (-3.8 to -1.9) |

**Accuracy.** There is no clear difference. At 3 bits Swift solves 107 of 112 and base 102, and the change does not clearly differ between the precisions (-2.7 points, -8.0 to +2.7). If AIME 2026 counts with these 4 answers, Swift solves 4.2 points fewer of the 130 problems (from 9.2 fewer to 0.4 more), against 4.6 points with the single answers. This was not planned. The gap comes from GPQA Diamond and LiveCodeBench, which have one answer per problem.

**Length.** Swift's reasoning is shorter in 21 of 28 problems, and its geometric mean is lower in 3 of 4 rounds. The total is not clearly lower, because a few long problems dominate it. I-15 alone has 31% of base's tokens, and on II-15 Swift writes 72% more tokens than base.

**I-15.** Swift never solves this problem. It writes 46 and 79, and two answers are truncated. The correct answer is 83. Base solves it once in 4 attempts, and the other three are truncated. The repeated answers at 3 bits have the same counts.

## Limitations

- The 3-bit checkpoints wrote the texts for the comparison on the same text. The answers written at 8 bits were not replayed.
- GPQA Diamond and LiveCodeBench have one answer per problem and checkpoint. At 3 bits, [repeated answers](base-vs-swift.MD#repeated-answers-to-aime-2026) showed that a single round on AIME 2026 can be off by two or three problems.
- The probe and the fixed shift at 8 bits cover AIME 2026 and GPQA Diamond, not LiveCodeBench. The recordings of LiveCodeBench take 207 GB, so they were deleted in batches after the tables were made.
- 8 bits are not full precision. Only the 100 changed tensors and the n-gram table are in BF16.
- The control measures only the noise of the inference numerics. It does not show whether another fine-tune would lower the same words.
