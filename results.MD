# Results

Two low-bit versions of UkisAI's Swift Qwen4 35B-A3B, IQ2_S (13.4 GB) and IQ3_XXS (15.5 GB), each answered 16 hard AIME problems 4 times. That is 64 answers per version, at reasoning effort `xhigh` and with at most 131,072 tokens. Everything ran on one PC with a 16 GB graphics card.

After each run, `settled.py` took the thinking up to every 1,024th token, closed it there and asked for the answer. We call this a trial answer. It did not change the run. A trial answer is sure when its confidence is at least 0.9.

## Main points

- In the right answers, 23% (IQ2_S) and 34% (IQ3_XXS) of the thinking came after the trial answer was already right and stayed right.
- More tokens still gave more right answers, so a long answer is not always overthinking.
- In 16 of the 128 answers, a right trial answer turned wrong again. 11 of them still ended right, 5 were unfinished and none ended wrong.
- Every rule that stops early lost right answers. The warning was not clearly better than a fixed token limit.

## Right answers by token limit

| Token limit | IQ2_S right | Wrong | Unfinished | Mean thinking | IQ3_XXS right | Wrong | Unfinished | Mean thinking |
|---|---|---|---|---|---|---|---|---|
| 32,768 | 39 | 3 | 22 | 18,423 | 40 | 2 | 22 | 16,970 |
| 65,536 | 49 | 5 | 10 | 26,563 | 53 | 3 | 8 | 23,956 |
| 131,072 | 53 | 6 | 5 | 34,890 | 55 | 4 | 5 | 30,322 |

The two versions show no clear difference. At 131,072 tokens, IQ3_XXS has 2 more right answers, with a 95% interval of -4 to +8.

## Right trial answers that turned wrong

| | IQ2_S, all | IQ2_S, sure | IQ3_XXS, all | IQ3_XXS, sure |
|---|---|---|---|---|
| Answers with a right trial answer before the last trial | 39 | 38 | 37 | 36 |
| Of those, the next trial answer was wrong at least once | 10 | 5 | 6 | 1 |
| Of those, ended right | 8 | 4 | 3 | 0 |
| Of those, ended wrong | 0 | 0 | 0 | 0 |
| Of those, unfinished at the limit | 2 | 1 | 3 | 1 |
| How often a right trial answer was followed by a wrong one | 18 of 350 (5.1%) | 6 of 267 (2.2%) | 7 of 505 (1.4%) | 1 of 301 (0.3%) |

The "sure" columns count only right trial answers with a confidence of at least 0.9.

Being sure does not make a trial answer right. Of all sure trial answers, 43% (IQ2_S) and 81% (IQ3_XXS) were right. Three problems cause 314 of the 401 wrong ones of IQ2_S.

## The warning

It fires after 3 equal, sure trial answers in a row, or after 12,288 tokens without a sure one. Among answers longer than 12,288 tokens, it fired on all 10 unfinished ones, and also on 52 of the 53 that ended right. So it finds long thinking, but it does not separate overthinking from hard work.

## Stopping early

| Stop at | IQ2_S right | Thinking saved | IQ3_XXS right | Thinking saved |
|---|---|---|---|---|
| nothing, as run | 53 | | 55 | |
| 3 equal, sure trial answers | 43 | 46% | 51 | 29% |
| the same, after 12,288 tokens | 47 | 40% | 53 | 24% |
| 32,768 tokens | 45 | 47% | 49 | 44% |

Against a fixed limit with the same savings, the first two rules gave between 4.0 fewer and 1.6 more right answers. Every 95% interval includes zero. We added this comparison after we saw the results.

## Penalising "wait"

Lotfi et al. penalise words such as "wait" to shorten the thinking of low-bit models ([arXiv:2606.00206](https://arxiv.org/abs/2606.00206)). We applied their penalty from the warning on, to 44 IQ2_S answers with a limit of 32,768 tokens. The words became 61% rarer, but the thinking did not get shorter.

| | Right | Mean thinking |
|---|---|---|
| With the penalty | 22 | 24,066 |
| Without it | 23 | 23,980 |

## One answer up close

This is AIME 2026 II, problem 15, the fourth try of IQ2_S. The last cell of `explore.py` draws its activations.

1. At about token 5,100 the model writes "Let's guess answer is something like 93".
2. From token 19,456 to 27,648 the trial answer is 393, which is right.
3. At about token 28,100 the model writes "slightly different approach". Its state becomes similar to the opening again, where it was looking for an approach. The entropy rises to about 0.67 nats, near the opening's peak of 0.74.
4. At token 28,672 the trial answer is 93 again.
5. The answer ends right, with 393, after 29,497 tokens of thinking.

We call this a restart. It is one answer, and we noticed it after the fact. We have not tested whether other answers show the same.

## What these results do not show

- They do not show how the full weights behave. In one study, overthinking caused 52% of the errors at 3 bits and 26% at full precision ([arXiv:2606.00206](https://arxiv.org/abs/2606.00206)). We tested low-bit versions because they are what people download. In the 30 days before 28 December 2026, UkisAI's [2 to 4-bit files](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF) had 766,018 downloads and the [full weights](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) had 11,736.
- They do not compare with UkisAI's score. UkisAI allows [250,000 tokens](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) for each AIME 2026 answer, and we used only problems 12 to 15 of each exam.
- They do not support small differences. With 16 problems, the 95% interval of the right answers is 44 to 60 for IQ2_S and 45 to 62 for IQ3_XXS.
- They do not show that the rules work on new problems. We chose the 12,288 tokens on an earlier run of the 8 problems from 2025.
- They do not cover long answers such as code or an essay. The rules compare trial answers as text, which suits a number.
- They do not show that activations detect overthinking. The warning does not use them.

## Next

1. Test on all 64 answers whether a restart makes the trial answer change, and whether it predicts this better than the confidence of the trial answer, which needs no activations.
2. If it does, try a separate fix for each type of overthinking, such as steering the activations or an engram table. We have not tested either.
