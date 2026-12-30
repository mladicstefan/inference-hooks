# Base Qwen4 against Swift

Swift is UkisAI's fine-tune of Qwen4 35B-A3B. This page shows what the fine-tune changed in the weights, in the internal state and in the predictions.

This is a first version. Charts 1 to 7 use 4 of the 16 texts, which hold 18,338 tokens. The runs that separate training from rounding are still going.

## What I compared

Both models are IQ3_XXS files, so most of their weights are rounded to a few bits. Both read the same text, token by token. The text is 16 AIME problems with answers that Swift wrote earlier, cut at 8,192 tokens. Because the text is the same, token 500 in base can be compared with token 500 in Swift.

The charts use three colours.

| Colour | Comparison | What it shows |
|---|---|---|
| Orange | Base against Swift, as downloaded | Training and rounding together |
| Grey | Base against base, with batches of 256 tokens where the first run had 512 | Noise of the calculation |
| Blue | Base against Swift, with the changed weights unrounded | Training alone, so far only in chart 8 |

An orange line means something only where it is above the grey line.

## Results

- Training changed only the attention weights. 100 of 912 tensors differ, all in the full and linear attention of the 40 layers. The experts, the routers and the token tables are the same in both files.
- Training moved each of these matrices by about 0.1%. In the downloaded files most of them differ by 2% to 12%, because each file was rounded separately.
- After the last layer, the distance between the internal states of base and Swift is 16% of their length. Between two runs of base with different batch sizes it is 9%.
- Both models have the same first choice for 96.3% of the tokens. Base with another batch size has the same first choice for 98.1%.
- When each model writes its own answer, the two answers differ after 2 to 56 tokens. This happened in all 16 problems.

The orange numbers do not show how much of the difference comes from training. The blue runs will show that.

## Charts

### 1. Predictions

![Share of tokens with a larger KL divergence than the value on the horizontal axis](docs/diff-kl.png)

After every token of the text, a model gives each of the 248,320 possible next tokens a chance. The KL divergence is one number for how far apart the chances of the two models are at that place. 0 means they are equal. The 18,338 tokens give 18,338 such numbers. These are three of them.

| KL divergence | Text so far ends with | Next token | Chance in base | Chance in Swift |
|---|---|---|---|---|
| 0.001 | `any sign. Condition` | `1` | 89.0% | 90.6% |
| 0.1 | `Pattern (---):` | ` a` | 78.5% | 57.8% |
| 0.8 | `c<0 then b<c<0` | `.` | 85.9% | 38.7% |

To read the chart, pick a value on the horizontal axis, for example 0.1. The height of the line is the share of tokens with a larger KL divergence. At 0.1 this is 5.3% for Swift, which is 977 tokens, and 1.3% for the noise, which is 236 tokens. A lower line means that the two models predict more alike.

| | Mean KL divergence, nats | Same first choice |
|---|---|---|
| Base, other batch size | 0.012 (0.008 to 0.015) | 98.1% (97.9% to 98.3%) |
| Base against Swift | 0.030 (0.023 to 0.036) | 96.3% (95.7% to 96.8%) |

The brackets hold the 95% interval over the texts. With 4 texts it is a rough guide.

### 2. Internal state in each layer

![Distance between the states of the two models after every layer](docs/diff-layers.png)

The residual stream is the state that each layer reads and adds to. It is a list of 8,192 numbers for every token. The chart takes the state of both models at the same token and layer, and shows the distance between the two, divided by the length of the state in base. 0% means that the two states are equal.

- Orange is the distance between base and Swift. It is largest at layer 24, with 21%.
- Grey is the distance between two runs of base, one with batches of 512 tokens and one with 256. It is 12% at layer 24. Swift is not part of the grey line.

The state of Swift is not larger than that of base. At layer 24 the mean length is 39.5 in base and 39.6 in Swift. The states have the same length and point in slightly different directions. The band around each line is the 95% interval.

### 3. Internal state at each token

![Change at every token and layer of one answer](docs/diff-tokens.png)

This is the measure of chart 2 for one answer. Tokens run from left to right and layers from bottom to top. Darker means more change. The upper map is the noise and the lower map is Swift. Of the 23 stretches of 32 tokens that change most in Swift, 18 are also among the 23 that change most in the noise. The model reacts strongly to any small change at these places.

### 4. Which blocks cause the change

![Part of every block in the final change](docs/diff-blocks.png)

Each layer has an attention block and an FFN block with the experts. A bar shows how much of the change after the last layer comes from that block, and all bars add up to 100%. The attention of layers 36, 33 and 29 and the experts of layer 39 make up 58%. The weights of the experts are the same in both files, so their bars come from a changed input.

### 5. Is it the same change for every token?

![Share of the change that is the same for every token](docs/diff-constant.png)

100% would mean that Swift adds one fixed vector to the state of every token. The highest value is 14%, at layer 11. The noise stays below 0.3%. Most of the change depends on the token.

### 6. Experts

![Shared experts in every layer](docs/diff-experts.png)

Each layer sends a token to 8 of 256 experts. The chart shows how many of the experts used by either model are used by both. The mean over all layers is 88% for Swift and 93% for the noise. The routers are the same in both files, so a token goes to other experts only because its state changed.

### 7. Linear attention

![Change of what linear attention keeps and writes](docs/diff-memory.png)

30 of the 40 layers use linear attention, which has a memory of fixed size. At every token, each head decides how much of the memory it keeps and how strongly it writes, both between 0 and 1. The chart shows the mean difference between the models. The largest differences are 0.010 for keeping and 0.022 for writing. The noise reaches 0.006 and 0.013.

### 8. Weights

![Change of every weight matrix that differs](docs/diff-weights.png)

Each dot is one of the 100 changed matrices, and the scale is logarithmic. The blue dots compare the unrounded weights, and the orange dots compare the downloaded files. 20 matrices are not rounded in the downloaded files, so their orange dots are hidden behind the blue ones.

The training changed the weights in few directions. The stable rank of the change is about 3% of the value for random noise of the same shape.

### 9. Own answers

![Tokens before the answers split](docs/diff-splits.png)

This is a separate test. Each model wrote 512 tokens per problem and always took its likeliest token. A dot is one problem and shows how many tokens were the same before the first different one. As a control, base wrote the answers to 4 problems twice with the same settings. Those answers were identical.

## Limits

- Swift wrote the text that both models read. Base may have written something else.
- The test has 16 problems of one kind and only the first 8,192 tokens of each text.
- The base file came with an n-gram table that was rounded more. Both models used Swift's table here.
- Charts 2 to 5 use sketches of 64 numbers in place of the full state. A single length is off by about 9%. This error averages out over many tokens.
- The unrounded weights come from the files of unsloth for base and bartowski for Swift. The 20 matrices that are not rounded in the downloaded files are identical there.

## Files

[`src/explore_diff.py`](src/explore_diff.py) draws the charts. The tables are in `runs/base-swift/`. `interp/diff.py`, `interp/weights.py` and `interp/split.py` make them, and the [README](README.md#compare-two-models) shows how to run them.
