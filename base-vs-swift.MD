# Base Qwen4 against Swift

What did UkisAI's fine-tune Swift change in Qwen4 35B-A3B? Both models read the same tokens: 16 AIME problems with the answers that Swift had written, cut at 8,192 tokens. `diff.py`, `weights.py` and `split.py` compared them. The charts come from [`src/explore_diff.py`](src/explore_diff.py), the tables are in `runs/base-swift/`.

> First version. The charts of the activations use 4 of the 16 texts (18,338 tokens). The runs that show the training alone, without the rounding of the weights, are not done yet.

## Main points

- **Only attention was trained.** 100 of 912 tensors differ, all in the full and linear attention of the 40 layers. The experts, the routers and the token tables are the same in both files.
- **The training is small, the rounding is large.** The training moved every changed matrix by about 0.1%. In the IQ3_XXS files they differ by 2% to 11%, because each file was rounded on its own. The activations below show both together.
- **The calculation has noise too.** The same model with another batch size already changes the state in the late layers by about 10%. Swift changes it by about 16% to 20%.
- **The models still agree on most tokens.** They have the same first choice for 96.3% of the tokens. The same model with another batch size has 98.1%.
- **On their own they split quickly.** In all 16 problems the two answers split after 2 to 56 tokens. Base run twice with the same settings never split (4 of 4).

## Predictions

| | Mean KL divergence, nats | Same first choice |
|---|---|---|
| Base twice, other batch size | 0.012 (0.008 to 0.015) | 98.1% (97.9% to 98.3%) |
| Base against Swift, as downloaded | 0.030 (0.023 to 0.036) | 96.3% (95.7% to 96.8%) |

In brackets the 95% interval over the texts. With 4 texts it is only a rough guide.

![Share of tokens above every KL divergence](docs/diff-kl.png)

## Residual stream

The change grows until layer 23 and stays high after that. The grey line is the noise of the calculation.

![Change of the residual stream after every layer](docs/diff-layers.png)

One answer, token by token:

![Change at every token and layer of one answer](docs/diff-tokens.png)

Few blocks cause most of the change at the end: the attention of layers 36, 33 and 29 and the experts of layer 39 make up 58% of it.

![Part of every block in the final change](docs/diff-blocks.png)

Up to 14% of the change (layer 11) is the same for every token, against 0.3% at most in the noise. So the difference has a small common direction, but most of it depends on the token.

![Share of the change that is the same for every token](docs/diff-constant.png)

## Experts and linear attention

The experts are the same in both files, so a token only takes another route because its state changed. On average both models share 88% of the experts they use for a token. Noise alone gives 93%.

![Shared experts in every layer](docs/diff-experts.png)

![Change of what linear attention keeps and writes](docs/diff-memory.png)

## Weights

Without the rounding, the change is concentrated in few directions: its stable rank is about 3% of what random noise of the same shape would have.

![Change of every weight matrix that differs](docs/diff-weights.png)

## Own answers

![Tokens before the answers split](docs/diff-splits.png)

## Limits

- Swift wrote the text that both models read, so base reads text it might not have written.
- 16 problems of one kind, only the first 8,192 tokens.
- The base file came with a more strongly rounded n-gram table. Both models used Swift's copy here.
- The lengths of changes come from sketches of 64 numbers. One length is off by about 9%, the means are not.
- The unrounded weights come from the files of unsloth (base) and bartowski (Swift). The tensors that are not rounded in the IQ3_XXS files are the same there, byte for byte.
