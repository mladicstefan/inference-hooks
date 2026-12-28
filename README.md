# inference-hooks

![Hook points in one layer, the row saved for each token, and the reasoning rows used for features](docs/hooks.gif)

The values in the picture are illustrative.

`capture` hooks a Qwen3.5 GGUF while llama.cpp runs it and saves the activations of every token, including the reasoning between `<think>` and `</think>`. The output is the input for feature finding. The hooks are llama.cpp's eval callback, so llama.cpp needs no patch.

| Hook | llama.cpp tensor | Saved for each token |
|---|---|---|
| Attention output | `attn_output-N` or `linear_attn_out-N` | L2 norm, every layer |
| FFN output | `ffn_out-N` | L2 norm, every layer |
| Residual after the layer | `l_out-N` | L2 norm for every layer, full float16 vector for the layers you choose |
| Logits | read after decode | 20 most likely tokens and their logprobs |

## Run

```sh
git clone --depth 1 --branch b13759 https://github.com/ggml-org/llama.cpp
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build llama.cpp/build --target llama -j
./build.sh llama.cpp "$PWD/llama.cpp/build/bin"

./capture model.gguf ids.txt out.cap 5,11,17,23
python3 read.py out.cap
```

`ids.txt` holds the token ids, for example `[2, 90448, 6982]`. `5,11,17,23` are the layers whose residual vectors are kept. `read.py` needs numpy and polars, and writes `out.parquet` with one row per token.

Keep the last layer. Applying the model's output norm and head to its residual reproduces the full logits closely, so the file stores only the top 20.

## Read a reasoning trace

```python
from read import load

df = load("out.cap")
start, end = df["token"].index_of(248068), df["token"].index_of(248069)  # <think>, </think>
X = df["resid_23"].to_numpy()[start + 1:end]  # tokens x embedding
```

`ids.txt` can hold a finished trace, or a prompt that the model continues with `-n 2000 -temp 0.7`. `-n` generates exactly that many tokens and does not stop at the end of the answer. Do not mix the two in one dataset. On Qwen3.5-0.8B, generated rows differ from a replay of the same tokens by about 5% in the last residual, because llama.cpp computes a one-token batch with different kernels.

## Find features

1. Label the tokens or sentences where a behavior happens, such as a self-correction. To find the sentences that change the final answer, sample new endings with and without each sentence and compare the answers [1]. Do not use entropy as the label. On Qwen3-8B, 47.9% of the tokens after which the success rate drops sharply were near-certain greedy picks [2].
2. Subtract the mean residual of the other tokens from the mean residual of the labelled tokens. The result is a direction for that behavior [3]. Start here before you train a sparse autoencoder. On Gemma-2 the difference of means detected concepts with a mean AUROC of 0.942, against 0.917 for sparse autoencoder features picked with the same labels [4].
3. Score the direction on problems it was not fitted on. Compare it with scores that need no activations, such as the position in the trace and the saved logprobs. One probe scored an AUROC of 0.849 across problems, but 0.496 within a problem, which is chance [5]. On Qwen3-4B no single probe found the failing step better than a rule that reads only the trace length [6].
4. Add the direction to the residual and check that the behavior changes. A direction can predict errors and still not repair them [7]. `capture` only reads activations. llama.cpp adds a direction with `llama_set_adapter_cvec`.

## References

1. Bogdan et al., Thought Anchors: Which LLM Reasoning Steps Matter? [arXiv:2506.19143](https://arxiv.org/abs/2506.19143)
2. Ko et al., Cliff Tokens: Analyzing Failure Trigger Tokens in LLM Mathematical Reasoning. [arXiv:2606.25524](https://arxiv.org/abs/2606.25524)
3. Venhoff et al., Understanding Reasoning in Thinking Language Models via Steering Vectors. [arXiv:2506.18167](https://arxiv.org/abs/2506.18167)
4. Wu et al., AxBench: Steering LLMs? Even Simple Baselines Outperform Sparse Autoencoders. [arXiv:2501.17148](https://arxiv.org/abs/2501.17148)
5. Bulut, It's the Problem, Not the Path: Budget and Difficulty Confounds in LLM Reasoning Trajectories. [arXiv:2609.03436](https://arxiv.org/abs/2609.03436)
6. Subhnil et al., Effectiveness of Hidden-State Probes for Localizing Reasoning Failures. [arXiv:2610.22046](https://arxiv.org/abs/2610.22046)
7. Yuan et al., Hidden Error Awareness in Chain-of-Thought Reasoning: The Signal Is Diagnostic, Not Causal. [arXiv:2605.09502](https://arxiv.org/abs/2605.09502)
