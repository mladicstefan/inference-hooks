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
