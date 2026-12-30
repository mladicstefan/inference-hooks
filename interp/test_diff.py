import numpy as np
import polars as pl
from diff import layers, log_softmax, outputs, summarize
from split import split
from weights import matrix_stats

rng = np.random.default_rng(0)
T, V, D = 300, 50, 16


def sketched(x):
    return np.c_[np.linalg.norm(x, axis=1), x].astype("f4")


def model(writes, experts, keep):
    stream = np.cumsum(writes, axis=0)
    names = ["inp_embd", "ffn_inp-0", "l_out-0", "ffn_inp-1", "l_out-1"]
    return pl.DataFrame(
        {name: sketched(x) for name, x in zip(names, stream)}
        | {
            "ffn_moe_topk-1": np.tile(experts, (T, 1)).astype("f2"),
            "ffn_moe_weights-1": np.tile([0.75, 0.25], (T, 1)).astype("f2"),
            "gate-0": np.full((T, 3), np.log(keep), "f2"),
            "beta_sigmoid-0": np.full((T, 3), 0.5, "f2"),
        }
    )


# the FFN of layer 0 adds the same vector for every token, everything else is equal
writes = rng.standard_normal((5, T, 64))
moved = writes.copy()
moved[2] += rng.standard_normal(64)
table, used = layers(model(writes, [3, 5], 0.9), model(moved, [3, 7], 0.8), 8)
row = {(r["layer"], r["block"]): r for r in table.group_by("layer", "block").mean().to_dicts()}
assert row[0, "attention"]["change"] == 0 and row[0, "attention"]["part"] == 0
assert np.isclose(row[0, "ffn"]["constant"], 1, atol=0.1), "one vector for all tokens"
total = sum(r["part"] for r in row.values())
assert np.isclose(row[0, "ffn"]["part"], total, rtol=1e-3), "all of the change is made in one block"
assert row[1, "ffn"]["write_change"] < 1e-5 < row[1, "ffn"]["change"], "carried on, not added to"
assert np.isclose(row[1, "ffn"]["same_experts"], 1 / 3) and np.isclose(
    row[1, "ffn"]["same_route"], 0.75
)
assert np.isclose(row[0, "attention"]["memory_keep_change"], 0.1, atol=1e-3)
assert [x[5] for x in used[1]] == [T, 0] and [x[7] for x in used[1]] == [0, T]

texts = pl.concat(
    [table.select(pl.lit(name).alias("text"), pl.all()) for name in "abc"], how="diagonal"
)
s = summarize(texts).filter(layer=0, block="ffn").to_dicts()[0]
assert np.isclose(s["part"], 1, rtol=1e-3) and s["change_low"] <= s["change"] <= s["change_high"]


# KL against its definition, with two different output matrices
state = [rng.standard_normal((T, D)).astype("f2") for _ in range(2)]
head = [rng.standard_normal((V, D)).astype("f4") for _ in range(2)]
p, q = (log_softmax(x.astype("f4") @ h.T) for x, h in zip(state, head))
token = rng.integers(0, V, T)
caps = [
    pl.DataFrame({"token": token, "result_norm": x, "top_lp": np.sort(lp, 1)[:, ::-1][:, :5]})
    for x, lp in zip(state, (p, q))
]
out, up, down = outputs(*caps, *head)
likely = np.maximum(np.exp(p), np.exp(q)) > 0.01
assert (up == ((np.exp(q - p) > 2) & likely).sum(0)).all() and down.sum() > 0
assert np.allclose(out["kl"], (np.exp(q) * (q - p)).sum(1), atol=1e-4) and out["kl"].min() >= 0
assert np.isclose(out["new_logp"][6], q[6, token[7]], atol=1e-4), "row i predicts token i + 1"
assert out["base_logp"][-1] is None

assert split(np.array([1, 2, 3, 4]), np.array([1, 2, 9])) == 2
assert split(np.array([1, 2, 3]), np.array([1, 2])) is None

# fine-tuning is a change in few directions, rounding is one in almost all
w = rng.standard_normal((200, 300))
low = matrix_stats(w, w + np.outer(rng.standard_normal(200), rng.standard_normal(300)))
noise = matrix_stats(w, w + 0.01 * rng.standard_normal((200, 300)))
assert np.isclose(low["stable_rank"], 1) and np.isclose(low["top10"], 1)
assert np.isclose(noise["stable_rank"], noise["noise_rank"], rtol=0.1)
assert np.isclose(noise["change"], 0.01, rtol=0.02) and matrix_stats(w, w)["change"] == 0
print("ok")
