import numpy as np

from inside import signals, similarity, token_loop

ids = np.r_[np.arange(100, 150), np.tile(np.arange(10), 5), 7]
assert token_loop(ids) == (50, 10, 5.0)

# every next token has probability 0.5 and is ranked second, except the last one, which is outside the saved list
cap = {"token": np.array([1, 2, 3, 9]), "top_id": np.array([[5, 2], [5, 3], [5, 6], [5, 6]]), "top_lp": np.log(np.full((4, 2), 0.5))}
prob, entropy, chance = signals(cap, 1, 3)
assert np.allclose([prob, entropy, chance], [0.5, np.log(2), 0.25])
assert np.isclose(signals(cap, 1, 4)[2], 0.125), "an unsaved token counts as the least likely saved one"

x = np.array([[2, 1], [1, 2], [3, 1], [1, 0]], "f2")
assert np.isclose(similarity(x, 2, 4, 2, np.array([1, 1], "f4")), (1 - 1) / 2), "same direction, then the opposite one"
print("ok")
