import numpy as np
from probe import auc, baseline, fit

rng = np.random.default_rng(0)
x = rng.normal(size=(20000, 3))
y = rng.random(20000) < 1 / (1 + np.exp(-(x @ [2, -1, 0] - 1)))
assert np.allclose(fit(x, y), [2, -1, 0, -1], atol=0.1)

score, y = np.array([0.1, 0.4, 0.35, 0.8]), np.array([False, False, True, True])
assert auc(score, y, np.ones((1, 4))).tolist() == [0.75]
# a position that counts twice is the same as two positions
twice = auc(np.r_[score, 0.35], np.r_[y, True], np.ones((1, 5)))
assert np.allclose(auc(score, y, np.array([[1, 1, 2, 1]])), twice)

# in the training half, the row itself does not count
token, y, train = np.array([3, 3, 3, 3]), np.array([1, 0, 0, 1]), np.array([1, 1, 1, 0], bool)
odds = baseline(token, np.zeros(4), y, train)
mean = 1 / 3
for row, (hit, seen) in enumerate([(0, 2), (1, 2), (1, 2), (1, 3)]):
    p = (hit + 5 * mean) / (seen + 5)
    assert np.isclose(odds[row, 0], np.log(p / (1 - p))) and np.isclose(
        odds[row, 2], np.log1p(seen)
    )
print("ok")
