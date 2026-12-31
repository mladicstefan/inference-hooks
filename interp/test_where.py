import numpy as np
import where

fifth, uncertain = where.cells(np.arange(100.0))
assert fifth.tolist() == [i // 20 for i in range(100)]
assert uncertain.sum() == 10 and uncertain[90:].all()

# two positions with three likely tokens each, the words of the only group are tokens 5 and 7
rows = np.zeros(4, [("top_id", "<i4", 3), ("top_lp", "<f4", 3)])
rows["top_id"], rows["top_lp"] = [5, 6, 7], np.log([0.5, 0.25, 0.125])
where.records = lambda path: (10, rows)  # the file starts at token 10
mask = np.isin(np.arange(9), [5, 7])
out = where.sums("x.cap", np.array([11, 13]), (np.array([0, 4]), np.array([0, 1])), [mask])
assert out.shape == (1, 5, 2)
assert np.isclose(out[0, 0, 0], 0.625) and np.isclose(out[0, 4, 1], 0.625)
assert np.isclose(out.sum(), 1.25), "the positions that are not asked for do not count"
print("ok")
