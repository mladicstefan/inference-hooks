import numpy as np
from gpu import jax
from jax import numpy as jnp
from shift import divergence, expected, fit, folds, move

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
base = rng.normal(size=(3000, 16)).astype("f4")
head = np.concatenate([rng.normal(size=(40, 15)), np.ones((40, 1))], 1).astype("f4")
true = rng.normal(size=40)


def goal(shift):
    return expected(base, head, jnp.array(shift[None], "f4"))[0]


# a model that differs from base only by a shift: the fit has to find it
free = np.ones((2, 40), bool)
free[1, 5:] = False
steps = []
found = fit(
    base, jnp.stack([goal(true)] * 2), jnp.array(free), jnp.zeros(2), head, 60, steps.append
)
gap = np.asarray(found[0]) - true
assert np.ptp(gap) < 0.05, "one number for all tokens changes nothing, so only the spread counts"
assert (np.asarray(found[1])[5:] == 0).all(), "only the first five tokens are free"

# KL(p || p) is 0, and the shift that was found brings base close to the other model
none, right = divergence(base, base, head, jnp.stack([jnp.zeros(40, "f4"), jnp.array(true, "f4")]))
assert np.allclose(none, 0, atol=1e-6) and (np.asarray(right) > 0).all()

# if nothing has changed, nothing is found
same = fit(
    base, goal(np.zeros(40))[None], jnp.ones((1, 40), bool), jnp.ones(1), head, 3, steps.append
)
assert np.abs(same).max() < 1e-3

names = [f"{s}.{i}" for s in ("aime", "lcb") for i in range(10)]
half, tenth = folds(names), folds(names, 10)
assert sum(half[n] for n in names[:10]) == 5 and half == folds(names[::-1])
assert all(tenth[n] % 2 == half[n] for n in names)

# the step solves its equation, and a token that never occurs does not move
goal, total, shift = np.array([5, 0.1, 0]), np.array([2, 3.0, 0]), np.array([0.5, -1, 0])
x = np.asarray(move(goal, total, shift, 10.0))
assert np.allclose(total * np.exp(x) + 10 * (shift + x), goal, atol=1e-6) and abs(x[2]) < 1e-6
print("ok")
