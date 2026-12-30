"""uv run interp/weights.py BASE.gguf NEW.gguf out.parquet

Compares the weights of two models of the same shape, one row per matrix. Every expert is a matrix.
The weights are all known, so nothing here is a sample and no number has an interval.
"""

import importlib.util
import os
import re
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

os.environ.setdefault(
    "OPENBLAS_NUM_THREADS", "4"
)  # with all 16 the eigenvalues take 20 times longer
import jax.numpy as jnp
import numpy as np
import polars as pl
from gguf import GGMLQuantizationType, GGUFReader, GGUFValueType
from gguf.quants import dequantize
from gpu import jax

jax.config.update("jax_enable_x64", True)
PIECE = 2**25  # weights to unpack at once, which needs about 1.3 GB on the GPU


def gguf_unpackers():
    """gguf's own unpackers, from a second copy of its module that uses jax.numpy as np."""
    spec = importlib.util.find_spec("gguf.quants")
    copy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(copy)
    for quant in copy._type_traits.values():
        quant.init_grid()
    copy.np = jnp
    # MXFP4 holds values below 1e-38, and jax rounds those to zero on the CPU
    return {k: q for k, q in copy._type_traits.items() if k != GGMLQuantizationType.MXFP4}


UNPACKERS = gguf_unpackers()


@partial(jax.jit, static_argnames="kind")
def jit_unpack(raw, kind):
    return UNPACKERS[kind].dequantize_rows(raw)


def unpack(raw, kind):
    return jit_unpack(raw, kind) if kind in UNPACKERS else dequantize(raw, kind)


# with triton, compiling takes 6 seconds per shape instead of 0.4, and the result is not faster
@partial(jax.jit, static_argnames="tall", compiler_options={"xla_gpu_enable_triton_gemm": False})
def sums(x, y, tall):
    """Sums over (experts, rows, columns). Those of two pieces of a tall matrix can be added."""
    # float32 is not enough to add up millions of products
    a, b = x.astype("f8"), y.astype("f8")
    d = b - a
    parts = (d**2, a**2, b**2, a * b, jnp.sign(x) != jnp.sign(y))
    d = d.astype("f4")
    # by default a GPU multiplies float32 with only 10 bits, which moves the results by 2e-4
    gram = jnp.matmul(*((d.mT, d) if tall else (d, d.mT)), precision="highest")
    return jnp.stack([p.sum((1, 2), dtype="f8") for p in parts], 1), gram


@jax.jit
def top10(gram):
    """The 10 largest eigenvalues of each matrix. eigvalsh would compute all the vectors too."""
    n = gram.shape[-1]
    _, diagonal, beside, _ = jax.lax.linalg.tridiagonal(gram)
    find = partial(
        jax.scipy.linalg.eigh_tridiagonal,
        eigvals_only=True,
        select="i",
        select_range=(max(n - 10, 0), n - 1),
    )
    return jax.vmap(find)(diagonal, beside)


class Reader(GGUFReader):
    """Steps over long lists such as the vocabulary, on which gguf spends 10 seconds per file."""

    def _get_field_parts(self, orig_offs, raw_type):
        if raw_type != GGUFValueType.ARRAY:
            return super()._get_field_parts(orig_offs, raw_type)
        kind, count = struct.unpack_from("<IQ", self.data, orig_offs)
        end = orig_offs + 12
        if kind == GGUFValueType.STRING:
            for _ in range(count):
                end += 8 + struct.unpack_from("<Q", self.data, end)[0]
        else:
            end += count * np.dtype(self.gguf_scalar_to_np[kind]).itemsize
        return end - orig_offs, [], [], [GGUFValueType.ARRAY]


def tensors(path):
    """All tensors with their file, also those in the other parts of a split model."""
    parts = sorted(Path(path).parent.glob(re.sub(r"-00001-of-", "-?????-of-", Path(path).name)))
    return {t.name: (p, t) for p in parts for t in Reader(p).tensors}


def same(base, new, step=4096):
    (path, a), (other, b) = base, new
    return path.samefile(other) or (
        a.tensor_type == b.tensor_type
        and all(
            np.array_equal(a.data[i : i + step], b.data[i : i + step])
            for i in range(0, len(a.data), step)
        )
    )


def tensor_stats(a, b):
    """One dict per matrix, so one per expert."""
    dims = a.data.ndim
    count, n = len(a.data) if dims > 2 else 1, int(a.shape[0])
    m = int(a.n_elements) // count // n
    raw = [(t.data.reshape(count, -1, t.data.shape[-1]), t.tensor_type) for t in (a, b)]
    many = max(1, PIECE // (m * n))
    tall = m >= n
    step = max(1, PIECE // n) if tall else m
    out = []
    for i in range(0, count, many):
        total = gram = 0
        for j in range(0, m, step):
            x, y = (unpack(data[i : i + many, j : j + step], kind) for data, kind in raw)
            part = sums(x, y, tall)
            total, gram = total + part[0], gram + part[1]
        power = np.asarray(top10(gram), "f8")  # squared singular values of the change
        for (size, aa, bb, ab, flips), p in zip(np.asarray(total), power):
            row = {
                "change": np.sqrt(size / aa),
                "cosine": ab / np.sqrt(aa * bb),
                "sign_flips": flips / (m * n),
            }
            if dims in (2, 3) and size:
                # how many directions the change has. Fine-tuning gives few, rounding gives almost
                # as many as pure noise of the same shape, which has noise_rank
                row["stable_rank"] = size / p[-1]
                row["noise_rank"] = m * n / (np.sqrt(m) + np.sqrt(n)) ** 2
                row["top10"] = p.sum() / size  # part of the change in its 10 main directions
            out.append(row)
    return out


def compare(base, new, equal):
    a, b = base[1], new[1]
    layer = re.match(r"blk\.(\d+)\.", a.name)
    row = {
        "tensor": a.name,
        "layer": int(layer[1]) if layer else None,
        "expert": None,
        "base_type": a.tensor_type.name,
        "new_type": b.tensor_type.name,
        "weights": int(a.n_elements),
        "same": equal,
    }
    if equal:
        return [row]
    stats = tensor_stats(a, b)
    if a.data.ndim < 3:
        return [row | stats[0]]
    size = row["weights"] // len(stats)
    return [row | {"expert": i, "weights": size} | s for i, s in enumerate(stats)]


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    base, new = map(tensors, sys.argv[1:3])
    only = base.keys() ^ new.keys()
    shapes = [
        n for n in base.keys() & new.keys() if tuple(base[n][1].shape) != tuple(new[n][1].shape)
    ]
    if only or shapes:
        sys.exit(f"the models have different tensors, such as {[*only, *shapes][:3]}")
    rows = []
    try:
        with ThreadPoolExecutor(4) as pool:
            for name, equal in zip(base, pool.map(lambda n: same(base[n], new[n]), base)):
                rows += compare(base[name], new[name], equal)
                if not equal:
                    print(name, f"change {rows[-1]['change']:.3f}", flush=True)
    except jax.errors.JaxRuntimeError as e:
        if "RESOURCE_EXHAUSTED" not in str(e):
            raise
        sys.exit("the GPU has less than 1.5 GB free. JAX_PLATFORMS=cpu runs this on the CPU")
    df = pl.DataFrame(rows, infer_schema_length=None)
    df.write_parquet(sys.argv[3])
    kept = df.filter("same")
    print(
        f"{len(kept)} of {len(base)} tensors are identical, "
        f"{kept['weights'].sum() / df['weights'].sum():.1%} of all weights -> {sys.argv[3]}"
    )


if __name__ == "__main__":
    main()
