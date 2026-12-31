"""Import jax from here. The same code then runs on the GPU, or on the CPU if there is none."""

import os

# by default jax takes 75% of the GPU memory at once, which leaves no room for a running model
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax  # noqa: F401
