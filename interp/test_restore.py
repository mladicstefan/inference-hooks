"""uv run interp/test_restore.py model.gguf [capture options]

Goes back to tokens of a finished run and checks that every saved number comes out the same.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

from read import load

capture = Path(__file__).parents[1] / "build/capture"
model, *options = sys.argv[1:]
PROMPT, NEW = 150, 40

with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    (tmp / "ids.txt").write_text(" ".join(str(100 + i * i % 977) for i in range(PROMPT)))

    def run(ids, name, *args):
        command = [capture, model, ids, tmp / f"{name}.cap", "all", *options, *map(str, args)]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        return load(tmp / f"{name}.cap")

    sampling = ["-temp", 1, "-seed", 7]
    old = run(tmp / "ids.txt", "old", "-ub", 32, "-every", 32, "-n", NEW, *sampling)
    assert len(old) == PROMPT + NEW, "the model stopped early, change the prompt"
    for at in (20, 64, 100, 149, 150, 151, 171, len(old)):
        new = run(tmp / "old.state", f"replay-{at}", "-at", at)
        assert new.equals(old[at:]), f"replaying from token {at} gives other numbers"
    # a new batch ends at the token, so only the generated part can be the same bit for bit
    for at in (150, 151, 171):
        n = len(old) - at
        new = run(tmp / "old.state", f"new-{at}", "-at", at, "-n", n, *sampling)
        assert new.equals(old[at:]), f"generating again from token {at} gives other numbers"
print("ok")
