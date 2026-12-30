import random

from loops import TASKS, find_loop, make_prompt

rng = random.Random(0)
words = [f"w{i} " for i in range(5000)]
prose = "".join(rng.choices(words, k=5000))
hanoi = []


def move(n, a, b, c):
    if n:
        move(n - 1, a, c, b)
        hanoi.append(f"Move disk {n} from {a} to {c}.\n")
        move(n - 1, b, a, c)


move(12, "A", "B", "C")
block = "Wait, let me check the remainder again. " + prose[:160]

assert find_loop("") is None
assert find_loop(prose) is None
assert find_loop("".join(hanoi)) is None, "a correct Hanoi answer is not a loop"
assert find_loop(prose + "0" * 400) is None, "fewer than 500 characters"
assert find_loop(prose + block * 3) is None, "three times is not a loop"
assert find_loop(prose + "142857" * 100) == (len(prose), 6)
start, period = find_loop(prose + block * 4 + "Done.")
assert period == len(block) and len(prose) - 2 <= start <= len(prose)
for start in range(1000, 1200, 7):
    found = find_loop(prose[:start] + block * 4)
    assert found and found[1] == len(block), "exactly four times, starting anywhere"
long = prose[1000:4000]
assert find_loop(prose + long * 4)[1] == len(long), "a block of 3,000 characters"
for task in TASKS:
    prompts = {make_prompt(task, i) for i in range(10)}
    assert len(prompts) == 10 and "{" not in "".join(prompts), task
print("ok")
