from penalty import WORDS, label
from settled import warning

assert len(WORDS) == len(set(WORDS)) == 50
assert label("so \\boxed{7}, no, \\boxed{042}", 42) == "right", "the last box counts, and 042 is 42"
assert label("\\boxed{42}", "43") == "wrong"
assert label("\\boxed{\\dfrac{562}{3}}", 204) == "wrong", "braces inside the box"
assert label("\\boxed{\\frac{\\sqrt{2}}{3}}", "\\frac{\\sqrt{2}}{3}") == "right"
assert label("cut off before a box", 42) == "unfinished"
assert label("", 42) == "unfinished"
sure = [{"token": 10 * i, "answer": "7", "confidence": 1} for i in range(1, 9)]
assert warning(sure) == (30, "the same answer 3 times in a row")
assert warning(sure[:2]) is None
print("ok")
