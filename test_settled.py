from settled import settled

trials = [{"token": 10 * i, "answer": a} for i, a in enumerate(["", "", "", "7", "9", "9", "7", "7", "7", "7"])]
assert settled(trials, 2)["token"] == 50
assert settled(trials, 3)["token"] == 80, "9 9 7 is not a run"
assert settled(trials, 5) is None, "empty trials do not count"
print("ok")
