from settled import settled, stuck

trials = [
    {"token": 10 * i, "answer": a, "confidence": c}
    for i, (a, c) in enumerate(
        [
            ("", 1),
            ("", 1),
            ("", 1),
            ("7", 0.5),
            ("7", 0.5),
            ("7", 0.5),
            ("9", 1),
            ("7", 1),
            ("7", 0.95),
            ("7", 0.9),
            ("7", 1),
        ]
    )
]
assert settled(trials, 3, 0)["token"] == 50
assert settled(trials, 3, 0.9)["token"] == 90, "guesses the model is not sure of do not count"
assert settled(trials, 5, 0.9) is None, "empty and unsure trials do not count"
unsure = [
    {"token": 10 * i, "answer": "7", "confidence": 0.95 if i == 3 else 0.5} for i in range(1, 9)
]
assert stuck(unsure, 0.9, 20)["token"] == 20
assert stuck(unsure, 0.9, 40)["token"] == 70, "a sure answer starts the count again"
assert stuck(unsure, 0.9, 60) is None
print("ok")
