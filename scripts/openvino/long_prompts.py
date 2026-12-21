# SPDX-License-Identifier: Apache-2.0
"""Exact-length, deterministic retrieval inputs for the optional 1.5 test."""

import random


def make_prompt(tokenizer, target, seed):
    rng = random.Random(seed)
    secret = str(rng.randrange(100000, 1000000))
    start = f"Archive {seed}. The unique access code for the lunar depot is {secret}. Remember this exact code.\n"
    question = "\n\nWhat is the exact six-digit access code for the lunar depot from the beginning of the archive? Reply with only the code."
    places = [
        "central office",
        "orange warehouse",
        "north station",
        "west terminal",
        "new branch",
        "store",
        "port",
        "train yard",
    ]
    objects = [
        "maps",
        "green chairs",
        "photographs",
        "lanterns",
        "blue folders",
        "books",
        "desks",
        "flags",
    ]
    lines = [
        f"Entry {i}. The {rng.choice(places)} received {rng.randrange(1, 100)} {rng.choice(objects)} on day {rng.randrange(1, 31)} of the current inventory period.\n"
        for i in range(target // 16 + 5)
    ]

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    body = encode("".join(lines))
    n = target - len(encode(start + question))
    for _ in range(10):
        message = (
            start + tokenizer.decode(body[:n], skip_special_tokens=False) + question
        )
        diff = target - len(encode(message))
        if diff == 0:
            return message, secret
        n += diff
    # A final line break can merge with the question. Use a fixed-word tail
    # instead of oscillating between the two token lengths.
    prefix = start + tokenizer.decode(body[: n - 24], skip_special_tokens=False) + "\n"
    padding = target - len(encode(prefix + question))
    for adjust in range(-4, 5):
        message = prefix + " ok" * (padding + adjust) + question
        if len(encode(message)) == target:
            return message, secret
    raise ValueError("Cannot match requested prompt token length")


def make_scattered_prompt(tokenizer, target, seed):
    """Put three different records at 10%, 50% and 90% of one input."""
    rng = random.Random(seed)
    codes = rng.sample(range(100000, 1000000), 3)
    places = ("Lunar", "Martian", "Orbital")
    # Ask in a different order than the records occur in the document.
    expected = " ".join(str(codes[i]) for i in (1, 2, 0))
    question = (
        "\nList the six-digit shipment codes of Martian, Orbital, then Lunar depot, "
        "in that order. Reply with just three codes separated by spaces."
    )

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    text = f"Shipping archive {seed}.\n"
    entry = 0
    for i, bound in enumerate([0.1, 0.5, 0.9, 1]):
        left = (
            int(target * bound)
            - len(encode(text))
            - (len(encode(question)) + 8 if i == 3 else 0)
        )
        if left <= 0:
            raise ValueError("Prompt is too short for three shipment records")
        rows = []
        for j in range(left // 12 + 5):
            word = rng.choice(
                ("tools", "charts", "chairs", "flags", "pencils", "folders")
            )
            rows.append(
                f"Entry {entry}. Station {rng.randrange(1, 500)} received {rng.randrange(1, 100)} {word} on day {rng.randrange(1, 31)}.\n"
            )
            entry += 1
        filler = tokenizer.decode(
            encode("".join(rows))[:left], skip_special_tokens=False
        )
        text += filler.rpartition("\n")[0] + "\n"
        if i < 3:
            text += f"The shipment code for {places[i]} depot is {codes[i]}.\n"
    pad = target - len(encode(text + question))
    for n in range(max(0, pad - 4), pad + 5):
        message = text + " ok" * n + question
        if len(encode(message)) == target:
            return message, expected
    raise ValueError("Cannot match scattered retrieval length")
