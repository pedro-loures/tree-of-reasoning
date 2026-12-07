"""Minimal synthetic backend; replace inference with your own model or service.

Run from the checkout root:
python -m tree_of_reasoning build --backend examples.custom_backend:create_backend --prompt Example
"""

import math


class CustomBackend:
    eos_token_ids = {0}

    def encode(self, text):
        return [ord(char) + 100 for char in text]

    def prepare_prompt(self, text):
        return self.encode(text)

    def decode(self, token_ids):
        vocabulary = {0: "<eos>", 1: " yes", 2: " no"}
        return "".join(vocabulary[t] if t in vocabulary else chr(t - 100) for t in token_ids)

    def next_token_logprobs(self, prefixes, *, top_k=None):
        rows = []
        for prefix in prefixes:
            probabilities = {0: 1.0} if prefix[-1] in {1, 2} else {1: .75, 2: .25}
            ranked = sorted(probabilities, key=lambda t: (-probabilities[t], t))[:top_k]
            rows.append({t: math.log(probabilities[t]) for t in ranked})
        return rows


def create_backend():
    return CustomBackend()
