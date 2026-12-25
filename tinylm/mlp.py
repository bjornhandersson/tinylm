# Lesson 2.6: an MLP that reads the last few characters (Bengio and others, 2003).
#
# Every model so far guessed the next character from the one before it, and no table or knob could get past that:
# the bigram's 2.526 on unseen text is all one character can tell (lesson 2.5's part 3). This model reads the last
# 8 characters. It's built entirely from pieces of earlier lessons:
#
#   the last 8 characters                    't', 'h', 'e', ' ', 'k', 'i', 'n', 'g'
#     └─ each looked up in the embedding     8 rows of C, 10 numbers each                    (lesson 2.5)
#        table, then joined into one list     80 numbers
#          └─ a layer of 200 neurons          each: a weighted sum of the 80, plus a bias,    (lesson 1.5)
#             (the hidden layer)              squashed by tanh
#               └─ 75 scores, one per         each: a weighted sum of the 200, plus a bias
#                  next character
#                    └─ softmax, and the loss = -log p[the real next character]               (lesson 2.2)
#
# and trained the way lesson 2.3 trained the bigram: a random batch of 500 places in the text at each step, each
# with its 8 characters before and the character that came next, and gradient descent on all the knobs at once.
# It's lesson 1.6's XOR network scaled up: 2 inputs became 80, 4 hidden neurons became 200, 1 output became 75.
#
# Knobs: C 75 × 10 = 750, W1 80 × 200 + b1 200 = 16,200, W2 200 × 75 + b2 75 = 15,075: 32,025 in all.
#
# data/mlp.npz holds the model lesson 2.6 trains, and tools/complete.py --model mlp uses it. A later lesson that
# trains another model saves it under its own name.
from pathlib import Path

import numpy as np

from tinylm.neural_bigram import softmax
from tinylm.vocab import load_vocab

SAVED = Path(__file__).parent.parent / "data" / "mlp.npz"
SAVED_BIG = SAVED.with_name("mlp-big.npz")  # lesson 2.7's bigger model, trained with the gain lowered at the end
PERIOD = load_vocab()[1]["."]  # what a short prompt is padded with, below


def init(V, context=8, d=10, hidden=200, seed=0):
    # Random knobs to start. Each layer's weights are divided by √(number of inputs): a neuron adds up that many
    # products, and the division keeps the sum about as big as one of them, whatever the count (lesson 2.5 did the
    # same for U). Without it, 80 inputs with weights like lesson 1.5's would give sums around ±5, and tanh would be
    # flat there: every neuron stuck at -1 or 1, with no slope for the gradient to follow.
    rng = np.random.default_rng(seed)
    return {
        "C": rng.normal(0, 1, (V, d)),
        "W1": rng.normal(0, 1, (context * d, hidden)) / np.sqrt(context * d),
        "b1": np.zeros(hidden),
        "W2": rng.normal(0, 1, (hidden, V)) / np.sqrt(hidden),
        "b2": np.zeros(V),
    }


def contexts(stream, positions, context):
    # For each position k in the stream: the 'context' symbols just before it (stream[k - context] ... stream[k - 1]),
    # one row each. The symbol at k is what comes next. Articles are separated by ¶ in the stream, so a context near
    # the start of an article holds the end of the previous one, then ¶: the model learns that what comes before a ¶
    # says little about what comes after it.
    return np.stack([stream[positions - context + j] for j in range(context)], axis=1).astype(np.int64)


def forward(p, X):
    # X: one row of context symbols per example. Returns what the backward pass needs, and the 75 scores per row.
    e = p["C"][X].reshape(len(X), -1)  # look up every context symbol, and join each row's into one list
    h = np.tanh(e @ p["W1"] + p["b1"])  # the hidden layer
    return e, h, h @ p["W2"] + p["b2"]  # the scores ("logits")


def loss_and_grads(p, X, Y):
    # The average loss over the examples (contexts X, next symbols Y), and the gradient of every knob: lesson 1.3's
    # backward pass, written out by hand for this chain, from the loss back to the embedding table.
    e, h, z = forward(p, X)
    n = len(X)
    P = softmax(z)
    loss = -np.log(P[np.arange(n), Y]).mean()
    g = P
    g[np.arange(n), Y] -= 1  # lesson 2.2: the slope of the loss for each score is p − truth
    g /= n  # the loss is an average over the examples
    grads = {"W2": h.T @ g, "b2": g.sum(axis=0)}  # the layer h @ W2 + b2, as in lesson 2.5's C @ U + b
    dh = g @ p["W2"].T
    da = dh * (1 - h * h)  # through tanh: its slope is 1 − tanh², lesson 1.5's rule
    grads["W1"], grads["b1"] = e.T @ da, da.sum(axis=0)
    de = (da @ p["W1"].T).reshape(X.shape + (-1,))  # back to each looked-up row, split again into 8 rows of 10
    # Each looked-up row came from one row of C, and the same character can sit in many contexts of the batch, or
    # twice in one context ("ee"): np.add.at adds every share into its row (lesson 2.2), where a plain
    # C_grad[X] += de would keep only the last share for a row that came up more than once.
    grads["C"] = np.zeros_like(p["C"])
    np.add.at(grads["C"], X, de)
    return loss, grads


def train(stream, V, steps, context=8, d=10, hidden=200, batch=500, lr=0.3, seed=0):
    # Lesson 2.3's loop: at each step, a random batch of places in the stream, their contexts and next symbols, and
    # one nudge of every knob against its gradient. Yields (step, loss on that batch, knobs) before each step's nudge.
    # lr is the learning rate: a number, the same at every step, or a function of the step (lesson 2.7's schedule).
    p = init(V, context, d, hidden, seed)
    rng = np.random.default_rng(seed)
    for step in range(steps + 1):
        k = rng.integers(context, len(stream), batch)
        loss, grads = loss_and_grads(p, contexts(stream, k, context), stream[k].astype(np.int64))
        yield step, loss, p
        if step < steps:
            rate = lr(step) if callable(lr) else lr
            p = {name: value - rate * grads[name] for name, value in p.items()}


def loss_on(p, stream, positions=None, chunk=200_000):
    # The average loss over the given positions of a stream (all of them, if None), a chunk at a time: the whole
    # validation text at once would need about 14 GB just for the looked-up rows.
    context = p["W1"].shape[0] // p["C"].shape[1]
    if positions is None:
        positions = np.arange(context, len(stream))
    total = 0.0
    for a in range(0, len(positions), chunk):
        k = positions[a : a + chunk]
        z = forward(p, contexts(stream, k, context))[2]
        z = z - z.max(axis=1, keepdims=True)  # as in softmax: subtract the largest score, so e^z can't overflow
        total -= (z[np.arange(len(k)), stream[k]] - np.log(np.exp(z).sum(axis=1))).sum()
    return total / len(positions)


def next_probs(p, ids, pad=PERIOD):
    # The probabilities of the next symbol after the symbols 'ids' (lesson 0.3's prediction). A prompt shorter than
    # the context is padded on the left with '.'. tools/complete.py starts every prompt with ¶, so the model sees
    # ". . . ¶ prompt": the end of a sentence, then a new article. That's what it saw in training, where the
    # characters before a ¶ are the end of the previous article. (Padding with more ¶ would show it something it
    # never saw, ¶ ¶ ¶, and it guesses badly there: worse than knowing nothing, on the first letter.)
    context = p["W1"].shape[0] // p["C"].shape[1]
    ids = [pad] * max(0, context - len(ids)) + list(ids[-context:])
    return softmax(forward(p, np.array([ids]))[2])[0]


def save(p, path=SAVED):
    path.parent.mkdir(exist_ok=True)
    np.savez(path, **p)


def load(path=SAVED):
    with np.load(path) as f:
        return {name: f[name] for name in f.files}


if __name__ == "__main__":
    # The backward pass by hand, checked against nudging (lesson 1.1) on a tiny model: 5 symbols, 3 back, 2 numbers
    # each, 4 hidden neurons. The contexts repeat a symbol ("2, 2"), so the check also catches a C gradient that
    # loses a share when a row comes up twice.
    p = init(5, context=3, d=2, hidden=4, seed=1)
    X, Y = np.array([[2, 2, 0], [1, 2, 4], [3, 0, 2]]), np.array([1, 4, 2])
    _, grads = loss_and_grads(p, X, Y)
    eps = 1e-6
    for name in p:
        for idx in np.ndindex(p[name].shape):
            p[name][idx] += eps
            up = loss_and_grads(p, X, Y)[0]
            p[name][idx] -= 2 * eps
            down = loss_and_grads(p, X, Y)[0]
            p[name][idx] += eps
            assert abs((up - down) / (2 * eps) - grads[name][idx]) < 1e-6, (name, idx)
    # The contexts are the right symbols: for stream 0, 1, 2, ..., the context of position k is k-3, k-2, k-1.
    assert (contexts(np.arange(20), np.array([3, 10]), 3) == [[0, 1, 2], [7, 8, 9]]).all()
    # A short prompt is padded (here with symbol 0: the tiny model has no '.') and still gives 5 probabilities
    # that add up to 1.
    assert abs(next_probs(p, [2], pad=0).sum() - 1) < 1e-9
    # A learning rate that is a function of the step (lesson 2.7) is asked for the step being taken: 0.3 at step 0
    # and 0 at step 1 must end where one step at 0.3 does.
    text, tiny = np.arange(40) % 5, {"context": 3, "d": 2, "hidden": 4, "batch": 4}
    *_, (_, _, once) = train(text, 5, 1, lr=0.3, **tiny)
    *_, (_, _, scheduled) = train(text, 5, 2, lr=lambda step: 0.3 if step == 0 else 0.0, **tiny)
    assert all((once[name] == scheduled[name]).all() for name in once)
    knobs = sum(v.size for v in p.values())
    print(f"Every one of the tiny model's {knobs} knobs: the gradient by hand matches nudging. Contexts, padding"
          " and the learning rate's schedule check out.")
