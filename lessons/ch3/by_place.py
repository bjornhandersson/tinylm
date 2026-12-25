# Lesson 3.1: attention's core, a weighted average of the past.
#
# What to expect: this model is worse than lesson 2.6's MLP, and that's on purpose. It shows the one operation every
# transformer is built around, in its plainest form.
#
# Lesson 2.6's MLP read the last 8 characters by joining their 8 embeddings into one list of 80 numbers. A
# transformer does something else: it blends them. Each earlier character gets a weight, and the model takes the
# weighted average of their vectors: one vector of 10 numbers, however many characters it looks back over. The
# weights come from scores, through the softmax of lesson 2.2: a high score, a big weight. So every weight is above
# 0, and they add up to 1.
#
#   the last 8 characters      't'   'h'   'e'   ' '   'k'   'i'   'n'   'g'
#     └─ embeddings (2.5)      8 vectors of 10 numbers each
#        └─ 8 scores, one per place back ─softmax─> 8 weights, adding up to 1
#           └─ the weighted average of the 8 vectors: 10 numbers
#              └─ lesson 2.6's layer of 200 tanh neurons → 75 scores → softmax and the loss
#
# In control terms it's a FIR filter over the last 8 inputs, or a weighted moving average: each output is a sum of
# taps times past inputs. The softmax makes every tap positive and the taps add up to 1: unity gain at DC, so a
# steady input comes out unchanged. Here the 8 scores are knobs, learned like any other: the model learns its own
# filter taps.
#
# And that's why this isn't real attention yet. The taps are fixed by place: "1 back" gets the same weight in every
# context, whatever the characters are. A real attention layer works out its weights from the characters
# themselves, fresh for every context. That's lesson 3.2.
#
# Knobs: C 75 × 10 = 750, the 8 scores, W1 10 × 200 + b1 200 = 2,200, W2 200 × 75 + b2 75 = 15,075: 18,033 in all.
# It runs in about 2 minutes on a Mac: two trainings, one after the other.
import time
from itertools import pairwise
from pathlib import Path

import numpy as np

from tinylm.bigram import encode_corpus
from tinylm.mlp import PERIOD, contexts, save
from tinylm.neural_bigram import softmax
from tinylm.split import load_split
from tinylm.vocab import decode, load_vocab
from tools.complete import complete

SAVED = Path(__file__).parent.parent.parent / "data" / "attention-by-place.npz"
STEPS, LR = 50_000, 0.3  # lesson 2.6's steps and learning rate, so the two compare
BIGRAM_UNSEEN = 2.526  # lesson 2.4: the bigram on the unseen articles
EMBEDDING_UNSEEN = 2.726  # lesson 2.5: the bigram squeezed through 2 numbers per character
MLP_UNSEEN = 1.878  # lesson 2.6: the MLP over the same 8 characters, their embeddings joined instead of averaged


def weights(s):
    # The 8 scores → 8 weights: lesson 2.2's softmax. It works on rows, so the scores go in as one row.
    return softmax(s[None])[0]


def init(V, context=8, d=10, hidden=200, seed=0):
    # As lesson 2.6's init, with one difference: the hidden layer reads 10 numbers (the average), not 80 (the joined
    # list). The scores start at 0: all 8 weights equal, 1/8 each, a plain average. Training moves them from there.
    rng = np.random.default_rng(seed)
    return {
        "C": rng.normal(0, 1, (V, d)),
        "s": np.zeros(context),
        "W1": rng.normal(0, 1, (d, hidden)) / np.sqrt(d),
        "b1": np.zeros(hidden),
        "W2": rng.normal(0, 1, (hidden, V)) / np.sqrt(hidden),
        "b2": np.zeros(V),
    }


def forward(p, X):
    # X: one row of 8 context symbols per example, the oldest first. Returns what the backward pass needs, and the
    # 75 scores per row.
    E = p["C"][X]  # every context symbol looked up: examples × 8 places × 10 numbers
    w = weights(p["s"])  # 8 weights: w[0] for the oldest place, w[7] for the character just before
    avg = np.einsum("j,njd->nd", w, E)  # each example's weighted average: w[0] E[0] + w[1] E[1] + ... + w[7] E[7]
    h = np.tanh(avg @ p["W1"] + p["b1"])  # lesson 2.6's hidden layer, now reading 10 numbers
    return E, w, avg, h, h @ p["W2"] + p["b2"]


def loss_and_grads(p, X, Y):
    # The average loss, and every knob's gradient: lesson 2.6's backward pass, with two new steps, through the
    # average and through the softmax of the scores.
    E, w, avg, h, z = forward(p, X)
    n = len(X)
    P = softmax(z)
    loss = -np.log(P[np.arange(n), Y]).mean()
    g = P
    g[np.arange(n), Y] -= 1  # lesson 2.2: the slope of the loss for each score is p − truth
    g /= n
    grads = {"W2": h.T @ g, "b2": g.sum(axis=0)}
    dpre = (g @ p["W2"].T) * (1 - h * h)  # back through the layer and tanh, to the sums before tanh (lesson 2.6)
    grads["W1"], grads["b1"] = avg.T @ dpre, dpre.sum(axis=0)
    davg = dpre @ p["W1"].T  # the slope of the loss for each of the 10 averaged numbers
    # Through the average avg = Σ w[j] E[j]. Nudge E[j] and avg moves by w[j] times as much: its slope is w[j] times
    # avg's. Nudge w[j] and avg moves by E[j]: its slope is the dot product of avg's slope with E[j], over every
    # example.
    dE = w[None, :, None] * davg[:, None, :]
    dw = np.einsum("nd,njd->j", davg, E)
    # Through the softmax. Raise one score and its weight grows, but the 8 weights still add up to 1, so the others
    # all shrink a little to make room. Worked out (lesson 1.3's chain rule on e^s / Σ e^s), score k's slope is
    #   w[k] × (dw[k] − Σ_j w[j] dw[j])
    # its weight, times how much more raising that place's weight raises the loss than the weighted average place
    # does. Gradient descent steps against the slope: a place that lowers the loss more than the average place
    # gains weight; one that lowers it less loses weight.
    grads["s"] = w * (dw - w @ dw)
    # Back into the table: np.add.at adds every share into its row, as in lesson 2.6.
    grads["C"] = np.zeros_like(p["C"])
    np.add.at(grads["C"], X, dE)
    return loss, grads


def train(stream, V, steps=STEPS, context=8, lr=LR, learn_scores=True, seed=0):
    # Lesson 2.6's loop. learn_scores=False keeps the 8 scores at 0, so the weights stay a plain average: 1/8 each.
    # Yields (step, loss on that batch, knobs) before each step's nudge.
    p = init(V, context, seed=seed)
    rng = np.random.default_rng(seed)
    for step in range(steps + 1):
        k = rng.integers(context, len(stream), 500)
        loss, grads = loss_and_grads(p, contexts(stream, k, context), stream[k].astype(np.int64))
        yield step, loss, p
        if not learn_scores:
            grads["s"] = np.zeros_like(p["s"])
        if step < steps:
            p = {name: value - lr * grads[name] for name, value in p.items()}


def loss_on(p, stream, chunk=200_000):
    # The average loss over every position of a stream, a chunk at a time, as lesson 2.6's loss_on.
    context = len(p["s"])
    positions = np.arange(context, len(stream))
    total = 0.0
    for a in range(0, len(positions), chunk):
        k = positions[a : a + chunk]
        z = forward(p, contexts(stream, k, context))[-1]
        z = z - z.max(axis=1, keepdims=True)
        total -= (z[np.arange(len(k)), stream[k]] - np.log(np.exp(z).sum(axis=1))).sum()
    return total / len(positions)


def next_probs(p, ids, pad=PERIOD):
    # The probabilities of the next symbol after 'ids', padded on the left with '.' as in lesson 2.6.
    context = len(p["s"])
    ids = [pad] * max(0, context - len(ids)) + list(ids[-context:])
    return softmax(forward(p, np.array([ids]))[-1])[0]


def check_gradients():
    # The backward pass by hand against nudging (lesson 1.1), on a tiny model: 5 symbols, 3 back, 2 numbers each, 4
    # hidden neurons. The scores are random, not 0: with all weights equal, a mistake in the softmax's slope could
    # hide. One context repeats a symbol ("2, 2"), to catch a C gradient that loses a share.
    p = init(5, context=3, d=2, hidden=4, seed=1)
    p["s"] = np.random.default_rng(2).normal(0, 1, 3)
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


def show(text):
    return text.replace("\n", "↵")


if __name__ == "__main__":
    # 1. The operation itself, on numbers small enough to follow by hand.
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]])
    scores = np.array([1.0, 0.0, 2.0])
    w = weights(scores)
    print("1. Three vectors, (1, 0), (0, 1) and (2, 2), with scores 1, 0 and 2.")
    e = np.exp(scores)
    print(f"   Softmax: e^1, e^0, e^2 = {e[0]:.2f}, {e[1]:.2f}, {e[2]:.2f}, divided by their sum {e.sum():.2f}:")
    print(f"   weights {w[0]:.3f}, {w[1]:.3f}, {w[2]:.3f}, adding up to {w.sum():.0f}. The highest score gets the"
          " biggest weight.")
    print(f"   The weighted average: {w[0]:.3f} × (1, 0) + {w[1]:.3f} × (0, 1) + {w[2]:.3f} × (2, 2) = "
          f"({(w @ vectors)[0]:.3f}, {(w @ vectors)[1]:.3f}): pulled most of the way to (2, 2).")
    flat, peaked = weights(np.zeros(3)) @ vectors, weights(np.array([0.0, 0.0, 50.0])) @ vectors
    print(f"   Equal scores give a plain average, ({flat[0]:.0f}, {flat[1]:.0f}); one score far above the rest")
    print(f"   gives that vector alone, ({peaked[0]:.0f}, {peaked[1]:.0f}).")
    assert np.allclose(weights(np.zeros(3)) @ vectors, vectors.mean(axis=0))
    assert np.allclose(weights(np.array([0.0, 0.0, 50.0])) @ vectors, vectors[2])
    check_gradients()
    print("   The backward pass by hand, through the average and the softmax, matches nudging on a tiny model.\n")

    itos, stoi = load_vocab()
    V = len(itos)
    train_articles, val_articles = load_split()
    stream, val_stream = encode_corpus(train_articles, stoi), encode_corpus(val_articles, stoi)

    # 2. A plain average: the 8 weights stay at 1/8 each.
    start = time.perf_counter()
    print(f"2. The last 8 characters averaged, every weight 1/8. {STEPS:,} steps of 500, learning rate {LR}:")
    for _, _, plain in train(stream, V, learn_scores=False):
        pass
    plain_loss = loss_on(plain, val_stream)
    print(f"   loss on the unseen articles: {plain_loss:.3f} (lower is better; the bigram's is {BIGRAM_UNSEEN}).")
    print("   An average forgets the order: 'the k' and 'k eht' give the same 10 numbers. The character just before,")
    print("   the one that says most about the next, counts no more than the one 8 back.")
    print(f"   ({time.perf_counter() - start:.0f} s so far)\n")

    # 3. The same model, its 8 scores learned with every other knob.
    print("3. The same model, with the 8 scores learned too:")
    for _, _, p in train(stream, V):
        pass
    learned_loss = loss_on(p, val_stream)
    save(p, SAVED)
    w = weights(p["s"])
    print(f"   loss on the unseen articles: {learned_loss:.3f}. The learned weights, oldest place first:")
    for j, wj in enumerate(w):
        print(f"   {len(w) - j} back: {wj:.3f}  {'█' * round(wj * 60)}")
    ratios = w[1:] / w[:-1]
    print(f"   It learned to look mostly at the last character or two: {w[-1]:.0%} of the weight on the one just")
    print(f"   before, {w[-2]:.0%} on the one before that. Over the nearest 4 places, each place back gets about"
          f" {ratios[-3:].mean():.1f}")
    print("   times less than the next: in control terms, nearly the taps of a first-order low-pass filter")
    print("   (exponential smoothing). From 6 back on, the weights are all but 0, in no order.")
    print("   Nobody told it that recent characters matter more: the gradient of each score (the comment in")
    print("   loss_and_grads) moved weight to the places that helped.")
    print(f"   Saved to {SAVED.relative_to(SAVED.parent.parent)}: uv run tools/watch_by_place.py")
    assert learned_loss < plain_loss - 0.5 and learned_loss < BIGRAM_UNSEEN and w[-1] + w[-2] > 0.5
    # The nearer the place, the bigger its weight, over the 5 nearest; the 3 oldest are all near 0, in any order.
    assert all(a < b for a, b in pairwise(w[3:])) and w[:3].max() < 0.005
    print(f"   ({time.perf_counter() - start:.0f} s so far)\n")

    # 4. Where it stands, and what it writes.
    rng = np.random.default_rng(0)
    seen, more = complete("The history of", stoi, lambda ids: next_probs(p, ids), rng, 100, 1.0)
    end = " ¶ (the model ended the article)" if len(more) < 100 else ""
    print("4. On the unseen articles (lower is better):")
    for name, value in [("2.4 bigram, one character back", BIGRAM_UNSEEN),
                        ("2.5 bigram, 2-number embeddings", EMBEDDING_UNSEEN),
                        ("3.1 plain average of 8", plain_loss), ("3.1 learned weights over 8", learned_loss),
                        ("2.6 MLP, 8 joined", MLP_UNSEEN)]:
        print(f"   {name:<32} {value:.3f}")
    print(f"   Its sample, after \"The history of\" (seed 0): {show(decode(seen + more, itos))}{end}")
    print("   It beats the bigram: a blend of the last few characters says more than the last one alone. It loses to")
    print("   lesson 2.6's MLP, which reads the same 8 characters. The MLP gives each place its own 10 × 200 block of")
    print("   W1, so it can treat 'e' one back differently from 'e' three back. Here every place goes through the one")
    print("   10 × 200 block, scaled by its weight: an 'e' one back and an 'e' three back differ only in size, and")
    print("   the layer sees just their 10-number blend, where the MLP saw all 80. And the weights are the same for")
    print("   every context: after 'the k' or after '1987,', the character 3 back always gets the same weight. A")
    print("   filter with fixed taps, not yet attention. Lesson 3.2 lets the characters themselves decide the weights.")
    assert MLP_UNSEEN < learned_loss
