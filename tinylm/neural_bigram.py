# Lesson 2.2: the bigram as a neural net.
#
# Chapter 0 built the bigram by counting: after 't', how often came each next character? Chapter 1 built the other
# way to make a model: knobs, an output, a loss, a gradient, a nudge, again and again. This lesson is where the two
# meet. The bigram's table becomes 75 × 75 = 5,625 knobs that start random, and gradient descent turns them until
# the model predicts as well as the counts did. Counting is the formula; gradient descent is the loop that finds the
# same answer, the way lesson 1.4's loop found y = 2x + 1 without being told.
#
# The chain, for one pair (previous character, next character):
#
#   previous char ──one-hot──> picks one row of W ──softmax──> 75 probabilities ──> loss = -log p[next]
#        't'                    75 scores ("logits")             add up to 1          (lesson 0.4's surprise)
#
# and backwards: the gradient of that loss with respect to the row's 75 scores is simply p − truth, where truth is
# 1 at the next character and 0 everywhere else. Every other row gets 0: they weren't used.
import numpy as np

from tinylm.bigram import count_bigrams, encode_corpus


def softmax(W):
    # Turns each row of scores into probabilities: e^score, divided by the row's sum of e^score. e^x is always above
    # 0, so every probability is above 0, and dividing by the sum makes each row add up to 1.
    # Subtracting the row's largest score first changes nothing (it divides the top and the bottom by the same
    # e^max), but it keeps e^x from overflowing: e^1000 is too big for a computer, e^0 is 1.
    E = np.exp(W - W.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)


def loss_and_grad_pairs(W, xs, ys):
    # The definition: the loss of knobs W on a list of pairs (xs[k] came before ys[k]), and its gradient, one
    # number per knob. This is how a network learns: from examples, each on its own.
    #
    # For each pair: the one-hot of xs[k] times W picks row xs[k] (W[xs] does that picking directly, without
    # building the one-hot); softmax gives the 75 probabilities; the loss is lesson 0.4's surprise -log p[ys[k]],
    # averaged over the pairs. This loss is called cross-entropy.
    # The gradient of one pair's loss with respect to its row's 75 scores is p − truth (truth: 1 at ys[k], 0
    # elsewhere). It lands in row xs[k] of W's gradient; the other rows weren't used and get nothing from it.
    # np.add.at adds each pair's 75 numbers into its row, also when many pairs share a row.
    P = softmax(W[xs])
    n = len(xs)
    loss = -np.log(P[np.arange(n), ys]).mean()
    G = P
    G[np.arange(n), ys] -= 1  # p − truth, for every pair at once
    grad = np.zeros_like(W)
    np.add.at(grad, xs, G / n)
    return loss, grad


def loss_and_grad(W, N):
    # The same loss and gradient over a whole text, from its pair counts N: the bigram's shortcut.
    #
    # A pair (prev, next) that occurs N[prev, next] times costs the same surprise each time, so the sum over all
    # pairs is a sum over the table, each cell weighed by its count: lesson 0.4's loss(), exactly.
    #
    # The gradient, the same way: every pair with the same prev has the same row of probabilities p[prev], so row
    # prev collects (how many pairs start with prev) × p[prev] − (how many of them went to each next), which is
    # rowcount × p − N[prev]. Divided by the number of pairs, because the loss is an average.
    # It's the sum over every pair, one by one, only grouped: the same answer to rounding, with one table of 5,625
    # numbers to work out instead of 75 numbers for each of 217 million pairs (16 billion). That's why this lesson
    # can use the whole text every step. It works because the bigram's input is one of 75 symbols, so pairs repeat
    # millions of times; a model that looks further back sees far fewer repeats and can't group cheaply.
    P = softmax(W)
    total = N.sum()
    with np.errstate(divide="ignore"):
        logP = np.log(P)
    loss = -(N[N > 0] * logP[N > 0]).sum() / total
    grad = (N.sum(axis=1, keepdims=True) * P - N) / total
    return loss, grad


def random_knobs(V, seed=0):
    # Fresh knobs: random numbers around 0, the way lesson 1.5's network started. These come from a bell curve
    # (a "normal distribution"): most land near 0, about two in three between -1 and 1, and few beyond ±2.
    # (Lesson 1.5 spread them evenly between -1 and 1 instead; either way they're small and random.) The model knows
    # nothing yet: each row's softmax is some random spread.
    return np.random.default_rng(seed).normal(0.0, 1.0, (V, V))


def train(N, lr, steps, W=None, seed=0):
    # Gradient descent on all 5,625 knobs at once (lesson 1.4's loop). Yields (step, loss, W) before each nudge,
    # and once more after the last. W=None starts from fresh random knobs; pass knobs you saved to carry on.
    W = random_knobs(len(N), seed) if W is None else W.copy()
    for step in range(steps + 1):
        loss, grad = loss_and_grad(W, N)
        yield step, loss, W
        if step < steps:
            W = W - lr * grad  # a new array each step, so a W the caller kept is never changed under it


def sample_batch(stream, batch, rng):
    # A minibatch (lesson 2.3): 'batch' pairs picked at random positions of the encoded text. Position k gives the
    # pair (stream[k], stream[k + 1]). Each pick is independent, like drawing with replacement: the same spot in the
    # text can be picked twice in one batch. That's harmless: it's still a fair sample.
    k = rng.integers(0, len(stream) - 1, batch)
    return stream[k].astype(np.int64), stream[k + 1].astype(np.int64)


def train_batches(stream, V, lr, steps, batch, W=None, seed=0):
    # Lesson 1.4's loop again, but each step learns from a fresh random batch of pairs instead of the whole text:
    # the batch's gradient is a noisy estimate of the full one, and it costs batch/217 million of the work.
    # Yields (step, the batch's loss, W) before each nudge, and once more after the last. The batch loss is noisy
    # too: to see how the model really does, measure it on the whole text (loss_and_grad with the counts).
    # V is the vocabulary's size: the text alone can't tell, since some symbols may never occur in it.
    W = random_knobs(V, seed) if W is None else W.copy()
    rng = np.random.default_rng(seed)
    for step in range(steps + 1):
        loss, grad = loss_and_grad_pairs(W, *sample_batch(stream, batch, rng))
        yield step, loss, W
        if step < steps:
            W = W - lr * grad


def pair_counts(articles, stoi, V):
    # The pairs of any text, counted: a list of strings in (articles, files, lines of a log), a V × V table out.
    # Training only ever sees this table, so the same code learns from whatever text it is given.
    return count_bigrams(encode_corpus(articles, stoi), V)


def check_by_nudging(W, N, cells, eps=1e-5):
    # Lesson 1.1: nudge one knob up and down a little and see how the loss moves. That slope must equal the
    # gradient the formula gives. Returns (cell, formula, nudged) for each cell.
    _, grad = loss_and_grad(W, N)
    rows = []
    for i, j in cells:
        up, down = W.copy(), W.copy()
        up[i, j] += eps
        down[i, j] -= eps
        nudged = (loss_and_grad(up, N)[0] - loss_and_grad(down, N)[0]) / (2 * eps)
        rows.append(((i, j), grad[i, j], nudged))
    return rows


def check_grouped(W, stream):
    # Both routes on the pairs of 'stream': each pair on its own, and grouped by counts. Returns
    # (loss, gradient) of each; they must be the same.
    stream = stream.astype(np.int64)
    return loss_and_grad_pairs(W, stream[:-1], stream[1:]), loss_and_grad(W, count_bigrams(stream, len(W)))


if __name__ == "__main__":
    # The chain by hand, on a 3-letter alphabet: a, b, c. W is 3 × 3: row 'a' holds the scores for what follows 'a'.
    W = np.array([[1.0, 2.0, 0.5],    # after a
                  [0.0, 0.0, 0.0],    # after b
                  [0.3, -1.0, 2.0]])  # after c
    prev, nxt = 0, 1  # the pair "ab": after 'a' came 'b'
    onehot = np.array([1.0, 0.0, 0.0])
    scores = onehot @ W
    p = softmax(scores[None, :])[0]
    truth = np.array([0.0, 1.0, 0.0])
    print("The pair 'ab' on a 3-letter alphabet:")
    print(f"  one-hot of 'a'      {onehot}")
    print(f"  × W picks row 'a'   {scores}   (scores)")
    print(f"  softmax             {np.round(p, 3)}   (probabilities, sum {p.sum():.0f})")
    print(f"  loss = -log p['b']  {-np.log(p[1]):.3f}")
    print(f"  gradient p − truth  {np.round(p - truth, 3)}   (row 'a'; rows 'b' and 'c' get 0)")
    # The same through loss_and_grad, with N holding that one pair.
    N = np.zeros((3, 3))
    N[prev, nxt] = 1
    loss, grad = loss_and_grad(W, N)
    assert np.isclose(loss, -np.log(p[1])) and np.allclose(grad[0], p - truth) and not grad[1:].any()

    # Every gradient, checked by nudging (lesson 1.1), on a random 3-letter text.
    rng = np.random.default_rng(0)
    stream = rng.integers(0, 3, 50)
    N = count_bigrams(stream, 3)
    for cell, formula, nudged in check_by_nudging(W, N, [(i, j) for i in range(3) for j in range(3)]):
        assert np.isclose(formula, nudged, atol=1e-8), (cell, formula, nudged)
    # And the grouped formula against every pair one by one.
    (pair_loss, pair_grad), (group_loss, group_grad) = check_grouped(W, stream)
    assert np.isclose(pair_loss, group_loss) and np.allclose(pair_grad, group_grad)
    # Batches (lesson 2.3). Each sampled pair is a real pair: on a text that counts 0, 1, 2, ..., 99, whatever comes
    # next is always one more.
    xs, ys = sample_batch(np.arange(100, dtype=np.uint8), 1_000, np.random.default_rng(0))
    assert (ys == xs + 1).all() and xs.dtype == np.int64 and xs.min() == 0 and xs.max() == 98
    # And the batches the loop draws: 2,000 of them, 10 pairs each, averaged, come close to the full gradient.
    rng = np.random.default_rng(1)
    mean = np.mean([loss_and_grad_pairs(W, *sample_batch(stream, 10, rng))[1] for _ in range(2_000)], axis=0)
    full = loss_and_grad(W, N)[1]
    assert np.abs(mean - full).max() < 0.1 * np.abs(full).max()
    print("\nThe formula matches nudging on all 9 knobs, and the grouped gradient matches pair-by-pair.")
    print("Batches hold real pairs, and many small random batches average out to the full gradient.")
