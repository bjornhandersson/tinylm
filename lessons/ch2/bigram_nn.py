# Lesson 2.2: the bigram as a neural net, trained by gradient descent on the clean text (lesson 2.1).
# The building blocks are in tinylm/neural_bigram.py; this script runs them and prints what to look at.
import time

import numpy as np

from lessons.ch0.loss import loss
from lessons.ch0.sample import babble, probabilities
from tinylm.bigram import encode_corpus
from tinylm.clean import load_clean_articles
from tinylm.neural_bigram import check_grouped, loss_and_grad, pair_counts, random_knobs, softmax, train
from tinylm.value import Value
from tinylm.vocab import decode, load_vocab

LR, STEPS = 50, 10_000
SHOW = [0, 10, 100, 300, 1_000, 3_000, 10_000]


def value_seconds(pairs, ops=300):
    # How long Chapter 1's Value takes for this many pairs, if each pair is a graph of about 'ops' operations,
    # built and then backpropagated. The graph here is a sum of products, the cheapest kind there is, so the real
    # thing (with e^x and log, which Value doesn't even have) would be slower still.
    start = time.perf_counter()
    for _ in range(pairs):
        total = Value(0.0)
        for _ in range(ops // 2):
            x = Value(0.5)
            total = total + x * x
        total.backward()
    return time.perf_counter() - start


if __name__ == "__main__":
    itos, stoi = load_vocab()
    V = len(itos)
    articles = load_clean_articles()
    stream = encode_corpus(articles, stoi)
    N = pair_counts(articles, stoi, V)
    counted = loss(probabilities(N), N)
    print(f"The clean text: {N.sum():,} pairs. The counted bigram's loss on it: {counted:.4f}.")
    print("That is the target: the best a table of 75 × 75 numbers can do on this text.\n")

    # 0. Cross-entropy is lesson 0.4's loss. Set the knobs to the log of the counts: softmax(log N) is N divided by
    # its row sums, exactly the counted probabilities. Then cross-entropy must give lesson 0.4's number.
    with np.errstate(divide="ignore"):
        W_counted = np.log(N)  # log 0 = -infinity: e^-infinity = 0, a pair the counts never saw
    assert np.allclose(softmax(W_counted), probabilities(N))
    assert np.isclose(loss_and_grad(W_counted, N)[0], counted)
    print(f"0. Knobs set to log(counts): softmax gives the counted table, and cross-entropy gives {counted:.4f},"
          " lesson 0.4's loss.\n   So the counted table is one setting of the 5,625 knobs. Can the loop find it?\n")

    # 1. The grouped gradient is the one-by-one gradient. Take the first 10,000 pairs of the text, random knobs, and
    # compute the gradient both ways: each pair on its own (pick its row, softmax, p − truth, add it into its row),
    # and grouped by counts.
    W0 = random_knobs(V, seed=0)
    t0 = time.perf_counter()
    (pair_loss, pair_grad), (group_loss, group_grad) = check_grouped(W0, stream[:10_001])
    t1 = time.perf_counter()
    print("1. Pair by pair, or grouped by counts: loss and gradient on the first 10,000 pairs, from random knobs")
    print(f"   {'':22} {'pair by pair':>14} {'grouped':>14}")
    print(f"   {'loss':<22} {pair_loss:>14.8f} {group_loss:>14.8f}")
    for a, b in [("t", "h"), ("t", "e"), ("t", " "), ("h", "e"), (" ", "t"), ("q", "u")]:
        i, j = stoi[a], stoi[b]
        print(f"   {f'gradient after {a!r}, {b!r}':<22} {pair_grad[i, j]:>14.8f} {group_grad[i, j]:>14.8f}")
    diff = np.abs(pair_grad - group_grad).max()
    print(f"   largest difference over all 5,625 knobs: {diff:.0e}, the same to rounding.")
    assert np.isclose(pair_loss, group_loss) and np.allclose(pair_grad, group_grad)
    print(f"   Pair by pair, NumPy took {t1 - t0:.3f} s for 10,000 pairs: about"
          f" {(t1 - t0) * N.sum() / 10_000 / 60:.0f} minutes for all {N.sum() / 1e6:.0f} million,\n   every step."
          " Grouped, a step takes a fraction of a millisecond.\n")

    # 2. Why not Chapter 1's Value, one per number: a pair is a graph of about 300 operations (75 scores, 75 e^x,
    # their sum, a division, a log), so one step over every pair is about 300 × 217 million operations.
    s = value_seconds(1_000)
    print(f"2. With Value: 1,000 pairs took {s:.2f} s. All {N.sum() / 1e6:.0f} million pairs: about"
          f" {s * N.sum() / 1_000 / 3600:.0f} hours. For one step.")
    print("   NumPy does the same arithmetic on whole tables at once, and the grouping does it once per cell.\n")

    # 3. Training: all 5,625 knobs, from random, by gradient descent on the whole text.
    print(f"3. Training from random knobs, learning rate {LR}, {STEPS:,} steps (each step uses every pair):")
    print(f"   {'step':>6} {'loss':>8} {'above the counted':>18}")
    snapshots = {}
    start = time.perf_counter()
    for step, L, W in train(N, LR, STEPS):
        if step in SHOW:
            snapshots[step] = W
            print(f"   {step:>6,} {L:>8.4f} {L - counted:>18.4f}")
    print(f"   ({time.perf_counter() - start:.1f} s.) The counted loss is {counted:.4f}. The loop creeps down onto it,"
          " and never below:\n   no table of 5,625 numbers does better on this text than the counts.\n")

    # 4. Two rows, learned against counted: after 't' (6% of all pairs) and after 'q' (0.06%).
    counted_P = probabilities(N)
    share = N.sum(axis=1) / N.sum()
    print("4. Two rows of the table: what the model says comes next, at a few steps, against the counts")
    for a in ["t", "q"]:
        i = stoi[a]
        top = np.argsort(-counted_P[i])[:5]
        print(f"   after {a!r} ({share[i]:.2%} of all pairs):")
        print(f"     {'step':>6} " + " ".join(f"{itos[j]!r:>7}" for j in top) + "   distance from counted")
        for step in [0, 100, 1_000, 10_000]:
            p = softmax(snapshots[step])[i]
            dist = np.abs(p - counted_P[i]).sum()
            print(f"     {step:>6,} " + " ".join(f"{p[j]:>7.3f}" for j in top) + f"   {dist:>8.3f}")
        print(f"     {'counted':>6} " + " ".join(f"{counted_P[i, j]:>7.3f}" for j in top))
    # The gradient of a row is scaled by how often that row is used, so rare rows get small nudges.
    print("   Rare rows learn slowly: each row's gradient is scaled by its share of the pairs.")
    print("   Distance from the counted row (0 is there):")
    print(f"     {'row':>9} {'share':>7} {'step 1,000':>11} {'step 10,000':>12}")
    d1 = np.abs(softmax(snapshots[1_000]) - counted_P).sum(axis=1)
    d10 = np.abs(softmax(snapshots[10_000]) - counted_P).sum(axis=1)
    for a in ["e", "t", "h", "y", "v", "x", "q"]:  # from most to least used
        i = stoi[a]
        print(f"     {f'after {a!r}':>9} {share[i]:>7.2%} {d1[i]:>11.3f} {d10[i]:>12.3f}")
    print("   ('q' gets ahead of 'x' early: almost all of its row is one character, 'u', and that one big bar is"
          " the\n   first thing the push finds. 'x' has its probability spread over many characters.)")
    print()

    # 5. What the model writes while it learns.
    print("5. Samples from the learning model (each line starts at an article boundary):")
    for step in [0, 100, 1_000, 10_000]:
        rng = np.random.default_rng(0)
        print(f"   step {step:>6,}: {decode(babble(softmax(snapshots[step]), rng, max_len=80), itos)!r}")
    print(f"   counted:     {decode(babble(counted_P, np.random.default_rng(0), max_len=80), itos)!r}\n")

    # 6. Why the learning rate is 50, when lesson 1.4 used 0.1. The loss is an average over 217 million pairs, so
    # each row's gradient is its share of the pairs: row 'q' gets 0.06% of a push. A big rate makes up for those
    # small shares. Too big, and the common rows ('␣', 'e', 't') overshoot: lesson 1.4's story.
    print("6. The learning rate (lesson 1.4's gain), the same random start:")
    print(f"   {'learning rate':>13} " + " ".join(f"{'step ' + f'{s:,}':>12}" for s in [100, 1_000, 10_000]))
    for lr in [50, 200, 1000]:
        losses = {step: L for step, L, _ in train(N, lr, STEPS) if step in (100, 1_000, 10_000)}
        print(f"   {lr:>13} " + " ".join(f"{losses[s]:>12.4f}" for s in [100, 1_000, 10_000]))
    print(f"   counted: {counted:.4f}. Lower is better: 50 lands on it; 200 overshoots and bounces; 1000 blows up.")
    final = loss_and_grad(snapshots[10_000], N)[0]
    assert final < counted + 0.005  # the loop lands on the counts
