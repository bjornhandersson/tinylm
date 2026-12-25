# Lesson 2.3: minibatches, learning from a small random sample of the text at each step.
#
# What to expect: the same model as lesson 2.2, heading for the same loss (the counted 2.527). Nothing gets better at
# predicting text in this lesson. What changes is how the loop gets there: each step looks at a small random handful
# of pairs instead of all 217 million, so a step is far cheaper and the loss arrives far sooner by the clock, at the
# price of a noisier path. Lesson 2.6's model needs this: the further back a model looks, the less 2.2's counting
# shortcut saves (part 3).
import time

import numpy as np

from tinylm.bigram import count_bigrams, encode_corpus
from tinylm.clean import load_clean_articles
from tinylm.neural_bigram import loss_and_grad, loss_and_grad_pairs, random_knobs, sample_batch, train, train_batches
from tinylm.vocab import load_vocab

LR = 50
TARGET = 2.55  # the counted 2.527, plus a little: "as good as the counts, nearly"
STEP_MARKS = (10, 100, 1_000, 2_000)  # the steps the by-steps table shows


def race(stream, N, batch, seconds, lr=LR, seed=0, min_steps=2_000):
    # Train from 2.2's random knobs with this batch size (train_batches) for this many seconds of training, and at
    # least min_steps steps, so a slower machine still gets as far in steps. Only the training steps are on the
    # clock. Every so often the clock stops and the loss is measured on the whole text (with the grouped formula,
    # which is quick); that's measuring, not learning. Returns [(step, seconds, full loss), ...].
    # Measurements come often at first, where the loss falls fast (each gap a quarter of the steps so far), then
    # about every 100,000 pairs seen.
    steps = train_batches(stream, len(N), lr, 10**12, batch, seed=seed)  # endless: race() decides when to stop
    clock, rows, due = 0.0, [], 0
    while True:
        start = time.perf_counter()
        step, _, W = next(steps)  # the batch's gradient and the nudge before it: one training step
        clock += time.perf_counter() - start
        if step == 0:
            clock = 0.0  # the first call only sets up (random knobs, the first gradient): start the clock after it
        if step == due:
            rows.append((step, clock, loss_and_grad(W, N)[0]))
            if clock >= seconds and step >= min_steps:
                return rows
            due = step + max(1, min(step // 4, max(1, 100_000 // batch)))
            due = min([due] + [m for m in STEP_MARKS if m > step])  # and exactly at the steps the lesson shows


def noise(stream, N, W, batches=(10, 100, 1_000, 10_000, 100_000), tries=50, seed=1):
    # For each batch size: the size of (batch gradient − full gradient), divided by the size of the full gradient,
    # averaged over 'tries' batches. "Size" is the length of the 5,625 numbers taken as one arrow.
    full = loss_and_grad(W, N)[1]
    rng = np.random.default_rng(seed)
    return {b: np.mean([np.linalg.norm(loss_and_grad_pairs(W, *sample_batch(stream, b, rng))[1] - full)
                        for _ in range(tries)]) / np.linalg.norm(full) for b in batches}


def first_below(rows, target=TARGET):
    # The first (step, seconds, loss) with the loss below the target, or None.
    return next((r for r in rows if r[2] < target), None)


def repeats(stream, k, V=75):
    # How many different k-character "befores" a text has, and how often each comes up on average. Each run of k
    # symbols becomes one number (lesson 0.2's cinema seats, with V seats per row), then np.unique counts the
    # different ones. The numbers reach V^k, and a whole number (int64) holds at most about 9 × 10^18: with V = 75,
    # k stops at 10 (75^10 is about 5.6 × 10^18).
    assert V**k < 2**63
    s = stream.astype(np.int64)
    key = np.zeros(len(s) - k, dtype=np.int64)
    for j in range(k):
        key = key * V + s[j : len(s) - k + j]
    distinct = len(np.unique(key))
    return distinct, len(key) / distinct


if __name__ == "__main__":
    itos, stoi = load_vocab()
    V = len(itos)
    articles = load_clean_articles()
    stream = encode_corpus(articles, stoi)
    N = count_bigrams(stream, V)  # the same counts as pair_counts, from the stream we already have
    pairs = len(stream) - 1
    print(f"The clean text: {pairs:,} pairs. Lesson 2.2 learned from all of them at every step.\n")

    # 1. A batch is a sample, and its gradient an estimate. How far off, for each batch size? The relative error is
    # the size of (batch gradient − full gradient), divided by the size of the full gradient, averaged over 50 batches.
    W = random_knobs(V, 0)
    print("1. How far a batch's gradient is from the full one (random knobs, 50 batches each):")
    print(f"   {'batch':>9} {'relative error':>15} {'error × √batch':>15}")
    for batch, error in noise(stream, N, W).items():
        print(f"   {batch:>9,} {error:>15.3f} {error * np.sqrt(batch):>15.1f}")
    print("   The last column stays about the same: the error shrinks like 1/√batch. A batch 100 times bigger is")
    print("   10 times less noisy, and costs 100 times more per step.\n")

    # 2. The race: the same model, the same learning rate, three batch sizes, by the clock.
    seconds = 8
    print(f"2. The race to a loss of {TARGET} on the whole text: learning rate {LR}, {seconds} s of training each"
          " (and at least 2,000 steps)")
    results = {batch: race(stream, N, batch, seconds) for batch in [100, 1_000, 10_000]}
    marks = [0.5, 1, 2, 4, 8]
    print(f"   {'batch':>7} " + " ".join(f"{f'after {m:g} s':>10}" for m in marks) + f"   {'below ' + str(TARGET):>22}")
    for batch, rows in results.items():
        at = [max((r for r in rows if r[1] <= m), key=lambda r: r[1])[2] for m in marks]
        hit = first_below(rows)
        when = f"{hit[1]:.1f} s, {hit[0]:,} steps" if hit else f"not in {rows[-1][1]:.0f} s"
        print(f"   {batch:>7,} " + " ".join(f"{a:>10.3f}" for a in at) + f"   {when:>22}")
    # The whole text pair by pair, the way a model that can't group would have to: time 1 million pairs, in chunks.
    start = time.perf_counter()
    for a in range(0, 1_000_000, 10_000):
        chunk = stream[a : a + 10_001].astype(np.int64)
        loss_and_grad_pairs(W, chunk[:-1], chunk[1:])
    per_step = (time.perf_counter() - start) * pairs / 1_000_000
    steps_full = next(step for step, loss, _ in train(N, LR, 5_000) if loss < TARGET)
    print(f"   All {pairs / 1e6:.0f} million pairs each step, pair by pair: {per_step / 60:.1f} minutes a step,"
          f" and {steps_full} steps to get below {TARGET}: about {per_step * steps_full / 3600:.0f} hours.")
    print("   (Lesson 2.2's grouped shortcut would win this race outright, in a few hundredths of a second. It pays")
    print("   only while the same 'before' comes up again and again: see part 3.)")
    # By steps instead of seconds: the loss after the same number of steps.
    print("   The same race by steps: the loss on the whole text after this many steps")
    print(f"   {'batch':>7} " + " ".join(f"{f'step {s:,}':>11}" for s in STEP_MARKS))
    for batch, rows in results.items():
        loss_at_step = {r[0]: r[2] for r in rows}
        at = [loss_at_step[s] for s in STEP_MARKS]
        print(f"   {batch:>7,} " + " ".join(f"{a:>11.3f}" for a in at))
    print("   Per step, batch 10,000 is only a little ahead of 1,000, though part 1 says batch 1,000's gradient is 36%")
    print("   off. The errors of one step and the next point different ways and mostly cancel out over many steps;")
    print("   the noise only shows near the bottom, where the steps should be tiny. So past about 1,000 pairs the")
    print("   extra pairs mostly cost time. (Batch 10,000 reaches 2.55 in fewer steps mainly because 2.55")
    print("   sits just above where batch 1,000 settles, around 2.54.) Batch 100 is too noisy to settle at this")
    print("   learning rate: it wanders around a floor above the target. A smaller learning rate lowers that floor;")
    print("   lesson 2.7 is about choosing it.\n")
    # Checks on steps, never on seconds: race() runs at least 2,000 steps however slow the machine.
    loss_at = {b: {r[0]: r[2] for r in rows}[2_000] for b, rows in results.items()}
    # Batch 1,000 wobbles around 2.54-2.55 by then, so it gets a little room; the runs are seeded, so the same
    # numbers come out on any machine.
    assert loss_at[10_000] < TARGET < loss_at[100] and loss_at[1_000] < TARGET + 0.01

    # 3. Why the grouping stops paying. It pays when the same "before" comes up again and again. The bigram's
    # "before" is one character, and there are only 75. A model that looks further back has far more kinds of
    # "before", each seen far less often: a full step must still visit every different one of them.
    sample = stream[:20_000_000]
    print("3. How often the same 'before' comes up, in the first 20 million characters:")
    print(f"   {'characters back':>15} {'different befores':>18} {'each seen, on average':>22}")
    for k in [1, 2, 3, 5, 8, 10]:
        distinct, each = repeats(sample, k, V)
        print(f"   {k:>15} {distinct:>18,} {each:>19,.0f} times" if each >= 10 else
              f"   {k:>15} {distinct:>18,} {each:>19,.1f} times")
    print("   One character back, each 'before' comes up hundreds of thousands of times: grouping saves almost all the")
    print("   work. Three back, a full step still visits at least 43,653 different befores; eight back, millions,")
    print("   each seen about 4 times. A batch visits 1,000. The further a model looks back, the more batches are")
    print("   the only way.")
