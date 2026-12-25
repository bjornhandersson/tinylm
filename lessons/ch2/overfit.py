# Lesson 2.7: overfitting, and the learning rate. The end of Chapter 2.
#
# What to expect: two things decide whether training works.
# 1. How many knobs against how much text. A model with far more knobs than its text can teach memorizes that text,
#    like a lookup table, instead of learning the pattern: its loss on the text it trains on keeps falling, and on
#    new text it gets worse, here worse than the bigram. The same model on all the text doesn't do that.
# 2. The learning rate, the gain of lesson 1.4: too low crawls, too high overshoots or blows up. The best gain for a
#    short run is not the best for a long one: a big gain gets ahead early, then its noisy steps keep the loss from
#    settling. Lowering it near the end ("lower the gain as you approach the setpoint") settles lower.
# Put together: lesson 2.6's model with 500 hidden neurons instead of 200, on all the text, with the gain lowered for
# the last fifth of the steps. That's the best model of Chapter 2, measured on articles it never saw.
#
# About 4 minutes on a Mac, one training at a time.
import time

import numpy as np

from tinylm.bigram import encode_corpus
from tinylm.mlp import SAVED_BIG, loss_on, save, train
from tinylm.split import load_split
from tinylm.vocab import load_vocab

BIGRAM_UNSEEN = 2.526  # lesson 2.4
MLP_UNSEEN = 1.878  # lesson 2.6: 200 hidden neurons, learning rate 0.3 all the way
SLICE = 100_000  # part 1: characters of training text for the model to overfit
BIG, SMALL = 500, 20  # hidden neurons
STEPS = 50_000  # part 3


def lowered(step, steps=STEPS, high=1.0, low=0.1):
    # Part 3's schedule: learning rate 1 for the first 80% of the steps, then 0.1. One step down, like turning the
    # gain down when the output gets close to the setpoint.
    return high if step < 0.8 * steps else low


def curves(stream, val_stream, train_places, val_places, V, hidden, steps, every):
    # Train on 'stream', and every 'every' steps measure the loss on the text it trains on (at train_places) and on
    # the unseen text (at val_places). Returns [(step, train loss, unseen loss), ...].
    rows = []
    for step, _, p in train(stream, V, steps, hidden=hidden):
        if step % every == 0:
            rows.append((step, loss_on(p, stream, train_places), loss_on(p, val_stream, val_places)))
    return rows


if __name__ == "__main__":
    itos, stoi = load_vocab()
    V = len(itos)
    train_articles, val_articles = load_split()
    stream, val_stream = encode_corpus(train_articles, stoi), encode_corpus(val_articles, stoi)
    val_places = np.random.default_rng(1).integers(8, len(val_stream), 200_000)
    start = time.perf_counter()

    # 1. Too many knobs for the text: it memorizes.
    piece = stream[:SLICE]
    piece_places = np.arange(8, SLICE)  # all of it
    print(f"1. Lesson 2.6's model with {BIG} hidden neurons, and with {SMALL}, instead of 200. Each trains on only the")
    print(f"   first {SLICE:,} characters of the training text ({(piece == 0).sum()} articles),")
    print("   20,000 steps of 500 examples: each place in it is seen about 100 times. Loss on that text,")
    print("   and on the unseen validation text (lower is better):")
    knobs = {h: V * 10 + (8 * 10 + 1) * h + (h + 1) * V for h in (BIG, SMALL)}  # as in lesson 2.6
    big = curves(piece, val_stream, piece_places, val_places, V, BIG, 20_000, 2_000)
    small = curves(piece, val_stream, piece_places, val_places, V, SMALL, 20_000, 2_000)
    print(f"   {'':>8} {f'{BIG} neurons, {knobs[BIG]:,} knobs':>30} {f'{SMALL} neurons, {knobs[SMALL]:,} knobs':>30}")
    print(f"   {'step':>8} {'its text':>14} {'unseen':>15} {'its text':>14} {'unseen':>15}")
    for (step, bt, bv), (_, st, sv) in zip(big, small):
        print(f"   {step:>8,} {bt:>14.3f} {bv:>15.3f} {st:>14.3f} {sv:>15.3f}")
    print("   The big model has almost as many knobs as the text has characters. It learns the text by heart: on it")
    print(f"   the loss falls to {big[-1][1]:.2f}, and on new text it gets worse from about step 2,000, to"
          f" {big[-1][2]:.2f}: worse")
    print(f"   than the bigram's {BIGRAM_UNSEEN}. That's overfitting: a lookup table of this text, not the pattern"
          " of text.")
    print("   The small model can't memorize it: it learns what's common, and does better on new text"
          f" ({small[-1][2]:.2f}).")
    # The same big model, the same steps, on all 195 million characters.
    train_places = np.random.default_rng(2).integers(8, len(stream), 200_000)
    everything = curves(stream, val_stream, train_places, val_places, V, BIG, 20_000, 20_000)
    _, at, av = everything[-1]
    print(f"   The same {BIG}-neuron model on all the training text: {at:.3f} on its text, {av:.3f} on unseen text."
          " No gap:")
    print("   20,000 steps of 500 visit only about 5% of 195 million characters, nearly all of them once. It never got")
    print("   to see a place again and again, so it had nothing to memorize: only the pattern of text helps it.")
    print(f"   ({time.perf_counter() - start:.0f} s so far)\n")
    assert big[-1][2] - big[-1][1] > 1.0 and big[-1][2] > BIGRAM_UNSEEN, "the big model should overfit the slice"
    assert small[-1][2] - small[-1][1] < 0.3, "the small model shouldn't"
    assert abs(av - at) < 0.05, "nor the big model on all the text"

    # 2. The learning rate: lesson 1.4's picture, on lesson 2.6's model.
    print("2. Lesson 2.6's model (200 neurons, all the text), 5,000 steps at each learning rate. Loss on unseen text:")
    sweep = {}
    for lr in [0.01, 0.1, 0.3, 1, 3, 10]:
        losses = []
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):  # a blow-up shows as log(0) = -infinity
            for step, loss, p in train(stream, V, 5_000, lr=lr):
                losses.append(loss)
                # Stop at the first loss that isn't a number: the model has given the real next character
                # probability 0. Carrying on would only wander.
                if not np.isfinite(loss):
                    break
        sweep[lr] = loss_on(p, val_stream, val_places) if np.isfinite(loss) else None
        if sweep[lr] is None:
            print(f"   {lr:>5g}: blew up at step {step}: the loss went " + ", ".join(f"{x:.2f}" for x in losses))
        else:
            print(f"   {lr:>5g}: {sweep[lr]:.3f}")
    best = min((v, lr) for lr, v in sweep.items() if v is not None)[1]
    print(f"   0.01 crawls; {best:g} is best over a short run; 3 overshoots; 10 blows up: lesson 1.4's picture again.")
    print(f"   ({time.perf_counter() - start:.0f} s so far)\n")
    assert sweep[10] is None and sweep[0.01] > sweep[best] + 0.3

    # 3. Lowering the gain near the end, on the bigger model and all the text.
    print(f"3. {BIG} neurons, all the training text, {STEPS:,} steps: learning rate 1 for the first 80%, then 0.1.")
    print("   Loss on unseen text (the 200,000-place sample) every 10,000 steps:")
    unseen = {}
    for step, _, p in train(stream, V, STEPS, hidden=BIG, lr=lowered):
        if step % 10_000 == 0:
            rate = lowered(max(step - 1, 0))  # the rate of the steps that led here
            unseen[step] = loss_on(p, val_stream, val_places)
            print(f"   step {step:>6,} (learning rate {rate:g}): {unseen[step]:.3f}")
    final = loss_on(p, val_stream)
    save(p, SAVED_BIG)
    print(f"   On the whole validation text: {final:.3f}, against lesson 2.6's {MLP_UNSEEN} and the bigram's"
          f" {BIGRAM_UNSEEN}.")
    print("   From step 40,000 to 50,000 the loss drops more than in the 30,000 steps before. At learning rate 1 the")
    print("   steps are big and noisy: they got it close fast, then kept it bouncing around the bottom. A tenth of the")
    print(f"   gain lets it settle. (Part 1's {BIG}-neuron model, at 0.3, was at {av:.3f} after 20,000 steps, lower"
          " than")
    print("   this run at learning rate 1 after 40,000. Part 2's winner, found over 5,000 steps with 200 neurons, is")
    print("   not the best gain to keep for a long run.)")
    print(f"   Saved to {SAVED_BIG.relative_to(SAVED_BIG.parent.parent)}: uv run tools/complete.py --model mlp-big")
    print(f"   ({time.perf_counter() - start:.0f} s in all)")
    assert unseen[40_000] - unseen[50_000] > unseen[10_000] - unseen[40_000] and av < unseen[40_000]
    assert final < MLP_UNSEEN - 0.1
