# Lesson 2.4: train and validation, measuring on text the model has never seen.
#
# What to expect: the bigram counted on 90% of the articles and measured on the 10% it never saw scores about the
# same on both, about 2.53. Its 5,625 numbers are learned from 195 million pairs, about 35,000 pairs for each
# number on average: far too few numbers to memorize anything, so there's nothing for the seen text to flatter. Which
# articles happen to land in the 10% moves the unseen loss up or down by more than that. The flattering shows when
# there's little text for each number: part 3 shrinks the training text on purpose to show it. Lesson
# 2.7 does the same to a much bigger model: it needs more text before the gap closes.
import numpy as np

from lessons.ch0.loss import loss
from lessons.ch0.sample import probabilities
from tinylm.bigram import count_bigrams, encode_corpus
from tinylm.split import load_split
from tinylm.vocab import load_vocab

SIZES = [1_000, 10_000, 100_000, 1_000_000, 10_000_000]  # part 3: training characters, then all of them


def bigram(N):
    # Lesson 0.4's fix: every pair counted once more than it was (N + 1), so no pair is impossible. On unseen text
    # this matters: a pair the training text never had would otherwise cost infinity. The same +1 on both sides,
    # seen and unseen, so it's the same model measured twice.
    return probabilities(N + 1)


def gap(stream, N_val, sizes):
    # Count the bigram on the first n symbols of the training stream, for each n, and measure it on the text it
    # was counted from (seen) and on the validation text (unseen). Returns [(n, seen, unseen), ...].
    # The stream's articles are in the split's shuffled order, so its first n symbols are a fair sample of the
    # training text, not the dataset's first articles (by article number, the first ones are mostly titles in A-C).
    # A cut through the middle of an article costs at most one pair (its last character, then ¶).
    rows = []
    for n in sizes:
        N = count_bigrams(stream[:n], N_val.shape[0])
        P = bigram(N)
        rows.append((min(n, len(stream)), loss(P, N), loss(P, N_val)))
    return rows


if __name__ == "__main__":
    itos, stoi = load_vocab()
    V = len(itos)
    train, val = load_split()
    stream, val_stream = encode_corpus(train, stoi), encode_corpus(val, stoi)
    N_train, N_val = count_bigrams(stream, V), count_bigrams(val_stream, V)

    # 1. The split.
    print("1. The split (whole articles, shuffled with seed 0, the same every time):")
    print(f"   training text:   {len(train):>7,} articles, {len(stream):>11,} symbols")
    print(f"   validation text: {len(val):>7,} articles, {len(val_stream):>11,} symbols\n")

    # 2. Counted on the training text, measured both ways.
    never = (N_train == 0) & (N_val > 0)
    print(f"2. Counted on the training text, measured on both. {never.sum()} kinds of pair in the validation text "
          f"({N_val[never].sum()} pairs in all) never")
    print("   occur in the training text: without lesson 0.4's +1, each of them would cost infinity.")
    # Frequencies with the same +1: each of the V symbols counted once more, so the total grows by V. Every row is
    # the same, because this model ignores what came before.
    freq = np.tile((N_train.sum(axis=0) + 1) / (N_train.sum() + V), (V, 1))
    table = {"frequencies only": freq, "bigram": bigram(N_train)}
    print(f"   {'model':<17} {'seen text':>10} {'unseen text':>12} {'unseen − seen':>14}")
    for name, P in table.items():
        seen, unseen = loss(P, N_train), loss(P, N_val)
        print(f"   {name:<17} {seen:>10.4f} {unseen:>12.4f} {unseen - seen:>+14.4f}")
    print(f"   (Knows nothing scores log {V} = {np.log(V):.4f} on any text: it learned nothing, so there's nothing to")
    print("   flatter.)")
    floor = loss(probabilities(N_val), N_val)
    print(f"   The best any bigram could do on the validation text, counted on that very text: {floor:.4f}. The bigram")
    print(f"   counted on the training text is only {loss(table['bigram'], N_val) - floor:.4f} above it on that text.")
    print("   Both counted models score the same on seen and unseen text, to within a few thousandths, and which")
    print("   articles landed in the 10% moves the unseen loss by about that much (tools/watch_split.py --seed 1):")
    print("   unseen can even come out lower. With 35,000 pairs for each number on average, the bigram has nothing")
    print("   to memorize.\n")
    # Counts are the best table for the text they were counted from, so the validation text's own counts beat the
    # training text's counts on it, whatever the seed. (The seen and unseen losses above can come out either way.)
    assert floor < loss(table["bigram"], N_val)

    # 3. Too little text for the numbers: the flattering made visible.
    rows = gap(stream, N_val, SIZES + [len(stream)])
    print("3. The bigram counted on less training text, measured on its own text and on the same validation text:")
    print(f"   {'training symbols':>16} {'seen text':>10} {'unseen text':>12} {'unseen − seen':>14}")
    for n, seen, unseen in rows:
        print(f"   {n:>16,} {seen:>10.3f} {unseen:>12.3f} {unseen - seen:>+14.3f}")
    print("   On a thousand characters it looks 0.4 better on its own text than it is on new text: most kinds of pair")
    print("   in it were seen once or twice, and the table is that text, not text in general. The gap closes as the")
    print("   text grows. From about a million symbols on, what's left is noise like part 2's (which articles came")
    print("   first), not flattering. A model with more numbers needs more text to get there; lesson 2.7 watches that")
    print("   happen.")
    gaps = [unseen - seen for _, seen, unseen in rows]
    assert gaps[0] > 0.2  # big on a thousand characters
    assert gaps[0] > gaps[1] > gaps[2] > gaps[3]  # and shrinking, up to a million symbols
    assert abs(gaps[-1]) < 0.01  # all the text: no gap to speak of
