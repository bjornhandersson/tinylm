# Lesson 0.4: loss, measuring how surprised the model is.
#
# The babble from lesson 0.3 is nonsense, but it's our baseline: every later model of this encoded text has to
# do better. To know whether it does, "better" has to be a number. The loss is that number: how surprised the
# model is, on average, by each next character of real text. Lower is better. It compares models only on the
# same encoded text.
#
# Two different things get called "loss", and this lesson is only about the second:
# - What encoding throws away (lesson 0.1): capitals, and every rare character turned into □. That happens before
#   the model sees anything, and no loss number measures it.
# - The model's loss: how well it predicts the next symbol of the encoded text. A □ that follows a space is just
#   another symbol to predict, and the model is scored on whether it saw that coming, not on what □ replaced.
import numpy as np

from tinylm.bigram import count_bigrams, load_counts
from lessons.ch0.sample import probabilities
from tinylm.vocab import BOUNDARY, decode, encode


def loss(P, N):
    # The average surprise of model P on a text whose pairs were counted into N.
    #
    # Surprise: a pair the model gave probability p costs -log(p). p = 1 (certain) costs 0; p = 0.5 costs 0.69;
    # p = 0.01 costs 4.6; p = 0 costs infinity, because the model said "impossible" and it happened.
    # Every pair (prev, next) occurs N[prev, next] times in the text and costs the same each time, so the total
    # surprise is the sum of N × -log(P), and dividing by the number of pairs gives the average per symbol.
    # Only pairs that occur in the text count (N > 0). Pairs that don't occur add nothing, even where P is 0.
    # Without that mask, such a cell would be 0 × log 0 = 0 × -infinity, which a computer calls NaN ("not a
    # number"), and one NaN turns the whole sum into NaN.
    seen = N > 0
    with np.errstate(divide="ignore"):  # log(0) is -infinity; let it be, without a warning
        return -(N[seen] * np.log(P[seen])).sum() / N.sum()


def text_counts(text, stoi, V):
    # The pairs of one short text, counted the same way as the corpus: wrapped in boundaries.
    return count_bigrams(np.array([BOUNDARY] + encode(text, stoi) + [BOUNDARY]), V)


if __name__ == "__main__":
    itos, stoi, N = load_counts()
    V = len(itos)
    P = probabilities(N)

    # By hand, on one sentence: the probability the model gives each next character.
    text = "the cat sat."
    ids = [BOUNDARY] + encode(text, stoi) + [BOUNDARY]
    print(f"Each pair of {text!r} and the probability the model gave it:")
    ps = []
    for prev, next_ in zip(ids, ids[1:]):
        ps.append(P[prev, next_])
        surprise = -np.log(P[prev, next_])
        print(f"  {decode([prev, next_], itos)!r:6} {P[prev, next_]:.4f}   surprise -log p = {surprise:.2f}")

    # The probability of the whole text is all of them multiplied: the chance the model writes exactly this.
    print(f"\nProbability of the whole sentence (all multiplied): {np.prod(ps):.3e}")
    # For a text as long as an average article, that product gets smaller than the smallest number a computer
    # can hold (below about 5e-324): it becomes exactly 0.0. Logs fix that: the log of a product is the sum of the
    # logs, and a sum of a thousand numbers around -2 is just a big negative number, nothing a computer can't hold.
    april = ("April (Apr.) is the fourth month of the year in the Julian and Gregorian calendars, "
             "and comes between March and May.")
    article = [BOUNDARY] + encode(" ".join([april] * 10), stoi) + [BOUNDARY]
    pair_ps = [P[a, b] for a, b in zip(article, article[1:])]
    print(f"Probability of a {len(article) - 2:,}-character text, multiplied out: {np.prod(pair_ps)}")
    print(f"The same as a sum of logs: {np.sum(np.log(pair_ps)):,.1f}")
    # -log turns "probability" into "surprise", and the average makes texts of any length comparable.
    print(f"Average surprise per symbol of the sentence: {-np.mean(np.log(ps)):.3f}  (that is its loss)")

    # The same formula from the counts must give the same number as the pair-by-pair walk. 'at' occurs twice in
    # the sentence, so this also checks that a pair counted twice (N = 2) is weighed twice.
    assert np.isclose(loss(P, text_counts(text, stoi, V)), -np.mean(np.log(ps)))

    # The whole of Simple English Wikipedia, from the counts. "Per symbol": the pairs include the ones that
    # predict ¶ at the end of an article. Measured on the very text the counts came from, so it flatters the
    # model; chapter 2 measures on text the model has never seen.
    bigram = loss(P, N)
    uniform = np.log(V)  # a model that knows nothing gives every symbol 1/75; surprise -log(1/75) = log 75
    print(f"\nLoss over all {N.sum():,} pairs of Simple English Wikipedia:")
    print(f"  {f'knows nothing (every symbol 1/{V})':<40} {uniform:.3f}")
    # In between: a model with no memory at all, that only knows how common each symbol is. Every row of its
    # table is the same: each symbol's share of the whole text.
    common = np.tile(N.sum(axis=0) / N.sum(), (V, 1))
    print(f"  {'knows only how common each symbol is':<40} {loss(common, N):.3f}")
    print(f"  {'bigram, one symbol of memory':<40} {bigram:.3f}")
    # Natural logs measure surprise in "nats". Dividing by log 2 gives bits: one bit is one yes/no question,
    # and 2^3.7 ≈ 13, the same 13 as the next line.
    print(f"  {'bigram in bits':<40} {bigram / np.log(2):.3f}")
    # e^loss turns the average surprise back into "as unsure as choosing evenly among this many symbols".
    # This number is called perplexity; papers report it too.
    print(f"  e^loss: as unsure as choosing among {np.exp(bigram):.1f} symbols, instead of {np.exp(uniform):.0f}")

    # Smoothing. 843 of the table's cells are zero, so the model calls those pairs impossible. Text with one of
    # them in it, like 'öu' in this made-up word, costs infinity: one surprise ruins the whole score.
    # The fix: pretend every pair was seen once more than it was (N + 1). Nothing is impossible any more, and
    # with 267 million real pairs, the extra 5,625 change the probabilities of common pairs almost nothing.
    odd = "the smöuth cat"
    P1 = probabilities(N + 1)
    print(f"\nPairs that never occur: {(N == 0).sum():,} of {V * V:,}")
    print(f"Loss of {odd!r}: raw {loss(P, text_counts(odd, stoi, V)):.3f}, "
          f"smoothed {loss(P1, text_counts(odd, stoi, V)):.3f}")
    print(f"Loss over all of Simple English Wikipedia: raw {bigram:.6f}, smoothed {loss(P1, N):.6f}")
