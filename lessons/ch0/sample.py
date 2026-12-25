# Lesson 0.3: from counts to probabilities, and sampling.
#
# Lesson 0.2 only counted. Here the counts become a prediction. A prediction is not one answer, "the next
# character is u", but a whole distribution: a probability for each of the 75 symbols, adding up to 1.
# Then we generate text: pick a next character, feed it back in as the new "previous character", and repeat.
# How we pick from the distribution turns out to matter a lot.
import numpy as np

from tinylm.bigram import load_counts
from tinylm.vocab import BOUNDARY, decode


def probabilities(N):
    # Divide each row by its total: "after this character, what share of the time came each next one?"
    # keepdims keeps the row totals as a column (75 × 1), so each row is divided by its own total.
    # No row is all zeros (the smallest total is 7,327), so nothing divides by zero.
    return N / N.sum(axis=1, keepdims=True)


def greedy(P, n):
    # Always take the single most likely next character (argmax = the position of the largest value).
    # It never makes a choice: from the same start it always writes the same thing. And with only one character
    # of memory, once it comes back to a character it has been at before, it must repeat the same path from
    # there, forever. From ¶ that loop is 't', 'h', 'e', ' '.
    i, out = BOUNDARY, []
    for _ in range(n):
        i = int(P[i].argmax())
        out.append(i)
    return out


def sample_next(p, rng):
    # Pick an index at random, each with its own probability, by hand.
    # Lay the probabilities end to end on a ruler from 0 to 1: with p = [0.5, 0.3, 0.2], symbol 0 owns
    # 0 to 0.5, symbol 1 owns 0.5 to 0.8, symbol 2 owns 0.8 to 1. The running totals (cumsum) are where each
    # stretch ends: [0.5, 0.8, 1.0]. Throw a dart, a uniform random number r between 0 and 1, and take the
    # symbol whose stretch it lands in: the first one whose end is past r. A symbol with probability 0 owns
    # no stretch at all, so it can never be picked (that's why it is r < end, not r <= end).
    # (np.searchsorted(cumsum, r, side="right") does the same search fast; the loop is the definition.)
    r = rng.random()
    for i, end in enumerate(np.cumsum(p)):
        if r < end:
            return i
    # Floats round: the last running total can come out as 0.9999999999999993, and r can land past it.
    # The last symbol that has any probability takes that sliver.
    return int(np.flatnonzero(p)[-1])


def babble(P, rng, max_len=5000):
    # Start at an article boundary and sample until the next one: one made-up "article". max_len is only
    # a safety stop, though it does cut about one babble in a hundred. On average the chain finds its way back to
    # ¶ after about 1,100 characters, as long as an average real article: ¶ was one symbol in every ~1,107 of the
    # text, and the chain visits each character about as often as the text did. The spread is wide: half end
    # before about 750, and about one in ten runs past 2,600.
    i, out = BOUNDARY, []
    while len(out) < max_len:
        i = sample_next(P[i], rng)
        if i == BOUNDARY:
            break
        out.append(i)
    return out


if __name__ == "__main__":
    itos, stoi, N = load_counts()
    P = probabilities(N)

    def text(ids):
        return decode(ids, itos)

    q = stoi["q"]
    top = np.argsort(-P[q])[:5]
    print("After 'q': " + ", ".join(f"{itos[j]!r} {P[q, j]:.3f}" for j in top))
    # allclose, not == 1: floats round, so a row can add up to a hair off 1, such as 0.9999999999999998.
    print(f"Every row adds up to 1: {np.allclose(P.sum(axis=1), 1)}")

    print(f"\nGreedy, always the most likely, 60 characters from ¶:\n{text(greedy(P, 60))!r}")

    # The dart on the tiny example: 10,000 throws should land about 50% / 30% / 20%.
    rng = np.random.default_rng(0)
    picks = [sample_next(np.array([0.5, 0.3, 0.2]), rng) for _ in range(10_000)]
    print(f"\nSampling from [0.5, 0.3, 0.2] 10,000 times: {np.bincount(picks).tolist()}")

    # A seed is where the random number generator starts. The same seed gives the same "random" numbers,
    # so the same babble: that makes a run repeatable. A fresh generator for each run we compare.
    rng = np.random.default_rng(0)
    print("\nSampled, seed 0, three articles (first 300 characters of each):")
    for _ in range(3):
        ids = babble(P, rng)
        print(f"\n[{len(ids):,} characters]\n{text(ids[:300])}")

    again = babble(P, np.random.default_rng(0))
    other = babble(P, np.random.default_rng(1))
    print(f"\nSeed 0 again, first 80 characters: {text(again[:80])!r}")
    print(f"Seed 1,       first 80 characters: {text(other[:80])!r}")

    # Seed 0's three are on the short side. Over many babbles, the lengths average out near a real article's.
    lengths = [len(babble(P, rng)) for _ in range(200)]
    # Every article ends with one pair (last character, ¶). Pairs per article counts that closing ¶ too: minus 1.
    articles = N[:, BOUNDARY].sum()
    print(f"\nAverage length of 200 more babbles: {np.mean(lengths):,.0f} characters "
          f"(average real article: {N.sum() / articles - 1:,.0f})")
