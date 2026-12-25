# Lesson 0.2: counting which character comes next, the bigram table.
#
# The bigram assumption: to guess the next character, look only at the one character before it. Nothing else:
# not the word it's in, not the sentence, not the article. That throws away almost everything that makes text
# make sense, and winning it back is what chapters 2 and 3 start doing. But it makes the model as simple as a
# model can be: a table with one row per "previous character" and one column per "next character", where each
# cell counts how often that pair occurred. ("Bigram" means "two symbols in a row".)
import numpy as np

from tinylm.data import load_articles
from tinylm.vocab import BOUNDARY, SPECIALS, decode, encode, load_vocab


def encode_corpus(articles, stoi):
    # All articles as one long stream of symbols, with a boundary before, between and after them:
    # ¶ article 1 ¶ article 2 ¶ ... ¶. So the pairs (¶, first character) teach how articles start, the pairs
    # (last character, ¶) how they end, and no pair ever runs straight from one article into the next.
    # Every symbol is a number from 0 to 74, so one byte each (uint8) is enough: 267 million symbols take
    # 267 MB. A byte holds at most 255, so a vocabulary bigger than 256 symbols needs two bytes (uint16).
    # Encoding article by article keeps the slow Python list of one article small.
    dtype = np.uint8 if len(stoi) + len(SPECIALS) <= 256 else np.uint16
    parts = [np.array([BOUNDARY], dtype=dtype)]
    for article in articles:
        parts.append(np.array(encode(article, stoi), dtype=dtype))
        parts.append(np.array([BOUNDARY], dtype=dtype))
    return np.concatenate(parts)


def count_bigrams(stream, V):
    # stream[:-1] is every symbol that has a next one; stream[1:] is that next one. Lined up, they are all the
    # pairs: (s0, s1), (s1, s2), (s2, s3), ...
    #
    # The trick to count them fast: give each of the V × V cells its own number, then count numbers.
    # Cell (prev, next) gets the number prev * V + next, row by row, like seats in a cinema. With V = 3:
    #   (0,0)→0 (0,1)→1 (0,2)→2
    #   (1,0)→3 (1,1)→4 (1,2)→5
    #   (2,0)→6 (2,1)→7 (2,2)→8
    # np.bincount counts how often each number occurs, and reshape folds the 9 counts back into 3 rows of 3.
    # minlength makes it count every number up to the last cell, even numbers that never occur, so pairs that
    # never happen get a 0 (without it, the tiny example below would stop at cell 7 and not fold into 3 × 3).
    #
    # The numbers go up to 74 * 75 + 74 = 5,624, which doesn't fit in a byte (at most 255), so we widen to
    # int32 first. Without that, uint8 arithmetic silently wraps around and the counts come out wrong.
    # On the whole corpus this takes about 4 GB of memory for a moment: 267 million cell numbers, plus the
    # temporary arrays NumPy makes while counting them. Fine on a Mac with 16 GB.
    cells = stream[:-1].astype(np.int32) * V + stream[1:]
    return np.bincount(cells, minlength=V * V).reshape(V, V)


def load_counts():
    # What the next lessons call: the vocabulary, its lookup, and the table counted over all of Simple English
    # Wikipedia.
    itos, stoi = load_vocab()
    return itos, stoi, count_bigrams(encode_corpus(load_articles(), stoi), len(itos))


if __name__ == "__main__":
    # The cinema-seat trick on a tiny example: V = 3, the stream 0 1 2 1 2.
    tiny = np.array([0, 1, 2, 1, 2], dtype=np.uint8)
    print("Tiny example, V = 3, stream", tiny.tolist())
    print("  pairs:       ", list(zip(tiny[:-1].tolist(), tiny[1:].tolist())))
    print("  cell numbers:", (tiny[:-1].astype(np.int32) * 3 + tiny[1:]).tolist())
    print("  table:\n", count_bigrams(tiny, 3))

    itos, stoi = load_vocab()
    V = len(itos)
    stream = encode_corpus(load_articles(), stoi)

    # The definition, by hand: walk the stream and add one to the cell of each pair. Too slow for 267 million
    # pairs in plain Python, so only the first 10,000 symbols, to check that the NumPy version counts the same.
    # This check is also what proves the int32 widening above: without it, the two would disagree.
    sample = stream[:10_000].tolist()
    by_hand = [[0] * V for _ in range(V)]
    for prev, next_ in zip(sample, sample[1:]):
        by_hand[prev][next_] += 1
    assert (np.array(by_hand) == count_bigrams(stream[:10_000], V)).all()
    print("\nCounted by hand and with NumPy on the first 10,000 symbols: the same table.")

    N = count_bigrams(stream, V)
    print(f"\n{len(stream):,} symbols, so {N.sum():,} pairs, in a {V} × {V} table of {V * V:,} cells.")
    print(f"{(N == 0).sum():,} cells are zero: pairs that never occur. (That will matter in lesson 0.4.)")

    # In lesson 0.1 the numbers were meaningless slots: 'q' is 52 and 'u' is 16 only because of how common
    # they are. Counting is where the first meaning appears: what tends to follow what.
    def followers(row, k=5):
        top = np.argsort(-N[row])[:k]
        return ", ".join(f"{itos[j]!r} {N[row, j]:,}" for j in top)

    q = stoi["q"]
    print(f"\nAfter 'q' ({N[q].sum():,} times): {followers(q)}")
    print(f"An article starts with: {followers(BOUNDARY)}")
    ends = np.argsort(-N[:, BOUNDARY])[:5]
    print("An article ends with:   " + ", ".join(f"{itos[i]!r} {N[i, BOUNDARY]:,}" for i in ends))

    print("\nThe 20 most common pairs:")
    for cell in np.argsort(-N, axis=None)[:20]:
        prev, next_ = divmod(int(cell), V)  # the cinema-seat number back to (row, column)
        print(f"  {decode([prev, next_], itos)!r:8} {N[prev, next_]:>12,}")
