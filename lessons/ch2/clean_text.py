# Lesson 2.1: look at your data, then clean it. What each rule in tinylm/clean.py takes out, and what it does
# to the bigram's loss.
#
# The catch this lesson is about: cleaning changes the text, and a loss only means something on a given text
# (lesson 0.4). So "the loss went down" can't be read the way it reads in Chapter 1. Here every loss is printed
# with the text it was measured on, and the honest comparison is two models on the same text.
import random
from collections import Counter
from difflib import SequenceMatcher

import numpy as np
import pyarrow.parquet as pq

from lessons.ch0.loss import loss
from lessons.ch0.sample import probabilities
from tinylm.bigram import count_bigrams, encode_corpus
from tinylm.clean import RULES
from tinylm.data import PATH, load_articles
from tinylm.vocab import build_vocab, load_vocab, lowercase_counts


def removed_bits(before, after, n=2, width=70):
    # A few examples of what one rule took out: the stretches of 'before' that are missing from 'after'.
    # SequenceMatcher lines the two texts up and reports which pieces were deleted or replaced.
    # Short articles only: lining up is slow on long texts, and short ones make readable examples.
    rng = random.Random(0)
    changed = [(b, a) for b, a in zip(before, after) if b != a and len(b) < 3000]
    out = []
    for b, a in rng.sample(changed, min(len(changed), 30)):
        for op, i1, i2, _, _ in SequenceMatcher(None, b, a, autojunk=False).get_opcodes():
            if op in ("delete", "replace"):
                out.append(b[i1:i2].strip()[:width] or b[i1:i2][:width])  # only blank: show it as it is
                break
        if len(out) == n:
            break
    return out


def smoothed(N):
    # Lesson 0.4's +1: every pair counts as seen once more than it was. Needed here, because cleaning creates
    # pairs the raw counts never saw, at the new seams: "Tetris DS" now ends with "Game Rankings - 87%", where its
    # references were cut, and no raw article ever ended with '%'. Unsmoothed, the raw model would call such a pair impossible, and its loss would be
    # infinite.
    return probabilities(N + 1)


if __name__ == "__main__":
    # One vocabulary for everything: the 75 symbols of the raw text, from lesson 0.1. Then every loss below
    # predicts the same 75 symbols, and the numbers can be lined up.
    itos, stoi = load_vocab()
    V = len(itos)

    def counts(articles):
        return count_bigrams(encode_corpus(articles, stoi), V)

    raw = load_articles()
    titles = pq.read_table(PATH, columns=["title"]).column("title").to_pylist()
    raw_chars = sum(map(len, raw))
    N_raw = counts(raw)
    P_raw = smoothed(N_raw)

    # Apply the rules one at a time. After each, count the pairs of the text so far, and measure two models on it:
    # the raw model (counted on the raw text), and a model counted on this very text.
    print("Each rule, applied on top of the ones above it. Losses in nats per symbol, both on the text so far.")
    print(f"  {'rule':<17} {'removes':>10} {'of all':>7}  {'raw model':>9} {'this model':>10}  for example")
    print(f"  {'(raw text)':<17} {'':>10} {'':>7}  {loss(P_raw, N_raw):>9.3f} {loss(P_raw, N_raw):>10.3f}")
    text = raw
    for name, rule in RULES:
        before = text
        text = [rule(a) for a in before]
        gone = sum(map(len, before)) - sum(map(len, text))
        N = counts(text)
        examples = " | ".join(repr(e) for e in removed_bits(before, text))
        print(f"  {name:<17} {gone:>10,} {gone / raw_chars:>7.2%}  {loss(P_raw, N):>9.3f} {loss(smoothed(N), N):>10.3f}"
              f"  {examples}")
    # Some articles had nothing but tables and an end: nothing is left of them. They are left out, as
    # load_clean_articles() does, so the text below is exactly the one later lessons train on.
    empty = [title for title, c in zip(titles, text) if not c.strip()]
    print(f"\nArticles with nothing left: {len(empty)}, left out. For example: {empty[:3]}")
    clean = [c for c in text if c.strip()]
    N_clean = counts(clean)
    P_clean = smoothed(N_clean)
    clean_chars = sum(map(len, clean))

    # The heart of the lesson: each model measured on each text. Read it by columns: on one text, which model
    # is less surprised?
    print("\nTwo models, two texts. Each column is one text, so compare numbers down a column:")
    print(f"  {'':28} {'on the raw text':>16} {'on the clean text':>18}")
    print(f"  {'raw model (counted raw)':28} {loss(P_raw, N_raw):>16.3f} {loss(P_raw, N_clean):>18.3f}")
    print(f"  {'clean model (counted clean)':28} {loss(P_clean, N_raw):>16.3f} {loss(P_clean, N_clean):>18.3f}")

    # Where the characters went, and '|' in particular.
    raw_counts, clean_counts = Counter(), Counter()
    for a in raw:
        raw_counts.update(a)
    for c in clean:
        clean_counts.update(c)
    raw_rank = [ch for ch, _ in raw_counts.most_common()]
    clean_rank = [ch for ch, _ in clean_counts.most_common()]
    print(f"\nAll rules: {raw_chars:,} characters before, {clean_chars:,} after"
          f" ({1 - clean_chars / raw_chars:.2%} removed).")
    print(f"'|': {raw_counts['|']:,} times (rank {raw_rank.index('|') + 1}) before, "
          f"{clean_counts['|']:,} times (rank {clean_rank.index('|') + 1}) after.")
    print("The 20 most common characters, raw and clean (share of all characters):")
    for i in range(20):
        r, c = raw_rank[i], clean_rank[i]
        print(f"  {i + 1:>2}  {r!r:6} {raw_counts[r] / raw_chars:6.2%}"
              f"     {c!r:6} {clean_counts[c] / clean_chars:6.2%}")

    # Would the clean text pick a different vocabulary? Built the lesson 0.1 way (lowercase, 99.9% of the text).
    rebuilt = build_vocab(lowercase_counts(clean))
    print(f"\nA vocabulary rebuilt from the clean text: {len(rebuilt)} symbols instead of {V}."
          f" Out: {sorted(set(itos) - set(rebuilt))}; in: {sorted(set(rebuilt) - set(itos))}.")
    assert np.isfinite(loss(P_raw, N_clean))  # the smoothing did its job
