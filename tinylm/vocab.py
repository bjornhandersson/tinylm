# Lesson 0.1: characters become numbers.
#
# A model does arithmetic, and arithmetic needs numbers, not letters. So before any model, we fix a list of
# symbols the model knows, the vocabulary, and give each one an integer: its position in the list. Encoding
# turns text into those integers; decoding turns integers back into text.
from collections import Counter

from tinylm.data import load_articles

# Two symbols that never come from the text itself. They get the first two integers.
# BOUNDARY marks where one article ends and the next begins. It can't be '.', because real periods are
# everywhere in Wikipedia: the model could not tell "end of sentence" from "end of article".
# UNK ("unknown") stands for every character that didn't make it into the vocabulary.
# '¶' and '□' are only how we print them; the model only ever sees 0 and 1.
BOUNDARY, UNK = 0, 1
SPECIALS = ["¶", "□"]


def count_chars(articles):
    # How often each character occurs. Counting article by article avoids joining all 267 million
    # characters into one string first, which would cost about another gigabyte of memory for no gain.
    counts = Counter()
    for article in articles:
        counts.update(article)
    return counts


def coverage_size(counts, coverage):
    # How many of the most common characters it takes to cover this fraction of the whole text.
    total = sum(counts.values())
    covered = 0
    for size, (_, n) in enumerate(counts.most_common(), start=1):
        covered += n
        if covered >= coverage * total:
            return size


def build_vocab(counts, coverage=0.999):
    # The vocabulary: the two special symbols, then the most common characters until they cover 99.9% of the
    # text. Ties in count are broken by the character itself, so the order never depends on which one the text
    # showed first.
    # The other 0.1% is about 265,000 characters of 6,286 kinds: accented letters (š, ñ), Cyrillic, Chinese,
    # and symbols like '?' and '+'. Most are rare, but the cut is a line, not a cliff: '?' (7,032 times) just
    # misses it. They all become UNK.
    ranked = sorted(counts, key=lambda ch: (-counts[ch], ch))
    return SPECIALS + ranked[: coverage_size(counts, coverage)]


def make_stoi(itos):
    # "itos" is integer-to-string (the list itself); "stoi" is string-to-integer, the lookup for encoding.
    # Only real characters go in, from index 2 on. If a '¶' turns up in an article (it does, once), it must
    # become UNK, not a fake article boundary: the specials never come from text.
    return {ch: i for i, ch in enumerate(itos) if i >= len(SPECIALS)}


def encode(text, stoi):
    # Lowercase first, because the vocabulary is lowercase; anything not in it becomes UNK.
    # Lowercasing can lengthen text: 'İ' becomes 'i' plus a combining dot, so it encodes as i□ (458 times).
    return [stoi.get(ch, UNK) for ch in text.lower()]


def decode(ids, itos):
    return "".join(itos[i] for i in ids)


def lowercase_counts(articles):
    # The counts the vocabulary is built from: of the lowercased text, exactly what encode() will see.
    return count_chars(a.lower() for a in articles)


def load_vocab():
    # What later lessons call: the vocabulary of lowercased Simple English Wikipedia, and its lookup.
    # It recounts every time (a few seconds), which is simpler than saving it somewhere.
    itos = build_vocab(lowercase_counts(load_articles()))
    return itos, make_stoi(itos)


if __name__ == "__main__":
    articles = load_articles()
    cased = count_chars(articles)
    lower = lowercase_counts(articles)
    print(f"{len(articles):,} articles, {sum(cased.values()):,} characters, {len(cased):,} distinct characters")

    # repr() shows invisible characters, such as '\n' (new line) and '\xa0' (a space that doesn't break lines).
    print("\nThe 20 most common characters:")
    for ch, n in cased.most_common(20):
        print(f"  {ch!r:6} {n:>12,}")

    # The trade-off. A bigram table (next lesson) has one row and one column per symbol: V × V cells.
    # Each option's V counts the two special symbols too.
    print("\nHow many characters cover how much of the text (V = that many + 2 specials):")
    print(f"  {'option':<40} {'V':>6} {'V × V cells':>14}")
    rows = [("every character, cased", len(cased))]
    for name, counts in (("cased", cased), ("lowercase", lower)):
        for coverage in (0.99, 0.999, 0.9999):
            rows.append((f"{name}, {coverage:.2%} of the text", coverage_size(counts, coverage)))
    for name, size in rows:
        v = size + len(SPECIALS)
        print(f"  {name:<40} {v:>6,} {v * v:>14,}")

    itos = build_vocab(lower)
    stoi = make_stoi(itos)
    print(f"\nThe vocabulary we keep: lowercase, 99.9% of the text, V = {len(itos)}:")
    print("  " + " ".join(f"{i}:{ch!r}" for i, ch in enumerate(itos)))

    # A round trip: an article's opening, wrapped in boundaries the way articles will follow each other.
    text = articles[0][:120]
    ids = [BOUNDARY] + encode(text, stoi) + [BOUNDARY]
    print(f"\nText:    {text!r}")
    print(f"Encoded: {ids}")
    print(f"Decoded: {decode(ids, itos)!r}")

    # What the round trip loses: capitals, and every character outside the vocabulary, which comes back as □.
    # Even '?' is outside: it just missed the 99.9% line.
    text = "Is Tokyo (東京) the capital of Japan?"
    ids = encode(text, stoi)
    print(f"\nText:    {text!r}")
    print(f"Encoded: {ids}")
    print(f"Decoded: {decode(ids, itos)!r}")

    # Where all the '|' come from: tables, left in the text as wiki markup. We keep them; cleaning the text is
    # chapter 6 (#8). For now, the model will simply learn tables too.
    article = next(a for a in articles if "\n|" in a)
    start = article.index("\n|")
    start = article.rfind("\n", 0, max(start - 60, 0)) + 1
    print(f"\nA table inside an article:\n{article[start : start + 200]}")
