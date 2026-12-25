# Pictures for lesson 2.1: writes img/2.1-rules.png and img/2.1-two-texts.png. Drawing only; the lesson itself is
# lessons/ch2/clean_text.py, and the rules are tinylm/clean.py.
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to files, no window
import matplotlib.pyplot as plt

from lessons.ch0.loss import loss
from lessons.ch2.clean_text import smoothed
from tinylm.bigram import count_bigrams, encode_corpus
from tinylm.clean import RULES
from tinylm.data import load_articles
from tinylm.vocab import load_vocab

IMG = Path(__file__).parent.parent / "img"


def rules_picture(raw, removed, raw_counts, clean_counts):
    # Left: how many characters each rule removed. The scale is logarithmic (each grid line is 10 times the one
    # before), or the small rules would be invisible next to the two big ones.
    # Right: the 25 most common raw characters, their share of the text before and after cleaning.
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.4]})
    names = [name for name, _ in RULES][::-1]
    gone = removed[::-1]
    left.barh(names, gone, color="#2f6db3")
    left.set_xscale("log")
    left.set_xlim(1_000, 2e8)
    for y, n in enumerate(gone):
        left.text(n * 1.15, y, f"{n:,}", va="center", fontsize=9)
    left.set_xlabel("characters removed (log scale)")
    left.set_title(f"What each rule removed, of {sum(map(len, raw)):,} characters")

    raw_total, clean_total = sum(raw_counts.values()), sum(clean_counts.values())
    top = [ch for ch, _ in raw_counts.most_common(25)]
    xs = range(len(top))
    before = [raw_counts[ch] / raw_total * 100 for ch in top]
    after = [clean_counts[ch] / clean_total * 100 for ch in top]
    right.bar([x - 0.2 for x in xs], before, width=0.4, label="raw", color="#bbbbbb")
    colors = ["#d62728" if ch == "|" else "#2f6db3" for ch in top]
    right.bar([x + 0.2 for x in xs], after, width=0.4, label="clean", color=colors)
    labels = {" ": "␣", "\n": "↵"}
    right.set_xticks(list(xs), [labels.get(ch, ch) for ch in top], fontsize=11, family="monospace")
    right.set_ylabel("share of all characters, %")
    right.set_title("The 25 most common characters, before and after ('|' in red)")
    right.legend()
    fig.tight_layout()
    fig.savefig(IMG / "2.1-rules.png", dpi=110)


def two_texts_picture(table):
    # The 2 × 2: each model on each text. Bars grouped by text, because only bars on the same text compare.
    fig, ax = plt.subplots(figsize=(7, 4.4))
    texts = ["on the raw text", "on the clean text"]
    for k, (model, color) in enumerate([("raw model", "#bbbbbb"), ("clean model", "#2f6db3")]):
        xs = [i + (k - 0.5) * 0.38 for i in range(2)]
        bars = ax.bar(xs, table[model], width=0.36, color=color, label=model)
        for bar, value in zip(bars, table[model]):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.3f}", ha="center")
    ax.set_xticks(range(2), texts)
    ax.set_ylim(2.4, 2.85)  # not from 0: the differences are a few hundredths
    ax.set_ylabel("loss, nats per symbol (lower is better)")
    ax.set_title("Two bigrams, two texts: compare bars on the same text")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(IMG / "2.1-two-texts.png", dpi=110)


if __name__ == "__main__":
    itos, stoi = load_vocab()
    raw = load_articles()
    text, removed = raw, []
    for _, rule in RULES:
        after = [rule(a) for a in text]
        removed.append(sum(map(len, text)) - sum(map(len, after)))
        text = after
    clean = [c for c in text if c.strip()]  # as load_clean_articles(): articles with nothing left are left out

    raw_counts, clean_counts = Counter(), Counter()
    for a in raw:
        raw_counts.update(a)
    for c in clean:
        clean_counts.update(c)
    IMG.mkdir(exist_ok=True)
    rules_picture(raw, removed, raw_counts, clean_counts)

    N_raw = count_bigrams(encode_corpus(raw, stoi), len(itos))
    N_clean = count_bigrams(encode_corpus(clean, stoi), len(itos))
    P_raw, P_clean = smoothed(N_raw), smoothed(N_clean)
    table = {"raw model": [loss(P_raw, N_raw), loss(P_raw, N_clean)],
             "clean model": [loss(P_clean, N_raw), loss(P_clean, N_clean)]}
    two_texts_picture(table)
    print("Wrote img/2.1-rules.png and img/2.1-two-texts.png")
