# Watch the 75 characters find their places, live (lesson 2.5).
#   uv run tools/watch_embedding.py                  2 numbers per character, learned from the clean Simple Wikipedia
#   uv run tools/watch_embedding.py --seed 1         another random start: the picture turns or flips, the groups stay
#   uv run tools/watch_embedding.py --text notes.txt your own text; blank lines separate its "articles"
#   uv run tools/watch_embedding.py --png            write the last frame to data/watch_embedding.png, no window
#   uv run tools/watch_embedding.py --png --png-step 0   the random start instead
# Each character is drawn at its 2 numbers. They start as a random cloud; as the model learns, characters that are
# followed by alike characters drift together. Right: the loss on the unseen validation text. Training takes a few
# seconds; it's done first, then replayed. Lesson 2.5's pictures, img/2.5-start.png and img/2.5-embedding.png, are
# this tool's --png frames at step 0 and at the end.
import argparse
import re
from pathlib import Path

import matplotlib
import numpy as np

from lessons.ch0.loss import loss
from lessons.ch2.embedding import BIGRAM_UNSEEN, CONSONANTS, DIGITS, LR, STEPS, VOWELS, clustered, table, train
from tinylm.bigram import count_bigrams, encode_corpus
from tinylm.clean import load_clean_articles
from tinylm.neural_bigram import softmax
from tinylm.split import split
from tinylm.vocab import load_vocab

DATA = Path(__file__).parent.parent / "data"


def colour(ch):
    # Vowels, consonants, digits, spaces and the article boundary, everything else.
    if ch in VOWELS:
        return "tab:red"
    if ch.isdigit():
        return "tab:green"
    if ch in CONSONANTS:
        return "tab:blue"
    if ch in " \n¶":
        return "black"
    return "tab:gray"  # punctuation, and accented letters like é


def label(ch):
    return {" ": "␣", "\n": "↵"}.get(ch, ch)


def main():
    parser = argparse.ArgumentParser(description="Watch the characters' 2 numbers each find their place.")
    parser.add_argument("--steps", type=int, default=STEPS, help=f"steps of gradient descent (default {STEPS})")
    parser.add_argument("--lr", type=float, default=LR, help=f"learning rate (default {LR})")
    parser.add_argument("--seed", type=int, default=0, help="the random start (default 0)")
    parser.add_argument("--text", help="a text file; blank lines separate its articles (default: the clean Simple "
                        "English Wikipedia)")
    parser.add_argument("--pause", type=float, default=0.05, help="seconds per frame (default 0.05)")
    parser.add_argument("--png", action="store_true", help="write the last frame to data/watch_embedding.png")
    parser.add_argument("--png-step", type=int, help="with --png, the frame of this step instead of the last")
    args = parser.parse_args()
    if args.steps < 1 or not args.lr > 0 or (args.png_step is not None and not 0 <= args.png_step <= args.steps):
        parser.error("--steps at least 1, --lr above 0, --png-step from 0 to --steps")

    itos, stoi = load_vocab()
    V = len(itos)
    if args.text:
        if not Path(args.text).is_file():
            parser.error(f"no file {args.text}")
        text = Path(args.text).read_text(encoding="utf-8", errors="replace")
        articles = [a for a in re.split(r"\n\s*\n", text) if a.strip()]
    else:
        articles = load_clean_articles()
    train_articles, val_articles = split(articles)  # lesson 2.4's split: learn from 90%, measure on the rest
    if not train_articles or not val_articles:
        parser.error(f"{len(articles)} articles leave nothing to set aside: lesson 2.4's split keeps 10% of them, "
                     "so the text needs at least 6 (blank lines between them)")
    N = count_bigrams(encode_corpus(train_articles, stoi), V)
    N_val = count_bigrams(encode_corpus(val_articles, stoi), V)

    # The steps to show: every one at first, where things move fastest, then further and further apart.
    show = {0} | set(np.unique(np.geomspace(1, args.steps, 150).astype(int)).tolist()) | {args.png_step or 0}
    history = []  # (step, unseen loss, the 75 × 2 numbers)
    for step, L, C, U, b in train(N, lr=args.lr, steps=args.steps, seed=args.seed):
        if not np.isfinite(L) or not np.isfinite(C).all():
            parser.error(f"the numbers blew up at step {step:,}: the learning rate {args.lr:g} is too big")
        if step in show:
            history.append((step, loss(softmax(table(C, U, b)), N_val), C.copy()))
    step, unseen, C = history[-1]
    vowels, digits = clustered(C, itos, VOWELS), clustered(C, itos, DIGITS)
    print(f"after {step:,} step{'s' * (step != 1)}: unseen loss {unseen:.3f}; vowels {1 / vowels:.1f} times closer"
          f" to each other than to the consonants, digits {1 / digits:.1f} times")

    if args.png:
        matplotlib.use("Agg")  # draw straight to a file, no window
    import matplotlib.pyplot as plt

    fig, (ax, loss_ax) = plt.subplots(1, 2, figsize=(15, 7.5), gridspec_kw={"width_ratios": [1.3, 1]})
    # One frame for the whole film, so the characters move and the paper doesn't.
    every = np.concatenate([h[2] for h in history])
    pad = 0.3
    ax.set_xlim(every[:, 0].min() - pad, every[:, 0].max() + pad)
    ax.set_ylim(every[:, 1].min() - pad, every[:, 1].max() + pad)
    ax.set_xlabel("first number")
    ax.set_ylabel("second number")
    ax.grid(alpha=0.3)
    texts = [ax.text(0, 0, label(ch), color=colour(ch), fontsize=13, ha="center", va="center", fontweight="bold")
             for ch in itos]
    for name, c in [("vowels", "tab:red"), ("consonants (a-z)", "tab:blue"), ("digits", "tab:green"),
                    ("space, new line, ¶", "black"), ("everything else", "tab:gray")]:
        ax.plot([], [], "s", color=c, label=name)
    ax.legend(loc="best", fontsize=9, framealpha=0.6)  # "best": wherever it covers the fewest characters
    ax.text(0.99, 0.01, "the directions mean nothing: read the groups", transform=ax.transAxes, ha="right",
            fontsize=9, color="gray")

    loss_ax.set_xscale("symlog", linthresh=1)  # step 0 fits on the left, then a log scale
    loss_ax.set_xlim(0, args.steps * 1.3)
    lows = [h[1] for h in history] + ([] if args.text else [BIGRAM_UNSEEN])
    loss_ax.set_ylim(min(lows) - 0.1, max(lows) + 0.1)
    if not args.text:  # the bigram's number is for the Wikipedia text only
        loss_ax.axhline(BIGRAM_UNSEEN, ls="--", color="black")
        loss_ax.text(1, BIGRAM_UNSEEN, f"the bigram, 5,625 knobs: {BIGRAM_UNSEEN}\n"
                     "(the gap above it: the price of the squeeze)", va="bottom")
    loss_ax.set_xlabel("step (log scale)")
    loss_ax.set_ylabel("loss on the unseen validation text, nats per symbol")
    loss_ax.text(0.97, 0.95, "lower is better", transform=loss_ax.transAxes, ha="right", va="top", fontsize=15,
                 fontweight="bold", color="tab:green")
    loss_ax.grid(alpha=0.3, which="both")
    curve, = loss_ax.plot([], [], "o-", color="tab:orange", lw=2, markersize=3,
                          label="2 numbers per character, 375 knobs")
    loss_ax.legend(loc="center right")

    def frame(i):
        step, unseen, C = history[i]
        for t, (x, y) in zip(texts, C):
            t.set_position((x, y))
        curve.set_data([h[0] for h in history[: i + 1]], [h[1] for h in history[: i + 1]])
        ax.set_title(f"step {step:,}: vowels {1 / clustered(C, itos, VOWELS):.1f}× closer together than to the "
                     f"consonants, digits {1 / clustered(C, itos, DIGITS):.1f}×")
        loss_ax.set_title(f"after {step:,} step{'s' * (step != 1)}: {unseen:.3f} on unseen text")
        return texts + [curve]

    fig.suptitle("Nobody told it which characters are vowels: 2 learned numbers each, and alike characters end up "
                 "together", fontsize=13)
    frame(0)
    fig.tight_layout()
    if args.png:
        frame(len(history) - 1 if args.png_step is None else max(i for i, h in enumerate(history)
                                                                  if h[0] <= args.png_step))
        DATA.mkdir(exist_ok=True)
        fig.savefig(DATA / "watch_embedding.png", dpi=100)
        print(f"wrote {DATA / 'watch_embedding.png'}")
        return

    from matplotlib.animation import FuncAnimation

    # Keep the animation in a variable while the window is open, or Python throws it away and nothing moves.
    animation = FuncAnimation(fig, frame, frames=len(history), interval=args.pause * 1000, repeat=False)  # noqa: F841
    plt.show()  # plays once and stops at the end; returns when you close the window


if __name__ == "__main__":
    main()
