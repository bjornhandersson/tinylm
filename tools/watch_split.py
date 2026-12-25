# Watch the gap between seen and unseen text close as the training text grows (lesson 2.4).
#   uv run tools/watch_split.py                     the clean Simple Wikipedia, split as every lesson splits it
#   uv run tools/watch_split.py --seed 1            another 10% set aside: at full size the gap can change sign
#   uv run tools/watch_split.py --text notes.txt    your own text; its blank lines separate its "articles"
#   uv run tools/watch_split.py --png               write the last frame to data/watch_split.png, no window
# The bigram is counted on the first 1,000 symbols of the training text, then more and more, up to all of it. Each
# time it's measured on the text it was counted from (seen) and on the validation text (unseen). The counting is
# done first, then replayed. Lesson 2.4's picture, img/2.4-gap.png, is this tool's --png frame.
import argparse
import re
from pathlib import Path

import matplotlib
import numpy as np

from lessons.ch2.validation import gap
from tinylm.bigram import count_bigrams, encode_corpus
from tinylm.clean import load_clean_articles
from tinylm.split import split
from tinylm.vocab import load_vocab

DATA = Path(__file__).parent.parent / "data"


def main():
    parser = argparse.ArgumentParser(description="Watch the seen-vs-unseen gap close as the training text grows.")
    parser.add_argument("--text", help="a text file; blank lines separate its articles (default: the clean Simple "
                        "English Wikipedia)")
    parser.add_argument("--val-fraction", type=float, default=0.1, help="share of articles set aside (default 0.1)")
    parser.add_argument("--seed", type=int, default=0, help="which articles are set aside (default 0, as the lessons)")
    parser.add_argument("--pause", type=float, default=0.15, help="seconds per frame (default 0.15)")
    parser.add_argument("--png", action="store_true", help="write the last frame to data/watch_split.png")
    args = parser.parse_args()
    if not 0 < args.val_fraction < 1:
        parser.error("--val-fraction between 0 and 1")

    itos, stoi = load_vocab()
    if args.text:
        # A file has no articles, so a blank line ends one. Characters outside the vocabulary become □.
        if not Path(args.text).is_file():
            parser.error(f"no file {args.text}")
        text = Path(args.text).read_text(encoding="utf-8", errors="replace")
        articles = [a for a in re.split(r"\n\s*\n", text) if a.strip()]
        name = Path(args.text).name
    else:
        articles = load_clean_articles()
        name = "the clean Simple English Wikipedia"
    train, val = split(articles, args.val_fraction, args.seed)
    if not train or not val:
        more = ", or give the text more blank lines" if args.text else ""
        parser.error(f"with --val-fraction {args.val_fraction:g}, {len(articles):,} articles leave a part empty: "
                     f"change --val-fraction{more}")
    stream = encode_corpus(train, stoi)
    N_val = count_bigrams(encode_corpus(val, stoi), len(itos))
    print(f"{name}: {len(train):,} articles to count from ({len(stream):,} symbols), {len(val):,} set aside")

    # Training sizes from 1,000 symbols (or less, for a small text) to all of them, evenly on a log scale.
    sizes = np.unique(np.geomspace(min(1_000, len(stream)), len(stream), 40).astype(int))
    rows = gap(stream, N_val, sizes)
    n, seen, unseen = (np.array(c) for c in zip(*rows))
    for i in sorted({0, len(rows) // 2, len(rows) - 1}):
        print(f"  counted on {n[i]:>13,} symbols: seen {seen[i]:.3f}, unseen {unseen[i]:.3f}")

    if args.png:
        matplotlib.use("Agg")  # draw straight to a file, no window
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_xscale("log")  # from a thousand symbols to hundreds of millions: each step across is ten times more
    ax.set_xlim(n[0], n[-1] * 1.5)
    ax.set_ylim(min(seen.min(), unseen.min()) - 0.05, max(seen.max(), unseen.max()) + 0.1)
    ax.set_xlabel("symbols of training text the bigram was counted from (log scale)")
    ax.set_ylabel("loss, nats per symbol")
    ax.text(0.97, 0.95, "lower is better", transform=ax.transAxes, ha="right", va="top", fontsize=15,
            fontweight="bold", color="tab:green")
    ax.grid(alpha=0.3, which="both")
    seen_line, = ax.plot([], [], "o-", color="tab:blue", label="seen: the text it was counted from")
    unseen_line, = ax.plot([], [], "o-", color="tab:orange", label="unseen: the validation text")
    ax.legend(loc="lower left")
    fig.suptitle("Measured on its own text, the bigram looks better than it is, until there's enough text",
                 fontsize=13)
    shade = []

    def frame(i):
        seen_line.set_data(n[: i + 1], seen[: i + 1])
        unseen_line.set_data(n[: i + 1], unseen[: i + 1])
        for s in shade:
            s.remove()
        shade[:] = [ax.fill_between(n[: i + 1], seen[: i + 1], unseen[: i + 1], color="tab:red", alpha=0.15)]
        ax.set_title(f"counted on {n[i]:,} symbols: {seen[i]:.3f} on its own text, {unseen[i]:.3f} on new text "
                     f"(gap {unseen[i] - seen[i]:+.3f})")
        return [seen_line, unseen_line]

    frame(0)
    fig.tight_layout()
    if args.png:
        frame(len(rows) - 1)
        DATA.mkdir(exist_ok=True)
        fig.savefig(DATA / "watch_split.png", dpi=100)
        print(f"wrote {DATA / 'watch_split.png'}")
        return

    from matplotlib.animation import FuncAnimation

    # Keep the animation in a variable while the window is open, or Python throws it away and nothing moves.
    animation = FuncAnimation(fig, frame, frames=len(rows), interval=args.pause * 1000, repeat=False)  # noqa: F841
    plt.show()  # plays once and stops at the end; returns when you close the window


if __name__ == "__main__":
    main()
