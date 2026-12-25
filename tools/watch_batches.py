# Watch batch sizes race to the same loss (lesson 2.3).
#   uv run tools/watch_batches.py                          batches of 100, 1,000 and 10,000, learning rate 50, 8 s each
#   uv run tools/watch_batches.py --batches "1000 100000"  your own batch sizes
#   uv run tools/watch_batches.py --lr 10                  a smaller learning rate: does batch 100 settle lower?
#   uv run tools/watch_batches.py --text notes.txt         race on your own text file
#   uv run tools/watch_batches.py --png                    write the last frame to data/watch_batches.png, no window
# Each batch size trains on its own first, for --seconds of training (only the training steps are on the clock),
# then the race is replayed side by side: the loss on the whole text by seconds, and by steps.
import argparse
from pathlib import Path

import matplotlib
import numpy as np

from lessons.ch2.minibatch import LR, TARGET, first_below, race
from tinylm.bigram import count_bigrams, encode_corpus
from tinylm.clean import load_clean_articles
from tinylm.vocab import load_vocab

DATA = Path(__file__).parent.parent / "data"


def main():
    parser = argparse.ArgumentParser(description="Watch batch sizes race to the same loss.")
    parser.add_argument("--batches", default="100 1000 10000", help='batch sizes (default "100 1000 10000")')
    parser.add_argument("--lr", type=float, default=LR, help=f"learning rate (default {LR})")
    parser.add_argument("--seconds", type=float, default=8, help="seconds of training for each (default 8)")
    parser.add_argument("--text", help="a text file to learn from (default: the clean Simple English Wikipedia)")
    parser.add_argument("--pause", type=float, default=0.05, help="seconds per frame (default 0.05)")
    parser.add_argument("--png", action="store_true", help="write the last frame to data/watch_batches.png")
    args = parser.parse_args()
    try:
        batches = sorted(set(int(b) for b in args.batches.split()))
        assert batches and all(1 <= b <= 1_000_000 for b in batches)
    except (ValueError, AssertionError):
        parser.error('--batches looks like "100 1000 10000": whole numbers from 1 to 1,000,000')
    if not args.lr > 0 or not args.seconds >= 0.1:
        parser.error("--lr above 0, --seconds at least 0.1")

    itos, stoi = load_vocab()
    articles = [Path(args.text).read_text(encoding="utf-8", errors="replace")] if args.text else load_clean_articles()
    stream = encode_corpus(articles, stoi)
    if len(stream) < 3:
        parser.error("that text has no pairs to learn from")
    N = count_bigrams(stream, len(itos))
    # The counted loss, the line every run heads for (lesson 2.2).
    rowsum = N.sum(axis=1, keepdims=True)
    P = np.divide(N, rowsum, out=np.zeros_like(N, dtype=float), where=rowsum > 0)
    counted = -(N[N > 0] * np.log(P[N > 0])).sum() / N.sum()
    # The finish line: a little above the counted loss, by as much as lesson 2.3's 2.55 is above Wikipedia's 2.527.
    target = counted + (TARGET - 2.527)

    runs = {}
    for batch in batches:
        print(f"training batch {batch:,} for {args.seconds:g} s...")
        runs[batch] = race(stream, N, batch, args.seconds, lr=args.lr, min_steps=0)
    for batch, rows in runs.items():
        print(f"  batch {batch:>9,}: {rows[-1][0]:>9,} steps, loss {rows[0][2]:.3f} -> {rows[-1][2]:.3f}")
    print(f"  counted: {counted:.3f}")

    if args.png:
        matplotlib.use("Agg")  # draw straight to a file, no window
    import matplotlib.pyplot as plt

    fig, (by_time, by_step) = plt.subplots(1, 2, figsize=(14, 5.6))
    top = max(r[2] for rows in runs.values() for r in rows[1:]) if any(len(r) > 1 for r in runs.values()) else 5
    for ax in (by_time, by_step):
        ax.axhline(counted, color="black", ls="--", lw=1.2)
        ax.set_ylim(counted - 0.03, min(top, counted + 0.6))  # zoomed in on the end: the start is far above
        ax.set_ylabel("loss on the whole text, nats per symbol")
        ax.grid(alpha=0.3)
        ax.text(0.97, 0.95, "lower is better", transform=ax.transAxes, ha="right", va="top", fontsize=16,
                fontweight="bold", color="tab:green")
    by_time.set_xscale("log")  # the first tenth of a second matters as much as the last seconds
    by_time.set_xlim(0.003, args.seconds)
    by_time.set_xlabel("seconds of training (log scale)")
    by_time.text(0.004, counted, f"counted: {counted:.3f}", va="bottom")
    by_step.set_xscale("log")
    by_step.set_xlim(1, max(rows[-1][0] for rows in runs.values()))
    by_step.set_xlabel("steps (log scale)")
    by_step.set_title("by steps: a bigger batch makes a better step, and a costlier one")
    curves = {}
    for k, batch in enumerate(batches):
        (a,) = by_time.plot([], [], color=f"C{k}", lw=2, label=f"batch {batch:,}")
        (b,) = by_step.plot([], [], color=f"C{k}", lw=2)
        curves[batch] = (a, b)
    by_time.legend(loc="center right")

    # The title says who wins: the first run to get below the target, by the clock.
    hits = {batch: first_below(rows, target) for batch, rows in runs.items()}
    hits = {batch: hit for batch, hit in hits.items() if hit}
    if hits:
        batch, (step, secs, _) = min(hits.items(), key=lambda item: item[1][1])
        takeaway = (f"Batch {batch:,} gets below {target:.3f} first: after {secs:.1f} s of training ({step:,} steps)."
                    f"  Same model, same learning rate ({args.lr:g}).")
    else:
        takeaway = f"No batch size gets below {target:.3f} in {args.seconds:g} s at learning rate {args.lr:g}."
    print(takeaway)
    frames = np.geomspace(0.003, args.seconds, 160)  # even steps on the log scale: slow at first, then faster

    def frame(t):
        # Every run, up to t seconds of its training.
        best = None
        for batch, rows in runs.items():
            seen = [r for r in rows if r[1] <= t] or rows[:1]  # at least the random start
            curves[batch][0].set_data([max(r[1], 0.003) for r in seen], [r[2] for r in seen])
            curves[batch][1].set_data([max(r[0], 1) for r in seen], [r[2] for r in seen])
            if best is None or seen[-1][2] < best[1]:
                best = (batch, seen[-1][2])
        by_time.set_title(f"after {t:.1f} s: batch {best[0]:,} leads, at {best[1]:.3f}")
        fig.suptitle(takeaway, fontsize=13)
        return [c for pair in curves.values() for c in pair]

    frame(0)
    fig.tight_layout()
    if args.png:
        frame(frames[-1])
        DATA.mkdir(exist_ok=True)
        fig.savefig(DATA / "watch_batches.png", dpi=100)
        print(f"wrote {DATA / 'watch_batches.png'}")
        return

    from matplotlib.animation import FuncAnimation

    # Keep the animation in a variable while the window is open, or Python throws it away and nothing moves.
    animation = FuncAnimation(fig, frame, frames=frames, interval=args.pause * 1000, repeat=False)  # noqa: F841
    plt.show()  # plays once and stops at the end; returns when you close the window


if __name__ == "__main__":
    main()
