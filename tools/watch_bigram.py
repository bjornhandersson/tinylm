# Watch the bigram's 5,625 knobs learn from text, live (lesson 2.2).
#   uv run tools/watch_bigram.py                      random knobs learn the clean Simple Wikipedia, learning rate 50
#   uv run tools/watch_bigram.py --lr 200             a bigger gain: watch it overshoot
#   uv run tools/watch_bigram.py --rows "e x"         watch other rows of the table (default: after 't' and 'q')
#   uv run tools/watch_bigram.py --text notes.txt     learn from your own text file instead
#   uv run tools/watch_bigram.py --save-knobs data/w.npy      keep the trained knobs...
#   uv run tools/watch_bigram.py --load-knobs data/w.npy      ...and carry on from them later, instead of from random
#   uv run tools/watch_bigram.py --png                write the last frame to data/watch_bigram.png, no window
# Three panels move as the knobs turn: the loss falling toward the counted loss, two rows of the table (what the
# model says comes after a character, against what the counts say), and what the model writes at that step.
# Training takes under a second, so it is done first and then replayed at a pace you can watch: every step at
# first, where the loss falls fastest, then further and further apart.
import argparse
from pathlib import Path

import matplotlib
import numpy as np

from lessons.ch0.sample import babble
from tinylm.clean import load_clean_articles
from tinylm.neural_bigram import pair_counts, softmax, train
from tinylm.vocab import UNK, decode, load_vocab

DATA = Path(__file__).parent.parent / "data"


def shown_steps(steps, frames):
    # Which steps to show: 0, 1, 2, ... at first, then spreading out, about evenly on a log scale, ending on the
    # last step. 'frames' is roughly how many.
    picks = np.unique(np.round(np.geomspace(1, steps, frames)).astype(int))
    return [0] + [int(s) for s in picks]


def sample(P, n=150):
    # Lesson 0.3's babble, from the start of an article, with the same dice every time (seed 0): so when the
    # text changes from one frame to the next, it's the knobs that changed, not the luck.
    return babble(P, np.random.default_rng(0), max_len=n)


def main():
    parser = argparse.ArgumentParser(description="Watch the bigram's knobs learn from text.")
    parser.add_argument("--lr", type=float, default=50, help="learning rate (default 50)")
    parser.add_argument("--steps", type=int, default=3000, help="number of steps (default 3000)")
    parser.add_argument("--seed", type=int, default=0, help="the random start (default 0)")
    parser.add_argument("--rows", default="t q", help='the rows to show, as characters (default "t q")')
    parser.add_argument("--text", help="a text file to learn from (default: the clean Simple English Wikipedia)")
    parser.add_argument("--load-knobs", help="start from knobs saved with --save-knobs, instead of random ones")
    parser.add_argument("--save-knobs", help="save the knobs after the last step to this file (.npy)")
    parser.add_argument("--pause", type=float, default=0.05, help="seconds per frame (default 0.05)")
    parser.add_argument("--frames", type=int, default=200, help="about how many frames to show (default 200)")
    parser.add_argument("--png", action="store_true", help="write the last frame to data/watch_bigram.png")
    parser.add_argument("--png-step", type=int, help="with --png, the frame of this step instead of the last")
    args = parser.parse_args()
    if args.steps < 1 or args.frames < 2 or not args.lr > 0 or (args.png_step is not None and args.png_step < 0):
        parser.error("--steps at least 1, --frames at least 2, --lr above 0, --png-step 0 or more")

    itos, stoi = load_vocab()
    V = len(itos)
    rows = [stoi[ch] for ch in args.rows.split() if ch in stoi]
    if len(rows) != 2:
        parser.error('--rows needs two characters of the vocabulary, with a space between, like "t q"')

    # The text: any text, as a list of strings. A file is one article. It's encoded with the 75 symbols of the
    # Wikipedia vocabulary (lesson 0.1); characters outside it become □.
    if args.text:
        articles = [Path(args.text).read_text(encoding="utf-8", errors="replace")]
        name = Path(args.text).name
    else:
        articles = load_clean_articles()
        name = "the clean Simple English Wikipedia"
    N = pair_counts(articles, stoi, V)
    if N.sum() < 2:  # even an empty file has one pair, ¶ then ¶
        parser.error("that text has no pairs to learn from")
    unknown = N[:, UNK].sum() / N.sum()
    print(f"{name}: {N.sum():,} pairs; {unknown:.1%} of the characters are □ (outside the vocabulary)")

    # What the counts say, and their loss: the line the training heads for. A row that never occurs in the text
    # has no counted probabilities (nothing to divide); it stays at whatever the knobs say.
    rowsum = N.sum(axis=1, keepdims=True)
    counted_P = np.divide(N, rowsum, out=np.zeros_like(N, dtype=float), where=rowsum > 0)
    seen = N > 0
    counted = -(N[seen] * np.log(counted_P[seen])).sum() / N.sum()

    W = np.load(args.load_knobs) if args.load_knobs else None
    show = set(shown_steps(args.steps, args.frames))
    # Keep every step's loss, but the knobs only of the steps to show (10,000 copies of 5,625 numbers is 450 MB).
    history, shown = [], []
    for step, loss, W in train(N, args.lr, args.steps, W=W, seed=args.seed):
        history.append((step, loss))
        if step in show:
            shown.append((step, loss, W))
    print(f"learning rate {args.lr:g}: loss {history[0][1]:.4f} -> {history[-1][1]:.4f} after {args.steps:,} steps;"
          f" the counted loss is {counted:.4f}")
    if args.save_knobs:
        np.save(args.save_knobs, shown[-1][2])
        print(f"saved the knobs to {args.save_knobs}")

    if args.png:
        matplotlib.use("Agg")  # draw straight to a file, no window
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(15, 8.2))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], width_ratios=[1.1, 1])
    loss_ax = fig.add_subplot(grid[0, 0])
    row_axes = [fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])]
    text_ax = fig.add_subplot(grid[1, 0])

    # The loss over the steps, on a log scale for the steps so the fast start and the slow end both show.
    steps = [h[0] for h in history]
    losses = [h[1] for h in history]
    loss_ax.set_xscale("symlog", linthresh=1)
    loss_ax.set_xlim(0, args.steps)
    top = min(max(losses), 3 * max(counted, 1))
    loss_ax.set_ylim(counted - 0.15 * (top - counted) - 0.05, top * 1.05)
    loss_ax.axhline(counted, color="black", ls="--", lw=1.2)
    loss_ax.text(args.steps, counted, f"counted: {counted:.3f}  ", ha="right", va="bottom", fontsize=11)
    loss_ax.text(0.98, 0.95, "lower is better", transform=loss_ax.transAxes, ha="right", va="top",
                 fontsize=18, fontweight="bold", color="tab:green")
    loss_ax.set_xlabel("step")
    loss_ax.set_ylabel("loss, nats per symbol")
    loss_ax.grid(alpha=0.3)
    (loss_curve,) = loss_ax.plot([], [], color="tab:blue", lw=2)
    (loss_dot,) = loss_ax.plot([], [], "o", color="tab:blue")

    # Two rows of the table: the 8 most likely next characters by the counts, learned (blue) against counted (gray).
    bars = []
    for ax, r in zip(row_axes, rows):
        top8 = np.argsort(-counted_P[r])[:8] if rowsum[r, 0] else np.arange(2, 10)
        x = np.arange(8)
        ax.bar(x - 0.2, counted_P[r, top8], width=0.4, color="#bbbbbb", label="counted")
        b = ax.bar(x + 0.2, np.zeros(8), width=0.4, color="tab:blue", label="learned")
        labels = {" ": "␣", "\n": "↵"}
        ax.set_xticks(x, [labels.get(itos[j], itos[j]) for j in top8], fontsize=12, family="monospace")
        ax.set_ylim(0, 1)
        share = rowsum[r, 0] / N.sum()
        ax.set_title(f"after {labels.get(itos[r], itos[r])!r}: what comes next  ({share:.2%} of the pairs)")
        ax.legend(loc="upper right")
        bars.append((b, r, top8))

    text_ax.axis("off")
    text_box = text_ax.text(0, 1, "", va="top", ha="left", family="monospace", fontsize=10, wrap=True)

    def frame(k):
        step, loss, W = shown[k]
        loss_curve.set_data(steps[: step + 1], losses[: step + 1])
        loss_dot.set_data([step], [loss])
        P = softmax(W)
        for b, r, top8 in bars:
            for rect, j in zip(b, top8):
                rect.set_height(P[r, j])
        text = decode(sample(P), itos).replace("\n", "↵")
        lines = [text[i : i + 60] for i in range(0, len(text), 60)]
        text_box.set_text("what the model writes now (same dice every frame):\n\n" + "\n".join(lines))
        fig.suptitle(f"{V * V:,} knobs, nudged every step    learning rate {args.lr:g}    step {step:,}    "
                     f"loss {loss:.4f}    counted {counted:.4f}", fontsize=13)
        return [loss_curve, loss_dot, text_box, *[r for b, _, _ in bars for r in b]]

    frame(0)
    fig.tight_layout()
    if args.png:
        frame(len(shown) - 1 if args.png_step is None else max(k for k, h in enumerate(shown) if h[0] <= args.png_step))
        DATA.mkdir(exist_ok=True)
        fig.savefig(DATA / "watch_bigram.png", dpi=100)
        print(f"wrote {DATA / 'watch_bigram.png'}")
        return

    from matplotlib.animation import FuncAnimation

    # Keep the animation in a variable while the window is open, or Python throws it away and nothing moves.
    animation = FuncAnimation(fig, frame, frames=len(shown), interval=args.pause * 1000, repeat=False)  # noqa: F841
    plt.show()  # plays once and stops on the last step; returns when you close the window


if __name__ == "__main__":
    main()
