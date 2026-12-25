# Watch the MLP of lesson 2.6 learn: its loss on unseen text falls below the bigram's, and what it writes turns from
# soup into bits of words.
#   uv run tools/watch_mlp.py                       8 characters back, 20,000 steps (about a minute)
#   uv run tools/watch_mlp.py --context 3           fewer characters back: where does it stop?
#   uv run tools/watch_mlp.py --text notes.txt      your own text; blank lines separate its "articles"
#   uv run tools/watch_mlp.py --save data/my.npz    keep the trained model (never data/mlp.npz: that's lesson 2.6's)
#   uv run tools/watch_mlp.py --png                 write the last frame to data/watch_mlp.png, no window
#   uv run tools/watch_mlp.py --png --png-step 300  an early frame instead
# Training is done first, then replayed. Lesson 2.6's pictures, img/2.6-start.png and img/2.6-training.png, are this
# tool's --png frames with --steps 50000, at step 300 and at the end.
import argparse
import re
import textwrap
from pathlib import Path

import matplotlib
import numpy as np

from tinylm.bigram import encode_corpus
from tinylm.clean import load_clean_articles
from tinylm.mlp import SAVED, loss_on, next_probs, save, train
from tinylm.split import split
from tinylm.vocab import decode, load_vocab
from tools.complete import complete

DATA = Path(__file__).parent.parent / "data"
BIGRAM_UNSEEN = 2.526  # lesson 2.4: the bigram on the unseen Wikipedia articles
PROMPT = "The history of"


def main():
    parser = argparse.ArgumentParser(description="Watch the MLP learn, and what it writes at each step.")
    parser.add_argument("--context", type=int, default=8, help="characters back (default 8)")
    parser.add_argument("--steps", type=int, default=20_000, help="steps of 500 examples (default 20,000)")
    parser.add_argument("--lr", type=float, default=0.3, help="learning rate (default 0.3)")
    parser.add_argument("--text", help="a text file; blank lines separate its articles (default: the clean Simple "
                        "English Wikipedia)")
    parser.add_argument("--save", help="save the trained model to this file (.npz)")
    parser.add_argument("--pause", type=float, default=0.1, help="seconds per frame (default 0.1)")
    parser.add_argument("--png", action="store_true", help="write the last frame to data/watch_mlp.png")
    parser.add_argument("--png-step", type=int, help="with --png, the frame of this step instead of the last")
    args = parser.parse_args()
    if args.context < 1 or args.steps < 1 or not args.lr > 0:
        parser.error("--context and --steps at least 1, --lr above 0")
    if args.png_step is not None and not 0 <= args.png_step <= args.steps:
        parser.error("--png-step from 0 to --steps")
    if args.save and not args.save.endswith(".npz"):
        args.save += ".npz"  # np.savez adds it anyway: check the name it will really write
    if args.save and (Path(args.save).resolve() == SAVED.resolve()
                      or (Path(args.save).exists() and SAVED.exists() and Path(args.save).samefile(SAVED))):
        parser.error(f"{SAVED} is lesson 2.6's model (tools/complete.py --model mlp uses it): save under another name")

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
    stream, val_stream = encode_corpus(train_articles, stoi), encode_corpus(val_articles, stoi)
    if len(stream) <= args.context or len(val_stream) <= args.context:
        parser.error("the text is too short for that many characters back")
    # The loss on the same (up to) 200,000 random places of the validation text at every shown step.
    places = np.random.default_rng(1).integers(args.context, len(val_stream), min(200_000, len(val_stream)))

    # The steps to show: every few at first, where it learns fastest, then further and further apart.
    show = {0} | set(np.unique(np.geomspace(1, args.steps, 80).astype(int)).tolist()) | {args.png_step or 0}
    history = []  # (step, unseen loss, what it writes)
    for step, loss, p in train(stream, V, args.steps, context=args.context, lr=args.lr):
        if not np.isfinite(loss):
            parser.error(f"the loss blew up at step {step:,}: the learning rate {args.lr:g} is too big")
        if step in show:
            # The same beginning and the same dice at every step, so when the text changes, the model changed.
            dice = np.random.default_rng(0)
            seen, more = complete(PROMPT, stoi, lambda ids, p=p: next_probs(p, ids), dice, 400, 1.0)
            history.append((step, loss_on(p, val_stream, places), decode(seen, itos), decode(more, itos)))
    print(f"after {args.steps:,} steps: {history[-1][1]:.3f} on unseen text")
    if args.save:
        save(p, Path(args.save))
        print(f"saved the model to {args.save}")

    if args.png:
        matplotlib.use("Agg")  # draw straight to a file, no window
    import matplotlib.pyplot as plt

    fig, (ax, text_ax) = plt.subplots(1, 2, figsize=(15, 6.5), gridspec_kw={"width_ratios": [1, 1.1]})
    ax.set_xscale("symlog", linthresh=1)  # step 0 fits on the left, then a log scale
    ax.set_xlim(0, args.steps * 1.3)
    lows = [h[1] for h in history] + ([] if args.text else [BIGRAM_UNSEEN])
    ax.set_ylim(min(lows) - 0.1, min(max(lows), 4.6) + 0.1)
    if not args.text:  # the bigram's number is for the Wikipedia text only
        ax.axhline(BIGRAM_UNSEEN, ls="--", color="black")
        ax.text(1, BIGRAM_UNSEEN, f"the bigram, 1 character back: {BIGRAM_UNSEEN}", va="bottom")
    ax.set_xlabel("step (log scale)")
    ax.set_ylabel("loss on the unseen validation text, nats per symbol")
    ax.text(0.97, 0.95, "lower is better", transform=ax.transAxes, ha="right", va="top", fontsize=15,
            fontweight="bold", color="tab:green")
    ax.grid(alpha=0.3, which="both")
    curve, = ax.plot([], [], "o-", color="tab:purple", lw=2, markersize=3,
                     label=f"the MLP, {args.context} character{'s' * (args.context != 1)} back")
    ax.legend(loc="center right")
    text_ax.axis("off")
    writing = text_ax.text(0, 1, "", va="top", family="monospace", fontsize=13, linespacing=1.5,
                           transform=text_ax.transAxes)

    def frame(i):
        step, unseen, seen, more = history[i]
        curve.set_data([h[0] for h in history[: i + 1]], [h[1] for h in history[: i + 1]])
        ax.set_title(f"after {step:,} steps: {unseen:.3f} on unseen text")
        text_ax.set_title(f"what it writes after \"{PROMPT}\" at step {step:,} (seed 0)")
        lines = textwrap.wrap((seen + more).replace("\n", "↵"), 52)
        writing.set_text("\n".join(lines))
        # The takeaway, for this step: above or below the bigram's line.
        if args.text:
            title = f"{args.context} characters back, step {step:,}: {unseen:.3f} on unseen text"
        elif unseen < BIGRAM_UNSEEN:
            title = (f"{args.context} characters back, step {step:,}: {BIGRAM_UNSEEN - unseen:.2f} below the bigram,"
                     " and bits of words show")
        else:
            title = f"{args.context} characters back, step {step:,}: still above the bigram's line, and still soup"
        fig.suptitle(title, fontsize=13)
        return [curve, writing]

    frame(0)
    fig.tight_layout()
    if args.png:
        frame(len(history) - 1 if args.png_step is None else max(i for i, h in enumerate(history)
                                                                  if h[0] <= args.png_step))
        DATA.mkdir(exist_ok=True)
        fig.savefig(DATA / "watch_mlp.png", dpi=100)
        print(f"wrote {DATA / 'watch_mlp.png'}")
        return

    from matplotlib.animation import FuncAnimation

    # Keep the animation in a variable while the window is open, or Python throws it away and nothing moves.
    animation = FuncAnimation(fig, frame, frames=len(history), interval=args.pause * 1000, repeat=False)  # noqa: F841
    plt.show()  # plays once and stops at the end; returns when you close the window


if __name__ == "__main__":
    main()
