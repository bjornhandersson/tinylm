# Watch a model overfit, or settle when its gain is lowered (lesson 2.7): its loss on the text it trains on and on
# unseen text, side by side.
#   uv run tools/watch_overfit.py                     500 neurons on 100,000 characters: the two curves split
#   uv run tools/watch_overfit.py --hidden 20         a small model on the same text: they stay together
#   uv run tools/watch_overfit.py --chars all         the big model on all the text: no split
#   uv run tools/watch_overfit.py --chars all --steps 50000 --lr 1 --lr-end 0.1   lower the gain at 80%: it settles
#   uv run tools/watch_overfit.py --chars all --steps 50000 --lr 1                the same without lowering it
#   uv run tools/watch_overfit.py --png               write the last frame to data/watch_overfit.png, no window
# Training is done first (one to three minutes), then replayed. Lesson 2.7's pictures are this tool's --png frames:
# img/2.7-overfit.png with the defaults, img/2.7-schedule.png with --chars all --steps 50000 --lr 1 --lr-end 0.1.
import argparse
from pathlib import Path

import matplotlib
import numpy as np

from tinylm.bigram import encode_corpus
from tinylm.mlp import loss_on, train
from tinylm.split import load_split
from tinylm.vocab import load_vocab

DATA = Path(__file__).parent.parent / "data"
BIGRAM_UNSEEN = 2.526  # lesson 2.4
MLP_UNSEEN = 1.878  # lesson 2.6


def main():
    parser = argparse.ArgumentParser(description="Watch the loss on the training text and on unseen text.")
    parser.add_argument("--chars", default="100000", help='characters of training text, or "all" (default 100000)')
    parser.add_argument("--hidden", type=int, default=500, help="hidden neurons (default 500)")
    parser.add_argument("--steps", type=int, default=20_000, help="steps of 500 examples (default 20,000)")
    parser.add_argument("--lr", type=float, default=0.3, help="learning rate (default 0.3)")
    parser.add_argument("--lr-end", type=float, help="lower the learning rate to this for the last 20%% of the steps")
    parser.add_argument("--pause", type=float, default=0.1, help="seconds per frame (default 0.1)")
    parser.add_argument("--png", action="store_true", help="write the last frame to data/watch_overfit.png")
    parser.add_argument("--png-step", type=int, help="with --png, the frame of this step instead of the last")
    args = parser.parse_args()
    if args.hidden < 1 or args.steps < 10 or not args.lr > 0 or (args.lr_end is not None and not args.lr_end > 0):
        parser.error("--hidden at least 1, --steps at least 10, learning rates above 0")
    if args.chars != "all" and not (args.chars.isdigit() and int(args.chars) > 1_000):
        parser.error('--chars is a number above 1,000, or "all"')

    if args.png_step is not None and not 0 <= args.png_step <= args.steps:
        parser.error("--png-step from 0 to --steps")
    if args.lr_end is not None and args.lr_end >= args.lr:
        parser.error("--lr-end lowers the learning rate: give one below --lr")

    itos, stoi = load_vocab()
    V = len(itos)
    train_articles, val_articles = load_split()  # lesson 2.4: the same unseen articles as every lesson
    stream, val_stream = encode_corpus(train_articles, stoi), encode_corpus(val_articles, stoi)
    if args.chars != "all":
        stream = stream[: int(args.chars)]
    # Where the losses are measured, the same places every time: all of a small text, or 200,000 random places.
    rng = np.random.default_rng(2)
    train_places = np.arange(8, len(stream)) if len(stream) <= 200_008 else rng.integers(8, len(stream), 200_000)
    val_places = np.random.default_rng(1).integers(8, len(val_stream), 200_000)
    drop = int(0.8 * args.steps)

    def lr(step):
        return args.lr if args.lr_end is None or step < drop else args.lr_end

    show = {0} | set(np.unique(np.geomspace(1, args.steps, 70).astype(int)).tolist()) | {args.png_step or 0}
    if args.lr_end is not None:  # around the drop, closer together, to see what it does
        show |= set(np.linspace(drop, args.steps, 15).astype(int).tolist())
    history = []  # (step, loss on its text, loss on unseen text)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        for step, loss, p in train(stream, V, args.steps, hidden=args.hidden, lr=lr):
            if not np.isfinite(loss):
                parser.error(f"the loss blew up at step {step:,}: the learning rate is too big")
            if step in show:
                history.append((step, loss_on(p, stream, train_places), loss_on(p, val_stream, val_places)))
    print(f"after {args.steps:,} steps: {history[-1][1]:.3f} on its text, {history[-1][2]:.3f} on unseen text")

    if args.png:
        matplotlib.use("Agg")  # draw straight to a file, no window
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 6.5))
    if args.lr_end is None:
        ax.set_xscale("symlog", linthresh=1)  # step 0 fits on the left, then a log scale
        ax.set_xlim(0, args.steps * 1.3)
    else:  # an even scale, so the stretch after the drop is as wide as it is long
        ax.set_xlim(0, args.steps * 1.02)
    every = [x for h in history for x in h[1:]] + [BIGRAM_UNSEEN]
    if args.lr_end is None:
        ax.set_ylim(min(every) - 0.1, min(max(every), 4.6) + 0.1)
    else:  # zoomed in on the end, where the drop is: the start is far above
        end = [x for h in history if h[0] >= drop for x in h[1:]]
        ax.set_ylim(min(every) - 0.05, max([BIGRAM_UNSEEN] + end) + 0.15)
    label_x = 1 if args.lr_end is None else 0.05 * args.steps
    ax.axhline(BIGRAM_UNSEEN, ls="--", color="black")
    ax.text(label_x, BIGRAM_UNSEEN, f"the bigram: {BIGRAM_UNSEEN}", va="bottom")
    ax.axhline(MLP_UNSEEN, ls=":", color="gray")
    ax.text(label_x, MLP_UNSEEN, f"lesson 2.6's model: {MLP_UNSEEN}", va="bottom", color="gray")
    if args.lr_end is not None:
        ax.axvline(drop, color="tab:green", alpha=0.5)
        ax.text(drop, BIGRAM_UNSEEN - 0.15, f"learning rate {args.lr:g} → {args.lr_end:g} ", ha="right",
                color="tab:green")
    ax.set_xlabel("step (log scale)" if args.lr_end is None else "step")
    ax.set_ylabel("loss, nats per symbol")
    ax.text(0.97, 0.95, "lower is better", transform=ax.transAxes, ha="right", va="top", fontsize=15,
            fontweight="bold", color="tab:green")
    ax.grid(alpha=0.3, which="both")
    size = "all the training text" if args.chars == "all" else f"{int(args.chars):,} characters"
    seen, = ax.plot([], [], "o-", color="tab:blue", lw=2, markersize=3, label=f"on the text it trains on ({size})")
    unseen, = ax.plot([], [], "o-", color="tab:orange", lw=2, markersize=3, label="on unseen text")
    ax.legend(loc="lower left" if args.lr_end is None else "upper center")
    shade = []

    def frame(i):
        step, t, v = history[i]
        steps = [h[0] for h in history[: i + 1]]
        seen.set_data(steps, [h[1] for h in history[: i + 1]])
        unseen.set_data(steps, [h[2] for h in history[: i + 1]])
        for s in shade:
            s.remove()
        shade[:] = [ax.fill_between(steps, [h[1] for h in history[: i + 1]], [h[2] for h in history[: i + 1]],
                                    color="tab:red", alpha=0.12)]
        ax.set_title(f"step {step:,}: {t:.3f} on its text, {v:.3f} on unseen text")
        # The takeaway, for this step.
        before = [h for h in history if h[0] <= drop][-1]
        if v - t > 0.3:
            title = f"{args.hidden} neurons on {size}: it memorizes its text, and gets worse on new text"
        elif args.lr_end is not None and step > drop:
            title = (f"Gain lowered at step {drop:,}: unseen loss {before[2]:.3f} → {v:.3f}. The big gain got close"
                     " fast; the small one lets it settle")
        else:
            title = f"{args.hidden} neurons on {size}: its text and new text fall together"
        fig.suptitle(title, fontsize=13)
        return [seen, unseen]

    frame(0)
    fig.tight_layout()
    if args.png:
        frame(len(history) - 1 if args.png_step is None else max(i for i, h in enumerate(history)
                                                                  if h[0] <= args.png_step))
        DATA.mkdir(exist_ok=True)
        fig.savefig(DATA / "watch_overfit.png", dpi=100)
        print(f"wrote {DATA / 'watch_overfit.png'}")
        return

    from matplotlib.animation import FuncAnimation

    # Keep the animation in a variable while the window is open, or Python throws it away and nothing moves.
    animation = FuncAnimation(fig, frame, frames=len(history), interval=args.pause * 1000, repeat=False)  # noqa: F841
    plt.show()  # plays once and stops at the end; returns when you close the window


if __name__ == "__main__":
    main()
