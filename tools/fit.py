# Fit a line by gradient descent, with your own learning rate, steps and points (lesson 1.4).
#   uv run tools/fit.py                                 lesson 1.4's points, learning rate 0.1, 50 steps
#   uv run tools/fit.py --lr 0.25 --steps 30            try your own gain: where does it start to overshoot?
#   uv run tools/fit.py --points "0,1 1,3 2,4 3,8"      your own points, as x,y pairs
#   uv run tools/fit.py --live --lr 0.28                watch it train, step by step, in a window
# Prints the training table and saves the loss curve, the knobs over the steps and the fitted line to data/fit.png
# (with --live, it shows them moving in a window instead).
import argparse
import math
from pathlib import Path

import matplotlib

from lessons.ch1.fit_line import POINTS, show_rows, train

DATA = Path(__file__).parent.parent / "data"


def parse_points(text):
    # "0,1 1,3 2,5" -> [(0.0, 1.0), (1.0, 3.0), (2.0, 5.0)]
    return [tuple(float(n) for n in pair.split(",")) for pair in text.split()]


def main():
    parser = argparse.ArgumentParser(description="Fit a line by gradient descent.")
    parser.add_argument("--lr", type=float, default=0.1, help="learning rate, the gain (default 0.1)")
    parser.add_argument("--steps", type=int, default=50, help="number of steps (default 50)")
    parser.add_argument("--points", help='x,y pairs, like "0,1 1,3 2,5" (default: lesson 1.4\'s, on y = 2x + 1)')
    parser.add_argument("--live", action="store_true", help="animate the training in a window, step by step")
    parser.add_argument("--pause", type=float, default=0.15, help="seconds per step with --live (default 0.15)")
    args = parser.parse_args()
    try:
        points = parse_points(args.points) if args.points else POINTS
        assert all(len(p) == 2 and all(math.isfinite(n) for n in p) for p in points) and len(points) >= 2
    except (ValueError, AssertionError):
        parser.error('points look like "0,1 1,3 2,5": at least two x,y pairs, separated by spaces')
    if args.steps < 1:
        parser.error("--steps must be at least 1")
    if not args.lr > 0:
        parser.error("--lr must be above 0 (a negative one turns the knobs uphill)")

    history = train(points, args.lr, args.steps)
    if not history:
        parser.error("these points are too big to compute a loss for")
    print(f"Fitting y = w·x + b to {len(points)} points, learning rate {args.lr:g}, {args.steps} steps\n")
    # About ten rows, spread over the run, always with the first and the last.
    last = history[-1][0]
    show_rows(history, {0, 1, 2, 3, last} | set(range(0, last + 1, max(1, last // 8))))
    if last < args.steps:
        # train() stopped early: the loss blew up. The limit depends on the points: the bigger the x values, the
        # steeper the loss bowl (its curvature along w is 2 × mean(x²)), and the smaller the steps must be.
        print(f"\nThe loss blew up at step {last + 1}: learning rate {args.lr:g} is too high for these points. "
              "Try a smaller one.")
    _, w, b, _, _, L = history[-1]
    lowest = min(row[5] for row in history)
    if last == args.steps and L > 1.01 * lowest:
        # Below the limit the loss falls every step, so if it rises, every step is overshooting by more than the
        # last (unstable), just not fast enough to blow up within these steps. "By more than 1%": once the loss has
        # settled, rounding makes it wobble in its last digits, and that is not a rise.
        print(f"\nThe loss grew from its lowest, {lowest:.4g}, to {L:.4g}: learning rate {args.lr:g} overshoots "
              "more every step. Try a smaller one.")
    line = f"y = {w:.4g}·x {'+' if b >= 0 else '-'} {abs(b):.4g}"
    print(f"\nline: {line},  loss {L:.4g}")

    if args.live:
        import matplotlib.pyplot as plt  # the default backend: a real window

        # Keep the animation in a variable while the window is open: if nothing holds on to it, Python throws it
        # away and nothing moves.
        animation = live(history, points, args.lr, args.pause)
        plt.show()  # plays the steps once and stops on the last one; returns when you close the window
        return

    matplotlib.use("Agg")  # draw straight to a file, no window
    import matplotlib.pyplot as plt

    DATA.mkdir(exist_ok=True)
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(15, 4.2))
    left.plot([row[0] for row in history], [row[5] for row in history], color="tab:blue")
    if lowest > 0:
        left.set_yscale("log")  # a loss of exactly 0 (points that fit perfectly from the start) can't go on a log scale
    left.set_xlabel("step")
    left.set_ylabel("loss (log scale)" if lowest > 0 else "loss")
    left.set_title(f"loss, learning rate {args.lr:g}")
    left.grid(alpha=0.3)
    # w over the steps: the step response. The loss adds up squares, so it can fall smoothly while w swings
    # back and forth past its target; only this panel shows the overshoot.
    middle.plot([row[0] for row in history], [row[1] for row in history], color="tab:green", label="w")
    middle.plot([row[0] for row in history], [row[2] for row in history], color="tab:orange", label="b")
    middle.set_xlabel("step")
    middle.set_title("the knobs, step by step")
    middle.legend()
    middle.grid(alpha=0.3)
    xs = [x for x, _ in points]
    right.scatter(xs, [y for _, y in points], color="black", zorder=3, label="points")
    lo, hi = min(xs), max(xs)
    right.plot([lo, hi], [w * lo + b, w * hi + b], color="tab:red", label=line)
    right.set_xlabel("x")
    right.set_ylabel("y")
    right.set_title(f"the line after step {last}")
    right.legend()
    right.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(DATA / "fit.png", dpi=120)
    print(f"wrote {DATA / 'fit.png'}")


def live(history, points, lr, pause):
    # The training replayed as an animation, one frame per step: the line swinging into place, the knobs' step
    # response growing, and the loss curve. The steps were already computed by train(); this only shows them,
    # one at a time, so you can watch what the tables say: 0.1 walks in, 0.28 overshoots back and forth and
    # settles, 0.32 flies off.
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    steps = [row[0] for row in history]
    ws, bs, losses = [row[1] for row in history], [row[2] for row in history], [row[5] for row in history]
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(15, 4.6))

    # Left: the points, and the line of the current step. The axes stay put, so a line that runs away leaves.
    xs, ys = [x for x, _ in points], [y for _, y in points]
    left.scatter(xs, ys, color="black", zorder=3)
    pad_x, pad_y = 0.2 * (max(xs) - min(xs)) + 0.5, 0.3 * (max(ys) - min(ys)) + 1
    left.set_xlim(min(xs) - pad_x, max(xs) + pad_x)
    left.set_ylim(min(ys) - pad_y, max(ys) + pad_y)
    left.set_xlabel("x")
    left.set_ylabel("y")
    left.grid(alpha=0.3)
    (fit,) = left.plot([], [], color="tab:red", lw=2)
    ends = [min(xs) - pad_x, max(xs) + pad_x]

    # Middle: the knobs, step by step. If the run blows up, the axes keep the first few steps' range, so you see
    # the knobs leave it rather than everything squashed flat.
    middle.set_xlim(0, max(steps[-1], 1))
    blew_up = losses[-1] > 1.01 * min(losses)
    shown = ws[:4] + bs[:4] if blew_up else ws + bs
    span = max(shown) - min(shown) or 1
    middle.set_ylim(min(shown) - 0.3 * span, max(shown) + 0.3 * span)
    middle.set_xlabel("step")
    middle.set_title("the knobs, step by step")
    middle.grid(alpha=0.3)
    (w_curve,) = middle.plot([], [], color="tab:green", marker=".", label="w")
    (b_curve,) = middle.plot([], [], color="tab:orange", marker=".", label="b")
    middle.legend(loc="upper right")

    # Right: the loss, on a log scale (if it never hits exactly 0), with room for the whole run.
    right.set_xlim(0, max(steps[-1], 1))
    if min(losses) > 0:
        right.set_yscale("log")
        right.set_ylim(min(losses) / 2, max(losses) * 2)
    else:
        right.set_ylim(0, max(losses) * 1.1 or 1)
    right.set_xlabel("step")
    right.set_title("the loss")
    right.grid(alpha=0.3)
    (loss_curve,) = right.plot([], [], color="tab:blue", marker=".")

    def frame(i):
        # Draw step i: the line with this step's knobs, and both curves up to this step.
        w, b = ws[i], bs[i]
        fit.set_data(ends, [w * x + b for x in ends])
        w_curve.set_data(steps[: i + 1], ws[: i + 1])
        b_curve.set_data(steps[: i + 1], bs[: i + 1])
        loss_curve.set_data(steps[: i + 1], losses[: i + 1])
        fig.suptitle(f"learning rate {lr:g}    step {steps[i]}    w = {w:.3f}    b = {b:.3f}    loss = {losses[i]:.4g}")
        return fit, w_curve, b_curve, loss_curve

    frame(0)  # draw step 0 first, title included, so the layout below leaves room for the title
    fig.tight_layout()
    return FuncAnimation(fig, frame, frames=len(history), interval=pause * 1000, repeat=False)


if __name__ == "__main__":
    main()
