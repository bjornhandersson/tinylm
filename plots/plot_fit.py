# Pictures for lesson 1.4: writes img/1.4-line-fit.png and img/1.4-learning-rate.png. Drawing only; the lesson
# itself is fit_line.py.
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to files, no window
import matplotlib.pyplot as plt
import numpy as np

from lessons.ch1.fit_line import POINTS, train

IMG = Path(__file__).parent.parent / "img"
RATES = [(0.01, "crawls", "tab:gray"), (0.1, "good", "tab:green"), (0.28, "overshoots", "tab:orange"),
         (0.32, "unstable", "tab:red")]


def line_fit():
    # Left: the points and the line after a few of the 50 steps. Right: the loss falling, on a log scale.
    history = train(POINTS, 0.1, 50)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    xs = np.array([x for x, _ in POINTS])
    left.scatter(xs, [y for _, y in POINTS], color="black", zorder=3, label="points (on y = 2x + 1)")
    for step, alpha in [(0, 0.25), (1, 0.45), (2, 0.65), (5, 0.85), (50, 1.0)]:
        _, w, b, _, _, L = history[step]
        left.plot(xs, w * xs + b, color="tab:blue", alpha=alpha, label=f"step {step}: y = {w:.2f}x + {b:.2f}")
    left.set_xlabel("x")
    left.set_ylabel("y")
    left.set_title("the line, turned into place step by step")
    left.legend(fontsize=8)
    left.grid(alpha=0.3)
    right.plot([row[0] for row in history], [row[5] for row in history], color="tab:blue", marker=".")
    right.set_yscale("log")
    right.set_xlabel("step")
    right.set_ylabel("loss (log scale)")
    right.set_title("the loss, learning rate 0.1")
    right.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(IMG / "1.4-line-fit.png", dpi=120)


def learning_rate():
    # Left: w step by step for the four learning rates, against its target of 2: the step response.
    # Right: each run as a path over a map of the loss (one contour per loss level), one small map per rate.
    # The maps start from w = 0, b = 2.5 instead of 0, 0: from 0, 0 the steepest way down points almost
    # straight at the answer, so a zig-zag would fold back onto one line and not show.
    fig = plt.figure(figsize=(13, 5.6))
    grid = fig.add_gridspec(2, 3, width_ratios=[1.6, 1, 1])
    left = fig.add_subplot(grid[:, 0])
    for lr, word, color in RATES:
        h = train(POINTS, lr, 6 if lr > 0.3 else 30)  # the unstable run leaves the plot within a few steps
        left.plot([row[0] for row in h], [row[1] for row in h], color=color, marker=".", label=f"lr {lr:g}: {word}")
    left.axhline(2, color="black", ls="--", lw=1)
    left.set_ylim(-1.5, 5.5)
    left.set_xlabel("step")
    left.set_ylabel("w")
    left.set_title("w step by step, from 0 (its target, 2, dashed)")
    left.legend(fontsize=9, loc="lower right")
    left.grid(alpha=0.3)

    # The loss at every (w, b) on a grid, computed with plain NumPy: this is only the map to draw on.
    W, B = np.meshgrid(np.linspace(-1, 5, 200), np.linspace(-1.5, 3.5, 200))
    loss = sum((W * x + B - y) ** 2 for x, y in POINTS) / len(POINTS)
    for i, (lr, word, color) in enumerate(RATES):
        ax = fig.add_subplot(grid[i // 2, 1 + i % 2])
        ax.contour(W, B, loss, levels=[0.1, 0.5, 1, 2, 4, 8, 16, 32], colors="#bbb", linewidths=0.8)
        h = train(POINTS, lr, 8 if lr > 0.3 else 30, w0=0.0, b0=2.5)
        ax.plot([row[1] for row in h], [row[2] for row in h], color=color, marker=".", lw=1.2)
        ax.plot([2], [1], marker="*", color="black", ms=11)
        ax.set_xlim(-1, 5)
        ax.set_ylim(-1.5, 3.5)
        ax.set_title(f"lr {lr:g}: {word}", fontsize=10, color=color)
        ax.tick_params(labelsize=8)
        if i // 2 == 1:
            ax.set_xlabel("w")
        if i % 2 == 0:
            ax.set_ylabel("b")
    fig.suptitle("The learning rate is the gain. Right: each run on a map of the loss, from w = 0, b = 2.5; "
                 "the star is the answer", fontsize=11)
    fig.tight_layout()
    fig.savefig(IMG / "1.4-learning-rate.png", dpi=120)


if __name__ == "__main__":
    IMG.mkdir(exist_ok=True)
    line_fit()
    learning_rate()
    print("wrote", IMG / "1.4-line-fit.png", "and", IMG / "1.4-learning-rate.png")
