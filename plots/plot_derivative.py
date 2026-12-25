# Pictures for lesson 1.1: writes img/1.1-slope.png. Drawing only; the lesson itself is derivative.py.
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to files, no window
import matplotlib.pyplot as plt
import numpy as np

from tinylm.derivative import f, slope

IMG = Path(__file__).parent.parent / "img"


def slope_picture():
    # The bowl f, with the slope at three points drawn as a short straight line touching the curve (a tangent),
    # and an arrow showing which way to move x to go downhill.
    xs = np.linspace(-1.6, 3.2, 200)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xs, f(xs), color="black", lw=2, label="f(x) = 3x² − 4x + 5")

    # Each point: where it is, its color, and where its label goes (in the empty space inside the bowl).
    for x, color, label_at in [(-1, "tab:blue", (0.1, 13)), (2 / 3, "tab:gray", None), (3, "tab:red", (1.6, 21))]:
        s = slope(f, x)
        s = 0.0 if abs(s) < 0.01 else s  # at the bottom the nudge gives 0.003; draw it as the 0 it is
        t = np.linspace(x - 0.5, x + 0.5, 2)
        ax.plot(t, f(x) + s * (t - x), color=color, lw=2, ls="--")
        ax.plot([x], [f(x)], "o", color=color, ms=8)
        if s == 0:
            ax.annotate("slope 0: the bottom", (x, f(x)), xytext=(0, 14), textcoords="offset points",
                        ha="center", color=color)
            continue
        # Downhill is against the slope: positive slope, move x left; negative slope, move x right.
        # The arrow is drawn flat, a little below the point, because it shows the change to x.
        dx = -0.6 if s > 0 else 0.6
        y = f(x) - 3.5
        ax.annotate("", xy=(x + dx, y), xytext=(x, y), arrowprops=dict(arrowstyle="-|>", color=color, lw=2.5))
        side = "left" if s > 0 else "right"
        ax.text(*label_at, f"slope {s:+.0f}\ndownhill: move x {side}", ha="center", color=color)

    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.set_title("The sign of the slope says which way is downhill")
    ax.legend(loc="upper center")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(IMG / "1.1-slope.png", dpi=120)


if __name__ == "__main__":
    IMG.mkdir(exist_ok=True)
    slope_picture()
    print("wrote", IMG / "1.1-slope.png")
