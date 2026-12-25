# Set one neuron's weights and bias with sliders, and see what it outputs over the input square (lesson 1.5).
#   uv run tools/neuron.py                         a window with sliders for w1, w2 and b; move them and watch the line
#   uv run tools/neuron.py --w 0.5 -0.8 --b 0.2    start from these values
#   uv run tools/neuron.py --save                  write data/neuron.png instead of opening a window
# The four XOR corners are marked with what XOR wants there. Try to get all four right with one neuron.
import argparse
from pathlib import Path

import matplotlib
import numpy as np

from tinylm.nn import XOR, neuron_out

DATA = Path(__file__).parent.parent / "data"
SPAN = 1.5  # the square shown: -1.5 .. 1.5 on both inputs


def draw_neuron(ax, w1, w2, b):
    # The neuron's output is one number, -1 to 1. To see it everywhere at once, we compute it at every point of the
    # input square and paint each point by that number, like a weather map: red near +1, blue near -1, white at 0.
    # The colour is only our drawing; the neuron itself just gives back the number. On top: the line where the
    # output is exactly 0, and the four XOR corners with the neuron's output at each. A corner is right if its
    # output has the sign XOR wants. Returns how many of the four are right.
    ax.clear()
    grid = np.linspace(-SPAN, SPAN, 201)
    X1, X2 = np.meshgrid(grid, grid)
    out = np.tanh(w1 * X1 + w2 * X2 + b)  # the same neuron as nn.py, on a whole grid at once (drawing only)
    ax.imshow(out, extent=(-SPAN, SPAN, -SPAN, SPAN), origin="lower", cmap="RdBu_r", vmin=-1, vmax=1)
    if out.min() < 0 < out.max():
        ax.contour(X1, X2, out, levels=[0], colors="black", linewidths=2)  # the line w1·x1 + w2·x2 + b = 0
    right = 0
    for (x1, x2), want in XOR:
        y = neuron_out(w1, w2, b, x1, x2)
        ok = y * want > 0  # the sign XOR wants (an output of exactly 0 is neither)
        right += ok
        ax.scatter([x1], [x2], s=160, marker="o" if want > 0 else "s", color="white", edgecolor="black", zorder=3)
        ax.annotate(f"wants {want:+g}\nout {y:+.2f} {'✓' if ok else '✗'}", (x1, x2), xytext=(0, 14),
                    textcoords="offset points", ha="center", fontsize=9, color="green" if ok else "black",
                    bbox=dict(boxstyle="round", fc="white", alpha=0.8))
    ax.set_xlim(-SPAN, SPAN)
    ax.set_ylim(-SPAN, SPAN)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title(f"tanh({w1:.2f}·x1 {'+' if w2 >= 0 else '-'} {abs(w2):.2f}·x2 {'+' if b >= 0 else '-'} {abs(b):.2f})"
                 f"    XOR corners right: {right} of 4")
    return right


def main():
    parser = argparse.ArgumentParser(description="One neuron's output over the input square, with sliders.")
    parser.add_argument("--w", type=float, nargs=2, default=[0.5, -0.8], metavar=("W1", "W2"), help="start weights")
    parser.add_argument("--b", type=float, default=0.2, help="start bias")
    parser.add_argument("--save", action="store_true", help="write data/neuron.png instead of opening a window")
    args = parser.parse_args()
    (w1, w2), b = args.w, args.b

    if args.save:
        matplotlib.use("Agg")  # draw straight to a file, no window
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 6))
        right = draw_neuron(ax, w1, w2, b)
        DATA.mkdir(exist_ok=True)
        fig.tight_layout()
        fig.savefig(DATA / "neuron.png", dpi=120)
        print(f"{right} of 4 XOR corners right; wrote {DATA / 'neuron.png'}")
        return

    import matplotlib.pyplot as plt  # the default backend: a real window
    from matplotlib.widgets import Slider

    fig = plt.figure(figsize=(7, 8))
    ax = fig.add_axes([0.12, 0.3, 0.8, 0.62])
    # Three sliders under the map. Moving a weight turns the line; moving the bias slides it.
    sliders = [Slider(fig.add_axes([0.2, 0.17 - 0.05 * i, 0.65, 0.03]), name, min(-3, start), max(3, start),
                      valinit=start)
               for i, (name, start) in enumerate([("w1", w1), ("w2", w2), ("b", b)])]

    def update(_):
        draw_neuron(ax, *(s.val for s in sliders))
        fig.canvas.draw_idle()

    for s in sliders:
        s.on_changed(update)
    update(None)
    plt.show()


if __name__ == "__main__":
    main()
