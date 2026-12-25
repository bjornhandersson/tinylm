# Watch a network learn XOR, live (lesson 1.6).
#   uv run tools/watch_xor.py                      the 2-4-1 network of lesson 1.5, learning rate 0.1, 500 steps
#   uv run tools/watch_xor.py --hidden 0           just one neuron (3 knobs): watch it give up
#   uv run tools/watch_xor.py --hidden 2 --seed 2  two hidden neurons, another random start: does it get there?
#   uv run tools/watch_xor.py --lr 0.5             a bigger learning rate
#   uv run tools/watch_xor.py --save               write the last frame to data/xor.png instead of opening a window
# Three panels move as the knobs turn: the network's answer over the input square (with each hidden neuron's
# line), its four answers over the steps, and the loss. The training itself is xor.py's train(); this only shows it.
import argparse
from pathlib import Path

import matplotlib
import numpy as np

from tinylm.nn import MLP, XOR
from lessons.ch1.xor import right, train

DATA = Path(__file__).parent.parent / "data"
SPAN = 1.5  # the square shown: -1.5 .. 1.5 on both inputs, as in neuron.py
GRID = np.linspace(-SPAN, SPAN, 121)
X1, X2 = np.meshgrid(GRID, GRID)


def forward_grid(knobs, sizes):
    # The network's forward pass on a whole grid of inputs at once, from a list of knob values in the order
    # net.parameters() gives them (each neuron's weights, then its bias, layer by layer). The same arithmetic as
    # nn.py's MLP, in NumPy so a frame draws fast: drawing only, no gradients. Returns the output on the grid and
    # the first hidden layer's knobs as (w1, w2, b) per neuron, for their lines.
    xs, k, first = [X1, X2], 0, []
    for layer, (n_in, n_out) in enumerate(zip(sizes, sizes[1:])):
        out = []
        for _ in range(n_out):
            w, b = knobs[k: k + n_in], knobs[k + n_in]
            if layer == 0 and len(sizes) > 2:  # a hidden neuron reading x1 and x2: keep its line
                first.append((w[0], w[1], b))
            out.append(np.tanh(sum(wi * x for wi, x in zip(w, xs)) + b))
            k += n_in + 1
        xs = out
    return xs[0], first


def line_points(w1, w2, b):
    # Two ends of the line w1·x1 + w2·x2 + b = 0 across the square, where the neuron's answer is exactly 0.
    if abs(w2) >= abs(w1):
        xs = np.array([-SPAN, SPAN])
        return xs, -(w1 * xs + b) / w2
    ys = np.array([-SPAN, SPAN])
    return -(w2 * ys + b) / w1, ys


def draw_map(ax, knobs, sizes, title=""):
    # The network's answer over the input square, painted like neuron.py's weather map (red near +1, blue near
    # -1; the colour is only our drawing), with each hidden neuron's line dashed and the four XOR corners.
    # Returns the artists, so the animation can update them instead of drawing everything again.
    out, first = forward_grid(knobs, sizes)
    image = ax.imshow(out, extent=(-SPAN, SPAN, -SPAN, SPAN), origin="lower", cmap="RdBu_r", vmin=-1, vmax=1)
    lines = []
    for j, (w1, w2, b) in enumerate(first):
        (ln,) = ax.plot(*line_points(w1, w2, b), color="black", ls="--", lw=1.2)
        lines.append(ln)
        ln.set_label("hidden neurons' lines" if j == 0 else None)
    ax.scatter([], [], marker="o", color="white", edgecolor="black", label="XOR wants +1")
    ax.scatter([], [], marker="s", color="white", edgecolor="black", label="XOR wants -1")
    for (x1, x2), want in XOR:
        ax.scatter([x1], [x2], s=160, marker="o" if want > 0 else "s", color="white", edgecolor="black", zorder=3)
    ax.set_xlim(-SPAN, SPAN)
    ax.set_ylim(-SPAN, SPAN)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=8, frameon=False)  # below the map
    return image, lines


def update_map(image, lines, knobs, sizes):
    out, first = forward_grid(knobs, sizes)
    image.set_data(out)
    for ln, (w1, w2, b) in zip(lines, first):
        ln.set_data(*line_points(w1, w2, b))


def main():
    parser = argparse.ArgumentParser(description="Watch a small network learn XOR.")
    parser.add_argument("--lr", type=float, default=0.1, help="learning rate (default 0.1)")
    parser.add_argument("--steps", type=int, default=500, help="number of steps (default 500)")
    parser.add_argument("--seed", type=int, default=0, help="the random start (default 0, lesson 1.5's knobs)")
    parser.add_argument("--hidden", type=int, default=4, help="hidden neurons; 0 for a single neuron (default 4)")
    parser.add_argument("--every", type=int, default=2, help="show every Nth step (default 2)")
    parser.add_argument("--save", action="store_true", help="write the last frame to data/xor.png, no window")
    args = parser.parse_args()
    if args.steps < 1 or args.hidden < 0 or args.every < 1 or not args.lr > 0:
        parser.error("--steps and --every at least 1, --hidden 0 or more, --lr above 0")

    sizes = [2, args.hidden, 1] if args.hidden else [2, 1]
    net = MLP(sizes, seed=args.seed)
    history = train(net, args.lr, args.steps)
    # The NumPy drawing must be the same network as the Values: check it at the four corners before drawing.
    for row in (history[0], history[-1]):
        grid, _ = forward_grid(row["knobs"], sizes)
        for ((x1, x2), _), y in zip(XOR, row["outs"]):
            i, j = np.abs(GRID - x2).argmin(), np.abs(GRID - x1).argmin()  # ±1 lie exactly on the grid
            assert abs(grid[i, j] - y) < 1e-9, "the drawing's network does not match nn.py's"
    end = history[-1]
    print(f"{len(net.parameters())} knobs, learning rate {args.lr:g}: loss {history[0]['loss']:.4f} -> "
          f"{end['loss']:.4f} after {args.steps} steps, {right(end['outs'])} of 4 corners right")

    if args.save:
        matplotlib.use("Agg")  # draw straight to a file, no window
    import matplotlib.pyplot as plt

    steps = [r["step"] for r in history]
    losses = [r["loss"] for r in history]
    fig, (left, middle, rightax) = plt.subplots(1, 3, figsize=(16, 5.4), gridspec_kw={"width_ratios": [1, 1.2, 1.2]})
    image, lines = draw_map(left, history[0]["knobs"], sizes, "the network's answer over the square")

    # Middle: the four answers over the steps, each with a dotted line at what XOR wants.
    middle.set_xlim(0, args.steps)
    middle.set_ylim(-1.1, 1.1)
    middle.axhline(0, color="gray", lw=0.8)
    curves = []
    for k, ((x1, x2), want) in enumerate(XOR):
        (c,) = middle.plot([], [], color=f"C{k}", label=f"({x1:+g},{x2:+g}) wants {want:+g}")
        middle.axhline(want, color=f"C{k}", ls=":", lw=0.8)
        curves.append(c)
    middle.set_xlabel("step")
    middle.set_title("the four answers")
    middle.legend(loc="center right", fontsize=8)
    middle.grid(alpha=0.3)

    # Right: the loss, on a log scale. The dotted line at 1 is the "I don't know" loss: answer 0 everywhere.
    rightax.set_xlim(0, args.steps)
    rightax.set_yscale("log")
    rightax.set_ylim(min(losses) / 2, max(max(losses), 1) * 2)
    rightax.axhline(1, color="gray", ls=":", lw=1)
    rightax.set_xlabel("step")
    rightax.set_title("the loss")
    rightax.grid(alpha=0.3)
    (loss_curve,) = rightax.plot([], [], color="tab:blue")

    def frame(i):
        row = history[i]
        update_map(image, lines, row["knobs"], sizes)
        for k, c in enumerate(curves):
            c.set_data(steps[: i + 1], [r["outs"][k] for r in history[: i + 1]])
        loss_curve.set_data(steps[: i + 1], losses[: i + 1])
        fig.suptitle(f"{len(row['knobs'])} knobs, all nudged every step    learning rate {args.lr:g}    "
                     f"step {row['step']}    loss {row['loss']:.4f}    corners right {right(row['outs'])} of 4")
        return [image, loss_curve, *lines, *curves]

    if args.save:
        frame(len(history) - 1)
        fig.tight_layout()
        fig.subplots_adjust(bottom=0.17)  # room for the map's legend, under it
        DATA.mkdir(exist_ok=True)
        fig.savefig(DATA / "xor.png", dpi=110)
        print(f"wrote {DATA / 'xor.png'}")
        return

    from matplotlib.animation import FuncAnimation

    frames = list(range(0, len(history), args.every))
    if frames[-1] != len(history) - 1:
        frames.append(len(history) - 1)  # always end on the trained network
    frame(0)  # draw step 0 first, title included, so the layout leaves room for the title
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.17)  # room for the map's legend, under it
    # Keep the animation in a variable while the window is open: if nothing holds on to it, Python throws it away
    # and nothing moves.
    animation = FuncAnimation(fig, frame, frames=frames, interval=20, repeat=False)
    plt.show()  # plays the steps once and stops on the trained network; returns when you close the window


if __name__ == "__main__":
    main()
