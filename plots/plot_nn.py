# Pictures for lesson 1.5: writes img/1.5-neuron.png and img/1.5-network.png. Drawing only; the lesson itself is
# nn.py.
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to files, no window
import matplotlib.pyplot as plt
import numpy as np

from tools.neuron import draw_neuron
from tinylm.nn import MLP
from plots.plot_graph import draw

IMG = Path(__file__).parent.parent / "img"


def neuron_picture():
    # Left: tanh, the squash. Right: one neuron (nn.py part 1's) over the input square, with its line.
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1, 1.1]})
    t = np.linspace(-4, 4, 200)
    left.plot(t, np.tanh(t), color="black", lw=2, label="tanh(t)")
    left.plot(t, t, color="gray", ls=":", label="t itself")
    left.axhline(1, color="gray", lw=0.8, ls="--")
    left.axhline(-1, color="gray", lw=0.8, ls="--")
    left.set_ylim(-1.6, 1.6)
    left.set_xlabel("t: the weighted sum + bias")
    left.set_ylabel("the neuron's output")
    left.set_title("tanh squeezes any number into -1 .. 1")
    left.legend(loc="upper left")
    left.grid(alpha=0.3)
    draw_neuron(right, 0.5, -0.8, 0.2)
    fig.tight_layout()
    fig.savefig(IMG / "1.5-neuron.png", dpi=120)


def network_picture():
    # The whole computation graph of one forward pass of the 2-4-1 network on the input (1, -1), with every grad
    # after backward(): how much the output y moves per nudge of each Value.
    net = MLP([2, 4, 1])
    y = net([1.0, -1.0])
    y.backward()
    fig, ax = plt.subplots(figsize=(24, 15))
    draw(ax, y, "One forward pass of the 2-4-1 network on (1, -1): 48 Values, with each grad (how much y moves "
                "per nudge)", grads=True)
    fig.tight_layout()
    fig.savefig(IMG / "1.5-network.png", dpi=80)


if __name__ == "__main__":
    IMG.mkdir(exist_ok=True)
    neuron_picture()
    network_picture()
    print("wrote", IMG / "1.5-neuron.png", "and", IMG / "1.5-network.png")
