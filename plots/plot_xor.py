# Pictures for lesson 1.6: writes img/1.6-training.png and img/1.6-maps.png. Drawing only; the lesson itself is
# xor.py.
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to files, no window
import matplotlib.pyplot as plt

from tinylm.nn import MLP, XOR
from tools.watch_xor import draw_map
from lessons.ch1.xor import LR, STEPS, right, train

IMG = Path(__file__).parent.parent / "img"


def training_picture(hist, hist_one):
    # Left: the loss of the 2-4-1 network and of one neuron, on a log scale. Right: the network's four answers.
    fig, (left, rightax) = plt.subplots(1, 2, figsize=(13, 4.8))
    steps = [r["step"] for r in hist]
    left.plot(steps, [r["loss"] for r in hist], color="tab:blue", lw=2, label="2-4-1 network, 17 knobs")
    left.plot(steps, [r["loss"] for r in hist_one], color="tab:red", lw=2, label="one neuron, 3 knobs")
    left.axhline(1, color="gray", ls=":", lw=1)
    left.text(STEPS, 1.08, 'loss 1: answer 0 everywhere ("I don\'t know")', ha="right", fontsize=9, color="gray")
    left.set_yscale("log")
    left.set_xlabel("step")
    left.set_ylabel("loss (log scale)")
    left.set_title(f"the loss, learning rate {LR}")
    left.legend(loc="lower left")
    left.grid(alpha=0.3)
    for k, ((x1, x2), want) in enumerate(XOR):
        rightax.plot(steps, [r["outs"][k] for r in hist], color=f"C{k}", lw=2,
                     label=f"({x1:+g},{x2:+g}) wants {want:+g}")
        rightax.axhline(want, color=f"C{k}", ls=":", lw=0.8)
    rightax.axhline(0, color="gray", lw=0.8)
    rightax.set_ylim(-1.1, 1.1)
    rightax.set_xlabel("step")
    rightax.set_title("the network's four answers")
    rightax.legend(loc="center right", fontsize=9)
    rightax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(IMG / "1.6-training.png", dpi=120)


def maps_picture(hist):
    # The network's answer over the square at four moments: the start, just before the drop, in the middle of it
    # (the first step with all four corners right), and the end. The dashed lines are the four hidden neurons' lines.
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.9))
    for ax, step in zip(axes, [0, 115, 130, STEPS]):
        row = hist[step]
        draw_map(ax, row["knobs"], [2, 4, 1],
                 f"step {step}: loss {row['loss']:.3f}, {right(row['outs'])} of 4 right")
    fig.tight_layout()
    fig.savefig(IMG / "1.6-maps.png", dpi=110)


if __name__ == "__main__":
    hist = train(MLP([2, 4, 1]), LR, STEPS)
    hist_one = train(MLP([2, 1]), LR, STEPS)
    training_picture(hist, hist_one)
    maps_picture(hist)
