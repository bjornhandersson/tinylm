# Pictures for lesson 2.2: writes img/2.2-training.png. Drawing only; the lesson itself is lessons/ch2/bigram_nn.py.
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to files, no window
import matplotlib.pyplot as plt
import numpy as np

from lessons.ch0.loss import loss
from lessons.ch0.sample import probabilities
from tinylm.clean import load_clean_articles
from tinylm.neural_bigram import pair_counts, softmax, train
from tinylm.vocab import load_vocab

IMG = Path(__file__).parent.parent / "img"
STEPS = [0, 100, 1_000, 10_000]

if __name__ == "__main__":
    itos, stoi = load_vocab()
    N = pair_counts(load_clean_articles(), stoi, len(itos))
    counted_P = probabilities(N)
    counted = loss(counted_P, N)
    losses, snapshots = [], {}
    for step, L, W in train(N, lr=50, steps=10_000):
        losses.append(L)
        if step in STEPS:
            snapshots[step] = softmax(W)

    fig = plt.figure(figsize=(14, 5.6))
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.15])
    ax = fig.add_subplot(grid[:, 0])
    # Left: the loss over the steps, steps on a log scale so the fast start and the slow end both show.
    ax.plot(range(len(losses)), losses, color="tab:blue", lw=2, label="learned, from random knobs")
    ax.axhline(counted, color="black", ls="--", lw=1.2, label=f"counted: {counted:.4f}")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(0, len(losses) - 1)
    ax.set_xlabel("step (log scale)")
    ax.set_ylabel("loss, nats per symbol")
    ax.text(0.97, 0.95, "lower is better", transform=ax.transAxes, ha="right", va="top", fontsize=17,
            fontweight="bold", color="tab:green")
    ax.annotate(f"step 10,000: {losses[-1]:.4f}", (len(losses) - 1, losses[-1]), xytext=(-150, 60),
                textcoords="offset points", arrowprops={"arrowstyle": "->"})
    ax.legend(loc="center left")
    ax.set_title("5,625 knobs learn the clean text, learning rate 50")
    ax.grid(alpha=0.3)

    # Right: two rows of the table, after 't' (6% of the pairs) and after 'q' (0.06%), at a few steps.
    shades = ["#d9e6f5", "#9fc0e6", "#4f8fd1", "#1f4f8f"]
    share = N.sum(axis=1) / N.sum()
    labels = {" ": "␣", "\n": "↵"}
    for k, ch in enumerate(["t", "q"]):
        rax = fig.add_subplot(grid[k, 1])
        i = stoi[ch]
        top = np.argsort(-counted_P[i])[:6]
        x = np.arange(len(top))
        width = 0.16
        for s, (step, shade) in enumerate(zip(STEPS, shades)):
            rax.bar(x + (s - 2) * width, snapshots[step][i, top], width, color=shade, label=f"step {step:,}")
        rax.bar(x + 2 * width, counted_P[i, top], width, color="#bbbbbb", label="counted")
        rax.set_xticks(x, [labels.get(itos[j], itos[j]) for j in top], fontsize=12, family="monospace")
        rax.set_ylim(0, 1)
        rax.set_title(f"after {ch!r} ({share[i]:.2%} of the pairs): probability of each next character", fontsize=10)
        if k == 0:
            rax.legend(ncol=5, fontsize=8, loc="upper right")
    fig.tight_layout()
    IMG.mkdir(exist_ok=True)
    fig.savefig(IMG / "2.2-training.png", dpi=110)
    print("Wrote img/2.2-training.png")
