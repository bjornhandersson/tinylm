# Pictures for lesson 2.3: writes img/2.3-noise.png. Drawing only; the lesson itself is lessons/ch2/minibatch.py.
# The race picture, img/2.3-race.png, is tools/watch_batches.py's last frame: uv run tools/watch_batches.py --png,
# then copy data/watch_batches.png.
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to files, no window
import matplotlib.pyplot as plt
import numpy as np

from lessons.ch2.minibatch import noise
from tinylm.bigram import count_bigrams, encode_corpus
from tinylm.clean import load_clean_articles
from tinylm.neural_bigram import random_knobs
from tinylm.vocab import load_vocab

IMG = Path(__file__).parent.parent / "img"

if __name__ == "__main__":
    itos, stoi = load_vocab()
    articles = load_clean_articles()
    stream = encode_corpus(articles, stoi)
    N = count_bigrams(stream, len(itos))
    errors = noise(stream, N, random_knobs(len(itos), 0))
    batches = np.array(list(errors))
    values = np.array(list(errors.values()))

    # Both axes on a log scale: then "shrinks like 1/√batch" is a straight line going down one step for every two
    # steps across.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.loglog(batches, values, "o", color="tab:blue", markersize=9, label="measured (50 batches each)")
    c = values[0] * np.sqrt(batches[0])
    ax.loglog(batches, c / np.sqrt(batches), "--", color="gray", label="1/√batch")
    for b, v in zip(batches, values):
        ax.annotate(f"{v:.3f}", (b, v), xytext=(8, 6), textcoords="offset points")
    ax.set_xlabel("batch size, pairs (log scale)")
    ax.set_ylabel("error of the batch's gradient,\nrelative to the full one (log scale)")
    ax.text(0.97, 0.95, "lower is less noisy", transform=ax.transAxes, ha="right", va="top", fontsize=14,
            fontweight="bold", color="tab:green")
    ax.set_title("A batch 100 times bigger is 10 times less noisy, and costs 100 times more per step")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    IMG.mkdir(exist_ok=True)
    fig.savefig(IMG / "2.3-noise.png", dpi=110)
    print("Wrote img/2.3-noise.png")
