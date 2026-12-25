# Pictures for lesson 0.4: writes img/0.4-*.png. Drawing only; the lesson itself is loss.py.
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to files, no window
import matplotlib.pyplot as plt
import numpy as np

from tinylm.bigram import load_counts
from lessons.ch0.loss import loss
from lessons.ch0.sample import probabilities
from tinylm.vocab import BOUNDARY, encode

IMG = Path(__file__).parent.parent / "img"


def surprise_strip(P, stoi, itos):
    # One bar per character of a real sentence: how surprised the model was to see it come next.
    text = ("April (Apr.) is the fourth month of the year in the Julian and Gregorian calendars, "
            "and comes between March and May.")
    ids = [BOUNDARY] + encode(text, stoi)
    surprise = [-np.log(P[a, b]) for a, b in zip(ids, ids[1:])]
    labels = ["␣" if itos[i] == " " else itos[i] for i in ids[1:]]

    # Two rows, split at the space nearest the middle, so the letters stay readable at the width of a PR page.
    split = text.rfind(" ", 0, len(text) // 2 + 1) + 1
    mean, top = np.mean(surprise), max(surprise)
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.2))
    for ax, part in zip(axes, (slice(0, split), slice(split, None))):
        s, lab = surprise[part], labels[part]
        ax.bar(range(len(s)), s, color=plt.cm.viridis(np.array(s) / top), width=0.85)
        ax.set_xticks(range(len(lab)), lab, fontsize=11, family="monospace")
        ax.set_xlim(-0.7, split - 0.3)
        ax.set_ylim(0, top * 1.12)
        ax.set_ylabel("surprise, −log p")
        ax.axhline(mean, color="gray", linestyle="--", linewidth=1)
        for x, value in enumerate(s):
            if value < 0.3:  # too low to see: write the number
                ax.text(x, value + 0.15, f"{value:.2f}", ha="center", fontsize=8)
    axes[0].set_title(f"How surprised the bigram is by each next character (␣ is a space; dashed line: the "
                      f"average, {mean:.2f})")
    fig.tight_layout()
    fig.savefig(IMG / "0.4-surprise-per-character.png", dpi=110)


def three_losses(P, N):
    # The three models of the lesson, scored on all of Simple English Wikipedia.
    V = len(N)
    common = np.tile(N.sum(axis=0) / N.sum(), (V, 1))
    names = [f"knows nothing\n(every symbol 1/{V})", "knows only how common\neach symbol is",
             "bigram\n(one symbol of memory)"]
    losses = [np.log(V), loss(common, N), loss(P, N)]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars = ax.bar(names, losses, color=["#bbbbbb", "#8fb3d9", "#2f6db3"], width=0.6)
    for bar, value in zip(bars, losses):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.06, f"loss {value:.3f}", ha="center")
        ax.text(bar.get_x() + bar.get_width() / 2, value / 2, f"as unsure as\nchoosing among\n{np.exp(value):.0f}",
                ha="center", va="center", color="white", fontweight="bold")
    ax.set_ylabel("loss: average surprise per symbol (nats)")
    ax.set_ylim(0, max(losses) * 1.13)
    ax.set_title("Lower is better: what counting bought")
    fig.tight_layout()
    fig.savefig(IMG / "0.4-three-losses.png", dpi=110)


def surprise_curve(P, stoi):
    # Surprise -log p against p: 0 at certainty, rising without limit as p goes to 0.
    p = np.linspace(0.005, 1, 400)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(p, -np.log(p), color="#2f6db3")
    for prob, label, offset in ((1, "p = 1: no surprise", (-60, 40)), (0.5, "p = 0.5: 0.69", (10, 8)),
                                (0.1, "p = 0.1: 2.3", (12, 4))):
        ax.plot(prob, -np.log(prob), "o", color="black")
        ax.annotate(label, (prob, -np.log(prob)), xytext=offset, textcoords="offset points",
                    arrowprops={"arrowstyle": "-", "color": "gray"})
    # Three real pairs from "the cat sat.", as the bigram scored them.
    for pair, offset in (("he", (-20, -28)), (" c", (12, -4)), ("t.", (14, -22))):
        prob = P[stoi[pair[0]], stoi[pair[1]]]
        ax.plot(prob, -np.log(prob), "o", color="#e07b00")
        ax.annotate(f"{pair!r}: p = {prob:.3f}", (prob, -np.log(prob)), xytext=offset,
                    textcoords="offset points", color="#e07b00")
    ax.text(0.98, 4.9, "black: example probabilities\norange: real pairs from 'the cat sat.'", ha="right",
            va="top")
    ax.set_xlabel("probability the model gave to what actually came next")
    ax.set_ylabel("surprise, −log p")
    ax.set_title("Surprise: zero when certain, endless when 'impossible'")
    fig.tight_layout()
    fig.savefig(IMG / "0.4-surprise-curve.png", dpi=110)


if __name__ == "__main__":
    IMG.mkdir(exist_ok=True)
    itos, stoi, N = load_counts()
    P = probabilities(N)
    surprise_strip(P, stoi, itos)
    three_losses(P, N)
    surprise_curve(P, stoi)
    print("Wrote", ", ".join(sorted(p.name for p in IMG.glob("0.4-*.png"))))
