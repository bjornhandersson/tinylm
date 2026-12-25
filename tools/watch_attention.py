# Lesson 3.2's attention, live: type a sentence and see, for every character in it, where the model looks.
#   uv run tools/watch_attention.py                          a window: type in the box and press Enter, click a row
#   uv run tools/watch_attention.py --prompt "The king of"   start from another sentence
#   uv run tools/watch_attention.py --png                    write the three grids to data/watch_attention.png
# Needs the models of lessons 3.1 and 3.2: uv run lessons/ch3/by_place.py, then uv run lessons/ch3/qkv.py.
#
# Three grids, side by side. Each row is one character of your sentence, as the one asking: the model reading up to
# it, guessing what comes after it. The 8 columns are the 8 characters it can see, from 8 back to itself (1 back),
# and the colour is the weight each gets.
#   left, lesson 3.1:        weights by place only. Every row is the same: the taps are fixed.
#   middle, content only:    lesson 3.2's weights from queries and keys alone. Every row is its own.
#   right, content and place: lesson 3.2's model with 3.1's place scores added, the one on the scoreboard.
# Click a row to see that character's top guesses for what comes next, from the content-and-place model.
# img/3.2-attention.png is this tool's --png, copied.
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

from lessons.ch3 import by_place, qkv
from tinylm.mlp import load
from tinylm.vocab import BOUNDARY, encode, load_vocab

DATA = Path(__file__).parent.parent / "data"
ROWS = 16  # the last 16 characters of the sentence get a row each: more would not fit
TOP = 8


def shown(c):
    return {" ": "␣", "\n": "↵"}.get(c, c)


def grids(models, ids):
    # For each model, one row of 8 weights for each of the last ROWS characters: the window that ends at it.
    ends = range(max(1, len(ids) - ROWS), len(ids))  # never the ¶ at the start alone: it's not part of the sentence
    return list(ends), [np.array([attend(ids[: t + 1]) for t in ends]) for attend in models]


def main():
    parser = argparse.ArgumentParser(description="Where lesson 3.2's attention looks, character by character.")
    parser.add_argument("--prompt", default="She was born in", help="the sentence to start from")
    parser.add_argument("--png", action="store_true", help="write data/watch_attention.png instead of a window")
    args = parser.parse_args()
    for path, lesson in [(by_place.SAVED, "lessons/ch3/by_place.py"), (qkv.SAVED_CONTENT, "lessons/ch3/qkv.py"),
                         (qkv.SAVED, "lessons/ch3/qkv.py")]:
        if not path.exists():
            sys.exit(f"No trained model in {path.name} yet: run  uv run {lesson}  first.")
    itos, stoi = load_vocab()
    place, content, both = load(by_place.SAVED), load(qkv.SAVED_CONTENT), load(qkv.SAVED)
    models = [lambda ids: by_place.weights(place["s"]), lambda ids: qkv.attention(content, ids),
              lambda ids: qkv.attention(both, ids)]
    titles = ["3.1: by place only\nevery row the same", "3.2: from content only\nevery row its own",
              "3.2: content and place\n(on the scoreboard)"]

    if args.png:
        matplotlib.use("Agg")  # draw straight to a file, no window
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(15, 9 if not args.png else 7.5))
    bottom = 0.08 if args.png else 0.3
    axes = [fig.add_axes([0.07 + 0.31 * i, bottom, 0.25, 0.83 - bottom]) for i in range(3)]
    ax_p = None if args.png else fig.add_axes([0.07, 0.06, 0.55, 0.13])
    state = {"ids": [], "ends": [], "picked": -1}

    def draw():
        ids = state["ids"]
        ends, weight_grids = grids(models, ids)
        state["ends"] = ends
        if not ends:  # an empty sentence: nothing to draw, keep the last picture
            return
        for ax, title, W in zip(axes, titles, weight_grids):
            ax.clear()
            ax.imshow(W, cmap="Purples", vmin=0, vmax=1, aspect="auto")
            ax.set_xticks(range(8), [f"{8 - j}" for j in range(8)])
            ax.set_xlabel("characters back (1 = itself)")
            ax.set_yticks(range(len(ends)), [f"{shown(itos[ids[t]])}" for t in ends], fontsize=11)
            for r, t in enumerate(ends):  # write the character each cell looks at, so you can read the grid
                for j, i in enumerate(qkv.window(ids[: t + 1])):
                    ax.text(j, r, shown(itos[i]), ha="center", va="center", fontsize=8,
                            color="white" if W[r, j] > 0.5 else "black")
            if state["picked"] >= 0:
                ax.axhline(state["picked"], color="tab:orange", lw=2, alpha=0.6)
            ax.set_title(title)
        axes[0].set_ylabel("the character asking (reading up to it)")
        spread = weight_grids[1][:, -1].std()
        fig.suptitle(f"The same sentence, three ways of weighing it: 3.1's rows are identical, 3.2's change with"
                     f" every character (its weight on '1 back' spreads {spread:.0%} here)", fontsize=13)
        if ax_p is not None:
            r = state["picked"] if state["picked"] >= 0 else len(ends) - 1
            probs = qkv.next_probs(both, ids[: ends[r] + 1])
            top = np.argsort(probs)[::-1][:TOP]
            ax_p.clear()
            ax_p.bar(range(TOP), probs[top], color="tab:green")
            ax_p.set_xticks(range(TOP), [shown(itos[i]) for i in top], fontsize=12)
            ax_p.set_ylim(0, 1)
            ax_p.set_title(f"after '{shown(itos[ids[ends[r]]])}' (row {r + 1}), the content-and-place model guesses",
                           fontsize=10)
        fig.canvas.draw_idle()

    def set_text(text):
        state["ids"], state["picked"] = [BOUNDARY] + encode(text, stoi), -1
        draw()

    set_text(args.prompt)
    if args.png:
        DATA.mkdir(exist_ok=True)
        fig.savefig(DATA / "watch_attention.png", dpi=100)
        print(f"wrote {DATA / 'watch_attention.png'}")
        return

    from matplotlib.widgets import TextBox

    box = TextBox(fig.add_axes([0.72, 0.12, 0.25, 0.04]), "", initial=args.prompt)
    fig.text(0.72, 0.17, "your sentence (press Enter):")
    box.on_submit(set_text)

    def on_click(event):
        if event.inaxes in axes and event.ydata is not None and state["ends"]:
            state["picked"] = int(np.clip(round(event.ydata), 0, len(state["ends"]) - 1))
            draw()

    fig.canvas.mpl_connect("button_press_event", on_click)
    plt.show()


if __name__ == "__main__":
    main()
