# Lesson 3.1's model, live: type a beginning and see how it weighs the last 8 characters, and what it guesses next.
#   uv run tools/watch_by_place.py                         a window: type in the box and press Enter, drag the 8 sliders
#   uv run tools/watch_by_place.py --prompt "The king"     start from another beginning
#   uv run tools/watch_by_place.py --png                   write the learned weights to data/watch_by_place.png
# Needs the model that uv run lessons/ch3/by_place.py trains and saves (about 2 minutes).
#
# The sliders are the 8 scores, one per place back. Drag one up and its place's weight grows, and the others shrink
# to make room: the softmax keeps them adding up to 1. Drag "1 back" all the way down and the model has to guess
# from the older characters. Drag all 8 level and the weights are a plain average again, but this isn't the lesson's
# plain-average model: every other knob was trained for the learned weights, and its guesses get vaguer.
# "Reset" puts back what it learned. The weights don't change when you type: they belong to the places, not to the
# characters. That's what lesson 3.2 changes.
# img/3.1-weights.png is this tool's --png, copied.
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

from lessons.ch3.by_place import SAVED, next_probs, weights
from tinylm.mlp import load
from tinylm.vocab import BOUNDARY, encode, load_vocab

DATA = Path(__file__).parent.parent / "data"
TOP = 10  # how many of the 75 next characters to show


def shown(c):
    # How a character is drawn under its bar: a space as ␣, a new line as ↵, so neither is invisible.
    return {" ": "␣", "\n": "↵"}.get(c, c)


def draw(fig, ax_w, ax_p, p, scores, prompt, itos, stoi):
    # The two pictures for one beginning and one set of scores: the 8 weights over the last 8 characters, and the
    # model's top guesses for the next one. Returns nothing; the axes are drawn afresh each time.
    q = dict(p, s=np.asarray(scores, dtype=float))
    w = weights(q["s"])
    ids = [BOUNDARY] + encode(prompt, stoi)  # as tools/complete.py: the beginning starts a new article
    probs = next_probs(q, ids)
    padded = ["."] * max(0, 8 - len(ids)) + [itos[i] for i in ids[-8:]]  # next_probs pads the same way

    ax_w.clear()
    ax_w.bar(range(8), w, color="tab:purple")
    ax_w.set_xticks(range(8), [f"{shown(c)}\n{8 - j} back" for j, c in enumerate(padded)], fontsize=11)
    for j, wj in enumerate(w):
        ax_w.text(j, wj + 0.01, f"{wj:.0%}", ha="center")
    ax_w.set_ylim(0, 1.05)
    ax_w.set_ylabel("weight in the average (the 8 add up to 1)")
    ax_w.set_title(f"how it weighs the last 8 characters of \"{prompt[-20:]}\"")

    top = np.argsort(probs)[::-1][:TOP]
    ax_p.clear()
    ax_p.bar(range(TOP), probs[top], color="tab:green")
    ax_p.set_xticks(range(TOP), [shown(itos[i]) for i in top], fontsize=13)
    ax_p.set_ylim(0, max(0.5, probs[top[0]] * 1.15))
    ax_p.set_ylabel("probability")
    ax_p.set_title("its top guesses for the next character")

    # The takeaway: where the weight is, and what that gives.
    fig.suptitle(f"{w[-1]:.0%} of the weight on the character just before ('{shown(padded[-1])}'), "
                 f"{w[-2]:.0%} on the one before: it guesses '{shown(itos[top[0]])}' ({probs[top[0]]:.0%})",
                 fontsize=13)


def main():
    parser = argparse.ArgumentParser(description="Lesson 3.1's weighted average over the last 8 characters, live.")
    parser.add_argument("--prompt", default="The history of", help="the beginning to start from")
    parser.add_argument("--png", action="store_true", help="write data/watch_by_place.png instead of a window")
    args = parser.parse_args()
    if not SAVED.exists():
        sys.exit(f"No trained model in {SAVED.name} yet: run  uv run lessons/ch3/by_place.py  first (about 2 minutes).")
    itos, stoi = load_vocab()
    p = load(SAVED)
    # Adding the same number to all 8 scores changes no weight (the softmax divides it out), so the learned scores
    # are shown shifted to put the top one at 0: the sliders then read as "how far below the top place".
    learned = p["s"] - p["s"].max()

    if args.png:
        matplotlib.use("Agg")  # draw straight to a file, no window
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(14, 8.5 if not args.png else 5.5))
    bottom = 0.08 if args.png else 0.42  # room under the pictures for the sliders and the box
    ax_w = fig.add_axes([0.06, bottom, 0.5, 0.82 - bottom])
    ax_p = fig.add_axes([0.63, bottom, 0.34, 0.82 - bottom])

    if args.png:
        draw(fig, ax_w, ax_p, p, learned, args.prompt, itos, stoi)
        DATA.mkdir(exist_ok=True)
        fig.savefig(DATA / "watch_by_place.png", dpi=100)
        print(f"wrote {DATA / 'watch_by_place.png'}")
        return

    from matplotlib.widgets import Button, Slider, TextBox

    box = TextBox(fig.add_axes([0.15, 0.31, 0.6, 0.04]), "your beginning ", initial=args.prompt)
    reset = Button(fig.add_axes([0.8, 0.31, 0.1, 0.04]), "Reset")
    sliders = [Slider(fig.add_axes([0.15, 0.25 - 0.03 * j, 0.6, 0.02]), f"score, {8 - j} back", -12, 4,
                      valinit=learned[j]) for j in range(8)]

    def update(_=None):
        draw(fig, ax_w, ax_p, p, [s.val for s in sliders], box.text, itos, stoi)
        fig.canvas.draw_idle()

    def back_to_learned(_):
        for s, value in zip(sliders, learned):
            s.set_val(value)  # each set_val calls update

    for s in sliders:
        s.on_changed(update)
    box.on_submit(update)  # press Enter in the box to see the new beginning
    reset.on_clicked(back_to_learned)
    update()
    plt.show()


if __name__ == "__main__":
    main()
