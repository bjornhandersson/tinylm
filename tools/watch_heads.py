# Lesson 3.4's four heads, live: type a sentence and see each head's triangle, side by side.
#   uv run tools/watch_heads.py                            a window: type in the box and press Enter, click a row
#   uv run tools/watch_heads.py --prompt "She was born in"   start from another sentence
#   uv run tools/watch_heads.py --png                      write the triangles to data/watch_heads.png
#   uv run tools/watch_heads.py --curves                   write the by-place and look-back charts to data/
# Needs the lesson's models: uv run lessons/ch3/heads.py.
#
# One triangle per head of the 4-head model, as in tools/watch_causal.py: one row per character of your sentence
# (the last 32) as the one asking, one column per character it could look at, later ones grey (masked). The same
# sentence, four different sets of weights: what each head looks for. Click a row in any of them to see that
# character's top guesses, from the 4-head model and from the 1-head model (3.3 again).
# img/3.4-heads.png is this tool's --png; img/3.4-by-place.png and img/3.4-looks-back.png are its --curves, copied.
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

from lessons.ch3 import heads
from lessons.ch3.causal import T, shown
from tinylm.mlp import load
from tinylm.vocab import BOUNDARY, encode, load_vocab

DATA = Path(__file__).parent.parent / "data"
TOP = 6
H = 4
COLORS = ["#2e1a47", "#b5651d", "#1f6b4b", "#8b1a3a"]  # one per head; the first also stands for the 4-head model


def curves(plt):
    with np.load(heads.CURVES) as f:
        c = {name: f[name] for name in f.files}

    # The loss at each place of the window: one head and four, with 3.3's neighbours for scale.
    fig, ax = plt.subplots(figsize=(10, 5))
    places = np.arange(1, T + 1)
    one, four = c["by_place1"], c["by_place4"]
    ax.plot(places, one, "o-", color="#9e7fc0", lw=2, label="1 head of 16 columns (3.3 again)")
    ax.plot(places, four, "o-", color=COLORS[0], lw=2, label="4 heads of 4 columns, the same knobs")
    for value, name, color in [(heads.QKV_UNSEEN, "3.2, 8 back", "tab:gray"),
                               (heads.MLP_UNSEEN, "2.6 MLP, 8 back", "tab:green")]:
        ax.axhline(value, ls="--", color=color)
        ax.text(T + 0.5, value, f"{name}: {value}", va="bottom", fontsize=9)
    ax.set_xlim(0.5, T + 6)
    ax.set_ylim(1.85, 2.7)
    ax.set_xlabel("place in the window: how many characters it can read")
    ax.set_ylabel("loss on unseen text (lower is better)")
    ax.legend(loc="upper right")
    ax.set_title(f"Four heads are better at every place from 5 on: at place 32, {four[-1]:.2f} against one head's"
                 f" {one[-1]:.2f}")
    fig.tight_layout()
    fig.savefig(DATA / "watch_heads_by_place.png", dpi=100)

    # What each head looks at: the last place's weight at each distance back, averaged over unseen windows.
    fig, ax = plt.subplots(figsize=(10, 5))
    k = np.arange(T)
    ax.plot(k, c["one_head"], "o-", color="#9e7fc0", ms=3, lw=2,
            label=f"1 head, 3.3 again  ({float(c['one_start']):.0%} on the word's start)")
    for h in range(H):
        ax.plot(k, c["by_distance"][h], "o-", color=COLORS[h], ms=3,
                label=f"head {h + 1}  ({c['word_start'][h]:.0%} on the word's start)")
    ax.set_xlim(-0.5, 15.5)
    ax.set_xticks(range(16), ["itself"] + [str(i) for i in range(1, 16)])
    ax.set_xlabel("characters back, from the last place of the window (31 back is the first; past 15 is near 0)")
    ax.set_ylabel("average weight")
    ax.legend(loc="upper right", title="the word's start: the space before it, 2 to 8 back")
    ax.set_title("Two kinds of head, all within 4 characters back: on itself, or split with the one before")
    fig.tight_layout()
    fig.savefig(DATA / "watch_heads_looks_back.png", dpi=100)
    print(f"wrote {DATA / 'watch_heads_by_place.png'} and {DATA / 'watch_heads_looks_back.png'}")


def main():
    parser = argparse.ArgumentParser(description="Lesson 3.4's heads, each one's triangle, character by character.")
    parser.add_argument("--prompt", default="Trees are falling do", help="the sentence to start from")
    parser.add_argument("--png", action="store_true", help="write data/watch_heads.png instead of a window")
    parser.add_argument("--curves", action="store_true", help="write the by-place and look-back charts to data/")
    args = parser.parse_args()
    needed = [heads.CURVES] if args.curves else [heads.saved(1), heads.saved(H)]
    for path in needed:
        if not path.exists():
            sys.exit(f"No {path.name} yet: run  uv run lessons/ch3/heads.py  first.")
    if args.png or args.curves:
        matplotlib.use("Agg")  # draw straight to a file, no window
    import matplotlib.pyplot as plt

    DATA.mkdir(exist_ok=True)
    if args.curves:
        curves(plt)
        return

    itos, stoi = load_vocab()
    p4, p1 = load(heads.saved(H)), load(heads.saved(1))
    fig = plt.figure(figsize=(18, 9.5 if not args.png else 6.5))
    bottom = 0.1 if args.png else 0.3
    axes = [fig.add_axes([0.04 + h * 0.24, bottom, 0.21, 0.8 - bottom]) for h in range(H)]
    ax_g = None if args.png else fig.add_axes([0.04, 0.05, 0.45, 0.14])
    state = {"ids": [], "picked": -1}

    def draw():
        ids = state["ids"][-T:]  # the window: the last 32 symbols, places from 0
        n = len(ids)
        A = heads.attention(p4, ids, H)
        later = np.triu(np.ones((n, n), dtype=bool), k=1)
        labels = [shown(itos[i]) for i in ids]
        r = state["picked"] if state["picked"] >= 0 else n - 1
        for h, ax in enumerate(axes):
            cmap = matplotlib.colors.LinearSegmentedColormap.from_list("", ["white", COLORS[h]])
            cmap.set_bad("#d9d9d9")  # the masked places: later characters, weight 0
            ax.clear()
            ax.imshow(np.where(later, np.nan, A[h]), cmap=cmap, vmin=0, vmax=1, aspect="auto")
            ax.set_xticks(range(n), labels, fontsize=8)
            ax.set_yticks(range(n), labels if h == 0 else [], fontsize=8)
            ax.set_title(f"head {h + 1}", color=COLORS[h])
            ax.axhline(r, color="tab:orange", lw=2, alpha=0.5)
        axes[0].set_ylabel("the character asking")
        # The guesses at row r of the window drawn, from both models.
        with torch.no_grad():
            X = torch.tensor([ids])
            z4 = heads.forward(heads.as_tensors(p4), X, H)[1][0, r]
            z1 = heads.forward(heads.as_tensors(p1), X, 1)[1][0, r]
        q4, q1 = torch.softmax(z4.double(), -1).numpy(), torch.softmax(z1.double(), -1).numpy()
        best = np.argsort(q4)[::-1][:TOP]
        line4 = ", ".join(f"'{shown(itos[i])}' {q4[i]:.0%}" for i in best)
        line1 = ", ".join(f"'{shown(itos[i])}' {q1[i]:.0%}" for i in np.argsort(q1)[::-1][:TOP])
        fig.suptitle(f"After '{shown(itos[ids[r]])}' (row {r + 1}): 4 heads guess {line4}\n1 head guesses {line1}",
                     fontsize=12)
        if ax_g is not None:
            ax_g.clear()
            ax_g.bar(np.arange(TOP) - 0.2, q4[best], 0.4, color=COLORS[0], label="4 heads")
            ax_g.bar(np.arange(TOP) + 0.2, q1[best], 0.4, color="#9e7fc0", label="1 head")
            ax_g.set_xticks(range(TOP), [shown(itos[i]) for i in best], fontsize=12)
            ax_g.set_ylim(0, 1)
            ax_g.legend(loc="upper right")
        fig.canvas.draw_idle()

    def set_text(text):
        ids = [BOUNDARY] + encode(text, stoi)
        if len(ids) < 2:  # nothing typed: keep the last picture
            return
        state["ids"], state["picked"] = ids, -1
        draw()

    set_text(args.prompt)
    if args.png:
        fig.savefig(DATA / "watch_heads.png", dpi=100)
        print(f"wrote {DATA / 'watch_heads.png'}")
        return

    from matplotlib.widgets import TextBox

    fig.text(0.55, 0.17, "your sentence (press Enter):")
    box = TextBox(fig.add_axes([0.55, 0.12, 0.3, 0.04]), "", initial=args.prompt)
    box.on_submit(set_text)

    def on_click(event):
        if event.inaxes in axes and event.ydata is not None:
            n = len(state["ids"][-T:])
            state["picked"] = int(np.clip(round(event.ydata), 0, n - 1))
            draw()

    fig.canvas.mpl_connect("button_press_event", on_click)
    plt.show()


if __name__ == "__main__":
    main()
