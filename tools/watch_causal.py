# Lesson 3.3's masked attention, live: type a sentence and see the triangle, every character's weights over itself
# and what came before.
#   uv run tools/watch_causal.py                           a window: type in the box and press Enter, click a row
#   uv run tools/watch_causal.py --prompt "She was born in"  start from another sentence
#   uv run tools/watch_causal.py --png                     write the grids to data/watch_causal.png
#   uv run tools/watch_causal.py --curves                  write part 2's and part 4's charts to data/
# Needs the models of lessons 3.2 and 3.3: uv run lessons/ch3/qkv.py, then uv run lessons/ch3/causal.py.
#
# Left, lesson 3.3: one row per character of your sentence (the last 32), as the one asking; one column per
# character it could look at. Everything right of the diagonal is a later character: masked, grey, weight 0.
# Right, lesson 3.2 for the same sentence: each row's 8 characters back, as in tools/watch_attention.py.
# Click a row to see that character's top guesses from both models.
# img/3.3-triangle.png is this tool's --png; img/3.3-cheat.png and img/3.3-by-place.png are its --curves, copied.
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

from lessons.ch3 import causal, qkv
from lessons.ch3.causal import shown
from tinylm.mlp import load
from tinylm.vocab import BOUNDARY, encode, load_vocab

DATA = Path(__file__).parent.parent / "data"
TOP = 6


def curves(plt):
    # Part 2's and part 4's losses by place, saved by the lesson, as two charts.
    with np.load(causal.CURVES) as f:
        by_place, peek, honest = f["by_place"], f["peek"], f["honest"]
    places = np.arange(1, causal.T + 1)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(places, peek, "o-", color="tab:red", label="no mask, allowed to peek (as in its training)")
    ax.plot(places, honest, "o-", color="tab:gray", label="the same model, not allowed to peek")
    ax.axhline(4.317, ls="--", color="black")
    ax.text(1, 4.6, "knowing nothing: 4.317")
    ax.set_xlabel("place in the window (place 32 has nothing after it to peek at)")
    ax.set_ylabel("loss on unseen text (lower is better)")
    ax.legend(loc="upper right")
    ax.set_title(f"No look-ahead: allowed to peek it scores {peek[:-1].mean():.2f}, a cheat; not allowed, "
                 f"{honest[:-1].mean():.1f}, worse than knowing nothing")
    fig.tight_layout()
    fig.savefig(DATA / "watch_causal_cheat.png", dpi=100)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(places, by_place, "o-", color="#2e1a47", lw=2, label="3.3: masked, with positions")
    for value, name, color in [(causal.BIGRAM_UNSEEN, "bigram", "tab:orange"),
                               (causal.QKV_UNSEEN, "3.2, 8 back", "#4b1f6b"),
                               (causal.MLP_UNSEEN, "2.6 MLP, 8 back", "tab:green"),
                               (causal.MLP_BIG_UNSEEN, "2.7 bigger MLP", "#1a6b1a")]:
        ax.axhline(value, ls="--", color=color)
        ax.text(causal.T + 0.5, value, f"{name}: {value}", va="bottom", fontsize=9)
    ax.axvline(causal.FIRST_SCORED, color="gray", lw=0.8)
    ax.text(causal.FIRST_SCORED + 0.3, by_place.max() - 0.03, "scored from here (8 characters to read)", fontsize=9)
    ax.set_xlim(0.5, causal.T + 6)
    ax.set_xlabel("place in the window: how many characters it can read")
    ax.set_ylabel("loss on unseen text (lower is better)")
    ax.legend(loc="upper right")
    ax.set_title(f"It can read 32 characters but gains little past 4: {by_place[3]:.2f} at place 4,"
                 f" {by_place[15]:.2f} at 16, {by_place[-1]:.2f} at 32")
    fig.tight_layout()
    fig.savefig(DATA / "watch_causal_by_place.png", dpi=100)
    print(f"wrote {DATA / 'watch_causal_cheat.png'} and {DATA / 'watch_causal_by_place.png'}")


def main():
    parser = argparse.ArgumentParser(description="Lesson 3.3's triangle of attention, character by character.")
    parser.add_argument("--prompt", default="Trees are falling do", help="the sentence to start from")
    parser.add_argument("--png", action="store_true", help="write data/watch_causal.png instead of a window")
    parser.add_argument("--curves", action="store_true", help="write part 2's and part 4's charts to data/")
    args = parser.parse_args()
    needed = [(causal.SAVED, "lessons/ch3/causal.py"), (qkv.SAVED, "lessons/ch3/qkv.py")]
    if args.curves:
        needed = [(causal.CURVES, "lessons/ch3/causal.py")]
    for path, lesson in needed:
        if not path.exists():
            sys.exit(f"No {path.name} yet: run  uv run {lesson}  first.")
    if args.png or args.curves:
        matplotlib.use("Agg")  # draw straight to a file, no window
    import matplotlib.pyplot as plt

    DATA.mkdir(exist_ok=True)
    if args.curves:
        curves(plt)
        return

    itos, stoi = load_vocab()
    p, p32 = load(causal.SAVED), load(qkv.SAVED)
    fig = plt.figure(figsize=(16, 9.5 if not args.png else 8))
    bottom = 0.08 if args.png else 0.27
    ax_t = fig.add_axes([0.05, bottom, 0.5, 0.84 - bottom])
    ax_q = fig.add_axes([0.62, bottom, 0.2, 0.84 - bottom])
    ax_g = None if args.png else fig.add_axes([0.05, 0.05, 0.5, 0.12])
    state = {"ids": [], "picked": -1}
    grey = matplotlib.colormaps["Purples"].copy()
    grey.set_bad("#d9d9d9")  # the masked places: later characters, weight 0

    def draw():
        ids = state["ids"][-causal.T :]  # the window: the last 32 symbols, places from 0
        n = len(ids)
        A = causal.attention(p, ids)
        shown_A = np.where(np.triu(np.ones((n, n), dtype=bool), k=1), np.nan, A)
        labels = [shown(itos[i]) for i in ids]
        ax_t.clear()
        ax_t.imshow(shown_A, cmap=grey, vmin=0, vmax=1, aspect="auto")
        ax_t.set_xticks(range(n), labels, fontsize=9)
        ax_t.set_yticks(range(n), labels, fontsize=9)
        ax_t.set_xlabel("the characters it can look at (grey: later, masked)")
        ax_t.set_ylabel("the character asking")
        ax_t.set_title("3.3: every character asks, none sees ahead: a triangle")
        # 3.2's grid for the same characters: each row's 8 back (3.2 reads only 8).
        full = state["ids"]
        offset = len(full) - n
        G = np.array([qkv.attention(p32, full[: offset + t + 1]) for t in range(n)])
        ax_q.clear()
        ax_q.imshow(G, cmap="Purples", vmin=0, vmax=1, aspect="auto")
        ax_q.set_xticks(range(8), [str(8 - j) for j in range(8)])
        ax_q.set_yticks(range(n), labels, fontsize=9)
        ax_q.set_xlabel("characters back (1 = itself)")
        ax_q.set_title("3.2, for comparison:\n8 back only")
        r = state["picked"] if state["picked"] >= 0 else n - 1
        for ax in (ax_t, ax_q):
            ax.axhline(r, color="tab:orange", lw=2, alpha=0.5)
        upto = full[: offset + r + 1]
        # 3.3's guess at row r of the window drawn (its place in this window, not a fresh window ending there).
        z = causal.forward(p, np.array([ids]))[-1][0, r]
        p3 = np.exp(z - z.max())
        p3 /= p3.sum()
        p2 = qkv.next_probs(p32, upto)
        best = np.argsort(p3)[::-1][:TOP]
        line = ", ".join(f"'{shown(itos[i])}' {p3[i]:.0%}" for i in best)
        line2 = ", ".join(f"'{shown(itos[i])}' {p2[i]:.0%}" for i in np.argsort(p2)[::-1][:TOP])
        fig.suptitle(f"After '{shown(itos[ids[r]])}' (row {r + 1}): 3.3 guesses {line}\n3.2 guessed {line2}",
                     fontsize=12)
        if ax_g is not None:
            ax_g.clear()
            ax_g.bar(np.arange(TOP) - 0.2, p3[best], 0.4, color="#2e1a47", label="3.3")
            ax_g.bar(np.arange(TOP) + 0.2, p2[best], 0.4, color="#9e7fc0", label="3.2")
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
        fig.savefig(DATA / "watch_causal.png", dpi=100)
        print(f"wrote {DATA / 'watch_causal.png'}")
        return

    from matplotlib.widgets import TextBox

    fig.text(0.62, 0.17, "your sentence (press Enter):")
    box = TextBox(fig.add_axes([0.62, 0.12, 0.3, 0.04]), "", initial=args.prompt)
    box.on_submit(set_text)

    def on_click(event):
        if event.inaxes in (ax_t, ax_q) and event.ydata is not None:
            n = len(state["ids"][-causal.T :])
            state["picked"] = int(np.clip(round(event.ydata), 0, n - 1))
            draw()

    fig.canvas.mpl_connect("button_press_event", on_click)
    plt.show()


if __name__ == "__main__":
    main()
