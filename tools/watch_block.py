# Lesson 3.5's block, live: type a sentence and see, at every place, what attention and the MLP add to the stream,
# and switch either off to see what the guesses lose.
#   uv run tools/watch_block.py                              a window: type in the box and press Enter, click a place
#   uv run tools/watch_block.py --prompt "She was born in"   start from another sentence
#   uv run tools/watch_block.py --png                        write the picture to data/watch_block.png
#   uv run tools/watch_block.py --curves                     write the by-place and pieces charts to data/
# Needs the lesson's model: uv run lessons/ch3/block.py (and 3.4's for the comparison: uv run lessons/ch3/heads.py).
#
# Top: one group of three bars per character of your sentence (the last 32), the lengths of three vectors of 16
# numbers at that place: the stream as it comes in (C + P), what attention adds to it and what the MLP adds. Untick
# a piece and its correction is computed but not added, in the trained block, nothing retrained. Bottom: the top
# guesses for the next character after the place you clicked (the last one at first), from the block as switched,
# and from 3.4's four heads for comparison.
# img/3.5-block.png is this tool's --png; img/3.5-by-place.png and img/3.5-pieces.png are its --curves, copied.
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np

from lessons.ch3 import block, heads
from lessons.ch3.causal import T, shown
from tinylm.mlp import load
from tinylm.vocab import BOUNDARY, encode, load_vocab

DATA = Path(__file__).parent.parent / "data"
TOP = 6
IN, ATTENTION, MLP, OLD = "#9a9a9a", "#2e1a47", "#1a6b1a", "#b5651d"  # the stream in, attention, the MLP, 3.4


def curves(plt):
    with np.load(block.CURVES) as f:
        c = {name: f[name] for name in f.files}

    # The loss at each place of the window: the block against 3.4.
    fig, ax = plt.subplots(figsize=(10, 5))
    places = np.arange(1, T + 1)
    ax.plot(places, c["by_place_34"], "o-", color=OLD, lw=2, label="3.4: four heads, 200 tanh readout, 20,955 knobs")
    ax.plot(places, c["by_place"], "o-", color=ATTENTION, lw=2, label="one block, 21,019 knobs")
    ax.axhline(block.MLP_UNSEEN, ls="--", color="tab:green")
    ax.text(T + 0.5, block.MLP_UNSEEN, f"2.6 MLP, 8 back: {block.MLP_UNSEEN}", va="bottom", fontsize=9)
    ax.set_xlim(0.5, T + 6)
    ax.set_xlabel("place in the window: how many characters it can read")
    ax.set_ylabel("loss on unseen text (lower is better)")
    ax.legend(loc="upper right")
    title = ("One block is better than 3.4 at every place, with about the same knobs: at place 32,"
             " {by_place:.2f} against {by_place_34:.2f}")
    ax.set_title(title.format(**{k: float(v[-1]) for k, v in c.items() if k.startswith("by_place")}))
    fig.tight_layout()
    fig.savefig(DATA / "watch_block_by_place.png", dpi=100)

    # What each piece is worth: the loss with each one taken out and the block retrained without it.
    fig, ax = plt.subplots(figsize=(10, 5))
    names, values, colors = list(c["worth_names"]), c["worth_values"], list(c["worth_colors"])
    y = np.arange(len(names))[::-1]
    ax.barh(y, values, color=colors)
    for yi, v in zip(y, values):
        ax.text(v + 0.01, yi, f"{v:.3f}", va="center", fontsize=9)
    ax.axvline(values[0], color="black", lw=1)
    ax.set_yticks(y, names, fontsize=9)
    ax.set_xlim(1.8, max(values) + 0.25)
    ax.set_xlabel("loss on unseen text (lower is better)")
    loss = dict(zip(names, values))
    cost = {name: loss[name] - values[0] for name in names}  # names[0] is the block itself
    ax.set_title(f"The block needs its MLP; the residuals cost more than layer norm, both small next to it\n(retrained"
                 f" without each, seed 0: the MLP {cost[names[3]]:+.2f}, the residuals {cost[names[1]]:+.2f},"
                 f" layer norm {cost[names[2]]:+.2f})", fontsize=11)
    fig.tight_layout()
    fig.savefig(DATA / "watch_block_pieces.png", dpi=100)
    print(f"wrote {DATA / 'watch_block_by_place.png'} and {DATA / 'watch_block_pieces.png'}")


def main():
    parser = argparse.ArgumentParser(description="Lesson 3.5's block: what each piece adds, place by place.")
    parser.add_argument("--prompt", default="He was the first presid", help="the sentence to start from")
    parser.add_argument("--png", action="store_true", help="write data/watch_block.png instead of a window")
    parser.add_argument("--curves", action="store_true", help="write the by-place and pieces charts to data/")
    args = parser.parse_args()
    needed = [(block.CURVES, "block.py")] if args.curves else [(block.SAVED, "block.py"), (heads.saved(4), "heads.py")]
    for path, script in needed:
        if not path.exists():
            sys.exit(f"No {path.name} yet: run  uv run lessons/ch3/{script}  first.")
    if args.png or args.curves:
        matplotlib.use("Agg")  # draw straight to a file, no window
    import matplotlib.pyplot as plt

    DATA.mkdir(exist_ok=True)
    if args.curves:
        curves(plt)
        return

    itos, stoi = load_vocab()
    p, p34 = load(block.SAVED), load(heads.saved(4))
    fig = plt.figure(figsize=(16, 9))
    ax_s = fig.add_axes([0.05, 0.5, 0.9, 0.38])
    ax_g = fig.add_axes([0.05, 0.08, 0.55, 0.3])
    state = {"ids": [], "picked": -1, "off": set()}

    def draw():
        ids = state["ids"][-T:]  # the window: the last 32 symbols, places from 0
        n = len(ids)
        off = tuple(state["off"])
        s = block.sizes(p, ids, off=off)
        r = state["picked"] if state["picked"] >= 0 else n - 1
        k = np.arange(n)
        ax_s.clear()
        ax_s.bar(k - 0.27, s["in"][0], 0.27, color=IN, label="the stream as it comes in: C + P")
        ax_s.bar(k, s["attention"][0], 0.27, color=ATTENTION, label="what attention adds")
        ax_s.bar(k + 0.27, s["mlp"][0], 0.27, color=MLP, label="what the MLP adds")
        ax_s.axvspan(r - 0.5, r + 0.5, color="tab:orange", alpha=0.15)
        ax_s.set_xticks(k, [shown(itos[i]) for i in ids], fontsize=10)
        ax_s.set_xlim(-0.6, n - 0.4)
        ax_s.set_ylabel("length of the 16 numbers")
        ax_s.set_ylim(0, 1.2 * max(s["in"].max(), s["attention"].max(), s["mlp"].max()))  # room for the legend
        ax_s.legend(loc="upper left", fontsize=9, ncol=3)
        ax_s.set_title("At every place, three vectors of 16 numbers: their lengths (a piece switched off adds 0)")
        # The guesses after place r, from the block as switched and from 3.4.
        q = block.next_probs(p, ids[: r + 1], off=off)
        q34 = heads.next_probs(p34, ids[: r + 1], 4)
        best = np.argsort(q)[::-1][:TOP]
        ax_g.clear()
        ax_g.bar(np.arange(TOP) - 0.2, q[best], 0.4, color=ATTENTION, label="the block" + (
            f", {' and '.join(sorted(state['off']))} off" if off else ""))
        ax_g.bar(np.arange(TOP) + 0.2, q34[best], 0.4, color=OLD, label="3.4's four heads")
        ax_g.set_xticks(range(TOP), [shown(itos[i]) for i in best], fontsize=12)
        ax_g.set_ylim(0, 1)
        ax_g.set_ylabel("probability")
        ax_g.legend(loc="upper right")
        line = ", ".join(f"'{shown(itos[i])}' {q[i]:.0%}" for i in best)
        fig.suptitle(f"After '{shown(itos[ids[r]])}' (place {r + 1}) the block guesses {line}", fontsize=13)
        fig.canvas.draw_idle()

    def set_text(text):
        ids = [BOUNDARY] + encode(text, stoi)
        if len(ids) < 2:  # nothing typed: keep the last picture
            return
        state["ids"], state["picked"] = ids, -1
        draw()

    set_text(args.prompt)
    if args.png:
        fig.savefig(DATA / "watch_block.png", dpi=100)
        print(f"wrote {DATA / 'watch_block.png'}")
        return

    from matplotlib.widgets import CheckButtons, TextBox

    fig.text(0.66, 0.36, "your sentence (press Enter):")
    box = TextBox(fig.add_axes([0.66, 0.3, 0.3, 0.04]), "", initial=args.prompt)
    box.on_submit(set_text)
    fig.text(0.66, 0.22, "switch a piece off in the trained block:")
    checks = CheckButtons(fig.add_axes([0.66, 0.08, 0.2, 0.12]), ["attention", "mlp"], [True, True])

    def on_check(label):
        state["off"] ^= {label}  # ticked = on; unticking adds it to the switched-off set
        draw()

    checks.on_clicked(on_check)

    def on_click(event):
        if event.inaxes is ax_s and event.xdata is not None:
            n = len(state["ids"][-T:])
            state["picked"] = int(np.clip(round(event.xdata), 0, n - 1))
            draw()

    fig.canvas.mpl_connect("button_press_event", on_click)
    plt.show()


if __name__ == "__main__":
    main()
