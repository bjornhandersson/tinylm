# Lesson 3.6's GPT against lesson 2.7's MLP, live: type a sentence and see, character by character, how surprised
# each model was by it.
#   uv run tools/watch_gpt.py                              a window: type in the box and press Enter, click a character
#   uv run tools/watch_gpt.py --prompt "She was born in"   start from another sentence
#   uv run tools/watch_gpt.py --png                        write the picture to data/watch_gpt.png
#   uv run tools/watch_gpt.py --curves                     write the training-curve and by-place charts to data/
# Needs the lesson's model (uv run lessons/ch3/gpt.py) and lesson 2.7's (uv run lessons/ch2/overfit.py).
#
# Top: one pair of bars per character of your sentence (the last 64), each model's surprise at that character: the
# loss −log p of the character that came, given everything before it. Lower is better; a bar near 0 means the model
# was sure of it. The GPT reads up to 64 characters back, the MLP 8. Bottom: the top guesses for the character after
# the one you clicked (the last one at first), from both.
# img/3.6-gpt.png is this tool's --png; img/3.6-curve.png and img/3.6-by-place.png are its --curves, copied.
import argparse
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np

from lessons.ch3 import gpt
from lessons.ch3.causal import shown
from tinylm import mlp as mlp_model
from tinylm.vocab import BOUNDARY, encode, load_vocab

DATA = Path(__file__).parent.parent / "data"
TOP = 6
GPT, MLP = "#1b7f7a", "#1a6b1a"  # teal against 2.7's dark green: the scoreboard's darker teal is too close to it


def curves(plt):
    with np.load(gpt.CURVES) as f:
        c = {name: f[name] for name in f.files}

    # The training curve: unseen loss every tenth of the run, against the MLP's 1.731.
    fig, ax = plt.subplots(figsize=(10, 5))
    steps, loss = c["curve"][:, 0], c["curve"][:, 1]
    ax.plot(steps, loss, "o-", color=GPT, lw=2, label="the GPT, on the first 2,000 unseen windows")
    ax.axhline(gpt.MLP_BIG_UNSEEN, ls="--", color=MLP)
    ax.text(steps[-1], gpt.MLP_BIG_UNSEEN - 0.01, f"2.7's MLP: {gpt.MLP_BIG_UNSEEN}", ha="right", va="top")
    ax.axvline(0.8 * gpt.STEPS, color="#9a9a9a", lw=1)
    ax.text(0.8 * gpt.STEPS, loss.min(), "learning rate\nlowered ", ha="right", va="bottom", fontsize=9,
            color="#666666")
    ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    below = steps[loss < gpt.MLP_BIG_UNSEEN]
    ax.set_xlabel("training step")
    ax.set_ylabel("loss on unseen text (lower is better)")
    ax.legend(loc="lower left")
    ax.set_title(f"The GPT passes 2.7's {gpt.MLP_BIG_UNSEEN} by step {int(below[0]):,} and ends at {loss[-1]:.2f}"
                 " on its first 2,000 unseen windows"
                 if len(below) else f"The GPT ends at {loss[-1]:.2f}, short of 2.7's {gpt.MLP_BIG_UNSEEN}")
    fig.tight_layout()
    fig.savefig(DATA / "watch_gpt_curve.png", dpi=100)

    # The loss at each place of the window: how much reading further back pays, and where it stops.
    fig, ax = plt.subplots(figsize=(10, 5))
    by_place = c["by_place"]
    places = np.arange(1, len(by_place) + 1)
    ax.plot(places, by_place, "o-", color=GPT, ms=3, lw=2, label="the GPT")
    ax.axhline(gpt.MLP_BIG_UNSEEN, ls="--", color=MLP)
    ax.text(len(by_place) + 0.5, gpt.MLP_BIG_UNSEEN, f"2.7's MLP, 8 back: {gpt.MLP_BIG_UNSEEN}", va="bottom",
            fontsize=9)
    ax.axvline(8, color="#9a9a9a", lw=1)
    ax.set_xlim(0.5, len(by_place) + 12)
    ax.set_xlabel("place in the window: how many characters it can read")
    ax.set_ylabel("loss on unseen text (lower is better)")
    ax.legend(loc="upper right")
    ax.axvline(24, color="#9a9a9a", lw=1, ls=":")
    ax.set_title(f"Reading back pays out to about 24 characters, then stops: {by_place[7]:.3f} at place 8,"
                 f" {by_place[23]:.3f} at 24, {by_place[-1]:.3f} at {len(by_place)}")
    fig.tight_layout()
    fig.savefig(DATA / "watch_gpt_by_place.png", dpi=100)
    print(f"wrote {DATA / 'watch_gpt_curve.png'} and {DATA / 'watch_gpt_by_place.png'}")


def main():
    parser = argparse.ArgumentParser(description="Lesson 3.6's GPT against 2.7's MLP, character by character.")
    parser.add_argument("--prompt", default="The river flows through the city of London and into the sea.",
                        help="the sentence to start from")
    parser.add_argument("--png", action="store_true", help="write data/watch_gpt.png instead of a window")
    parser.add_argument("--curves", action="store_true", help="write the two charts to data/")
    args = parser.parse_args()
    needed = [(gpt.CURVES, "ch3/gpt.py")] if args.curves else \
             [(gpt.SAVED, "ch3/gpt.py"), (mlp_model.SAVED_BIG, "ch2/overfit.py")]
    for path, script in needed:
        if not path.exists():
            sys.exit(f"No {path.name} yet: run  uv run lessons/{script}  first.")
    if args.png or args.curves:
        matplotlib.use("Agg")  # draw straight to a file, no window
    import matplotlib.pyplot as plt

    DATA.mkdir(exist_ok=True)
    if args.curves:
        curves(plt)
        return

    itos, stoi = load_vocab()
    g = gpt.as_tensors(mlp_model.load(gpt.SAVED), "cpu")
    m = mlp_model.load(mlp_model.SAVED_BIG)
    fig = plt.figure(figsize=(18, 9))
    ax_s = fig.add_axes([0.04, 0.5, 0.92, 0.38])
    ax_g = fig.add_axes([0.04, 0.08, 0.55, 0.3])
    state = {"ids": [], "picked": -1}

    def draw():
        full = state["ids"]
        off = max(0, len(full) - gpt.T - 1)
        ids = full[off:]  # the last 64 characters to be guessed, and the one before them: what the bars show
        n = len(ids) - 1
        # The surprise at character i + 1, from the whole sentence up to it: each model then reads as far back as it
        # can (the GPT 64, the MLP 8), even for the first bars of a long sentence.
        sg = np.array([-np.log(gpt.next_probs(g, full[: off + i + 1])[ids[i + 1]]) for i in range(n)])
        sm = np.array([-np.log(mlp_model.next_probs(m, full[: off + i + 1])[ids[i + 1]]) for i in range(n)])
        r = state["picked"] if state["picked"] >= 0 else n - 1
        k = np.arange(n)
        ax_s.clear()
        ax_s.bar(k - 0.2, sm, 0.4, color=MLP, label=f"2.7's MLP, 8 back: {sm.mean():.2f} on average")
        ax_s.bar(k + 0.2, sg, 0.4, color=GPT, label=f"the GPT, 64 back: {sg.mean():.2f} on average")
        ax_s.axvspan(r - 0.5, r + 0.5, color="tab:orange", alpha=0.15)
        ax_s.set_xticks(k, [shown(itos[i]) for i in ids[1:]], fontsize=10)
        ax_s.set_xlim(-0.6, n - 0.4)
        ax_s.set_ylim(0, 1.15 * max(sm.max(), sg.max()))
        ax_s.set_ylabel("surprise, −log p (lower is better)")
        ax_s.legend(loc="upper left", ncol=2)
        ax_s.set_title("How surprised each model was by each character of your sentence")
        qg, qm = gpt.next_probs(g, full[: off + r + 2]), mlp_model.next_probs(m, full[: off + r + 2])
        best = np.argsort(qg)[::-1][:TOP]
        ax_g.clear()
        ax_g.bar(np.arange(TOP) - 0.2, qm[best], 0.4, color=MLP, label="2.7's MLP")
        ax_g.bar(np.arange(TOP) + 0.2, qg[best], 0.4, color=GPT, label="the GPT")
        ax_g.set_xticks(range(TOP), [shown(itos[i]) for i in best], fontsize=12)
        ax_g.set_ylim(0, 1)
        ax_g.set_ylabel("probability")
        ax_g.legend(loc="upper right")
        line = ", ".join(f"'{shown(itos[i])}' {qg[i]:.0%}" for i in best)
        fig.suptitle(f"After '{shown(itos[ids[r + 1]])}' the GPT guesses {line}", fontsize=13)
        fig.canvas.draw_idle()

    def set_text(text):
        ids = [BOUNDARY] + encode(text, stoi)
        if len(ids) < 2:  # nothing typed: keep the last picture
            return
        state["ids"], state["picked"] = ids, -1
        draw()

    set_text(args.prompt)
    if args.png:
        fig.savefig(DATA / "watch_gpt.png", dpi=100)
        print(f"wrote {DATA / 'watch_gpt.png'}")
        return

    from matplotlib.widgets import TextBox

    fig.text(0.64, 0.3, "your sentence (press Enter):")
    box = TextBox(fig.add_axes([0.64, 0.24, 0.32, 0.04]), "", initial=args.prompt)
    box.on_submit(set_text)

    def on_click(event):
        if event.inaxes is ax_s and event.xdata is not None:
            n = len(state["ids"][-gpt.T - 1 :]) - 1
            state["picked"] = int(np.clip(round(event.xdata), 0, n - 1))
            draw()

    fig.canvas.mpl_connect("button_press_event", on_click)
    plt.show()


if __name__ == "__main__":
    main()
