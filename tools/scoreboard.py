# The scoreboard picture for README.md: every model's loss as a bar. Writes img/scoreboard.png.
# A lesson that adds a model adds it as one row here, and one row to the table in README.md.
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to a file, no window
import matplotlib.pyplot as plt

# (model, chapter, loss in nats per symbol, the text the loss is measured on, measured on the text it learned from?)
# Until lesson 2.4 every counted model's loss was measured on the very text it was counted from (hatched bars).
# From 2.4 on, a model is measured on the validation articles it never saw (lesson 2.4's split).
# From 3.3 on, a model that reads a window of T characters is scored on windows that move T - 7 at a time, scoring
# places 8 to T: every unseen character is scored once, each with at least 8 characters before it, never less than
# the 8-character models had (lessons/ch3/causal.py's scoreboard_loss). 3.6's "beats 1.731" is measured this way.
ROWS = [
    ("knows nothing", 0, 4.317, "any text:\nit learned nothing", False),
    ("frequencies only", 0, 3.223, "the text it\nwas counted from", True),
    ("bigram", 0, 2.566, "the text it\nwas counted from", True),
    ("bigram, clean text", 2, 2.527, "the cleaned text it\nwas counted from", True),
    ("bigram, learned", 2, 2.528, "the cleaned text\nit learned from", True),
    ("bigram, unseen text", 2, 2.526, "unseen articles\n(lesson 2.4)", False),
    ("bigram, 2-number\nembeddings", 2, 2.726, "unseen articles", False),
    ("MLP, 8 characters\nback", 2, 1.878, "unseen articles", False),
    ("MLP, 500 neurons,\ngain lowered", 2, 1.731, "unseen articles", False),
    ("8 characters averaged,\nweights by place", 3, 2.077, "unseen articles", False),
    ("attention: queries,\nkeys, values, + place", 3, 2.075, "unseen articles", False),
    ("attention, masked,\npositions, 32 back", 3, 2.095, "unseen articles", False),
    ("attention, 4 heads,\nthe same knobs", 3, 2.050, "unseen articles", False),
    ("one block: residuals,\nlayer norm, MLP", 3, 1.938, "unseen articles", False),
    ("the GPT: 4 blocks,\n128 wide, 64 back", 3, 1.391, "unseen articles", False),
]
# One model reached two ways gets one colour: the learned bigram's table is found by gradient descent
# instead of by counting (lesson 2.2). Its 0.001 more is the loop not quite done, not a different model.
# Lesson 2.4's row is that model again, counted on 90% of the articles and measured on the other 10%.
SAME = {"bigram, clean text": "#e08a1e", "bigram, learned": "#e08a1e", "bigram, unseen text": "#e08a1e"}
# Lesson 2.6's MLP gets a colour of its own, green: the first model that beats the bigram.
SAME["MLP, 8 characters\nback"] = "#2ca02c"
# Lesson 2.7's is the same kind of model, bigger and trained with the gain lowered at the end: a darker green.
SAME["MLP, 500 neurons,\ngain lowered"] = "#1a6b1a"
# Lesson 3.1's weighted average, the first step to attention: a colour of its own, purple.
SAME["8 characters averaged,\nweights by place"] = "#7b3fa0"
# Lesson 3.2's attention is the same blend with its weights worked out from the text: a darker purple.
SAME["attention: queries,\nkeys, values, + place"] = "#4b1f6b"
# Lesson 3.3's adds positions and the mask, and reads 32 characters: darker still.
SAME["attention, masked,\npositions, 32 back"] = "#2e1a47"
# Lesson 3.4's is 3.3's model with its attention split into four heads: the same knobs, a new idea, a colour of its
# own, deep blue.
SAME["attention, 4 heads,\nthe same knobs"] = "#1f3a6b"
# Lesson 3.5's block puts 3.4's heads and an MLP on one stream: the first whole transformer block, teal.
SAME["one block: residuals,\nlayer norm, MLP"] = "#1b7f7a"
# Lesson 3.6's GPT is that block stacked four times and made wider: the same kind of model, bigger, a darker teal.
SAME["the GPT: 4 blocks,\n128 wide, 64 back"] = "#0f5550"

if __name__ == "__main__":
    names = [f"{model}\n(chapter {chapter})\n\nmeasured on\n{text}" for model, chapter, _, text, _ in ROWS]
    losses = [loss for _, _, loss, _, _ in ROWS]
    fig, ax = plt.subplots(figsize=(max(6, 1.8 * len(ROWS)), 5.2))
    bars = ax.bar(names, losses, color=[SAME.get(model, "#2f6db3") for model, _, _, _, _ in ROWS], width=0.6,
                  edgecolor="white")
    for bar, row in zip(bars, ROWS):
        if row[4]:
            bar.set_hatch("//")
    for bar, (_, _, loss, _, _) in zip(bars, ROWS):
        ax.text(bar.get_x() + bar.get_width() / 2, loss + 0.05, f"{loss:.3f}", ha="center")
    for bar, (model, _, loss, _, _) in zip(bars, ROWS):
        note = {"bigram, learned": "same model,\nfound by training",
                "bigram, unseen text": "counted on 90%,\nthe honest test",
                "bigram, 2-number\nembeddings": "worse on purpose:\npays off in 2.6",
                "MLP, 8 characters\nback": "8 characters of\ncontext",
                "MLP, 500 neurons,\ngain lowered": "learning rate\n1, then 0.1",
                "8 characters averaged,\nweights by place": "worse on purpose:\na learned filter,\nnot yet attention",
                "attention: queries,\nkeys, values, + place": "weights from\nthe text: almost\nno gain yet",
                "attention, masked,\npositions, 32 back": "reads 32, gains\nlittle past 4",
                "attention, 4 heads,\nthe same knobs": "4 heads beat 1\non every\nstart tried",
                "one block: residuals,\nlayer norm, MLP": "beats 3.4 on\nevery start, about\nthe same knobs",
                "the GPT: 4 blocks,\n128 wide, 64 back": "beats 1.731;\nmostly size:\n39× the knobs"}
        if model in note:
            ax.text(bar.get_x() + bar.get_width() / 2, loss + 0.45, note[model], ha="center", fontsize=8,
                    color="#b06000")
    ax.text(0.98, 0.84, "hatched: measured on the text it learned from", transform=ax.transAxes, ha="right",
            va="top", fontsize=9)
    ax.text(0.98, 0.95, "lower is better", transform=ax.transAxes, ha="right", va="top", fontsize=15,
            fontweight="bold", color="tab:green")
    ax.set_ylabel("loss, nats per symbol (lower is better)")
    ax.set_ylim(0, max(losses) * 1.12)
    ax.set_title("tinylm scoreboard, Chapter 3: four blocks stacked, a tiny GPT, beat 2.7's MLP's 1.731 on both"
                 " starts tried; this run 1.391")
    fig.tight_layout()
    img = Path(__file__).parent.parent / "img"
    img.mkdir(exist_ok=True)
    fig.savefig(img / "scoreboard.png", dpi=110)
    print("Wrote img/scoreboard.png")
