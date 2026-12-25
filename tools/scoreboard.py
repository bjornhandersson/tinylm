# The scoreboard picture for README.md: every model's loss as a bar. Writes img/scoreboard.png.
# A lesson that adds a model adds it as one row here, and one row to the table in README.md.
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to a file, no window
import matplotlib.pyplot as plt

# (model, chapter, loss in nats per symbol, the text the loss is measured on)
ROWS = [
    ("knows nothing", 0, 4.317, "the counted text"),
    ("frequencies only", 0, 3.223, "the counted text"),
    ("bigram", 0, 2.566, "the counted text"),
    ("bigram, clean text", 2, 2.527, "the cleaned\ncounted text"),
    ("bigram, learned", 2, 2.528, "the cleaned\ncounted text"),
]
# One model reached two ways gets one colour: the learned bigram's table is found by gradient descent
# instead of by counting (lesson 2.2). Its 0.001 more is the loop not quite done, not a different model.
SAME = {"bigram, clean text": "#e08a1e", "bigram, learned": "#e08a1e"}

if __name__ == "__main__":
    names = [f"{model}\n(chapter {chapter})" for model, chapter, _, _ in ROWS]
    losses = [loss for _, _, loss, _ in ROWS]
    fig, ax = plt.subplots(figsize=(max(6, 1.6 * len(ROWS)), 4.2))
    bars = ax.bar(names, losses, color=[SAME.get(model, "#2f6db3") for model, _, _, _ in ROWS], width=0.6)
    for bar, (_, _, loss, text) in zip(bars, ROWS):
        x = bar.get_x() + bar.get_width() / 2
        ax.text(x, loss + 0.05, f"{loss:.3f}", ha="center")
        ax.text(x, 0.1, f"measured on\n{text}", ha="center", color="white", fontsize=8)
    for bar, (model, _, loss, _) in zip(bars, ROWS):
        if model == "bigram, learned":
            ax.text(bar.get_x() + bar.get_width() / 2, loss + 0.45, "same model,\nfound by training", ha="center",
                    fontsize=8, color="#b06000")
    ax.text(0.98, 0.95, "lower is better", transform=ax.transAxes, ha="right", va="top", fontsize=15,
            fontweight="bold", color="tab:green")
    ax.set_ylabel("loss, nats per symbol (lower is better)")
    ax.set_ylim(0, max(losses) * 1.12)
    ax.set_title("tinylm scoreboard")
    fig.tight_layout()
    img = Path(__file__).parent.parent / "img"
    img.mkdir(exist_ok=True)
    fig.savefig(img / "scoreboard.png", dpi=110)
    print("Wrote img/scoreboard.png")
