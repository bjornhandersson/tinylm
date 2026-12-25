# Pictures for lesson 1.2: writes img/1.2-graph.png. Drawing only; the lesson itself is value.py.
#
# Drawn by hand with matplotlib: a box per Value (its name and number), and a small circle for the operation
# that made it. The circle is part of the Value it points into (its op); it gets its own shape only to make
# the picture easier to read.
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to files, no window
import matplotlib.pyplot as plt

from value import Value, example, walk

IMG = Path(__file__).parent / "img"
STEP = 2.4  # horizontal distance between columns
BOX_W, BOX_H = 1.1, 0.5


def layout(root):
    # Where each Value goes. Columns: a computed Value one column right of its rightmost input, and a leaf
    # (a number we typed in) one column left of the leftmost operation that uses it. Rows: the leaves one per row,
    # and every other Value halfway between the Values it was made from.
    values, edges = walk(root)
    col = {}

    def column(v):
        if not v.inputs:
            return 0  # for now; leaves are moved next to their operation below
        if v not in col:
            col[v] = 1 + max(column(x) for x in v.inputs)
        return col[v]

    column(root)
    for x, v in edges:
        if not x.inputs:
            col[x] = min(col.get(x, col[v] - 1), col[v] - 1)

    y, next_row = {}, [0]

    def place(v):
        if v in y:
            return
        for x in v.inputs:
            place(x)
        if v.inputs:
            y[v] = sum(y[x] for x in v.inputs) / len(v.inputs)
        else:
            y[v] = -next_row[0]
            next_row[0] += 1

    place(root)
    return {v: (col.get(v, 0) * STEP, y[v]) for v in values}  # a lone leaf has no column yet: 0


def draw(ax, root, title, grads=False):
    # grads=True (lesson 1.3) adds each Value's grad, in red, under its number, in a taller box.
    pos = layout(root)
    _, edges = walk(root)
    box_h = BOX_H * 1.6 if grads else BOX_H
    for v, (x, y) in pos.items():
        leaf = not v.inputs
        ax.add_patch(plt.Rectangle((x - BOX_W / 2, y - box_h / 2), BOX_W, box_h, lw=1.5, ec="black",
                                   fc="#dbe9f6" if leaf else "#fde7c8"))
        if grads:
            ax.text(x, y + 0.14, f"{v.label} = {v.data:g}", ha="center", va="center", fontsize=11)
            ax.text(x, y - 0.17, f"grad {v.grad:g}", ha="center", va="center", fontsize=10, color="#c0392b")
        else:
            ax.text(x, y, f"{v.label} = {v.data:g}", ha="center", va="center", fontsize=11)
        if v.op:
            # The operation's circle, just left of its Value, with an arrow into the box.
            ox = x - BOX_W / 2 - 0.45
            ax.add_patch(plt.Circle((ox, y), 0.2, lw=1.5, ec="black", fc="white"))
            ax.text(ox, y, v.op, ha="center", va="center", fontsize=12)
            ax.annotate("", xy=(x - BOX_W / 2, y), xytext=(ox + 0.2, y), arrowprops=dict(arrowstyle="->", lw=1.5))
    # One arrow per edge, from an input's box to the circle of the operation that used it. When the same input
    # is used twice (a + a), its two arrows are bent apart so both can be seen.
    count = {}
    for src, dst in edges:
        n = count.get((src, dst), 0)
        count[(src, dst)] = n + 1
        bend = 0 if edges.count((src, dst)) == 1 else (0.35 if n == 0 else -0.35)
        (x0, y0), (x1, y1) = pos[src], pos[dst]
        ax.annotate("", xy=(x1 - BOX_W / 2 - 0.65, y1), xytext=(x0 + BOX_W / 2, y0),
                    arrowprops=dict(arrowstyle="->", lw=1.5, color="#555", connectionstyle=f"arc3,rad={bend}"))
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - 0.9, max(xs) + 0.9)
    ax.set_ylim(min(ys) - 0.8, max(ys) + 0.8)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=12)


if __name__ == "__main__":
    IMG.mkdir(exist_ok=True)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [3, 1.3]})
    draw(left, example(), "L = (a·b + c)·k: the graph L remembers")
    a = Value(2.0, label="a")
    h = a + a
    h.label = "h"
    draw(right, h, "h = a + a: one a, two edges")
    fig.tight_layout()
    fig.savefig(IMG / "1.2-graph.png", dpi=120)
    print("wrote", IMG / "1.2-graph.png")
