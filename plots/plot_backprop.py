# Pictures for lesson 1.3: writes img/1.3-backprop.png. Drawing only; the lesson itself is backprop.py.
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to files, no window
import matplotlib.pyplot as plt

from lessons.ch1.backprop import build_L, build_shared
from plots.plot_graph import draw

IMG = Path(__file__).parent.parent / "img"


if __name__ == "__main__":
    IMG.mkdir(exist_ok=True)
    L = build_L(2.0, -3.0, 10.0, -2.0)
    L.backward()
    shared = build_shared(2.0, -3.0, 10.0)
    shared.backward()
    fig, (left, right) = plt.subplots(1, 2, figsize=(15, 4.8))
    draw(left, L, "L = (a·b + c)·k: each grad is how much L moves per nudge", grads=True)
    draw(right, shared, "L = f·(f + c): f collects from both uses", grads=True)
    fig.tight_layout()
    fig.savefig(IMG / "1.3-backprop.png", dpi=120)
    print("wrote", IMG / "1.3-backprop.png")
