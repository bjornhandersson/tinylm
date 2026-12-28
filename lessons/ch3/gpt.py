# Lesson 3.6: a tiny character GPT. Lesson 3.5's block, stacked four times and made wider, beats lesson 2.7's MLP.
#
# What to expect, up front: the GPT scores 1.391 on unseen text, 2.7's MLP 1.731 (lower is better): 0.34 better,
# with 818,763 knobs and about 10 minutes on the Mac's GPU. Much of that is plain size: one block this wide and this
# long already scores 1.587, and one block with about the same knobs (818,639, a wider MLP) 1.451. Stacking four
# blocks instead adds the last 0.06, about twice the noise between starts. The model reads up to 64 back, but past
# about 24 characters it gains almost nothing more.
#
# Stacking blocks. 3.5's block reads the stream and adds two corrections to it: what attention gathered from earlier
# places, then what the MLP worked out at each place. Its output is a stream of the same shape as its input, so
# another block can read it and add its own corrections, and another after that. A GPT is that: blocks in a row,
# each with its own knobs, all writing into one stream. The second block's attention can look back at what the first
# block wrote at every earlier place: not just "which characters came before", but "what was already worked out
# there". Layer norm before every piece keeps each block reading the stream at the same size, however much the
# blocks before it have added; that is the job 3.5 said it would have once blocks are stacked.
#
#   a window of 64 characters, each:  x = C[character] + P[place]               (128 numbers)
#     ├─ block 1: x = x + attention(norm(x)) × Wo,  x = x + MLP(norm(x))      (3.5's block, 128 wide)
#     ├─ block 2: the same, its own knobs
#     ├─ block 3
#     ├─ block 4
#     └─ scores = norm(x) × W + b                                              128 → 75
#
# Wider and longer, too. 3.5's stream was 16 numbers and its window 32 characters; this one is 128 numbers and 64
# characters. Each block: Wq Wk Wv Wo 128 × 128 each = 65,536, two norms 512, MLP 128 × 512 + 512 + 512 × 128 + 128
# = 131,712: 197,760 a block, 791,040 for four. Plus C 75 × 128 = 9,600, P 64 × 128 = 8,192, the last norm 256 and
# the readout 128 × 75 + 75 = 9,675: 818,763 knobs, 39 times 3.5's 21,019. Part 2's table separates what comes from
# the size and what from the stacking.
#
# Trained as every model so far: plain gradient descent, no new optimizer, with lesson 2.7's schedule (the learning
# rate lowered ten times for the last fifth of the steps). On the Mac's GPU now: at this size it is 2.4 times faster
# than the CPU (9.7 against 23.3 ms a step, measured); without a GPU it falls back to the CPU, about 23 minutes.
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from lessons.ch2.overfit import lowered
from lessons.ch3 import block, causal
from lessons.ch3.block import layer_norm
from lessons.ch3.causal import FIRST_SCORED, show
from tinylm import mlp as mlp_model
from tinylm.bigram import encode_corpus
from tinylm.mlp import save
from tinylm.split import load_split
from tinylm.vocab import decode, load_vocab
from tools.complete import complete

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")  # the GPU: faster at this size
DATA = Path(__file__).parent.parent.parent / "data"
SAVED = DATA / "gpt.npz"
CURVES = DATA / "gpt-curves.npz"  # the training curve and the loss by place, for the tool's --curves
D, LAYERS, HEADS, T = 128, 4, 4, 64  # stream width, blocks, heads per block (32 columns each), window
HIDDEN = 4 * D  # each block's MLP: 4 times the stream, the usual transformer ratio (3.5's 512 was set by its knobs)
# 32 windows of 64: 2,048 guesses a step, four times 3.5's 512, and a step on the GPU costs about the same either way
# (the GPU is busiest with bigger batches). 60,000 steps: about 9 minutes, and the curve has not flattened yet.
BATCH, STEPS = 32, 60_000
# Learning rate 0.3, lowered to 0.03 for the last fifth (lesson 2.7's ×10 step). 1 falls apart (part 2's table); 0.3 is
# safely below that, and lesson 2.7 found the best gain for a long run lower than the best for a short one.
LR = 0.3
STRIDE = T - FIRST_SCORED + 1  # the scoreboard rule for a window of 64: windows 57 apart, places 8 to 64 scored
CURVE_WINDOWS = 2_000  # the unseen windows the training curve is measured on, every tenth of the run (114,000 chars)
MLP_BIG_UNSEEN = 1.731  # lesson 2.7: the score to beat
BLOCK_UNSEEN = 1.938  # lesson 3.5: one block, 16 wide, window 32
BIGRAM_UNSEEN = 2.526  # lesson 2.4: the bigram, counted on the training articles, measured on the unseen ones
# Measured scores on unseen text (lower is better), each one run of the command shown, one at a time on the Mac GPU.
# Seed 0 of the GPT is the lesson's own run. The GPU's sums don't come out in the same order every time, so a rerun
# can differ in the third decimal.
MEASURED = {
    "3.5: one block, 16 wide, window 32": ("uv run lessons/ch3/block.py", 21_019, BLOCK_UNSEEN),
    "1 block, 128 wide, window 64": ("uv run lessons/ch3/gpt.py --layers 1", 225_483, 1.587),
    "2 blocks": ("... --layers 2", 423_243, 1.518),
    "the GPT: 4 blocks": ("uv run lessons/ch3/gpt.py", 818_763, None),
    "the GPT: 4 blocks, seed 1": ("... --seed 1", 818_763, 1.397),
    "1 block, MLP widened to the same knobs": ("... --layers 1 --hidden 2820", 818_639, 1.451),
    "the GPT, 12,000 steps (2½ minutes)": ("... --steps 12000", 818_763, 1.616),
}
LR_TRIED = {0.1: 2.431, 0.3: 2.130, 0.5: 2.020, 1.0: 3.132}  # 3,000 steps each: --steps 3000 --lr R


def init(V, d=D, layers=LAYERS, T=T, hidden=HIDDEN, seed=0):
    # Every matrix starts as 3.5's did: random numbers scaled by 1 / √(how many numbers come in). The norms start at
    # gain 1, shift 0. Each block's knobs carry its number: Wq0 is block 1's Wq, Wq1 block 2's, and so on.
    rng = np.random.default_rng(seed)

    def matrix(n_in, n_out):
        return rng.normal(0, 1, (n_in, n_out)) / np.sqrt(n_in)

    p = {"C": rng.normal(0, 1, (V, d)), "P": rng.normal(0, 1, (T, d)), "W": matrix(d, V), "b": np.zeros(V),
         "gf": np.ones(d), "sf": np.zeros(d)}
    for k in range(layers):
        for name in ["Wq", "Wk", "Wv", "Wo"]:
            p[f"{name}{k}"] = matrix(d, d)
        p[f"M1{k}"], p[f"m1{k}"] = matrix(d, hidden), np.zeros(hidden)
        p[f"M2{k}"], p[f"m2{k}"] = matrix(hidden, d), np.zeros(d)
        for n in ["1", "2"]:
            p[f"g{n}{k}"], p[f"s{n}{k}"] = np.ones(d), np.zeros(d)
    return p


def layers_of(p):
    return sum(1 for name in p if name.startswith("Wq"))


def forward(p, X):
    # The GPT: 3.5's block once per layer, each with its own knobs, all adding to one stream. Returns the scores for
    # the next character at every place.
    B, n = X.shape
    x = p["C"][X] + p["P"][:n]
    d = x.shape[-1]
    width = d // HEADS
    later = torch.triu(torch.ones(n, n, dtype=torch.bool, device=X.device), diagonal=1)
    for k in range(layers_of(p)):
        a = layer_norm(x, p[f"g1{k}"], p[f"s1{k}"])

        def cut(M):  # as in 3.4: windows × heads × places × width
            return (a @ M).view(B, n, HEADS, width).transpose(1, 2)

        Q, K, Vals = cut(p[f"Wq{k}"]), cut(p[f"Wk{k}"]), cut(p[f"Wv{k}"])
        A = torch.softmax((Q @ K.transpose(-1, -2) / width**0.5).masked_fill(later, float("-inf")), dim=-1)
        x = x + (A @ Vals).transpose(1, 2).reshape(B, n, d) @ p[f"Wo{k}"]
        m = layer_norm(x, p[f"g2{k}"], p[f"s2{k}"])
        x = x + torch.tanh(m @ p[f"M1{k}"] + p[f"m1{k}"]) @ p[f"M2{k}"] + p[f"m2{k}"]
    return layer_norm(x, p["gf"], p["sf"]) @ p["W"] + p["b"]


def as_tensors(p, device=DEVICE, requires_grad=False):
    return {name: torch.tensor(np.asarray(v), dtype=torch.float32, device=device, requires_grad=requires_grad)
            for name, v in p.items()}


@torch.no_grad()  # scoring only: nothing to record for backward()
def losses_by_place(t, stream, stride=STRIDE, chunk=500, limit=None):
    # The summed loss at each place of the windows 0, stride, 2 × stride, ... (all of them, or the first 'limit'),
    # for knobs already on the device. Each chunk's sums are float32 on the GPU (it has no float64), then added up
    # in NumPy's float64, so 3 million windows don't lose digits.
    n = t["P"].shape[0]
    starts = np.arange(0, len(stream) - n - 1, stride)[:limit]
    total = np.zeros(n)
    for a in range(0, len(starts), chunk):
        X, Y = causal.windows(stream, starts[a : a + chunk], n=n)
        X, Y = torch.from_numpy(X).to(t["C"].device), torch.from_numpy(Y).to(t["C"].device)
        logp = torch.log_softmax(forward(t, X), dim=-1).gather(-1, Y[..., None])[..., 0]
        total -= logp.sum(dim=0).cpu().numpy().astype(np.float64)
    return total, len(starts)


def scoreboard_loss(t, stream, limit=None):
    # 3.3's rule for a window of 64: windows 57 apart, places 8 to 64 scored, so every character is scored once.
    total, count = losses_by_place(t, stream, limit=limit)
    return total[FIRST_SCORED - 1 :].sum() / (count * (len(total) - FIRST_SCORED + 1))


def train(stream, val_stream, V, steps=STEPS, lr=LR, seed=0, curve=False, **size):
    # 3.5's training loop on the GPU with lesson 2.7's schedule. With curve=True, also measures the unseen loss on
    # the first 2,000 scoreboard windows every tenth of the run. Returns the knobs (as NumPy) and the curve.
    t = as_tensors(init(V, seed=seed, **size), requires_grad=True)
    rng = np.random.default_rng(seed)
    n = t["P"].shape[0]
    points, start = [], time.perf_counter()
    for step in range(steps):
        X, Y = causal.windows(stream, rng.integers(0, len(stream) - n - 1, BATCH), n=n)
        z = forward(t, torch.from_numpy(X).to(DEVICE))
        loss = -torch.log_softmax(z, dim=-1).gather(-1, torch.from_numpy(Y).to(DEVICE)[..., None]).mean()
        loss.backward()
        gain = lowered(step, steps, lr, lr / 10)
        with torch.no_grad():
            for knob in t.values():
                knob -= gain * knob.grad
                knob.grad = None
        if curve and (step + 1) % (steps // 10) == 0:
            points.append((step + 1, scoreboard_loss(t, val_stream, limit=CURVE_WINDOWS)))
            print(f"   step {step + 1:6,}: {points[-1][1]:.3f} on the first {CURVE_WINDOWS:,} unseen windows"
                  f"  ({time.perf_counter() - start:.0f} s)", flush=True)
    return {name: knob.detach().cpu().numpy() for name, knob in t.items()}, np.array(points)


@torch.no_grad()
def next_probs(p, ids):
    # On the CPU: one window at a time is too small for the GPU to pay off. Reads the last T symbols.
    t = p if isinstance(next(iter(p.values())), torch.Tensor) else as_tensors(p, "cpu")
    n = t["P"].shape[0]
    z = forward(t, torch.tensor([list(ids[-n:])]))[0, -1]
    return torch.softmax(z.double(), dim=-1).numpy()


def check():
    # The GPT, checked on a tiny model in float64 (equal means equal to rounding): 2 blocks, 8 wide, 6 places.
    p_np = init(7, d=8, layers=2, T=6, hidden=5, seed=1)
    rng = np.random.default_rng(2)
    for name in p_np:
        if name[0] in "gs":  # not gain 1 and shift 0, and different in every norm: a real test
            p_np[name] = rng.normal(1 if name[0] == "g" else 0, 0.3, 8)
    p = {name: torch.from_numpy(value) for name, value in p_np.items()}
    X = torch.from_numpy(np.random.default_rng(1).integers(0, 7, (3, 6)))
    shared = {name: p[name] for name in ["C", "P", "gf", "sf", "W", "b"]}

    def as_block(k):  # block k's knobs under 3.5's names, plus the shared ones
        names = ["Wq", "Wk", "Wv", "Wo", "M1", "m1", "M2", "m2", "g1", "s1", "g2", "s2"]
        return shared | {name: p[f"{name}{k}"] for name in names}

    # 1. With block 1 adding nothing (its Wo, M2, m2 at 0), the GPT is 3.5's block with block 2's knobs: so the second
    #    block runs on block 2's own knobs, after the first, through the residual. A loop that reused block 1's knobs
    #    fails this.
    quiet = p | {"Wo0": 0 * p["Wo0"], "M20": 0 * p["M20"], "m20": 0 * p["m20"]}
    assert torch.allclose(forward(quiet, X), block.forward(as_block(1), X)[1], atol=1e-12)
    # 2. And the other way: block 2 quiet, the GPT is 3.5's block with block 1's knobs.
    quiet = p | {"Wo1": 0 * p["Wo1"], "M21": 0 * p["M21"], "m21": 0 * p["m21"]}
    assert torch.allclose(forward(quiet, X), block.forward(as_block(0), X)[1], atol=1e-12)
    # 3. With both blocks working, the GPT is neither alone: the second reads what the first wrote.
    z = forward(p, X)
    for k in [0, 1]:
        assert not torch.allclose(z, block.forward(as_block(k), X)[1])
    # 4. The mask holds through both blocks: change the last character, and no earlier place's guess moves.
    X2 = X.clone()
    X2[0, -1] = (X2[0, -1] + 1) % 7
    z2 = forward(p, X2)
    assert torch.allclose(z[0, :-1], z2[0, :-1], atol=1e-12) and not torch.allclose(z[0, -1], z2[0, -1])
    # 5. The scoreboard windows for T = 64 tile the text: places 8 to 64 of window s guess characters s + 8 to s + 64,
    #    and the next window starts 57 later, so every character is guessed once, none twice, none skipped.
    guessed = [s + t + 1 for s in range(0, 1_000, STRIDE) for t in range(FIRST_SCORED - 1, T)]
    assert STRIDE == 57 and guessed == list(range(FIRST_SCORED, FIRST_SCORED + len(guessed)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lesson 3.6: a tiny character GPT.")
    parser.add_argument("--steps", type=int, help=f"train this many steps instead of {STEPS:,} and print the score")
    parser.add_argument("--seed", type=int, help="train from another start and print the score")
    parser.add_argument("--layers", type=int, help=f"train this many blocks instead of {LAYERS}")
    parser.add_argument("--hidden", type=int, help=f"each block's MLP neurons instead of {HIDDEN}")
    parser.add_argument("--lr", type=float, help=f"the learning rate instead of {LR} (lowered ten times at the end)")
    args = parser.parse_args()

    check()
    itos, stoi = load_vocab()
    V = len(itos)
    train_articles, val_articles = load_split()
    stream, val_stream = encode_corpus(train_articles, stoi), encode_corpus(val_articles, stoi)
    start = time.perf_counter()

    tried = {k: v for k, v in vars(args).items() if v is not None}
    if tried:  # things to try: rerun any row of the tables below (not saved: the tools keep the lesson's model)
        size = {k: tried[k] for k in ["layers", "hidden"] if k in tried}
        p, _ = train(stream, val_stream, V, steps=args.steps or STEPS, lr=args.lr or LR, seed=args.seed or 0, **size)
        knobs = sum(v.size for v in p.values())
        flags = " ".join(f"--{k} {v}" for k, v in tried.items())
        print(f"{flags}: {knobs:,} knobs, {scoreboard_loss(as_tensors(p), val_stream):.3f} on unseen text"
              f" (lower is better)  ({time.perf_counter() - start:.0f} s, {DEVICE})")
        raise SystemExit
    if not mlp_model.SAVED_BIG.exists():  # part 4 compares with 2.7's model: check before the 10 minutes of training
        raise SystemExit("No mlp-big.npz yet: run  uv run lessons/ch2/overfit.py  first (lesson 2.7).")

    # 1. The check.
    print("1. The GPT, on a tiny model of 2 blocks: with either block quiet it is 3.5's block with the other's knobs,")
    print("   with both working it is neither, no place sees ahead through both, and the scoreboard windows for 64")
    print("   characters score every character once.\n")

    # 2. Train the GPT: the one training run of this lesson.
    knobs = sum(v.size for v in init(V).values())
    print(f"2. {LAYERS} blocks, {D} wide, window {T}, {knobs:,} knobs. {STEPS:,} steps of {BATCH} windows, learning"
          f" rate {LR}, then {LR / 10:g} for the last fifth, on PyTorch ({DEVICE}):")
    model, curve = train(stream, val_stream, V, curve=True)
    save(model, SAVED)
    trained = time.perf_counter() - start
    t = as_tensors(model)
    score = scoreboard_loss(t, val_stream)
    print(f"   the GPT: {score:.3f} on unseen text, all of it  ({trained / 60:.0f} minutes of training)")
    print(f"   2.7's MLP: {MLP_BIG_UNSEEN}. The GPT is {MLP_BIG_UNSEEN - score:.2f} better.")
    print(f"   (The steps above score only the first {CURVE_WINDOWS:,} unseen windows, to be quick. Those happen to be"
          f" easier than")
    print(f"   the rest, so the curve ends at {curve[-1, 1]:.3f}; the score, like 2.7's {MLP_BIG_UNSEEN}, is on all of"
          " it.)")
    assert knobs == MEASURED["the GPT: 4 blocks"][1] and score < MLP_BIG_UNSEEN - 0.2

    print("\n   Every row, measured on unseen text (lower is better). Only seed 0 of the GPT is this run; each other")
    print("   number is one run of the command beside it.")
    print(f"   {'':44} {'knobs':>7}  unseen   to rerun one")
    rows = [(name, k, score if name == "the GPT: 4 blocks" else v, cmd) for name, (cmd, k, v) in MEASURED.items()]
    for name, k, v, cmd in rows:
        print(f"   {name:44} {k:7,}   {v:.3f}   {cmd}")
    m = {name: v for name, (_, _, v) in MEASURED.items()} | {"the GPT: 4 blocks": score}
    seeds = np.array([score, m["the GPT: 4 blocks, seed 1"]])
    print(f"\n   Two starts, {seeds.min():.3f} and {seeds.max():.3f}: both beat {MLP_BIG_UNSEEN} by"
          f" {MLP_BIG_UNSEEN - seeds.max():.2f} or more, over 10 times the 0.027 noise between starts.")
    print("   Where the gain comes from, honestly. The GPT has 39 times 3.5's knobs, a stream 8 times wider and a")
    print(f"   window twice as long. One block of that size already scores {m['1 block, 128 wide, window 64']:.3f},"
          f" past {MLP_BIG_UNSEEN}:")
    print("   most of the gain over 3.5 is the size and the window.")
    print(f"   Stacking adds the rest: 2 blocks {m['2 blocks']:.3f}, 4 blocks {score:.3f}. Is that depth, or just")
    print(f"   more knobs? One block with its MLP widened to the same knobs scores"
          f" {m['1 block, MLP widened to the same knobs']:.3f}: four blocks beat it by")
    print(f"   {m['1 block, MLP widened to the same knobs'] - seeds.max():.2f} or more, so depth is worth something"
          " of its own, about twice the noise.")
    assert (seeds < MLP_BIG_UNSEEN - 0.3).all() and m["1 block, 128 wide, window 64"] < MLP_BIG_UNSEEN
    assert score < m["2 blocks"] < m["1 block, 128 wide, window 64"]
    assert m["1 block, MLP widened to the same knobs"] - seeds.max() > 0.027
    print(f"\n   The learning rate, {3_000:,} steps each (uv run lessons/ch3/gpt.py --steps 3000 --lr R):")
    print("   " + "   ".join(f"{lr:g}: {v:.3f}" for lr, v in LR_TRIED.items()))
    print(f"   0.5 is best this short; 1 falls apart ({LR_TRIED[1.0]:.3f}, worse than the bigram). The lesson's run"
          " uses 0.3: safely")
    print("   below the edge, and lesson 2.7 found the best gain for a long run lower than for a short one.")
    short = m["the GPT, 12,000 steps (2½ minutes)"]
    print(f"   A short run to try: --steps 12000, about 2½ minutes, scored {short:.3f}: past {MLP_BIG_UNSEEN}"
          " already.")

    # 3. Where the gain is: the loss at each place, out to 64.
    total, count = losses_by_place(t, val_stream)
    by_place = total / count
    shown_places = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64]
    print("\n3. Loss on unseen text at each place of the window (lower is better):")
    print("   place  " + "  ".join(f"{k:>5}" for k in shown_places))
    print("   GPT    " + "  ".join(f"{by_place[k - 1]:5.3f}" for k in shown_places))
    p1, p8, p24, p64 = by_place[0], by_place[7], by_place[23], by_place[63]
    flat = by_place[23:]  # places 24 to 64
    print(f"   Place 1 has read one character, the bigram's information: {p1:.3f}, near the bigram's {BIGRAM_UNSEEN}.")
    print(f"   By place 8 it has read as much as 2.7's MLP ever does, and scores {p8:.3f} against the MLP's"
          f" {MLP_BIG_UNSEEN}:")
    print("   with the same 8 characters the GPT already does better, so the gain is not only the longer window.")
    print(f"   Reading on to place 24 is worth {p8 - p24:.2f} more. Then the line is flat: {p24:.3f} at 24,"
          f" {p64:.3f} at 64,")
    print(f"   every place between within {flat.max() - flat.min():.3f}.")
    print("   On this text this model gets almost nothing from characters more than about 24 back: the window holds")
    print("   them, but they barely change its guess.")
    # Each claim above, checked on this run. Place 1 sees exactly what the bigram sees, so it lands near it; place 8
    # sees what the MLP sees, and must still beat it clearly; 8 to 24 must pay; 24 to 64 must be flat.
    assert abs(p1 - BIGRAM_UNSEEN) < 0.05 and p8 < MLP_BIG_UNSEEN - 0.2
    assert p24 < p8 - 0.04 and flat.max() - flat.min() < 0.03

    np.savez(CURVES, curve=curve, by_place=by_place)  # for tools/watch_gpt.py --curves

    # 4. The two side by side, and what the GPT writes.
    mlp_big = mlp_model.load(mlp_model.SAVED_BIG)
    print("\n4. Each continues three beginnings (100 characters, seed 0, temperature 1):")
    for prompt in ["The history of", "She was born in", "The river"]:
        for name, probs in [("2.7 MLP", lambda ids: mlp_model.next_probs(mlp_big, ids)),
                            ("the GPT", lambda ids: next_probs(model, ids))]:
            seen, more = complete(prompt, stoi, probs, np.random.default_rng(0), 100, 1.0)
            print(f"   {name}: {show(decode(seen + more, itos))}")
        print()
    print(f"   ({time.perf_counter() - start:.0f} s in all)")
