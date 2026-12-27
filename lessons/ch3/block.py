# Lesson 3.5: the transformer block. Attention and lesson 2.6's MLP, each adding a correction to a running stream of
# numbers, with layer norm keeping those numbers at a steady size.
#
# What to expect, up front: one block scores 1.938 on unseen text, against 3.4's 2.050 with about the same knobs
# (21,019 against 20,955), and it beats 3.4 on all three starts tried, by 0.097 to 0.150: more than three times
# the noise between starts. Still short of the MLPs' 1.878 and 1.731. The gain needs the knobs: with the usual
# 64-neuron MLP (6,235 knobs) the block scores 2.122, worse than 3.4. What each piece is worth, each taken out and
# the block retrained, on every start: the residuals 0.015 to 0.053 and layer norm 0.009 to 0.026, both about the
# size of the noise (the residuals cost more on every start; at one block layer norm barely matters); the MLP more
# than 0.3, but that also takes out 4 of every 5 knobs.
# Only this run (seed 0 of the block) is trained here; every other number is a measured run, with its command.
# It runs in about 4½ minutes on a Mac.
#
# Three new pieces, one block.
#
# The residual (the stream). In 3.4 every step replaced what came before: attention's average replaced x, and the
# readout read only that average. Now x is a stream that runs straight from the embedding to the readout, and each
# piece reads it and *adds* a correction: x = x + attention(...), then x = x + MLP(...). If a piece has nothing
# useful to say, it can add almost nothing, and x passes through untouched: the character itself still reaches the
# readout, without a head having to spend its weight on it. Two of 3.4's four heads gave themselves 65% or more;
# the block's give themselves less than 30% (part 3), as you'd expect if the residual carries the character. In
# control terms: a feedforward path with a correction added, instead of a chain where every stage must pass
# everything on.
#
# Layer norm. Before a piece reads the stream, the 16 numbers at each place are shifted to average 0 and scaled to
# a spread of 1, then given a learned gain g and shift s per column: automatic gain control. However big or small
# the stream has grown, every piece reads it at the same size. One more norm comes before the readout.
#
# The MLP after attention. Attention moves information between places; it can only average what is there. The MLP is
# lesson 2.6's: 16 numbers in, 512 tanh neurons, 16 out, applied at every place on its own, after attention has
# gathered what that place reads. (3.4's readout of 200 tanh neurons was an MLP too, but at the very end and with
# nothing after it but the scores; here the MLP writes back into the stream, and the readout is a single 16 → 75.)
#
# And Wo. 3.4 left out the 16 × 16 matrix that mixes the heads after they are joined, because its readout came
# straight after and mixed them anyway. Now the heads' joined average is added to the stream, and Wo lets each head
# write into any direction of it. (What Wo alone is worth isn't measured here.)
#
#   a window of 32 characters, each:  x = C[character] + P[place]                   (16 numbers, as in 3.3)
#     ├─ x = x + attention(norm(x)) × Wo     3.4's four heads, reading the normed stream, then mixed by Wo
#     ├─ x = x + MLP(norm(x))                at every place: 16 → 512 tanh → 16, as in lesson 2.6
#     └─ scores = norm(x) × W + b            16 → 75 scores for the next character
#
# Knobs: C 1,200, P 512, Wq Wk Wv Wo 16 × 16 each = 1,024, three norms' g and s 3 × 32 = 96, MLP 16 × 512 + 512 +
# 512 × 16 + 16 = 16,912, readout 16 × 75 + 75 = 1,275: 21,019 in all, against 3.4's 20,955. The MLP's 512 was
# chosen to make that match, so the comparison is about the shape, not the size.
#
# It trains on the CPU with PyTorch, like 3.4: at this size the CPU is faster than the Mac's GPU (1.2 against 1.5 ms
# a step, measured), and the same 150,000 steps of 3.3's windows at 3.3's learning rate.
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from lessons.ch3 import causal, heads
from lessons.ch3.causal import BATCH, FIRST_SCORED, LR, SCORE_STRIDE, STEPS, T, follows, show, shown
from tinylm.bigram import encode_corpus
from tinylm.mlp import load, save
from tinylm.split import load_split
from tinylm.vocab import BOUNDARY, decode, encode, load_vocab
from tools.complete import complete

DEVICE = torch.device("cpu")  # "mps" for the Mac's GPU: slower at this size (1.5 against 1.2 ms a step)
DATA = Path(__file__).parent.parent.parent / "data"
SAVED = DATA / "block.npz"
CURVES = DATA / "block-curves.npz"  # loss by place and what each piece is worth, for the tool's --curves
HEADS, HIDDEN = 4, 512
PIECES = ["residual", "norm", "mlp"]  # what --without can take out
# Measured scores on unseen text (lower is better), seeds 0, 1, 2, each one run of the command shown.
# Seed 0 of the block is the lesson's own run; 3.4's are its own SEEDS (lessons/ch3/heads.py).
MEASURED = {
    "3.4: four heads, 200 tanh readout": ("uv run lessons/ch3/heads.py --heads 4 --seed N", 20_955,
                                          (2.050, 2.076, 2.048)),
    "the block": ("uv run lessons/ch3/block.py --seed N", 21_019, (1.938, 1.926, 1.951)),
    "the block, without the residuals": ("... --without residual", 21_019, (1.968, 1.979, 1.966)),
    "the block, without layer norm": ("... --without norm", 20_923, (1.949, 1.952, 1.960)),
    "the block, without the MLP": ("... --without mlp", 4_075, (2.262, 2.276, 2.284)),
    "the block, 64-neuron MLP": ("... --hidden 64", 6_235, (2.122, None, None)),
}
MLP_UNSEEN, MLP_BIG_UNSEEN = 1.878, 1.731  # lessons 2.6 and 2.7
ATTN, GREY, OLD = "#2e1a47", "#9a9a9a", "#b5651d"  # the tool's colours


def init(V, hidden=HIDDEN, residual=True, norm=True, mlp=True, seed=0):
    # C, P, Wq, Wk, Wv start exactly as in 3.3 and 3.4 (causal.init with the same seed). The new knobs come from a
    # second generator, so adding them doesn't move those five. Each starts as 3.3 started its own: random numbers
    # scaled by 1 / √(how many numbers come in), so what comes out is about the size of what went in. The norms
    # start as "do nothing more": gain 1, shift 0. A variant gets only the knobs it uses, so its count is honest.
    p = {name: value for name, value in causal.init(V, seed=seed).items() if name in ("C", "P", "Wq", "Wk", "Wv")}
    rng = np.random.default_rng(seed + 100)
    d = p["C"].shape[1]
    new = {
        "Wo": rng.normal(0, 1, (d, d)) / np.sqrt(d),
        "M1": rng.normal(0, 1, (d, hidden)) / np.sqrt(d),
        "m1": np.zeros(hidden),
        "M2": rng.normal(0, 1, (hidden, d)) / np.sqrt(hidden),
        "m2": np.zeros(d),
        "W": rng.normal(0, 1, (d, V)) / np.sqrt(d),
        "b": np.zeros(V),
    }
    for n in ["1", "2", "f"]:  # before attention, before the MLP, before the readout ("f" for final)
        new["g" + n], new["s" + n] = np.ones(d), np.zeros(d)
    unused = (["M1", "m1", "M2", "m2", "g2", "s2"] if not mlp else []) + \
             ([k for k in new if k[0] in "gs"] if not norm else [])
    return p | {name: value for name, value in new.items() if name not in unused}


def layer_norm(x, g, s):
    # Each place's 16 numbers on their own: subtract their mean, divide by their spread (the 1e-5 keeps a place whose
    # numbers are all equal from dividing by 0), then the learned gain and shift, per column.
    mean = x.mean(dim=-1, keepdim=True)
    spread = ((x - mean) ** 2).mean(dim=-1, keepdim=True).sqrt()
    return (x - mean) / (spread + 1e-5) * g + s


def forward(p, X, residual=True, norm=True, mlp=True, off=()):
    # The block. Returns the heads' weights (windows × heads × places × places), the scores for the next character
    # at every place, and what each piece added to the stream (for the sizes in part 3 and the tool).
    # residual, norm, mlp: False takes that piece out of the model (the --without variants, trained that way).
    # off: "attention" or "mlp" switched off in a trained block, its correction computed but not added.
    def normed(x, n):
        return layer_norm(x, p["g" + n], p["s" + n]) if norm else x

    B, n = X.shape
    x = p["C"][X] + p["P"][:n]
    x_in = x
    d = x.shape[-1]
    width = d // HEADS
    a = normed(x, "1")

    def cut(M):  # as in 3.4: windows × heads × places × width
        return (a @ M).view(B, n, HEADS, width).transpose(1, 2)

    Q, K, Vals = cut(p["Wq"]), cut(p["Wk"]), cut(p["Wv"])
    later = torch.triu(torch.ones(n, n, dtype=torch.bool, device=X.device), diagonal=1)
    A = torch.softmax((Q @ K.transpose(-1, -2) / width**0.5).masked_fill(later, float("-inf")), dim=-1)
    attended = (A @ Vals).transpose(1, 2).reshape(B, n, d) @ p["Wo"]  # 3.4's join, then mixed by Wo
    if "attention" in off:
        attended = torch.zeros_like(attended)
    x = x + attended if residual else attended  # without the residual, attention's output replaces x
    added = torch.zeros_like(x)
    if mlp:
        added = torch.tanh(normed(x, "2") @ p["M1"] + p["m1"]) @ p["M2"] + p["m2"]
        if "mlp" in off:
            added = torch.zeros_like(added)
        x = x + added if residual else added
    return A, normed(x, "f") @ p["W"] + p["b"], (x_in, attended, added, x)


def train(stream, V, hidden=HIDDEN, seed=0, steps=STEPS, **pieces):
    # 3.4's training, step for step: the same windows in the same order (the same NumPy generator), the same learning
    # rate, plain SGD. Only the model differs.
    p = {name: torch.tensor(value, dtype=torch.float32, device=DEVICE, requires_grad=True)
         for name, value in init(V, hidden=hidden, seed=seed, **pieces).items()}
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        X, Y = causal.windows(stream, rng.integers(0, len(stream) - T - 1, BATCH))
        z = forward(p, torch.from_numpy(X).to(DEVICE), **pieces)[1]
        loss = -torch.log_softmax(z, dim=-1).gather(-1, torch.from_numpy(Y).to(DEVICE)[..., None]).mean()
        loss.backward()
        with torch.no_grad():
            for knob in p.values():
                knob -= LR * knob.grad
                knob.grad = None
    return {name: knob.detach().cpu().numpy() for name, knob in p.items()}


def pieces_of(p):
    # Which pieces a saved model has, read from its knobs (a model without the MLP has no M1, without norm no g1).
    # Its residual can't be read off the knobs; only the full block is saved, and it has one.
    return {"mlp": "M1" in p, "norm": "g1" in p}


def as_tensors(p):
    return {name: torch.from_numpy(np.asarray(value, dtype=np.float32)) for name, value in p.items()}


@torch.no_grad()  # scoring only: nothing to record for backward()
def losses_by_place(p, stream, stride, chunk=4_000, residual=True, off=()):
    # heads.losses_by_place, for the block (copied rather than shared, so 3.4's file stays as it was).
    t = as_tensors(p)
    starts = np.arange(0, len(stream) - T - 1, stride)
    total = np.zeros(T)
    for a in range(0, len(starts), chunk):
        X, Y = causal.windows(stream, starts[a : a + chunk])
        z = forward(t, torch.from_numpy(X), residual=residual, off=off, **pieces_of(p))[1]
        total -= torch.log_softmax(z, dim=-1).gather(-1, torch.from_numpy(Y)[..., None])[..., 0].sum(0).double().numpy()
    return total, len(starts)


def scoreboard_loss(p, stream, **kw):
    # The scoreboard rule of 3.3: windows of 32 moving 25 at a time, places 8 to 32 scored.
    total, count = losses_by_place(p, stream, SCORE_STRIDE, **kw)
    return total[FIRST_SCORED - 1 :].sum() / (count * (T - FIRST_SCORED + 1))


@torch.no_grad()
def next_probs(p, ids, off=()):
    z = forward(as_tensors(p), torch.tensor([list(ids[-T:])]), off=off, **pieces_of(p))[1][0, -1]
    return torch.softmax(z.double(), dim=-1).numpy()


@torch.no_grad()
def sizes(p, ids_or_windows, off=()):
    # The length of each vector along the stream, at every place: what comes in (C + P), what attention adds, what
    # the MLP adds, the stream at the end, and that stream after the last norm. Rows: windows; columns: places.
    X = torch.as_tensor(np.atleast_2d(ids_or_windows))
    t = as_tensors(p)
    _, _, (x_in, attended, added, x) = forward(t, X, off=off, **pieces_of(p))
    after = layer_norm(x, t["gf"], t["sf"]) if "gf" in t else x
    return {name: v.norm(dim=-1).numpy() for name, v in
            [("in", x_in), ("attention", attended), ("mlp", added), ("out", x), ("normed", after)]}


def check():
    # The block, checked on a tiny model in float64 (so equal means equal to rounding).
    p_np = init(7, hidden=5, seed=1)
    p_np["C"], p_np["P"] = p_np["C"][:, :8], p_np["P"][:6, :8]  # a tiny model: 8 columns (2 per head), 6 places
    for name in ["Wq", "Wk", "Wv", "Wo"]:
        p_np[name] = p_np[name][:8, :8]
    p_np["M1"], p_np["M2"], p_np["m2"], p_np["W"] = p_np["M1"][:8], p_np["M2"][:, :8], p_np["m2"][:8], p_np["W"][:8]
    rng = np.random.default_rng(2)
    for name in ["g1", "s1", "g2", "s2", "gf", "sf"]:  # not 1 and 0, and different for each norm: a real test
        p_np[name] = rng.normal(1 if name[0] == "g" else 0, 0.3, 8)
    p = {name: torch.from_numpy(value) for name, value in p_np.items()}
    X = torch.from_numpy(np.random.default_rng(1).integers(0, 7, (3, 6)))
    # 1. Layer norm works on each place's own numbers: mean 0 and spread 1 across its columns, before g and s.
    #    The tensor is 3 × 6 × 8, so a norm over the wrong axis (places, or windows) fails.
    x = p["C"][X] + p["P"]
    plain = layer_norm(x, torch.ones(8, dtype=torch.float64), torch.zeros(8, dtype=torch.float64))
    assert torch.allclose(plain.mean(-1), torch.zeros(3, 6, dtype=torch.float64), atol=1e-9)
    assert torch.allclose(plain.std(-1, unbiased=False), torch.ones(3, 6, dtype=torch.float64), atol=1e-4)
    # 2. The residual passes the input straight through: with attention's and the MLP's outputs at 0 (Wo, M2, m2 = 0),
    #    the scores are the readout of the normed input itself. Without the residual, the input is gone: the readout
    #    of nothing (the last norm's shift sf, times W, plus b).
    q = p | {"Wo": 0 * p["Wo"], "M2": 0 * p["M2"], "m2": 0 * p["m2"]}
    z = forward(q, X)[1]
    assert torch.allclose(z, layer_norm(x, p["gf"], p["sf"]) @ p["W"] + p["b"], atol=1e-12)
    z = forward(q, X, residual=False)[1]
    assert torch.allclose(z, (layer_norm(0 * x, p["gf"], p["sf"]) @ p["W"] + p["b"]), atol=1e-12)
    #    The MLP's residual too: with attention adding 0, the stream is x + MLP(norm(x)); without the residual,
    #    the MLP's output replaces attention's.
    q = p | {"Wo": 0 * p["Wo"]}

    def mlp(v):
        return torch.tanh(layer_norm(v, p["g2"], p["s2"]) @ p["M1"] + p["m1"]) @ p["M2"] + p["m2"]

    assert torch.allclose(forward(q, X)[1], layer_norm(x + mlp(x), p["gf"], p["sf"]) @ p["W"] + p["b"], atol=1e-12)
    _, z, (_, attended, _, _) = forward(p, X, residual=False)  # attention's output alone, then the MLP's alone
    assert torch.allclose(z, layer_norm(mlp(attended), p["gf"], p["sf"]) @ p["W"] + p["b"], atol=1e-12)
    # 3. The attention inside is 3.4's four heads, reading the normed stream: the same weights as heads.forward on
    #    norm(x), and with Wo = identity, its joined averages are what gets added.
    A, _, (_, attended, _, _) = forward(p | {"Wo": torch.eye(8, dtype=torch.float64)}, X)
    a = layer_norm(x, p["g1"], p["s1"])
    # heads.forward looks its x up in a table: give it a table whose rows are norm(x) itself, one row per place.
    eye, zero = torch.eye(8, dtype=torch.float64), torch.zeros(8, dtype=torch.float64)
    table = {"C": a.reshape(18, 8), "P": torch.zeros(6, 8, dtype=torch.float64), "W1": eye, "b1": zero, "W2": eye,
             "b2": zero} | {k: p[k] for k in ["Wq", "Wk", "Wv"]}
    A34, z34 = heads.forward(table, torch.arange(18).view(3, 6), 4)
    assert torch.allclose(A, A34, atol=1e-12)
    assert torch.allclose(torch.tanh(attended), z34, atol=1e-12)  # with W1 = W2 = I, 3.4's scores are tanh(join)
    # 4. The mask holds through the whole block, norms and MLP included: change the last character, and no earlier
    #    place's guess moves.
    X2 = X.clone()
    X2[0, -1] = (X2[0, -1] + 1) % 7
    z1, z2 = forward(p, X)[1], forward(p, X2)[1]
    assert torch.allclose(z1[0, :-1], z2[0, :-1], atol=1e-12) and not torch.allclose(z1[0, -1], z2[0, -1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lesson 3.5: the transformer block.")
    parser.add_argument("--seed", type=int, help="train the block from another start and print its score")
    parser.add_argument("--hidden", type=int, help=f"train the block with this many MLP neurons (not {HIDDEN})")
    parser.add_argument("--without", choices=PIECES, help="train the block with this piece taken out")
    args = parser.parse_args()

    check()
    itos, stoi = load_vocab()
    V = len(itos)
    train_articles, val_articles = load_split()
    stream, val_stream = encode_corpus(train_articles, stoi), encode_corpus(val_articles, stoi)
    start = time.perf_counter()
    if args.seed is not None or args.hidden or args.without:  # things to try: rerun any row of the tables below
        pieces = {args.without: False} if args.without else {}
        p = train(stream, V, hidden=args.hidden or HIDDEN, seed=args.seed or 0, **pieces)  # not saved
        knobs = sum(v.size for v in p.values())
        print(f"seed {args.seed or 0}, hidden {args.hidden or HIDDEN}, without {args.without or 'nothing'},"
              f" {knobs:,} knobs: {scoreboard_loss(p, val_stream, residual=args.without != 'residual'):.3f}"
              " on unseen text (lower is better)"
              f" ({time.perf_counter() - start:.0f} s)")
        raise SystemExit

    if not heads.saved(4).exists():  # the comparisons in parts 3 to 5 need 3.4's model: check before training
        raise SystemExit("No attention-heads-4.npz yet: run  uv run lessons/ch3/heads.py  first (lesson 3.4).")
    p34 = load(heads.saved(4))
    # 1. The check.
    print("1. The block, on a tiny model: layer norm gives each place mean 0 and spread 1, the residual passes the")
    print("   input straight to the readout when the pieces add nothing, its attention is 3.4's four heads on the")
    print("   normed stream, and no place sees ahead.\n")

    # 2. Train the block: the one training run of this lesson.
    print(f"2. {STEPS:,} steps of {BATCH} windows of {T}, learning rate {LR}, 3.4's start and windows, on PyTorch"
          f" ({DEVICE}):")
    model = train(stream, V)
    save(model, SAVED)
    score = scoreboard_loss(model, val_stream)
    knobs = sum(v.size for v in model.values())
    print(f"   one block, {knobs:,} knobs: {score:.3f} on unseen text  ({time.perf_counter() - start:.0f} s)")
    assert knobs == MEASURED["the block"][1] and round(score, 3) == MEASURED["the block"][2][0]

    print("\n   Every row, measured on unseen text (lower is better), from three starts. Only seed 0 of the block is")
    print("   this run; each other number is one run of the command beside it, about 3 minutes each.")
    print(f"   {'':36} {'knobs':>6}   seed 0  seed 1  seed 2   to rerun one (N = the seed)")
    for name, (command, k, scores) in MEASURED.items():
        cells = "".join(f"  {s:6.3f}" if s is not None else "       -" for s in scores)
        print(f"   {name:36} {k:6,}  {cells}   {command}")
    block, h34 = np.array(MEASURED["the block"][2]), np.array(MEASURED["3.4: four heads, 200 tanh readout"][2])
    gains = h34 - block
    print(f"\n   With about the same knobs, the block beats 3.4 on every start, by {gains.min():.3f} to"
          f" {gains.max():.3f}.")
    print(f"   3.4's one head moved by 0.027 from one start to another; this is {gains.min() / 0.027:.1f} times"
          " that or more.")
    assert (gains > 0).all()

    row = {name: np.array(v[2], dtype=float) for name, v in MEASURED.items()}
    res = row["the block, without the residuals"] - block
    nrm = row["the block, without layer norm"] - block
    print("   Each piece, taken out and the block retrained without it (what it costs, on each start):")
    print(f"   - the residuals: {res.min():.3f} to {res.max():.3f} worse. Without them attention's output replaces the")
    print("     character's own numbers, so a head must keep spending weight on the character itself to pass it on.")
    print(f"   - layer norm: {nrm.min():.3f} to {nrm.max():.3f} worse, about the size of the noise. At one block it"
          " barely")
    print("     matters; it is there to keep the stream's numbers at a steady size, whatever comes before.")
    mlp_cost = row["the block, without the MLP"] - block
    print(f"   - the MLP: {mlp_cost.min():.3f} to {mlp_cost.max():.3f} worse, but that takes out 16,944 of the"
          " 21,019 knobs too,")
    print("     so it measures size as much as the idea. A fairer look: a 64-neuron MLP, 2,160 knobs, already brings"
          f" {row['the block, without the MLP'][0]:.3f} to")
    print(f"     {row['the block, 64-neuron MLP'][0]:.3f}. And that 64-neuron block, 6,235 knobs, is worse than"
          f" 3.4's 2.050: the block's shape alone")
    print("     doesn't beat 3.4; with about the same knobs, it does.")
    print("   The residuals cost more than layer norm on every start, but both are small: next to the 0.027 noise,")
    print("   only the MLP's cost is beyond doubt.")
    assert (res > nrm).all() and (nrm > 0).all() and (mlp_cost > 0.3).all()
    assert row["the block, 64-neuron MLP"][0] > h34[0]

    # 3. Inside the trained block: switch a piece off (its correction computed but not added), nothing retrained.
    off_attention = scoreboard_loss(model, val_stream, off=("attention",))
    off_mlp = scoreboard_loss(model, val_stream, off=("mlp",))
    print("\n3. Inside this trained block, a piece switched off: its correction computed but not added, nothing"
          " retrained.")
    print(f"   the block as trained {score:.3f};  attention switched off {off_attention:.3f};"
          f"  the MLP switched off {off_mlp:.3f}")
    X, _ = causal.windows(val_stream, np.arange(4_000) * T)
    s = {name: v.mean(axis=0) for name, v in sizes(model, X).items()}  # averaged over 4,000 unseen windows
    print("   The length of each piece's 16 numbers along the stream, averaged over 4,000 unseen windows:")
    print("   place                 " + "  ".join(f"{t:>5}" for t in causal.PLACES_SHOWN))
    for name, label in [("in", "C + P, coming in"), ("attention", "attention adds"), ("mlp", "the MLP adds"),
                        ("out", "the stream at the end"), ("normed", "after the last norm")]:
        print(f"   {label:<22}" + "  ".join(f"{s[name][t - 1]:5.2f}" for t in causal.PLACES_SHOWN))
    print("   Switched off, either piece wrecks it: the two learned together, each counting on the other, so this")
    print("   says how much the trained block leans on each, not what the block would lose without it (part 2 says")
    print(f"   that). And the sizes show who writes most: the MLP adds about {(s['mlp'] / s['in']).mean():.0f} times"
          " what came in, so the stream")
    print(f"   ends near {s['out'].mean():.0f} long. The last norm brings every place back to about"
          f" {s['normed'].mean():.0f} (16 numbers of spread 1 make")
    print("   a vector of length √16 = 4, then its gain): the readout reads the same size wherever the stream went.")
    assert off_attention > score + 0.5 and off_mlp > off_attention
    assert (s["mlp"] > 3 * s["in"]).all() and (abs(s["normed"] - 4) < 0.5).all()

    # Where the residual shows: each head's weight on the character itself, from the last place (as in 3.4).
    on_self = forward(as_tensors(model), torch.from_numpy(X))[0][:, :, -1, -1].mean(dim=0).numpy()
    on_self_34 = heads.looks_back(p34, val_stream, 4, stoi[" "])[0][:, 0]
    print("   Each head's weight on the character itself, from the last place of the same windows:")
    print("   3.4:   " + "  ".join(f"{w:4.0%}" for w in on_self_34))
    print("   block: " + "  ".join(f"{w:4.0%}" for w in on_self))
    print(f"   3.4's heads gave themselves up to {on_self_34.max():.0%}; the block's give {on_self.min():.0%} to"
          f" {on_self.max():.0%}. The character reaches")
    print("   the readout anyway, as you'd expect if the residual carries it (3.4 differs in more than the residual).")
    assert on_self.max() < on_self_34.max() - 0.2

    # 4. Where the gain is: the loss at each place, against 3.4.
    total, count = losses_by_place(model, val_stream, T)
    by_place = total / count
    total, count = heads.losses_by_place(p34, val_stream, T, 4)
    by_place_34 = total / count
    print("\n4. Loss on unseen text at each place of the window (lower is better):")
    print("   place    " + "  ".join(f"{t:>5}" for t in causal.PLACES_SHOWN))
    for name, bp in [("3.4    ", by_place_34), ("block  ", by_place)]:
        print(f"   {name}  " + "  ".join(f"{bp[t - 1]:5.3f}" for t in causal.PLACES_SHOWN))
    print(f"   Better at every place, by {(by_place_34 - by_place)[:3].mean():.2f} at places 1 to 3 and"
          f" {(by_place_34 - by_place)[3:].mean():.2f} from place 4 on. Even place 1, which sees")
    print("   only itself, gains: both models see just that one character there, and the block does more with it.")
    assert (by_place < by_place_34).all()

    # 5. One sentence, and where it stands.
    ids = [BOUNDARY] + encode("He was the first presid", stoi)
    q, q34 = next_probs(model, ids), heads.next_probs(p34, ids, 4)
    nxt = follows(stream, encode("presid", stoi))
    e = stoi["e"]
    print(f"\n5. After \"He was the first presid\" (the training text has 'e' next {nxt[e] / nxt.sum():.0%} of"
          f" {nxt.sum()} times):")
    for name, pr in [("3.4  ", q34), ("block", q)]:
        print(f"   {name} guesses: " + ", ".join(f"'{shown(itos[i])}' {pr[i]:.0%}" for i in np.argsort(pr)[::-1][:5]))
    print(f"   Both get it; the block is far surer ({q[e]:.0%} against {q34[e]:.0%}). Finishing a word it has started"
          " is")
    print("   what it does best here. Which piece makes the difference, one sentence doesn't show. And it was picked")
    print("   from five tried. On \"She was born in\" the two tie ('␣' 70% and 69%), and on \"The United Sta\"")
    print("   3.4 is surer of 't' (53% against 36%).")
    assert q.argmax() == e and q34.argmax() == e and q[e] > q34[e] + 0.15

    rng = np.random.default_rng(0)
    seen, more = complete("The history of", stoi, lambda ids: next_probs(model, ids), rng, 100, 1.0)
    end = " ¶ (the model ended the article)" if len(more) < 100 else ""
    print("\n   On the unseen articles (lower is better):")
    for name, value in [("3.4 four heads", h34[0]), ("3.5 one block", score), ("2.6 MLP, 8 joined", MLP_UNSEEN),
                        ("2.7 bigger MLP", MLP_BIG_UNSEEN)]:
        print(f"   {name:<20} {value:.3f}")
    print(f"   Still short of both MLPs. Its sample, after \"The history of\" (seed 0):"
          f" {show(decode(seen + more, itos))}{end}")
    worth = [("the block", score, ATTN),
             ("retrained without the residuals", row["the block, without the residuals"][0], GREY),
             ("retrained without layer norm", row["the block, without layer norm"][0], GREY),
             ("retrained without the MLP (4,075 knobs)", row["the block, without the MLP"][0], GREY),
             ("the block, 64-neuron MLP (6,235 knobs)", row["the block, 64-neuron MLP"][0], GREY),
             ("3.4: four heads (20,955 knobs)", h34[0], OLD)]
    np.savez(CURVES, by_place=by_place, by_place_34=by_place_34, worth_names=[w[0] for w in worth],
             worth_values=[w[1] for w in worth], worth_colors=[w[2] for w in worth])
    print(f"   ({time.perf_counter() - start:.0f} s in all)")
