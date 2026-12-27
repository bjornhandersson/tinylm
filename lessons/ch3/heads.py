# Lesson 3.4: multi-head attention. Several smaller heads instead of one, each free to look for something different.
#
# What to expect, up front: four heads beat one head, with the same 20,955 knobs, on all four starts tried, but by
# 0.003 to 0.058: 0.033 on average. This run (seed 0) is one of the better ones: 2.050 against one head's 2.097 (one
# head is 3.3 again). One head alone moves by 0.027 from one start to another, so small differences between
# earlier scoreboard rows are probably inside that noise too. All of it is still well short of the MLP's 1.878.
# The heads come in two kinds: two stay mostly on the character itself, two split between it and the one before,
# and two of them pick out the space where the word started. But no head looks further than about 4 characters
# back. It runs in about 4 minutes on a Mac.
#
# One head, one blend. In lesson 3.3 every character's guess got what it read through one weighted average: one set
# of weights over the past, one average of 16 numbers. If it needs the character just before *and* the start of the
# word, one set of weights has to share itself between them, and the average mixes the two into one blur.
#
# Several heads, several blends. Split the 16 columns of Wq, Wk and Wv into H groups of 16 / H. Each group is a head:
# its own queries, keys and values, so its own scores, its own softmax, its own weights over the past and its own
# average. Each head can look somewhere else. Their H small averages are laid side by side (joined) back into 16
# numbers, and 3.2's readout reads those as before. The knobs are the same 20,955 for every H: only how the 16
# columns are grouped changes, so the comparison is about splitting, not about size.
#
#   a window of 32 characters, each:  x = C[character] + P[place]                (16 numbers, as in 3.3)
#     └─ query, key, value:           x × Wq, x × Wk, x × Wv                      (16 numbers each, as in 3.3)
#        └─ cut each into H heads:    head h gets columns h × 16/H ... (h+1) × 16/H
#           └─ per head:              scores / √(16/H), mask, softmax, weighted average   (3.3's steps, H times)
#              └─ join the H averages side by side: 16 numbers again, then 3.2's readout: 200 tanh → 75 scores
#
# Each head divides its scores by √(16/H), the square root of its own width, for 3.2's reason: a dot product of k
# random-ish numbers grows like √k, and dividing keeps the softmax from going all-or-nothing at the start.
#
# Diagrams of transformers usually show one more matrix after the join, Wo (16 × 16), that mixes the heads' numbers.
# It's left out here: the readout's W1 comes straight after and already mixes all 16, so Wo would add 256 knobs and
# nothing W1 can't do. (In 3.5 something comes between the join and the readout, and then it earns its place.)
#
# It trains with PyTorch, which lessons/ch3/same_on_gpu.py showed computes 3.3's loss and gradients, to rounding.
# On the CPU, not the GPU: at this tiny size PyTorch on the CPU is the fastest (same_on_gpu.py's part C).
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from lessons.ch3 import causal, same_on_gpu
from lessons.ch3.causal import BATCH, FIRST_SCORED, LR, SCORE_STRIDE, STEPS, T, follows, show, shown
from tinylm.bigram import encode_corpus
from tinylm.mlp import save
from tinylm.split import load_split
from tinylm.vocab import BOUNDARY, decode, encode, load_vocab
from tools.complete import complete

DEVICE = torch.device("cpu")  # "mps" for the Mac's GPU: slower at this size (same_on_gpu.py, part C)
DATA = Path(__file__).parent.parent.parent / "data"
HEADS_RUN = [1, 4]  # one head (3.3 again, on PyTorch) and four heads of 4 columns each
CURVES = DATA / "attention-heads-curves.npz"  # the loss by place and what each head looks at, for the tool's charts
# One run is one start: the knobs' first values and the order of the windows both come from the seed. These are the
# scores of 1 and 4 heads from four seeds, measured with  uv run lessons/ch3/heads.py --seed N  (about 4 minutes
# each). Seed 0 is the lesson's own run.
SEEDS = {0: (2.097, 2.050), 1: (2.079, 2.076), 2: (2.106, 2.048), 3: (2.095, 2.071)}
CAUSAL_UNSEEN, QKV_UNSEEN, MLP_UNSEEN, MLP_BIG_UNSEEN = 2.095, 2.075, 1.878, 1.731  # lessons 3.3, 3.2, 2.6, 2.7


def saved(heads):
    return DATA / f"attention-heads-{heads}.npz"


def forward(p, X, heads):
    # 3.3's forward pass with the attention done H times side by side. Returns every head's weights
    # (windows × heads × places × places) and the scores for the next character at every place.
    B, n = X.shape
    x = p["C"][X] + p["P"][:n]
    d = x.shape[-1]
    width = d // heads  # each head's share of the 16 columns

    def cut(M):
        # x × M gives windows × places × 16. Cut the 16 into heads × width, then bring heads forward, so that
        # every head's places × width block can do 3.3's steps on its own: windows × heads × places × width.
        return (x @ M).view(B, n, heads, width).transpose(1, 2)

    Q, K, Vals = cut(p["Wq"]), cut(p["Wk"]), cut(p["Wv"])
    S = Q @ K.transpose(-1, -2) / width**0.5  # every head: its queries against its keys, / √(its width)
    later = torch.triu(torch.ones(n, n, dtype=torch.bool, device=X.device), diagonal=1)
    A = torch.softmax(S.masked_fill(later, float("-inf")), dim=-1)  # the same mask for every head
    O = (A @ Vals).transpose(1, 2).reshape(B, n, d)  # every head's average, then joined side by side: 16 again
    h = torch.tanh(O @ p["W1"] + p["b1"])
    return A, h @ p["W2"] + p["b2"]


def loss_of_windows(p, X, Y, heads):
    logp = torch.log_softmax(forward(p, X, heads)[1], dim=-1)
    return -logp.gather(-1, Y[..., None]).mean()


def train(stream, V, heads, steps=STEPS, seed=0):
    # 3.3's training, step for step: the same start (causal.init; seed 0 is 3.3's), the same windows in the same
    # order (the same NumPy generator), the same learning rate. Only the heads and the library differ.
    p = same_on_gpu.to_tensors(causal.init(V, seed=seed), DEVICE, torch.float32)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        X, Y = causal.windows(stream, rng.integers(0, len(stream) - T - 1, BATCH))
        loss = loss_of_windows(p, torch.from_numpy(X).to(DEVICE), torch.from_numpy(Y).to(DEVICE), heads)
        loss.backward()
        with torch.no_grad():
            for knob in p.values():
                knob -= LR * knob.grad
                knob.grad = None
    return {name: knob.detach().cpu().numpy() for name, knob in p.items()}


def as_tensors(p):
    return {name: torch.from_numpy(np.asarray(value, dtype=np.float32)) for name, value in p.items()}


@torch.no_grad()  # scoring only: nothing to record for backward()
def losses_by_place(p, stream, stride, heads, chunk=4_000):
    # causal.losses_by_place, in PyTorch: the summed loss at each place of the windows 0, stride, 2 × stride, ...
    t = as_tensors(p)
    starts = np.arange(0, len(stream) - T - 1, stride)
    total = np.zeros(T)
    for a in range(0, len(starts), chunk):
        X, Y = causal.windows(stream, starts[a : a + chunk])
        logp = torch.log_softmax(forward(t, torch.from_numpy(X), heads)[1], dim=-1)
        total -= logp.gather(-1, torch.from_numpy(Y)[..., None])[..., 0].sum(dim=0).double().numpy()
    return total, len(starts)


def scoreboard_loss(p, stream, heads):
    # The scoreboard rule of 3.3: windows of 32 moving 25 at a time, places 8 to 32 scored.
    total, count = losses_by_place(p, stream, SCORE_STRIDE, heads)
    return total[FIRST_SCORED - 1 :].sum() / (count * (T - FIRST_SCORED + 1))


@torch.no_grad()
def attention(p, ids, heads):
    # Every head's triangle for the last 32 symbols of 'ids': heads × places × places.
    return forward(as_tensors(p), torch.tensor([list(ids[-T:])]), heads)[0][0].numpy()


@torch.no_grad()
def next_probs(p, ids, heads):
    z = forward(as_tensors(p), torch.tensor([list(ids[-T:])]), heads)[1][0, -1]
    return torch.softmax(z.double(), dim=-1).numpy()


@torch.no_grad()
def looks_back(p, stream, heads, space, windows=4_000):
    # What each head looks at, over many windows of unseen text, from the last place (32, the one that can see
    # furthest). Two measures, each averaged over the windows:
    # - its weight at each distance back (0 = itself, 1 = the character before, ...): heads × 32;
    # - its weight on the space that started the current word, in the windows that end mid-word with that space
    #   2 to 8 characters back (so it is neither the character itself nor the one before): one number per head.
    X, _ = causal.windows(stream, np.arange(windows) * T)
    A = forward(as_tensors(p), torch.from_numpy(X), heads)[0][:, :, -1, :].numpy()  # windows × heads × 32
    by_distance = A.mean(axis=0)[:, ::-1]  # column 0 is the last place itself
    before = X[:, :-1] == space
    last_space = np.where(before.any(axis=1), T - 2 - np.argmax(before[:, ::-1], axis=1), -1)
    mid_word = (X[:, -1] != space) & (last_space >= T - 9) & (last_space <= T - 3)
    word_start = A[mid_word, :, last_space[mid_word]].mean(axis=0)
    return by_distance, word_start


def check():
    # The multi-head forward pass, checked three ways on a tiny model in float64 (so equal means equal to rounding).
    rng = np.random.default_rng(1)
    p_np = causal.init(7, T=6, d=8, head=8, hidden=5, seed=1)
    p = {name: torch.from_numpy(value) for name, value in p_np.items()}
    X = torch.from_numpy(rng.integers(0, 7, (3, 6)))
    # 1. One head is 3.3's model: the same scores as same_on_gpu.py's port (and so as causal.py).
    assert torch.allclose(forward(p, X, 1)[1], same_on_gpu.forward(p, X), atol=1e-12)
    # 2. Four heads are four of 3.3's attentions, each on its own 2 columns of Wq, Wk, Wv, joined side by side.
    #    A cut along the wrong axis (heads mixed with places) gives the right shapes but fails this.
    A4, z4 = forward(p, X, 4)
    x = p["C"][X] + p["P"][:6]
    later = torch.triu(torch.ones(6, 6, dtype=torch.bool), diagonal=1)
    averages = []
    for h in range(4):
        cols = slice(2 * h, 2 * h + 2)
        Q, K, Vals = x @ p["Wq"][:, cols], x @ p["Wk"][:, cols], x @ p["Wv"][:, cols]
        A = torch.softmax((Q @ K.transpose(1, 2) / 2**0.5).masked_fill(later, float("-inf")), dim=-1)
        assert torch.allclose(A4[:, h], A, atol=1e-12)
        averages.append(A @ Vals)
    joined = torch.cat(averages, dim=-1)
    assert torch.allclose(z4, torch.tanh(joined @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"], atol=1e-12)
    # 3. The mask holds in every head: change the last character, and no earlier place's guess moves.
    X2 = X.clone()
    X2[0, -1] = (X2[0, -1] + 1) % 7
    z4b = forward(p, X2, 4)[1]
    assert torch.allclose(z4[0, :-1], z4b[0, :-1], atol=1e-12) and not torch.allclose(z4[0, -1], z4b[0, -1])


def names(hs):
    return " and ".join(str(h) for h in hs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Lesson 3.4: multi-head attention.")
    parser.add_argument("--heads", type=int, help="train only this many heads (a divisor of 16) and print its score")
    parser.add_argument("--seed", type=int, help="train 1 and 4 heads (or --heads) from another start; print scores")
    args = parser.parse_args()

    check()
    itos, stoi = load_vocab()
    V = len(itos)
    train_articles, val_articles = load_split()
    stream, val_stream = encode_corpus(train_articles, stoi), encode_corpus(val_articles, stoi)
    start = time.perf_counter()

    if args.heads or args.seed is not None:  # things to try: another number of heads, or another start
        tried = [args.heads] if args.heads else HEADS_RUN
        seed = args.seed or 0
        for heads in tried:
            assert 16 % heads == 0, "the heads cut 16 columns into equal groups: 1, 2, 4, 8 or 16"
            p = train(stream, V, heads, seed=seed)  # not saved: the tool keeps showing the lesson's own run
            print(f"seed {seed}, {heads} head{'s' if heads > 1 else ''} of {16 // heads} columns:"
                  f" {scoreboard_loss(p, val_stream, heads):.3f} on unseen text (lower is better)"
                  f" ({time.perf_counter() - start:.0f} s)")
        raise SystemExit

    # 1. The check.
    print("1. The multi-head forward pass, on a tiny model: one head gives 3.3's scores, four heads give four of 3.3's")
    print("   attentions on 2 columns each, joined side by side, and no head sees ahead.\n")

    # 2. Train one head, then four. The same knobs, start, windows and steps.
    print(f"2. {STEPS:,} steps of {BATCH} windows of {T}, learning rate {LR}, from 3.3's start, on PyTorch ({DEVICE}):")
    model, score, by_place = {}, {}, {}
    for heads in HEADS_RUN:
        model[heads] = train(stream, V, heads)
        save(model[heads], saved(heads))
        score[heads] = scoreboard_loss(model[heads], val_stream, heads)
        total, count = losses_by_place(model[heads], val_stream, T, heads)
        by_place[heads] = total / count
        knobs = sum(v.size for v in model[heads].values())
        print(f"   {heads} head{'s' if heads > 1 else ' '} of {16 // heads:2} columns, {knobs:,} knobs:"
              f" {score[heads]:.3f} on unseen text  ({time.perf_counter() - start:.0f} s so far)")
    gap = score[1] - CAUSAL_UNSEEN
    gain = score[1] - score[4]
    print(f"   One head is 3.3 again: {score[1]:.3f} against 3.3's {CAUSAL_UNSEEN} ({gap:+.3f}: float32 instead of")
    print(f"   float64, nothing else differs). Four heads: {gain:.3f} better, with the same knobs.")
    assert abs(gap) < 0.02 and score[4] < score[1]
    print("\n   But one run is one start. The same two models from four starts (seeds), each a run like this one:")
    print("   seed   1 head   4 heads   gain")
    for seed, (s1, s4) in SEEDS.items():
        print(f"   {seed:4}   {s1:6.3f}   {s4:7.3f}   {s1 - s4:5.3f}" + ("   (this run)" if seed == 0 else ""))
    ones, fours = np.array([v[0] for v in SEEDS.values()]), np.array([v[1] for v in SEEDS.values()])
    gains = ones - fours
    print(f"   Four heads win on all four, by {gains.min():.3f} to {gains.max():.3f}, {gains.mean():.3f} on average:"
          " this run is one of")
    print(f"   the better ones. One head alone moves by {ones.max() - ones.min():.3f} from one start to another, so"
          " differences")
    print("   that small between earlier rows of the scoreboard (3.1 2.077, 3.2 2.075, 3.3 2.095) are probably inside")
    print("   that noise too (measured here on 3.3's model only).")
    print("   Any seed's row: uv run lessons/ch3/heads.py --seed N")
    assert SEEDS[0] == (round(score[1], 3), round(score[4], 3)) and (gains > 0).all()

    # Where the gain is: the loss at each place of the window, as in 3.3's part 4.
    print("\n   Loss on unseen text at each place of the window (lower is better):")
    print("   place    " + "  ".join(f"{t:>5}" for t in causal.PLACES_SHOWN))
    for heads in HEADS_RUN:
        print(f"   {heads} head{'s' if heads > 1 else ' '}  " + "  ".join(f"{by_place[heads][t - 1]:5.3f}"
                                                                  for t in causal.PLACES_SHOWN))
    one, four = by_place[1], by_place[4]
    print(f"   At places 1 to 4, four heads are a little worse ({four[0]:.3f} against {one[0]:.3f} at place 1).")
    print("   Place 1 sees only itself, so every head gives itself weight 1 and both models use the same formula")
    print("   there, x × Wv into the readout: the difference is only in what their knobs learned. From place 5 on")
    print(f"   four heads are better at every place, by {(one[4:] - four[4:]).mean():.2f} on average, and most at the"
          " end: one head")
    print(f"   drifts worse toward place 32 ({one[31]:.3f}), four heads stay level ({four[31]:.3f}).")
    assert (four[:4] > one[:4]).all() and (four[4:] < one[4:]).all() and one[31] - four[31] > 0.05

    # 3. What each head looks at.
    by_distance, word_start = looks_back(model[4], val_stream, 4, stoi[" "])
    one_distance, one_start = looks_back(model[1], val_stream, 1, stoi[" "])
    print("\n3. What each of the four heads looks at, from the last place of 4,000 unseen windows. Its weight at each")
    print("   distance back, averaged (0 = the character itself, 1 = the one before), and its weight on the space")
    print("   where the current word started, when that is 2 to 8 characters back:")
    print("            " + "".join(f"{k:>6}" for k in range(8)) + "   8-31   word start")
    rows = [(f"head {h + 1}", by_distance[h], word_start[h]) for h in range(4)]
    for name, dist, start_w in rows + [("1 head", one_distance[0], one_start[0])]:
        print(f"   {name:<8}" + "".join(f"{w:6.0%}" for w in dist[:8]) + f"   {dist[8:].sum():4.0%}   {start_w:9.0%}")
    near = by_distance[:, 0]
    on_self = [h + 1 for h in range(4) if near[h] > 0.5]  # mostly on the character itself, as the one head is
    split = [h + 1 for h in range(4) if near[h] <= 0.5]  # the character before about as much as itself
    on_start = [h + 1 for h in range(4) if word_start[h] > 1.5 * one_start[0]]
    far = by_distance[:, 8:].sum(axis=1).max()
    print(f"   Two kinds of head. Heads {names(on_self)} stay mostly on the character itself, as the one head does;")
    print(f"   heads {names(split)} give the character before about as much. Heads {names(on_start)} give the word's"
          f" start {word_start[np.array(on_start) - 1].min():.0%} or")
    print(f"   more, where one head gave it {one_start[0]:.0%}. But none looks far: past 7 back, no head's weight"
          f" adds up to more")
    print(f"   than {far:.0%}. So the gain toward the end of the window isn't from reading further back; what it is"
          " from, this")
    print("   lesson doesn't show.")
    assert len(on_self) == 2 and len(split) == 2 and len(on_start) >= 2 and far < 0.05
    assert (by_distance[np.array(split) - 1, 1] > 0.8 * near[np.array(split) - 1]).all()

    ids = [BOUNDARY] + encode("She was born in", stoi)
    A = attention(model[4], ids, 4)[:, -1]
    print("\n   After \"She was born in\", the last 'n' asking. Each head's weights on the last 5 characters"
          " (r, n, ␣, i, n):")
    for h in range(4):
        print(f"   head {h + 1}: " + "  ".join(f"{w:4.0%}" for w in A[h, -5:]))
    A1 = attention(model[1], ids, 1)[0, -1]
    print("   1 head: " + "  ".join(f"{w:4.0%}" for w in A1[-5:]))
    print(f"   In one sentence: head {A[:, -1].argmax() + 1} looks at the 'n' itself ({A[:, -1].max():.0%}), head"
          f" {A[:, -3].argmax() + 1} at the space before \"in\"")
    print(f"   ({A[:, -3].max():.0%}), where the word starts. The one head shares one set of weights between them:"
          f" {A1[-1]:.0%} and {A1[-3]:.0%}.")
    assert A1[-1] < A[:, -1].max() and A1[-3] < A[:, -3].max()
    assert A[:, -1].max() > 0.5 and A[:, -3].max() > 0.5 and A[:, -1].argmax() != A[:, -3].argmax()

    ids = [BOUNDARY] + encode("Trees are falling do", stoi)
    nxt = follows(stream, encode("falling do", stoi))
    p1, p4 = next_probs(model[1], ids, 1), next_probs(model[4], ids, 4)
    print("\n   \"Trees are falling do\": the training text has 'w' next "
          f"{nxt[stoi['w']] / nxt.sum():.0%} of {nxt.sum()} times.")
    for name, pr in [("1 head ", p1), ("4 heads", p4)]:
        print(f"   {name} guesses: " + ", ".join(f"'{shown(itos[i])}' {pr[i]:.0%}" for i in np.argsort(pr)[::-1][:5]))
    w = stoi["w"]
    print(f"   No better here, a little worse: 'w' {p1[w]:.0%} with one head, {p4[w]:.0%} with four. Nothing shows")
    print("   it read \"falling\", 4 to 10 characters back: no head looks that far.")
    assert p4.argmax() != w and p4[w] < p1[w]
    np.savez(CURVES, **{f"by_place{h}": by_place[h] for h in HEADS_RUN},
             by_distance=by_distance, word_start=word_start, one_head=one_distance[0], one_start=one_start[0])

    # 4. Where it stands, and what it writes.
    rng = np.random.default_rng(0)
    seen, more = complete("The history of", stoi, lambda ids: next_probs(model[4], ids, 4), rng, 100, 1.0)
    end = " ¶ (the model ended the article)" if len(more) < 100 else ""
    print("\n4. On the unseen articles (lower is better):")
    for name, value in [("3.2 attention, place scores", QKV_UNSEEN), ("3.3 one head", CAUSAL_UNSEEN),
                        ("3.4 four heads", score[4]), ("2.6 MLP, 8 joined", MLP_UNSEEN),
                        ("2.7 bigger MLP", MLP_BIG_UNSEEN)]:
        print(f"   {name:<30} {value:.3f}")
    print(f"   Its sample, after \"The history of\" (seed 0): {show(decode(seen + more, itos))}{end}")
    print(f"   ({time.perf_counter() - start:.0f} s in all)")
