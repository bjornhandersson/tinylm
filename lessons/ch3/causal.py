# Lesson 3.3: causal masking and positions. Every character asks, none may peek ahead, and each knows where it is.
#
# What to expect, up front: chapter 3's lessons are parts, and this one lands at 2.095 on unseen text: the top of
# the 1.8-2.1 the parts were expected to reach, 0.02 worse than lesson 3.2, and short of the MLP's 1.878 and 1.731.
# It can see 32 characters but gains only 0.03 past the first four. What does work: without the mask it
# cheats (part 2), with positions it tells 3.2's twins apart (part 5). It runs in about 3½ minutes on a Mac.
#
# Two pieces, one model.
#
# Positions. In lesson 3.2 the last 'n' of "She was born in" and the 'n' of "born" were twins: the same letter, so the
# same key, the same weight and the same value. A dot product can't tell where a character sits. Now every place in
# the window gets a learned vector of its own, P[t]: lesson 2.5's embedding table, looked up by place instead of by
# character. It's added to the character's embedding, x = C[character] + P[place], before the queries, keys and
# values are made. So a key and a value now say what the character is *and* where it is. 3.2's place scores were a
# stopgap that could only move where the model looked; they go.
#
# Causal masking. In 3.2 only the character just before asked. Now every character asks: a window of 32 characters
# gives 32 guesses at once, each character guessing the one after it, so one window teaches 32 things. But then
# the character at place t could look at place t + 1, and that is the very character it's asked to guess. So its
# scores for every later place are set to −∞ before the softmax: e^−∞ = 0, their weights are exactly 0, and each
# character sees only itself and what came before. The grid of weights becomes a triangle. In control terms it's
# a causal filter: no look-ahead, the way a controller can't use tomorrow's measurement.
#
#   a window of 32 characters, each:  x = C[character] + P[place]               (16 numbers)
#     └─ query, key, value:           x × Wq, x × Wk, x × Wv                     (16 numbers each, as in 3.2)
#        └─ scores:                   every query against every key, / 4; later places: −∞
#           └─ softmax per row:       each character's weights over itself and the places before it
#              └─ each character's weighted average of the values, then 3.2's readout: 200 tanh → 75 scores
#                 └─ the loss: averaged over all 32 guesses of the window
#
# Knobs: C 75 × 16 = 1,200, P 32 × 16 = 512, Wq Wk Wv 16 × 16 each = 768, W1 16 × 200 + b1 200 = 3,400,
# W2 200 × 75 + b2 75 = 15,075: 20,955 in all. Reading 32 characters instead of 8 costs only P's 24 extra rows,
# 384 knobs. Lesson 2.6's MLP would need 24 × 10 × 200 = 48,000 more.
import time
from pathlib import Path

import numpy as np

from lessons.ch3.qkv import SAVED as QKV_SAVED
from lessons.ch3.qkv import next_probs as qkv_next_probs
from tinylm.bigram import encode_corpus
from tinylm.mlp import load, save
from tinylm.split import load_split
from tinylm.vocab import BOUNDARY, decode, encode, load_vocab
from tools.complete import complete

SAVED = Path(__file__).parent.parent.parent / "data" / "attention-causal.npz"
T = 32  # the window: how many characters it reads
# 16 windows of 32: 512 guesses a step, about 3.2's 500. But the 32 guesses of a window share most of their text,
# so a step teaches less than 500 places scattered over the text did: 150,000 steps instead of 50,000. (At 50,000 it
# scores 2.138; a learning rate of 1, lowered to 0.1 at the end as in lesson 2.7, did no better than 0.3.)
STEPS, LR, BATCH = 150_000, 0.3, 16
FIRST_SCORED = 8  # the scoreboard rule: only places with at least 8 characters to read (place 8 reads 1-8)
SCORE_STRIDE = T - FIRST_SCORED + 1  # and windows 25 apart, so places 8-32 of one meet places 8-32 of the next
CHEAT_STEPS = 3_000  # part 2: long enough to learn to copy the next character
CURVES = SAVED.with_name("attention-causal-curves.npz")  # part 2's and 4's losses by place, for the tool's --curves
PLACES_SHOWN = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
BIGRAM_UNSEEN, QKV_UNSEEN, MLP_UNSEEN, MLP_BIG_UNSEEN = 2.526, 2.075, 1.878, 1.731  # lessons 2.4, 3.2, 2.6, 2.7


def init(V, T=T, d=16, head=16, hidden=200, seed=0):
    # d = 16 numbers per character, not 3.2's 10: the same vector now carries what the character is and where it
    # sits, and 16 is also the head size, as in 3.2. It adds 450 knobs to C.
    rng = np.random.default_rng(seed)
    return {
        "C": rng.normal(0, 1, (V, d)),
        "P": rng.normal(0, 1, (T, d)),  # one row per place: lesson 2.5's table, indexed by place
        "Wq": rng.normal(0, 1, (d, head)) / np.sqrt(d),
        "Wk": rng.normal(0, 1, (d, head)) / np.sqrt(d),
        "Wv": rng.normal(0, 1, (d, head)) / np.sqrt(d),
        "W1": rng.normal(0, 1, (head, hidden)) / np.sqrt(head),
        "b1": np.zeros(hidden),
        "W2": rng.normal(0, 1, (hidden, V)) / np.sqrt(hidden),
        "b2": np.zeros(V),
    }


def softmax_last(S):
    # Lesson 2.2's softmax over the last axis. Each row has at least one score that isn't −∞ (its own place), so
    # its largest is a real number, and e^(−∞ − largest) is a clean 0.
    E = np.exp(S - S.max(axis=-1, keepdims=True))
    return E / E.sum(axis=-1, keepdims=True)


def forward(p, X, mask=True):
    # X: windows × places, character numbers. Returns what the backward pass needs, and 75 scores at every place.
    # mask=False is only for part 2's demonstration of what goes wrong without it.
    n = X.shape[1]
    x = p["C"][X] + p["P"][:n]  # what each character is, plus where it is
    Q, K, Vals = x @ p["Wq"], x @ p["Wk"], x @ p["Wv"]
    root = np.sqrt(Q.shape[-1])
    S = Q @ K.transpose(0, 2, 1) / root  # every query against every key: windows × n × n
    if mask:
        later = np.triu(np.ones((n, n), dtype=bool), k=1)  # True above the diagonal: places after the one asking
        S = np.where(later, -np.inf, S)
    A = softmax_last(S)  # row t: character t's weights over the places it may see
    O = A @ Vals  # each character's weighted average of the values
    h = np.tanh(O @ p["W1"] + p["b1"])  # 3.2's readout, used for each place's guess
    return x, Q, K, Vals, A, O, h, h @ p["W2"] + p["b2"]


def loss_and_grads(p, X, Y, mask=True):
    # The loss averaged over every guess (Y[w, t] is the character after X[w, t]), and every knob's gradient by hand:
    # 3.2's steps, now with a whole row of queries per window instead of one.
    x, Q, K, Vals, A, O, h, z = forward(p, X, mask)
    n_guesses, root = Y.size, np.sqrt(Q.shape[-1])
    Pr = softmax_last(z)
    w, t = np.indices(Y.shape)
    loss = -np.log(Pr[w, t, Y]).mean()
    g = Pr
    g[w, t, Y] -= 1  # lesson 2.2: p − truth, at every place
    g /= n_guesses
    H, Vn = h.shape[-1], g.shape[-1]
    grads = {"W2": h.reshape(-1, H).T @ g.reshape(-1, Vn), "b2": g.sum(axis=(0, 1))}
    dpre = (g @ p["W2"].T) * (1 - h * h)
    grads["W1"], grads["b1"] = O.reshape(-1, O.shape[-1]).T @ dpre.reshape(-1, H), dpre.sum(axis=(0, 1))
    dO = dpre @ p["W1"].T
    # Through the averages O = A @ Vals: as in 3.2, for every row at once.
    dA = dO @ Vals.transpose(0, 2, 1)
    dVals = A.transpose(0, 2, 1) @ dO
    # Through the softmax, row by row (3.1's step). A masked place has weight exactly 0, so its slope comes out 0
    # by itself: nothing learns to use the future.
    dS = A * (dA - (A * dA).sum(axis=-1, keepdims=True))
    # Through the scores S = Q Kᵀ / 4 (3.2's dot products, all of them).
    dQ = dS @ K / root
    dK = dS.transpose(0, 2, 1) @ Q / root
    xf = x.reshape(-1, x.shape[-1])
    for name, d in [("Wq", dQ), ("Wk", dK), ("Wv", dVals)]:
        grads[name] = xf.T @ d.reshape(-1, d.shape[-1])
    dx = dQ @ p["Wq"].T + dK @ p["Wk"].T + dVals @ p["Wv"].T
    # x = C[character] + P[place]: the slope goes to both, unchanged. Each character's row of C collects its shares
    # (np.add.at, as in lesson 2.6); each place's row of P collects the shares of that place in every window.
    grads["C"] = np.zeros_like(p["C"])
    np.add.at(grads["C"], X, dx)
    grads["P"] = np.zeros_like(p["P"])
    grads["P"][: X.shape[1]] = dx.sum(axis=0)
    return loss, grads


def windows(stream, starts, n=T):
    # The windows starting at 'starts', and for each the characters one place later: what each place must guess.
    idx = starts[:, None] + np.arange(n)
    return stream[idx].astype(np.int64), stream[idx + 1].astype(np.int64)


def train(stream, V, steps=STEPS, lr=LR, mask=True, seed=0):
    # Lesson 2.3's loop: random windows each step, one nudge against the gradient. Yields (step, batch loss, knobs).
    p = init(V, seed=seed)
    rng = np.random.default_rng(seed)
    for step in range(steps + 1):
        X, Y = windows(stream, rng.integers(0, len(stream) - T - 1, BATCH))
        loss, grads = loss_and_grads(p, X, Y, mask)
        yield step, loss, p
        if step < steps:
            p = {name: value - lr * grads[name] for name, value in p.items()}


def losses_by_place(p, stream, stride, mask=True, chunk=4_000):
    # Every window of the stream starting 0, stride, 2 × stride, ...: the summed loss at each of its 32 places, and
    # how many windows. A chunk of windows at a time.
    starts = np.arange(0, len(stream) - T - 1, stride)
    total = np.zeros(T)
    for a in range(0, len(starts), chunk):
        X, Y = windows(stream, starts[a : a + chunk])
        z = forward(p, X, mask)[-1]
        z = z - z.max(axis=-1, keepdims=True)
        w, t = np.indices(Y.shape)
        total -= (z[w, t, Y] - np.log(np.exp(z).sum(axis=-1))).sum(axis=0)
    return total, len(starts)


def scoreboard_loss(p, stream):
    # The scoreboard rule: windows of 32 moving 25 at a time, scoring places 8 to 32. Window s scores the characters
    # s + 8 ... s + 32, the next one s + 33 ...: every character is scored once (but the first 8 and the last few of
    # the stream), and always with at least 8 characters before it, never less than the 8-character models had.
    total, count = losses_by_place(p, stream, SCORE_STRIDE)
    return total[FIRST_SCORED - 1 :].sum() / (count * (T - FIRST_SCORED + 1))


def next_probs(p, ids):
    # The next symbol's probabilities after 'ids': its last 32 symbols, places counted from 0, the guess at the end.
    ids = list(ids[-T:])
    z = forward(p, np.array([ids]))[-1][0, -1]
    e = np.exp(z - z.max())
    return e / e.sum()


def attention(p, ids):
    # The triangle of weights for the last 32 symbols of 'ids': row t is character t's weights.
    return forward(p, np.array([list(ids[-T:])]))[4][0]


def show(text):
    return text.replace("\n", "↵")


def shown(c):
    return {" ": "␣", "\n": "↵"}.get(c, c)


def follows(stream, pattern):
    # How often each symbol comes right after 'pattern' in the stream: counted, the way lesson 0.2 counted pairs.
    m = len(pattern)
    hit = np.ones(len(stream) - m, dtype=bool)
    for j, c in enumerate(pattern):
        hit &= stream[j : len(stream) - m + j] == c
    return np.bincount(stream[np.flatnonzero(hit) + m], minlength=int(stream.max()) + 1)


def check_gradients():
    # The backward pass against nudging (lesson 1.1) on a tiny model: 5 symbols, a window of 4, 2 numbers, head 3,
    # 4 hidden neurons. Every knob is nudged, P too, and one window repeats a symbol.
    p = init(5, T=4, d=2, head=3, hidden=4, seed=1)
    X, Y = np.array([[2, 2, 0, 1], [1, 3, 4, 3]]), np.array([[2, 0, 1, 4], [3, 4, 3, 0]])
    _, grads = loss_and_grads(p, X, Y)
    eps = 1e-6
    for name in p:
        for idx in np.ndindex(p[name].shape):
            p[name][idx] += eps
            up = loss_and_grads(p, X, Y)[0]
            p[name][idx] -= 2 * eps
            down = loss_and_grads(p, X, Y)[0]
            p[name][idx] += eps
            assert abs((up - down) / (2 * eps) - grads[name][idx]) < 1e-6, (name, idx)
    # The mask works: change the last character of a window, and no earlier place's scores move. Without the mask
    # they all would.
    z1, z2 = forward(p, X)[-1], forward(p, np.array([[2, 2, 0, 4], [1, 3, 4, 3]]))[-1]
    assert np.allclose(z1[0, :3], z2[0, :3]) and not np.allclose(z1[0, 3], z2[0, 3])
    u1, u2 = forward(p, X, mask=False)[-1], forward(p, np.array([[2, 2, 0, 4], [1, 3, 4, 3]]), mask=False)[-1]
    assert not np.allclose(u1[0, :3], u2[0, :3])
    # The scoreboard rule's windows: stride T - 7 = 25, and places 8 to 32 of window s guess characters s + 8 to
    # s + 32, so consecutive windows meet without a gap or an overlap.
    guessed = [s + t + 1 for s in range(0, 100, SCORE_STRIDE) for t in range(FIRST_SCORED - 1, T)]
    assert SCORE_STRIDE == 25 and guessed == list(range(FIRST_SCORED, FIRST_SCORED + len(guessed)))


if __name__ == "__main__":
    # 1. The mask, by hand: four characters, every query against every key.
    S = np.array([[2.0, 1.0, 0.5, 3.0], [1.0, 2.0, 2.5, 0.0], [0.5, 1.0, 1.0, 2.0], [1.0, 0.0, 1.0, 1.0]])
    later = np.triu(np.ones((4, 4), dtype=bool), k=1)
    A = softmax_last(np.where(later, -np.inf, S))
    print("1. Scores of 4 characters, each row one character asking, each column one it could look at:")
    for r in range(4):
        print("   " + "  ".join(f"{S[r, c]:4.1f}" if not later[r, c] else "  −∞" for c in range(4)))
    print("   Everything right of the diagonal is a later character: its score becomes −∞, e^−∞ = 0. The weights:")
    for r in range(4):
        print("   " + "  ".join(f"{A[r, c]:4.2f}" for c in range(4)))
    print("   A triangle: the first character can see only itself, the last sees all four. Each row still adds up")
    print("   to 1, over the places it may see.")
    assert np.allclose(A[later], 0) and np.allclose(A.sum(axis=1), 1)
    check_gradients()
    print("   The backward pass by hand matches nudging, P included, and changing a character moves no earlier")
    print("   place's guess (without the mask, it would).\n")

    itos, stoi = load_vocab()
    V = len(itos)
    train_articles, val_articles = load_split()
    stream, val_stream = encode_corpus(train_articles, stoi), encode_corpus(val_articles, stoi)
    some_val = val_stream[:3_000_000]  # parts 2 and 4: the first 3 million unseen characters, enough for averages
    start = time.perf_counter()

    # 2. Without the mask, the model cheats.
    print(f"2. The same model WITHOUT the mask, {CHEAT_STEPS:,} steps. Every place can see the next character, which"
          " is its answer.")
    for _, _, cheat in train(stream, V, CHEAT_STEPS, mask=False):
        pass
    peek, n_peek = losses_by_place(cheat, some_val, T, mask=False)
    honest, n_honest = losses_by_place(cheat, some_val, T, mask=True)
    peek, honest = peek / n_peek, honest / n_honest
    print(f"   Loss on unseen text, allowed to peek (as in its training): places 1-31 average {peek[:-1].mean():.3f},"
          f" place 32 {peek[-1]:.3f}.")
    print(f"   It looks brilliant: {peek[:-1].mean():.2f} is far below anything on the scoreboard. It learned to copy"
          " the character one place ahead.")
    print(f"   Place 32 has nothing ahead of it to copy, so it learned what it could in {CHEAT_STEPS:,} steps:"
          f" {peek[-1]:.2f}, about")
    print("   what knowing only how common each character is scores (3.223).")
    Xc, Yc = windows(some_val, np.arange(0, 32_000, T))
    out = forward(cheat, Xc)
    zc = out[-1][:, :-1]  # the mask on, places 1-31
    looked_at = np.take_along_axis(Xc, out[4][:, :-1].argmax(axis=-1), axis=1)  # the character it weighs most
    copies = (zc.argmax(axis=-1) == looked_at).mean()
    sure = softmax_last(zc).max(axis=-1).mean()
    right = (zc.argmax(axis=-1) == Yc[:, :-1]).mean()
    print(f"   The same model, not allowed to peek (the mask on): places 1-31 average {honest[:-1].mean():.3f}, worse"
          " than knowing")
    print(f"   nothing (4.317). It still copies, now a character it can see: its top guess gets {sure:.0%} on average,"
          f" and is")
    print(f"   right {right:.0%} of the time; {copies:.0%} of the time its guess is the character it weighs most. Sure,"
          " and wrong.")
    rng = np.random.default_rng(0)
    seen, more = complete("The history of", stoi, lambda ids: next_probs(cheat, ids), rng, 60, 1.0)
    end = " ¶ (it ended the article)" if len(more) < 60 else ""
    print(f"   And writing, where there is never a next character to copy: {show(decode(seen + more, itos))}{end}")
    print("   That's why the mask: in training every place has its answer one step ahead; in use, it never does.")
    print(f"   ({time.perf_counter() - start:.0f} s so far)\n")
    assert peek[:-1].mean() < 1.0 and honest[:-1].mean() > 4.317 and abs(peek[-1] - honest[-1]) < 1e-9
    assert sure > 0.5 and right < 0.2 and copies > 0.7 and abs(peek[-1] - 3.223) < 0.1

    # 3. With the mask: the real model.
    print(f"3. With the mask, {STEPS:,} steps of {BATCH} windows of {T}, learning rate {LR}:")
    for step, _, p in train(stream, V):
        pass
    save(p, SAVED)
    score = scoreboard_loss(p, val_stream)
    total, count = losses_by_place(p, val_stream, T)
    by_place = total / count
    every = by_place.mean()
    np.savez(CURVES, by_place=by_place, peek=peek, honest=honest)
    print("   Loss on the unseen articles, by the scoreboard's rule (every character scored once, each with 8 to 32")
    print(f"   characters before it): {score:.3f}. Averaged over all 32 places, the usual way: {every:.3f}, higher")
    print("   because places 1 to 7 guess with fewer than 8 characters to read.")
    print(f"   Saved to {SAVED.relative_to(SAVED.parent.parent)}: uv run tools/watch_causal.py")
    print(f"   ({time.perf_counter() - start:.0f} s so far)\n")
    assert every > score

    # 4. The loss by place: does reading further back help?
    print("4. Loss on unseen text at each place of the window (lower is better):")
    print("   " + "  ".join(f"{t:>5}" for t in PLACES_SHOWN))
    print("   " + "  ".join(f"{by_place[t - 1]:5.3f}" for t in PLACES_SHOWN))
    print(f"   Place 1 reads one character, as the bigram does, and scores {by_place[0]:.3f}, a little worse than the"
          f" bigram's {BIGRAM_UNSEEN}:")
    print("   the bigram is a counted table, the best one character allows; here its knobs are shared with 31 other")
    print(f"   places. By place 4 it's at {by_place[3]:.3f}, by place 16")
    print(f"   a little lower, {by_place[15]:.3f}, then worse again toward place 32, {by_place[31]:.3f}. It can see 32"
          " characters and")
    print(f"   gains only {by_place[3] - by_place[15]:.2f} past the first four. At place 8 it's"
          f" {by_place[7] - QKV_UNSEEN:+.3f} against 3.2's {QKV_UNSEEN}, which saw the")
    print("   same 8: here, positions and every-place training bought nothing.")
    assert by_place[0] > BIGRAM_UNSEEN and by_place[15] < by_place[3] and by_place[31] > by_place[15]
    assert by_place[3] - by_place[15] < 0.05 and by_place[7] > QKV_UNSEEN - 0.01
    print()

    # 5. The two benchmarks: the twins, and "Trees are falling do".
    qkv_model = load(QKV_SAVED) if QKV_SAVED.exists() else None
    ids = [BOUNDARY] + encode("She was born in", stoi)
    w = attention(p, ids)[-1]
    print("5. After \"She was born in\", the last 'n' asking. Its weights on the last 5 characters (r, n, ␣, i, n):")
    print(f"   3.3: {'  '.join(f'{x:.0%}' for x in w[-5:])}. The 'n' of \"born\" gets {w[-4]:.0%}, the last 'n'"
          f" itself {w[-1]:.0%}.")
    print("   3.2's content-only model, without places, gave the two exactly the same, 33% each. Now the place is")
    print("   part of every key: the twins are told apart.")
    assert w[-1] > 3 * w[-4]
    print("   \"Trees are falling do\". What the training text has next, after each ending:")
    for ending in ["falling do", " do"]:
        nxt = follows(stream, encode(ending, stoi))
        best = [i for i in np.argsort(nxt)[::-1][:3] if nxt[i]]  # the three most common, those that come up at all
        print(f"     after \"{ending}\": " + ", ".join(f"'{shown(itos[i])}' {nxt[i] / nxt.sum():.0%}" for i in best)
              + f"  ({nxt.sum():,} times)")
        if ending == "falling do":
            assert nxt.argmax() == stoi["w"]
    ids = [BOUNDARY] + encode("Trees are falling do", stoi)
    pr = next_probs(p, ids)
    top = np.argsort(pr)[::-1][:5]
    print("     3.3 guesses: " + ", ".join(f"'{shown(itos[i])}' {pr[i]:.0%}" for i in top))
    assert pr.argmax() != stoi["w"]
    if qkv_model is not None:
        pq = qkv_next_probs(qkv_model, ids)
        tq = np.argsort(pq)[::-1][:5]
        print("     3.2 guessed: " + ", ".join(f"'{shown(itos[i])}' {pq[i]:.0%}" for i in tq))
        print(f"   'w' moves up, from {pq[stoi['w']]:.1%} to {pr[stoi['w']]:.1%}, but not to the top. The guesses look"
              " like what follows")
        print("   \" do\" in general, not \"falling do\": nothing shows it read \"falling\", 4 to 10 characters back.")
        assert pr[stoi["w"]] > pq[stoi["w"]]
    print(f"   ({time.perf_counter() - start:.0f} s so far)\n")

    # 6. Where it stands, and what it writes.
    rng = np.random.default_rng(0)
    seen, more = complete("The history of", stoi, lambda ids: next_probs(p, ids), rng, 100, 1.0)
    end = " ¶ (the model ended the article)" if len(more) < 100 else ""
    print("6. On the unseen articles (lower is better):")
    for name, value in [("2.4 bigram", BIGRAM_UNSEEN), ("3.2 attention, place scores", QKV_UNSEEN),
                        ("3.3 masked, positions, 32 back", score), ("2.6 MLP, 8 joined", MLP_UNSEEN),
                        ("2.7 bigger MLP", MLP_BIG_UNSEEN)]:
        print(f"   {name:<32} {value:.3f}")
    print(f"   Its sample, after \"The history of\" (seed 0): {show(decode(seen + more, itos))}{end}")
    print("   Why so little from the characters past the first four? What we expect, not yet shown: everything it")
    print("   reads reaches its guess through one weighted average of 16 numbers, a single blend; even the character")
    print("   asking gets into its own guess only through that blend. Lesson 3.4 gives it several blends (heads), 3.5")
    print("   a path around the blend for the character itself.")
    assert MLP_UNSEEN < QKV_UNSEEN < score < 2.1
