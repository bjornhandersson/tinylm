# Lesson 3.2: queries, keys and values. The weights now depend on what the text says.
#
# Lesson 3.1 blended the last 8 characters with 8 learned weights, one per place back: a filter with fixed taps.
# "1 back" got 61% in every context, after "the k" or after "1987,". Here each context works out its own weights,
# from the characters themselves:
#
#   the character just before asks a question:     its query,  q   = its embedding × Wq    (16 numbers)
#   each of the last 8 characters offers a label:  its key,    k_j = its embedding × Wk    (16 numbers)
#                              and a content:      its value,  v_j = its embedding × Wv    (16 numbers)
#   score_j  = how well the query and key j line up: their dot product (multiply pairwise, add: lesson 2.5's U
#              did the same), divided by √16 = 4
#   weights  = softmax of the 8 scores (lesson 3.1): above 0, adding up to 1, different for every context
#   output   = the weighted average of the 8 values, then lesson 2.6's layer of 200 tanh neurons, 75 scores, loss
#
# In control terms, 3.1 was a filter with fixed taps; this is gain scheduling: the taps are scheduled on the signal
# itself. The query says what the character just before is looking for; each key says what its character has to
# offer; where they line up, the weight goes.
#
# Why divide by 4: a dot product of 16 pairs is a sum of 16 products, and sums of more terms come out bigger. Big
# scores make the softmax put everything on one place, where its slope is almost 0 and learning stalls (lesson 1.5
# saw the same with tanh). Dividing by √16 keeps the scores about as spread out as one product, whatever the size.
#
# Why the character just before asks: it's the one whose next character we're guessing. It sees itself among the 8
# (its own key, 1 back), as in a GPT.
#
# Why 16 numbers: 16 is more than the embedding's 10, but the keys and values can't hold anything the embeddings
# didn't: they're made from them. 16 is chosen so that √16 = 4. What's new here is the idea, three roles for each
# character, not the extra knobs: in this small model, Wv could even be folded into W1.
#
# A stopgap for order. A dot product doesn't know where a key sits: an 'e' one back and an 'e' three back give the
# same key, so the same score. Without help the model would be blind to order, like 3.1's plain average. So 3.1's 8
# learned place scores are kept and added to the content scores: score_j = q·k_j / 4 + s_j. They can move where the
# model looks, never what a key or value says: an 'e' one back and an 'e' three back still carry the same value.
# Lesson 3.3 gives the model real positions, and these place scores go. Part 2 trains without them, to show what
# content alone can do.
#
# What to expect, said up front: the weights now depend on the text, and that buys almost nothing here. With the
# place scores, it scores 2.075 on unseen text against 3.1's 2.077, and it doesn't beat lesson 2.6's MLP (1.878).
# The highlight is part 2: with no idea of order at all, it learns where to look from the letters alone, and still
# beats the bigram. It runs in about 4 minutes on a Mac: two trainings, one after the other.
#
# Knobs: C 75 × 10 = 750, Wq Wk Wv 10 × 16 each = 480, the 8 place scores, W1 16 × 200 + b1 200 = 3,400,
# W2 200 × 75 + b2 75 = 15,075: 19,713 in all.
import time
from pathlib import Path

import numpy as np

from lessons.ch3.by_place import SAVED as BY_PLACE_SAVED
from lessons.ch3.by_place import weights
from tinylm.bigram import encode_corpus
from tinylm.mlp import PERIOD, contexts, load, save
from tinylm.neural_bigram import softmax
from tinylm.split import load_split
from tinylm.vocab import BOUNDARY, decode, encode, load_vocab
from tools.complete import complete

DATA = Path(__file__).parent.parent.parent / "data"
SAVED = DATA / "attention-qkv.npz"  # content and place, part 3
SAVED_CONTENT = DATA / "attention-qkv-content.npz"  # content only, part 2
STEPS, LR = 50_000, 0.3  # lessons 2.6's and 3.1's, so the three compare
BIGRAM_UNSEEN = 2.526  # lesson 2.4
BY_PLACE_UNSEEN = 2.077  # lesson 3.1: the same 8 characters, weights by place only
MLP_UNSEEN = 1.878  # lesson 2.6: the same 8 characters, joined
EXAMPLES = ["The history of", "The king of Swe", "In 1987, the", "United Sta", "She was born in"]


def init(V, context=8, d=10, head=16, hidden=200, seed=0):
    # As lesson 3.1's init, plus the three matrices that make queries, keys and values, each divided by √10 as
    # lesson 2.6's layers are. The place scores start at 0, as in 3.1.
    rng = np.random.default_rng(seed)
    return {
        "C": rng.normal(0, 1, (V, d)),
        "Wq": rng.normal(0, 1, (d, head)) / np.sqrt(d),
        "Wk": rng.normal(0, 1, (d, head)) / np.sqrt(d),
        "Wv": rng.normal(0, 1, (d, head)) / np.sqrt(d),
        "s": np.zeros(context),
        "W1": rng.normal(0, 1, (head, hidden)) / np.sqrt(head),
        "b1": np.zeros(hidden),
        "W2": rng.normal(0, 1, (hidden, V)) / np.sqrt(hidden),
        "b2": np.zeros(V),
    }


def forward(p, X):
    # X: one row of 8 context symbols per example, the oldest first. Returns what the backward pass needs, and the
    # 75 scores per row. A is the attention: one row of 8 weights per example, each row its own.
    E = p["C"][X]  # examples × 8 places × 10
    q = E[:, -1] @ p["Wq"]  # the character just before asks: examples × 16
    K = E @ p["Wk"]  # every character's key: examples × 8 × 16
    Vals = E @ p["Wv"]  # and its value
    root = np.sqrt(q.shape[1])
    S = np.einsum("nh,njh->nj", q, K) / root + p["s"]  # 8 scores per example: content, plus place (the stopgap)
    A = softmax(S)  # lesson 2.2's softmax, one row per example: 8 weights adding up to 1
    avg = np.einsum("nj,njh->nh", A, Vals)  # each example's weighted average of its 8 values
    h = np.tanh(avg @ p["W1"] + p["b1"])
    return E, q, K, Vals, A, avg, h, h @ p["W2"] + p["b2"]


def loss_and_grads(p, X, Y):
    # The average loss and every knob's gradient, by hand. Lesson 3.1's backward pass, with the weights now worked
    # out per example from the queries and keys, so the slope goes on back through them.
    E, q, K, Vals, A, avg, h, z = forward(p, X)
    n, root = len(X), np.sqrt(q.shape[1])
    P = softmax(z)
    loss = -np.log(P[np.arange(n), Y]).mean()
    g = P
    g[np.arange(n), Y] -= 1  # lesson 2.2: p − truth
    g /= n
    grads = {"W2": h.T @ g, "b2": g.sum(axis=0)}
    dpre = (g @ p["W2"].T) * (1 - h * h)  # back through the layer and tanh (lesson 2.6)
    grads["W1"], grads["b1"] = avg.T @ dpre, dpre.sum(axis=0)
    davg = dpre @ p["W1"].T
    # Through the average, as in lesson 3.1, with the values in place of the embeddings.
    dA = np.einsum("nh,njh->nj", davg, Vals)
    dVals = A[:, :, None] * davg[:, None, :]
    # Through the softmax: lesson 3.1's step, w × (dw − Σ w dw), now once for every example's own row.
    dS = A * (dA - (A * dA).sum(axis=1, keepdims=True))
    grads["s"] = dS.sum(axis=0)  # each place score is in every example's row
    # Through the dot products. score_j = q·k_j / 4: nudge q and score j moves by k_j / 4, nudge k_j and it moves by
    # q / 4. The query is in all 8 scores, so its slope sums 8 shares; each key is in one.
    dq = np.einsum("nj,njh->nh", dS, K) / root
    dK = dS[:, :, None] * q[:, None, :] / root
    # Through the three matrices: key and value are made from every place's embedding, the query from the last one.
    grads["Wq"] = E[:, -1].T @ dq
    grads["Wk"] = np.einsum("njd,njh->dh", E, dK)
    grads["Wv"] = np.einsum("njd,njh->dh", E, dVals)
    dE = dK @ p["Wk"].T + dVals @ p["Wv"].T
    dE[:, -1] += dq @ p["Wq"].T  # the character just before has three roles: query, key and value
    grads["C"] = np.zeros_like(p["C"])
    np.add.at(grads["C"], X, dE)  # every share into its row, as in lesson 2.6
    return loss, grads


def train(stream, V, steps=STEPS, context=8, lr=LR, learn_place=True, seed=0):
    # Lesson 3.1's loop. learn_place=False holds the place scores at 0: the weights come from content alone.
    p = init(V, context, seed=seed)
    rng = np.random.default_rng(seed)
    for step in range(steps + 1):
        k = rng.integers(context, len(stream), 500)
        loss, grads = loss_and_grads(p, contexts(stream, k, context), stream[k].astype(np.int64))
        yield step, loss, p
        if not learn_place:
            grads["s"] = np.zeros_like(p["s"])
        if step < steps:
            p = {name: value - lr * grads[name] for name, value in p.items()}


def loss_on(p, stream, chunk=200_000):
    # The average loss over every position of a stream, a chunk at a time, as lesson 3.1's.
    context = len(p["s"])
    positions = np.arange(context, len(stream))
    total = 0.0
    for a in range(0, len(positions), chunk):
        k = positions[a : a + chunk]
        z = forward(p, contexts(stream, k, context))[-1]
        z = z - z.max(axis=1, keepdims=True)
        total -= (z[np.arange(len(k)), stream[k]] - np.log(np.exp(z).sum(axis=1))).sum()
    return total / len(positions)


def window(ids, context=8, pad=PERIOD):
    # The last 8 symbols, padded on the left with '.' as in lesson 2.6.
    return [pad] * max(0, context - len(ids)) + list(ids[-context:])


def next_probs(p, ids):
    return softmax(forward(p, np.array([window(ids, len(p["s"]))]))[-1])[0]


def attention(p, ids):
    # The 8 weights the model puts on the last 8 symbols of 'ids', oldest first.
    return forward(p, np.array([window(ids, len(p["s"]))]))[4][0]


def check_gradients():
    # The backward pass against nudging (lesson 1.1), on a tiny model: 5 symbols, 3 back, 2 numbers each, head 3,
    # 4 hidden neurons. Every knob random, the place scores too, and one context repeats a symbol ("2, 2") and ends
    # with one that also sits earlier, so a share lost in the three roles would show.
    p = init(5, context=3, d=2, head=3, hidden=4, seed=1)
    p["s"] = np.random.default_rng(2).normal(0, 1, 3)
    X, Y = np.array([[2, 2, 0], [1, 2, 4], [3, 0, 3]]), np.array([1, 4, 2])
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


def show(text):
    return text.replace("\n", "↵")


def row(w):
    return "  ".join(f"{x:4.0%}" for x in w)


if __name__ == "__main__":
    # 1. One query, three keys, by hand.
    q = np.array([1.0, 0.0])
    keys = np.array([[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    vals = np.array([[10.0, 0.0], [0.0, 10.0], [5.0, 5.0]])
    scores = keys @ q / np.sqrt(2)
    w = weights(scores)
    print("1. A query (1, 0) and three keys, (2, 0), (0, 2) and (1, 1), each with a value: (10, 0), (0, 10), (5, 5).")
    print(f"   Scores, query · key / √2: {scores[0]:.2f}, {scores[1]:.2f}, {scores[2]:.2f}. Softmax: weights"
          f" {w[0]:.2f}, {w[1]:.2f}, {w[2]:.2f}.")
    out = w @ vals
    print(f"   The output, the weighted average of the values: ({out[0]:.2f}, {out[1]:.2f}). The key that lines up with"
          " the query wins.")
    q2 = np.array([0.0, 1.0])
    w2 = weights(keys @ q2 / np.sqrt(2))
    print(f"   Another query, (0, 1), against the same keys: weights {w2[0]:.2f}, {w2[1]:.2f}, {w2[2]:.2f}. A new")
    print("   question, new weights, from the same characters. 3.1's taps couldn't do that.")
    assert w.argmax() == 0 and w2.argmax() == 1
    check_gradients()
    print("   The backward pass by hand, through values, softmax, queries and keys, matches nudging on a tiny model.\n")

    itos, stoi = load_vocab()
    V = len(itos)
    train_articles, val_articles = load_split()
    stream, val_stream = encode_corpus(train_articles, stoi), encode_corpus(val_articles, stoi)
    start = time.perf_counter()

    # 2. Content only: the place scores held at 0.
    print(f"2. Weights from content only (no place scores). {STEPS:,} steps of 500, learning rate {LR}:")
    for _, _, content in train(stream, V, learn_place=False):
        pass
    content_loss = loss_on(content, val_stream)
    save(content, SAVED_CONTENT)
    print(f"   loss on the unseen articles: {content_loss:.3f} (lower is better). That beats the bigram's"
          f" {BIGRAM_UNSEEN},")
    print("   and this model has no idea of order at all: it can't tell 'the k' from 'eht k' by place. All it knows")
    print("   is which character asks (the one just before) and what each of the 8 characters is. From that alone it")
    print("   learns where to look, and what it finds says more than the last character alone does. It loses to")
    print(f"   3.1's {BY_PLACE_UNSEEN}, which knows the places but not the letters: on 8 characters, where something")
    print("   sits says more than what it is.")
    assert BY_PLACE_UNSEEN < content_loss < BIGRAM_UNSEEN
    print(f"   ({time.perf_counter() - start:.0f} s so far)\n")

    # 3. Content and place.
    print("3. Weights from content plus lesson 3.1's place scores:")
    for _, _, p in train(stream, V):
        pass
    both_loss = loss_on(p, val_stream)
    save(p, SAVED)
    print(f"   loss on the unseen articles: {both_loss:.3f}, against 3.1's {BY_PLACE_UNSEEN}: almost nothing gained."
          " The")
    print("   place scores do most of the work, and the content adds very little on top of them.")
    assert BY_PLACE_UNSEEN - 0.02 < both_loss < BY_PLACE_UNSEEN
    print(f"   ({time.perf_counter() - start:.0f} s so far)\n")

    # 4. What each looks at, next to 3.1's fixed taps.
    by_place = load(BY_PLACE_SAVED) if BY_PLACE_SAVED.exists() else None
    print("4. The weights on the last 8 characters, oldest first, for a few beginnings:")
    for prompt in EXAMPLES:
        ids = [BOUNDARY] + encode(prompt, stoi)
        chars = "".join(itos[i] for i in window(ids))
        print(f"   after \"{prompt}\"   (the 8: {' '.join('␣' if c == ' ' else c for c in chars)})")
        if by_place is not None:
            print(f"     3.1, by place:     {row(weights(by_place['s']))}")
        print(f"     content only:      {row(attention(content, ids))}")
        print(f"     content and place: {row(attention(p, ids))}")
    # How much the weights change from context to context: over 10,000 places of the unseen text, the spread
    # (standard deviation) of each place's weight. 3.1's is 0 at every place: the same taps everywhere.
    k = np.random.default_rng(1).integers(8, len(val_stream), 10_000)
    X = contexts(val_stream, k, 8)
    spread_content, spread_both = forward(content, X)[4].std(axis=0), forward(p, X)[4].std(axis=0)
    print("   How much each place's weight changes from context to context, over 10,000 places of unseen text")
    print("   (the spread; 3.1's is 0 everywhere):")
    print(f"     content only:      {row(spread_content)}")
    print(f"     content and place: {row(spread_both)}")
    born_ids = [BOUNDARY] + encode("She was born in", stoi)
    born = attention(content, born_ids)
    assert itos[window(born_ids)[4]] == "n"  # 4 back, counting the last 'n' as 1 back: the 'n' of "born"
    print("   The weights move with the text, but look at what moves them. After \"She was born in\", the content-only")
    print(f"   model puts {born[-1]:.0%} on the last 'n' and exactly as much, {born[4]:.0%}, on the 'n' of"
          " \"born\": same letter,")
    print("   same key, same weight. Without places, the only way it can find the character just before is by its")
    print("   letter, and it can't tell which 'n' is itself.")
    assert np.isclose(born[4], born[-1]) and born[-1] > 0.2
    if by_place is not None:
        print(f"   3.1 could only ever say \"4 back gets {weights(by_place['s'])[4]:.0%}\", whatever the letters.")
    A_content = forward(content, X)[4]
    repeat = (X[:, :-1] == X[:, -1:]).any(axis=1)  # the asking letter also sits earlier among the 8
    alone, shared = A_content[~repeat, -1].mean(), A_content[repeat, -1].mean()
    print(f"   Over the unseen places: where the asking letter appears only once among the 8, it gets {alone:.0%} of")
    print(f"   the weight on itself; in the {repeat.mean():.0%} of places where it also sits earlier, only"
          f" {shared:.0%}: the")
    print("   weight is shared with its look-alikes. That's order-blindness, in numbers.")
    assert shared < alone - 0.1
    far = forward(p, X)[4][:, :4].max()
    print(f"   With the place scores added, the 4 oldest places never get more than {far:.0%} in any of the 10,000")
    print("   contexts: the place scores hold them down, and the content moves only the near ones.")
    assert spread_content[-1] > 0.1 and spread_both[-1] > 0.05 and far < 0.05
    print(f"   ({time.perf_counter() - start:.0f} s so far)\n")

    # 5. Where it stands, and what it writes.
    rng = np.random.default_rng(0)
    seen, more = complete("The history of", stoi, lambda ids: next_probs(p, ids), rng, 100, 1.0)
    end = " ¶ (the model ended the article)" if len(more) < 100 else ""
    print("5. On the unseen articles (lower is better):")
    for name, value in [("2.4 bigram, one character back", BIGRAM_UNSEEN), ("3.1 weights by place", BY_PLACE_UNSEEN),
                        ("3.2 weights from content", content_loss), ("3.2 content and place", both_loss),
                        ("2.6 MLP, 8 joined", MLP_UNSEEN)]:
        print(f"   {name:<32} {value:.3f}")
    print(f"   Its sample, after \"The history of\" (seed 0): {show(decode(seen + more, itos))}{end}")
    print("   Why so little from content? Two things we expect, not yet shown, each tested by a later lesson:")
    print("   - the values still carry no position: an 'e' one back and an 'e' three back give the same value, so")
    print("     the blend can't say where its letters were (lesson 3.3 gives every place its own position);")
    print("   - there is one question per context: the character just before asks once, so it can look for one thing")
    print("     (lesson 3.4 gives the model several heads, each asking its own).")
    assert MLP_UNSEEN < both_loss
