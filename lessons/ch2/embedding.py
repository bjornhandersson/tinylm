# Lesson 2.5: embeddings, a few learned numbers for each character.
#
# What to expect: this doesn't make the model better. It makes it a little worse, on purpose. The bigram of lesson
# 2.2 gives each character its own row of 75 scores, and no two rows have anything to do with each other: what it
# learned after 'a' tells it nothing about 'e'. Here each character gets only 2 numbers instead (its embedding),
# and the 75 scores are worked out from those 2. Squeezed into 2 numbers, characters that behave alike have to get
# alike numbers, so the model finds out by itself that vowels go together and digits go together: plot the 2
# numbers of the 75 characters (tools/watch_embedding.py) and you see it. The squeeze costs loss here (about 2.73
# against the bigram's 2.53 on unseen text). It pays off in lesson 2.6, where a model reads several characters at
# once: with embeddings, what it learns about 'a' in one place carries over to 'e'.
#
# The chain, for one character before:
#
#   'a' ──its row of C──> 2 numbers ──times U, plus b──> 75 scores ──softmax──> 75 probabilities ─> loss
#        (the embedding    (its "embedding")            (one per next character)
#         table: 75 rows
#         of 2 numbers)
#
# U holds 2 numbers for every next character too. A next character's score is how well its 2 numbers line up with
# the 2 numbers of the character before (multiply them pairwise and add: 2 products), plus its own b, which says
# how common it is overall. Knobs: C is 75 × 2, U is 2 × 75, b is 75: 375 knobs, against the bigram's 5,625.
from itertools import pairwise

import numpy as np

from lessons.ch0.loss import loss
from tinylm.bigram import count_bigrams, encode_corpus
from tinylm.neural_bigram import loss_and_grad, softmax
from tinylm.split import load_split
from tinylm.vocab import decode, load_vocab
from tools.complete import complete

D = 2  # numbers per character: 2, so they can be drawn on paper
LR, STEPS = 2, 5_000  # 2: falls steadily; 3 wobbles step to step from about step 2,000; 30 blows up
BIGRAM_UNSEEN = 2.526  # lesson 2.4: the bigram counted on the training articles, measured on the unseen ones
VOWELS, DIGITS = "aeiou", "0123456789"
CONSONANTS = "bcdfghjklmnpqrstvwxyz"


def init(V, d, seed=0):
    # Random numbers to start, as in lesson 2.2. U is divided by √d: each score is a sum of d products, and the
    # division keeps the first scores about as spread out as lesson 2.2's random table, whatever d is.
    rng = np.random.default_rng(seed)
    return rng.normal(0, 1, (V, d)), rng.normal(0, 1, (d, V)) / np.sqrt(d), np.zeros(V)


def table(C, U, b):
    # The scores for every character before, all at once: row i is C[i] @ U + b. The same 75 × 75 shape as lesson
    # 2.2's table of knobs W, only now worked out from 375 numbers instead of being 5,625 free ones.
    return C @ U + b


def loss_and_grads(C, U, b, N):
    # Lesson 2.2's loss and gradient over the whole text (grouped by its pair counts N), for the table W. Then one
    # more step of the chain rule (lesson 1.3), back from W to the knobs it was made from:
    #   W[i, j] = C[i, 0] U[0, j] + C[i, 1] U[1, j] + b[j]
    # so nudging C[i, k] moves every score in row i by U[k, j]: its gradient is the sum over j of g[i, j] U[k, j],
    # which for all of them at once is g @ U.T. The same for U (C.T @ g) and b (each b[j] is in every row: the sum
    # of column j of g).
    L, g = loss_and_grad(table(C, U, b), N)
    return L, g @ U.T, C.T @ g, g.sum(axis=0)


def train(N, d=D, lr=LR, steps=STEPS, seed=0):
    # Gradient descent, as in lesson 2.2: every step uses every pair of the training text (grouped, so it's quick).
    # Yields (step, loss on the training text, C, U, b).
    C, U, b = init(len(N), d, seed)
    for step in range(steps + 1):
        L, dC, dU, db = loss_and_grads(C, U, b, N)
        yield step, L, C, U, b
        if step < steps:
            C, U, b = C - lr * dC, U - lr * dU, b - lr * db


def clustered(C, itos, group):
    # How tight a group of characters sits, against the consonants: the average distance between two of the group,
    # divided by the average distance from one of the group to a consonant. Below 1: the group sits together, away
    # from the consonants. Distances on the drawing, so any turn or flip of the picture gives the same number.
    stoi = {c: i for i, c in enumerate(itos)}
    g, k = C[[stoi[c] for c in group]], C[[stoi[c] for c in CONSONANTS]]
    within = np.linalg.norm(g[:, None] - g[None], axis=2).sum() / (len(g) * (len(g) - 1))
    return within / np.linalg.norm(g[:, None] - k[None], axis=2).mean()


def nearest(C, i, k=3):
    # The k characters whose numbers are closest to character i's (not counting itself).
    d = np.linalg.norm(C - C[i], axis=1)
    return [j for j in np.argsort(d) if j != i][:k]


if __name__ == "__main__":
    itos, stoi = load_vocab()
    V = len(itos)
    train_articles, val_articles = load_split()
    N = count_bigrams(encode_corpus(train_articles, stoi), V)
    N_val = count_bigrams(encode_corpus(val_articles, stoi), V)

    # 1. Looking up a row is the one-hot multiply of lesson 2.2, without the zeros.
    C, U, b = init(V, D)
    one_hot = np.zeros(V)
    one_hot[stoi["a"]] = 1
    assert np.allclose(one_hot @ C, C[stoi["a"]])
    print("1. Character 'a' as a one-hot (75 numbers, one of them 1) times the table C: "
          f"{np.round(one_hot @ C, 3)}. Row 'a' of C: {np.round(C[stoi['a']], 3)}.")
    print("   The same 2 numbers: multiplying by 74 zeros and one 1 just picks a row, so a model looks it up instead.")
    # The chain by hand checked against nudging (lesson 1.1), on a few knobs of each kind.
    L, dC, dU, db = loss_and_grads(C, U, b, N)
    eps = 1e-5
    for name, P, G, idx in [("C", C, dC, (stoi["a"], 1)), ("U", U, dU, (0, stoi["e"])), ("b", b, db, (stoi[" "],))]:
        P[idx] += eps
        up = loss_and_grads(C, U, b, N)[0]
        P[idx] -= 2 * eps
        down = loss_and_grads(C, U, b, N)[0]
        P[idx] += eps
        assert abs((up - down) / (2 * eps) - G[idx]) < 1e-6, name
    print("   The gradients by the chain rule match nudging each knob (checked on one knob of C, of U and of b).\n")

    # 2. Train the 2 numbers per character, and look at them.
    for step, L, C, U, b in train(N):
        pass
    unseen = loss(softmax(table(C, U, b)), N_val)
    print(f"2. Trained for {STEPS:,} steps at learning rate {LR}: loss on the training text {L:.3f}, on the unseen")
    print(f"   validation text {unseen:.3f}. The bigram of lesson 2.4: {BIGRAM_UNSEEN} (lower is better). 375 knobs")
    print("   can't say everything 5,625 can, so it's worse: that's the price of the squeeze.")
    print("   Each character's three nearest neighbours, by its 2 numbers:")
    for ch in ["a", "5", "t", "."]:
        print(f"     {ch!r}: " + ", ".join(repr(itos[j]) for j in nearest(C, stoi[ch])))
    print("   ('t' has odd neighbours: 2 numbers can't place 75 characters well. Only the big groups come out clean.)")
    vowels, digits = clustered(C, itos, VOWELS), clustered(C, itos, DIGITS)
    print(f"   Vowels sit {1 / vowels:.1f} times closer to each other than to the consonants, digits {1 / digits:.1f}"
          " times. Nobody told it")
    print("   which characters are vowels. Alike characters are followed by alike characters, so their gradients")
    print("   push their 2 numbers the same way, step after step; and with only 2 numbers each, they have to share.")
    print("   The directions mean nothing (turn or flip the picture, and U turns with it: every prediction stays")
    print("   the same). What to read is the groups.")
    assert vowels < 0.6 and digits < 0.6
    rng = np.random.default_rng(0)
    seen, more = complete("The history of", stoi, lambda ids: softmax(table(C, U, b))[ids[-1]], rng, 100, 1.0)
    end = " ¶ (the model ended the article)" if len(more) < 100 else ""
    sample = decode(seen + more, itos).replace("\n", "↵")
    print(f"   Its sample, after \"The history of\" (seed 0): {sample}{end}\n")

    # 3. More numbers per character.
    print("3. More numbers per character (the bigram has 75, one per next character, and 5,625 knobs):")
    print(f"   {'numbers':>8} {'knobs':>7} {'unseen text':>12} {'vowels together':>16} {'digits together':>16}")
    losses = []
    for d in [1, 2, 5, 20, 75]:
        for _, _, C, U, b in train(N, d):  # only the last step's numbers are kept
            pass
        losses.append(loss(softmax(table(C, U, b)), N_val))
        v, g = clustered(C, itos, VOWELS), clustered(C, itos, DIGITS)
        print(f"   {d:>8} {2 * V * d + V:>7,} {losses[-1]:>12.3f} {f'{1 / v:.1f}×':>16} {f'{1 / g:.1f}×':>16}")
    print(f"   More numbers, less squeeze, lower loss, down to the bigram's {BIGRAM_UNSEEN} and no further: with one")
    print("   character before, that's all there is to know, however many knobs. The groups fade as the numbers")
    print("   grow: the squeeze is what forces sharing, and with room for everything, nothing has to share. Lesson")
    print("   2.6 keeps the squeeze and gets past the limit by looking further back.")
    assert all(a > b for a, b in pairwise(losses)) and abs(losses[-1] - BIGRAM_UNSEEN) < 0.005
