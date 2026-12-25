# Lesson 2.6: an MLP over the last 8 characters beats the bigram.
#
# What to expect: the first model that's better because it learned more, not because the text was cleaned. On
# articles it never saw, it scores about 1.88 against the bigram's 2.526, and what it writes has bits of real words
# in it. The difference is context: it reads the last 8 characters instead of 1. Part 4 shows that's what buys it.
# The model is in tinylm/mlp.py; this file trains it, measures it and compares it. About 5 minutes on a Mac.
import time
from itertools import pairwise

import numpy as np

from lessons.ch2.validation import bigram
from tinylm.bigram import count_bigrams, encode_corpus
from tinylm.mlp import loss_on, next_probs, save, train
from tinylm.split import load_split
from tinylm.vocab import decode, load_vocab
from tools.complete import complete

STEPS = 50_000
CONTEXTS = [1, 2, 3, 5, 8]
BIGRAM_UNSEEN = 2.526  # lesson 2.4: the bigram counted on the training articles, measured on the unseen ones
BAR = BIGRAM_UNSEEN - 0.3  # what this lesson promises: 8 characters back beat the bigram by at least 0.3
PROMPTS = ["The history of", "The king", "How are you", "Sweden is"]


def show(text):
    return text.replace("\n", "↵")


if __name__ == "__main__":
    itos, stoi = load_vocab()
    V = len(itos)
    train_articles, val_articles = load_split()
    stream, val_stream = encode_corpus(train_articles, stoi), encode_corpus(val_articles, stoi)
    # While training: the loss on the same 200,000 random places of the validation text each time, which takes about
    # a fifth of a second. At the end: on all 21.5 million.
    sample = np.random.default_rng(1).integers(8, len(val_stream), 200_000)

    # 1. The model, and where each piece comes from: tinylm/mlp.py's header has the picture.
    print("1. The model: the last 8 characters → 8 embeddings of 10 numbers (lesson 2.5), joined into 80 → 200 tanh")
    print("   neurons (lesson 1.5's layer: lesson 1.6's XOR network, scaled up) → 75 scores → softmax and the loss")
    print("   (lesson 2.2), trained on random batches of 500 (lesson 2.3) and measured on the unseen validation")
    print("   articles (lesson 2.4). Knobs: 750 + 16,200 + 15,075 = 32,025.\n")

    # 2. Train it, and measure it on text it never saw.
    print(f"2. Training, {STEPS:,} steps of 500 examples, learning rate 0.3. Loss on unseen text (lower is better):")
    start, results = time.perf_counter(), {}
    for step, _, p in train(stream, V, STEPS):
        if step % 10_000 == 0:
            print(f"   step {step:>6,}: {loss_on(p, val_stream, sample):.3f}   ({time.perf_counter() - start:.0f} s)")
    whole = loss_on(p, val_stream)
    results[8] = whole
    save(p)
    print(f"   On the whole validation text, 21.5 million characters: {whole:.3f}, against the bigram's"
          f" {BIGRAM_UNSEEN}.")
    print("   Saved to data/mlp.npz: uv run tools/complete.py --model mlp\n")
    assert whole < BAR

    # 3. What it writes, next to the bigram, after the same beginnings with the same dice.
    P = bigram(count_bigrams(stream, V))  # lesson 2.4's bigram, counted on the same training articles
    models = {"bigram": lambda ids: P[ids[-1]], "MLP": lambda ids: next_probs(p, ids)}
    print("3. What each writes after the same beginning (seed 0, 100 characters; ¶: it ended the article):")
    for name, probs in models.items():
        rng = np.random.default_rng(0)  # one die per model, rolled on through the prompts in turn
        for prompt in PROMPTS:
            seen, more = complete(prompt, stoi, probs, rng, 100, 1.0)
            end = " ¶" if len(more) < 100 else ""
            print(f"   {name:>6}: {show(decode(seen, itos))}|{show(decode(more, itos))}{end}")
        print()

    # 4. What buys it: how many characters back. The same model, the same steps, only the context changes.
    print("4. The same model with more or fewer characters back, each trained the same way:")
    print(f"   {'characters back':>15} {'knobs':>7} {'unseen text':>12}")
    for context in CONTEXTS:
        if context not in results:
            for _, _, q in train(stream, V, STEPS, context=context):
                pass
            results[context] = loss_on(q, val_stream)
        knobs = V * 10 + (context * 10 + 1) * 200 + 201 * V
        print(f"   {context:>15} {knobs:>7,} {results[context]:>12.3f}")
    print(f"   One character back is the bigram again ({BIGRAM_UNSEEN}): the same information, so about the same loss,")
    print("   with three times the bigram's knobs. Each character more lowers it: more of the word so far, so a better")
    print("   guess. Each costs only 2,000 knobs more (10 × 200), and lesson 2.5's part 3 showed that knobs"
          " alone don't")
    print("   get past what the context allows. From 5 to 8 back gains little here: at 50,000 steps both are still")
    print("   learning, and a model this size, trained this long, gets only so much out of the extra characters.")
    losses = [results[c] for c in CONTEXTS]
    assert abs(losses[0] - BIGRAM_UNSEEN) < 0.05 and all(a > b for a, b in pairwise(losses))
