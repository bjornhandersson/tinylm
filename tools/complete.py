# Type a beginning, and a model continues it by sampling, one symbol at a time.
#   uv run tools/complete.py                      interactive: type a line, get a continuation; Ctrl-D quits
#   uv run tools/complete.py "the cat"            one continuation, then exit
#   --seed 0 makes it repeatable; --temperature 0.5 makes it tamer, 2 wilder; --length caps the continuation.
import argparse
import sys

import numpy as np

from tinylm.bigram import count_bigrams, encode_corpus, load_counts
from tinylm import mlp as mlp_model
from tinylm.clean import load_clean_articles
from tinylm.neural_bigram import pair_counts, softmax, train
from lessons.ch0.sample import probabilities, sample_next
from tinylm.vocab import BOUNDARY, decode, encode, load_vocab


def bigram():
    # Chapter 0's bigram: one symbol of memory.
    itos, stoi, N = load_counts()
    P = probabilities(N)

    def next_probs(ids):
        # The probabilities of the next symbol, given all the symbols so far. The bigram only looks at the last.
        return P[ids[-1]]

    return itos, stoi, next_probs


def bigram_clean():
    # Lesson 2.1's bigram: the same counting, on the text with the tables and other markup taken out. Same 75
    # symbols, so '|' is still in the vocabulary; the model has just almost never seen it.
    itos, stoi = load_vocab()
    P = probabilities(count_bigrams(encode_corpus(load_clean_articles(), stoi), len(itos)))
    return itos, stoi, lambda ids: P[ids[-1]]


def bigram_nn():
    # Lesson 2.2's bigram: close to bigram-clean's table, but found by gradient descent from random knobs instead of
    # by counting. 10,000 steps at learning rate 50 take about half a second, after the counting of the pairs.
    itos, stoi = load_vocab()
    N = pair_counts(load_clean_articles(), stoi, len(itos))
    for _, _, W in train(N, lr=50, steps=10_000):
        pass  # keep only the last knobs: the trained ones
    P = softmax(W)
    return itos, stoi, lambda ids: P[ids[-1]]


def uniform():
    # Knows nothing: every symbol equally likely, whatever came before (lesson 0.4's 4.317). No counts needed.
    itos, stoi = load_vocab()
    return itos, stoi, lambda ids: np.full(len(itos), 1 / len(itos))


def frequencies():
    # Knows only how common each symbol is, whatever came before (lesson 0.4's 3.223).
    itos, stoi, N = load_counts()
    return itos, stoi, lambda ids: N.sum(axis=0) / N.sum()


def mlp(path=mlp_model.SAVED, lesson="lessons/ch2/mlp.py"):
    # An MLP that reads the last 8 symbols, from the file its lesson saved: lesson 2.6's data/mlp.npz unless told.
    if not path.exists():
        sys.exit(f"No trained model in {path.name} yet: run  uv run {lesson}  first (about 4-5 minutes).")
    itos, stoi = load_vocab()
    p = mlp_model.load(path)
    return itos, stoi, lambda ids: mlp_model.next_probs(p, ids)


def mlp_big():
    # Lesson 2.7's MLP: the same, with 500 hidden neurons and the learning rate lowered at the end.
    return mlp(mlp_model.SAVED_BIG, "lessons/ch2/overfit.py")


def gpt():
    # Lesson 3.6's GPT: 4 blocks, reading the last 64 symbols. Imported here, not at the top: lesson 3.6's file
    # imports this one (for complete()), and only this choice needs PyTorch.
    from lessons.ch3 import gpt as gpt_model

    if not gpt_model.SAVED.exists():
        sys.exit("No trained model in gpt.npz yet: run  uv run lessons/ch3/gpt.py  first (about 10 minutes).")
    itos, stoi = load_vocab()
    t = gpt_model.as_tensors(mlp_model.load(gpt_model.SAVED), "cpu")
    return itos, stoi, lambda ids: gpt_model.next_probs(t, ids)


# Each model: () -> (itos, stoi, next_probs). Later chapters add theirs here.
MODELS = {"uniform": uniform, "frequencies": frequencies, "bigram": bigram, "bigram-clean": bigram_clean,
          "bigram-nn": bigram_nn, "mlp": mlp, "mlp-big": mlp_big, "gpt": gpt}


def with_temperature(p, temperature):
    # The N ** k knob from lesson 0.3, with k = 1 / temperature, for any model's probabilities: below 1
    # sharpens them (likely gets likelier), above 1 flattens them. Dividing by the largest first keeps every
    # value at most 1, so raising it to a big power can only shrink it, never overflow.
    p = (p / p.max()) ** (1 / temperature)
    return p / p.sum()


def complete(prompt, stoi, next_probs, rng, length, temperature):
    # The prompt goes through encode like any text, after the article boundary the model starts from.
    # Returns the prompt's symbols and the continuation's, which stops early if the model ends the article.
    ids = [BOUNDARY] + encode(prompt, stoi)
    start = len(ids)
    while len(ids) - start < length:
        i = sample_next(with_temperature(next_probs(ids), temperature), rng)
        if i == BOUNDARY:
            break
        ids.append(i)
    return ids[1:start], ids[start:]


def main():
    parser = argparse.ArgumentParser(description="Type a beginning; the model continues it.")
    parser.add_argument("prompt", nargs="?", help="continue this once and exit (default: interactive)")
    parser.add_argument("--model", choices=MODELS, default="bigram")
    parser.add_argument("--seed", type=int, help="same seed, same continuations (default: different each run)")
    parser.add_argument("--temperature", type=float, default=1.0, help="above 0; 1 is the model as it is")
    parser.add_argument("--length", type=int, default=200, help="at most this many characters (default 200)")
    args = parser.parse_args()
    if not 0 < args.temperature < float("inf"):
        parser.error("--temperature must be a number above 0")
    if args.length < 1:
        parser.error("--length must be at least 1")

    print("Loading the model (about 10 s)...")
    itos, stoi, next_probs = MODELS[args.model]()
    rng = np.random.default_rng(args.seed)

    def show(prompt):
        # The prompt as the model saw it (lowercase, □ for unknown characters), then its continuation, in bold
        # when printing to a terminal.
        seen, continuation = complete(prompt, stoi, next_probs, rng, args.length, args.temperature)
        bold, plain = ("\033[1m", "\033[0m") if sys.stdout.isatty() else ("", "")
        print(decode(seen, itos) + bold + decode(continuation, itos) + plain)
        if len(continuation) < args.length:
            print("¶ (the model ended the article)")

    if args.prompt is not None:
        show(args.prompt)
        return
    print("Type a beginning and press Enter. Ctrl-D to quit.")
    while True:
        try:
            prompt = input("> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return
        show(prompt)


if __name__ == "__main__":
    main()
