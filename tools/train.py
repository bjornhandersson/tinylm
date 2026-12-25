# Train a model on any text, keep it in a file, and talk to it with tools/complete.py --load.
#   uv run tools/train.py --text book.txt --save data/book.npz       a fresh model that knows only this book
#   uv run tools/complete.py --load data/book.npz "once upon"        talk to it
#   uv run tools/train.py --text more.txt --load data/book.npz --save data/book.npz      carry on
#   uv run tools/train.py                                            the clean Simple English Wikipedia
# It trains the best model built so far: today lesson 2.2's bigram, one symbol of memory, learned by gradient descent.
# Without --load every run starts over from random knobs.
# With --load on a different text, the model turns toward the new text and forgets much of the old one: every step
# lowers the loss on the text in front of it, and nothing holds on to the rest. To learn both, put both in one file.
import argparse
import shlex
from pathlib import Path

import numpy as np

from lessons.ch0.loss import loss as table_loss
from lessons.ch0.sample import babble
from tinylm.clean import load_clean_articles
from tinylm.model_file import load, save, text_vocab
from tinylm.neural_bigram import pair_counts, softmax, train
from tinylm.vocab import UNK, decode, make_stoi


def counted_loss(N):
    # The loss of the counted bigram on its own text: the lowest any bigram can get on it, so what training heads
    # for. A symbol that never occurs has an empty row; it's left at 0 instead of dividing by zero.
    rowsum = N.sum(axis=1, keepdims=True)
    P = np.divide(N, rowsum, out=np.zeros(N.shape), where=rowsum > 0)
    return table_loss(P, N)


def advice(losses, counted):
    # Two ways to end too high, with opposite cures. A loss that climbed back above its lowest point, or still goes up
    # and down at the end, means the steps are too big (lesson 1.4's overshooting). One that is still on its way down
    # only needs more of them.
    end = losses[-20:]
    bouncing = any(after > before + 1e-6 for before, after in zip(end, end[1:]))
    high = losses[-1] > counted + 0.05
    if losses[-1] > min(losses) + 0.02 or (high and bouncing):
        return "The loss went back up instead of settling: the steps are too big. Try a lower --lr."
    if high:
        return "Still well above the counted loss: try more --steps, or carry on with --save and --load."
    return None


def main():
    parser = argparse.ArgumentParser(description="Train a model on any text.")
    parser.add_argument("--text", help="a text file to learn from (default: the clean Simple English Wikipedia)")
    parser.add_argument("--load", help="carry on from this model file, instead of from random knobs")
    parser.add_argument("--save", help="write the trained model to this file")
    # Lesson 2.2 used 50, which suits Wikipedia. A small, regular text (a log, say) has a few symbols that make up
    # much of it, so their rows get bigger gradients, and 50 overshoots.
    parser.add_argument("--lr", type=float, default=10, help="learning rate (default 10)")
    parser.add_argument("--steps", type=int, default=10_000, help="number of steps (default 10000)")
    parser.add_argument("--seed", type=int, default=0, help="the random start, and the sample's dice (default 0)")
    args = parser.parse_args()
    if args.steps < 1 or not 0 < args.lr < float("inf") or args.seed < 0:
        parser.error("--steps must be at least 1, --lr above 0, --seed 0 or more")

    # A file is one article. Bytes that aren't UTF-8 text become '�', a character like any other.
    try:
        itos, W = None, None
        if args.load is not None:
            _, itos, knobs = load(args.load)
            W = knobs["W"]
        articles = None
        if args.text is not None:
            articles = [Path(args.text).read_text(encoding="utf-8-sig", errors="replace")]
        if args.save is not None:
            # Find out now, not after the training, that the file can't be written. Opening it to append ("ab")
            # leaves a model that is already there as it is.
            Path(args.save).parent.mkdir(parents=True, exist_ok=True)
            open(args.save, "ab").close()
    except (OSError, ValueError) as e:
        parser.error(str(e))
    if articles is None:
        print("Reading Wikipedia...")
        articles = load_clean_articles()
    if not any(articles):
        parser.error("that text is empty")

    # A fresh model gets its vocabulary from the text. A loaded one keeps its own, because each of its knobs belongs
    # to a symbol: characters it has never met become □.
    if itos is None:
        itos = text_vocab(articles)
    V = len(itos)
    N = pair_counts(articles, make_stoi(itos), V)
    characters = N[:, UNK:].sum()  # everything that comes next except ¶
    print(f"{characters:,} characters, all lowercase; {V} symbols, so {V * V:,} knobs; "
          f"{N[:, UNK].sum() / characters:.2%} of the characters are □ (not in the vocabulary)")

    if args.load is not None:
        print("Carrying on from a saved model: if this is a different text, it will forget much of the old one.")

    counted = counted_loss(N)
    print(f"The loss should fall toward {counted:.4f}, what counting the pairs gives:")
    # Print about 12 steps: close together at first, where the loss falls fastest, then further and further apart.
    shown = {0, *np.geomspace(1, args.steps, 12).round().astype(int).tolist()}
    losses = []
    for step, loss, W in train(N, args.lr, args.steps, W=W, seed=args.seed):
        losses.append(loss)
        if step in shown:
            print(f"  step {step:>7,}   loss {loss:.4f}")
    hint = advice(losses, counted)
    if hint:
        print(hint)

    if args.save is not None:
        save(args.save, "bigram", itos, W=W)
        print(f"Saved to {args.save}. Talk to it:")
        print(f'  uv run tools/complete.py --load {shlex.quote(args.save)} "a beginning"')
    print("\nWhat it writes now:")
    print(decode(babble(softmax(W), np.random.default_rng(args.seed), max_len=300), itos))


if __name__ == "__main__":
    main()
