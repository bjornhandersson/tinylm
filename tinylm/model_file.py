# Plumbing, not a lesson: a trained model as one file, so it can be kept, trained further, and talked to.
#
# Knobs alone are not a model. Row 17 of the bigram's table means "after symbol 17", and only the vocabulary says
# which character that is. So the two are always saved together.
#
# The file is NumPy's .npz: named arrays in one file. Its fields:
#   kind    text            which model the knobs belong to: "bigram"
#   vocab   V × uint32      the vocabulary in order, each symbol as its character code (first '¶', then '□')
#   and the knobs, by name; which names depends on the kind:
#   W       V × V float64   bigram: the scores of lesson 2.2, row = previous symbol, column = next symbol
import tempfile
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from tinylm.neural_bigram import pair_counts, train
from tinylm.vocab import SPECIALS, build_vocab, lowercase_counts, make_stoi

KINDS = ("bigram",)  # later chapters add theirs
MAX_SYMBOLS = 256


def text_vocab(articles):
    # A vocabulary for any text, the way lesson 0.1 made Wikipedia's: lowercase, the most common characters until
    # they cover 99.9%, the rest become □. At most 256 symbols, ¶ and □ included: the bigram has a knob for every
    # pair, so a Chinese book's 3,000 characters would mean 9 million knobs, most of them for pairs that never occur.
    # (256 is also what fits in one byte per symbol.) build_vocab puts the most common first, so the cut drops the
    # rarest.
    return build_vocab(lowercase_counts(articles))[:MAX_SYMBOLS]


def save(path, kind, itos, **knobs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Character codes, not strings: NumPy drops a zero character at the end of a string, and a log file can hold one.
    vocab = np.array([ord(ch) for ch in itos], dtype=np.uint32)
    # An open file, not the path: given a path, NumPy adds ".npz" to the name if it isn't there.
    with open(path, "wb") as f:
        np.savez(f, kind=kind, vocab=vocab, **knobs)


def load(path):
    # Returns (kind, itos, knobs), with knobs a dict of arrays by name. np.load refuses pickled data unless asked,
    # so opening a model file from someone else never runs code.
    arrays = {}
    try:
        file = np.load(path)
        # A plain .npy file (watch_bigram.py --save-knobs) loads fine, but as one array: knobs without a vocabulary.
        if isinstance(file, np.lib.npyio.NpzFile):
            with file:
                arrays = {name: file[name] for name in file.files}
    except (ValueError, EOFError, BadZipFile):
        pass  # some other kind of file, or a damaged one
    if not {"kind", "vocab"} <= arrays.keys():
        raise ValueError(f"{path} is not a model file (tools/train.py --save makes them)")
    kind = str(arrays.pop("kind"))
    if kind not in KINDS:
        raise ValueError(f"{path} holds a {kind!r} model; this version knows {', '.join(KINDS)}")
    return kind, [chr(code) for code in arrays.pop("vocab")], arrays


if __name__ == "__main__":
    # A small text with a zero character in it, the one NumPy's strings would lose.
    text = "the cat sat on the mat\0\n" * 20
    itos = text_vocab([text])
    N = pair_counts([text], make_stoi(itos), len(itos))

    def last(steps, W=None):
        for _, _, W in train(N, 10, steps, W=W):
            pass
        return W

    with tempfile.TemporaryDirectory() as folder:
        # A folder that doesn't exist yet, and a name without .npz: the file lands exactly where it was asked to.
        path = Path(folder) / "new" / "model"
        save(path, "bigram", itos, W=last(100))
        kind, itos_back, knobs = load(path)
        assert kind == "bigram" and itos_back == itos and "\0" in itos_back
        # 100 steps, saved, loaded and 100 more: exactly the knobs of 200 steps in one go. Nothing is lost.
        assert (last(100, knobs["W"]) == last(200)).all()

        # What isn't a model says so.
        other = Path(folder) / "other"
        other.write_text("just text")
        array = Path(folder) / "knobs.npy"
        np.save(array, knobs["W"])
        unknown = Path(folder) / "unknown"
        save(unknown, "gpt-9", itos)
        damaged = Path(folder) / "damaged"
        content = bytearray(path.read_bytes())
        content[len(content) // 2] ^= 1  # one bit, in the middle of the knobs
        damaged.write_bytes(content)
        for bad, why in ((other, "not a model file"), (damaged, "not a model file"),
                         (array, "not a model file"), (unknown, "gpt-9")):
            try:
                load(bad)
            except ValueError as e:
                assert why in str(e), e
            else:
                raise AssertionError(f"{bad} loaded")

    # 1,000 different characters, all equally common, end up as 256 symbols.
    big = text_vocab(["".join(chr(0x4E00 + i) for i in range(1000))])
    assert len(big) == MAX_SYMBOLS and big[: len(SPECIALS)] == SPECIALS
    print("Saved, loaded and trained on: the same knobs as in one go. Files that aren't models are refused.")
