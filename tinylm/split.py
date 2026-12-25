# Lesson 2.4: split the articles into training text and validation text.
#
# A model's loss on the text it learned from flatters it: it can have learned that very text, the way a student who
# saw the exam questions scores well without understanding anything. The honest test is text it has never seen.
# So before any learning, set some articles aside (the validation text, "val"), learn only from the rest (the
# training text, "train"), and measure on the set-aside ones.
import numpy as np

from tinylm.clean import load_clean_articles


def split(articles, val_fraction=0.1, seed=0):
    # Shuffle whole articles, then take the first tenth as validation and the rest as training.
    #
    # Whole articles, not a cut through the middle of one: an article repeats its own names and topics ("Ajax",
    # "goals", "1998"), so half an article in each part would let the model meet the second half's words in the
    # first half, and the "unseen" text would not be quite unseen.
    # Shuffled, because the dataset comes in a fixed order (by article number; the first ones are mostly titles in
    # A-C), and the last tenth need not be like the rest.
    # A fixed seed: the same shuffle every time, so every later lesson measures on exactly the same unseen text,
    # and their numbers can be compared.
    order = np.random.default_rng(seed).permutation(len(articles))
    n_val = round(len(articles) * val_fraction)
    return [articles[i] for i in order[n_val:]], [articles[i] for i in order[:n_val]]


def load_split():
    # What later lessons call: (train, val), the clean articles split the same way every time.
    return split(load_clean_articles())


if __name__ == "__main__":
    articles = [f"article {i}" for i in range(1_000)]
    train, val = split(articles)
    assert len(train) == 900 and len(val) == 100  # the sizes add up
    assert not set(train) & set(val)  # no article is in both parts
    assert (train, val) == split(articles)  # the same seed gives the same split
    assert (train, val) != split(articles, seed=1)  # and another seed another one
    print("Every article is in exactly one part, and the same seed always gives the same split.")
