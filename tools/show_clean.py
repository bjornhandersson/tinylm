# Look at one article the way the cleaning sees it (lesson 2.1): what each rule took out, marked in the article.
#   uv run tools/show_clean.py "Ajax"              an article by its title
#   uv run tools/show_clean.py --random            a random article that the cleaning changes; again for another
#   uv run tools/show_clean.py "Ajax" --clean      only the cleaned text, as the model will read it
# Taken-out text is shown red and struck through on a terminal, or between [- and -] when written to a file.
import argparse
import random
import sys
from difflib import SequenceMatcher

import pyarrow.parquet as pq

from tinylm.clean import RULES, clean
from tinylm.data import PATH, load_articles


def marked(before, after, cut):
    # 'before' with every stretch that is missing from 'after' wrapped in the cut marks.
    # SequenceMatcher lines the two texts up and says which pieces were kept ("equal") and which were not. Lining
    # up two texts character by character gets slow on long articles (minutes for the longest), so it lines up
    # whole lines first, and goes character by character only inside the few lines a rule changed.
    def diff(a, b, join):
        out = []
        for op, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if op == "equal":
                out.append(join.join(a[i1:i2]))
            elif join and op == "replace" and len(a[i1:i2]) + len(b[j1:j2]) < 50:
                out.append(diff(join.join(a[i1:i2]), join.join(b[j1:j2]), ""))  # inside changed lines
            else:
                if i2 > i1:
                    out.append(cut[0] + join.join(a[i1:i2]) + cut[1])
                if j2 > j1:
                    out.append(join.join(b[j1:j2]))  # rules mostly remove, but show anything put in place, too
        return join.join(out)

    return diff(before.split("\n"), after.split("\n"), "\n")

def main():
    parser = argparse.ArgumentParser(description="Show what the cleaning rules take out of one article.")
    parser.add_argument("title", nargs="?", help="the article's title, as on Simple English Wikipedia")
    parser.add_argument("--random", action="store_true", help="pick a random article that the cleaning changes")
    parser.add_argument("--clean", action="store_true", help="print only the cleaned text")
    args = parser.parse_args()
    if not args.title and not args.random:
        parser.error("give a title, or --random")

    articles = load_articles()
    titles = pq.read_table(PATH, columns=["title"]).column("title").to_pylist()
    if args.random:
        while True:
            i = random.randrange(len(articles))
            if clean(articles[i]) != articles[i] and len(articles[i]) < 6000:
                break
    else:
        matches = [i for i, t in enumerate(titles) if t.lower() == args.title.lower()]
        if not matches:
            sys.exit(f"No article titled {args.title!r}.")
        i = matches[0]

    text = articles[i]
    print(f"== {titles[i]} ({len(text):,} characters)")
    if args.clean:
        print(clean(text))
        return
    # How much each rule took, then the whole article once, with everything taken out marked.
    after = text
    for name, rule in RULES:
        before, after = after, rule(after)
        if after != before:
            print(f"  {name:<17} {len(before) - len(after):>7,} characters out")
    print(f"  {'clean':<17} {len(after):>7,} characters left\n")
    cut = ("\033[9;31m", "\033[0m") if sys.stdout.isatty() else ("[-", "-]")
    print(marked(text, after, cut))

if __name__ == "__main__":
    main()
