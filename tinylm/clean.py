# Lesson 2.1: look at your data, then clean it.
#
# A model learns whatever is in its text, junk included, and then writes it back out. Lesson 0.1 found '|' as
# the 16th most common character of Simple English Wikipedia, ahead of 'k' and 'v'. It is not language: it is
# the markup of wiki tables, which the download left in the text. The bigram's babble is full of '|||' for that
# reason. Looking at the data turns up more of the same kind: reference lists and categories at the end of
# articles, and small leftovers of wiki markup and HTML. None of it is prose, and anything the model learns
# from it is something we will have to watch it write.
#
# So: a list of rules, written by hand, each taking out one kind of junk. Each rule is a function that takes an
# article (a string) and gives back the article without that junk. clean() applies them all, in order.
# The rules run in the order of RULES, and the order matters. Tables and the end of the article go first: they
# are the big ones, and take much of the smaller junk with them. Images go before links, because a picture is
# written inside a link ([[File:Cat.jpg|thumb|A cat]]). Tidying the spacing goes last, after everything else has
# left its gaps.
import re

from tinylm.data import load_articles


# Rule 1: table lines.
# A wiki table is written one row or one cell per line:
#
#   {|                                  <- a table starts
#   ! Year !! Club !! Goals             <- a header row: '!' starts it, '!!' separates the cells
#   |-                                  <- a new row
#   | 1998 || Ajax || 12                <- a row of cells: '|' starts it, '||' separates the cells
#   |}                                  <- the table ends
#
# Every one of those lines is markup from its first character, so the rule drops whole lines: a line that
# starts with '|' or '!', or that has '||' anywhere (rows like '!Total||4||0' or '0||0||0', which the download
# also left). '{|' starts with neither, so it gets its own check. lstrip() ignores spaces before the markup.
# A single '|' inside a sentence (a leftover link, rule 7) does not make a line a table line.
def is_table_line(line):
    s = line.lstrip()
    return s.startswith(("|", "!", "{|")) or "||" in s


def drop_tables(article):
    # An article is lines joined by '\n'. Keep the lines that are not table lines, joined back the same way.
    return "\n".join(line for line in article.split("\n") if not is_table_line(line))


# Rule 2: the end of the article.
# Almost every article ends the same way: a heading like "References" or "Other websites", then a list of
# sources and links, then the article's categories, one per line ("1941 births", "Living people", "Detroit
# Tigers players"). Categories are labels for Wikipedia's index, not sentences. So everything from the first of
# these headings to the end goes. The headings are whole lines; case and spaces around them don't matter.
# "Notes", "Sources" and "See also" are left out on purpose: they also head real sections in the middle of an
# article ("Sources" of caffeine in food, notes under a table), and cutting there would throw away everything
# after it. The price: about 750 articles that end with "Sources" keep their source list and categories (about
# 100,000 characters). Cutting at "Sources" would instead lose real sections, like caffeine's, so it stays.
END_HEADINGS = {
    "references", "reference", "other websites", "other website", "websites", "related pages", "related page",
    "further reading", "external links", "footnotes", "bibliography", "citations",
    "notes and references", "references and notes", "sources and references",
}


def drop_end(article):
    lines = article.split("\n")
    for i, line in enumerate(lines):
        if line.strip().lower() in END_HEADINGS:
            return "\n".join(lines[:i])
    return article  # no such heading: nothing to cut (about a quarter of the articles)


# Rule 3: templates, {{ ... }}.
# Wikipedia's "fill in this box" markup: {{Infobox person ...}}, {{cite web |url=... |title=...}}. Templates can
# sit inside templates ({{a {{b}} c}}), so one pattern can't match them. Instead: remove the innermost ones, the
# {{ ... }} with no braces inside, and repeat until none are left. Each pass peels one layer, like an onion.
# Then any '{{' or '}}' left without a partner goes too.
INNER_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")


def drop_templates(article):
    while True:
        peeled = INNER_TEMPLATE.sub("", article)
        if peeled == article:
            break
        article = peeled
    return article.replace("{{", "").replace("}}", "")


# Rule 4: references inside the text, <ref>source</ref>. The source is not part of the sentence, so the tag
# goes with everything inside it. re.DOTALL lets '.' match a new line too, because some references span lines;
# '.*?' takes the shortest stretch, so two references in one paragraph don't swallow the text between them.
REF = re.compile(r"<ref[^>]*>.*?</ref>|<ref[^>]*/>", re.DOTALL)


def drop_refs(article):
    return REF.sub("", article)


# Rule 5: other HTML tags, like <li>, <br>, </span>, <blockquote>. Only the tag goes; the text between an
# opening and a closing tag is real text ("<li>Red</li>" becomes "Red"). A tag is '<', maybe '/', a letter right
# away, then up to 200 characters that aren't '<', '>' or a new line, then '>'. The letter right after '<' is what
# keeps maths like "a < b and c > d" safe: there a space follows '<'.
TAG = re.compile(r"</?[A-Za-z][^<>\n]{0,200}>")


def drop_tags(article):
    return TAG.sub("", article)


# Rule 6: images. A picture in wiki markup is "[[File:Cat.jpg|thumb|left|200px|A cat on a mat]]": the file name,
# how to show it, and a caption. Sometimes the article's first sentence follows on the same line, right after the
# ']]', so first the picture goes from '[[File:' to the first ']]', and whatever follows stays. Then any line still
# showing a picture's signs (a 'File:' or 'thumb|' left without its brackets) goes whole. "thumb|" (with the bar)
# is the sign, so a sentence about someone's thumb stays.
IMAGE_LINK = re.compile(r"\[\[(?:File|Image):[^\n]*?\]\]", re.IGNORECASE)
IMAGE = re.compile(r"\b(?:File|Image):|\bthumb(?:nail)?\s*\|", re.IGNORECASE)


def drop_images(article):
    article = IMAGE_LINK.sub("", article)
    return "\n".join(line for line in article.split("\n") if not IMAGE.search(line))


# Rule 7: links. [[Kenton, Ohio|Kenton]] is a link to the page "Kenton, Ohio" that shows the word "Kenton".
# Keep what the reader saw: the part after the last '|', or the whole name when there is no '|'.
LINK = re.compile(r"\[\[([^\[\]]*)\]\]")


def drop_links(article):
    return LINK.sub(lambda m: m.group(1).split("|")[-1], article)


# Rule 8: web addresses. "http://www.nndb.com/people/144/000087880/" is not language: one address teaches the
# model to write random letters after "www.". From http:// or www. up to the next space or closing bracket goes,
# except a full stop, comma, ';' or ':' at the very end, which belongs to the sentence ("see www.eol.org.").
URL = re.compile(r"(?:https?://|www\.)[^\s)\]]*[^\s)\].,;:]")


def drop_urls(article):
    return URL.sub("", article)


# Rule 9: bold and italic. Wiki markup writes ''italic'' and '''bold''' with runs of apostrophes. Two or more
# apostrophes in a row go; a single one is real ("don't", "Hawaii's") and stays.
QUOTES = re.compile(r"''+")


def drop_quotes(article):
    return QUOTES.sub("", article)


# Rule 10: spacing. Cutting leaves gaps: an article that ended with "References" and its categories now ends
# with the blank lines that stood before them, and a cut table leaves blank lines where it was. Left in, those
# would teach the model that an article ends after a blank line, a pattern the raw text didn't have. So
# blank lines at the start and end of the article go, and three or more new lines in a row become two (one
# blank line, the way paragraphs are separated everywhere else).
GAP = re.compile(r"\n{3,}")


def tidy_spacing(article):
    return GAP.sub("\n\n", article.strip())


# The rules in the order clean() applies them: (name, function).
RULES = [
    ("table lines", drop_tables),
    ("end of article", drop_end),
    ("templates {{ }}", drop_templates),
    ("<ref> sources", drop_refs),
    ("HTML tags", drop_tags),
    ("images", drop_images),
    ("[[links]]", drop_links),
    ("web addresses", drop_urls),
    ("'' and '''", drop_quotes),
    ("spacing", tidy_spacing),
]


def clean(article, rules=RULES):
    for _, rule in rules:
        article = rule(article)
    return article


def load_clean_articles():
    # What later lessons call: every article with all the rules applied, in about 5 seconds. An article with
    # nothing left (30 of them: lists like "UK railway stations – A", which were one big table and a "Related
    # pages" list) is left out, or it would only teach the model that an article can end as soon as it starts.
    return [c for c in (clean(a) for a in load_articles()) if c.strip()]


if __name__ == "__main__":
    # Each rule, on examples picked by hand from the real data: what it takes out, and what it must leave alone.
    for line in ["{|", '{| class="wikitable"', "! Year !! Club !! Goals", '! scope="row" |', "|-",
                 "|-bgcolor=#fefefe", "| 1998 || Ajax || 12", "|}", "  | indented cell", "!Total||4||0", "0||0||0"]:
        assert is_table_line(line), line
    for line in ["The cat sat on the mat.", "<li>[[Englewood, Ohio|Englewood]]", ""]:
        assert not is_table_line(line), line
    assert drop_end("Text.\n\nReferences \n\nOther websites\n1941 births\nLiving people") == "Text.\n"
    assert drop_end("Results\nNotes\nMore results.") == "Results\nNotes\nMore results."  # "Notes" is not an end
    assert drop_templates("A{{cite web |title={{lang|fr|Le}} x}}B {{Infobox\n}}C") == "AB C"
    assert drop_refs('Born 1922.<ref name=a>Smith, 2001.</ref> Died.<ref name="a"/>') == "Born 1922. Died."
    assert drop_tags("<li>Red</li> and <br />blue") == "Red and blue"
    assert drop_tags("if a < b and c > d") == "if a < b and c > d"
    assert drop_images("Text.\nFile:Cat.jpg|thumb|left|A cat]]\nIt has an opposable thumb.") == \
        "Text.\nIt has an opposable thumb."
    assert drop_images("[[File:Lovers.jpg|thumb|300px|The Lovers]]The Lovers is a painting.") == \
        "The Lovers is a painting."
    assert drop_links("In [[Kenton, Ohio|Kenton]] and [[Ohio]].") == "In Kenton and Ohio."
    assert drop_urls("See http://www.nndb.com/people/144/ or www.eol.org for more.") == "See  or  for more."
    assert drop_urls("A site (www.diboo.com.br), and www.eol.org.") == "A site (), and ."
    assert drop_quotes("'''Ojai''' is ''small''. Hawaii's.") == "Ojai is small. Hawaii's."
    assert tidy_spacing("\nText.\n\n\n\nMore.\n\n") == "Text.\n\nMore."
    # An article with none of the junk comes back exactly as it was.
    # It has the things the rules must not mistake for markup: apostrophes, a thumb that is a finger, a single
    # [bracket], a '<' in maths, and a "Notes" that is a word in a sentence.
    prose = ("April is the fourth month.\n\nIt isn't long [about 30 days]. Count it on your thumb: 30 < 31.\n"
             "Notes from April are kept.")
    assert clean(prose) == prose
    print("Every rule, on hand-picked examples: the junk goes, the prose stays.")
