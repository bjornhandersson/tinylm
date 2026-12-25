# Plumbing, not a lesson: fetch Simple English Wikipedia once and hand back its articles as strings.
from pathlib import Path
from urllib.request import urlretrieve

import pyarrow.parquet as pq

# Pinned to one revision of the dataset, so the numbers in later lessons stay comparable.
URL = (
    "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/"
    "b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.simple/train-00000-of-00001.parquet"
)
PATH = Path(__file__).parent.parent / "data" / "simplewiki.parquet"


def load_articles():
    if not PATH.exists():
        PATH.parent.mkdir(exist_ok=True)
        # Download under a temporary name, so a cut-off download never looks like a finished file.
        part = PATH.with_suffix(".part")
        print("Downloading Simple English Wikipedia (157 MB), once...")
        urlretrieve(URL, part)
        part.rename(PATH)
    return pq.read_table(PATH, columns=["text"]).column("text").to_pylist()
