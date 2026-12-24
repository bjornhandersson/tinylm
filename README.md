# tinylm

A tiny language model from scratch, as a learning project.

The goal is to understand how a foundation model works end to end, by building one bottom-up and training it on
Wikipedia on a MacBook Pro. Understanding is the deliverable: a model that runs but isn't understood is a
failure. No library comes in before its toy version has been built by hand.

## The ladder

Each rung ends with something that runs (epic #1).

0. A character bigram of Simple English Wikipedia: count, sample, measure the loss (#2)
1. Autograd by hand; a tiny net learns XOR (#3)
2. A character MLP: train/validation split, overfitting (#4)
3. A tiny character GPT (#5)
4. A BPE tokenizer, built by hand (#6)
5. A GPT of 10-50M parameters, trained overnight on the Mac GPU (#7)
6. All of English Wikipedia, cleaned and deduplicated into token shards (#8)
7. Evals (#9)
8. A chat fine-tune (#10)
9. Optional bonus: the model on a microcontroller (#11)

## Running

Needs [uv](https://docs.astral.sh/uv/).

```sh
uv sync
```
