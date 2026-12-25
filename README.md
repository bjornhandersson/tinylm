# tinylm

A tiny language model from scratch, as a learning project.

The goal is to understand how a foundation model works end to end, by building one bottom-up and training it on
Wikipedia on a MacBook Pro. Understanding is the deliverable: a model that runs but isn't understood is a
failure. No library comes in before its toy version has been built by hand.

## The ladder

Each chapter is an issue under epic #1, and its lessons are the chapter's sub-issues: one language-model concept
per lesson, each ending with something that runs.

0. Counting: a character bigram of Simple English Wikipedia, sampling, loss (#2)
1. Gradients: autograd by hand, a tiny net learns XOR (#3)
2. A character MLP beats the bigram (#4)
3. The transformer: a tiny character GPT (#5)
4. Tokens: a BPE tokenizer, built by hand (#6)
5. Real training: a GPT of 10-50M parameters, overnight on the Mac GPU (#7)
6. Data: all of English Wikipedia, cleaned and deduplicated into token shards (#8)
7. Evals (#9)
8. Chat: a fine-tune (#10)
9. Optional bonus: our own inference, on a microcontroller or in C on the Mac (#11)

## Running

Needs [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run complete.py    # type a beginning, and the model continues it
uv run grad.py        # type an expression, and get every slope by backprop and by nudging
```
