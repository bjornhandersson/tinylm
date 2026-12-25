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

## Scoreboard

Every model so far, scored on the same thing: its loss, the average surprise per symbol on Simple English Wikipedia
(lower is better; lesson 0.4). Each chapter's last lesson adds its model here (chapter 1 has none: its XOR network
is not a language model). Chapter 0's losses are measured on the very text the counts came from, which flatters the
counted ones; from chapter 2 on, models are also measured on text they have never seen.

| Model | Chapter | Parameters | Loss (nats/symbol) | Measured on | After "The history of" |
|---|---|---|---|---|---|
| knows nothing (`uniform`) | 0 | 0 | 4.317 | the counted text | `the history of—ge□ö}zé4]!` ¶ |
| frequencies only (`frequencies`) | 0 | 75 | 3.223 | the counted text | `the history ofla  ↵,scrv↵ p ceprat  hlst:4hlht coioyvirisitwes f\|eb i n\|e te sahe0i s1n9ons'knmor\|tcdv c18 p42 3wf` |
| bigram (`bigram`) | 0 | 5,625 | 2.566 | the counted text | `the history ofon eccous.↵ w g winie \|\|\| –78620 finthsereranges wong otthe s as \| -ialy (bis:4, hed gly gub wwhe94)` |

Samples: `uv run complete.py --model <uniform|frequencies|bigram> --seed 0 --length 100 "The history of"`. ↵ is a new
line, □ is a character outside the vocabulary, and ¶ means the model ended the article. Parameters are the numbers the
model learned: one per symbol for frequencies, one per pair (75 × 75) for the bigram.

![The scoreboard: every model's loss](img/scoreboard.png)

To add a model: one line in `ROWS` in `scoreboard.py`, `uv run scoreboard.py`, and one row in the table above.

## Running

Needs [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run complete.py    # type a beginning, and the model continues it
uv run grad.py        # type an expression, and get every slope by backprop and by nudging
uv run fit.py         # fit a line by gradient descent; try your own --lr, --steps and --points; --live to watch it
uv run neuron.py      # one neuron's weights and bias on sliders: can it split the XOR corners?
uv run watch_xor.py   # watch a network learn XOR, live; try --hidden 0 (one neuron), --hidden 2, --seed, --lr
```
