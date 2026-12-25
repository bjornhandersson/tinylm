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
(lower is better; lesson 0.4). A lesson that adds a model adds its row here (chapter 1 has none: its XOR network is
not a language model). Until lesson 2.4 every counted model's loss is measured on the very text it was counted from
(hatched in the picture), which can flatter it; from lesson 2.4 on, a model is counted on 90% of the articles and
measured on the 10% it never saw. For the bigram the two agree (2.527 against 2.526): it has too few numbers to
memorize anything. Losses compare only on the same text: from lesson 2.1 on the text is cleaned, and on the
cleaned text the chapter 0 bigram scores 2.556, not 2.566.

| Model | Chapter | Parameters | Loss (nats/symbol) | Measured on | After "The history of" |
|---|---|---|---|---|---|
| knows nothing (`uniform`) | 0 | 0 | 4.317 | any text: it learned nothing | `the history of—ge□ö}zé4]!` ¶ |
| frequencies only (`frequencies`) | 0 | 75 | 3.223 | the text it was counted from | `the history ofla  ↵,scrv↵ p ceprat  hlst:4hlht coioyvirisitwes f\|eb i n\|e te sahe0i s1n9ons'knmor\|tcdv c18 p42 3wf` |
| bigram (`bigram`) | 0 | 5,625 | 2.566 | the text it was counted from | `the history ofon eccous.↵ w g winie \|\|\| –78620 finthsereranges wong otthe s as \| -ialy (bis:4, hed gly gub wwhe94)` |
| bigram on clean text (`bigram-clean`) | 2 | 5,625 | 2.527 | the cleaned text it was counted from | `the history ofon edusst↵↵ w f winie mocix"four finthras cinger bcag n she on d me. aly 3019:31896)↵↵↵y fub wy, (-b` |
| bigram, learned (`bigram-nn`) | 2 | 5,625 | 2.528 | the cleaned text it learned from | `the history ofon edusst↵↵ w f winie mocix: mor finthras cinger bcag n she on d me. aly 3019éödioshelly fuy wy, (6)` |
| bigram on unseen text | 2 | 5,625 | 2.526 | unseen articles (lesson 2.4) | like `bigram-clean`, counted on 90% of the articles |
| bigram, 2-number embeddings | 2 | 375 | 2.726 | unseen articles | `the history ofon ecbodeyl y f wten alose'kolraictengy heranger bhe↵ tend an as mey asy 2012–) gislicly fy,` ¶ |
| MLP, 8 characters back (`mlp`) | 2 | 32,025 | 1.878 | unseen articles | `the history of treckast, ever book and rwhich alledigtonderber 26 jeneruates stituted. 1968 – villary, ↵fwemwui, 1` |
| MLP, 500 neurons, learning rate lowered (`mlp-big`) | 2 | 78,825 | 1.731 | unseen articles | `the history of treshofo.  gersysteans.↵↵:jring corrowing that aduil seope national aspecial").↵↵historicc- byuakly` |
| 8 characters averaged, weights by place | 3 | 18,033 | 2.077 | unseen articles | `the history of tiaught 0.` ¶ |

Samples: `uv run tools/complete.py --model <uniform|frequencies|bigram|bigram-clean|bigram-nn|mlp|mlp-big> --seed 0 --length 100 "The history of"`. ↵ is
a new line, □ is a character outside the vocabulary, and ¶ means the model ended the article. Parameters are the
numbers the model learned: one per symbol for frequencies, one per pair (75 × 75) for the bigram. The learned
bigram's table is found by gradient descent from random numbers instead of by counting, and ends close to the clean
bigram's (lesson 2.2): the same model, so the same colour in the picture. The 2-number embeddings (lesson 2.5) have
375: 2 numbers for each character before, 2 for each character next, and one per next character for how common it
is. Its sample is printed by `uv run lessons/ch2/embedding.py`, with the same prompt and seed. The MLP (lesson 2.6) has 32,025:
10 numbers for each character, 80 × 200 + 200 for its hidden layer, and 200 × 75 + 75 for its scores. Its knobs are
trained by `uv run lessons/ch2/mlp.py` and saved to `data/mlp.npz`, which `--model mlp` reads. Lesson 2.7's has 500
hidden neurons instead of 200 (750 + 80 × 500 + 500 + 500 × 75 + 75): 78,825. It is trained with learning rate 1, then
0.1 for the last fifth of its steps, by `uv run lessons/ch2/overfit.py`, and saved to `data/mlp-big.npz` for
`--model mlp-big`. Lesson 3.1's model averages the embeddings of the last 8 characters instead of joining them,
each weighted by a learned score for its place: 750 for the embeddings, 8 scores, 10 × 200 + 200 for its hidden layer
and 200 × 75 + 75 for its scores, 18,033. It beats the bigram and loses to the MLP on purpose: the first step to
attention. It is trained by `uv run lessons/ch3/by_place.py`, which prints its sample, and saved to
`data/attention-by-place.npz` for `tools/watch_by_place.py`.

![The scoreboard: every model's loss](img/scoreboard.png)

To add a model: one line in `ROWS` in `tools/scoreboard.py`, `uv run tools/scoreboard.py`, and one row in the table
above.

## Running

Needs [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run tools/complete.py    # type a beginning, and the model continues it
uv run tools/grad.py        # type an expression, and get every slope by backprop and by nudging
uv run tools/fit.py         # fit a line by gradient descent; try your own --lr, --steps, --points; --live to watch
uv run tools/neuron.py      # one neuron's weights and bias on sliders: can it split the XOR corners?
uv run tools/watch_xor.py   # watch a network learn XOR, live; try --hidden 0 (one neuron), --hidden 2, --seed, --lr
uv run tools/show_clean.py --random   # one article, with what the cleaning takes out marked; or give a title
uv run tools/watch_bigram.py # watch the bigram's 5,625 knobs learn; try --lr 200, --rows "e x", --text your_file.txt
uv run tools/watch_batches.py # batch sizes race to the same loss; try --batches "100 100000", --lr 10
uv run tools/watch_split.py  # the gap between seen and unseen text closes as the text grows; try --seed 1
uv run tools/watch_embedding.py # the 75 characters drift into groups as they learn 2 numbers each; try --seed 1
uv run tools/watch_mlp.py     # the MLP learns: its loss drops below the bigram's, its text turns into word bits
uv run tools/watch_overfit.py # too many knobs for 100,000 characters: the loss on its own text and on new text split
uv run tools/watch_by_place.py # how lesson 3.1's model weighs the last 8 characters; type your own, drag the scores
uv run tinylm/vocab.py      # any lesson's file runs the same way, from the repo root
```

## Where things are

- `tinylm/`: the parts later lessons build on. They import only each other.
- `lessons/chN/`: a lesson's own code, which nothing in `tinylm/` imports.
- `tools/`: things to play with. `plots/`: the scripts that draw the lessons' pictures. Both may import anything.
- `data/` holds downloads and generated files, and is never committed. `img/` holds the lessons' pictures.

| Lesson | Code | Picture | To play with |
|---|---|---|---|
| 0.1 Characters become numbers | `tinylm/vocab.py` (and `tinylm/data.py`, the download) | | |
| 0.2 The bigram table | `tinylm/bigram.py` | | |
| 0.3 Probabilities and sampling | `lessons/ch0/sample.py` | | `tools/complete.py` |
| 0.4 Loss | `lessons/ch0/loss.py` | `plots/plot_loss.py` | `tools/scoreboard.py` |
| 1.1 The derivative by nudging | `tinylm/derivative.py` | `plots/plot_derivative.py` | |
| 1.2 The computation graph | `tinylm/value.py` | `plots/plot_graph.py` | |
| 1.3 Backpropagation | `lessons/ch1/backprop.py`, `tinylm/value.py` (`backward`) | `plots/plot_backprop.py` | `tools/grad.py` |
| 1.4 Gradient descent | `lessons/ch1/fit_line.py` | `plots/plot_fit.py` | `tools/fit.py` |
| 1.5 A neuron, a layer, a network | `tinylm/nn.py` | `plots/plot_nn.py` | `tools/neuron.py` |
| 1.6 A tiny network learns XOR | `lessons/ch1/xor.py` | `plots/plot_xor.py` | `tools/watch_xor.py` |
| 2.1 Look at your data, then clean it | `tinylm/clean.py`, `lessons/ch2/clean_text.py` | `plots/plot_clean.py` | `tools/show_clean.py` |
| 2.2 The bigram as a neural net | `tinylm/neural_bigram.py`, `lessons/ch2/bigram_nn.py` | `plots/plot_bigram_nn.py` | `tools/watch_bigram.py` |
| 2.3 Minibatches | `lessons/ch2/minibatch.py`, `tinylm/neural_bigram.py` (`train_batches`) | `plots/plot_minibatch.py` | `tools/watch_batches.py` |
| 2.4 Train and validation | `tinylm/split.py`, `lessons/ch2/validation.py` | `tools/watch_split.py --png`, copied to `img/2.4-gap.png` | `tools/watch_split.py` |
| 2.5 Embeddings | `lessons/ch2/embedding.py` | `tools/watch_embedding.py --png` (and `--png-step 0`), copied to `img/2.5-*.png` | `tools/watch_embedding.py` |
| 2.6 An MLP over 8 characters | `tinylm/mlp.py`, `lessons/ch2/mlp.py`, `tools/complete.py` (`mlp`) | `tools/watch_mlp.py --steps 50000 --png` (and `--png-step 300`), copied to `img/2.6-*.png` | `tools/watch_mlp.py` |
| 2.7 Overfitting and the learning rate | `lessons/ch2/overfit.py`, `tinylm/mlp.py` (`train`), `tools/complete.py` (`mlp-big`) | `tools/watch_overfit.py --png`, and with `--chars all --steps 50000 --lr 1 --lr-end 0.1 --png`, copied to `img/2.7-overfit.png` and `img/2.7-schedule.png` | `tools/watch_overfit.py` |
| 3.1 Attention: a weighted average of the past | `lessons/ch3/by_place.py` | `tools/watch_by_place.py --png`, copied to `img/3.1-weights.png` | `tools/watch_by_place.py` |
