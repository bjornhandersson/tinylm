# tinylm

A language model built from scratch, one small lesson at a time: from counting letters to a small GPT. Training data from Wikipedia, trains on a standard laptop.

**Every lesson is a pull request, and its description is the lesson**: the idea in plain words, a walk through the
code, what to run, and something to try.

![Left: the loss falls as the model trains. Right: what the model writes at the end](img/2.6-training.png)

*Lesson 2.6: a small network learns to write. On the left, its loss (how surprised it is by real text) falls as it
trains. On the right is what it writes: not sense yet, but the first bits of real words.*

## Start here

You need git and [uv](https://docs.astral.sh/uv/getting-started/installation/), which installs Python and
everything else. On a Mac or Linux:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh    # installs uv; then open a new terminal
```

Get the code and run the first lesson:

```sh
git clone https://github.com/bjornhandersson/tinylm.git
cd tinylm
uv sync
uv run tinylm/vocab.py
```

The first run downloads the text, Simple English Wikipedia, into `data/`: 157 MB, once. After that the script takes
about 10 seconds.

Now let the simplest model write something. Type a beginning, and it continues it (Ctrl-D quits):

```sh
uv run tools/complete.py
```

Then take the lessons in order, starting with [lesson 0.1](https://github.com/bjornhandersson/tinylm/pull/17):
read the pull request, run its script, and try what it suggests.

## The lessons

A chapter links to its issue. A finished lesson links to its pull request, and one still to come links to its issue.

To run a script, put `uv run` in front of it, in the repo's folder. The ones in `tools/` are for playing with:
`neuron.py` and the `watch_` ones open a window. Most scripts finish in a few minutes. `mlp.py` and `overfit.py` train
for about 5 minutes each, and `watch_mlp.py` and `watch_overfit.py` for a few minutes before their window opens.
`gpt.py` trains for about 10 minutes on the Mac's GPU (2½ with `--steps 12000`).

| Chapter and lessons | What it's about | Run it |
|---|---|---|
| **[Chapter 0: Counting](https://github.com/bjornhandersson/tinylm/issues/2)** | **The simplest language model: count which character follows which, then write with those counts.** | |
| [0.1 Characters become numbers](https://github.com/bjornhandersson/tinylm/pull/17) | Give every character a number, because a model only does arithmetic. | `tinylm/vocab.py` |
| [0.2 The bigram table](https://github.com/bjornhandersson/tinylm/pull/18) | Count which character comes after which. | `tinylm/bigram.py` |
| [0.3 Probabilities and sampling](https://github.com/bjornhandersson/tinylm/pull/19) | Turn the counts into chances and roll dice: the first babble. | `lessons/ch0/sample.py`<br>`tools/complete.py` |
| [0.4 Loss](https://github.com/bjornhandersson/tinylm/pull/20) | One number for how surprised the model is by real text. | `lessons/ch0/loss.py` |
| **[Chapter 1: Gradients](https://github.com/bjornhandersson/tinylm/issues/3)** | **How a model learns: find which way to nudge each number, by hand, until a tiny network solves XOR.** | |
| [1.1 The derivative by nudging](https://github.com/bjornhandersson/tinylm/pull/27) | Nudge a number and see which way is downhill. | `tinylm/derivative.py` |
| [1.2 The computation graph](https://github.com/bjornhandersson/tinylm/pull/30) | Numbers that remember how they were made. | `tinylm/value.py` |
| [1.3 Backpropagation](https://github.com/bjornhandersson/tinylm/pull/35) | Walk that graph backwards to get every slope in one pass. | `lessons/ch1/backprop.py`<br>`tools/grad.py` |
| [1.4 Gradient descent](https://github.com/bjornhandersson/tinylm/pull/36) | Take many small steps downhill, and the loss falls. | `lessons/ch1/fit_line.py`<br>`tools/fit.py` |
| [1.5 A neuron, a layer, a network](https://github.com/bjornhandersson/tinylm/pull/37) | A neuron is a weighted sum, squashed. Stack them. | `tinylm/nn.py`<br>`tools/neuron.py` |
| [1.6 A tiny network learns XOR](https://github.com/bjornhandersson/tinylm/pull/40) | The whole learning loop, on a puzzle one neuron can't solve. | `lessons/ch1/xor.py`<br>`tools/watch_xor.py` |
| **[Chapter 2: A neural language model](https://github.com/bjornhandersson/tinylm/issues/4)** | **A small network that looks 8 characters back and beats counting.** | |
| [2.1 Look at your data, then clean it](https://github.com/bjornhandersson/tinylm/pull/48) | Take the leftover wiki tables out of the text. | `lessons/ch2/clean_text.py`<br>`tools/show_clean.py --random` |
| [2.2 The bigram as a neural net](https://github.com/bjornhandersson/tinylm/pull/50) | Learn the counting table by gradient descent instead. | `lessons/ch2/bigram_nn.py`<br>`tools/watch_bigram.py` |
| [2.3 Minibatches](https://github.com/bjornhandersson/tinylm/pull/51) | Learn from a small random sample at each step. | `lessons/ch2/minibatch.py`<br>`tools/watch_batches.py` |
| [2.4 Train and validation](https://github.com/bjornhandersson/tinylm/pull/55) | Measure on text the model has never seen. | `lessons/ch2/validation.py`<br>`tools/watch_split.py` |
| [2.5 Embeddings](https://github.com/bjornhandersson/tinylm/pull/56) | Each character becomes a few learned numbers. | `lessons/ch2/embedding.py`<br>`tools/watch_embedding.py` |
| [2.6 An MLP over 8 characters](https://github.com/bjornhandersson/tinylm/pull/57) | More context, and the first model to beat the bigram. | `lessons/ch2/mlp.py`<br>`tools/watch_mlp.py` |
| [2.7 Overfitting and the learning rate](https://github.com/bjornhandersson/tinylm/pull/58) | Why a big model memorizes a small text, and how lowering the learning rate helps. | `lessons/ch2/overfit.py`<br>`tools/watch_overfit.py` |
| **[Chapter 3: The transformer](https://github.com/bjornhandersson/tinylm/issues/5)** | **The design behind GPT, at a tiny size (in progress).** | |
| [3.1 Attention](https://github.com/bjornhandersson/tinylm/pull/66) | A weighted average of the past. | `lessons/ch3/by_place.py`<br>`tools/watch_by_place.py` |
| [3.2 Queries, keys and values](https://github.com/bjornhandersson/tinylm/pull/67) | Weights that depend on the text. | `lessons/ch3/qkv.py`<br>`tools/watch_attention.py` |
| [3.3 Causal masking and positions](https://github.com/bjornhandersson/tinylm/pull/68) | Hide the future, and tell the model where each character is. | `lessons/ch3/causal.py`<br>`tools/watch_causal.py` |
| [3.4 Multi-head attention](https://github.com/bjornhandersson/tinylm/pull/70) | Several heads look for different things. | `lessons/ch3/heads.py`<br>`tools/watch_heads.py` |
| [3.5 The block](https://github.com/bjornhandersson/tinylm/pull/71) | Residuals, layer norm and the MLP. | `lessons/ch3/block.py`<br>`tools/watch_block.py` |
| [3.6 A tiny character GPT](https://github.com/bjornhandersson/tinylm/pull/72) | Four blocks stacked beat the MLP. | `lessons/ch3/gpt.py`<br>`tools/watch_gpt.py` |
| **[Chapter 4: Tokens](https://github.com/bjornhandersson/tinylm/issues/6)** | **Read pieces of words instead of single characters.** | |
| **[Chapter 5: Real training](https://github.com/bjornhandersson/tinylm/issues/7)** | **Train a GPT of 10-50 million parameters overnight on the Mac's GPU.** | |
| **[Chapter 6: Data](https://github.com/bjornhandersson/tinylm/issues/8)** | **Clean all of English Wikipedia and remove its duplicates.** | |
| **[Chapter 7: Evals](https://github.com/bjornhandersson/tinylm/issues/9)** | **Test whether a model really got better.** | |
| **[Chapter 8: Chat](https://github.com/bjornhandersson/tinylm/issues/10)** | **Train the model further so it answers questions.** | |
| **[Chapter 9: Our own inference (optional)](https://github.com/bjornhandersson/tinylm/issues/11)** | **Run the model with our own C code, on a microcontroller or the Mac.** | |

The pull requests of chapters 0 and 1 were written before the files moved into folders, so their commands use old
paths (`uv run vocab.py`). Use the ones in this table instead. The `plot_` scripts are now in `plots/`, and in Python,
`from bigram import ...` is now `from tinylm.bigram import ...`.

## Scoreboard

The loss is how surprised a model is, on average, by the next character: lower is better. Knowing nothing scores 4.317,
the same as guessing between all 75 characters. The best so far, 1.391, is like guessing between about 4. Every
loss here is on articles the model never saw while learning. A model that reads a window of characters (from 3.3 on) is
scored on windows that move so every character is scored once, each with at least 8 characters before it, as the
8-character models had.

| Model | Parameters | Loss on unseen text | It continues "The history of" with |
|---|---|---|---|
| Knows nothing (0.4) | 0 | 4.317 | `—ge□ö}zé4]!` |
| Bigram: 1 character back (2.4) | 5,625 | 2.526 | `on edusst↵↵ w f winie mocix"four fin` |
| Bigram with 2-number embeddings (2.5) | 375 | 2.726 | `on ecbodeyl y f wten alose'kolraicte` |
| MLP: 8 characters back (2.6) | 32,025 | 1.878 | ` treckast, ever book and rwhich alled` |
| Bigger MLP, learning rate lowered at the end (2.7) | 78,825 | 1.731 | ` treshofo.  gersysteans.↵↵:jring corr` |
| 8 characters averaged, weights by place (3.1) | 18,033 | 2.077 | ` tiaught 0.` |
| Attention: queries, keys and values, plus place (3.2) | 19,713 | 2.075 | ` to butisum kemed to the lv.↵↵mancan` |
| Attention with positions and a mask, 32 characters back (3.3) | 20,955 | 2.095 | ` ti by foul wellyent is six"↵clias t` |
| Multi-head attention: 4 heads, the same knobs (3.4) | 20,955 | 2.050 | ` to glopous peraphile commj-closes i` |
| One transformer block: residuals, layer norm and an MLP (3.5) | 21,019 | 1.938 | ` to played  becapter allin'wish adde` |
| A tiny GPT: 4 blocks, 128 wide, 64 characters back (3.6) | 818,763 | **1.391** | ` teenwood,  - became a forwick on se` |

Parameters are the numbers a model learns. In the samples, ↵ is a new line and □ a character the model doesn't know.
The [chart](img/scoreboard.png) also has the models that were only measured on the text they learned from.

When a lesson is merged, its row in the lessons table changes to link to its pull request and gets its scripts. If it
adds a model, it also adds:

- a row here, with the first 36 characters the model writes:
  `uv run tools/complete.py --seed 0 --length 36 --model <name> "The history of"`;
- a row in `ROWS` in `tools/scoreboard.py`, and the chart redrawn with `uv run tools/scoreboard.py`.

## Where things are

- `tinylm/`: the parts later lessons build on.
- `lessons/chN/`: the code of one lesson, by chapter.
- `tools/`: things to play with.
- `plots/`: scripts that draw many of the lessons' pictures. The pictures are in `img/`.
- `data/`: the downloaded text and trained models. Made on your machine, never committed.

## License

[MIT](LICENSE), for the code. The Wikipedia text it downloads has its own license, CC BY-SA.
